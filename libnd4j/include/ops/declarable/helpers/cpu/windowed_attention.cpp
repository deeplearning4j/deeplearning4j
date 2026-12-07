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
#include <system/Environment.h>

#include <algorithm>
#include <cmath>
#include <system/selective_rendering.h>
#include <type_traits>
#include <vector>

#if NOT_EXCLUDED(OP_windowed_attention)

namespace sd {
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {
template <typename Fn>
static void windowedAttnRunSpinOrParallel_(LongType totalTasks, LongType totalWork, Fn&& fn) {
    if (totalTasks <= 0) return;
    const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
    const int physMax = std::min(16, envMax);
    if (totalTasks <= 1 || physMax <= 1 || totalWork < 8192) {
        fn(0, totalTasks);
        return;
    }
    using FnT = typename std::remove_reference<Fn>::type;
    struct SpinCtx {
        FnT* fn;
        LongType total;
        int workers;
    };
    auto spinFn = +[](int tid, void* raw) {
        const auto* c = static_cast<const SpinCtx*>(raw);
        const LongType base = c->total / c->workers;
        const LongType rem = c->total % c->workers;
        const LongType s = tid * base + (tid < rem ? tid : rem);
        const LongType e = s + base + (tid < rem ? 1 : 0);
        if (s < e) (*c->fn)(s, e);
    };
    if (totalWork < 262144) {
        const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
        const int workers = static_cast<int>(std::min<LongType>(
            {totalTasks, static_cast<LongType>(cap), std::max<LongType>(2, totalWork / 8192)}));
        if (workers > 1) {
            SpinCtx ctx{&fn, totalTasks, workers};
            if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
        }
    } else {
        const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
        const int workers = static_cast<int>(std::min<LongType>(
            {totalTasks, static_cast<LongType>(cap), std::max<LongType>(2, totalWork / 32768)}));
        if (workers > 1) {
            SpinCtx ctx{&fn, totalTasks, workers};
            if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
        }
    }
    auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
    samediff::Threads::parallel_for(work, 0, totalTasks, 1, std::min<LongType>(totalTasks, physMax));
}
}  // namespace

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

    // Parallel over batch * numHeads * seqLen
    const sd::LongType headQueries = static_cast<sd::LongType>(numHeads) * seqLen;
    const sd::LongType totalQueries = batchSize * headQueries;
    const sd::LongType totalWork =
        totalQueries * std::max<sd::LongType>(1, maxWindowSpan) * std::max<sd::LongType>(1, headDim) * 2;
    const bool qkUnitDim = (qDimStride == 1 && kDimStride == 1);
    const bool vUnitDim = (vDimStride == 1);
    const bool outUnitDim = (outDimStride == 1);
    const AccT maskedSentinel = static_cast<AccT>(attentionMaskedScore<T>());

    if (totalQueries <= 0 || headDim <= 0) return;

    windowedAttnRunSpinOrParallel_(totalQueries, totalWork, [=](sd::LongType start, sd::LongType stop) {
        static thread_local std::vector<AccT> tlScores;
        static thread_local std::vector<AccT> tlSoftmax;
        static thread_local std::vector<AccT> tlAcc;
        if (static_cast<int>(tlScores.size()) < maxWindowSpan) {
            tlScores.resize(static_cast<size_t>(maxWindowSpan));
            tlSoftmax.resize(static_cast<size_t>(maxWindowSpan));
        }
        if (static_cast<sd::LongType>(tlAcc.size()) < headDim) {
            tlAcc.resize(static_cast<size_t>(headDim));
        }
        AccT* scores = tlScores.data();
        AccT* softmaxScores = tlSoftmax.data();
        AccT* acc = tlAcc.data();

        for (sd::LongType idx = start; idx < stop; ++idx) {
            const sd::LongType b = idx / headQueries;
            const sd::LongType rem = idx % headQueries;
            const sd::LongType h = rem / seqLen;
            const sd::LongType q = rem % seqLen;

            const T* batchKey = keyBuffer + b * kBatchStride + h * kHeadStride;
            const T* batchValue = valueBuffer + b * vBatchStride + h * vHeadStride;
            const T* queryVec = queryBuffer + b * qBatchStride + h * qHeadStride + q * qSeqStride;
            T* outputVec = outputBuffer + b * outBatchStride + h * outHeadStride + q * outSeqStride;
            const T* biasRow =
                (biasBuffer != nullptr) ? (biasBuffer + h * biasHeadStride + static_cast<int>(q % windowSize) * biasQStride) : nullptr;
            const T* maskRow =
                (maskBuffer != nullptr) ? (maskBuffer + b * maskBatchStride + q * maskQStride) : nullptr;

            // Apply shift if specified
            sd::LongType shiftedQ = q;
            if (shiftSize > 0) {
                shiftedQ = (q + shiftSize) % seqLen;
            }

            // Determine window bounds
            const sd::LongType windowStart = std::max(static_cast<sd::LongType>(0), shiftedQ - halfWindow);
            const sd::LongType windowEnd = std::min(seqLen, shiftedQ + halfWindow + 1);
            const int actualWindowSize = static_cast<int>(windowEnd - windowStart);

            // Compute attention scores within window
            AccT maxScore = maskedSentinel;
            for (int w = 0; w < actualWindowSize; w++) {
                const sd::LongType k = windowStart + w;
                const T* keyVec = batchKey + k * kSeqStride;

                AccT score = static_cast<AccT>(0);
                if (qkUnitDim) {
                    for (sd::LongType d = 0; d < headDim; d++) {
                        score += static_cast<AccT>(queryVec[d]) * static_cast<AccT>(keyVec[d]);
                    }
                } else {
                    for (sd::LongType d = 0; d < headDim; d++) {
                        score += static_cast<AccT>(queryVec[d * qDimStride]) *
                                 static_cast<AccT>(keyVec[d * kDimStride]);
                    }
                }
                score *= scaleFactor;

                if (biasRow != nullptr) {
                    const int biasK = static_cast<int>(k % windowSize);
                    score += static_cast<AccT>(biasRow[biasK * biasKStride]);
                }

                if (maskRow != nullptr) {
                    const T maskVal = maskRow[k * maskKStride];
                    if (isAttentionMaskMasked<T>(maskVal)) {
                        score = maskedSentinel;
                    }
                }

                scores[w] = score;
                maxScore = std::max(maxScore, score);
            }

            // Softmax (accumulated in AccT; keep /= sumExp for 0-ULP parity)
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
                T* weightsRow = weightsBuffer + b * weightsBatchStride + h * weightsHeadStride + q * weightsQStride;
                for (int w = 0; w < actualWindowSize; w++) {
                    const sd::LongType k = windowStart + w;
                    weightsRow[k * weightsKStride] = static_cast<T>(softmaxScores[w]);
                }
            }

            // Weighted sum of values: w outer, d inner (exact ascending-w order = 0-ULP bit-exact, unit-stride V reads).
            std::fill_n(acc, headDim, static_cast<AccT>(0));
            if (vUnitDim) {
                for (int w = 0; w < actualWindowSize; w++) {
                    const AccT sw = softmaxScores[w];
                    const T* valueVec = batchValue + (windowStart + w) * vSeqStride;
                    PRAGMA_OMP_SIMD
                    for (sd::LongType d = 0; d < headDim; d++) {
                        acc[d] += sw * static_cast<AccT>(valueVec[d]);
                    }
                }
            } else {
                for (int w = 0; w < actualWindowSize; w++) {
                    const AccT sw = softmaxScores[w];
                    const T* valueVec = batchValue + (windowStart + w) * vSeqStride;
                    for (sd::LongType d = 0; d < headDim; d++) {
                        acc[d] += sw * static_cast<AccT>(valueVec[d * vDimStride]);
                    }
                }
            }

            if (outUnitDim) {
                for (sd::LongType d = 0; d < headDim; d++) {
                    outputVec[d] = static_cast<T>(acc[d]);
                }
            } else {
                for (sd::LongType d = 0; d < headDim; d++) {
                    outputVec[d * outDimStride] = static_cast<T>(acc[d]);
                }
            }
        }
    });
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
