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
#include <system/Environment.h>

#include <cmath>
#include <algorithm>
#include <type_traits>
#include <vector>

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
static void sharedKvRunSpinOrParallel_(LongType totalTasks, LongType totalWork, Fn&& fn) {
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

    // Parallel over batch * numHeads * qSeqLen
    const sd::LongType headQueries = static_cast<sd::LongType>(numHeads) * qSeqLen;
    const sd::LongType totalQueries = batchSize * headQueries;
    const sd::LongType totalWork = totalQueries * std::max<sd::LongType>(1, kvSeqLen) * std::max<sd::LongType>(1, headDim) * 2;
    const bool qkUnitDim = (qDimStride == 1 && kDimStride == 1);
    const bool vUnitDim = (vDimStride == 1);
    const bool oUnitDim = (oDimStride == 1);

    if (totalQueries > 0 && headDim > 0) {
        sharedKvRunSpinOrParallel_(totalQueries, totalWork, [=](sd::LongType start, sd::LongType stop) {
            static thread_local std::vector<AccT> tlScores;
            static thread_local std::vector<AccT> tlAcc;
            if (static_cast<sd::LongType>(tlScores.size()) < kvSeqLen) {
                tlScores.resize(static_cast<size_t>(kvSeqLen));
            }
            if (static_cast<sd::LongType>(tlAcc.size()) < headDim) {
                tlAcc.resize(static_cast<size_t>(headDim));
            }
            AccT* scores = tlScores.data();
            AccT* acc = tlAcc.data();

            for (sd::LongType idx = start; idx < stop; ++idx) {
                const sd::LongType b = idx / headQueries;
                const sd::LongType rem = idx % headQueries;
                const sd::LongType h = rem / qSeqLen;
                const sd::LongType q = rem % qSeqLen;
                const int kvHead = static_cast<int>(h) / headsPerGroup;  // GQA mapping

                const T* queryVec = qBuf + b * qBatchStride + h * qHeadStride + q * qSeqStride;
                const T* keyBase  = kBuf + b * kBatchStride + kvHead * kHeadStride;
                const T* valBase  = vBuf + b * vBatchStride + kvHead * vHeadStride;
                T* outputVec      = oBuf + b * oBatchStride + h * oHeadStride + q * oSeqStride;
                const T* maskRow  = (mBuf != nullptr) ? (mBuf + b * mBatchStride + q * mSeqStride) : nullptr;

                // Compute Q @ K^T scores for all kv positions (skip dot product when causal/window forces negInf)
                AccT maxScore = negInf;
                for (sd::LongType k = 0; k < kvSeqLen; k++) {
                    AccT dot;
                    const bool structuralMask =
                        (causal && k > q) || (slidingWindowSize > 0 && (q - k) > slidingWindowSize);
                    if (structuralMask) {
                        dot = negInf;
                    } else {
                        const T* keyVec = keyBase + k * kSeqStride;
                        dot = static_cast<AccT>(0);
                        if (qkUnitDim) {
                            for (sd::LongType d = 0; d < headDim; d++) {
                                dot += static_cast<AccT>(queryVec[d]) * static_cast<AccT>(keyVec[d]);
                            }
                        } else {
                            for (sd::LongType d = 0; d < headDim; d++) {
                                dot += static_cast<AccT>(queryVec[d * qDimStride]) *
                                       static_cast<AccT>(keyVec[d * kDimStride]);
                            }
                        }
                        dot *= scaleFactor;
                    }

                    if (maskRow != nullptr) {
                        T maskRaw = maskRow[k * mKvStride];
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

                // Weighted sum of values: k outer, d inner (exact ascending-k order = 0-ULP bit-exact, unit-stride V reads).
                std::fill_n(acc, headDim, static_cast<AccT>(0));
                if (vUnitDim) {
                    for (sd::LongType k = 0; k < kvSeqLen; k++) {
                        const AccT w = scores[k];
                        const T* valRow = valBase + k * vSeqStride;
                        PRAGMA_OMP_SIMD
                        for (sd::LongType d = 0; d < headDim; d++) {
                            acc[d] += w * static_cast<AccT>(valRow[d]);
                        }
                    }
                } else {
                    for (sd::LongType k = 0; k < kvSeqLen; k++) {
                        const AccT w = scores[k];
                        const T* valRow = valBase + k * vSeqStride;
                        for (sd::LongType d = 0; d < headDim; d++) {
                            acc[d] += w * static_cast<AccT>(valRow[d * vDimStride]);
                        }
                    }
                }

                if (oUnitDim) {
                    for (sd::LongType d = 0; d < headDim; d++) {
                        outputVec[d] = static_cast<T>(acc[d]);
                    }
                } else {
                    for (sd::LongType d = 0; d < headDim; d++) {
                        outputVec[d * oDimStride] = static_cast<T>(acc[d]);
                    }
                }
            }
        });
    }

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
