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

#include <ops/declarable/helpers/top_k_renorm.h>
#include <ops/declarable/helpers/token_sample_semantics.h>
#include <execution/Threads.h>
#include <math/templatemath.h>
#include <ops/ops.h>
#include <system/Environment.h>
#include <system/op_boilerplate.h>
#include <algorithm>
#include <functional>
#include <limits>
#include <numeric>
#include <type_traits>
#include <vector>

namespace sd {
namespace detail {
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
}  // namespace sd

namespace sd {
namespace ops {
namespace helpers {

template <typename Fn>
static void tkrRunSpinOrParallel_(LongType batch, LongType vocabSize, Fn&& runRange) {
    if (batch <= 0) return;
    const LongType workElems = batch * vocabSize;
    if (batch == 1 || workElems < 16384) {
        runRange(0, batch);
        return;
    }
    const LongType physMax = std::min<LongType>(
        16, std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));
    const bool useWide = workElems > 131072;
    const int nW = static_cast<int>(std::min<LongType>(
        batch, useWide ? std::min<LongType>(physMax, sd::detail::cpuWideSpinPoolMaxThreads())
                       : std::min<LongType>(8, physMax)));
    if (nW >= 2) {
        using FnT = typename std::remove_reference<Fn>::type;
        struct SpinCtx {
            FnT* fn;
            LongType total;
            int workers;
        } ctx{&runRange, batch, nW};
        auto spinFn = +[](int taskId, void* raw) {
            auto* c = static_cast<SpinCtx*>(raw);
            const LongType s0 = (static_cast<LongType>(taskId) * c->total) / c->workers;
            const LongType s1 = (static_cast<LongType>(taskId + 1) * c->total) / c->workers;
            if (s0 < s1) (*c->fn)(s0, s1);
        };
        const bool ran = useWide ? sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &ctx)
                                 : sd::detail::tryRunCpuDecodeSpinTasks(nW, spinFn, &ctx);
        if (ran) return;
    }
    auto func = PRAGMA_THREADS_FOR { runRange(static_cast<LongType>(start), static_cast<LongType>(stop)); };
    samediff::Threads::parallel_tad(func, 0, batch, 1, std::min<LongType>(batch, physMax));
}

template <typename T, typename AccT>
static inline AccT renormWeight(AccT val, AccT rowMax) {
    if (tokenSampleIsSentinel<T, AccT>(val) && !tokenSampleIsSentinel<T, AccT>(rowMax)) return static_cast<AccT>(0);
    return sd::math::sd_exp<AccT, AccT>(val - rowMax);
}

template <typename T, typename AccT>
static inline bool renormRowMax(const T* row, LongType elemStride, LongType vocabSize, AccT* maxLogit) {
    AccT maxValue = -std::numeric_limits<AccT>::infinity();
    bool hasCandidate = false;
    for (LongType v = 0; v < vocabSize; v++) {
        AccT val = static_cast<AccT>(row[v * elemStride]);
        if (val > maxValue) maxValue = val;
        if (!tokenSampleIsSentinel<T, AccT>(val)) hasCandidate = true;
    }
    *maxLogit = maxValue;
    return hasCandidate;
}

template <typename Z, typename AccT>
static inline void renormWriteNoCandidateRow(Z* outRow, LongType outElemStride, LongType vocabSize) {
    const Z nan = static_cast<Z>(DataTypeUtils::nanOrZero<AccT>());
    for (LongType v = 0; v < vocabSize; v++) {
        outRow[v * outElemStride] = nan;
    }
}

template <typename T, typename Z>
static void topKRenorm_(LaunchContext* context, NDArray* logits, NDArray* output, int k) {
    using AccT = typename std::conditional<std::is_same<T, double>::value || std::is_same<Z, double>::value,
                                           double, float>::type;
    const auto rank = logits->rankOf();
    const LongType batch = (rank == 1) ? 1 : logits->sizeAt(0);
    const LongType vocabSize = (rank == 1) ? logits->sizeAt(0) : logits->sizeAt(1);
    if (batch <= 0 || vocabSize <= 0) return;

    const auto inStrides = logits->stridesOf();
    const LongType inRowStride = (rank == 1) ? 0 : inStrides[0];
    const LongType inElemStride = (rank == 1) ? inStrides[0] : inStrides[1];

    const auto outStrides = output->stridesOf();
    const LongType outRowStride = (rank == 1) ? 0 : outStrides[0];
    const LongType outElemStride = (rank == 1) ? outStrides[0] : outStrides[1];

    const T* logitsBuf = logits->bufferAsT<T>();
    Z* outputBuf = output->bufferAsT<Z>();

    if (k <= 0 || k >= vocabSize) {
        tkrRunSpinOrParallel_(batch, vocabSize, [&](LongType start, LongType stop) {
            std::vector<AccT> weights(static_cast<size_t>(vocabSize));
            for (LongType b = start; b < stop; b++) {
                const T* inRow = logitsBuf + b * inRowStride;
                Z* outRow = outputBuf + b * outRowStride;
                AccT maxLogit;
                if (!renormRowMax<T, AccT>(inRow, inElemStride, vocabSize, &maxLogit)) {
                    renormWriteNoCandidateRow<Z, AccT>(outRow, outElemStride, vocabSize);
                    continue;
                }
                AccT sumExp = static_cast<AccT>(0);
                for (LongType v = 0; v < vocabSize; v++) {
                    const AccT val = static_cast<AccT>(inRow[v * inElemStride]);
                    const AccT w = renormWeight<T, AccT>(val, maxLogit);
                    weights[v] = w;
                    sumExp += w;
                }
                for (LongType v = 0; v < vocabSize; v++) {
                    outRow[v * outElemStride] = static_cast<Z>(weights[v] / sumExp);
                }
            }
        });
        return;
    }

    tkrRunSpinOrParallel_(batch, vocabSize, [&](LongType start, LongType stop) {
        std::vector<AccT> probs(static_cast<size_t>(vocabSize));
        std::vector<AccT> nthScratch;
        for (LongType b = start; b < stop; b++) {
            const T* inRow = logitsBuf + b * inRowStride;
            Z* outRow = outputBuf + b * outRowStride;
            AccT maxLogit;
            if (!renormRowMax<T, AccT>(inRow, inElemStride, vocabSize, &maxLogit)) {
                renormWriteNoCandidateRow<Z, AccT>(outRow, outElemStride, vocabSize);
                continue;
            }
            AccT sumExp = static_cast<AccT>(0);
            for (LongType v = 0; v < vocabSize; v++) {
                const AccT val = static_cast<AccT>(inRow[v * inElemStride]);
                probs[v] = renormWeight<T, AccT>(val, maxLogit);
                sumExp += probs[v];
            }
            PRAGMA_OMP_SIMD
            for (LongType v = 0; v < vocabSize; v++) {
                probs[v] /= sumExp;
            }

            AccT threshold;
            if (!(sumExp == sumExp)) {
                // NaN propagated into sumExp -> every entry in probs is NaN.
                threshold = sumExp;
            } else if (k <= 256) {
                // O(V) single-pass stack min-heap (zero allocation, zero indirect index lookups).
                AccT heap[256];
                for (int i = 0; i < k; ++i) heap[i] = probs[i];
                std::make_heap(heap, heap + k, std::greater<AccT>());
                for (LongType v = k; v < vocabSize; ++v) {
                    const AccT pv = probs[v];
                    if (pv > heap[0]) {
                        int pos = 0;
                        while (true) {
                            int left = (pos << 1) + 1;
                            if (left >= k) break;
                            int right = left + 1;
                            int smallest = (right < k && heap[right] < heap[left]) ? right : left;
                            if (!(heap[smallest] < pv)) break;
                            heap[pos] = heap[smallest];
                            pos = smallest;
                        }
                        heap[pos] = pv;
                    }
                }
                threshold = heap[0];
            } else {
                // O(V) average linear selection on contiguous values (no index indirection).
                nthScratch.assign(probs.begin(), probs.end());
                std::nth_element(nthScratch.begin(), nthScratch.begin() + (k - 1), nthScratch.end(),
                                 std::greater<AccT>());
                threshold = nthScratch[k - 1];
            }

            AccT renormSum = static_cast<AccT>(0);
            for (LongType v = 0; v < vocabSize; v++) {
                if (probs[v] < threshold) {
                    probs[v] = static_cast<AccT>(0);
                } else {
                    renormSum += probs[v];
                }
            }

            if (renormSum > static_cast<AccT>(0)) {
                PRAGMA_OMP_SIMD
                for (LongType v = 0; v < vocabSize; v++) {
                    probs[v] /= renormSum;
                }
            }

            for (LongType v = 0; v < vocabSize; v++) {
                outRow[v * outElemStride] = static_cast<Z>(probs[v]);
            }
        }
    });
}

void topKRenorm(LaunchContext* context, NDArray* logits, NDArray* output, int k) {
    NDArray::preparePrimaryUse({output}, {logits});
    BUILD_DOUBLE_SELECTOR(logits->dataType(), output->dataType(), topKRenorm_,
                          (context, logits, output, k), SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    output->tickWriteHost();
    NDArray::registerPrimaryUse({output}, {logits});
}

template <typename T, typename Z>
static void topPRenorm_(LaunchContext* context, NDArray* logits, NDArray* output, double p) {
    using AccT = typename std::conditional<std::is_same<T, double>::value || std::is_same<Z, double>::value,
                                           double, float>::type;
    const auto rank = logits->rankOf();
    const LongType batch = (rank == 1) ? 1 : logits->sizeAt(0);
    const LongType vocabSize = (rank == 1) ? logits->sizeAt(0) : logits->sizeAt(1);
    if (batch <= 0 || vocabSize <= 0) return;

    const auto inStrides = logits->stridesOf();
    const LongType inRowStride = (rank == 1) ? 0 : inStrides[0];
    const LongType inElemStride = (rank == 1) ? inStrides[0] : inStrides[1];

    const auto outStrides = output->stridesOf();
    const LongType outRowStride = (rank == 1) ? 0 : outStrides[0];
    const LongType outElemStride = (rank == 1) ? outStrides[0] : outStrides[1];

    const T* logitsBuf = logits->bufferAsT<T>();
    Z* outputBuf = output->bufferAsT<Z>();

    tkrRunSpinOrParallel_(batch, vocabSize, [&](LongType start, LongType stop) {
        std::vector<AccT> probs(static_cast<size_t>(vocabSize));
        std::vector<AccT> hiVals;
        std::vector<AccT> sortedVals;
        const AccT pAcc = static_cast<AccT>(p);
        const AccT hiCutoff = static_cast<AccT>(1e-4);
        for (LongType b = start; b < stop; b++) {
            const T* inRow = logitsBuf + b * inRowStride;
            Z* outRow = outputBuf + b * outRowStride;
            AccT maxLogit;
            if (!renormRowMax<T, AccT>(inRow, inElemStride, vocabSize, &maxLogit)) {
                renormWriteNoCandidateRow<Z, AccT>(outRow, outElemStride, vocabSize);
                continue;
            }
            AccT sumExp = static_cast<AccT>(0);
            for (LongType v = 0; v < vocabSize; v++) {
                const AccT val = static_cast<AccT>(inRow[v * inElemStride]);
                probs[v] = renormWeight<T, AccT>(val, maxLogit);
                sumExp += probs[v];
            }
            PRAGMA_OMP_SIMD
            for (LongType v = 0; v < vocabSize; v++) {
                probs[v] /= sumExp;
            }

            AccT boundary = static_cast<AccT>(0);
            bool hasBoundary = false;
            if (sumExp == sumExp) {
                // Fast nucleus filter: on peaked LLM distributions, tokens >= 1e-4 carry >p mass.
                // Because every excluded token is strictly < 1e-4, sorting only this small subset
                // yields the exact same descending prefix and boundary as sorting all vocabSize tokens.
                hiVals.clear();
                AccT hiMass = static_cast<AccT>(0);
                for (LongType v = 0; v < vocabSize; ++v) {
                    const AccT pv = probs[v];
                    if (pv >= hiCutoff) {
                        hiVals.push_back(pv);
                        hiMass += pv;
                    }
                }
                if (!hiVals.empty() && hiMass >= pAcc) {
                    std::sort(hiVals.begin(), hiVals.end(), std::greater<AccT>());
                    AccT cumProb = static_cast<AccT>(0);
                    boundary = hiVals.back();
                    for (size_t k = 0; k < hiVals.size(); ++k) {
                        cumProb += hiVals[k];
                        if (cumProb >= pAcc) {
                            boundary = hiVals[k];
                            break;
                        }
                    }
                    hasBoundary = true;
                } else {
                    // Fallback: sort contiguous probability copy (no index-array indirection).
                    sortedVals.assign(probs.begin(), probs.end());
                    std::sort(sortedVals.begin(), sortedVals.end(), std::greater<AccT>());
                    AccT cumProb = static_cast<AccT>(0);
                    boundary = sortedVals.back();
                    for (LongType k = 0; k < vocabSize; ++k) {
                        cumProb += sortedVals[k];
                        if (cumProb >= pAcc) {
                            boundary = sortedVals[k];
                            break;
                        }
                    }
                    hasBoundary = true;
                }
            }

            AccT renormSum = static_cast<AccT>(0);
            if (hasBoundary) {
                for (LongType v = 0; v < vocabSize; v++) {
                    if (probs[v] < boundary) {
                        probs[v] = static_cast<AccT>(0);
                    } else {
                        renormSum += probs[v];
                    }
                }
            } else {
                for (LongType v = 0; v < vocabSize; v++) {
                    renormSum += probs[v];
                }
            }
            if (renormSum > static_cast<AccT>(0)) {
                PRAGMA_OMP_SIMD
                for (LongType v = 0; v < vocabSize; v++) {
                    probs[v] /= renormSum;
                }
            }

            for (LongType v = 0; v < vocabSize; v++) {
                outRow[v * outElemStride] = static_cast<Z>(probs[v]);
            }
        }
    });
}

void topPRenorm(LaunchContext* context, NDArray* logits, NDArray* output, double p) {
    NDArray::preparePrimaryUse({output}, {logits});
    BUILD_DOUBLE_SELECTOR(logits->dataType(), output->dataType(), topPRenorm_,
                          (context, logits, output, p), SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    output->tickWriteHost();
    NDArray::registerPrimaryUse({output}, {logits});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
