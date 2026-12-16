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

#include <ops/declarable/helpers/sampling_penalties.h>
#include <ops/declarable/helpers/token_sample_semantics.h>
#include <array/DataTypeUtils.h>
#include <execution/Threads.h>
#include <math/templatemath.h>
#include <system/Environment.h>
#include <system/openmp_pragmas.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>
#include <cfloat>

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
static void samplingRunSpinOrParallel_(LongType totalTasks, LongType totalWork, Fn&& fn) {
    if (totalTasks <= 0) return;
    const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
    const int physMax = std::min(16, envMax);
    if (totalTasks <= 1 || physMax <= 1 || totalWork < 16384) {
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
            {totalTasks, static_cast<LongType>(cap), std::max<LongType>(2, totalWork / 16384)}));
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

// CUDA's accumulator per dtype (sampling_penalties.cu AccType): double for
// double logits, float for float/half/bfloat16. Every filter stage below uses
// it -- the row max, softmax sums, entropy, probabilities, XTC/typical-p
// thresholds, AND the penalty arithmetic and min-p compare (tokenSamplePenalize,
// tokenSampleMinPKeeps) -- so a T=double call computes in double throughout,
// matching CUDA's AccType<T>.
template <typename T>
using SamplerAcc = typename std::conditional<std::is_same<T, double>::value, double, float>::type;

// ─── Repetition / frequency / presence penalties ────────────────────────────

template <typename T>
static void applyLogitPenalties_(NDArray* logits, NDArray* inputIds,
                                  double repF, double freqF, double presF) {
    auto logitsRank = logits->rankOf();
    auto idsRank = inputIds->rankOf();

    LongType batch = 1;
    LongType vocabSize;
    LongType logitsSeqLen = 1;

    if (logitsRank == 1) {
        vocabSize = logits->sizeAt(0);
    } else if (logitsRank == 2) {
        batch = logits->sizeAt(0);
        vocabSize = logits->sizeAt(1);
    } else {
        batch = logits->sizeAt(0);
        logitsSeqLen = logits->sizeAt(1);
        vocabSize = logits->sizeAt(2);
    }

    LongType seqLen;
    if (idsRank == 0) {
        seqLen = 1;
    } else if (idsRank == 1) {
        seqLen = inputIds->sizeAt(0);
    } else {
        seqLen = inputIds->sizeAt(1);
    }

    // Raw buffer access
    T* logitsBuf = logits->bufferAsT<T>();
    auto logitsStrides = logits->stridesOf();

    // The op accepts INT32 and INT64 ids; widen from the buffer's own type.
    const DataType idsType = inputIds->dataType();
    if (idsType != INT64 && idsType != INT32) {
        THROW_EXCEPTION("applyLogitPenalties: inputIds must be INT32 or INT64");
    }
    const bool idsAreInt64 = idsType == INT64;
    const void* idsBuf = inputIds->buffer();
    auto idsStrides = inputIds->stridesOf();

    // Precompute logits strides
    LongType logitsBatchStride, logitsElemStride, logitsRowOffset;
    if (logitsRank == 1) {
        logitsBatchStride = 0;
        logitsElemStride = logitsStrides[0];
        logitsRowOffset = 0;
    } else if (logitsRank == 2) {
        logitsBatchStride = logitsStrides[0];
        logitsElemStride = logitsStrides[1];
        logitsRowOffset = 0;
    } else {
        logitsBatchStride = logitsStrides[0];
        logitsElemStride = logitsStrides[2];
        logitsRowOffset = (logitsSeqLen - 1) * logitsStrides[1];
    }

    LongType idsBatchStride = 0;
    LongType idsElemStride = 0;
    if (idsRank == 1) {
        idsElemStride = idsStrides[0];
    } else if (idsRank == 2) {
        // A single history row [1, L] is shared by every logits row.
        idsBatchStride = inputIds->sizeAt(0) == 1 ? 0 : idsStrides[0];
        idsElemStride = idsStrides[1];
    }

    using AccT = SamplerAcc<T>;
    const AccT repAcc = static_cast<AccT>(repF);
    const AccT freqAcc = static_cast<AccT>(freqF);
    const AccT presAcc = static_cast<AccT>(presF);

    samplingRunSpinOrParallel_(batch, batch * std::max<LongType>(1, seqLen) * 4, [=](LongType start, LongType stop) {
        static thread_local std::vector<LongType> tlIds;
        for (LongType b = start; b < stop; b++) {
            const LongType logitsBase = b * logitsBatchStride + logitsRowOffset;
            const LongType idsBase = b * idsBatchStride;

            // Collect valid token IDs in a flat reusable buffer, sort, and run-length count (zero node allocs).
            tlIds.clear();
            if (static_cast<LongType>(tlIds.capacity()) < seqLen) {
                tlIds.reserve(static_cast<size_t>(seqLen));
            }
            if (idsAreInt64) {
                const auto* ids64 = static_cast<const LongType*>(idsBuf) + idsBase;
                if (idsElemStride == 1) {
                    for (LongType s = 0; s < seqLen; s++) {
                        const LongType tokenId = ids64[s];
                        if (tokenId >= 0 && tokenId < vocabSize) tlIds.push_back(tokenId);
                    }
                } else {
                    for (LongType s = 0; s < seqLen; s++) {
                        const LongType tokenId = ids64[s * idsElemStride];
                        if (tokenId >= 0 && tokenId < vocabSize) tlIds.push_back(tokenId);
                    }
                }
            } else {
                const auto* ids32 = static_cast<const int*>(idsBuf) + idsBase;
                if (idsElemStride == 1) {
                    for (LongType s = 0; s < seqLen; s++) {
                        const LongType tokenId = static_cast<LongType>(ids32[s]);
                        if (tokenId >= 0 && tokenId < vocabSize) tlIds.push_back(tokenId);
                    }
                } else {
                    for (LongType s = 0; s < seqLen; s++) {
                        const LongType tokenId = static_cast<LongType>(ids32[s * idsElemStride]);
                        if (tokenId >= 0 && tokenId < vocabSize) tlIds.push_back(tokenId);
                    }
                }
            }
            if (tlIds.empty()) continue;

            std::sort(tlIds.begin(), tlIds.end());
            const size_t nValid = tlIds.size();
            size_t idx = 0;
            while (idx < nValid) {
                const LongType tokenId = tlIds[idx];
                size_t next = idx + 1;
                while (next < nValid && tlIds[next] == tokenId) ++next;
                const int count = static_cast<int>(next - idx);
                idx = next;

                const LongType offset = logitsBase + tokenId * logitsElemStride;
                const AccT cur = static_cast<AccT>(logitsBuf[offset]);
                if (tokenSampleIsMasked<T>(cur)) continue;

                const AccT penalized = tokenSamplePenalize(cur, count, repAcc, freqAcc, presAcc);
                logitsBuf[offset] = tokenSampleStorePenalized<T>(penalized);
            }
        }
    });
}

void applyLogitPenalties(NDArray* logits, NDArray* inputIds,
                            double repPenalty, double freqPenalty,
                            double presPenalty, LaunchContext* context) {
    if (repPenalty == 1.0 && freqPenalty == 0.0 && presPenalty == 0.0) return;

    BUILD_SINGLE_SELECTOR(logits->dataType(), applyLogitPenalties_,
                          (logits, inputIds, repPenalty, freqPenalty, presPenalty),
                          SD_FLOAT_TYPES);
}

// ─── Min-P filtering ────────────────────────────────────────────────────────

template <typename T>
static void applyMinPFilter_(NDArray* logits, double minPF) {
    auto rank = logits->rankOf();

    LongType batch = 1;
    LongType vocabSize;
    LongType logitsSeqLen = 1;

    if (rank == 1) {
        vocabSize = logits->sizeAt(0);
    } else if (rank == 2) {
        batch = logits->sizeAt(0);
        vocabSize = logits->sizeAt(1);
    } else {
        batch = logits->sizeAt(0);
        logitsSeqLen = logits->sizeAt(1);
        vocabSize = logits->sizeAt(2);
    }

    T* buf = logits->bufferAsT<T>();
    auto strides = logits->stridesOf();

    LongType batchStride, elemStride, rowOffset;
    if (rank == 1) {
        batchStride = 0;
        elemStride = strides[0];
        rowOffset = 0;
    } else if (rank == 2) {
        batchStride = strides[0];
        elemStride = strides[1];
        rowOffset = 0;
    } else {
        batchStride = strides[0];
        elemStride = strides[2];
        rowOffset = (logitsSeqLen - 1) * strides[1];
    }

    using AccT = SamplerAcc<T>;
    const AccT logMinP = tokenSampleMinPLogThreshold<AccT>(minPF);
    const T sentinel = static_cast<T>(-sd::DataTypeUtils::maskSentinelOrMax<T>());

    if (batch == 1 && vocabSize >= 16384) {
        T* row = buf + rowOffset;
        constexpr LongType kChunk = 4096;
        const LongType numChunks = (vocabSize + kChunk - 1) / kChunk;
        std::vector<AccT> chunkMax(static_cast<size_t>(numChunks), -std::numeric_limits<AccT>::max());
        AccT* chunkMaxPtr = chunkMax.data();

        samplingRunSpinOrParallel_(numChunks, vocabSize, [=](LongType cStart, LongType cStop) {
            for (LongType c = cStart; c < cStop; ++c) {
                const LongType vStart = c * kChunk;
                const LongType vEnd = std::min(vocabSize, vStart + kChunk);
                AccT localMax = -std::numeric_limits<AccT>::max();
                if (elemStride == 1) {
                    for (LongType v = vStart; v < vEnd; ++v) {
                        const AccT val = static_cast<AccT>(row[v]);
                        if (val > localMax) localMax = val;
                    }
                } else {
                    for (LongType v = vStart; v < vEnd; ++v) {
                        const AccT val = static_cast<AccT>(row[v * elemStride]);
                        if (val > localMax) localMax = val;
                    }
                }
                chunkMaxPtr[c] = localMax;
            }
        });
        AccT rowMax = -std::numeric_limits<AccT>::max();
        for (LongType c = 0; c < numChunks; ++c) {
            if (chunkMaxPtr[c] > rowMax) rowMax = chunkMaxPtr[c];
        }

        samplingRunSpinOrParallel_(numChunks, vocabSize, [=](LongType cStart, LongType cStop) {
            for (LongType c = cStart; c < cStop; ++c) {
                const LongType vStart = c * kChunk;
                const LongType vEnd = std::min(vocabSize, vStart + kChunk);
                if (elemStride == 1) {
                    for (LongType v = vStart; v < vEnd; ++v) {
                        const AccT val = static_cast<AccT>(row[v]);
                        if (!tokenSampleMinPKeeps(val, rowMax, logMinP)) row[v] = sentinel;
                    }
                } else {
                    for (LongType v = vStart; v < vEnd; ++v) {
                        const LongType offset = v * elemStride;
                        const AccT val = static_cast<AccT>(row[offset]);
                        if (!tokenSampleMinPKeeps(val, rowMax, logMinP)) row[offset] = sentinel;
                    }
                }
            }
        });
        return;
    }

    samplingRunSpinOrParallel_(batch, batch * vocabSize * 2, [=](LongType start, LongType stop) {
        for (LongType b = start; b < stop; b++) {
            T* row = buf + b * batchStride + rowOffset;
            AccT rowMax = -std::numeric_limits<AccT>::max();
            if (elemStride == 1) {
                for (LongType v = 0; v < vocabSize; v++) {
                    const AccT val = static_cast<AccT>(row[v]);
                    if (val > rowMax) rowMax = val;
                }
                for (LongType v = 0; v < vocabSize; v++) {
                    const AccT val = static_cast<AccT>(row[v]);
                    if (!tokenSampleMinPKeeps(val, rowMax, logMinP)) row[v] = sentinel;
                }
            } else {
                for (LongType v = 0; v < vocabSize; v++) {
                    const AccT val = static_cast<AccT>(row[v * elemStride]);
                    if (val > rowMax) rowMax = val;
                }
                for (LongType v = 0; v < vocabSize; v++) {
                    const LongType offset = v * elemStride;
                    const AccT val = static_cast<AccT>(row[offset]);
                    if (!tokenSampleMinPKeeps(val, rowMax, logMinP)) row[offset] = sentinel;
                }
            }
        }
    });
}

void applyMinPFilter(NDArray* logits, double minP, LaunchContext* context) {
    if (minP <= 0.0) return;

    BUILD_SINGLE_SELECTOR(logits->dataType(), applyMinPFilter_,
                          (logits, minP),
                          SD_FLOAT_TYPES);
}

// ─── Typical-p (entropy-deviation) filtering ────────────────────────────────
//
// Meister et al. 2023 "Locally Typical Sampling" semantics:
//   H = -sum_i p_i log(p_i)
//   deviation_i = |-log(p_i) - H|
//   Sort by deviation ascending; accumulate cumulative probability
//   until >= typicalP; mask remaining tokens to -inf.
//
// CPU: exact sort over (deviation, index) pairs — O(V log V).

template <typename T>
static void applyTypicalPFilter_(NDArray* logits, double typicalPF) {
    auto rank = logits->rankOf();

    LongType batch = 1;
    LongType vocabSize;
    LongType logitsSeqLen = 1;

    if (rank == 1) {
        vocabSize = logits->sizeAt(0);
    } else if (rank == 2) {
        batch = logits->sizeAt(0);
        vocabSize = logits->sizeAt(1);
    } else {
        batch = logits->sizeAt(0);
        logitsSeqLen = logits->sizeAt(1);
        vocabSize = logits->sizeAt(2);
    }

    T* buf = logits->bufferAsT<T>();
    auto strides = logits->stridesOf();

    LongType batchStride, elemStride, rowOffset;
    if (rank == 1) {
        batchStride = 0;
        elemStride = strides[0];
        rowOffset = 0;
    } else if (rank == 2) {
        batchStride = strides[0];
        elemStride = strides[1];
        rowOffset = 0;
    } else {
        batchStride = strides[0];
        elemStride = strides[2];
        rowOffset = (logitsSeqLen - 1) * strides[1];
    }

    using AccT = SamplerAcc<T>;
    const AccT zero = static_cast<AccT>(0.0);
    const AccT typicalPAcc = static_cast<AccT>(typicalPF);
    const T sentinel = static_cast<T>(-sd::DataTypeUtils::maskSentinelOrMax<T>());

    samplingRunSpinOrParallel_(batch, batch * vocabSize * 16, [=](LongType start, LongType stop) {
        struct DevProb {
            AccT dev;
            AccT prob;
        };
        static thread_local std::vector<AccT> tlProbs;
        static thread_local std::vector<AccT> tlNegLogP;
        static thread_local std::vector<char> tlMasked;
        static thread_local std::vector<std::pair<AccT, LongType>> tlDevs;
        static thread_local std::vector<DevProb> tlDevProbs;
        if (static_cast<LongType>(tlProbs.size()) < vocabSize) {
            tlProbs.resize(static_cast<size_t>(vocabSize));
            tlNegLogP.resize(static_cast<size_t>(vocabSize));
            tlMasked.resize(static_cast<size_t>(vocabSize));
            if (vocabSize <= 512) {
                tlDevs.resize(static_cast<size_t>(vocabSize));
            }
        }
        AccT* probs = tlProbs.data();
        AccT* negLogPs = tlNegLogP.data();
        char* masked = tlMasked.data();

        for (LongType b = start; b < stop; b++) {
            T* row = buf + b * batchStride + rowOffset;

            AccT rowMax = -std::numeric_limits<AccT>::max();
            if (elemStride == 1) {
                for (LongType v = 0; v < vocabSize; v++) {
                    const AccT val = static_cast<AccT>(row[v]);
                    if (val > rowMax) rowMax = val;
                }
            } else {
                for (LongType v = 0; v < vocabSize; v++) {
                    const AccT val = static_cast<AccT>(row[v * elemStride]);
                    if (val > rowMax) rowMax = val;
                }
            }

            AccT sumExp = zero;
            if (elemStride == 1) {
                for (LongType v = 0; v < vocabSize; v++) {
                    const AccT val = static_cast<AccT>(row[v]);
                    const char m = tokenSampleIsMasked<T>(val) ? 1 : 0;
                    masked[v] = m;
                    const AccT e = m ? zero : sd::math::sd_exp<AccT, AccT>(val - rowMax);
                    probs[v] = e;
                    sumExp += e;
                }
            } else {
                for (LongType v = 0; v < vocabSize; v++) {
                    const AccT val = static_cast<AccT>(row[v * elemStride]);
                    const char m = tokenSampleIsMasked<T>(val) ? 1 : 0;
                    masked[v] = m;
                    const AccT e = m ? zero : sd::math::sd_exp<AccT, AccT>(val - rowMax);
                    probs[v] = e;
                    sumExp += e;
                }
            }
            for (LongType v = 0; v < vocabSize; v++) {
                if (!masked[v]) probs[v] /= sumExp;
            }

            // Pass 2: compute sd_log(p) ONCE per positive probability, caching -log(p) for Pass 3 (0-ULP identical).
            AccT entropy = zero;
            const AccT maxVal = std::numeric_limits<AccT>::max();
            for (LongType v = 0; v < vocabSize; v++) {
                const AccT p = probs[v];
                if (p > zero) {
                    const AccT logP = sd::math::sd_log<AccT, AccT>(p);
                    entropy -= p * logP;
                    negLogPs[v] = -logP;
                } else {
                    negLogPs[v] = maxVal;
                }
            }

            if (vocabSize <= 512) {
                if (static_cast<LongType>(tlDevs.size()) < vocabSize) {
                    tlDevs.resize(static_cast<size_t>(vocabSize));
                }
                auto* devs = tlDevs.data();
                // Pass 3: deviation = |(-log p_i) - H|; sort ascending by deviation
                for (LongType v = 0; v < vocabSize; v++) {
                    devs[v] = {std::abs(negLogPs[v] - entropy), v};
                }
                std::sort(devs, devs + vocabSize,
                          [](const std::pair<AccT, LongType>& a,
                             const std::pair<AccT, LongType>& b) {
                              return a.first < b.first;
                          });

                // Pass 4: accumulate probability along sorted order; find cutoff
                AccT cumProb = zero;
                LongType cutoff = vocabSize;
                for (LongType k = 0; k < vocabSize; k++) {
                    cumProb += probs[devs[k].second];
                    if (cumProb >= typicalPAcc) {
                        cutoff = k + 1;
                        break;
                    }
                }

                if (cutoff > 0 && cutoff < vocabSize) {
                    const AccT cutDev = devs[cutoff - 1].first;
                    while (cutoff < vocabSize && devs[cutoff].first <= cutDev + static_cast<AccT>(1e-6)) cutoff++;
                }

                // Pass 5: mask beyond cutoff and non-positive probabilities
                if (elemStride == 1) {
                    for (LongType k = cutoff; k < vocabSize; k++) {
                        row[devs[k].second] = sentinel;
                    }
                    for (LongType v = 0; v < vocabSize; v++) {
                        if (!(probs[v] > zero)) row[v] = sentinel;
                    }
                } else {
                    for (LongType k = cutoff; k < vocabSize; k++) {
                        row[devs[k].second * elemStride] = sentinel;
                    }
                    for (LongType v = 0; v < vocabSize; v++) {
                        if (!(probs[v] > zero)) row[v * elemStride] = sentinel;
                    }
                }
            } else {
                // O(V) 3-way Dutch-flag weighted quickselect over positive-probability (dev, prob) pairs.
                tlDevProbs.clear();
                AccT totalPosProb = zero;
                for (LongType v = 0; v < vocabSize; v++) {
                    const AccT p = probs[v];
                    if (p > zero) {
                        tlDevProbs.push_back({std::abs(negLogPs[v] - entropy), p});
                        totalPosProb += p;
                    }
                }

                const LongType nPos = static_cast<LongType>(tlDevProbs.size());
                if (nPos == 0) {
                    if (elemStride == 1) {
                        for (LongType v = 0; v < vocabSize; v++) row[v] = sentinel;
                    } else {
                        for (LongType v = 0; v < vocabSize; v++) row[v * elemStride] = sentinel;
                    }
                    continue;
                }

                bool hasCutoff = false;
                AccT cutDev = zero;
                if (totalPosProb >= typicalPAcc) {
                    DevProb* arr = tlDevProbs.data();
                    LongType lo = 0;
                    LongType hi = nPos;
                    AccT prefixSum = zero;
                    while (lo < hi) {
                        const LongType mid = lo + ((hi - lo) >> 1);
                        AccT a = arr[lo].dev;
                        AccT bVal = arr[mid].dev;
                        AccT c = arr[hi - 1].dev;
                        // Median-of-3 pivot
                        AccT pivot;
                        if (a < bVal) {
                            pivot = (bVal < c) ? bVal : ((a < c) ? c : a);
                        } else {
                            pivot = (a < c) ? a : ((bVal < c) ? c : bVal);
                        }

                        LongType lt = lo;
                        LongType i = lo;
                        LongType gt = hi;
                        AccT ltSum = zero;
                        AccT eqSum = zero;
                        while (i < gt) {
                            const AccT d = arr[i].dev;
                            if (d < pivot) {
                                ltSum += arr[i].prob;
                                std::swap(arr[lt], arr[i]);
                                lt++;
                                i++;
                            } else if (d > pivot) {
                                gt--;
                                std::swap(arr[i], arr[gt]);
                            } else {
                                eqSum += arr[i].prob;
                                i++;
                            }
                        }

                        if (prefixSum + ltSum >= typicalPAcc) {
                            hi = lt;
                        } else if (prefixSum + ltSum + eqSum >= typicalPAcc) {
                            cutDev = pivot;
                            hasCutoff = true;
                            break;
                        } else {
                            prefixSum += ltSum + eqSum;
                            lo = gt;
                        }
                    }
                }

                if (hasCutoff) {
                    const AccT cutLimit = cutDev + static_cast<AccT>(1e-6);
                    if (elemStride == 1) {
                        for (LongType v = 0; v < vocabSize; v++) {
                            if (!(probs[v] > zero) || std::abs(negLogPs[v] - entropy) > cutLimit) {
                                row[v] = sentinel;
                            }
                        }
                    } else {
                        for (LongType v = 0; v < vocabSize; v++) {
                            if (!(probs[v] > zero) || std::abs(negLogPs[v] - entropy) > cutLimit) {
                                row[v * elemStride] = sentinel;
                            }
                        }
                    }
                } else {
                    if (elemStride == 1) {
                        for (LongType v = 0; v < vocabSize; v++) {
                            if (!(probs[v] > zero)) row[v] = sentinel;
                        }
                    } else {
                        for (LongType v = 0; v < vocabSize; v++) {
                            if (!(probs[v] > zero)) row[v * elemStride] = sentinel;
                        }
                    }
                }
            }
        }
    });
}

void applyTypicalPFilter(NDArray* logits, double typicalP, LaunchContext* context) {
    // typicalP >= 1.0 is a no-op; <= 0 is invalid (caller guards)
    if (typicalP >= 1.0 || typicalP <= 0.0) return;

    BUILD_SINGLE_SELECTOR(logits->dataType(), applyTypicalPFilter_,
                          (logits, typicalP),
                          SD_FLOAT_TYPES);
}

// ─── XTC (Exclude Top Choices) filtering ────────────────────────────────────
//
// Reference: omlx/utils/sampling.py apply_xtc (ztc_special_tokens not supported
// here — handled by callers suppressing special tokens before this filter).
//
// With probability xtcProbability: among tokens with softmax prob >= xtcThreshold,
// if there are >= 2 such tokens, keep only the LOWEST-probability one (mask the rest).
// Tie-breaking: lowest index among equal probabilities is kept (stable argmin).
//
// RNG for the apply/skip decision: the shared token-sampling draw
// (tokenSampleUniform, draw index kTokenSampleDrawXtcGate), bit-identical to
// CUDA and the Vulkan sampler kernels — see token_sample_semantics.h.

template <typename T>
static void applyXtcFilter_(NDArray* logits, double xtcProbF, double xtcThrF,
                              LongType rootSeed, LongType batchOffset) {
    auto rank = logits->rankOf();

    LongType batch = 1;
    LongType vocabSize;
    LongType logitsSeqLen = 1;

    if (rank == 1) {
        vocabSize = logits->sizeAt(0);
    } else if (rank == 2) {
        batch = logits->sizeAt(0);
        vocabSize = logits->sizeAt(1);
    } else {
        batch = logits->sizeAt(0);
        logitsSeqLen = logits->sizeAt(1);
        vocabSize = logits->sizeAt(2);
    }

    T* buf = logits->bufferAsT<T>();
    auto strides = logits->stridesOf();

    LongType batchStride, elemStride, rowOffset;
    if (rank == 1) {
        batchStride = 0;
        elemStride = strides[0];
        rowOffset = 0;
    } else if (rank == 2) {
        batchStride = strides[0];
        elemStride = strides[1];
        rowOffset = 0;
    } else {
        batchStride = strides[0];
        elemStride = strides[2];
        rowOffset = (logitsSeqLen - 1) * strides[1];
    }

    using AccT = SamplerAcc<T>;
    const AccT xtcProbAcc = static_cast<AccT>(xtcProbF);
    const AccT xtcThr = static_cast<AccT>(xtcThrF);
    const T sentinel = static_cast<T>(-sd::DataTypeUtils::maskSentinelOrMax<T>());

    samplingRunSpinOrParallel_(batch, batch * vocabSize * 12, [=](LongType start, LongType stop) {
        static thread_local std::vector<AccT> tlExp;
        static thread_local std::vector<char> tlMasked;
        static thread_local std::vector<LongType> tlQualIdx;
        if (static_cast<LongType>(tlExp.size()) < vocabSize) {
            tlExp.resize(static_cast<size_t>(vocabSize));
            tlMasked.resize(static_cast<size_t>(vocabSize));
        }
        AccT* expVals = tlExp.data();
        char* masked = tlMasked.data();

        for (LongType b = start; b < stop; b++) {
            const float u = tokenSampleUniform(rootSeed, b + batchOffset, kTokenSampleDrawXtcGate);
            if (!tokenSampleXtcFires(static_cast<AccT>(u), xtcProbAcc)) {
                continue;
            }

            T* row = buf + b * batchStride + rowOffset;

            AccT rowMax = -std::numeric_limits<AccT>::max();
            if (elemStride == 1) {
                for (LongType v = 0; v < vocabSize; v++) {
                    const AccT val = static_cast<AccT>(row[v]);
                    if (val > rowMax) rowMax = val;
                }
            } else {
                for (LongType v = 0; v < vocabSize; v++) {
                    const AccT val = static_cast<AccT>(row[v * elemStride]);
                    if (val > rowMax) rowMax = val;
                }
            }

            // Compute sd_exp(val - rowMax) ONCE per unmasked column (3x fewer exp() calls, 0-ULP identical).
            AccT sumExp = static_cast<AccT>(0.0);
            if (elemStride == 1) {
                for (LongType v = 0; v < vocabSize; v++) {
                    const AccT val = static_cast<AccT>(row[v]);
                    const char m = tokenSampleIsMasked<T>(val) ? 1 : 0;
                    masked[v] = m;
                    if (!m) {
                        const AccT e = sd::math::sd_exp<AccT, AccT>(val - rowMax);
                        expVals[v] = e;
                        sumExp += e;
                    }
                }
            } else {
                for (LongType v = 0; v < vocabSize; v++) {
                    const AccT val = static_cast<AccT>(row[v * elemStride]);
                    const char m = tokenSampleIsMasked<T>(val) ? 1 : 0;
                    masked[v] = m;
                    if (!m) {
                        const AccT e = sd::math::sd_exp<AccT, AccT>(val - rowMax);
                        expVals[v] = e;
                        sumExp += e;
                    }
                }
            }

            // Collect qualifying token indices (p >= xtcThr) in Pass 2 so Pass 3 touches ONLY qualifying tokens.
            tlQualIdx.clear();
            AccT minP = std::numeric_limits<AccT>::max();
            LongType minIdx = vocabSize;
            for (LongType v = 0; v < vocabSize; v++) {
                if (masked[v]) continue;
                const AccT p = expVals[v] / sumExp;
                if (p >= xtcThr) {
                    tlQualIdx.push_back(v);
                    if (tokenSampleXtcTakeOther<AccT>(minP, minIdx, p, v, vocabSize)) {
                        minP = p;
                        minIdx = v;
                    }
                }
            }

            if (tlQualIdx.size() < 2) continue;

            if (elemStride == 1) {
                for (LongType v : tlQualIdx) {
                    if (v != minIdx) row[v] = sentinel;
                }
            } else {
                for (LongType v : tlQualIdx) {
                    if (v != minIdx) row[v * elemStride] = sentinel;
                }
            }
        }
    });
}

// rng is the op's generator or nullptr. Resolved once per call (never per
// row): seed<=0 draws the root from the op's generator when it has one
// (ADR 0126), else asks for a nondeterministic stream via RandomGenerator's
// own time-based root.
static void applyXtcFilterWith(NDArray* logits, double xtcProbability, double xtcThreshold,
                               LongType seed, graph::RandomGenerator* rng) {
    if (xtcProbability <= 0.0) return;

    const bool contextRoot = seed <= 0 && rng != nullptr;
    const LongType rootSeed = contextRoot ? tokenSampleContextRoot(*rng) : resolveTokenSampleSeed(seed);

    BUILD_SINGLE_SELECTOR(logits->dataType(), applyXtcFilter_,
                          (logits, xtcProbability, xtcThreshold,
                           rootSeed, static_cast<LongType>(0)),
                          SD_FLOAT_TYPES);
    // The generator advances only once the filter has run, so a call that throws leaves it as it was.
    if (contextRoot) rng->rewindH(kTokenSampleContextSteps);
}

void applyXtcFilter(NDArray* logits, double xtcProbability, double xtcThreshold,
                    LongType seed, LaunchContext* context) {
    applyXtcFilterWith(logits, xtcProbability, xtcThreshold, seed, nullptr);
}

void applyXtcFilter(NDArray* logits, double xtcProbability, double xtcThreshold,
                    LongType seed, graph::RandomGenerator& rng, LaunchContext* context) {
    applyXtcFilterWith(logits, xtcProbability, xtcThreshold, seed, &rng);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
