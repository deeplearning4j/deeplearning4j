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
#include <system/openmp_pragmas.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <unordered_map>
#include <vector>
#include <cfloat>

namespace sd {
namespace ops {
namespace helpers {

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

    auto func = PRAGMA_THREADS_FOR {
        for (auto b = start; b < stop; b++) {
            LongType logitsBase = b * logitsBatchStride + logitsRowOffset;
            LongType idsBase = b * idsBatchStride;

            // Count token frequencies from input IDs
            std::unordered_map<LongType, int> tokenCounts;
            for (LongType s = 0; s < seqLen; s++) {
                const LongType idOffset = idsBase + s * idsElemStride;
                LongType tokenId = idsAreInt64
                                       ? static_cast<const LongType*>(idsBuf)[idOffset]
                                       : static_cast<LongType>(static_cast<const int*>(idsBuf)[idOffset]);
                if (tokenId >= 0 && tokenId < vocabSize) {
                    tokenCounts[tokenId]++;
                }
            }

            // Apply penalties to each seen token
            for (auto& pair : tokenCounts) {
                LongType tokenId = pair.first;
                int count = pair.second;

                LongType offset = logitsBase + tokenId * logitsElemStride;
                using AccT = SamplerAcc<T>;
                // A masked column (tokenSampleIsMasked) stays masked: left
                // untouched, as on CUDA and Vulkan.
                if (tokenSampleIsMasked<T>(static_cast<AccT>(logitsBuf[offset]))) continue;
                AccT logit = static_cast<AccT>(logitsBuf[offset]);

                // Saturating penalty arithmetic (in AccT -- double for T=double,
                // float otherwise, matching CUDA's AccType<T>) and a store
                // clamped to T's finite unmasked range: a finite unmasked logit
                // stays finite and unmasked (no +-inf, NaN or half/bfloat16
                // sentinel), as on CUDA and Vulkan.
                logit = tokenSamplePenalize(logit, count, static_cast<AccT>(repF),
                                            static_cast<AccT>(freqF), static_cast<AccT>(presF));

                logitsBuf[offset] = tokenSampleStorePenalized<T>(logit);
            }
        }
    };

    samediff::Threads::parallel_tad(func, 0, batch);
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

    auto func = PRAGMA_THREADS_FOR {
        for (auto b = start; b < stop; b++) {
            LongType base = b * batchStride + rowOffset;

            // Pass 1: row max in AccT (`val > max` from -max<AccT>, CUDA
            // minPFilterKernel).
            using AccT = SamplerAcc<T>;
            AccT rowMax = -std::numeric_limits<AccT>::max();
            for (LongType v = 0; v < vocabSize; v++) {
                AccT val = static_cast<AccT>(buf[base + v * elemStride]);
                if (val > rowMax) rowMax = val;
            }

            // Pass 2 (log-space, exact on every backend): keep iff
            // (logit - rowMax) >= log(minP) — see tokenSampleMinPKeeps, now in
            // AccT (double for T=double, matching CUDA's AccType<T>). No
            // exp()/sum needed, since maxProb = 1/sumExp makes the exp-space
            // threshold minP*maxProb*sumExp collapse to minP itself.
            const AccT logMinP = tokenSampleMinPLogThreshold<AccT>(minPF);

            // A masked column fails the compare (or, in an all-masked row,
            // keeps its masked value), so min-p never unmasks it.
            for (LongType v = 0; v < vocabSize; v++) {
                LongType offset = base + v * elemStride;
                AccT val = static_cast<AccT>(buf[offset]);
                if (!tokenSampleMinPKeeps(val, rowMax, logMinP)) {
                    buf[offset] = static_cast<T>(-sd::DataTypeUtils::maskSentinelOrMax<T>());
                }
            }
        }
    };

    samediff::Threads::parallel_tad(func, 0, batch);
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

    auto func = PRAGMA_THREADS_FOR {
        for (auto b = start; b < stop; b++) {
            LongType base = b * batchStride + rowOffset;

            // Per-element math is CUDA typicalPFilterKernel's, in its AccT:
            //   rowMax: `val > max` from -max<AccT>;
            //   p = sd_exp(val - rowMax) / sumExp, EXACTLY 0 for a masked column
            //       (tokenSampleIsMasked; never sd_exp's clamped exp(-88));
            //   H = -sum_{p > 0} p * sd_log(p);
            //   dev = |negLogP - H|, negLogP = p > 0 ? -sd_log(p) : max<AccT>;
            //   typicalP and the 1e-6 tie epsilon widened to AccT.
            using AccT = SamplerAcc<T>;
            const AccT zero = static_cast<AccT>(0.0);
            const AccT typicalPAcc = static_cast<AccT>(typicalPF);

            AccT rowMax = -std::numeric_limits<AccT>::max();
            for (LongType v = 0; v < vocabSize; v++) {
                AccT val = static_cast<AccT>(buf[base + v * elemStride]);
                if (val > rowMax) rowMax = val;
            }
            std::vector<AccT> probs(vocabSize);
            std::vector<char> masked(vocabSize);
            AccT sumExp = zero;
            for (LongType v = 0; v < vocabSize; v++) {
                const AccT val = static_cast<AccT>(buf[base + v * elemStride]);
                masked[v] = tokenSampleIsMasked<T>(val) ? 1 : 0;
                probs[v] = masked[v] ? zero : sd::math::sd_exp<AccT, AccT>(val - rowMax);
                sumExp += probs[v];
            }
            // An all-masked row has sumExp == 0 and every p stays 0.
            for (LongType v = 0; v < vocabSize; v++) {
                if (!masked[v]) probs[v] /= sumExp;
            }

            // Pass 2: entropy H = -sum p_i log(p_i) over p_i > 0
            AccT entropy = zero;
            for (LongType v = 0; v < vocabSize; v++) {
                const AccT p = probs[v];
                if (p > zero) entropy -= p * sd::math::sd_log<AccT, AccT>(p);
            }

            // Pass 3: deviation = |(-log p_i) - H|; sort ascending by deviation
            std::vector<std::pair<AccT, LongType>> devs(vocabSize);
            for (LongType v = 0; v < vocabSize; v++) {
                const AccT p = probs[v];
                const AccT negLogP = p > zero ? -sd::math::sd_log<AccT, AccT>(p)
                                              : std::numeric_limits<AccT>::max();
                devs[v] = {std::abs(negLogP - entropy), v};
            }
            std::sort(devs.begin(), devs.end(),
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

            // Pass 4b: tie-inclusive cutoff. Tokens whose deviation is numerically equal
            // to the last included token's are equally typical — excluding them by sort
            // order would be arbitrary and diverge from the CUDA threshold kernel, which
            // always includes whole deviation classes. 1e-6 absorbs float noise in
            // -log(p) - H for identical probabilities.
            if (cutoff > 0 && cutoff < vocabSize) {
                AccT cutDev = devs[cutoff - 1].first;
                while (cutoff < vocabSize && devs[cutoff].first <= cutDev + static_cast<AccT>(1e-6)) cutoff++;
            }

            // Pass 5: mask all tokens beyond the cutoff, and every column whose
            // probability is not positive: CUDA's phase 4 drops those by construction
            // (their deviation max<AccT> - H exceeds every threshold in [0, log(V) + 2]).
            // That covers a masked column (p == 0), a p that underflowed to 0, and every
            // column of a row the softmax poisoned (a NaN or +inf logit makes sumExp NaN,
            // so every p is NaN, cumProb never reaches typicalP and the cut never closes).
            const T sentinel = static_cast<T>(-sd::DataTypeUtils::maskSentinelOrMax<T>());
            for (LongType k = cutoff; k < vocabSize; k++) {
                LongType v = devs[k].second;
                buf[base + v * elemStride] = sentinel;
            }
            for (LongType v = 0; v < vocabSize; v++) {
                if (!(probs[v] > zero)) buf[base + v * elemStride] = sentinel;
            }
        }
    };

    samediff::Threads::parallel_tad(func, 0, batch);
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

    auto func = PRAGMA_THREADS_FOR {
        for (auto b = start; b < stop; b++) {
            using AccT = SamplerAcc<T>;

            // Per-batch RNG decision: the shared gate draw, identical across
            // CPU, CUDA and Vulkan for the same rootSeed/row. The draw itself
            // stays the float Philox output (RNG word-width contract); only
            // the compare against xtcProbF widens to AccT for T=double.
            const float u = tokenSampleUniform(rootSeed, b + batchOffset, kTokenSampleDrawXtcGate);

            if (!tokenSampleXtcFires(static_cast<AccT>(u), static_cast<AccT>(xtcProbF))) {
                // Skip XTC for this batch element
                continue;
            }

            LongType base = b * batchStride + rowOffset;

            // Softmax probabilities in CUDA xtcFilterKernel's AccT: rowMax
            // `val > max` from -max<AccT>, sumExp, p = sd_exp(val - rowMax) /
            // sumExp, xtcThr = (AccT)xtcThreshold. A masked column
            // (tokenSampleIsMasked) weighs EXACTLY 0 and never qualifies, even
            // for a threshold <= 0, so it is neither the survivor nor counted.
            const AccT xtcThr = static_cast<AccT>(xtcThrF);
            AccT rowMax = -std::numeric_limits<AccT>::max();
            for (LongType v = 0; v < vocabSize; v++) {
                AccT val = static_cast<AccT>(buf[base + v * elemStride]);
                if (val > rowMax) rowMax = val;
            }
            AccT sumExp = static_cast<AccT>(0.0);
            for (LongType v = 0; v < vocabSize; v++) {
                const AccT val = static_cast<AccT>(buf[base + v * elemStride]);
                if (!tokenSampleIsMasked<T>(val)) sumExp += sd::math::sd_exp<AccT, AccT>(val - rowMax);
            }
            // p of an unmasked column; the caller has excluded masked ones.
            auto probOf = [&](LongType v) {
                return sd::math::sd_exp<AccT, AccT>(static_cast<AccT>(buf[base + v * elemStride]) - rowMax) /
                       sumExp;
            };
            auto maskedAt = [&](LongType v) {
                return tokenSampleIsMasked<T>(static_cast<AccT>(buf[base + v * elemStride]));
            };

            // Find tokens with p >= xtcThr and track the argmin-probability one
            // (probability, index) argmin via the shared tokenSampleXtcTakeOther:
            // the ascending scan and CUDA/Vulkan's tree agree on the survivor.
            AccT minP = std::numeric_limits<AccT>::max();
            LongType minIdx = vocabSize;  // absent: never wins
            int countAbove = 0;
            for (LongType v = 0; v < vocabSize; v++) {
                if (maskedAt(v)) continue;
                const AccT p = probOf(v);
                if (p >= xtcThr) {
                    countAbove++;
                    if (tokenSampleXtcTakeOther<AccT>(minP, minIdx, p, v, vocabSize)) {
                        minP = p;
                        minIdx = v;
                    }
                }
            }

            // Need >= 2 qualifying tokens to apply XTC (otherwise no diversity to gain)
            if (countAbove < 2) continue;

            // Mask all qualifying tokens EXCEPT the lowest-probability one
            for (LongType v = 0; v < vocabSize; v++) {
                if (v == static_cast<LongType>(minIdx) || maskedAt(v)) continue;
                if (probOf(v) >= xtcThr) {
                    buf[base + v * elemStride] = static_cast<T>(-sd::DataTypeUtils::maskSentinelOrMax<T>());
                }
            }
        }
    };

    samediff::Threads::parallel_tad(func, 0, batch);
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
