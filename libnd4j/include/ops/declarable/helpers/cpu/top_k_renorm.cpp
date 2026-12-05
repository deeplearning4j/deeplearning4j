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
#include <system/op_boilerplate.h>
#include <algorithm>
#include <limits>
#include <numeric>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

// exp(val - rowMax), the softmax weight of a logit of storage type T. A logit at the dtype's mask sentinel (-inf for
// float/double, the finite -65504 for half, -max for bfloat16: the value every sampler filter stage stores into a masked
// column, tokenSampleIsSentinel) under a maximum that is not itself masked weighs exactly 0: sd_exp clamps its argument
// to [-88, 88] and would give it exp(-88) (the CUDA helper's renormWeight is the same rule). A NaN is not at the sentinel
// and propagates through the softmax (ADR-0182).
template <typename T, typename AccT>
static inline AccT renormWeight(AccT val, AccT rowMax) {
    if (tokenSampleIsSentinel<T, AccT>(val) && !tokenSampleIsSentinel<T, AccT>(rowMax)) return static_cast<AccT>(0);
    return sd::math::sd_exp<AccT, AccT>(val - rowMax);
}

// The softmax maximum of one logits row, and whether the row has a candidate at all: a column above the dtype's mask
// sentinel. A NaN column is above it (it is no sentinel and propagates through the softmax, ADR-0182), so only a row whose
// every column is masked has none. NaN never exceeds the maximum, which stays -inf for a row of NaNs.
//
// A row without a candidate has no maximum to subtract and no probability to give. The softmax used to fall out of its
// arithmetic differently per dtype: float/double formed (-inf) - (-inf) = NaN, half/bfloat16 (finite sentinel) formed
// 0 -> exp(0) = 1 per column, a uniform row of probabilities for tokens that were all masked. One rule for every dtype
// (ADR-0182, "Renormalization of an all-masked row"): the row is NaN in every column, the way ADR-0182 reports a result that
// has no candidate where there is no token id to return one through. The CUDA helper's rowProbabilities is the same rule.
template <typename T, typename AccT>
static inline bool renormRowMax(NDArray* logits, LongType b, LongType vocabSize, AccT* maxLogit) {
    const bool rank1 = logits->rankOf() == 1;
    AccT maxValue = -std::numeric_limits<AccT>::infinity();
    bool hasCandidate = false;
    for (LongType v = 0; v < vocabSize; v++) {
        AccT val = static_cast<AccT>(rank1 ? logits->e<T>(v) : logits->e<T>(b, v));
        if (val > maxValue) maxValue = val;
        if (!tokenSampleIsSentinel<T, AccT>(val)) hasCandidate = true;
    }
    *maxLogit = maxValue;
    return hasCandidate;
}

// The output row of a row without a candidate: NaN in every column, in the output's own type.
template <typename AccT>
static inline void renormWriteNoCandidateRow(NDArray* output, LongType b, LongType vocabSize) {
    const AccT nan = DataTypeUtils::nanOrZero<AccT>();
    const bool rank1 = output->rankOf() == 1;
    for (LongType v = 0; v < vocabSize; v++) {
        if (rank1) {
            output->p(v, nan);
        } else {
            output->p(b, v, nan);
        }
    }
}

template <typename T>
static void topKRenorm_(LaunchContext* context, NDArray* logits, NDArray* output, int k) {
    // A row is computed in AccT (double for double logits, float for the narrower float types), the
    // accumulator helpers/cuda/top_k_renorm.cu uses, and cast once when it is stored.
    using AccT = typename simdOps::AggregateType<T>::type;
    auto rank = logits->rankOf();
    LongType batch = 1;
    LongType vocabSize;

    if (rank == 1) {
        vocabSize = logits->sizeAt(0);
    } else {
        batch = logits->sizeAt(0);
        vocabSize = logits->sizeAt(1);
    }

    if (k <= 0 || k >= vocabSize) {
        // No filtering needed — just softmax
        auto softmaxRows = PRAGMA_THREADS_FOR {
        for (auto b = start; b < stop; b++) {
            AccT maxLogit;
            if (!renormRowMax<T, AccT>(logits, b, vocabSize, &maxLogit)) {
                renormWriteNoCandidateRow<AccT>(output, b, vocabSize);
                continue;
            }
            AccT sumExp = static_cast<AccT>(0);
            for (LongType v = 0; v < vocabSize; v++) {
                AccT val = static_cast<AccT>((rank == 1) ? logits->e<T>(v) : logits->e<T>(b, v));
                AccT prob = renormWeight<T, AccT>(val, maxLogit);
                sumExp += prob;
            }
            for (LongType v = 0; v < vocabSize; v++) {
                AccT val = static_cast<AccT>((rank == 1) ? logits->e<T>(v) : logits->e<T>(b, v));
                AccT prob = renormWeight<T, AccT>(val, maxLogit) / sumExp;
                if (rank == 1) {
                    output->p(v, prob);
                } else {
                    output->p(b, v, prob);
                }
            }
        }
        };
        samediff::Threads::parallel_tad(softmaxRows, 0, batch);
        return;
    }

    auto filteredRows = PRAGMA_THREADS_FOR {
    for (auto b = start; b < stop; b++) {
        // Step 1: Compute softmax probabilities
        AccT maxLogit;
        if (!renormRowMax<T, AccT>(logits, b, vocabSize, &maxLogit)) {
            renormWriteNoCandidateRow<AccT>(output, b, vocabSize);
            continue;
        }
        std::vector<AccT> probs(vocabSize);
        AccT sumExp = static_cast<AccT>(0);
        for (LongType v = 0; v < vocabSize; v++) {
            AccT val = static_cast<AccT>((rank == 1) ? logits->e<T>(v) : logits->e<T>(b, v));
            probs[v] = renormWeight<T, AccT>(val, maxLogit);
            sumExp += probs[v];
        }
        PRAGMA_OMP_SIMD
        for (LongType v = 0; v < vocabSize; v++) {
            probs[v] /= sumExp;
        }

        // Step 2: Find K-th largest probability via partial sort
        std::vector<int> indices(vocabSize);
        std::iota(indices.begin(), indices.end(), 0);
        std::partial_sort(indices.begin(), indices.begin() + k, indices.end(),
                         [&](int a, int b2) { return probs[a] > probs[b2]; });
        AccT threshold = probs[indices[k - 1]];

        // Step 3: Zero probabilities below threshold, renormalize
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

        // Step 4: Write output
        PRAGMA_OMP_SIMD
        for (LongType v = 0; v < vocabSize; v++) {
            if (rank == 1) {
                output->p(v, probs[v]);
            } else {
                output->p(b, v, probs[v]);
            }
        }
    }
    };
    samediff::Threads::parallel_tad(filteredRows, 0, batch);
}

void topKRenorm(LaunchContext* context, NDArray* logits, NDArray* output, int k) {
    BUILD_SINGLE_SELECTOR(logits->dataType(), topKRenorm_, (context, logits, output, k), SD_FLOAT_TYPES);
}

template <typename T>
static void topPRenorm_(LaunchContext* context, NDArray* logits, NDArray* output, double p) {
    // Same accumulator as topKRenorm_.
    using AccT = typename simdOps::AggregateType<T>::type;
    auto rank = logits->rankOf();
    LongType batch = 1;
    LongType vocabSize;

    if (rank == 1) {
        vocabSize = logits->sizeAt(0);
    } else {
        batch = logits->sizeAt(0);
        vocabSize = logits->sizeAt(1);
    }

    auto nucleusRows = PRAGMA_THREADS_FOR {
    for (auto b = start; b < stop; b++) {
        // Step 1: Compute softmax probabilities
        AccT maxLogit;
        if (!renormRowMax<T, AccT>(logits, b, vocabSize, &maxLogit)) {
            renormWriteNoCandidateRow<AccT>(output, b, vocabSize);
            continue;
        }
        std::vector<AccT> probs(vocabSize);
        AccT sumExp = static_cast<AccT>(0);
        for (LongType v = 0; v < vocabSize; v++) {
            AccT val = static_cast<AccT>((rank == 1) ? logits->e<T>(v) : logits->e<T>(b, v));
            probs[v] = renormWeight<T, AccT>(val, maxLogit);
            sumExp += probs[v];
        }
        PRAGMA_OMP_SIMD
        for (LongType v = 0; v < vocabSize; v++) {
            probs[v] /= sumExp;
        }

        // Step 2: Sort by descending probability
        std::vector<int> indices(vocabSize);
        std::iota(indices.begin(), indices.end(), 0);
        std::sort(indices.begin(), indices.end(),
                 [&](int a, int b2) { return probs[a] > probs[b2]; });

        // Step 3: Accumulate until cumulative probability >= p
        AccT cumProb = static_cast<AccT>(0);
        int cutoff = vocabSize;
        for (int k = 0; k < vocabSize; k++) {
            cumProb += probs[indices[k]];
            if (cumProb >= static_cast<AccT>(p)) {
                cutoff = k + 1;
                break;
            }
        }

        // Step 4: Zero the probabilities below the boundary token's. Every token tied with the boundary survives
        // (the cutoff contract of token_sample_semantics.h and of the CUDA kernel): which of several equal
        // probabilities the unstable sort placed before the cutoff must not decide which of them is kept.
        // cutoff >= 1 whenever the row has a token, and a row of no token has nothing to filter.
        if (cutoff >= 1) {
            const AccT boundary = probs[indices[cutoff - 1]];
            PRAGMA_OMP_SIMD
            for (LongType v = 0; v < vocabSize; v++) {
                if (probs[v] < boundary) probs[v] = static_cast<AccT>(0);
            }
        }

        // Step 5: Renormalize
        AccT renormSum = static_cast<AccT>(0);
        for (LongType v = 0; v < vocabSize; v++) {
            renormSum += probs[v];
        }
        if (renormSum > static_cast<AccT>(0)) {
            PRAGMA_OMP_SIMD
            for (LongType v = 0; v < vocabSize; v++) {
                probs[v] /= renormSum;
            }
        }

        // Step 6: Write output
        PRAGMA_OMP_SIMD
        for (LongType v = 0; v < vocabSize; v++) {
            if (rank == 1) {
                output->p(v, probs[v]);
            } else {
                output->p(b, v, probs[v]);
            }
        }
    }
    };
    samediff::Threads::parallel_tad(nucleusRows, 0, batch);
}

void topPRenorm(LaunchContext* context, NDArray* logits, NDArray* output, double p) {
    BUILD_SINGLE_SELECTOR(logits->dataType(), topPRenorm_, (context, logits, output, p), SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
