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
// MoE routing — CPU implementation.
// Sigmoid and softmax top-K routing, align block size, sum reduce.
//

#include <execution/Threads.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/moe_routing.h>
#include <system/Environment.h>
#include <system/type_boilerplate.h>

#include <algorithm>
#include <cmath>
#include <limits>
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
static void moeRunSpinOrParallel_(LongType numItems, LongType workOps, Fn&& runRange) {
    if (numItems <= 0) return;
    if (numItems == 1 || workOps < 4096) {
        runRange(0, numItems);
        return;
    }
    const LongType physMax = std::min<LongType>(
        16, std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));
    const bool useWide = workOps > 65536;
    const int nW = static_cast<int>(std::min<LongType>(
        numItems, useWide ? std::min<LongType>(physMax, sd::detail::cpuWideSpinPoolMaxThreads())
                          : std::min<LongType>(8, physMax)));
    if (nW >= 2) {
        using FnT = typename std::remove_reference<Fn>::type;
        struct SpinCtx {
            FnT* fn;
            LongType total;
            int workers;
        } ctx{&runRange, numItems, nW};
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
    samediff::Threads::parallel_tad(func, 0, numItems, 1, std::min<LongType>(numItems, physMax));
}

// Every score, softmax term and routing weight is held in AccT, the DOUBLE_OR_FLOAT32 accumulator over the
// logit storage T (kernelspec/AccumulatorPolicyTypes.h) -- the accumulator cuda/moe_routing.cu takes -- and
// converts into T once, at the store.
template <typename T>
using MoeAccT = kernelspec::DoubleOrFloat32AccT<T>;

//////////////////////////////////////////////////////////////////////////////
// MoE top-K sigmoid routing (CPU)
// score_e = sigmoid(logit_e + bias_e), then select top-K.
//////////////////////////////////////////////////////////////////////////////
template <typename T>
static void moeTopkSigmoidCpu_(NDArray* gatingLogits, NDArray* expertBias,
                                 NDArray* expertScores, NDArray* expertIndices,
                                 int topK, bool renormalize, float routingScale) {
    using AccT = MoeAccT<T>;
    const LongType numTokens = gatingLogits->sizeAt(0);
    const LongType numExperts = gatingLogits->sizeAt(1);

    const T* logits = gatingLogits->bufferAsT<T>();
    const T* bias = (expertBias != nullptr) ? expertBias->bufferAsT<T>() : nullptr;
    T* scores = expertScores->bufferAsT<T>();
    int32_t* indices = reinterpret_cast<int32_t*>(expertIndices->buffer());
    const AccT scale = static_cast<AccT>(routingScale);

    moeRunSpinOrParallel_(numTokens, numTokens * numExperts * 4, [&](LongType start, LongType stop) {
        // Per-thread scratch for top-K selection
        std::vector<std::pair<AccT, int32_t>> expertVals(numExperts);

        for (LongType t = start; t < stop; ++t) {
            const T* tokenLogits = logits + t * numExperts;

            // Compute sigmoid scores
            for (LongType e = 0; e < numExperts; ++e) {
                AccT logit = static_cast<AccT>(tokenLogits[e]);
                if (bias != nullptr) {
                    logit += static_cast<AccT>(bias[e]);
                }
                AccT score = static_cast<AccT>(1) / (static_cast<AccT>(1) + sd::math::sd_exp<AccT, AccT>(-logit));
                expertVals[e] = {score, static_cast<int32_t>(e)};
            }

            // Partial sort to find top-K (descending by score)
            std::partial_sort(expertVals.begin(), expertVals.begin() + topK,
                             expertVals.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });

            // Optional renormalization
            AccT sumScores = static_cast<AccT>(0);
            if (renormalize) {
                for (int k = 0; k < topK; ++k) {
                    sumScores += expertVals[k].first;
                }
                if (sumScores == static_cast<AccT>(0)) sumScores = static_cast<AccT>(1);
            }

            // Write outputs
            T* tokenScores = scores + t * topK;
            int32_t* tokenIndices = indices + t * topK;
            for (int k = 0; k < topK; ++k) {
                AccT s = expertVals[k].first;
                if (renormalize) {
                    s /= sumScores;
                }
                s *= scale;
                tokenScores[k] = static_cast<T>(s);
                tokenIndices[k] = expertVals[k].second;
            }
        }
    });
}

//////////////////////////////////////////////////////////////////////////////
// MoE top-K softmax routing (CPU)
// softmax(logits) with optional tanh softcapping, then select top-K.
//////////////////////////////////////////////////////////////////////////////
template <typename T>
static void moeTopkSoftmaxCpu_(NDArray* gatingLogits, NDArray* expertScores,
                                 NDArray* expertIndices, int topK,
                                 bool renormalize, float softcapScale) {
    using AccT = MoeAccT<T>;
    const LongType numTokens = gatingLogits->sizeAt(0);
    const LongType numExperts = gatingLogits->sizeAt(1);

    const T* logits = gatingLogits->bufferAsT<T>();
    T* scores = expertScores->bufferAsT<T>();
    int32_t* indices = reinterpret_cast<int32_t*>(expertIndices->buffer());
    const AccT softcap = static_cast<AccT>(softcapScale);

    moeRunSpinOrParallel_(numTokens, numTokens * numExperts * 4, [&](LongType start, LongType stop) {
        std::vector<AccT> softmaxVals(numExperts);
        std::vector<std::pair<AccT, int32_t>> expertVals(numExperts);

        for (LongType t = start; t < stop; ++t) {
            const T* tokenLogits = logits + t * numExperts;

            // Optional softcapping: logits = tanh(logits / scale) * scale
            AccT maxLogit = -std::numeric_limits<AccT>::max();
            for (LongType e = 0; e < numExperts; ++e) {
                AccT val = static_cast<AccT>(tokenLogits[e]);
                if (softcapScale > 0.0f) {
                    val = sd::math::sd_tanh<AccT, AccT>(val / softcap) * softcap;
                }
                softmaxVals[e] = val;
                if (val > maxLogit) maxLogit = val;
            }

            // Softmax: exp(x - max) / sum
            AccT sumExp = static_cast<AccT>(0);
            for (LongType e = 0; e < numExperts; ++e) {
                softmaxVals[e] = sd::math::sd_exp<AccT, AccT>(softmaxVals[e] - maxLogit);
                sumExp += softmaxVals[e];
            }
            AccT invSum = static_cast<AccT>(1) / sumExp;
            for (LongType e = 0; e < numExperts; ++e) {
                softmaxVals[e] *= invSum;
                expertVals[e] = {softmaxVals[e], static_cast<int32_t>(e)};
            }

            // Partial sort for top-K
            std::partial_sort(expertVals.begin(), expertVals.begin() + topK,
                             expertVals.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });

            // Optional renormalization of top-K
            AccT sumTopK = static_cast<AccT>(0);
            if (renormalize) {
                for (int k = 0; k < topK; ++k) {
                    sumTopK += expertVals[k].first;
                }
                if (sumTopK == static_cast<AccT>(0)) sumTopK = static_cast<AccT>(1);
            }

            T* tokenScores = scores + t * topK;
            int32_t* tokenIndices = indices + t * topK;
            for (int k = 0; k < topK; ++k) {
                AccT s = expertVals[k].first;
                if (renormalize) {
                    s /= sumTopK;
                }
                tokenScores[k] = static_cast<T>(s);
                tokenIndices[k] = expertVals[k].second;
            }
        }
    });
}

//////////////////////////////////////////////////////////////////////////////
// MoE align block size (CPU)
// Sort tokens by expert, pad to blockSize multiples.
//////////////////////////////////////////////////////////////////////////////
void moeAlignBlockSize(LaunchContext* context,
                        NDArray* expertIndices,
                        int numExperts,
                        int blockSize,
                        NDArray* sortedTokenIds,
                        NDArray* expertIds,
                        NDArray* numTokensPerExpert) {
    const LongType numTokens = expertIndices->sizeAt(0);
    const int topK = static_cast<int>(expertIndices->sizeAt(1));
    NDArray::preparePrimaryUse({sortedTokenIds, expertIds, numTokensPerExpert}, {expertIndices});
    const int32_t* idxPtr = reinterpret_cast<const int32_t*>(expertIndices->buffer());

    // Count tokens per expert
    std::vector<int32_t> counts(numExperts, 0);
    for (LongType t = 0; t < numTokens; ++t) {
        for (int k = 0; k < topK; ++k) {
            int32_t expert = idxPtr[t * topK + k];
            if (expert >= 0 && expert < numExperts) {
                counts[expert]++;
            }
        }
    }

    // Write numTokensPerExpert
    int32_t* ntpe = reinterpret_cast<int32_t*>(numTokensPerExpert->buffer());
    for (int e = 0; e < numExperts; ++e) {
        ntpe[e] = counts[e];
    }

    // Compute padded counts and offsets
    std::vector<int32_t> paddedCounts(numExperts);
    std::vector<int32_t> offsets(numExperts);
    int32_t totalPadded = 0;
    for (int e = 0; e < numExperts; ++e) {
        paddedCounts[e] = ((counts[e] + blockSize - 1) / blockSize) * blockSize;
        offsets[e] = totalPadded;
        totalPadded += paddedCounts[e];
    }

    // Collect token IDs per expert
    std::vector<std::vector<int32_t>> perExpertTokens(numExperts);
    for (int e = 0; e < numExperts; ++e) {
        perExpertTokens[e].reserve(counts[e]);
    }

    for (LongType t = 0; t < numTokens; ++t) {
        for (int k = 0; k < topK; ++k) {
            int32_t expert = idxPtr[t * topK + k];
            if (expert >= 0 && expert < numExperts) {
                perExpertTokens[expert].push_back(static_cast<int32_t>(t));
            }
        }
    }

    // Fill sorted output arrays
    int32_t* sortedPtr = reinterpret_cast<int32_t*>(sortedTokenIds->buffer());
    int32_t* expertIdsPtr = reinterpret_cast<int32_t*>(expertIds->buffer());

    // Initialize to padding values
    LongType totalLen = sortedTokenIds->lengthOf();
    for (LongType i = 0; i < totalLen; ++i) {
        sortedPtr[i] = static_cast<int32_t>(numTokens);  // padding token ID
        expertIdsPtr[i] = numExperts;  // invalid expert
    }

    for (int e = 0; e < numExperts; ++e) {
        int32_t off = offsets[e];
        for (size_t i = 0; i < perExpertTokens[e].size(); ++i) {
            sortedPtr[off + i] = perExpertTokens[e][i];
            expertIdsPtr[off + i] = e;
        }
        // Padding positions keep default values
        for (int32_t i = static_cast<int32_t>(perExpertTokens[e].size()); i < paddedCounts[e]; ++i) {
            expertIdsPtr[off + i] = e;
        }
    }

    NDArray::registerPrimaryUse({sortedTokenIds, expertIds, numTokensPerExpert}, {expertIndices});
}

//////////////////////////////////////////////////////////////////////////////
// MoE sum reduce (CPU)
// output[t, d] = sum_k(expertOutputs[t, k, d] * routingWeights[t, k])
//////////////////////////////////////////////////////////////////////////////
template <typename T>
static void moeSumReduceCpu_(NDArray* expertOutputs, NDArray* routingWeights, NDArray* output, int topK) {
    using AccT = MoeAccT<T>;
    const LongType numTokens = output->sizeAt(0);
    const LongType hiddenDim = output->sizeAt(1);

    const T* expOut = expertOutputs->bufferAsT<T>();
    const T* weights = routingWeights->bufferAsT<T>();
    T* out = output->bufferAsT<T>();

    moeRunSpinOrParallel_(numTokens, numTokens * hiddenDim * std::max<int>(1, topK), [&](LongType start, LongType stop) {
        // The row accumulates in AccT and converts into T once, after the last expert.
        std::vector<AccT> accRow(hiddenDim);
        for (LongType t = start; t < stop; ++t) {
            T* outRow = out + t * hiddenDim;
            const T* wRow = weights + t * topK;

            // Zero the accumulator
            for (LongType d = 0; d < hiddenDim; ++d) {
                accRow[d] = static_cast<AccT>(0);
            }

            // Accumulate weighted expert outputs
            for (int k = 0; k < topK; ++k) {
                AccT w = static_cast<AccT>(wRow[k]);
                const T* expRow = expOut + (t * topK + k) * hiddenDim;
                for (LongType d = 0; d < hiddenDim; ++d) {
                    accRow[d] += static_cast<AccT>(expRow[d]) * w;
                }
            }

            for (LongType d = 0; d < hiddenDim; ++d) {
                outRow[d] = static_cast<T>(accRow[d]);
            }
        }
    });
}

void moeSumReduce(LaunchContext* context,
                   NDArray* expertOutputs,
                   NDArray* routingWeights,
                   NDArray* output,
                   int topK) {
    NDArray::preparePrimaryUse({output}, {expertOutputs, routingWeights});
    BUILD_SINGLE_SELECTOR(expertOutputs->dataType(), moeSumReduceCpu_,
                          (expertOutputs, routingWeights, output, topK), SD_FLOAT_TYPES);
    NDArray::registerPrimaryUse({output}, {expertOutputs, routingWeights});
}

//////////////////////////////////////////////////////////////////////////////
// Public: moeTopkSigmoid
//////////////////////////////////////////////////////////////////////////////
void moeTopkSigmoid(LaunchContext* context,
                      NDArray* gatingLogits,
                      NDArray* expertBias,
                      NDArray* expertScores,
                      NDArray* expertIndices,
                      int topK,
                      bool renormalize,
                      float routingScale) {
    NDArray::preparePrimaryUse({expertScores, expertIndices}, {gatingLogits, expertBias});
    BUILD_SINGLE_SELECTOR(gatingLogits->dataType(), moeTopkSigmoidCpu_,
                          (gatingLogits, expertBias, expertScores, expertIndices,
                           topK, renormalize, routingScale), SD_FLOAT_TYPES);
    NDArray::registerPrimaryUse({expertScores, expertIndices}, {gatingLogits, expertBias});
}

//////////////////////////////////////////////////////////////////////////////
// Public: moeTopkSoftmax
//////////////////////////////////////////////////////////////////////////////
void moeTopkSoftmax(LaunchContext* context,
                      NDArray* gatingLogits,
                      NDArray* expertScores,
                      NDArray* expertIndices,
                      int topK,
                      bool renormalize,
                      float softcapScale) {
    NDArray::preparePrimaryUse({expertScores, expertIndices}, {gatingLogits});
    BUILD_SINGLE_SELECTOR(gatingLogits->dataType(), moeTopkSoftmaxCpu_,
                          (gatingLogits, expertScores, expertIndices,
                           topK, renormalize, softcapScale), SD_FLOAT_TYPES);
    NDArray::registerPrimaryUse({expertScores, expertIndices}, {gatingLogits});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
