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

#include <execution/Threads.h>
#include <helpers/LoopsCoordsHelper.h>
#include <ops/declarable/helpers/mixture_of_experts.h>
#include <ops/declarable/helpers/moe_expert_capacity.h>
#include <ops/ops.h>

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <vector>
#include <math/templatemath.h>
#include <system/Environment.h>
#include <system/selective_rendering.h>

#if NOT_EXCLUDED(OP_mixture_of_experts)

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
static void moeSimpleRunSpinOrParallel_(sd::LongType totalTokens, sd::LongType workOps, Fn&& runRange) {
    if (totalTokens <= 0) return;
    if (totalTokens == 1 || workOps < 4096) {
        runRange(0, totalTokens);
        return;
    }
    const sd::LongType physMax = std::min<sd::LongType>(
        16, std::max<sd::LongType>(1, static_cast<sd::LongType>(sd::Environment::getInstance().maxMasterThreads())));
    const bool useWide = workOps > 65536;
    const int nW = static_cast<int>(std::min<sd::LongType>(
        totalTokens, useWide ? std::min<sd::LongType>(physMax, sd::detail::cpuWideSpinPoolMaxThreads())
                             : std::min<sd::LongType>(8, physMax)));
    if (nW >= 2) {
        using FnT = typename std::remove_reference<Fn>::type;
        struct SpinCtx {
            FnT* fn;
            sd::LongType total;
            int workers;
        } ctx{&runRange, totalTokens, nW};
        auto spinFn = +[](int taskId, void* raw) {
            auto* c = static_cast<SpinCtx*>(raw);
            const sd::LongType s0 = (static_cast<sd::LongType>(taskId) * c->total) / c->workers;
            const sd::LongType s1 = (static_cast<sd::LongType>(taskId + 1) * c->total) / c->workers;
            if (s0 < s1) (*c->fn)(s0, s1);
        };
        const bool ran = useWide ? sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &ctx)
                                 : sd::detail::tryRunCpuDecodeSpinTasks(nW, spinFn, &ctx);
        if (ran) return;
    }
    auto func = PRAGMA_THREADS_FOR { runRange(static_cast<sd::LongType>(start), static_cast<sd::LongType>(stop)); };
    samediff::Threads::parallel_tad(func, 0, totalTokens, 1, std::min<sd::LongType>(totalTokens, physMax));
}

// Softmax of `data` in place, max-subtracted so the exponent never overflows. `data` is the accumulator type.
template <typename AccT>
static void softmaxAcc(AccT* data, int size) {
    AccT maxVal = data[0];
    for (int i = 1; i < size; i++) {
        if (data[i] > maxVal) maxVal = data[i];
    }
    AccT sum = static_cast<AccT>(0);
    for (int i = 0; i < size; i++) {
        data[i] = sd::math::sd_exp<AccT, AccT>(data[i] - maxVal);
        sum += data[i];
    }
    for (int i = 0; i < size; i++) {
        data[i] /= sum;
    }
}

// The k largest of `data[0..size)`, by repeated selection over the untouched values: an index is always the expert's
// own (a selection that swapped values in place would report the position the value was moved to). Descending order,
// the lower index first among equal values -- the same order the CUDA kernel selects in. `taken` is scratch of at
// least `size` flags.
template <typename AccT>
static void selectTopK(const AccT* data, int size, int k, std::vector<int>& indices, std::vector<AccT>& values,
                       std::vector<char>& taken) {
    std::fill(taken.begin(), taken.begin() + size, static_cast<char>(0));
    for (int i = 0; i < k; i++) {
        int best = -1;
        for (int e = 0; e < size; e++) {
            if (taken[e]) continue;
            if (best < 0 || data[e] > data[best]) best = e;
        }
        taken[best] = 1;
        indices[i] = best;
        values[i] = data[best];
    }
}

template <typename T>
static void mixtureOfExpertsSimple_(sd::LaunchContext* context,
                                     NDArray* input,
                                     NDArray* gatingWeights,
                                     NDArray* expertWeights,
                                     NDArray* expertBias,
                                     NDArray* output,
                                     int numExperts,
                                     int topK,
                                     bool normalizeProbs,
                                     NDArray* routerProbs,
                                     NDArray* expertIndices,
                                     NDArray* routerLogits,
                                     sd::LongType expertCapacity) {
    // Accumulator type (float for HALF/BFLOAT16, T otherwise): the router logits, the softmax, the top-K scores, every
    // expert dot product and the weighted sum run in it and round to T once, at the store. T-typed running sums lose
    // the tail of a long hidden dimension in HALF/BFLOAT16.
    using AccT = typename simdOps::AggregateType<T>::type;

    // Input: [batch, seq_len, hidden_dim]
    // Gating: [hidden_dim, num_experts]
    // Expert weights: [num_experts, hidden_dim, expert_dim], expert_dim == hidden_dim (checked at the entry point)
    // Output: [batch, seq_len, hidden_dim]

    const auto batchSize = input->sizeAt(0);
    const auto seqLen = input->sizeAt(1);
    const auto hiddenDim = input->sizeAt(2);
    const auto expertDim = expertWeights->sizeAt(2);

    const T* inputBuffer = input->bufferAsT<T>();
    const T* gatingBuffer = gatingWeights->bufferAsT<T>();
    const T* expertBuffer = expertWeights->bufferAsT<T>();
    const T* biasBuffer = expertBias != nullptr ? expertBias->bufferAsT<T>() : nullptr;
    T* outputBuffer = output->bufferAsT<T>();
    T* probsBuffer = routerProbs != nullptr ? routerProbs->bufferAsT<T>() : nullptr;
    T* logitsBuffer = routerLogits != nullptr ? routerLogits->bufferAsT<T>() : nullptr;
    sd::LongType* indicesBuffer = expertIndices != nullptr ? expertIndices->bufferAsT<sd::LongType>() : nullptr;

    // Strides
    const auto inBatchStride = input->strideAt(0);
    const auto inSeqStride = input->strideAt(1);
    const auto inDimStride = input->strideAt(2);

    const auto gatingDimStride = gatingWeights->strideAt(0);
    const auto gatingExpStride = gatingWeights->strideAt(1);

    const auto expExpStride = expertWeights->strideAt(0);
    const auto expInStride = expertWeights->strideAt(1);
    const auto expOutStride = expertWeights->strideAt(2);

    const auto outBatchStride = output->strideAt(0);
    const auto outSeqStride = output->strideAt(1);
    const auto outDimStride = output->strideAt(2);

    sd::LongType probsBatchStride = 0, probsSeqStride = 0, probsExpStride = 0;
    if (routerProbs != nullptr) {
        probsBatchStride = routerProbs->strideAt(0);
        probsSeqStride = routerProbs->strideAt(1);
        probsExpStride = routerProbs->strideAt(2);
    }
    sd::LongType logitsBatchStride = 0, logitsSeqStride = 0, logitsExpStride = 0;
    if (routerLogits != nullptr) {
        logitsBatchStride = routerLogits->strideAt(0);
        logitsSeqStride = routerLogits->strideAt(1);
        logitsExpStride = routerLogits->strideAt(2);
    }
    sd::LongType indicesBatchStride = 0, indicesSeqStride = 0, indicesTopKStride = 0;
    if (expertIndices != nullptr) {
        indicesBatchStride = expertIndices->strideAt(0);
        indicesSeqStride = expertIndices->strideAt(1);
        indicesTopKStride = expertIndices->strideAt(2);
    }

    const sd::LongType totalTokens = batchSize * seqLen;
    // No token, nothing to route
    if (totalTokens == 0) return;

    // Per-expert capacity (ADR-0186), decided across the tokens of the whole call. A token selects an expert at most
    // once, so a capacity of `totalTokens` or more never binds.
    const bool limited = expertCapacity > 0 && expertCapacity < totalTokens;

    // Every token's routing -- the selected experts and their scores -- is complete before any expert result is applied:
    // the capacity of an expert is decided across the tokens, in token order.
    std::vector<int> routedExpert(static_cast<size_t>(totalTokens) * topK);
    std::vector<AccT> routedScore(static_cast<size_t>(totalTokens) * topK);

    // Routing pass, one token at a time in parallel. The router rows (logits, probabilities) and the indices are the
    // router's own, written whether or not the capacity drops an assignment below.
    moeSimpleRunSpinOrParallel_(totalTokens, totalTokens * hiddenDim * numExperts,
                                [&](sd::LongType start, sd::LongType stop) {
        std::vector<AccT> routing(numExperts);
        std::vector<char> taken(numExperts);
        std::vector<int> selectedExperts(topK);
        std::vector<AccT> expertScores(topK);

        for (sd::LongType idx = start; idx < stop; idx++) {
            const sd::LongType b = idx / seqLen;
            const sd::LongType s = idx % seqLen;

            const T* tokenInput = inputBuffer + b * inBatchStride + s * inSeqStride;

            // Router logits: input @ gatingWeights
            for (int e = 0; e < numExperts; e++) {
                AccT logit = static_cast<AccT>(0);
                for (sd::LongType d = 0; d < hiddenDim; d++) {
                    logit += static_cast<AccT>(tokenInput[d * inDimStride]) *
                             static_cast<AccT>(gatingBuffer[d * gatingDimStride + e * gatingExpStride]);
                }
                routing[e] = logit;
            }
            if (logitsBuffer != nullptr) {
                T* logitsToken = logitsBuffer + b * logitsBatchStride + s * logitsSeqStride;
                for (int e = 0; e < numExperts; e++) logitsToken[e * logitsExpStride] = static_cast<T>(routing[e]);
            }

            // Softmax over every expert, then the router probabilities and the top-K selection
            softmaxAcc(routing.data(), numExperts);
            if (probsBuffer != nullptr) {
                T* probsToken = probsBuffer + b * probsBatchStride + s * probsSeqStride;
                for (int e = 0; e < numExperts; e++) probsToken[e * probsExpStride] = static_cast<T>(routing[e]);
            }
            selectTopK(routing.data(), numExperts, topK, selectedExperts, expertScores, taken);
            if (indicesBuffer != nullptr) {
                sd::LongType* indicesToken = indicesBuffer + b * indicesBatchStride + s * indicesSeqStride;
                for (int k = 0; k < topK; k++) {
                    indicesToken[k * indicesTopKStride] = static_cast<sd::LongType>(selectedExperts[k]);
                }
            }

            // Optionally renormalize selected expert scores.
            // WARNING: renormalization rescales gradients by numExperts/topK in the
            // backward pass (e.g. ~16x for numExperts=32, topK=2), causing the
            // "~30x too large gradients" bug.  Only enable when inference-only.
            if (normalizeProbs) {
                AccT scoreSum = static_cast<AccT>(0);
                for (int k = 0; k < topK; k++) {
                    scoreSum += expertScores[k];
                }
                if (scoreSum > static_cast<AccT>(0)) {
                    for (int k = 0; k < topK; k++) {
                        expertScores[k] /= scoreSum;
                    }
                }
            }

            for (int k = 0; k < topK; k++) {
                routedExpert[idx * topK + k] = selectedExperts[k];
                routedScore[idx * topK + k] = expertScores[k];
            }
        }
    });

    // Capacity: the assignments are visited in ascending token order (the flat batch * seq_len index; a token selects an
    // expert at most once, so the order inside a token never matters) and an expert keeps the first `expertCapacity` it is
    // given. An assignment past its expert's capacity is dropped: it contributes nothing for that token and expert, its
    // score is not redistributed, and nothing is renormalized.
    std::vector<char> kept;
    if (limited) moeAdmitAssignments(routedExpert.data(), totalTokens * topK, expertCapacity, numExperts, kept);

    // Expert pass, one token at a time in parallel. Every output element of a token is written below, from the
    // accumulator, so no output is zeroed first.
    moeSimpleRunSpinOrParallel_(totalTokens, totalTokens * topK * expertDim * hiddenDim,
                                [&](sd::LongType start, sd::LongType stop) {
        std::vector<AccT> accumulator(hiddenDim);

        for (sd::LongType idx = start; idx < stop; idx++) {
            const sd::LongType b = idx / seqLen;
            const sd::LongType s = idx % seqLen;

            const T* tokenInput = inputBuffer + b * inBatchStride + s * inSeqStride;
            T* tokenOutput = outputBuffer + b * outBatchStride + s * outSeqStride;

            // Apply each kept selected expert and combine, the weighted sum accumulated across the experts in AccT
            std::fill(accumulator.begin(), accumulator.end(), static_cast<AccT>(0));
            for (int k = 0; k < topK; k++) {
                // Past its expert's capacity: dropped
                if (limited && !kept[idx * topK + k]) continue;

                const int expertIdx = routedExpert[idx * topK + k];
                const AccT score = routedScore[idx * topK + k];

                const T* expertW = expertBuffer + expertIdx * expExpStride;

                // Expert output: input @ expertWeights[expert] (+ bias). expert_dim == hidden_dim, so each expert's
                // result lands on the output row element for element, never truncated.
                for (sd::LongType od = 0; od < expertDim; od++) {
                    AccT sum = static_cast<AccT>(0);
                    for (sd::LongType id = 0; id < hiddenDim; id++) {
                        sum += static_cast<AccT>(tokenInput[id * inDimStride]) *
                               static_cast<AccT>(expertW[id * expInStride + od * expOutStride]);
                    }
                    if (biasBuffer != nullptr) {
                        sum += static_cast<AccT>(biasBuffer[expertIdx * expertDim + od]);
                    }
                    accumulator[od] += score * sum;
                }
            }
            for (sd::LongType d = 0; d < hiddenDim; d++) {
                tokenOutput[d * outDimStride] = static_cast<T>(accumulator[d]);
            }
        }
    });
}

void mixtureOfExpertsSimple(sd::LaunchContext* context,
                             NDArray* input,
                             NDArray* gatingWeights,
                             NDArray* expertWeights,
                             NDArray* expertBias,
                             NDArray* output,
                             int numExperts,
                             int topK,
                             bool normalizeProbs,
                             NDArray* routerProbs,
                             NDArray* expertIndices,
                             NDArray* routerLogits,
                             sd::LongType expertCapacity) {

    if (expertWeights->sizeAt(2) != input->sizeAt(2))
        THROW_EXCEPTION("mixtureOfExpertsSimple: expert_dim must equal hidden_dim (each expert's result is added into the "
                        "hidden_dim output element for element)");
    if (topK < 1 || topK > numExperts)
        THROW_EXCEPTION("mixtureOfExpertsSimple: topK must be in [1, numExperts]");
    // The routine writes the output and the router rows as the input's floating type and the indices as INT64
    if (output->dataType() != input->dataType() ||
        (routerProbs != nullptr && routerProbs->dataType() != input->dataType()) ||
        (routerLogits != nullptr && routerLogits->dataType() != input->dataType()))
        THROW_EXCEPTION("mixtureOfExpertsSimple: the output, router probabilities and router logits must be of the "
                        "input's data type");
    if (expertIndices != nullptr && expertIndices->dataType() != sd::DataType::INT64)
        THROW_EXCEPTION("mixtureOfExpertsSimple: the expert indices must be INT64");
    BUILD_SINGLE_SELECTOR(input->dataType(), mixtureOfExpertsSimple_,
                          (context, input, gatingWeights, expertWeights, expertBias, output, numExperts, topK,
                           normalizeProbs, routerProbs, expertIndices, routerLogits, expertCapacity),
                          SD_FLOAT_TYPES);
}

void mixtureOfExperts(sd::LaunchContext* context,
                       NDArray* input,
                       NDArray* gatingWeights,
                       const std::vector<NDArray*>& expertWeights,
                       const std::vector<NDArray*>& expertBias,
                       NDArray* output,
                       NDArray* routerLogits,
                       NDArray* expertIndices,
                       int numExperts,
                       int topK,
                       int expertCapacity,
                       bool useSoftmaxGating,
                       bool useAuxLoss) {

    // For simplicity, delegate to simple implementation if expert weights are provided as single tensor
    // This version handles the list of expert weights case
    if (expertWeights.size() == 1) {
        // Note: normalizeProbs=false to avoid ~numExperts/topK gradient amplification
        // in the backward pass. Pass true only for inference-only (non-training) use.
        mixtureOfExpertsSimple(context, input, gatingWeights, expertWeights[0],
                                expertBias.empty() ? nullptr : expertBias[0],
                                output, numExperts, topK, false, nullptr, expertIndices, routerLogits,
                                static_cast<sd::LongType>(expertCapacity));
    } else {
        // Handle multiple expert weight tensors - implement later
        THROW_EXCEPTION("mixtureOfExperts: Multiple expert weight tensors not yet supported");
    }
}


}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
