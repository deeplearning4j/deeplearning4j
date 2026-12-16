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
#include <math/templatemath.h>
#include <ops/declarable/helpers/moe_expert_capacity.h>
#include <ops/declarable/helpers/moe_shared_experts.h>
#include <ops/ops.h>

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <vector>
#include <system/Environment.h>
#include <system/selective_rendering.h>

#if NOT_EXCLUDED(OP_moe_shared_experts)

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
static void moeSharedRunSpinOrParallel_(sd::LongType totalTokens, sd::LongType workOps, Fn&& runRange) {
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
static void moeSharedSoftmax(AccT* data, int size) {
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
// own. Descending order, the lower index first among equal values -- the same order the CUDA kernel selects in. `taken`
// is scratch of at least `size` flags.
template <typename AccT>
static void moeSharedSelectTopK(const AccT* data, int size, int k, std::vector<int>& indices,
                                std::vector<AccT>& values, std::vector<char>& taken) {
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

// SiLU over an unbounded pre-activation: sd_exp clamps, the contract the CUDA kernel takes as well.
template <typename AccT>
static AccT moeSharedSilu(AccT x) {
    return x / (static_cast<AccT>(1) + sd::math::sd_exp<AccT, AccT>(-x));
}

template <typename T>
static void moeSharedExperts_(sd::LaunchContext* context,
                               NDArray* input,
                               NDArray* routerWeights,
                               NDArray* routedExpertWeights,
                               NDArray* sharedGateProj,
                               NDArray* sharedUpProj,
                               NDArray* sharedDownProj,
                               NDArray* routedExpertBias,
                               NDArray* output,
                               NDArray* routerProbs,
                               NDArray* expertIndices,
                               int numRoutedExperts,
                               int topK,
                               bool normalizeProbs,
                               double capacityFactor) {
    // Accumulator type (float for HALF/BFLOAT16, T otherwise): the router logits, the softmax, the top-K scores, both
    // expert paths' dot products and the weighted sum run in it and round to T once, at the store. T-typed running sums
    // lose the tail of a long hidden dimension in HALF/BFLOAT16.
    using AccT = typename simdOps::AggregateType<T>::type;

    const auto batchSize = input->sizeAt(0);
    const auto seqLen = input->sizeAt(1);
    const auto hiddenDim = input->sizeAt(2);
    const auto expertHidden = routedExpertWeights->sizeAt(2);
    const auto sharedIntermediate = sharedGateProj->sizeAt(1);

    const sd::LongType totalTokens = batchSize * seqLen;
    // No token, nothing to route
    if (totalTokens == 0) return;

    const T* inputBuf = input->bufferAsT<T>();
    const T* routerBuf = routerWeights->bufferAsT<T>();
    const T* expertBuf = routedExpertWeights->bufferAsT<T>();
    const T* gateProjBuf = sharedGateProj->bufferAsT<T>();
    const T* upProjBuf = sharedUpProj->bufferAsT<T>();
    const T* downProjBuf = sharedDownProj->bufferAsT<T>();
    const T* biasBuf = routedExpertBias != nullptr ? routedExpertBias->bufferAsT<T>() : nullptr;
    T* outputBuf = output->bufferAsT<T>();
    T* routerProbsBuf = routerProbs != nullptr ? routerProbs->bufferAsT<T>() : nullptr;
    sd::LongType* expertIndicesBuf = expertIndices != nullptr ? expertIndices->bufferAsT<sd::LongType>() : nullptr;

    // Input strides
    const auto inBatchStride = input->strideAt(0);
    const auto inSeqStride = input->strideAt(1);
    const auto inDimStride = input->strideAt(2);

    // Router strides
    const auto rtrDimStride = routerWeights->strideAt(0);
    const auto rtrExpStride = routerWeights->strideAt(1);

    // Routed expert strides [num_experts, hidden_size, expert_hidden]
    const auto expExpStride = routedExpertWeights->strideAt(0);
    const auto expInStride = routedExpertWeights->strideAt(1);
    const auto expOutStride = routedExpertWeights->strideAt(2);

    // Shared expert strides
    const auto gateInStride = sharedGateProj->strideAt(0);
    const auto gateOutStride = sharedGateProj->strideAt(1);
    const auto upInStride = sharedUpProj->strideAt(0);
    const auto upOutStride = sharedUpProj->strideAt(1);
    const auto downInStride = sharedDownProj->strideAt(0);
    const auto downOutStride = sharedDownProj->strideAt(1);

    // Output strides
    const auto outBatchStride = output->strideAt(0);
    const auto outSeqStride = output->strideAt(1);
    const auto outDimStride = output->strideAt(2);

    // Router probs strides
    sd::LongType rpBatchStride = 0, rpSeqStride = 0, rpExpStride = 0;
    if (routerProbs != nullptr) {
        rpBatchStride = routerProbs->strideAt(0);
        rpSeqStride = routerProbs->strideAt(1);
        rpExpStride = routerProbs->strideAt(2);
    }

    // Expert indices strides
    sd::LongType eiBatchStride = 0, eiSeqStride = 0, eiKStride = 0;
    if (expertIndices != nullptr) {
        eiBatchStride = expertIndices->strideAt(0);
        eiSeqStride = expertIndices->strideAt(1);
        eiKStride = expertIndices->strideAt(2);
    }

    // Per-expert capacity: ceil(capacityFactor * tokens * topK / numRoutedExperts) assignments, decided across the
    // tokens of the whole call; a factor <= 0 is unlimited.
    const sd::LongType capacity = moeExpertCapacity("moeSharedExperts", capacityFactor, totalTokens, topK,
                                                    numRoutedExperts);
    const bool limited = capacity < totalTokens;

    // Every token's routing -- the selected experts and their scores -- is complete before any expert result is applied:
    // the capacity of an expert is decided across the tokens, in token order.
    std::vector<int> routedExpert(static_cast<size_t>(totalTokens) * topK);
    std::vector<AccT> routedScore(static_cast<size_t>(totalTokens) * topK);

    moeSharedRunSpinOrParallel_(totalTokens, totalTokens * hiddenDim * numRoutedExperts,
                                [&](sd::LongType start, sd::LongType stop) {
        static thread_local std::vector<AccT> tlRouting;
        static thread_local std::vector<char> tlTaken;
        static thread_local std::vector<int> tlSelectedExperts;
        static thread_local std::vector<AccT> tlExpertScores;
        if (static_cast<int>(tlRouting.size()) < numRoutedExperts) {
            tlRouting.resize(static_cast<size_t>(numRoutedExperts));
            tlTaken.resize(static_cast<size_t>(numRoutedExperts));
        }
        if (static_cast<int>(tlSelectedExperts.size()) < topK) {
            tlSelectedExperts.resize(static_cast<size_t>(topK));
            tlExpertScores.resize(static_cast<size_t>(topK));
        }
        AccT* routingPtr = tlRouting.data();

        for (sd::LongType idx = start; idx < stop; idx++) {
            const sd::LongType b = idx / seqLen;
            const sd::LongType s = idx % seqLen;

            const T* tokenIn = inputBuf + b * inBatchStride + s * inSeqStride;

            // Router logits: input @ routerWeights (d-outer, e-inner SIMD for unit-stride weights, 0-ULP identical)
            if (rtrExpStride == 1) {
                std::fill_n(routingPtr, numRoutedExperts, static_cast<AccT>(0));
                for (sd::LongType d = 0; d < hiddenDim; d++) {
                    const AccT xVal = static_cast<AccT>(tokenIn[d * inDimStride]);
                    const T* rRow = routerBuf + d * rtrDimStride;
                    PRAGMA_OMP_SIMD
                    for (int e = 0; e < numRoutedExperts; e++) {
                        routingPtr[e] += xVal * static_cast<AccT>(rRow[e]);
                    }
                }
            } else {
                for (int e = 0; e < numRoutedExperts; e++) {
                    AccT logit = static_cast<AccT>(0);
                    for (sd::LongType d = 0; d < hiddenDim; d++) {
                        logit += static_cast<AccT>(tokenIn[d * inDimStride]) *
                                 static_cast<AccT>(routerBuf[d * rtrDimStride + e * rtrExpStride]);
                    }
                    routingPtr[e] = logit;
                }
            }

            // Softmax over every routed expert
            moeSharedSoftmax(routingPtr, numRoutedExperts);

            // Store router probs: the router's own distribution, before the selection, the renormalization and any
            // capacity drop
            if (routerProbsBuf != nullptr) {
                T* rpToken = routerProbsBuf + b * rpBatchStride + s * rpSeqStride;
                for (int e = 0; e < numRoutedExperts; e++) {
                    rpToken[e * rpExpStride] = static_cast<T>(routingPtr[e]);
                }
            }

            // Top-K selection
            moeSharedSelectTopK(routingPtr, numRoutedExperts, topK, tlSelectedExperts, tlExpertScores, tlTaken);

            // Store expert indices: the router's selection, also for an assignment the capacity drops below
            if (expertIndicesBuf != nullptr) {
                sd::LongType* eiToken = expertIndicesBuf + b * eiBatchStride + s * eiSeqStride;
                for (int k = 0; k < topK; k++) {
                    eiToken[k * eiKStride] = static_cast<sd::LongType>(tlSelectedExperts[k]);
                }
            }

            // Normalize selected expert scores
            if (normalizeProbs) {
                AccT scoreSum = static_cast<AccT>(0);
                for (int k = 0; k < topK; k++) {
                    scoreSum += tlExpertScores[k];
                }
                if (scoreSum > static_cast<AccT>(0)) {
                    for (int k = 0; k < topK; k++) {
                        tlExpertScores[k] /= scoreSum;
                    }
                }
            }

            for (int k = 0; k < topK; k++) {
                routedExpert[idx * topK + k] = tlSelectedExperts[k];
                routedScore[idx * topK + k] = tlExpertScores[k];
            }
        }
    });

    // Capacity: the assignments are visited in ascending token order (the flat batch * seq_len index; a token selects an
    // expert at most once, so the order inside a token never matters) and an expert keeps the first `capacity` it is
    // given. An assignment past its expert's capacity is dropped: it contributes nothing for that token and expert, its
    // score is not redistributed, and nothing is renormalized.
    std::vector<char> kept;
    if (limited) moeAdmitAssignments(routedExpert.data(), totalTokens * topK, capacity, numRoutedExperts, kept);

    const bool gateUpUnitOut = (gateOutStride == 1 && upOutStride == 1);
    const bool downUnitOut = (downOutStride == 1);
    const bool expUnitOut = (expOutStride == 1);
    const bool outUnitDim = (outDimStride == 1);

    moeSharedRunSpinOrParallel_(totalTokens, totalTokens * (sharedIntermediate + topK * expertHidden) * hiddenDim,
                                [&](sd::LongType start, sd::LongType stop) {
        static thread_local std::vector<AccT> tlGateVals;
        static thread_local std::vector<AccT> tlUpVals;
        static thread_local std::vector<AccT> tlAccumulator;
        if (static_cast<sd::LongType>(tlGateVals.size()) < sharedIntermediate) {
            tlGateVals.resize(static_cast<size_t>(sharedIntermediate));
        }
        if (!gateUpUnitOut && static_cast<sd::LongType>(tlUpVals.size()) < sharedIntermediate) {
            tlUpVals.resize(static_cast<size_t>(sharedIntermediate));
        }
        if (static_cast<sd::LongType>(tlAccumulator.size()) < hiddenDim) {
            tlAccumulator.resize(static_cast<size_t>(hiddenDim));
        }
        AccT* gatePtr = tlGateVals.data();
        AccT* accPtr = tlAccumulator.data();
        constexpr sd::LongType J_TILE = 256;

        for (sd::LongType idx = start; idx < stop; idx++) {
            const sd::LongType b = idx / seqLen;
            const sd::LongType s = idx % seqLen;

            const T* tokenIn = inputBuf + b * inBatchStride + s * inSeqStride;
            T* tokenOut = outputBuf + b * outBatchStride + s * outSeqStride;

            // === Shared expert: SwiGLU, applied to every token and never capacity-limited ===
            // L1-tiled d-outer, j-inner fused gate_proj + up_proj + SiLU*up (unit-stride SIMD, exact d-order = 0-ULP).
            if (gateUpUnitOut) {
                AccT upTile[J_TILE];
                for (sd::LongType j0 = 0; j0 < sharedIntermediate; j0 += J_TILE) {
                    const sd::LongType tileLen = std::min(J_TILE, sharedIntermediate - j0);
                    AccT* gTile = gatePtr + j0;
                    std::fill_n(gTile, tileLen, static_cast<AccT>(0));
                    std::fill_n(upTile, tileLen, static_cast<AccT>(0));
                    for (sd::LongType d = 0; d < hiddenDim; d++) {
                        const AccT xVal = static_cast<AccT>(tokenIn[d * inDimStride]);
                        const T* gRow = gateProjBuf + d * gateInStride + j0;
                        const T* uRow = upProjBuf + d * upInStride + j0;
                        PRAGMA_OMP_SIMD
                        for (sd::LongType t = 0; t < tileLen; t++) {
                            gTile[t] += xVal * static_cast<AccT>(gRow[t]);
                            upTile[t] += xVal * static_cast<AccT>(uRow[t]);
                        }
                    }
                    for (sd::LongType t = 0; t < tileLen; t++) {
                        gTile[t] = moeSharedSilu(gTile[t]) * upTile[t];
                    }
                }
            } else {
                AccT* upPtr = tlUpVals.data();
                for (sd::LongType j = 0; j < sharedIntermediate; j++) {
                    AccT val = static_cast<AccT>(0);
                    for (sd::LongType d = 0; d < hiddenDim; d++) {
                        val += static_cast<AccT>(tokenIn[d * inDimStride]) *
                               static_cast<AccT>(gateProjBuf[d * gateInStride + j * gateOutStride]);
                    }
                    gatePtr[j] = moeSharedSilu(val);
                }
                for (sd::LongType j = 0; j < sharedIntermediate; j++) {
                    AccT val = static_cast<AccT>(0);
                    for (sd::LongType d = 0; d < hiddenDim; d++) {
                        val += static_cast<AccT>(tokenIn[d * inDimStride]) *
                               static_cast<AccT>(upProjBuf[d * upInStride + j * upOutStride]);
                    }
                    upPtr[j] = val;
                }
                for (sd::LongType j = 0; j < sharedIntermediate; j++) {
                    gatePtr[j] *= upPtr[j];
                }
            }

            // down_proj: [shared_intermediate, hidden_size] -> the shared expert's output, held in the accumulator
            if (downUnitOut) {
                for (sd::LongType d0 = 0; d0 < hiddenDim; d0 += J_TILE) {
                    const sd::LongType tileLen = std::min(J_TILE, hiddenDim - d0);
                    AccT* aTile = accPtr + d0;
                    std::fill_n(aTile, tileLen, static_cast<AccT>(0));
                    for (sd::LongType j = 0; j < sharedIntermediate; j++) {
                        const AccT gVal = gatePtr[j];
                        const T* dRow = downProjBuf + j * downInStride + d0;
                        PRAGMA_OMP_SIMD
                        for (sd::LongType t = 0; t < tileLen; t++) {
                            aTile[t] += gVal * static_cast<AccT>(dRow[t]);
                        }
                    }
                }
            } else {
                for (sd::LongType d = 0; d < hiddenDim; d++) {
                    AccT val = static_cast<AccT>(0);
                    for (sd::LongType j = 0; j < sharedIntermediate; j++) {
                        val += gatePtr[j] * static_cast<AccT>(downProjBuf[j * downInStride + d * downOutStride]);
                    }
                    accPtr[d] = val;
                }
            }

            // === Routed experts: each kept assignment adds its weighted result onto the shared output ===
            for (int k = 0; k < topK; k++) {
                // Past its expert's capacity: dropped
                if (limited && !kept[idx * topK + k]) continue;

                const int expertIdx = routedExpert[idx * topK + k];
                const AccT score = routedScore[idx * topK + k];
                const T* expertW = expertBuf + expertIdx * expExpStride;

                // expertHidden == hiddenDim (checked at the entry point), so the whole routed result lands on the shared
                // output row element for element, never truncated.
                if (expUnitOut) {
                    AccT routedTile[J_TILE];
                    const T* expBias = biasBuf != nullptr ? (biasBuf + expertIdx * expertHidden) : nullptr;
                    for (sd::LongType od0 = 0; od0 < expertHidden; od0 += J_TILE) {
                        const sd::LongType tileLen = std::min(J_TILE, expertHidden - od0);
                        std::fill_n(routedTile, tileLen, static_cast<AccT>(0));
                        for (sd::LongType id = 0; id < hiddenDim; id++) {
                            const AccT xVal = static_cast<AccT>(tokenIn[id * inDimStride]);
                            const T* wRow = expertW + id * expInStride + od0;
                            PRAGMA_OMP_SIMD
                            for (sd::LongType t = 0; t < tileLen; t++) {
                                routedTile[t] += xVal * static_cast<AccT>(wRow[t]);
                            }
                        }
                        if (expBias != nullptr) {
                            PRAGMA_OMP_SIMD
                            for (sd::LongType t = 0; t < tileLen; t++) {
                                accPtr[od0 + t] += score * (routedTile[t] + static_cast<AccT>(expBias[od0 + t]));
                            }
                        } else {
                            PRAGMA_OMP_SIMD
                            for (sd::LongType t = 0; t < tileLen; t++) {
                                accPtr[od0 + t] += score * routedTile[t];
                            }
                        }
                    }
                } else {
                    for (sd::LongType od = 0; od < expertHidden; od++) {
                        AccT sum = static_cast<AccT>(0);
                        for (sd::LongType id = 0; id < hiddenDim; id++) {
                            sum += static_cast<AccT>(tokenIn[id * inDimStride]) *
                                   static_cast<AccT>(expertW[id * expInStride + od * expOutStride]);
                        }
                        if (biasBuf != nullptr) {
                            sum += static_cast<AccT>(biasBuf[expertIdx * expertHidden + od]);
                        }
                        accPtr[od] += score * sum;
                    }
                }
            }

            // One rounding to T per output element, after the shared and the routed results are summed
            if (outUnitDim) {
                PRAGMA_OMP_SIMD
                for (sd::LongType d = 0; d < hiddenDim; d++) {
                    tokenOut[d] = static_cast<T>(accPtr[d]);
                }
            } else {
                for (sd::LongType d = 0; d < hiddenDim; d++) {
                    tokenOut[d * outDimStride] = static_cast<T>(accPtr[d]);
                }
            }
        }
    });
}

void moeSharedExperts(sd::LaunchContext* context,
                       NDArray* input,
                       NDArray* routerWeights,
                       NDArray* routedExpertWeights,
                       NDArray* sharedGateProj,
                       NDArray* sharedUpProj,
                       NDArray* sharedDownProj,
                       NDArray* routedExpertBias,
                       NDArray* output,
                       NDArray* routerProbs,
                       NDArray* expertIndices,
                       int numRoutedExperts,
                       int topK,
                       bool normalizeProbs,
                       double capacityFactor) {

    if (routedExpertWeights->sizeAt(2) != input->sizeAt(2))
        THROW_EXCEPTION("moeSharedExperts: expert_hidden must equal hidden_size (the routed result is added onto the "
                        "hidden_size shared output element for element)");
    if (topK < 1 || topK > numRoutedExperts)
        THROW_EXCEPTION("moeSharedExperts: topK must be in [1, numRoutedExperts]");
    // The routine writes the output and the router probabilities as the input's floating type and the indices as INT64
    if (output->dataType() != input->dataType() ||
        (routerProbs != nullptr && routerProbs->dataType() != input->dataType()))
        THROW_EXCEPTION("moeSharedExperts: the output and the router probabilities must be of the input's data type");
    if (expertIndices != nullptr && expertIndices->dataType() != sd::DataType::INT64)
        THROW_EXCEPTION("moeSharedExperts: the expert indices must be INT64");
    BUILD_SINGLE_SELECTOR(input->dataType(), moeSharedExperts_,
                          (context, input, routerWeights, routedExpertWeights,
                           sharedGateProj, sharedUpProj, sharedDownProj, routedExpertBias,
                           output, routerProbs, expertIndices,
                           numRoutedExperts, topK, normalizeProbs, capacityFactor),
                          SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
