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

#include <cuda_runtime.h>
#include <helpers/PointersManager.h>
#include <helpers/DebugHelper.h>
#include <helpers/MmulHelper.h>
#include <execution/cuda/LaunchDims.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/moe_expert_capacity.h>
#include <ops/declarable/helpers/moe_shared_experts.h>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>
#include <system/selective_rendering.h>

#include <cmath>
#include <string>
#include <vector>

#if NOT_EXCLUDED(OP_moe_shared_experts)

// The capacity kernel is a file-local kernel: it is defined here only for a TU that renders the op and launches it
#include <ops/declarable/helpers/cuda/moe_expert_capacity.cuh>

namespace sd {
namespace ops {
namespace helpers {

// SiLU over an unbounded pre-activation: the eager contract (moe_shared_experts.cpp)
// is sd_exp, which clamps to [-88, 88]. The approximate __expf intrinsic diverges
// from it for large |x|, so the device path uses the same sd_exp<T, T>.
template <typename A>
SD_DEVICE SD_INLINE static A deviceSilu(A x) {
    return x / (static_cast<A>(1) + sd::math::sd_exp<A, A>(-x));
}

// Routes one token. Called by every thread of the block (it synchronizes): the router logits over every routed expert are
// spread over the threads, thread 0 takes the softmax and the top-K selection, and the router probabilities and the
// selected expert indices are written by the threads in parallel. The selection is by repeated selection over the
// untouched probabilities with a taken flag per expert, so a reported index is always the expert's own (a selection that
// swapped values in place would report the position a value was moved to), descending by probability with the lower
// expert index first among equal probabilities -- the order the CPU helper selects in. Every logit, the softmax, the
// scores and their optional renormalization are held in AccT.
//
// On return selectedExperts[0..topK) and expertScores[0..topK) are visible to every thread of the block.
//
// Dynamic shared memory, each array at an offset that is a multiple of its own alignment (the host sizes it in
// moeSharedExpertsCuda_):
//   routing: [numRoutedExperts AccT] | expertScores: [topK AccT] | selectedExperts: [topK int] | taken: [numRoutedExperts uint8]
constexpr int kMoeSharedInTile = 256;

template <typename T, typename AccT>
SD_DEVICE static void moeSharedRouteToken(const T* tokenIn, const T* routerWeights, const sd::LongType hiddenDim,
                                          const sd::LongType inDimStride, const sd::LongType rtrDimStride,
                                          const sd::LongType rtrExpStride, const int numRoutedExperts, const int topK,
                                          const int normalizeProbs, AccT* routing, unsigned char* taken,
                                          int* selectedExperts, AccT* expertScores, T* routerProbsToken,
                                          const sd::LongType rpExpStride, sd::LongType* expertIndicesToken,
                                          const sd::LongType eiKStride, AccT* sInTile) {
    // Router logits: input @ routerWeights. Tile tokenIn in 256-element shared-memory chunks so all
    // threads reuse tokenIn from smem in exact ascending d order (0-ULP identical).
    __shared__ AccT sReduce[32];
    __shared__ AccT sScalar;

    for (int eBase = 0; eBase < numRoutedExperts; eBase += blockDim.x) {
        const int e = eBase + threadIdx.x;
        AccT logit = static_cast<AccT>(0);
        for (sd::LongType dBase = 0; dBase < hiddenDim; dBase += kMoeSharedInTile) {
            const int tileLen =
                (hiddenDim - dBase < kMoeSharedInTile) ? static_cast<int>(hiddenDim - dBase) : kMoeSharedInTile;
            for (int t = threadIdx.x; t < tileLen; t += blockDim.x) {
                sInTile[t] = static_cast<AccT>(tokenIn[(dBase + t) * inDimStride]);
            }
            __syncthreads();
            if (e < numRoutedExperts) {
                const T* rtrCol = routerWeights + static_cast<sd::LongType>(e) * rtrExpStride + dBase * rtrDimStride;
                for (int t = 0; t < tileLen; t++) {
                    logit += sInTile[t] * static_cast<AccT>(rtrCol[static_cast<sd::LongType>(t) * rtrDimStride]);
                }
            }
            __syncthreads();
        }
        if (e < numRoutedExperts) {
            routing[e] = logit;
        }
    }
    __syncthreads();

    // Parallel block-wide softmax over every routed expert (uses exact clamped sd_exp).
    AccT localMax = std::is_same<AccT, double>::value ? static_cast<AccT>(-1e308) : static_cast<AccT>(-3.402823466e+38f);
    for (int e = threadIdx.x; e < numRoutedExperts; e += blockDim.x) {
        if (routing[e] > localMax) localMax = routing[e];
    }
    const AccT blockMax = sd::device::blockReduceMax(localMax, sReduce);
    if (threadIdx.x == 0) sScalar = blockMax;
    __syncthreads();
    const AccT maxVal = sScalar;

    AccT localSum = static_cast<AccT>(0);
    for (int e = threadIdx.x; e < numRoutedExperts; e += blockDim.x) {
        const AccT ex = sd::math::sd_exp<AccT, AccT>(routing[e] - maxVal);
        routing[e] = ex;
        localSum += ex;
    }
    const AccT blockSum = sd::device::blockReduceSum(localSum, sReduce);
    if (threadIdx.x == 0) sScalar = blockSum;
    __syncthreads();
    const AccT sum = sScalar;

    for (int e = threadIdx.x; e < numRoutedExperts; e += blockDim.x) {
        routing[e] /= sum;
        taken[e] = 0;
    }
    __syncthreads();

    // Thread 0: exact top-K repeated selection (descending by probability, lowest index wins ties)
    if (threadIdx.x == 0) {
        for (int k = 0; k < topK; k++) {
            int best = -1;
            for (int e = 0; e < numRoutedExperts; e++) {
                if (taken[e]) continue;
                if (best < 0 || routing[e] > routing[best]) best = e;
            }
            taken[best] = 1;
            selectedExperts[k] = best;
            expertScores[k] = routing[best];
        }

        // Normalize scores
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
    }
    __syncthreads();

    // The router probabilities (the softmax over every routed expert, before the selection, the renormalization and any
    // capacity drop) and the selected expert indices (the router's selection, also for an assignment the capacity drops)
    if (routerProbsToken != nullptr) {
        for (int e = threadIdx.x; e < numRoutedExperts; e += blockDim.x) {
            routerProbsToken[e * rpExpStride] = static_cast<T>(routing[e]);
        }
    }
    if (expertIndicesToken != nullptr) {
        for (int k = threadIdx.x; k < topK; k += blockDim.x) {
            expertIndicesToken[k * eiKStride] = static_cast<sd::LongType>(selectedExperts[k]);
        }
    }
}

/**
 * Routing kernel, launched only when a capacity limit binds: one block per token. Routes the token exactly as the
 * expert kernel does without a limit and hands the selection to the capacity kernel and to the expert kernel
 * (routeExpert / routeScore, [totalTokens * topK], token-major).
 */
template <typename T>
SD_KERNEL __launch_bounds__(256, 2) static void moeSharedRoutingKernel(
    const T* input,
    const T* routerWeights,
    T* routerProbsOut,
    sd::LongType* expertIndicesOut,
    int* routeExpert,
    kernelspec::DoubleOrFloat32AccT<T>* routeScore,
    const sd::LongType batchSize,
    const sd::LongType seqLen,
    const sd::LongType hiddenDim,
    const int numRoutedExperts,
    const int topK,
    const int normalizeProbs,
    const sd::LongType inBatchStride,
    const sd::LongType inSeqStride,
    const sd::LongType inDimStride,
    const sd::LongType rtrDimStride,
    const sd::LongType rtrExpStride,
    const sd::LongType rpBatchStride,
    const sd::LongType rpSeqStride,
    const sd::LongType rpExpStride,
    const sd::LongType eiBatchStride,
    const sd::LongType eiSeqStride,
    const sd::LongType eiKStride) {

    using AccT = kernelspec::DoubleOrFloat32AccT<T>;

    const sd::LongType tokenIdx = blockIdx.x;
    if (tokenIdx >= batchSize * seqLen) return;

    const sd::LongType b = tokenIdx / seqLen;
    const sd::LongType s = tokenIdx % seqLen;

    const T* tokenIn = input + b * inBatchStride + s * inSeqStride;

    extern __shared__ char moeSharedRaw[];
    AccT* routing = reinterpret_cast<AccT*>(moeSharedRaw);
    AccT* expertScores = routing + numRoutedExperts;
    int* selectedExperts = reinterpret_cast<int*>(expertScores + topK);
    unsigned char* taken = reinterpret_cast<unsigned char*>(selectedExperts + topK);

    __shared__ AccT sTokenTile[kMoeSharedInTile];
    moeSharedRouteToken<T, AccT>(tokenIn, routerWeights, hiddenDim, inDimStride, rtrDimStride, rtrExpStride,
                                 numRoutedExperts, topK, normalizeProbs, routing, taken, selectedExperts, expertScores,
                                 routerProbsOut != nullptr ? routerProbsOut + b * rpBatchStride + s * rpSeqStride
                                                           : nullptr,
                                 rpExpStride,
                                 expertIndicesOut != nullptr ? expertIndicesOut + b * eiBatchStride + s * eiSeqStride
                                                             : nullptr,
                                 eiKStride, sTokenTile);

    for (int k = threadIdx.x; k < topK; k += blockDim.x) {
        routeExpert[tokenIdx * topK + k] = selectedExperts[k];
        routeScore[tokenIdx * topK + k] = expertScores[k];
    }
}

/**
 * Kernel: one block per token.
 * Each block computes shared expert + routed experts for one token. Every dot product, the SwiGLU, the router and the
 * weighted sum are held in AccT (DOUBLE for a DOUBLE operand, FLOAT32 for the others -- the accumulator
 * cpu/moe_shared_experts.cpp takes) and the output element is rounded to T once, when stored.
 *
 * Without a capacity limit routeExpert is null and the block routes its own token. With one, the routing kernel has routed
 * every token (routeExpert / routeScore) and the capacity kernel has decided which assignments stay (routeKeep): an
 * assignment past its expert's capacity is dropped, so it contributes nothing for this token and expert; its score is not
 * redistributed and nothing is renormalized. The shared expert is never limited.
 *
 * The shared expert's intermediate hidden[j] = silu(input @ gate_proj[:, j]) * (input @ up_proj[:, j]) belongs to the token,
 * not to an output dimension, so the block computes it once per token (the columns j spread over the threads) and every
 * output dimension then takes its down projection, sum_j hidden[j] * down_proj[j, d], from it: O(hidden * intermediate)
 * work per token rather than O(hidden * hidden * intermediate). hidden lives in shared memory when it fits beside the
 * routing scratch; otherwise (hiddenScratch != nullptr) it is a row of `sharedIntermediate` entries of the global scratch
 * per token.
 *
 * Shared memory layout (sized in moeSharedExpertsCuda_, each array at a multiple of its own alignment):
 *   - hidden[sharedIntermediate] (AccT; only when hiddenScratch == nullptr, and then first)
 *   - routing[numRoutedExperts] (AccT)
 *   - expertScores[topK] (AccT)
 *   - selectedExperts[topK] (int; -1 for a dropped assignment)
 *   - taken[numRoutedExperts] (uint8)
 */
template <typename T>
SD_KERNEL __launch_bounds__(256, 2) static void moeSharedExpertsKernel(
    const T* input,
    const T* routerWeights,
    const T* routedExpertWeights,
    const T* sharedGateProj,
    const T* sharedUpProj,
    const T* sharedDownProj,
    const T* routedExpertBias,
    T* output,
    T* routerProbsOut,
    sd::LongType* expertIndicesOut,
    const int* routeExpert,
    const kernelspec::DoubleOrFloat32AccT<T>* routeScore,
    const unsigned char* routeKeep,
    kernelspec::DoubleOrFloat32AccT<T>* hiddenScratch,
    const sd::LongType batchSize,
    const sd::LongType seqLen,
    const sd::LongType hiddenDim,
    const sd::LongType expertHidden,
    const sd::LongType sharedIntermediate,
    const int numRoutedExperts,
    const int topK,
    const int normalizeProbs,
    // Input strides
    const sd::LongType inBatchStride,
    const sd::LongType inSeqStride,
    const sd::LongType inDimStride,
    // Router strides
    const sd::LongType rtrDimStride,
    const sd::LongType rtrExpStride,
    // Expert strides
    const sd::LongType expExpStride,
    const sd::LongType expInStride,
    const sd::LongType expOutStride,
    // Shared gate strides
    const sd::LongType gateInStride,
    const sd::LongType gateOutStride,
    // Shared up strides
    const sd::LongType upInStride,
    const sd::LongType upOutStride,
    // Shared down strides
    const sd::LongType downInStride,
    const sd::LongType downOutStride,
    // Output strides
    const sd::LongType outBatchStride,
    const sd::LongType outSeqStride,
    const sd::LongType outDimStride,
    // Router probs strides (may be 0 if not requested)
    const sd::LongType rpBatchStride,
    const sd::LongType rpSeqStride,
    const sd::LongType rpExpStride,
    // Expert indices strides
    const sd::LongType eiBatchStride,
    const sd::LongType eiSeqStride,
    const sd::LongType eiKStride) {

    using AccT = kernelspec::DoubleOrFloat32AccT<T>;

    // Grid-stride over the tokens: the grid is bounded (moeSharedExpertsCuda_), so the optional global hidden scratch
    // is one AccT row per BLOCK, reused for every token the block takes, instead of one row per token of the whole
    // call. The shared-memory layout is per block exactly as before.
    const sd::LongType totalTokens = batchSize * seqLen;

    extern __shared__ char moeSharedRaw[];
    // The shared expert's intermediate leads the layout when it lives in shared memory. It ends at a multiple of
    // sizeof(AccT), so every array after it keeps the alignment of its own type.
    AccT* hiddenShared = reinterpret_cast<AccT*>(moeSharedRaw);
    // A global intermediate is the block's own scratch slot: the block recomputes it for every token it takes.
    AccT* hidden = hiddenScratch != nullptr ? hiddenScratch + blockIdx.x * sharedIntermediate : hiddenShared;
    AccT* routing = hiddenScratch == nullptr ? hiddenShared + sharedIntermediate : hiddenShared;
    AccT* expertScores = routing + numRoutedExperts;
    int* selectedExperts = reinterpret_cast<int*>(expertScores + topK);
    unsigned char* taken = reinterpret_cast<unsigned char*>(selectedExperts + topK);

    __shared__ AccT sTokenTile[kMoeSharedInTile];
    for (sd::LongType tokenIdx = blockIdx.x; tokenIdx < totalTokens; tokenIdx += gridDim.x) {
    const sd::LongType b = tokenIdx / seqLen;
    const sd::LongType s = tokenIdx % seqLen;

    const T* tokenIn = input + b * inBatchStride + s * inSeqStride;
    T* tokenOut = output + b * outBatchStride + s * outSeqStride;

    if (routeExpert == nullptr) {
        // No capacity limit: this block routes its own token
        moeSharedRouteToken<T, AccT>(tokenIn, routerWeights, hiddenDim, inDimStride, rtrDimStride, rtrExpStride,
                                     numRoutedExperts, topK, normalizeProbs, routing, taken, selectedExperts,
                                     expertScores,
                                     routerProbsOut != nullptr ? routerProbsOut + b * rpBatchStride + s * rpSeqStride
                                                               : nullptr,
                                     rpExpStride,
                                     expertIndicesOut != nullptr
                                         ? expertIndicesOut + b * eiBatchStride + s * eiSeqStride
                                         : nullptr,
                                     eiKStride, sTokenTile);
    } else {
        // A capacity limit binds: the token was routed by the routing kernel and the capacity kernel decided which of its
        // assignments stay. An assignment past its expert's capacity is marked -1 and skipped below.
        for (int k = threadIdx.x; k < topK; k += blockDim.x) {
            const sd::LongType a = tokenIdx * topK + k;
            selectedExperts[k] = routeKeep[a] ? routeExpert[a] : -1;
            expertScores[k] = routeScore[a];
        }
        __syncthreads();
    }

    // === Shared expert (SwiGLU), never capacity-limited: the intermediate, once per token ===
    // Tile tokenIn in 256-element shared-memory chunks so every thread reuses tokenIn from smem in exact
    // ascending id order (0-ULP identical to global loads).
    for (sd::LongType jBase = 0; jBase < sharedIntermediate; jBase += blockDim.x) {
        const sd::LongType j = jBase + threadIdx.x;
        AccT gateVal = static_cast<AccT>(0);
        AccT upVal = static_cast<AccT>(0);
        for (sd::LongType idBase = 0; idBase < hiddenDim; idBase += kMoeSharedInTile) {
            const int tileLen =
                (hiddenDim - idBase < kMoeSharedInTile) ? static_cast<int>(hiddenDim - idBase) : kMoeSharedInTile;
            for (int t = threadIdx.x; t < tileLen; t += blockDim.x) {
                sTokenTile[t] = static_cast<AccT>(tokenIn[(idBase + t) * inDimStride]);
            }
            __syncthreads();
            if (j < sharedIntermediate) {
                const T* gateCol = sharedGateProj + idBase * gateInStride + j * gateOutStride;
                const T* upCol = sharedUpProj + idBase * upInStride + j * upOutStride;
                for (int t = 0; t < tileLen; t++) {
                    const AccT inVal = sTokenTile[t];
                    gateVal += inVal * static_cast<AccT>(gateCol[static_cast<sd::LongType>(t) * gateInStride]);
                    upVal += inVal * static_cast<AccT>(upCol[static_cast<sd::LongType>(t) * upInStride]);
                }
            }
            __syncthreads();
        }
        if (j < sharedIntermediate) {
            gateVal = deviceSilu(gateVal);
            hidden[j] = gateVal * upVal;
        }
    }
    // Every thread reads the whole intermediate below
    __syncthreads();

    // Each thread handles part of the output dimensions. Tile tokenIn in shared memory across routed experts
    // so each 256-element input chunk is loaded once per d-tile and reused across all topK experts.
    for (sd::LongType dBase = 0; dBase < hiddenDim; dBase += blockDim.x) {
        const sd::LongType d = dBase + threadIdx.x;
        AccT value = static_cast<AccT>(0);
        if (d < hiddenDim) {
            // === Shared expert: down_proj over the intermediate, output[d] = sum_j hidden[j] * down_proj[j, d] ===
            const T* downCol = sharedDownProj + d * downOutStride;
            for (sd::LongType j = 0; j < sharedIntermediate; j++) {
                value += hidden[j] * static_cast<AccT>(downCol[j * downInStride]);
            }
        }

        // === Routed experts: each kept assignment adds its weighted result onto the shared output ===
        for (int k = 0; k < topK; k++) {
            const int expertIdx = selectedExperts[k];
            // Past its expert's capacity: dropped (uniform across all threads in the block)
            if (expertIdx < 0) continue;
            const AccT score = expertScores[k];
            const T* expertW = routedExpertWeights + expertIdx * expExpStride;

            AccT expertVal = static_cast<AccT>(0);
            for (sd::LongType idBase = 0; idBase < hiddenDim; idBase += kMoeSharedInTile) {
                const int tileLen =
                    (hiddenDim - idBase < kMoeSharedInTile) ? static_cast<int>(hiddenDim - idBase) : kMoeSharedInTile;
                for (int t = threadIdx.x; t < tileLen; t += blockDim.x) {
                    sTokenTile[t] = static_cast<AccT>(tokenIn[(idBase + t) * inDimStride]);
                }
                __syncthreads();
                if (d < hiddenDim) {
                    const T* expCol = expertW + idBase * expInStride + d * expOutStride;
                    for (int t = 0; t < tileLen; t++) {
                        expertVal += sTokenTile[t] * static_cast<AccT>(expCol[static_cast<sd::LongType>(t) * expInStride]);
                    }
                }
                __syncthreads();
            }
            if (d < hiddenDim) {
                if (routedExpertBias != nullptr) {
                    expertVal += static_cast<AccT>(routedExpertBias[expertIdx * expertHidden + d]);
                }
                value += score * expertVal;
            }
        }

        if (d < hiddenDim) {
            tokenOut[d * outDimStride] = static_cast<T>(value);
        }
    }
    }  // the grid stride over the tokens
}

template <typename T>
static void moeSharedExpertsCuda_(sd::LaunchContext* context,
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
    using AccT = kernelspec::DoubleOrFloat32AccT<T>;

    const auto batchSize = input->sizeAt(0);
    const auto seqLen = input->sizeAt(1);
    const auto hiddenDim = input->sizeAt(2);
    const auto expertHidden = routedExpertWeights->sizeAt(2);
    const auto sharedIntermediate = sharedGateProj->sizeAt(1);

    const sd::LongType totalTokens = batchSize * seqLen;
    // No token, nothing to route (and a launch of zero blocks is an invalid configuration)
    if (totalTokens == 0) return;

    // Per-expert capacity: ceil(capacityFactor * tokens * topK / numRoutedExperts) assignments, decided across the
    // tokens of the whole call; a factor <= 0 is unlimited
    const sd::LongType capacity = moeExpertCapacity("moeSharedExperts", capacityFactor, totalTokens, topK,
                                                    numRoutedExperts);
    const bool limited = capacity < totalTokens;

    // Registry key "moe_shared_experts": BLOCK = threads per block (<= 256, the kernels' __launch_bounds__(256, 2))
    auto dims = getLaunchDims("moe_shared_experts");
    const int blockSize = dims.y;
    if (blockSize < 1 || blockSize > 256) {
        THROW_EXCEPTION("moe_shared_experts: BLOCK_SIZE_MOE_SHARED_EXPERTS must be in [1, 256] (kernel __launch_bounds__)");
    }

    // Shared memory, in the kernels' layout: account for static tile + reduction scratch so
    // static + dynamic shared memory never exceeds the 48 KiB default shared-memory limit.
    const size_t staticShmemBytes = (static_cast<size_t>(kMoeSharedInTile) + 33u) * sizeof(AccT);
    const size_t sharedMemLimit = static_cast<size_t>(48) * 1024 - staticShmemBytes;
    const size_t sharedMemSize = (static_cast<size_t>(numRoutedExperts) + static_cast<size_t>(topK)) * sizeof(AccT) +
                                 static_cast<size_t>(topK) * sizeof(int) + static_cast<size_t>(numRoutedExperts);
    // Above the default 48 KiB dynamic shared-memory limit a launch fails asynchronously, long after its cause is clear
    if (sharedMemSize > sharedMemLimit) {
        std::string message = "moe_shared_experts: the per-token routing scratch needs " + std::to_string(sharedMemSize) +
                              " bytes of shared memory, over the 48 KiB limit (numRoutedExperts=" +
                              std::to_string(numRoutedExperts) + ", topK=" + std::to_string(topK) + ")";
        THROW_EXCEPTION(message.c_str());
    }

    // The shared expert's intermediate -- one AccT per shared-intermediate column, computed once per token -- leads the
    // expert kernel's layout when it fits in what the routing scratch leaves of the limit. A wider intermediate lives in
    // a global scratch row per BLOCK of a bounded grid instead (the kernel grid-strides over the tokens), so the limit
    // bounds the routing scratch alone and the intermediate scratch is bounded by a fixed budget, never by the call's
    // token count.
    const size_t hiddenBytes = static_cast<size_t>(sharedIntermediate) * sizeof(AccT);
    const bool hiddenInShared = sharedMemSize + hiddenBytes <= sharedMemLimit;
    const size_t expertSharedMemSize = hiddenInShared ? sharedMemSize + hiddenBytes : sharedMemSize;

    // The bounded grid: enough blocks to cover every token when that is small, otherwise the most the hidden-scratch
    // budget pays for (at least one block, which then grid-strides over all of them). A block's per-token sequence is
    // unchanged, so the results are bit-identical to one block per token.
    constexpr size_t kHiddenScratchBytes = 64 * 1024 * 1024;
    sd::LongType scratchCap =
        static_cast<sd::LongType>(kHiddenScratchBytes / (static_cast<size_t>(sharedIntermediate) * sizeof(AccT)));
    if (scratchCap < 1) scratchCap = 1;
    int gridTokens = static_cast<int>(totalTokens < scratchCap ? totalTokens : scratchCap);
    if (gridTokens < 1) gridTokens = 1;

    // Strides
    sd::LongType rpBatchStride = 0, rpSeqStride = 0, rpExpStride = 0;
    if (routerProbs != nullptr) {
        rpBatchStride = routerProbs->strideAt(0);
        rpSeqStride = routerProbs->strideAt(1);
        rpExpStride = routerProbs->strideAt(2);
    }
    sd::LongType eiBatchStride = 0, eiSeqStride = 0, eiKStride = 0;
    if (expertIndices != nullptr) {
        eiBatchStride = expertIndices->strideAt(0);
        eiSeqStride = expertIndices->strideAt(1);
        eiKStride = expertIndices->strideAt(2);
    }

    // The optional outputs and the optional bias are null entries of the lists: prepare/register skip them
    std::vector<NDArray*> writeList = {output, routerProbs, expertIndices};
    const std::vector<NDArray*> readList = {input, routerWeights, routedExpertWeights, sharedGateProj,
                                            sharedUpProj, sharedDownProj, routedExpertBias};

    // An intermediate that does not fit in shared memory: one row per BLOCK of the bounded grid (the kernel grid-strides
    // over the tokens, each block recomputing its slot per token), written and read by the expert kernel alone and
    // retired behind the stream that still reads it
    NDArray* hiddenScratch = nullptr;
    if (!hiddenInShared) {
        std::vector<sd::LongType> hiddenShape = {static_cast<sd::LongType>(gridTokens),
                                                 static_cast<sd::LongType>(sharedIntermediate)};
        hiddenScratch = new NDArray('c', hiddenShape, DataTypeUtils::fromT<AccT>(), context);
        writeList.push_back(hiddenScratch);
    }

    auto* stream = context->getCudaStream();
    const int normalize = normalizeProbs ? 1 : 0;

    // The expert kernel. Its routing is its own (null scratch) or the one the routing and capacity kernels left; its
    // shared-expert intermediate is in shared memory (null scratch) or in the block's row of the bounded global scratch.
    // The grid grid-strides over the tokens.
    auto launchExperts = [&](const int* routeExpertBuf, const AccT* routeScoreBuf, const unsigned char* routeKeepBuf) {
        moeSharedExpertsKernel<T><<<gridTokens, blockSize, expertSharedMemSize, *stream>>>(
            input->specialBufferasT<T>(), routerWeights->specialBufferasT<T>(),
            routedExpertWeights->specialBufferasT<T>(), sharedGateProj->specialBufferasT<T>(),
            sharedUpProj->specialBufferasT<T>(), sharedDownProj->specialBufferasT<T>(),
            routedExpertBias != nullptr ? routedExpertBias->specialBufferasT<T>() : nullptr,
            output->specialBufferasT<T>(),
            routerProbs != nullptr ? routerProbs->specialBufferasT<T>() : nullptr,
            expertIndices != nullptr ? expertIndices->specialBufferasT<sd::LongType>() : nullptr,
            routeExpertBuf, routeScoreBuf, routeKeepBuf,
            hiddenScratch != nullptr ? static_cast<AccT*>(hiddenScratch->specialBuffer()) : nullptr,
            batchSize, seqLen, hiddenDim, expertHidden, sharedIntermediate,
            numRoutedExperts, topK, normalize,
            // Input strides
            input->strideAt(0), input->strideAt(1), input->strideAt(2),
            // Router strides
            routerWeights->strideAt(0), routerWeights->strideAt(1),
            // Expert strides
            routedExpertWeights->strideAt(0), routedExpertWeights->strideAt(1), routedExpertWeights->strideAt(2),
            // Shared gate strides
            sharedGateProj->strideAt(0), sharedGateProj->strideAt(1),
            // Shared up strides
            sharedUpProj->strideAt(0), sharedUpProj->strideAt(1),
            // Shared down strides
            sharedDownProj->strideAt(0), sharedDownProj->strideAt(1),
            // Output strides
            output->strideAt(0), output->strideAt(1), output->strideAt(2),
            // Router probs strides
            rpBatchStride, rpSeqStride, rpExpStride,
            // Expert indices strides
            eiBatchStride, eiSeqStride, eiKStride);
        DebugHelper::checkGlobalErrorCode("moeSharedExperts kernel failed");
    };

    if (!limited) {
        NDArray::prepareSpecialUse(writeList, readList);
        launchExperts(nullptr, nullptr, nullptr);
        NDArray::registerSpecialUse(writeList, readList);
        MmulHelper::deleteTemporary(hiddenScratch);
        return;
    }

    // A capacity limit binds: the routing of every token is complete before any assignment is decided, so the routing
    // kernel runs first, then the capacity kernel (which assignments stay), then the expert kernel. The routing
    // scratch -- one entry per (token, rank) -- is released stream-ordered when this returns.
    std::vector<sd::LongType> routeShape = {totalTokens, static_cast<sd::LongType>(topK)};
    NDArray routeExpert('c', routeShape, sd::DataType::INT32, context);
    NDArray routeScore('c', routeShape, DataTypeUtils::fromT<AccT>(), context);
    NDArray routeKeep('c', routeShape, sd::DataType::UINT8, context);
    writeList.push_back(&routeExpert);
    writeList.push_back(&routeScore);
    writeList.push_back(&routeKeep);

    NDArray::prepareSpecialUse(writeList, readList);

    int* routeExpertBuf = static_cast<int*>(routeExpert.specialBuffer());
    AccT* routeScoreBuf = static_cast<AccT*>(routeScore.specialBuffer());
    unsigned char* routeKeepBuf = static_cast<unsigned char*>(routeKeep.specialBuffer());

    moeSharedRoutingKernel<T><<<totalTokens, blockSize, sharedMemSize, *stream>>>(
        input->specialBufferasT<T>(), routerWeights->specialBufferasT<T>(),
        routerProbs != nullptr ? routerProbs->specialBufferasT<T>() : nullptr,
        expertIndices != nullptr ? expertIndices->specialBufferasT<sd::LongType>() : nullptr,
        routeExpertBuf, routeScoreBuf,
        batchSize, seqLen, hiddenDim,
        numRoutedExperts, topK, normalize,
        input->strideAt(0), input->strideAt(1), input->strideAt(2),
        routerWeights->strideAt(0), routerWeights->strideAt(1),
        rpBatchStride, rpSeqStride, rpExpStride,
        eiBatchStride, eiSeqStride, eiKStride);
    DebugHelper::checkGlobalErrorCode("moeSharedRouting kernel failed");

    // One block per routed expert, each scanning the whole token-ordered assignment list
    moeExpertCapacityKernel<<<numRoutedExperts, blockSize, static_cast<size_t>(blockSize) * sizeof(sd::LongType),
                              *stream>>>(routeExpertBuf, routeKeepBuf, totalTokens * topK, capacity);
    DebugHelper::checkGlobalErrorCode("moeSharedCapacity kernel failed");

    launchExperts(routeExpertBuf, routeScoreBuf, routeKeepBuf);

    NDArray::registerSpecialUse(writeList, readList);
    MmulHelper::deleteTemporary(hiddenScratch);
}

BUILD_SINGLE_TEMPLATE(void moeSharedExpertsCuda_,
                      (sd::LaunchContext* context, NDArray* input, NDArray* routerWeights,
                       NDArray* routedExpertWeights, NDArray* sharedGateProj, NDArray* sharedUpProj,
                       NDArray* sharedDownProj, NDArray* routedExpertBias,
                       NDArray* output, NDArray* routerProbs, NDArray* expertIndices,
                       int numRoutedExperts, int topK, bool normalizeProbs, double capacityFactor),
                      SD_FLOAT_TYPES);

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
    // The kernels write the output and the router probabilities as the input's floating type and the indices as INT64
    if (output->dataType() != input->dataType() ||
        (routerProbs != nullptr && routerProbs->dataType() != input->dataType()))
        THROW_EXCEPTION("moeSharedExperts: the output and the router probabilities must be of the input's data type");
    if (expertIndices != nullptr && expertIndices->dataType() != sd::DataType::INT64)
        THROW_EXCEPTION("moeSharedExperts: the expert indices must be INT64");
    BUILD_SINGLE_SELECTOR(input->dataType(), moeSharedExpertsCuda_,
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
