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
#include <execution/cuda/LaunchDims.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/mixture_of_experts.h>
#include <system/selective_rendering.h>

#include <string>
#include <vector>

#if NOT_EXCLUDED(OP_mixture_of_experts)

// The capacity kernel is a file-local kernel: it is defined here only for a TU that renders the op and launches it
#include <ops/declarable/helpers/cuda/moe_expert_capacity.cuh>

namespace sd {
namespace ops {
namespace helpers {

// Routes one token. Called by every thread of the block (it synchronizes): the router logits over every expert are spread
// over the threads (and written to routerLogits when requested), thread 0 takes the softmax and the top-K selection, and
// the router probabilities and the selected expert indices are written by the threads in parallel. Every router logit, the
// softmax over the experts, the top-K scores and their optional renormalization are held in AccT (DOUBLE for a DOUBLE
// operand, FLOAT32 for the others -- the accumulator cpu/mixture_of_experts.cpp takes) and are rounded to T once, when
// stored. The top-K selection runs over the untouched probabilities with a taken flag per expert, so a reported index is
// always the expert's own (a selection that swapped values in place would report the position a value was moved to),
// descending by probability with the lower expert index first among equal probabilities -- the order the CPU helper
// selects in.
//
// On return selectedExperts[0..topK) and expertScores[0..topK) are visible to every thread of the block.
//
// Dynamic shared memory, each array at an offset that is a multiple of its own alignment (the host sizes it in
// mixtureOfExpertsSimpleCuda_):
//   [numExperts AccT routing probabilities][topK AccT selected scores][topK int selected experts][numExperts uint8 taken]
template <typename T, typename AccT>
SD_DEVICE static void mixtureRouteToken(const T* tokenInput, const T* gatingWeights, const sd::LongType hiddenDim,
                                        const sd::LongType inDimStride, const sd::LongType gatingDimStride,
                                        const sd::LongType gatingExpStride, const int numExperts, const int topK,
                                        const int normalizeProbs, AccT* routing, unsigned char* taken,
                                        int* selectedExperts, AccT* expertScores, T* routerLogitsToken,
                                        const sd::LongType logitsExpStride, T* routerProbsToken,
                                        const sd::LongType probsExpStride, sd::LongType* expertIndicesToken,
                                        const sd::LongType indicesTopKStride) {
    // Router logits: input @ gatingWeights. Each thread handles part of the experts.
    for (int e = threadIdx.x; e < numExperts; e += blockDim.x) {
        AccT logit = static_cast<AccT>(0);
        for (sd::LongType d = 0; d < hiddenDim; d++) {
            logit += static_cast<AccT>(tokenInput[d * inDimStride]) *
                     static_cast<AccT>(gatingWeights[d * gatingDimStride + e * gatingExpStride]);
        }
        routing[e] = logit;
        if (routerLogitsToken != nullptr) {
            routerLogitsToken[e * logitsExpStride] = static_cast<T>(logit);
        }
    }
    __syncthreads();

    // Thread 0 performs the softmax over every expert and the top-K selection
    if (threadIdx.x == 0) {
        // Max-subtracted so the exponent never overflows. The clamped sd_exp is the exp the CPU helper takes.
        AccT maxVal = routing[0];
        for (int e = 1; e < numExperts; e++) {
            if (routing[e] > maxVal) maxVal = routing[e];
        }
        AccT sum = static_cast<AccT>(0);
        for (int e = 0; e < numExperts; e++) {
            routing[e] = sd::math::sd_exp<AccT, AccT>(routing[e] - maxVal);
            sum += routing[e];
        }
        for (int e = 0; e < numExperts; e++) {
            routing[e] /= sum;
        }

        // Top-K by repeated selection over the untouched probabilities (K <= numExperts, so an untaken expert remains)
        for (int e = 0; e < numExperts; e++) {
            taken[e] = 0;
        }
        for (int k = 0; k < topK; k++) {
            int best = -1;
            for (int e = 0; e < numExperts; e++) {
                if (taken[e]) continue;
                if (best < 0 || routing[e] > routing[best]) best = e;
            }
            taken[best] = 1;
            selectedExperts[k] = best;
            expertScores[k] = routing[best];
        }

        // Optionally renormalize scores.
        // WARNING: renormalization amplifies gradients by ~numExperts/topK in the
        // backward pass (the "~30x too large gradients" bug).  Only enable for
        // inference-only (non-training) use.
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

    // The router probabilities (softmax over every expert, before the selection, any renormalization and any capacity
    // drop) and the selected expert indices (the router's selection, also for an assignment the capacity drops), each
    // written by the threads of the block in parallel
    if (routerProbsToken != nullptr) {
        for (int e = threadIdx.x; e < numExperts; e += blockDim.x) {
            routerProbsToken[e * probsExpStride] = static_cast<T>(routing[e]);
        }
    }
    if (expertIndicesToken != nullptr) {
        for (int k = threadIdx.x; k < topK; k += blockDim.x) {
            expertIndicesToken[k * indicesTopKStride] = static_cast<sd::LongType>(selectedExperts[k]);
        }
    }
}

/**
 * Routing kernel, launched only when a capacity limit binds: one block per token. Routes the token exactly as the expert
 * kernel does without a limit -- including the router logits, probabilities and indices it writes -- and hands the
 * selection to the capacity kernel and to the expert kernel (routeExpert / routeScore, [totalTokens * topK], token-major).
 */
template <typename T>
SD_KERNEL __launch_bounds__(128, 4) static void mixtureOfExpertsRoutingKernel(
    const T* input,
    const T* gatingWeights,
    T* routerProbs,
    sd::LongType* expertIndices,
    T* routerLogits,
    int* routeExpert,
    kernelspec::DoubleOrFloat32AccT<T>* routeScore,
    const sd::LongType batchSize,
    const sd::LongType seqLen,
    const sd::LongType hiddenDim,
    const int numExperts,
    const int topK,
    const int normalizeProbs,
    const sd::LongType inBatchStride,
    const sd::LongType inSeqStride,
    const sd::LongType inDimStride,
    const sd::LongType gatingDimStride,
    const sd::LongType gatingExpStride,
    const sd::LongType probsBatchStride,
    const sd::LongType probsSeqStride,
    const sd::LongType probsExpStride,
    const sd::LongType logitsBatchStride,
    const sd::LongType logitsSeqStride,
    const sd::LongType logitsExpStride,
    const sd::LongType indicesBatchStride,
    const sd::LongType indicesSeqStride,
    const sd::LongType indicesTopKStride) {

    using AccT = kernelspec::DoubleOrFloat32AccT<T>;

    const sd::LongType tokenIdx = blockIdx.x;
    if (tokenIdx >= batchSize * seqLen) return;

    const sd::LongType b = tokenIdx / seqLen;
    const sd::LongType s = tokenIdx % seqLen;

    const T* tokenInput = input + b * inBatchStride + s * inSeqStride;

    extern __shared__ char moeSharedRaw[];
    AccT* routing = reinterpret_cast<AccT*>(moeSharedRaw);
    AccT* expertScores = routing + numExperts;
    int* selectedExperts = reinterpret_cast<int*>(expertScores + topK);
    unsigned char* taken = reinterpret_cast<unsigned char*>(selectedExperts + topK);

    mixtureRouteToken<T, AccT>(tokenInput, gatingWeights, hiddenDim, inDimStride, gatingDimStride, gatingExpStride,
                               numExperts, topK, normalizeProbs, routing, taken, selectedExperts, expertScores,
                               routerLogits != nullptr ? routerLogits + b * logitsBatchStride + s * logitsSeqStride
                                                       : nullptr,
                               logitsExpStride,
                               routerProbs != nullptr ? routerProbs + b * probsBatchStride + s * probsSeqStride
                                                      : nullptr,
                               probsExpStride,
                               expertIndices != nullptr ? expertIndices + b * indicesBatchStride + s * indicesSeqStride
                                                        : nullptr,
                               indicesTopKStride);

    for (int k = threadIdx.x; k < topK; k += blockDim.x) {
        routeExpert[tokenIdx * topK + k] = selectedExperts[k];
        routeScore[tokenIdx * topK + k] = expertScores[k];
    }
}

/**
 * One block per token. Every router logit, the softmax over the experts, the top-K scores, each expert's dot products and
 * the weighted sum across the selected experts are held in AccT and are rounded to T once, when stored.
 *
 * Without a capacity limit routeExpert is null and the block routes its own token. With one, the routing kernel has routed
 * every token (routeExpert / routeScore) and the capacity kernel has decided which assignments stay (routeKeep): an
 * assignment past its expert's capacity is dropped, so it contributes nothing for this token and expert; its score is not
 * redistributed and nothing is renormalized.
 *
 * Dynamic shared memory: see mixtureRouteToken; the same layout in both modes.
 */
template <typename T>
SD_KERNEL __launch_bounds__(128, 4) static void mixtureOfExpertsKernel(
    const T* input,
    const T* gatingWeights,
    const T* expertWeights,
    const T* expertBias,
    T* output,
    T* routerProbs,
    sd::LongType* expertIndices,
    T* routerLogits,
    const int* routeExpert,
    const kernelspec::DoubleOrFloat32AccT<T>* routeScore,
    const unsigned char* routeKeep,
    const sd::LongType batchSize,
    const sd::LongType seqLen,
    const sd::LongType hiddenDim,
    const sd::LongType expertDim,
    const int numExperts,
    const int topK,
    const int normalizeProbs,
    const sd::LongType inBatchStride,
    const sd::LongType inSeqStride,
    const sd::LongType inDimStride,
    const sd::LongType gatingDimStride,
    const sd::LongType gatingExpStride,
    const sd::LongType expExpStride,
    const sd::LongType expInStride,
    const sd::LongType expOutStride,
    const sd::LongType outBatchStride,
    const sd::LongType outSeqStride,
    const sd::LongType outDimStride,
    const sd::LongType probsBatchStride,
    const sd::LongType probsSeqStride,
    const sd::LongType probsExpStride,
    const sd::LongType logitsBatchStride,
    const sd::LongType logitsSeqStride,
    const sd::LongType logitsExpStride,
    const sd::LongType indicesBatchStride,
    const sd::LongType indicesSeqStride,
    const sd::LongType indicesTopKStride) {

    using AccT = kernelspec::DoubleOrFloat32AccT<T>;

    // Each block handles one token
    const sd::LongType tokenIdx = blockIdx.x;
    const sd::LongType totalTokens = batchSize * seqLen;

    if (tokenIdx >= totalTokens) return;

    const sd::LongType b = tokenIdx / seqLen;
    const sd::LongType s = tokenIdx % seqLen;

    const T* tokenInput = input + b * inBatchStride + s * inSeqStride;
    T* tokenOutput = output + b * outBatchStride + s * outSeqStride;

    extern __shared__ char moeSharedRaw[];
    AccT* routing = reinterpret_cast<AccT*>(moeSharedRaw);
    AccT* expertScores = routing + numExperts;
    int* selectedExperts = reinterpret_cast<int*>(expertScores + topK);
    unsigned char* taken = reinterpret_cast<unsigned char*>(selectedExperts + topK);

    if (routeExpert == nullptr) {
        // No capacity limit: this block routes its own token
        mixtureRouteToken<T, AccT>(tokenInput, gatingWeights, hiddenDim, inDimStride, gatingDimStride, gatingExpStride,
                                   numExperts, topK, normalizeProbs, routing, taken, selectedExperts, expertScores,
                                   routerLogits != nullptr ? routerLogits + b * logitsBatchStride + s * logitsSeqStride
                                                           : nullptr,
                                   logitsExpStride,
                                   routerProbs != nullptr ? routerProbs + b * probsBatchStride + s * probsSeqStride
                                                          : nullptr,
                                   probsExpStride,
                                   expertIndices != nullptr
                                       ? expertIndices + b * indicesBatchStride + s * indicesSeqStride
                                       : nullptr,
                                   indicesTopKStride);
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

    // Each thread handles part of the output dimensions. expert_dim == hidden_dim (checked at the entry point), so every
    // output element of the token is written here and no zero-fill precedes it.
    for (sd::LongType od = threadIdx.x; od < expertDim; od += blockDim.x) {
        AccT accumulator = static_cast<AccT>(0);

        for (int k = 0; k < topK; k++) {
            const int expertIdx = selectedExperts[k];
            // Past its expert's capacity: dropped
            if (expertIdx < 0) continue;
            const AccT score = expertScores[k];

            const T* expertW = expertWeights + expertIdx * expExpStride;

            AccT expertVal = static_cast<AccT>(0);
            for (sd::LongType id = 0; id < hiddenDim; id++) {
                expertVal += static_cast<AccT>(tokenInput[id * inDimStride]) *
                             static_cast<AccT>(expertW[id * expInStride + od * expOutStride]);
            }

            if (expertBias != nullptr) {
                expertVal += static_cast<AccT>(expertBias[expertIdx * expertDim + od]);
            }

            accumulator += score * expertVal;
        }

        tokenOutput[od * outDimStride] = static_cast<T>(accumulator);
    }
}

template <typename T>
static void mixtureOfExpertsSimpleCuda_(sd::LaunchContext* context,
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
    using AccT = kernelspec::DoubleOrFloat32AccT<T>;

    const auto batchSize = input->sizeAt(0);
    const auto seqLen = input->sizeAt(1);
    const auto hiddenDim = input->sizeAt(2);
    const auto expertDim = expertWeights->sizeAt(2);

    const sd::LongType totalTokens = batchSize * seqLen;
    // No token, nothing to route (and a launch of zero blocks is an invalid configuration)
    if (totalTokens == 0) return;

    // Per-expert capacity (ADR-0186), decided across the tokens of the whole call. A token selects an expert at most
    // once, so a capacity of `totalTokens` or more never binds.
    const bool limited = expertCapacity > 0 && expertCapacity < totalTokens;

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

    // Registry key "mixture_of_experts": GRID unused (one block per token), BLOCK = threads per block (<= 128, the kernel's
    // __launch_bounds__(128, 4)), SHARED = floor on the derived routing scratch. Validated before the bracket below opens.
    const dim3 dims = getGridStrideLaunchDims("mixture_of_experts", totalTokens);
    if (dims.y > 128) {
        THROW_EXCEPTION("mixture_of_experts: BLOCK_SIZE_MIXTURE_OF_EXPERTS must be <= 128 (kernel __launch_bounds__)");
    }
    const int blockSize = static_cast<int>(dims.y);

    // Shared memory, in the kernel's layout: the routing probabilities and the selected scores (AccT), the selected experts
    // (int), then the taken flag of every expert (one byte)
    size_t sharedMemSize = (static_cast<size_t>(numExperts) + static_cast<size_t>(topK)) * sizeof(AccT) +
                           static_cast<size_t>(topK) * sizeof(int) + static_cast<size_t>(numExperts);
    if (dims.z > sharedMemSize) sharedMemSize = dims.z;
    // Above the default 48 KiB dynamic shared-memory limit a launch fails asynchronously, long after its cause is clear
    if (sharedMemSize > static_cast<size_t>(48) * 1024) {
        std::string message = "mixture_of_experts: the per-token routing scratch needs " + std::to_string(sharedMemSize) +
                              " bytes of shared memory, over the 48 KiB limit (numExperts=" +
                              std::to_string(numExperts) + ", topK=" + std::to_string(topK) + ")";
        THROW_EXCEPTION(message.c_str());
    }

    // The optional outputs and the optional bias are null entries of the lists: prepare/register skip them
    std::vector<NDArray*> writeList = {output, routerProbs, expertIndices, routerLogits};
    const std::vector<NDArray*> readList = {input, gatingWeights, expertWeights, expertBias};

    auto* stream = context->getCudaStream();
    const int normalize = normalizeProbs ? 1 : 0;

    // The expert kernel. Its routing is its own (null scratch) or the one the routing and capacity kernels left.
    auto launchExperts = [&](const int* routeExpertBuf, const AccT* routeScoreBuf, const unsigned char* routeKeepBuf) {
        mixtureOfExpertsKernel<T><<<totalTokens, blockSize, sharedMemSize, *stream>>>(
            input->specialBufferasT<T>(), gatingWeights->specialBufferasT<T>(), expertWeights->specialBufferasT<T>(),
            expertBias != nullptr ? expertBias->specialBufferasT<T>() : nullptr,
            output->specialBufferasT<T>(),
            routerProbs != nullptr ? routerProbs->specialBufferasT<T>() : nullptr,
            expertIndices != nullptr ? expertIndices->specialBufferasT<sd::LongType>() : nullptr,
            routerLogits != nullptr ? routerLogits->specialBufferasT<T>() : nullptr,
            routeExpertBuf, routeScoreBuf, routeKeepBuf,
            batchSize, seqLen, hiddenDim, expertDim,
            numExperts, topK, normalize,
            inBatchStride, inSeqStride, inDimStride,
            gatingDimStride, gatingExpStride,
            expExpStride, expInStride, expOutStride,
            outBatchStride, outSeqStride, outDimStride,
            probsBatchStride, probsSeqStride, probsExpStride,
            logitsBatchStride, logitsSeqStride, logitsExpStride,
            indicesBatchStride, indicesSeqStride, indicesTopKStride);
        DebugHelper::checkGlobalErrorCode("mixtureOfExperts kernel failed");
    };

    if (!limited) {
        NDArray::prepareSpecialUse(writeList, readList);
        launchExperts(nullptr, nullptr, nullptr);
        // Outputs written on the launch stream: tick the device write so a later host read goes
        // through DataBuffer::syncToPrimary (stream-scoped) instead of a barrier here.
        NDArray::registerSpecialUse(writeList, readList);
        return;
    }

    // A capacity limit binds: the routing of every token is complete before any assignment is decided, so the routing
    // kernel runs first, then the capacity kernel (which assignments stay), then the expert kernel. The routing scratch --
    // one entry per (token, rank) -- is released stream-ordered when this returns.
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

    mixtureOfExpertsRoutingKernel<T><<<totalTokens, blockSize, sharedMemSize, *stream>>>(
        input->specialBufferasT<T>(), gatingWeights->specialBufferasT<T>(),
        routerProbs != nullptr ? routerProbs->specialBufferasT<T>() : nullptr,
        expertIndices != nullptr ? expertIndices->specialBufferasT<sd::LongType>() : nullptr,
        routerLogits != nullptr ? routerLogits->specialBufferasT<T>() : nullptr,
        routeExpertBuf, routeScoreBuf,
        batchSize, seqLen, hiddenDim,
        numExperts, topK, normalize,
        inBatchStride, inSeqStride, inDimStride,
        gatingDimStride, gatingExpStride,
        probsBatchStride, probsSeqStride, probsExpStride,
        logitsBatchStride, logitsSeqStride, logitsExpStride,
        indicesBatchStride, indicesSeqStride, indicesTopKStride);
    DebugHelper::checkGlobalErrorCode("mixtureOfExpertsRouting kernel failed");

    // One block per expert, each scanning the whole token-ordered assignment list
    moeExpertCapacityKernel<<<numExperts, blockSize, static_cast<size_t>(blockSize) * sizeof(sd::LongType), *stream>>>(
        routeExpertBuf, routeKeepBuf, totalTokens * topK, expertCapacity);
    DebugHelper::checkGlobalErrorCode("mixtureOfExpertsCapacity kernel failed");

    launchExperts(routeExpertBuf, routeScoreBuf, routeKeepBuf);

    NDArray::registerSpecialUse(writeList, readList);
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
    // The kernel writes the output and the router rows as the input's floating type and the indices as INT64
    if (output->dataType() != input->dataType() ||
        (routerProbs != nullptr && routerProbs->dataType() != input->dataType()) ||
        (routerLogits != nullptr && routerLogits->dataType() != input->dataType()))
        THROW_EXCEPTION("mixtureOfExpertsSimple: the output, router probabilities and router logits must be of the "
                        "input's data type");
    if (expertIndices != nullptr && expertIndices->dataType() != sd::DataType::INT64)
        THROW_EXCEPTION("mixtureOfExpertsSimple: the expert indices must be INT64");
    BUILD_SINGLE_SELECTOR(input->dataType(), mixtureOfExpertsSimpleCuda_,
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

    if (expertWeights.size() == 1) {
        // Note: normalizeProbs=false to avoid ~numExperts/topK gradient amplification.
        mixtureOfExpertsSimple(context, input, gatingWeights, expertWeights[0],
                                expertBias.empty() ? nullptr : expertBias[0],
                                output, numExperts, topK, false, nullptr, expertIndices, routerLogits,
                                static_cast<sd::LongType>(expertCapacity));
    } else {
        THROW_EXCEPTION("mixtureOfExperts: Multiple expert weight tensors not yet supported");
    }
}

BUILD_SINGLE_TEMPLATE(void mixtureOfExpertsSimpleCuda_,
                      (sd::LaunchContext* context, NDArray* input, NDArray* gatingWeights,
                       NDArray* expertWeights, NDArray* expertBias, NDArray* output,
                       int numExperts, int topK, bool normalizeProbs,
                       NDArray* routerProbs, NDArray* expertIndices, NDArray* routerLogits,
                       sd::LongType expertCapacity),
                      SD_FLOAT_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
