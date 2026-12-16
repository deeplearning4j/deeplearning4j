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
// MoE routing CUDA kernels:
// - Sigmoid top-K routing (DeepSeek V3/R1)
// - Softmax top-K routing with softcap
// - Align block size (sort + pad for batched GEMM)
// - Sum reduce (weighted expert output aggregation)
//

#include <cuda_runtime.h>
#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>
#include <execution/cuda/LaunchDims.h>
#include <array/NDArray.h>
#include <array/NDArrayFactory.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <system/type_boilerplate.h>
#include <types/float16.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/moe_routing.h>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>

namespace sd {
namespace ops {
namespace helpers {

constexpr int MOE_WARP_SIZE = 32;

// Named launch dims of one MoE kernel (registry keys "moe_topk_gate", "moe_assign_map", "moe_sum_reduce"). The shared validator
// bounds BLOCK to [1, 1024] and SHARED to [0, 48 KiB]; maxBlock is the kernel's own __launch_bounds__ ceiling (128 for the
// top-K gate kernels, 256 for the count / sort kernels). GRID is unused for all three keys: the gate and sum-reduce kernels run
// one block per token, the count / sort kernels are one-thread-per-assignment with no stride. SHARED is a floor on the derived
// scratch. Called before the public entry's first prepareSpecialUse.
static dim3 moeNamedDims(const char* key, LongType work, unsigned int maxBlock) {
    const dim3 dims = getGridStrideLaunchDims(key, work);
    if (dims.y > maxBlock) {
        THROW_EXCEPTION("moe_routing: the block size exceeds the kernel's __launch_bounds__");
    }
    return dims;
}

// Every score, softmax term and routing weight of the top-K kernels is held in AccT, the
// DOUBLE_OR_FLOAT32 accumulator over the logit storage T (kernelspec/AccumulatorPolicyTypes.h) -- the
// accumulator cpu/moe_routing.cpp takes -- and converts into T once, at the store. The dynamic shared
// block is laid out as [numExperts AccT scores][topK AccT values][topK int32 indices], so each
// array sits at an offset that is a multiple of its own alignment.
template <typename T>
using MoeAccT = kernelspec::DoubleOrFloat32AccT<T>;

// exp of the softmax terms, whose argument is <= 0: the approximate single-precision intrinsic for a
// FLOAT32 accumulator, the accurate exp for DOUBLE.
SD_DEVICE SD_INLINE float moeSoftmaxExp(float x) { return __expf(x); }
SD_DEVICE SD_INLINE double moeSoftmaxExp(double x) { return exp(x); }

//////////////////////////////////////////////////////////////////////////////
// Sigmoid top-K routing kernel
// One block per token. Computes sigmoid scores and selects top-K experts.
//////////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL __launch_bounds__(128, 4) void moeTopkSigmoidKernel(
    const T* __restrict__ gatingLogits,     // [numTokens, numExperts]
    const T* __restrict__ expertBias,       // [numExperts] or nullptr
    T* __restrict__ expertScores,           // [numTokens, topK]
    int32_t* __restrict__ expertIndices,    // [numTokens, topK]
    const LongType numTokens,
    const int numExperts,
    const int topK,
    const bool renormalize,
    const float routingScale) {
    using AccT = MoeAccT<T>;

    const LongType token = blockIdx.x;
    if (token >= numTokens) return;

    extern __shared__ char sharedMemRaw[];
    AccT* scores = reinterpret_cast<AccT*>(sharedMemRaw);
    AccT* topKVal = scores + numExperts;
    int32_t* topKIdx = reinterpret_cast<int32_t*>(topKVal + topK);

    const T* tokenLogits = gatingLogits + token * numExperts;

    // Step 1: Compute sigmoid scores
    for (int e = threadIdx.x; e < numExperts; e += blockDim.x) {
        AccT logit = static_cast<AccT>(tokenLogits[e]);
        if (expertBias != nullptr) {
            logit += static_cast<AccT>(expertBias[e]);
        }
        // sigmoid: 1 / (1 + exp(-x)). The logit is unbounded, so this must be
        // the clamped sd_exp the eager CPU helper uses (moe_routing.cpp), not
        // the approximate __expf intrinsic: their results diverge for large |x|
        // and the scores feed the top-K ordering.
        scores[e] = static_cast<AccT>(1) / (static_cast<AccT>(1) + sd::math::sd_exp<AccT, AccT>(-logit));
    }
    __syncthreads();

    // Step 2: Thread 0 performs top-K selection
    if (threadIdx.x == 0) {
        // Initialize top-K with -inf
        for (int k = 0; k < topK; k++) {
            topKVal[k] = static_cast<AccT>(-1e30);
            topKIdx[k] = -1;
        }

        // Selection sort for top-K
        for (int e = 0; e < numExperts; e++) {
            AccT score = scores[e];

            // Check if this score should replace the smallest in top-K
            int minK = 0;
            AccT minVal = topKVal[0];
            for (int k = 1; k < topK; k++) {
                if (topKVal[k] < minVal) {
                    minVal = topKVal[k];
                    minK = k;
                }
            }

            if (score > minVal) {
                topKVal[minK] = score;
                topKIdx[minK] = e;
            }
        }

        // Optional renormalization
        AccT scoreSum = static_cast<AccT>(0);
        if (renormalize) {
            for (int k = 0; k < topK; k++) {
                scoreSum += topKVal[k];
            }
            if (scoreSum == static_cast<AccT>(0)) scoreSum = static_cast<AccT>(1);
        }

        // Write output
        T* tokenScores = expertScores + token * topK;
        int32_t* tokenIndices = expertIndices + token * topK;
        const AccT scale = static_cast<AccT>(routingScale);
        for (int k = 0; k < topK; k++) {
            AccT finalScore = topKVal[k] * scale;
            if (renormalize) {
                finalScore = (topKVal[k] / scoreSum) * scale;
            }
            tokenScores[k] = static_cast<T>(finalScore);
            tokenIndices[k] = topKIdx[k];
        }
    }
}

//////////////////////////////////////////////////////////////////////////////
// Softmax top-K routing kernel with optional softcap
//////////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL __launch_bounds__(128, 4) void moeTopkSoftmaxKernel(
    const T* __restrict__ gatingLogits,     // [numTokens, numExperts]
    T* __restrict__ expertScores,           // [numTokens, topK]
    int32_t* __restrict__ expertIndices,    // [numTokens, topK]
    const LongType numTokens,
    const int numExperts,
    const int topK,
    const bool renormalize,
    const float softcapScale) {
    using AccT = MoeAccT<T>;

    const LongType token = blockIdx.x;
    if (token >= numTokens) return;

    extern __shared__ char sharedMemRaw[];
    AccT* scores = reinterpret_cast<AccT*>(sharedMemRaw);
    AccT* topKVal = scores + numExperts;
    int32_t* topKIdx = reinterpret_cast<int32_t*>(topKVal + topK);

    const T* tokenLogits = gatingLogits + token * numExperts;

    // Step 1: Load logits with optional softcap and find block-wide max in parallel
    const AccT softcap = static_cast<AccT>(softcapScale);
    AccT localMax = std::is_same<AccT, double>::value ? static_cast<AccT>(-1e308) : static_cast<AccT>(-3.402823466e+38f);
    for (int e = threadIdx.x; e < numExperts; e += blockDim.x) {
        AccT logit = static_cast<AccT>(tokenLogits[e]);
        if (softcapScale > 0.0f) {
            logit = sd::math::sd_tanh<AccT, AccT>(logit / softcap) * softcap;
        }
        scores[e] = logit;
        if (logit > localMax) localMax = logit;
    }

    __shared__ AccT sReduce[32];
    __shared__ AccT sScalar;
    const AccT blockMax = sd::device::blockReduceMax(localMax, sReduce);
    if (threadIdx.x == 0) sScalar = blockMax;
    __syncthreads();
    const AccT maxVal = sScalar;

    // Step 2: Parallel exp and sum across all threads in the block
    AccT localSum = static_cast<AccT>(0);
    for (int e = threadIdx.x; e < numExperts; e += blockDim.x) {
        const AccT ex = moeSoftmaxExp(scores[e] - maxVal);
        scores[e] = ex;
        localSum += ex;
    }
    const AccT blockSum = sd::device::blockReduceSum(localSum, sReduce);
    if (threadIdx.x == 0) sScalar = blockSum;
    __syncthreads();
    const AccT sumExp = sScalar;

    for (int e = threadIdx.x; e < numExperts; e += blockDim.x) {
        scores[e] /= sumExp;
    }
    __syncthreads();

    // Step 3: Thread 0 performs exact top-K selection and optional renormalization
    if (threadIdx.x == 0) {
        for (int k = 0; k < topK; k++) {
            topKVal[k] = static_cast<AccT>(-1e30);
            topKIdx[k] = -1;
        }

        for (int e = 0; e < numExperts; e++) {
            int minK = 0;
            AccT minVal = topKVal[0];
            for (int k = 1; k < topK; k++) {
                if (topKVal[k] < minVal) { minVal = topKVal[k]; minK = k; }
            }
            if (scores[e] > minVal) {
                topKVal[minK] = scores[e];
                topKIdx[minK] = e;
            }
        }

        // Optional renormalization of top-K scores
        if (renormalize) {
            AccT topSum = static_cast<AccT>(0);
            for (int k = 0; k < topK; k++) topSum += topKVal[k];
            if (topSum > static_cast<AccT>(0)) {
                for (int k = 0; k < topK; k++) topKVal[k] /= topSum;
            }
        }

        // Write output
        T* tokenScores = expertScores + token * topK;
        int32_t* tokenIndices = expertIndices + token * topK;
        for (int k = 0; k < topK; k++) {
            tokenScores[k] = static_cast<T>(topKVal[k]);
            tokenIndices[k] = topKIdx[k];
        }
    }
}

//////////////////////////////////////////////////////////////////////////////
// MoE align block size kernel
// Phase 1: Count tokens per expert (atomicAdd)
// Phase 2: Compute expert offsets (prefix sum)
// Phase 3: Sort tokens into expert-major order
//////////////////////////////////////////////////////////////////////////////
SD_KERNEL __launch_bounds__(256, 2) void moeCountTokensKernel(
    const int32_t* __restrict__ expertIndices,  // [numTokens, topK]
    int32_t* __restrict__ tokenCounts,          // [numExperts] (atomically incremented)
    const LongType numTokens,
    const int topK) {

    const LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType totalAssignments = numTokens * topK;
    if (idx >= totalAssignments) return;

    int32_t expertId = expertIndices[idx];
    if (expertId >= 0) {
        atomicAdd(&tokenCounts[expertId], 1);
    }
}

SD_KERNEL __launch_bounds__(256, 2) void moeSortTokensKernel(
    const int32_t* __restrict__ expertIndices,   // [numTokens, topK]
    const int32_t* __restrict__ expertOffsets,    // [numExperts] prefix sum
    int32_t* __restrict__ sortedTokenIds,         // [totalPaddedTokens]
    int32_t* __restrict__ expertIds,              // [totalPaddedTokens]
    int32_t* __restrict__ writePos,               // [numExperts] (atomically incremented)
    const LongType numTokens,
    const int topK,
    const int totalPaddedTokens) {

    const LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType totalAssignments = numTokens * topK;
    if (idx >= totalAssignments) return;

    int32_t expertId = expertIndices[idx];
    if (expertId < 0) return;

    LongType tokenId = idx / topK;
    int32_t pos = atomicAdd(&writePos[expertId], 1);
    int32_t offset = expertOffsets[expertId];

    if (offset + pos < totalPaddedTokens) {
        sortedTokenIds[offset + pos] = static_cast<int32_t>(tokenId);
        expertIds[offset + pos] = expertId;
    }
}

//////////////////////////////////////////////////////////////////////////////
// MoE sum reduce kernel
// Each block handles one token's output dimension
//////////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL __launch_bounds__(256, 2) void moeSumReduceKernel(
    const T* __restrict__ expertOutputs,   // [numTokens, topK, hiddenDim]
    const T* __restrict__ routingWeights,   // [numTokens, topK]
    T* __restrict__ output,                 // [numTokens, hiddenDim]
    const LongType numTokens,
    const LongType hiddenDim,
    const int topK) {
    using AccT = MoeAccT<T>;

    const LongType token = blockIdx.x;
    if (token >= numTokens) return;

    const T* tokenExperts = expertOutputs + token * topK * hiddenDim;
    const T* tokenWeights = routingWeights + token * topK;
    T* tokenOut = output + token * hiddenDim;

    // Cache topK weights in shared memory when topK <= 64 (avoids repeated global loads across hiddenDim).
    __shared__ AccT sWeights[64];
    const bool cachedWeights = (topK <= 64);
    if (cachedWeights) {
        for (int k = threadIdx.x; k < topK; k += blockDim.x) {
            sWeights[k] = static_cast<AccT>(tokenWeights[k]);
        }
        __syncthreads();
    }

    if constexpr (std::is_same<T, float>::value) {
        if ((hiddenDim & 3) == 0 &&
            ((reinterpret_cast<uintptr_t>(tokenExperts) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(tokenOut) & 15u) == 0u)) {
            const LongType vecD = hiddenDim >> 2;
            const float4* expVec = reinterpret_cast<const float4*>(tokenExperts);
            float4* outVec = reinterpret_cast<float4*>(tokenOut);
            for (LongType v = threadIdx.x; v < vecD; v += blockDim.x) {
                float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int k = 0; k < topK; k++) {
                    const float wk = cachedWeights ? sWeights[k] : static_cast<float>(tokenWeights[k]);
                    const float4 e = expVec[static_cast<LongType>(k) * vecD + v];
                    acc.x += wk * e.x;
                    acc.y += wk * e.y;
                    acc.z += wk * e.z;
                    acc.w += wk * e.w;
                }
                outVec[v] = acc;
            }
            return;
        }
    }

    for (LongType d = threadIdx.x; d < hiddenDim; d += blockDim.x) {
        AccT acc = static_cast<AccT>(0);
        for (int k = 0; k < topK; k++) {
            const AccT weight = cachedWeights ? sWeights[k] : static_cast<AccT>(tokenWeights[k]);
            const AccT val = static_cast<AccT>(tokenExperts[k * hiddenDim + d]);
            acc += weight * val;
        }
        tokenOut[d] = static_cast<T>(acc);
    }
}

//////////////////////////////////////////////////////////////////////////////
// Public: moeTopkSigmoid
//////////////////////////////////////////////////////////////////////////////
template <typename T>
static void moeTopkSigmoidLaunch_(cudaStream_t* stream, NDArray* gatingLogits, NDArray* expertBias,
                                  NDArray* expertScores, NDArray* expertIndices, int topK, bool renormalize,
                                  float routingScale, const dim3& dims) {
    using AccT = MoeAccT<T>;
    const LongType numTokens = gatingLogits->sizeAt(0);
    const int numExperts = static_cast<int>(gatingLogits->sizeAt(1));

    int threads = static_cast<int>(dims.y);
    size_t smem = (numExperts + topK) * sizeof(AccT) + topK * sizeof(int32_t);
    if (dims.z > smem) smem = dims.z;

    const T* biasPtr = (expertBias != nullptr) ? reinterpret_cast<const T*>(expertBias->specialBuffer()) : nullptr;

    moeTopkSigmoidKernel<T><<<numTokens, threads, smem, *stream>>>(
        reinterpret_cast<const T*>(gatingLogits->specialBuffer()),
        biasPtr,
        reinterpret_cast<T*>(expertScores->specialBuffer()),
        reinterpret_cast<int32_t*>(expertIndices->specialBuffer()),
        numTokens, numExperts, topK, renormalize, routingScale);
}

void moeTopkSigmoid(LaunchContext* context,
                     NDArray* gatingLogits,
                     NDArray* expertBias,
                     NDArray* expertScores,
                     NDArray* expertIndices,
                     int topK,
                     bool renormalize,
                     float routingScale) {
    // The geometry (registry key "moe_topk_gate") is validated before the bracket opens and handed to the launcher.
    const dim3 dims = moeNamedDims("moe_topk_gate", gatingLogits->sizeAt(0), 128);

    NDArray::prepareSpecialUse({expertScores, expertIndices}, {gatingLogits});
    if (expertBias != nullptr) NDArray::prepareSpecialUse({}, {expertBias});

    auto stream = context->getCudaStream();

    BUILD_SINGLE_SELECTOR(gatingLogits->dataType(), moeTopkSigmoidLaunch_,
                          (stream, gatingLogits, expertBias, expertScores, expertIndices, topK, renormalize,
                           routingScale, dims),
                          SD_FLOAT_TYPES);

    DebugHelper::checkGlobalErrorCode("moeTopkSigmoid failed");
    NDArray::registerSpecialUse({expertScores, expertIndices}, {gatingLogits});
    // expertBias is read by the kernel and was prepared above: register it too.
    if (expertBias != nullptr) NDArray::registerSpecialUse({}, {expertBias});
}

//////////////////////////////////////////////////////////////////////////////
// Public: moeTopkSoftmax
//////////////////////////////////////////////////////////////////////////////
template <typename T>
static void moeTopkSoftmaxLaunch_(cudaStream_t* stream, NDArray* gatingLogits, NDArray* expertScores,
                                  NDArray* expertIndices, int topK, bool renormalize, float softcapScale,
                                  const dim3& dims) {
    using AccT = MoeAccT<T>;
    const LongType numTokens = gatingLogits->sizeAt(0);
    const int numExperts = static_cast<int>(gatingLogits->sizeAt(1));

    int threads = static_cast<int>(dims.y);
    size_t smem = (numExperts + topK) * sizeof(AccT) + topK * sizeof(int32_t);
    if (dims.z > smem) smem = dims.z;

    moeTopkSoftmaxKernel<T><<<numTokens, threads, smem, *stream>>>(
        reinterpret_cast<const T*>(gatingLogits->specialBuffer()),
        reinterpret_cast<T*>(expertScores->specialBuffer()),
        reinterpret_cast<int32_t*>(expertIndices->specialBuffer()),
        numTokens, numExperts, topK, renormalize, softcapScale);
}

void moeTopkSoftmax(LaunchContext* context,
                     NDArray* gatingLogits,
                     NDArray* expertScores,
                     NDArray* expertIndices,
                     int topK,
                     bool renormalize,
                     float softcapScale) {
    // The geometry (registry key "moe_topk_gate") is validated before the bracket opens and handed to the launcher.
    const dim3 dims = moeNamedDims("moe_topk_gate", gatingLogits->sizeAt(0), 128);

    NDArray::prepareSpecialUse({expertScores, expertIndices}, {gatingLogits});

    auto stream = context->getCudaStream();

    BUILD_SINGLE_SELECTOR(gatingLogits->dataType(), moeTopkSoftmaxLaunch_,
                          (stream, gatingLogits, expertScores, expertIndices, topK, renormalize, softcapScale, dims),
                          SD_FLOAT_TYPES);

    DebugHelper::checkGlobalErrorCode("moeTopkSoftmax failed");
    NDArray::registerSpecialUse({expertScores, expertIndices}, {gatingLogits});
}

//////////////////////////////////////////////////////////////////////////////
// Public: moeAlignBlockSize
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
    const int totalPaddedTokens = static_cast<int>(sortedTokenIds->lengthOf());

    // Registry key "moe_assign_map" (GRID unused: the count / sort kernels are one-thread-per-assignment, so the grid is exactly
    // ceil(numTokens * topK / BLOCK); BLOCK <= 256, their __launch_bounds__; SHARED = unused dynamic bytes). Validated before
    // the prepareSpecialUse below.
    const dim3 alignDims = moeNamedDims("moe_assign_map", numTokens * topK, 256);

    auto stream = context->getCudaStream();

    // The padded expert offsets are a host prefix sum over device counts: a real readback that a
    // captured graph cannot replay, so capture is rejected.
    if (DebugHelper::streamIsBeingCaptured(stream))
        THROW_EXCEPTION("moeAlignBlockSize: expert offsets are computed on the host from device token counts "
                        "and cannot run under CUDA graph capture");

    NDArray::prepareSpecialUse({sortedTokenIds, expertIds, numTokensPerExpert}, {expertIndices});

    auto checkCopy = [](cudaError_t err, const char* what) {
        if (err != cudaSuccess) {
            std::string msg = std::string("moeAlignBlockSize: ") + what + " failed: " + cudaGetErrorString(err);
            THROW_EXCEPTION(msg.c_str());
        }
    };

    // Initialize outputs
    checkCopy(sd::memory::CudaMemoryPool::memsetAsync(numTokensPerExpert->specialBuffer(), 0,
                                                      numExperts * sizeof(int32_t), *stream),
              "zeroing numTokensPerExpert");
    checkCopy(sd::memory::CudaMemoryPool::memsetAsync(sortedTokenIds->specialBuffer(), 0xFF,
                                                      totalPaddedTokens * sizeof(int32_t), *stream),  // -1
              "filling sortedTokenIds");
    checkCopy(sd::memory::CudaMemoryPool::memsetAsync(expertIds->specialBuffer(), 0xFF,
                                                      totalPaddedTokens * sizeof(int32_t), *stream),
              "filling expertIds");

    // Phase 1: Count tokens per expert
    const int threads1 = static_cast<int>(alignDims.y);
    LongType totalAssignments = numTokens * topK;
    int blocks1 = (totalAssignments + threads1 - 1) / threads1;

    moeCountTokensKernel<<<blocks1, threads1, alignDims.z, *stream>>>(
        reinterpret_cast<const int32_t*>(expertIndices->specialBuffer()),
        reinterpret_cast<int32_t*>(numTokensPerExpert->specialBuffer()),
        numTokens, topK);
    DebugHelper::checkErrorCode(stream, "moeCountTokensKernel failed");

    // Phase 2: Compute padded expert offsets (CPU-side prefix sum). The copy is ordered after the
    // count kernel on the same stream; one host wait before the counts are read.
    std::vector<int32_t> counts(numExperts);
    checkCopy(sd::memory::CudaMemoryPool::memcpyAsync(counts.data(), numTokensPerExpert->specialBuffer(),
                                                      numExperts * sizeof(int32_t), cudaMemcpyDeviceToHost, *stream),
              "token count readback");
    DebugHelper::syncForHostRead(stream, "moeAlignBlockSize: tokens per expert");

    std::vector<int32_t> offsets(numExperts);
    int32_t offset = 0;
    for (int e = 0; e < numExperts; e++) {
        offsets[e] = offset;
        int paddedCount = ((counts[e] + blockSize - 1) / blockSize) * blockSize;
        offset += paddedCount;
    }

    // Upload offsets and the per-expert write cursors as stream-ordered temporaries on the launch
    // stream, released when the manager leaves scope (after the sort kernel in stream order).
    PointersManager manager(context, "moeAlignBlockSize");
    auto expertOffsets = reinterpret_cast<const int32_t*>(
        manager.replicatePointer(offsets.data(), numExperts * sizeof(int32_t)));

    // Phase 3: Sort tokens into expert-major order
    auto writePos = reinterpret_cast<int32_t*>(manager.allocateDevMem(numExperts * sizeof(int32_t)));
    checkCopy(sd::memory::CudaMemoryPool::memsetAsync(writePos, 0, numExperts * sizeof(int32_t), *stream),
              "zeroing write positions");

    moeSortTokensKernel<<<blocks1, threads1, alignDims.z, *stream>>>(
        reinterpret_cast<const int32_t*>(expertIndices->specialBuffer()),
        expertOffsets,
        reinterpret_cast<int32_t*>(sortedTokenIds->specialBuffer()),
        reinterpret_cast<int32_t*>(expertIds->specialBuffer()),
        writePos,
        numTokens, topK, totalPaddedTokens);
    DebugHelper::checkErrorCode(stream, "moeSortTokensKernel failed");

    DebugHelper::checkGlobalErrorCode("moeAlignBlockSize failed");
    NDArray::registerSpecialUse({sortedTokenIds, expertIds, numTokensPerExpert}, {expertIndices});
}

//////////////////////////////////////////////////////////////////////////////
// Public: moeSumReduce
//////////////////////////////////////////////////////////////////////////////
template <typename T>
static void moeSumReduceLaunch_(cudaStream_t* stream, NDArray* expertOutputs, NDArray* routingWeights,
                                NDArray* output, int topK, const dim3& dims) {
    const LongType numTokens = output->sizeAt(0);
    const LongType hiddenDim = output->sizeAt(1);

    // Registry key "moe_sum_reduce": BLOCK caps the thread count the width picks (128 for hidden <= 256, else 256).
    int threads = 256;
    if (hiddenDim <= 256) threads = 128;
    if (static_cast<int>(dims.y) < threads) threads = static_cast<int>(dims.y);

    moeSumReduceKernel<T><<<numTokens, threads, dims.z, *stream>>>(
        reinterpret_cast<const T*>(expertOutputs->specialBuffer()),
        reinterpret_cast<const T*>(routingWeights->specialBuffer()),
        reinterpret_cast<T*>(output->specialBuffer()),
        numTokens, hiddenDim, topK);
}

void moeSumReduce(LaunchContext* context,
                   NDArray* expertOutputs,
                   NDArray* routingWeights,
                   NDArray* output,
                   int topK) {
    // Geometry (registry key "moe_sum_reduce", BLOCK is a cap so no kernel ceiling applies) validated before the bracket opens.
    const dim3 dims = moeNamedDims("moe_sum_reduce", output->sizeAt(0), 1024);

    NDArray::prepareSpecialUse({output}, {expertOutputs, routingWeights});

    auto stream = context->getCudaStream();

    BUILD_SINGLE_SELECTOR(output->dataType(), moeSumReduceLaunch_,
                          (stream, expertOutputs, routingWeights, output, topK, dims), SD_FLOAT_TYPES);

    DebugHelper::checkGlobalErrorCode("moeSumReduce failed");
    NDArray::registerSpecialUse({output}, {expertOutputs, routingWeights});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
