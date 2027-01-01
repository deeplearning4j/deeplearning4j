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

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gpu/HipRuntimeCompat.h>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>
#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>
#include <execution/cuda/LaunchDims.h>
#include <array/NDArray.h>
#include <array/NDArrayFactory.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <graph/kernelspec/GgmlBlockDecodeTemplates.h>
#include <ops/declarable/helpers/rotary_embedding_math.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <system/type_boilerplate.h>
#include <types/float16.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/ggml_qmatmul.h>
#include <ops/declarable/helpers/modelopt_linear.h>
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

// Parallel block-level deterministic argmax over 1..128 threads.
// Tie-breaks deterministically toward the smaller expert index, matching CPU partial_sort.
template <typename AccT>
SD_DEVICE SD_INLINE void moeBlockArgMax(
    AccT localVal, int32_t localIdx,
    AccT* sWarpVal, int32_t* sWarpIdx,
    AccT& outVal, int32_t& outIdx) {
    const int lane = threadIdx.x & 31;
    const int warpId = threadIdx.x >> 5;
    const int numWarps = (blockDim.x + 31) >> 5;
    const AccT negInf = std::is_same<AccT, double>::value
        ? static_cast<AccT>(-1e308) : static_cast<AccT>(-3.402823466e+38f);

    // Warp-level argmax via shuffle
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const AccT otherVal = __shfl_down_sync(0xffffffffu, localVal, offset);
        const int32_t otherIdx = __shfl_down_sync(0xffffffffu, localIdx, offset);
        if (otherVal > localVal || (otherVal == localVal && otherIdx < localIdx)) {
            localVal = otherVal;
            localIdx = otherIdx;
        }
    }
    if (lane == 0) {
        sWarpVal[warpId] = localVal;
        sWarpIdx[warpId] = localIdx;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        AccT bestVal = negInf;
        int32_t bestIdx = 0x7fffffff;
        for (int w = 0; w < numWarps; ++w) {
            const AccT v = sWarpVal[w];
            const int32_t id = sWarpIdx[w];
            if (v > bestVal || (v == bestVal && id < bestIdx)) {
                bestVal = v;
                bestIdx = id;
            }
        }
        sWarpVal[0] = bestVal;
        sWarpIdx[0] = bestIdx;
    }
    __syncthreads();
    outVal = sWarpVal[0];
    outIdx = sWarpIdx[0];
}

//////////////////////////////////////////////////////////////////////////////
// Sigmoid top-K routing kernel
// One block per token. Computes sigmoid scores and selects top-K experts in
// parallel across all threads in the block (45x faster than serial thread-0
// for large numExperts such as NemoChonk 512 / Qwen4 256).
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
    const float routingScale,
    const int biasMode,
    const float normEps) {
    using AccT = MoeAccT<T>;

    const LongType token = blockIdx.x;
    if (token >= numTokens) return;

    extern __shared__ char sharedMemRaw[];
    AccT* probs = reinterpret_cast<AccT*>(sharedMemRaw);
    AccT* selScores = probs + numExperts;
    AccT* topKVal = selScores + numExperts;
    int32_t* topKIdx = reinterpret_cast<int32_t*>(topKVal + topK);

    __shared__ AccT sWarpVal[4];
    __shared__ int32_t sWarpIdx[4];

    const T* tokenLogits = gatingLogits + token * numExperts;
    const AccT negInf = std::is_same<AccT, double>::value
        ? static_cast<AccT>(-1e308) : static_cast<AccT>(-3.402823466e+38f);

    // Cache up to 4 selection scores per thread in registers when numExperts <= 4 * blockDim.x
    // (covers up to 512 experts at blockDim.x=128 with ZERO shared-memory reads in the top-K loop).
    const bool useRegs = (numExperts <= 4 * static_cast<int>(blockDim.x));
    AccT regSel[4];
    if (useRegs) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) regSel[s] = negInf;
    }

    // Step 1: Compute sigmoid probabilities and selection scores in parallel
    int slot = 0;
    for (int e = threadIdx.x; e < numExperts; e += blockDim.x, ++slot) {
        const AccT logit = static_cast<AccT>(tokenLogits[e]);
        const AccT b = (expertBias != nullptr) ? static_cast<AccT>(expertBias[e]) : static_cast<AccT>(0);
        AccT p;
        AccT sel;
        if (biasMode == 1) {
            p = static_cast<AccT>(1) / (static_cast<AccT>(1) + sd::math::sd_exp<AccT, AccT>(-logit));
            sel = p + b;
        } else if (biasMode == 2) {
            p = static_cast<AccT>(1) / (static_cast<AccT>(1) + sd::math::sd_exp<AccT, AccT>(-logit));
            sel = logit + b;
        } else {
            const AccT z = logit + b;
            p = static_cast<AccT>(1) / (static_cast<AccT>(1) + sd::math::sd_exp<AccT, AccT>(-z));
            sel = p;
        }
        probs[e] = p;
        if (useRegs) {
            regSel[slot] = sel;
        } else {
            selScores[e] = sel;
        }
    }
    __syncthreads();

    // Step 2: Parallel deterministic top-K selection (emits exact descending (sel, -idx) order)
    for (int k = 0; k < topK; ++k) {
        AccT localVal = negInf;
        int32_t localIdx = 0x7fffffff;
        if (useRegs) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int e = static_cast<int>(threadIdx.x) + s * static_cast<int>(blockDim.x);
                if (e < numExperts) {
                    const AccT v = regSel[s];
                    if (v > localVal || (v == localVal && e < localIdx)) {
                        localVal = v;
                        localIdx = e;
                    }
                }
            }
        } else {
            for (int e = threadIdx.x; e < numExperts; e += blockDim.x) {
                const AccT v = selScores[e];
                if (v > localVal || (v == localVal && e < localIdx)) {
                    localVal = v;
                    localIdx = e;
                }
            }
        }

        AccT bestVal;
        int32_t bestIdx;
        moeBlockArgMax(localVal, localIdx, sWarpVal, sWarpIdx, bestVal, bestIdx);

        if (threadIdx.x == 0) {
            topKVal[k] = bestVal;
            topKIdx[k] = bestIdx;
            if (!useRegs && bestIdx >= 0 && bestIdx < numExperts) {
                selScores[bestIdx] = negInf;
            }
        }
        if (useRegs) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (static_cast<int>(threadIdx.x) + s * static_cast<int>(blockDim.x) == bestIdx) {
                    regSel[s] = negInf;
                }
            }
        }
        __syncthreads();
    }

    // Step 3: Renormalize selected probabilities and write outputs
    if (threadIdx.x == 0) {
        AccT scoreSum = static_cast<AccT>(0);
        if (renormalize) {
            for (int k = 0; k < topK; k++) {
                scoreSum += probs[topKIdx[k]];
            }
            const AccT eps = static_cast<AccT>(normEps);
            if (eps > static_cast<AccT>(0)) {
                scoreSum += eps;
            } else if (scoreSum == static_cast<AccT>(0)) {
                scoreSum = static_cast<AccT>(1);
            }
        }

        T* tokenScores = expertScores + token * topK;
        int32_t* tokenIndices = expertIndices + token * topK;
        const AccT scale = static_cast<AccT>(routingScale);
        for (int k = 0; k < topK; k++) {
            const int32_t idx = topKIdx[k];
            AccT finalScore = probs[idx];
            if (renormalize) {
                finalScore = finalScore / scoreSum;
            }
            finalScore *= scale;
            tokenScores[k] = static_cast<T>(finalScore);
            tokenIndices[k] = idx;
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

    __shared__ AccT sReduce[32];
    __shared__ AccT sScalar;
    __shared__ AccT sWarpVal[4];
    __shared__ int32_t sWarpIdx[4];

    const T* tokenLogits = gatingLogits + token * numExperts;
    const AccT negInf = std::is_same<AccT, double>::value
        ? static_cast<AccT>(-1e308) : static_cast<AccT>(-3.402823466e+38f);

    // Step 1: Load logits with optional softcap and find block-wide max in parallel
    const AccT softcap = static_cast<AccT>(softcapScale);
    AccT localMax = negInf;
    for (int e = threadIdx.x; e < numExperts; e += blockDim.x) {
        AccT logit = static_cast<AccT>(tokenLogits[e]);
        if (softcapScale > 0.0f) {
            logit = sd::math::sd_tanh<AccT, AccT>(logit / softcap) * softcap;
        }
        scores[e] = logit;
        if (logit > localMax) localMax = logit;
    }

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

    const bool useRegs = (numExperts <= 4 * static_cast<int>(blockDim.x));
    AccT regScore[4];
    if (useRegs) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) regScore[s] = negInf;
    }
    int slot = 0;
    for (int e = threadIdx.x; e < numExperts; e += blockDim.x, ++slot) {
        const AccT sc = scores[e] / sumExp;
        if (useRegs) {
            regScore[slot] = sc;
        } else {
            scores[e] = sc;
        }
    }
    __syncthreads();

    // Step 3: Parallel deterministic top-K selection (exact descending (score, -idx) order)
    for (int k = 0; k < topK; ++k) {
        AccT localVal = negInf;
        int32_t localIdx = 0x7fffffff;
        if (useRegs) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int e = static_cast<int>(threadIdx.x) + s * static_cast<int>(blockDim.x);
                if (e < numExperts) {
                    const AccT v = regScore[s];
                    if (v > localVal || (v == localVal && e < localIdx)) {
                        localVal = v;
                        localIdx = e;
                    }
                }
            }
        } else {
            for (int e = threadIdx.x; e < numExperts; e += blockDim.x) {
                const AccT v = scores[e];
                if (v > localVal || (v == localVal && e < localIdx)) {
                    localVal = v;
                    localIdx = e;
                }
            }
        }

        AccT bestVal;
        int32_t bestIdx;
        moeBlockArgMax(localVal, localIdx, sWarpVal, sWarpIdx, bestVal, bestIdx);

        if (threadIdx.x == 0) {
            topKVal[k] = bestVal;
            topKIdx[k] = bestIdx;
            if (!useRegs && bestIdx >= 0 && bestIdx < numExperts) {
                scores[bestIdx] = negInf;
            }
        }
        if (useRegs) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (static_cast<int>(threadIdx.x) + s * static_cast<int>(blockDim.x) == bestIdx) {
                    regScore[s] = negInf;
                }
            }
        }
        __syncthreads();
    }

    // Step 4: Optional renormalization and write outputs
    if (threadIdx.x == 0) {
        if (renormalize) {
            AccT topSum = static_cast<AccT>(0);
            for (int k = 0; k < topK; k++) topSum += topKVal[k];
            if (topSum > static_cast<AccT>(0)) {
                for (int k = 0; k < topK; k++) topKVal[k] /= topSum;
            }
        }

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

// Strata PR #12607 inspired lock-free single-warp M=1 sigmoid top-K kernel:
// 1 warp (32 threads), zero __syncthreads(), warp-shuffle argmax & register-only probs/scores.
template <typename T>
SD_KERNEL __launch_bounds__(32, 8) void moeTopkSigmoidSingleWarpKernel(
    const T* __restrict__ gatingLogits,     // [1, numExperts]
    const T* __restrict__ expertBias,       // [numExperts] or nullptr
    T* __restrict__ expertScores,           // [1, topK]
    int32_t* __restrict__ expertIndices,    // [1, topK]
    const int numExperts,
    const int topK,
    const bool renormalize,
    const float routingScale,
    const int biasMode,
    const float normEps) {
    using AccT = MoeAccT<T>;
    const int lane = static_cast<int>(threadIdx.x);
    const AccT negInf = std::is_same<AccT, double>::value
        ? static_cast<AccT>(-1e308) : static_cast<AccT>(-3.402823466e+38f);

    AccT regProb[4];
    AccT regSel[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int e = lane + s * 32;
        if (e < numExperts) {
            const AccT logit = static_cast<AccT>(gatingLogits[e]);
            const AccT b = (expertBias != nullptr) ? static_cast<AccT>(expertBias[e]) : static_cast<AccT>(0);
            AccT p;
            AccT sel;
            if (biasMode == 1) {
                p = static_cast<AccT>(1) / (static_cast<AccT>(1) + sd::math::sd_exp<AccT, AccT>(-logit));
                sel = p + b;
            } else if (biasMode == 2) {
                p = static_cast<AccT>(1) / (static_cast<AccT>(1) + sd::math::sd_exp<AccT, AccT>(-logit));
                sel = logit + b;
            } else {
                const AccT z = logit + b;
                p = static_cast<AccT>(1) / (static_cast<AccT>(1) + sd::math::sd_exp<AccT, AccT>(-z));
                sel = p;
            }
            regProb[s] = p;
            regSel[s] = sel;
        } else {
            regProb[s] = static_cast<AccT>(0);
            regSel[s] = negInf;
        }
    }

    AccT chosenProb[16];
    int32_t chosenIdx[16];
    AccT scoreSum = static_cast<AccT>(0);

    for (int k = 0; k < topK; ++k) {
        AccT localVal = negInf;
        int32_t localIdx = 0x7fffffff;
        AccT localProb = static_cast<AccT>(0);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int e = lane + s * 32;
            if (e < numExperts) {
                const AccT v = regSel[s];
                if (v > localVal || (v == localVal && e < localIdx)) {
                    localVal = v;
                    localIdx = e;
                    localProb = regProb[s];
                }
            }
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const AccT otherVal = __shfl_xor_sync(0xFFFFFFFFu, localVal, offset);
            const int32_t otherIdx = __shfl_xor_sync(0xFFFFFFFFu, localIdx, offset);
            const AccT otherProb = __shfl_xor_sync(0xFFFFFFFFu, localProb, offset);
            if (otherVal > localVal || (otherVal == localVal && otherIdx < localIdx)) {
                localVal = otherVal;
                localIdx = otherIdx;
                localProb = otherProb;
            }
        }
        if (lane == 0) {
            chosenIdx[k] = localIdx;
            chosenProb[k] = localProb;
            scoreSum += localProb;
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (lane + s * 32 == localIdx) {
                regSel[s] = negInf;
            }
        }
    }

    if (lane == 0) {
        if (renormalize) {
            const AccT eps = static_cast<AccT>(normEps);
            if (eps > static_cast<AccT>(0)) {
                scoreSum += eps;
            } else if (scoreSum == static_cast<AccT>(0)) {
                scoreSum = static_cast<AccT>(1);
            }
        }
        const AccT scale = static_cast<AccT>(routingScale);
        for (int k = 0; k < topK; ++k) {
            AccT finalScore = chosenProb[k];
            if (renormalize) {
                finalScore = finalScore / scoreSum;
            }
            finalScore *= scale;
            expertScores[k] = static_cast<T>(finalScore);
            expertIndices[k] = chosenIdx[k];
        }
    }
}

//////////////////////////////////////////////////////////////////////////////
// Public: moeTopkSigmoid
//////////////////////////////////////////////////////////////////////////////
template <typename T>
static void moeTopkSigmoidLaunch_(cudaStream_t* stream, NDArray* gatingLogits, NDArray* expertBias,
                                  NDArray* expertScores, NDArray* expertIndices, int topK, bool renormalize,
                                  float routingScale, int biasMode, float normEps, const dim3& dims) {
    using AccT = MoeAccT<T>;
    const int numExperts = static_cast<int>(gatingLogits->sizeAt(-1));
    const LongType numTokens = numExperts > 0 ? (gatingLogits->lengthOf() / numExperts) : 0;
    if (numTokens <= 0) return;

    const T* biasPtr = (expertBias != nullptr) ? reinterpret_cast<const T*>(expertBias->specialBuffer()) : nullptr;

    if (numTokens == 1 && numExperts <= 128 && topK > 0 && topK <= 16) {
        moeTopkSigmoidSingleWarpKernel<T><<<1, 32, 0, *stream>>>(
            reinterpret_cast<const T*>(gatingLogits->specialBuffer()),
            biasPtr,
            reinterpret_cast<T*>(expertScores->specialBuffer()),
            reinterpret_cast<int32_t*>(expertIndices->specialBuffer()),
            numExperts, topK, renormalize, routingScale, biasMode, normEps);
        return;
    }

    int threads = static_cast<int>(dims.y);
    size_t smem = (2 * static_cast<size_t>(numExperts) + static_cast<size_t>(topK)) * sizeof(AccT) +
                  static_cast<size_t>(topK) * sizeof(int32_t);
    if (dims.z > smem) smem = dims.z;

    moeTopkSigmoidKernel<T><<<numTokens, threads, smem, *stream>>>(
        reinterpret_cast<const T*>(gatingLogits->specialBuffer()),
        biasPtr,
        reinterpret_cast<T*>(expertScores->specialBuffer()),
        reinterpret_cast<int32_t*>(expertIndices->specialBuffer()),
        numTokens, numExperts, topK, renormalize, routingScale, biasMode, normEps);
}

void moeTopkSigmoid(LaunchContext* context,
                     NDArray* gatingLogits,
                     NDArray* expertBias,
                     NDArray* expertScores,
                     NDArray* expertIndices,
                     int topK,
                     bool renormalize,
                     float routingScale,
                     int biasMode,
                     float normEps) {
    const LongType numExperts = gatingLogits->sizeAt(-1);
    const LongType numTokens = numExperts > 0 ? (gatingLogits->lengthOf() / numExperts) : 0;
    const dim3 dims = moeNamedDims("moe_topk_gate", numTokens > 0 ? numTokens : 1, 128);
    if (numTokens <= 0) return;

    NDArray::prepareSpecialUse({expertScores, expertIndices}, {gatingLogits});
    if (expertBias != nullptr) NDArray::prepareSpecialUse({}, {expertBias});

    auto stream = context->getCudaStream();

    BUILD_SINGLE_SELECTOR(gatingLogits->dataType(), moeTopkSigmoidLaunch_,
                          (stream, gatingLogits, expertBias, expertScores, expertIndices, topK, renormalize,
                           routingScale, biasMode, normEps, dims),
                          SD_FLOAT_TYPES);

    DebugHelper::checkGlobalErrorCode("moeTopkSigmoid failed");
    NDArray::registerSpecialUse({expertScores, expertIndices}, {gatingLogits});
    if (expertBias != nullptr) NDArray::registerSpecialUse({}, {expertBias});
}

void moeTopkSigmoid(LaunchContext* context,
                     NDArray* gatingLogits,
                     NDArray* expertBias,
                     NDArray* expertScores,
                     NDArray* expertIndices,
                     int topK,
                     bool renormalize,
                     float routingScale) {
    moeTopkSigmoid(context, gatingLogits, expertBias, expertScores, expertIndices,
                   topK, renormalize, routingScale, 0, 0.0f);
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

//////////////////////////////////////////////////////////////////////////////
// Sparse indexed / token-grouped MoE FFN (MXFP4 U8+UE8M0 and Dense)
// Zero host syncs, 100% CUDA-graph capture-safe, STACK:0.
//////////////////////////////////////////////////////////////////////////////
namespace {

struct MoeFfnScratchKey {
    int deviceId = 0;
    uintptr_t streamId = 0;
    bool operator==(const MoeFfnScratchKey& o) const {
        return deviceId == o.deviceId && streamId == o.streamId;
    }
};

struct MoeFfnScratchKeyHash {
    size_t operator()(const MoeFfnScratchKey& k) const {
        size_t h = std::hash<int>{}(k.deviceId);
        h ^= std::hash<uintptr_t>{}(k.streamId) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct MoeFfnScratchSlot {
    void* ptr = nullptr;
    size_t bytes = 0;
    bool usedInCapture = false;
    std::vector<void*> pinnedCaptureSlabs;
};

static inline size_t moeAlign256(size_t n) {
    return (n + 255ULL) & ~255ULL;
}

static void* acquireMoeIndexedFfnScratch(int deviceId, cudaStream_t stream, size_t neededBytes, bool capturing) {
    if (neededBytes == 0) return nullptr;
    const size_t alignedBytes = moeAlign256(neededBytes);
    const MoeFfnScratchKey key{deviceId, reinterpret_cast<uintptr_t>(stream)};
    static std::mutex lock;
    static std::unordered_map<MoeFfnScratchKey, MoeFfnScratchSlot, MoeFfnScratchKeyHash> slabs;
    std::lock_guard<std::mutex> guard(lock);
    auto& slot = slabs[key];
    if (slot.ptr != nullptr && slot.bytes >= alignedBytes) {
        if (capturing) slot.usedInCapture = true;
        return slot.ptr;
    }

    cudaStreamCaptureMode prevMode = cudaStreamCaptureModeGlobal;
    bool exchanged = false;
    if (capturing) {
        cudaStreamCaptureMode relaxed = cudaStreamCaptureModeRelaxed;
        if (cudaThreadExchangeStreamCaptureMode(&relaxed) == cudaSuccess) {
            prevMode = relaxed;
            exchanged = true;
        }
    }

    void* newPtr = nullptr;
    cudaError_t err = cudaMalloc(&newPtr, alignedBytes);
    if (err != cudaSuccess || newPtr == nullptr) {
        if (err != cudaSuccess) {
            DebugHelper::clearExpectedCudaErrorNoexcept(err, "acquireMoeIndexedFfnScratch");
        }
        newPtr = nullptr;
    }

    if (exchanged) {
        cudaStreamCaptureMode restore = prevMode;
        (void)cudaThreadExchangeStreamCaptureMode(&restore);
    }
    if (newPtr == nullptr) return nullptr;

    if (slot.ptr != nullptr) {
        if (slot.usedInCapture || capturing) {
            slot.pinnedCaptureSlabs.push_back(slot.ptr);
        } else {
            (void)cudaStreamSynchronize(stream);
            (void)cudaFree(slot.ptr);
        }
    }
    slot.ptr = newPtr;
    slot.bytes = alignedBytes;
    if (capturing) slot.usedInCapture = true;
    return slot.ptr;
}

constexpr int MOE_FFN_CHUNK_K = 1024;
constexpr int MOE_FFN_WARPS = 4;
constexpr int MOE_FFN_THREADS = MOE_FFN_WARPS * 32;
constexpr int MOE_FFN_TILE_T = 4;
constexpr int MOE_FFN_PREFILL_THRESHOLD = 16;

// Float dtype codes: 0=FLOAT32, 1=HALF, 2=BFLOAT16, 3=DOUBLE
static inline int moeFloatTypeCode(DataType dt) {
    switch (dt) {
        case DataType::FLOAT32: return 0;
        case DataType::HALF: return 1;
        case DataType::BFLOAT16: return 2;
        case DataType::DOUBLE: return 3;
        default: THROW_EXCEPTION("moeIndexedFfn CUDA: unsupported floating dtype");
    }
}

SD_DEVICE SD_INLINE float moeLoadFloat(const void* buf, int typeCode, LongType idx) {
    if (typeCode == 0) return __ldg(reinterpret_cast<const float*>(buf) + idx);
    if (typeCode == 1) return __half2float(__ldg(reinterpret_cast<const __half*>(buf) + idx));
    if (typeCode == 2) return __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(buf) + idx));
    return static_cast<float>(__ldg(reinterpret_cast<const double*>(buf) + idx));
}

template <typename W>
SD_DEVICE SD_INLINE float moeLoadDenseW(const W* ptr) {
    if constexpr (std::is_same<W, float>::value) {
        return __ldg(ptr);
    } else if constexpr (std::is_same<W, float16>::value) {
        return __half2float(__ldg(reinterpret_cast<const __half*>(ptr)));
    } else if constexpr (std::is_same<W, bfloat16>::value) {
        return __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(ptr)));
    } else {
        return static_cast<float>(__ldg(ptr));
    }
}

SD_DEVICE SD_INLINE void moeStoreFloat(void* buf, int typeCode, LongType idx, float v) {
    if (typeCode == 0) reinterpret_cast<float*>(buf)[idx] = v;
    else if (typeCode == 1) reinterpret_cast<float16*>(buf)[idx] = static_cast<float16>(v);
    else if (typeCode == 2) reinterpret_cast<bfloat16*>(buf)[idx] = static_cast<bfloat16>(v);
    else reinterpret_cast<double*>(buf)[idx] = static_cast<double>(v);
}

SD_DEVICE SD_INLINE LongType moeLoadIndex(const void* buf, bool isInt64, LongType idx) {
    return isInt64 ? __ldg(reinterpret_cast<const LongType*>(buf) + idx)
                   : static_cast<LongType>(__ldg(reinterpret_cast<const int32_t*>(buf) + idx));
}

SD_DEVICE SD_INLINE float moeUe8m0ToFloat(uint8_t expByte) {
    return __uint_as_float(expByte == 0u ? 0x00400000u : (static_cast<uint32_t>(expByte) << 23));
}

SD_DEVICE SD_INLINE float moeApplyAct(float v, int actKind, float clampScale) {
    if (actKind == 0) {
        if (v <= 0.0f) return (v != v) ? v : 0.0f;
        const float c = (clampScale > 0.0f) ? (clampScale * tanhf(v / clampScale)) : v;
        return c * c;
    }
    if (actKind == 1) {
        return (v > 0.0f) ? (v * v) : ((v != v) ? v : 0.0f);
    }
    return v / (1.0f + expf(-v));
}

SD_DEVICE SD_INLINE float moeWarpReduceSum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

SD_DEVICE SD_INLINE float moeWarpAllReduceSum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890)
SD_DEVICE SD_INLINE float moeE2m1Scalar(uint32_t q) {
    const uint32_t mag = q & 7u;
    const float v = (mag <= 4u) ? (0.5f * static_cast<float>(mag))
                                : (mag == 5u ? 3.0f : (mag == 6u ? 4.0f : 6.0f));
    return (q & 8u) ? -v : v;
}
#endif

// Decode 2 E2M1 nibbles packed in one byte (lo = even col, hi = odd col).
// On sm_89/sm_90 (non-Blackwell e2m1x2), returns values scaled by 1/64 so the caller folds *64 into UE8M0.
SD_DEVICE SD_INLINE float2 moeDecodeE2m1Byte(uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
    uint32_t h = 0u;
    const uint16_t t = static_cast<uint16_t>(b & 0xFFu);
    asm("{ .reg .b8 __t0, __t1; mov.b16 {__t0, __t1}, %1; cvt.rn.f16x2.e2m1x2 %0, __t0; }"
        : "=r"(h) : "h"(t));
    __half2 hh;
    memcpy(&hh, &h, sizeof(__half2));
    return __half22float2(hh);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const uint16_t e = static_cast<uint16_t>(
        ((b & 0x08u) << 4) | ((b & 0x07u) << 2) | ((b & 0x80u) << 8) | ((b & 0x70u) << 6));
    uint32_t h = 0u;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(e));
    __half2 hh;
    memcpy(&hh, &h, sizeof(__half2));
    return __half22float2(hh);
#else
    return make_float2(moeE2m1Scalar(b & 0x0Fu), moeE2m1Scalar((b >> 4) & 0x0Fu));
#endif
}

SD_DEVICE SD_INLINE float moeMxfp4BlockScale(uint8_t expByte, float& extraScale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && \
    !(__CUDA_ARCH__ >= 1000 && defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && \
      (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)))
    if (expByte <= 248u) {
        extraScale = 1.0f;
        return moeUe8m0ToFloat(static_cast<uint8_t>(expByte + 6u));
    }
    extraScale = 64.0f;
    return moeUe8m0ToFloat(expByte);
#else
    extraScale = 1.0f;
    return moeUe8m0ToFloat(expByte);
#endif
}

// Dot one 32-element MXFP4 block (16 packed bytes = uint4 + 1 UE8M0 scale byte) against 16B-aligned sX[0..31].
SD_DEVICE SD_INLINE float moeDotMxfp4Block32(const float* __restrict__ sXBlock, const uint4 w16, uint8_t expByte) {
    float blockAcc = 0.0f;
    const uint32_t words[4] = {w16.x, w16.y, w16.z, w16.w};
    const float4* __restrict__ sX4 = reinterpret_cast<const float4*>(sXBlock);
    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        const uint32_t word = words[wi];
        const float4 x0 = sX4[wi * 2];
        const float4 x1 = sX4[wi * 2 + 1];
        const float2 f0 = moeDecodeE2m1Byte(word & 0xFFu);
        const float2 f1 = moeDecodeE2m1Byte((word >> 8) & 0xFFu);
        const float2 f2 = moeDecodeE2m1Byte((word >> 16) & 0xFFu);
        const float2 f3 = moeDecodeE2m1Byte(word >> 24);
        blockAcc = fmaf(f0.x, x0.x, blockAcc);
        blockAcc = fmaf(f0.y, x0.y, blockAcc);
        blockAcc = fmaf(f1.x, x0.z, blockAcc);
        blockAcc = fmaf(f1.y, x0.w, blockAcc);
        blockAcc = fmaf(f2.x, x1.x, blockAcc);
        blockAcc = fmaf(f2.y, x1.y, blockAcc);
        blockAcc = fmaf(f3.x, x1.z, blockAcc);
        blockAcc = fmaf(f3.y, x1.w, blockAcc);
    }
    float extra = 1.0f;
    const float sc = moeMxfp4BlockScale(expByte, extra);
    return (extra != 1.0f) ? (blockAcc * extra) * sc : (blockAcc * sc);
}

// Dot one 32-element MXFP4 block against up to 4 token rows in shared memory (4x weight reuse on prefill).
SD_DEVICE SD_INLINE void moeDotMxfp4Block32Tile4(
    const float (*sX)[MOE_FFN_CHUNK_K], int blkOff, int validT, const uint4 w16, uint8_t expByte, float acc[4]) {
    float bAcc0 = 0.0f, bAcc1 = 0.0f, bAcc2 = 0.0f, bAcc3 = 0.0f;
    const uint32_t words[4] = {w16.x, w16.y, w16.z, w16.w};
    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        uint32_t word = words[wi];
        const int base = blkOff + wi * 8;
        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const float2 f = moeDecodeE2m1Byte(word & 0xFFu);
            const int c0 = base + 2 * bi;
            const int c1 = c0 + 1;
            bAcc0 = fmaf(f.x, sX[0][c0], bAcc0);
            bAcc0 = fmaf(f.y, sX[0][c1], bAcc0);
            if (validT > 1) {
                bAcc1 = fmaf(f.x, sX[1][c0], bAcc1);
                bAcc1 = fmaf(f.y, sX[1][c1], bAcc1);
            }
            if (validT > 2) {
                bAcc2 = fmaf(f.x, sX[2][c0], bAcc2);
                bAcc2 = fmaf(f.y, sX[2][c1], bAcc2);
            }
            if (validT > 3) {
                bAcc3 = fmaf(f.x, sX[3][c0], bAcc3);
                bAcc3 = fmaf(f.y, sX[3][c1], bAcc3);
            }
            word >>= 8;
        }
    }
    float extra = 1.0f;
    const float sc = moeMxfp4BlockScale(expByte, extra);
    if (extra != 1.0f) {
        acc[0] += (bAcc0 * extra) * sc;
        if (validT > 1) acc[1] += (bAcc1 * extra) * sc;
        if (validT > 2) acc[2] += (bAcc2 * extra) * sc;
        if (validT > 3) acc[3] += (bAcc3 * extra) * sc;
    } else {
        acc[0] = fmaf(bAcc0, sc, acc[0]);
        if (validT > 1) acc[1] = fmaf(bAcc1, sc, acc[1]);
        if (validT > 2) acc[2] = fmaf(bAcc2, sc, acc[2]);
        if (validT > 3) acc[3] = fmaf(bAcc3, sc, acc[3]);
    }
}

// ── Decode Kernels (T <= 16, zero atomics, zero host sync) ──────────────────

SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, 4) void moeIndexedUpActMxfp4DecodeKernel(
    const void* __restrict__ xBuf, int xTypeCode,
    const uint8_t* __restrict__ wUp,
    const uint8_t* __restrict__ wUpScale,
    const void* __restrict__ topkIdx, bool idxIsInt64,
    float* __restrict__ inter,
    LongType numExperts, LongType dIn, LongType hExp, int topK,
    int actKind, float clampScale) {
    __shared__ float sX[MOE_FFN_CHUNK_K];

    const int warpId = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const LongType slot = static_cast<LongType>(blockIdx.y);
    const LongType tok = slot / topK;
    const LongType h = static_cast<LongType>(blockIdx.x) * MOE_FFN_WARPS + warpId;
    const LongType e = moeLoadIndex(topkIdx, idxIsInt64, slot);

    if (e < 0 || e >= numExperts) {
        if (lane == 0 && h < hExp) inter[slot * hExp + h] = 0.0f;
        return;
    }

    const LongType packedStride = dIn >> 1;
    const LongType scaleStride = dIn >> 5;
    const uint8_t* wRow = (h < hExp) ? (wUp + (e * hExp + h) * packedStride) : nullptr;
    const uint8_t* sRow = (h < hExp) ? (wUpScale + (e * hExp + h) * scaleStride) : nullptr;

    float acc = 0.0f;
    for (LongType kBase = 0; kBase < dIn; kBase += MOE_FFN_CHUNK_K) {
        const int chunkLen = static_cast<int>((dIn - kBase < MOE_FFN_CHUNK_K) ? (dIn - kBase) : MOE_FFN_CHUNK_K);
        for (int i = threadIdx.x; i < chunkLen; i += MOE_FFN_THREADS) {
            sX[i] = moeLoadFloat(xBuf, xTypeCode, tok * dIn + kBase + i);
        }
        __syncthreads();

        if (h < hExp) {
            const int nBlocksChunk = chunkLen >> 5;
            if (lane < nBlocksChunk) {
                const LongType blk = (kBase >> 5) + lane;
                const uint4 w16 = __ldg(reinterpret_cast<const uint4*>(wRow + (blk << 4)));
                const uint8_t eb = __ldg(sRow + blk);
                acc += moeDotMxfp4Block32(sX + (lane << 5), w16, eb);
            }
        }
        __syncthreads();
    }

    if (h < hExp) {
        acc = moeWarpReduceSum(acc);
        if (lane == 0) {
            inter[slot * hExp + h] = moeApplyAct(acc, actKind, clampScale);
        }
    }
}

SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, 4) void moeIndexedDownSumMxfp4DecodeKernel(
    const float* __restrict__ inter,
    const uint8_t* __restrict__ wDown,
    const uint8_t* __restrict__ wDownScale,
    const void* __restrict__ topkIdx, bool idxIsInt64,
    const void* __restrict__ topkWeights, int wgtTypeCode,
    void* __restrict__ outBuf, int outTypeCode,
    LongType numExperts, LongType dIn, LongType hExp, int topK) {
    __shared__ float sInter[MOE_FFN_CHUNK_K];

    const int warpId = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const LongType tok = static_cast<LongType>(blockIdx.y);
    const LongType d = static_cast<LongType>(blockIdx.x) * MOE_FFN_WARPS + warpId;

    const LongType packedStride = hExp >> 1;
    const LongType scaleStride = hExp >> 5;

    float totalAcc = 0.0f;
    for (int k = 0; k < topK; ++k) {
        const LongType slot = tok * topK + k;
        const LongType e = moeLoadIndex(topkIdx, idxIsInt64, slot);
        if (e < 0 || e >= numExperts) continue;

        const float rw = moeLoadFloat(topkWeights, wgtTypeCode, slot);
        const uint8_t* wRow = (d < dIn) ? (wDown + (e * dIn + d) * packedStride) : nullptr;
        const uint8_t* sRow = (d < dIn) ? (wDownScale + (e * dIn + d) * scaleStride) : nullptr;

        float expertAcc = 0.0f;
        for (LongType hBase = 0; hBase < hExp; hBase += MOE_FFN_CHUNK_K) {
            const int chunkLen = static_cast<int>((hExp - hBase < MOE_FFN_CHUNK_K) ? (hExp - hBase) : MOE_FFN_CHUNK_K);
            for (int i = threadIdx.x; i < chunkLen; i += MOE_FFN_THREADS) {
                sInter[i] = __ldg(inter + slot * hExp + hBase + i);
            }
            __syncthreads();

            if (d < dIn) {
                const int nBlocksChunk = chunkLen >> 5;
                if (lane < nBlocksChunk) {
                    const LongType blk = (hBase >> 5) + lane;
                    const uint4 w16 = __ldg(reinterpret_cast<const uint4*>(wRow + (blk << 4)));
                    const uint8_t eb = __ldg(sRow + blk);
                    expertAcc += moeDotMxfp4Block32(sInter + (lane << 5), w16, eb);
                }
            }
            __syncthreads();
        }

        if (d < dIn) {
            expertAcc = moeWarpReduceSum(expertAcc);
            if (lane == 0) totalAcc = fmaf(rw, expertAcc, totalAcc);
        }
    }

    if (d < dIn && lane == 0) {
        moeStoreFloat(outBuf, outTypeCode, tok * dIn + d, totalAcc);
    }
}

// Round 177: Fast Split-Scale MXFP4 Pack4 Decode Up kernel (dIn <= 768, dIn % 32 == 0).
// Loads sX[dIn] ONCE into bank-conflict-free 16B-aligned sPad (zero K-chunk barriers),
// runs 4 rows concurrently per warp (8 lanes/row, 2 passes = 32 rows/CTA) with direct
// 16B-aligned uint4 LDG.128 weight reads + hardware e2m1x2 decode!
SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, 4) void moeIndexedUpActMxfp4Pack4DecodeKernel(
    const void* __restrict__ xBuf, int xTypeCode,
    const uint8_t* __restrict__ wUp,
    const uint8_t* __restrict__ wUpScale,
    const void* __restrict__ topkIdx, bool idxIsInt64,
    float* __restrict__ inter,
    LongType numExperts, LongType dIn, LongType hExp, int topK,
    int actKind, float clampScale) {
    __shared__ __align__(16) float sPad[24 * 36]; // 3,456 B (16B-aligned per 32-elem block, 0 bank conflicts)

    const int warpId = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const LongType slot = static_cast<LongType>(blockIdx.y);
    const LongType ctaRowBase = static_cast<LongType>(blockIdx.x) * (MOE_FFN_WARPS * 8);
    const LongType e = moeLoadIndex(topkIdx, idxIsInt64, slot);

    if (e < 0 || e >= numExperts) {
        if (threadIdx.x < MOE_FFN_WARPS * 8) {
            const LongType h = ctaRowBase + threadIdx.x;
            if (h < hExp) inter[slot * hExp + h] = 0.0f;
        }
        return;
    }

    const LongType tok = slot / topK;
    const int dInInt = static_cast<int>(dIn);
    for (int i = threadIdx.x; i < dInInt; i += MOE_FFN_THREADS) {
        sPad[(i >> 5) * 36 + (i & 31)] = moeLoadFloat(xBuf, xTypeCode, tok * dIn + i);
    }
    __syncthreads();

    const int nBlocks = dInInt >> 5;
    const LongType packedStride = dIn >> 1;
    const LongType scaleStride = dIn >> 5;
    const int subWarp = lane >> 3; // 0..3
    const int subLane = lane & 7;  // 0..7
    const uint8_t* wExpBase = wUp + e * hExp * packedStride;
    const uint8_t* sExpBase = wUpScale + e * hExp * scaleStride;

    #pragma unroll 1
    for (int g = 0; g < 2; ++g) {
        const LongType h = ctaRowBase + warpId * 8 + g * 4 + subWarp;
        float acc = 0.0f;
        if (h < hExp) {
            const uint8_t* wRow = wExpBase + h * packedStride;
            const uint8_t* sRow = sExpBase + h * scaleStride;
            #pragma unroll 1
            for (int b = subLane; b < nBlocks; b += 8) {
                const uint4 w16 = __ldg(reinterpret_cast<const uint4*>(wRow + (b << 4)));
                const uint8_t eb = __ldg(sRow + b);
                acc += moeDotMxfp4Block32(sPad + b * 36, w16, eb);
            }
        }
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4, 8);
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2, 8);
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1, 8);
        if (subLane == 0 && h < hExp) {
            inter[slot * hExp + h] = moeApplyAct(acc, actKind, clampScale);
        }
    }
}

// Round 177: Fast Split-Scale MXFP4 Single-Token Decode Down kernel (hExp <= 4096, hExp % 32 == 0).
// Stages the entire expert intermediate row [hExp] ONCE into SMEM (16 KB -> 4 CTAs/SM),
// eliminating 4x K-chunk __syncthreads() barriers per expert while reading float4 LDS.128 + uint4 LDG.128!
SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, 4) void moeIndexedDownSumMxfp4FastDecodeKernel(
    const float* __restrict__ inter,
    const uint8_t* __restrict__ wDown,
    const uint8_t* __restrict__ wDownScale,
    const void* __restrict__ topkIdx, bool idxIsInt64,
    const void* __restrict__ topkWeights, int wgtTypeCode,
    void* __restrict__ outBuf, int outTypeCode,
    LongType numExperts, LongType dIn, LongType hExp, int topK) {
    __shared__ __align__(16) float sInter[4096]; // 16,384 B -> 4 CTAs/SM!

    const int warpId = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const LongType tok = static_cast<LongType>(blockIdx.y);
    const LongType d = static_cast<LongType>(blockIdx.x) * MOE_FFN_WARPS + warpId;

    const LongType packedStride = hExp >> 1;
    const LongType scaleStride = hExp >> 5;
    const int hExpVec4 = static_cast<int>(hExp) >> 2;
    const int nBlocks = static_cast<int>(hExp) >> 5;

    float totalAcc = 0.0f;
    for (int k = 0; k < topK; ++k) {
        const LongType slot = tok * topK + k;
        const LongType e = moeLoadIndex(topkIdx, idxIsInt64, slot);
        if (e < 0 || e >= numExperts) continue;

        const float rw = moeLoadFloat(topkWeights, wgtTypeCode, slot);
        const float4* __restrict__ inter4 = reinterpret_cast<const float4*>(inter + slot * hExp);
        float4* __restrict__ sInter4 = reinterpret_cast<float4*>(sInter);
        for (int v = threadIdx.x; v < hExpVec4; v += MOE_FFN_THREADS) {
            sInter4[v] = __ldg(inter4 + v);
        }
        __syncthreads();

        if (d < dIn) {
            const uint8_t* wRow = wDown + (e * dIn + d) * packedStride;
            const uint8_t* sRow = wDownScale + (e * dIn + d) * scaleStride;
            float expertAcc = 0.0f;
            #pragma unroll 1
            for (int b = lane; b < nBlocks; b += 32) {
                const uint4 w16 = __ldg(reinterpret_cast<const uint4*>(wRow + (b << 4)));
                const uint8_t eb = __ldg(sRow + b);
                expertAcc += moeDotMxfp4Block32(sInter + (b << 5), w16, eb);
            }
            expertAcc = moeWarpReduceSum(expertAcc);
            if (lane == 0) totalAcc = fmaf(rw, expertAcc, totalAcc);
        }
        __syncthreads();
    }

    if (d < dIn && lane == 0) {
        moeStoreFloat(outBuf, outTypeCode, tok * dIn + d, totalAcc);
    }
}

// Round 180: Tile-compacted Split-Scale MXFP4 Multi-Token Verify Up kernel (2 <= numTokens <= 16, dIn <= 768).
// Consumes compacted tiles from moeGroupPrefixSumKernel (tileM=4) so grid.y <= totalSlots (0 empty expert CTAs!).
SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, 4) void moeGroupedUpActMxfp4VerifyKernel(
    const void* __restrict__ xBuf, int xTypeCode,
    const uint8_t* __restrict__ wUp,
    const uint8_t* __restrict__ wUpScale,
    const int4* __restrict__ tiles,
    const int32_t* __restrict__ tileCount,
    const int32_t* __restrict__ sortedSlots,
    float* __restrict__ interSorted,
    LongType dIn, LongType hExp, int topK,
    int actKind, float clampScale) {
    __shared__ __align__(16) float sX[4][768]; // 12,288 B -> 4+ CTAs/SM!
    __shared__ int32_t sToks[4];

    const int tileIdx = static_cast<int>(blockIdx.y);
    if (tileIdx >= __ldg(tileCount)) return;
    const int4 mt = __ldg(tiles + tileIdx);
    const int e = mt.x;
    const int pos = mt.y;
    const int validT = mt.z;

    const int warpId = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int subWarp = lane >> 3; // 0..3 -> 4 rows/warp = 16 rows/CTA
    const int subLane = lane & 7;  // 0..7
    const LongType h = static_cast<LongType>(blockIdx.x) * (MOE_FFN_WARPS * 4) + warpId * 4 + subWarp;
    const int dInInt = static_cast<int>(dIn);
    const int nBlocks = dInInt >> 5;
    const LongType packedStride = dIn >> 1;
    const LongType scaleStride = dIn >> 5;
    const uint8_t* wRow = (h < hExp) ? (wUp + (static_cast<LongType>(e) * hExp + h) * packedStride) : nullptr;
    const uint8_t* sRow = (h < hExp) ? (wUpScale + (static_cast<LongType>(e) * hExp + h) * scaleStride) : nullptr;

    if (threadIdx.x < validT) {
        sToks[threadIdx.x] = static_cast<int32_t>(static_cast<uint32_t>(sortedSlots[pos + threadIdx.x]) / static_cast<uint32_t>(topK));
    }
    __syncthreads();
    for (int ti = 0; ti < validT; ++ti) {
        const LongType tokBase = static_cast<LongType>(sToks[ti]) * dIn;
        for (int i = threadIdx.x; i < dInInt; i += MOE_FFN_THREADS) {
            sX[ti][i] = moeLoadFloat(xBuf, xTypeCode, tokBase + i);
        }
    }
    __syncthreads();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (h < hExp) {
        #pragma unroll 1
        for (int b = subLane; b < nBlocks; b += 8) {
            const uint4 w16 = __ldg(reinterpret_cast<const uint4*>(wRow + (b << 4)));
            const uint8_t eb = __ldg(sRow + b);
            const int bOff = b << 5;
            if (validT == 1) {
                acc0 += moeDotMxfp4Block32(sX[0] + bOff, w16, eb);
            } else {
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
                const uint32_t words[4] = {w16.x, w16.y, w16.z, w16.w};
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const uint32_t word = words[wi];
                    const float2 f0 = moeDecodeE2m1Byte(word & 0xFFu);
                    const float2 f1 = moeDecodeE2m1Byte((word >> 8) & 0xFFu);
                    const float2 f2 = moeDecodeE2m1Byte((word >> 16) & 0xFFu);
                    const float2 f3 = moeDecodeE2m1Byte(word >> 24);
                    const int f4Off = (bOff >> 2) + wi * 2;
                    auto accumRow = [&](int ti, float& dst) {
                        const float4 x0 = reinterpret_cast<const float4*>(sX[ti])[f4Off];
                        const float4 x1 = reinterpret_cast<const float4*>(sX[ti])[f4Off + 1];
                        dst = fmaf(f0.x, x0.x, dst); dst = fmaf(f0.y, x0.y, dst);
                        dst = fmaf(f1.x, x0.z, dst); dst = fmaf(f1.y, x0.w, dst);
                        dst = fmaf(f2.x, x1.x, dst); dst = fmaf(f2.y, x1.y, dst);
                        dst = fmaf(f3.x, x1.z, dst); dst = fmaf(f3.y, x1.w, dst);
                    };
                    accumRow(0, b0);
                    accumRow(1, b1);
                    if (validT > 2) accumRow(2, b2);
                    if (validT > 3) accumRow(3, b3);
                }
                float extra = 1.0f;
                float sc = moeMxfp4BlockScale(eb, extra);
                if (extra != 1.0f) sc *= extra;
                acc0 = fmaf(b0, sc, acc0);
                acc1 = fmaf(b1, sc, acc1);
                if (validT > 2) acc2 = fmaf(b2, sc, acc2);
                if (validT > 3) acc3 = fmaf(b3, sc, acc3);
            }
        }
    }
    auto reduceAndStore = [&](int ti, float v) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, 4, 8);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 2, 8);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 1, 8);
        if (subLane == 0 && h < hExp) {
            interSorted[static_cast<LongType>(pos + ti) * hExp + h] = moeApplyAct(v, actKind, clampScale);
        }
    };
    reduceAndStore(0, acc0);
    if (validT > 1) reduceAndStore(1, acc1);
    if (validT > 2) reduceAndStore(2, acc2);
    if (validT > 3) reduceAndStore(3, acc3);
}

// Round 180: Tile-compacted Split-Scale MXFP4 Multi-Token Verify Down kernel (2 rows/warp = 8 rows/CTA).
// Consumes compacted tiles from moeGroupPrefixSumKernel (tileM=4) -> 14x fewer CTAs on E=512 + 2x fewer sInter loads!
SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, 3) void moeGroupedDownAccumMxfp4VerifyKernel(
    const float* __restrict__ interSorted,
    const uint8_t* __restrict__ wDown,
    const uint8_t* __restrict__ wDownScale,
    const void* __restrict__ topkWeights, int wgtTypeCode,
    const int4* __restrict__ tiles,
    const int32_t* __restrict__ tileCount,
    const int32_t* __restrict__ sortedSlots,
    float* __restrict__ outF32,
    LongType dIn, LongType hExp, int topK) {
    __shared__ __align__(16) float sInter[4][MOE_FFN_CHUNK_K]; // 16,384 B -> 4+ CTAs/SM
    __shared__ int32_t sToks[4];
    __shared__ float sWgts[4];

    const int tileIdx = static_cast<int>(blockIdx.y);
    if (tileIdx >= __ldg(tileCount)) return;
    const int4 mt = __ldg(tiles + tileIdx);
    const int e = mt.x;
    const int pos = mt.y;
    const int validT = mt.z;

    const int warpId = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const LongType dBase = static_cast<LongType>(blockIdx.x) * (MOE_FFN_WARPS * 2) + warpId * 2;
    const LongType packedStride = hExp >> 1;
    const LongType scaleStride = hExp >> 5;
    const uint8_t* wE = wDown + static_cast<LongType>(e) * dIn * packedStride;
    const uint8_t* sE = wDownScale + static_cast<LongType>(e) * dIn * scaleStride;

    if (threadIdx.x < validT) {
        const int32_t sl = sortedSlots[pos + threadIdx.x];
        sToks[threadIdx.x] = static_cast<int32_t>(static_cast<uint32_t>(sl) / static_cast<uint32_t>(topK));
        sWgts[threadIdx.x] = moeLoadFloat(topkWeights, wgtTypeCode, static_cast<LongType>(sl));
    }
    __syncthreads();

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool has0 = (dBase < dIn);
    const bool has1 = (dBase + 1 < dIn);
    const uint8_t* wRow0 = has0 ? (wE + dBase * packedStride) : nullptr;
    const uint8_t* sRow0 = has0 ? (sE + dBase * scaleStride) : nullptr;
    const uint8_t* wRow1 = has1 ? (wE + (dBase + 1) * packedStride) : nullptr;
    const uint8_t* sRow1 = has1 ? (sE + (dBase + 1) * scaleStride) : nullptr;

    for (LongType hBase = 0; hBase < hExp; hBase += MOE_FFN_CHUNK_K) {
        const int chunkLen = static_cast<int>((hExp - hBase < MOE_FFN_CHUNK_K) ? (hExp - hBase) : MOE_FFN_CHUNK_K);
        const int chunkVec4 = chunkLen >> 2;
        for (int ti = 0; ti < validT; ++ti) {
            const float4* __restrict__ src4 = reinterpret_cast<const float4*>(
                interSorted + static_cast<LongType>(pos + ti) * hExp + hBase);
            float4* __restrict__ dst4 = reinterpret_cast<float4*>(sInter[ti]);
            for (int v = threadIdx.x; v < chunkVec4; v += MOE_FFN_THREADS) {
                dst4[v] = __ldg(src4 + v);
            }
        }
        __syncthreads();

        const int nBlocksChunk = chunkLen >> 5;
        if (lane < nBlocksChunk) {
            const LongType blk = (hBase >> 5) + lane;
            if (has0) {
                const uint4 w16 = __ldg(reinterpret_cast<const uint4*>(wRow0 + (blk << 4)));
                const uint8_t eb = __ldg(sRow0 + blk);
                if (validT == 1) {
                    acc0[0] += moeDotMxfp4Block32(sInter[0] + (lane << 5), w16, eb);
                } else {
                    moeDotMxfp4Block32Tile4(sInter, lane << 5, validT, w16, eb, acc0);
                }
            }
            if (has1) {
                const uint4 w16 = __ldg(reinterpret_cast<const uint4*>(wRow1 + (blk << 4)));
                const uint8_t eb = __ldg(sRow1 + blk);
                if (validT == 1) {
                    acc1[0] += moeDotMxfp4Block32(sInter[0] + (lane << 5), w16, eb);
                } else {
                    moeDotMxfp4Block32Tile4(sInter, lane << 5, validT, w16, eb, acc1);
                }
            }
        }
        __syncthreads();
    }

    auto flushRow = [&](LongType d, bool active, float acc[4]) {
        if (!active) return;
        #pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            if (ti < validT) {
                const float v = moeWarpReduceSum(acc[ti]);
                if (lane == 0) {
                    atomicAdd(outF32 + static_cast<LongType>(sToks[ti]) * dIn + d, sWgts[ti] * v);
                }
            }
        }
    };
    flushRow(dBase, has0, acc0);
    flushRow(dBase + 1, has1, acc1);
}

template <typename W>
SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, 4) void moeIndexedUpActDenseDecodeKernel(
    const void* __restrict__ xBuf, int xTypeCode,
    const W* __restrict__ wUp,
    const void* __restrict__ topkIdx, bool idxIsInt64,
    float* __restrict__ inter,
    LongType numExperts, LongType dIn, LongType hExp, int topK,
    int actKind, float clampScale) {
    __shared__ float sX[MOE_FFN_CHUNK_K];

    const int warpId = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const LongType slot = static_cast<LongType>(blockIdx.y);
    const LongType tok = slot / topK;
    const LongType h = static_cast<LongType>(blockIdx.x) * MOE_FFN_WARPS + warpId;
    const LongType e = moeLoadIndex(topkIdx, idxIsInt64, slot);

    if (e < 0 || e >= numExperts) {
        if (lane == 0 && h < hExp) inter[slot * hExp + h] = 0.0f;
        return;
    }

    const W* wRow = (h < hExp) ? (wUp + (e * hExp + h) * dIn) : nullptr;
    float acc = 0.0f;
    for (LongType kBase = 0; kBase < dIn; kBase += MOE_FFN_CHUNK_K) {
        const int chunkLen = static_cast<int>((dIn - kBase < MOE_FFN_CHUNK_K) ? (dIn - kBase) : MOE_FFN_CHUNK_K);
        for (int i = threadIdx.x; i < chunkLen; i += MOE_FFN_THREADS) {
            sX[i] = moeLoadFloat(xBuf, xTypeCode, tok * dIn + kBase + i);
        }
        __syncthreads();

        if (h < hExp) {
            for (int i = lane; i < chunkLen; i += 32) {
                acc = fmaf(sX[i], moeLoadDenseW(wRow + kBase + i), acc);
            }
        }
        __syncthreads();
    }

    if (h < hExp) {
        acc = moeWarpReduceSum(acc);
        if (lane == 0) {
            inter[slot * hExp + h] = moeApplyAct(acc, actKind, clampScale);
        }
    }
}

template <typename W>
SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, 4) void moeIndexedDownSumDenseDecodeKernel(
    const float* __restrict__ inter,
    const W* __restrict__ wDown,
    const void* __restrict__ topkIdx, bool idxIsInt64,
    const void* __restrict__ topkWeights, int wgtTypeCode,
    void* __restrict__ outBuf, int outTypeCode,
    LongType numExperts, LongType dIn, LongType hExp, int topK) {
    __shared__ float sInter[MOE_FFN_CHUNK_K];

    const int warpId = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const LongType tok = static_cast<LongType>(blockIdx.y);
    const LongType d = static_cast<LongType>(blockIdx.x) * MOE_FFN_WARPS + warpId;

    float totalAcc = 0.0f;
    for (int k = 0; k < topK; ++k) {
        const LongType slot = tok * topK + k;
        const LongType e = moeLoadIndex(topkIdx, idxIsInt64, slot);
        if (e < 0 || e >= numExperts) continue;

        const float rw = moeLoadFloat(topkWeights, wgtTypeCode, slot);
        const W* wRow = (d < dIn) ? (wDown + (e * dIn + d) * hExp) : nullptr;

        float expertAcc = 0.0f;
        for (LongType hBase = 0; hBase < hExp; hBase += MOE_FFN_CHUNK_K) {
            const int chunkLen = static_cast<int>((hExp - hBase < MOE_FFN_CHUNK_K) ? (hExp - hBase) : MOE_FFN_CHUNK_K);
            for (int i = threadIdx.x; i < chunkLen; i += MOE_FFN_THREADS) {
                sInter[i] = __ldg(inter + slot * hExp + hBase + i);
            }
            __syncthreads();

            if (d < dIn) {
                for (int i = lane; i < chunkLen; i += 32) {
                    expertAcc = fmaf(sInter[i], moeLoadDenseW(wRow + hBase + i), expertAcc);
                }
            }
            __syncthreads();
        }

        if (d < dIn) {
            expertAcc = moeWarpReduceSum(expertAcc);
            if (lane == 0) totalAcc = fmaf(rw, expertAcc, totalAcc);
        }
    }

    if (d < dIn && lane == 0) {
        moeStoreFloat(outBuf, outTypeCode, tok * dIn + d, totalAcc);
    }
}

// ── Prefill Grouped Kernels (T > 16, GPU-only grouping, 4x weight reuse) ───

SD_KERNEL __launch_bounds__(256, 4) void moeGroupCountKernel(
    const void* __restrict__ topkIdx, bool idxIsInt64,
    int32_t* __restrict__ expertCounts,
    LongType totalSlots, LongType numExperts) {
    const LongType slot = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (slot >= totalSlots) return;
    const LongType e = moeLoadIndex(topkIdx, idxIsInt64, slot);
    if (e >= 0 && e < numExperts) {
        atomicAdd(&expertCounts[e], 1);
    }
}

SD_KERNEL __launch_bounds__(256, 4) void moeGroupPrefixSumKernel(
    const int32_t* __restrict__ expertCounts,
    int32_t* __restrict__ expertOffsets,
    int32_t* __restrict__ expertCursors,
    int numExperts,
    int4* __restrict__ upTiles = nullptr,
    int32_t* __restrict__ upTileCount = nullptr,
    int upTileM = 0,
    int4* __restrict__ dnTiles = nullptr,
    int32_t* __restrict__ dnTileCount = nullptr,
    int dnTileM = 0) {
    __shared__ int sWarpSum[8];
    __shared__ int sWarpUp[8];
    __shared__ int sWarpDn[8];
    __shared__ int sCarry[3];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid < 3) sCarry[tid] = 0;
    __syncthreads();

    auto warpExclScan = [lane](int val, int& warpTotal) -> int {
        int x = val;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int n = __shfl_up_sync(0xFFFFFFFFu, x, off);
            if (lane >= off) x += n;
        }
        warpTotal = __shfl_sync(0xFFFFFFFFu, x, 31);
        return x - val;
    };

    const bool doUp = (upTileM > 0 && upTiles != nullptr);
    const bool doDn = (dnTileM > 0 && dnTiles != nullptr);

    for (int base = 0; base < numExperts; base += 256) {
        const int e = base + tid;
        const int c = (e < numExperts) ? expertCounts[e] : 0;
        const int uc = (doUp && c > 0) ? ((c + upTileM - 1) / upTileM) : 0;
        const int dc = (doDn && c > 0) ? ((c + dnTileM - 1) / dnTileM) : 0;

        int wSum = 0, wUp = 0, wDn = 0;
        const int exSum = warpExclScan(c, wSum);
        const int exUp = warpExclScan(uc, wUp);
        const int exDn = warpExclScan(dc, wDn);
        if (lane == 0) {
            sWarpSum[warp] = wSum;
            sWarpUp[warp] = wUp;
            sWarpDn[warp] = wDn;
        }
        __syncthreads();

        if (warp == 0) {
            const int bs = (lane < 8) ? sWarpSum[lane] : 0;
            const int bu = (lane < 8) ? sWarpUp[lane] : 0;
            const int bd = (lane < 8) ? sWarpDn[lane] : 0;
            int totS = 0, totU = 0, totD = 0;
            const int eBs = warpExclScan(bs, totS);
            const int eBu = warpExclScan(bu, totU);
            const int eBd = warpExclScan(bd, totD);
            if (lane < 8) {
                sWarpSum[lane] = sCarry[0] + eBs;
                sWarpUp[lane] = sCarry[1] + eBu;
                sWarpDn[lane] = sCarry[2] + eBd;
            }
            if (lane == 0) {
                sCarry[0] += totS;
                sCarry[1] += totU;
                sCarry[2] += totD;
            }
        }
        __syncthreads();

        if (e < numExperts) {
            const int off = sWarpSum[warp] + exSum;
            expertOffsets[e] = off;
            expertCursors[e] = off;
            if (uc > 0) {
                int uPos = sWarpUp[warp] + exUp;
                for (int p = 0; p < c; p += upTileM) {
                    const int v = (c - p < upTileM) ? (c - p) : upTileM;
                    upTiles[uPos++] = make_int4(e, off + p, v, 0);
                }
            }
            if (dc > 0) {
                int dPos = sWarpDn[warp] + exDn;
                for (int p = 0; p < c; p += dnTileM) {
                    const int v = (c - p < dnTileM) ? (c - p) : dnTileM;
                    dnTiles[dPos++] = make_int4(e, off + p, v, 0);
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        expertOffsets[numExperts] = sCarry[0];
        if (upTileCount != nullptr) *upTileCount = sCarry[1];
        if (dnTileCount != nullptr && dnTileM > 0) *dnTileCount = sCarry[2];
    }
}

SD_KERNEL __launch_bounds__(256, 4) void moeGroupScatterKernel(
    const void* __restrict__ topkIdx, bool idxIsInt64,
    int32_t* __restrict__ expertCursors,
    int32_t* __restrict__ sortedSlots,
    LongType totalSlots, LongType numExperts) {
    const LongType slot = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (slot >= totalSlots) return;
    const LongType e = moeLoadIndex(topkIdx, idxIsInt64, slot);
    if (e >= 0 && e < numExperts) {
        const int pos = atomicAdd(&expertCursors[e], 1);
        sortedSlots[pos] = static_cast<int32_t>(slot);
    }
}

SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, 3) void moeGroupedUpActMxfp4PrefillKernel(
    const void* __restrict__ xBuf, int xTypeCode,
    const uint8_t* __restrict__ wUp,
    const uint8_t* __restrict__ wUpScale,
    const int32_t* __restrict__ expertOffsets,
    const int32_t* __restrict__ sortedSlots,
    float* __restrict__ inter,
    LongType dIn, LongType hExp, int topK,
    int actKind, float clampScale) {
    __shared__ float sX[MOE_FFN_TILE_T][MOE_FFN_CHUNK_K];
    __shared__ int32_t sSlots[MOE_FFN_TILE_T];
    __shared__ LongType sToks[MOE_FFN_TILE_T];

    const int e = static_cast<int>(blockIdx.y);
    const int start = expertOffsets[e];
    const int end = expertOffsets[e + 1];
    if (start >= end) return;

    const int warpId = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const LongType h = static_cast<LongType>(blockIdx.x) * MOE_FFN_WARPS + warpId;
    const LongType packedStride = dIn >> 1;
    const LongType scaleStride = dIn >> 5;
    const uint8_t* wRow = (h < hExp) ? (wUp + (static_cast<LongType>(e) * hExp + h) * packedStride) : nullptr;
    const uint8_t* sRow = (h < hExp) ? (wUpScale + (static_cast<LongType>(e) * hExp + h) * scaleStride) : nullptr;

    for (int pos = start; pos < end; pos += MOE_FFN_TILE_T) {
        const int validT = (end - pos < MOE_FFN_TILE_T) ? (end - pos) : MOE_FFN_TILE_T;
        if (threadIdx.x < validT) {
            const int32_t sl = sortedSlots[pos + threadIdx.x];
            sSlots[threadIdx.x] = sl;
            sToks[threadIdx.x] = static_cast<LongType>(sl) / topK;
        }
        __syncthreads();

        float acc[MOE_FFN_TILE_T] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (LongType kBase = 0; kBase < dIn; kBase += MOE_FFN_CHUNK_K) {
            const int chunkLen = static_cast<int>((dIn - kBase < MOE_FFN_CHUNK_K) ? (dIn - kBase) : MOE_FFN_CHUNK_K);
            for (int ti = 0; ti < validT; ++ti) {
                const LongType tok = sToks[ti];
                for (int i = threadIdx.x; i < chunkLen; i += MOE_FFN_THREADS) {
                    sX[ti][i] = moeLoadFloat(xBuf, xTypeCode, tok * dIn + kBase + i);
                }
            }
            __syncthreads();

            if (h < hExp) {
                const int nBlocksChunk = chunkLen >> 5;
                if (lane < nBlocksChunk) {
                    const LongType blk = (kBase >> 5) + lane;
                    const uint4 w16 = __ldg(reinterpret_cast<const uint4*>(wRow + (blk << 4)));
                    const uint8_t eb = __ldg(sRow + blk);
                    moeDotMxfp4Block32Tile4(sX, lane << 5, validT, w16, eb, acc);
                }
            }
            __syncthreads();
        }

        if (h < hExp) {
            #pragma unroll
            for (int ti = 0; ti < MOE_FFN_TILE_T; ++ti) {
                if (ti < validT) {
                    const float v = moeWarpReduceSum(acc[ti]);
                    if (lane == 0) {
                        inter[static_cast<LongType>(sSlots[ti]) * hExp + h] = moeApplyAct(v, actKind, clampScale);
                    }
                }
            }
        }
        __syncthreads();
    }
}

SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, 3) void moeGroupedDownAccumMxfp4PrefillKernel(
    const float* __restrict__ inter,
    const uint8_t* __restrict__ wDown,
    const uint8_t* __restrict__ wDownScale,
    const void* __restrict__ topkWeights, int wgtTypeCode,
    const int32_t* __restrict__ expertOffsets,
    const int32_t* __restrict__ sortedSlots,
    float* __restrict__ outF32,
    LongType dIn, LongType hExp, int topK) {
    __shared__ float sInter[MOE_FFN_TILE_T][MOE_FFN_CHUNK_K];
    __shared__ int32_t sSlots[MOE_FFN_TILE_T];
    __shared__ LongType sToks[MOE_FFN_TILE_T];
    __shared__ float sWgts[MOE_FFN_TILE_T];

    const int e = static_cast<int>(blockIdx.y);
    const int start = expertOffsets[e];
    const int end = expertOffsets[e + 1];
    if (start >= end) return;

    const int warpId = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const LongType d = static_cast<LongType>(blockIdx.x) * MOE_FFN_WARPS + warpId;
    const LongType packedStride = hExp >> 1;
    const LongType scaleStride = hExp >> 5;
    const uint8_t* wRow = (d < dIn) ? (wDown + (static_cast<LongType>(e) * dIn + d) * packedStride) : nullptr;
    const uint8_t* sRow = (d < dIn) ? (wDownScale + (static_cast<LongType>(e) * dIn + d) * scaleStride) : nullptr;

    for (int pos = start; pos < end; pos += MOE_FFN_TILE_T) {
        const int validT = (end - pos < MOE_FFN_TILE_T) ? (end - pos) : MOE_FFN_TILE_T;
        if (threadIdx.x < validT) {
            const int32_t sl = sortedSlots[pos + threadIdx.x];
            sSlots[threadIdx.x] = sl;
            sToks[threadIdx.x] = static_cast<LongType>(sl) / topK;
            sWgts[threadIdx.x] = moeLoadFloat(topkWeights, wgtTypeCode, static_cast<LongType>(sl));
        }
        __syncthreads();

        float acc[MOE_FFN_TILE_T] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (LongType hBase = 0; hBase < hExp; hBase += MOE_FFN_CHUNK_K) {
            const int chunkLen = static_cast<int>((hExp - hBase < MOE_FFN_CHUNK_K) ? (hExp - hBase) : MOE_FFN_CHUNK_K);
            for (int ti = 0; ti < validT; ++ti) {
                const LongType sl = static_cast<LongType>(sSlots[ti]);
                for (int i = threadIdx.x; i < chunkLen; i += MOE_FFN_THREADS) {
                    sInter[ti][i] = __ldg(inter + sl * hExp + hBase + i);
                }
            }
            __syncthreads();

            if (d < dIn) {
                const int nBlocksChunk = chunkLen >> 5;
                if (lane < nBlocksChunk) {
                    const LongType blk = (hBase >> 5) + lane;
                    const uint4 w16 = __ldg(reinterpret_cast<const uint4*>(wRow + (blk << 4)));
                    const uint8_t eb = __ldg(sRow + blk);
                    moeDotMxfp4Block32Tile4(sInter, lane << 5, validT, w16, eb, acc);
                }
            }
            __syncthreads();
        }

        if (d < dIn) {
            #pragma unroll
            for (int ti = 0; ti < MOE_FFN_TILE_T; ++ti) {
                if (ti < validT) {
                    const float v = moeWarpReduceSum(acc[ti]);
                    if (lane == 0) {
                        atomicAdd(&outF32[sToks[ti] * dIn + d], sWgts[ti] * v);
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <typename W>
SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, 3) void moeGroupedUpActDensePrefillKernel(
    const void* __restrict__ xBuf, int xTypeCode,
    const W* __restrict__ wUp,
    const int32_t* __restrict__ expertOffsets,
    const int32_t* __restrict__ sortedSlots,
    float* __restrict__ inter,
    LongType dIn, LongType hExp, int topK,
    int actKind, float clampScale) {
    __shared__ float sX[MOE_FFN_TILE_T][MOE_FFN_CHUNK_K];
    __shared__ int32_t sSlots[MOE_FFN_TILE_T];
    __shared__ LongType sToks[MOE_FFN_TILE_T];

    const int e = static_cast<int>(blockIdx.y);
    const int start = expertOffsets[e];
    const int end = expertOffsets[e + 1];
    if (start >= end) return;

    const int warpId = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const LongType h = static_cast<LongType>(blockIdx.x) * MOE_FFN_WARPS + warpId;
    const W* wRow = (h < hExp) ? (wUp + (static_cast<LongType>(e) * hExp + h) * dIn) : nullptr;

    for (int pos = start; pos < end; pos += MOE_FFN_TILE_T) {
        const int validT = (end - pos < MOE_FFN_TILE_T) ? (end - pos) : MOE_FFN_TILE_T;
        if (threadIdx.x < validT) {
            const int32_t sl = sortedSlots[pos + threadIdx.x];
            sSlots[threadIdx.x] = sl;
            sToks[threadIdx.x] = static_cast<LongType>(sl) / topK;
        }
        __syncthreads();

        float acc[MOE_FFN_TILE_T] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (LongType kBase = 0; kBase < dIn; kBase += MOE_FFN_CHUNK_K) {
            const int chunkLen = static_cast<int>((dIn - kBase < MOE_FFN_CHUNK_K) ? (dIn - kBase) : MOE_FFN_CHUNK_K);
            for (int ti = 0; ti < validT; ++ti) {
                const LongType tok = sToks[ti];
                for (int i = threadIdx.x; i < chunkLen; i += MOE_FFN_THREADS) {
                    sX[ti][i] = moeLoadFloat(xBuf, xTypeCode, tok * dIn + kBase + i);
                }
            }
            __syncthreads();

            if (h < hExp) {
                for (int i = lane; i < chunkLen; i += 32) {
                    const float wv = moeLoadDenseW(wRow + kBase + i);
                    acc[0] = fmaf(sX[0][i], wv, acc[0]);
                    if (validT > 1) acc[1] = fmaf(sX[1][i], wv, acc[1]);
                    if (validT > 2) acc[2] = fmaf(sX[2][i], wv, acc[2]);
                    if (validT > 3) acc[3] = fmaf(sX[3][i], wv, acc[3]);
                }
            }
            __syncthreads();
        }

        if (h < hExp) {
            #pragma unroll
            for (int ti = 0; ti < MOE_FFN_TILE_T; ++ti) {
                if (ti < validT) {
                    const float v = moeWarpReduceSum(acc[ti]);
                    if (lane == 0) {
                        inter[static_cast<LongType>(sSlots[ti]) * hExp + h] = moeApplyAct(v, actKind, clampScale);
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <typename W>
SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, 3) void moeGroupedDownAccumDensePrefillKernel(
    const float* __restrict__ inter,
    const W* __restrict__ wDown,
    const void* __restrict__ topkWeights, int wgtTypeCode,
    const int32_t* __restrict__ expertOffsets,
    const int32_t* __restrict__ sortedSlots,
    float* __restrict__ outF32,
    LongType dIn, LongType hExp, int topK) {
    __shared__ float sInter[MOE_FFN_TILE_T][MOE_FFN_CHUNK_K];
    __shared__ int32_t sSlots[MOE_FFN_TILE_T];
    __shared__ LongType sToks[MOE_FFN_TILE_T];
    __shared__ float sWgts[MOE_FFN_TILE_T];

    const int e = static_cast<int>(blockIdx.y);
    const int start = expertOffsets[e];
    const int end = expertOffsets[e + 1];
    if (start >= end) return;

    const int warpId = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const LongType d = static_cast<LongType>(blockIdx.x) * MOE_FFN_WARPS + warpId;
    const W* wRow = (d < dIn) ? (wDown + (static_cast<LongType>(e) * dIn + d) * hExp) : nullptr;

    for (int pos = start; pos < end; pos += MOE_FFN_TILE_T) {
        const int validT = (end - pos < MOE_FFN_TILE_T) ? (end - pos) : MOE_FFN_TILE_T;
        if (threadIdx.x < validT) {
            const int32_t sl = sortedSlots[pos + threadIdx.x];
            sSlots[threadIdx.x] = sl;
            sToks[threadIdx.x] = static_cast<LongType>(sl) / topK;
            sWgts[threadIdx.x] = moeLoadFloat(topkWeights, wgtTypeCode, static_cast<LongType>(sl));
        }
        __syncthreads();

        float acc[MOE_FFN_TILE_T] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (LongType hBase = 0; hBase < hExp; hBase += MOE_FFN_CHUNK_K) {
            const int chunkLen = static_cast<int>((hExp - hBase < MOE_FFN_CHUNK_K) ? (hExp - hBase) : MOE_FFN_CHUNK_K);
            for (int ti = 0; ti < validT; ++ti) {
                const LongType sl = static_cast<LongType>(sSlots[ti]);
                for (int i = threadIdx.x; i < chunkLen; i += MOE_FFN_THREADS) {
                    sInter[ti][i] = __ldg(inter + sl * hExp + hBase + i);
                }
            }
            __syncthreads();

            if (d < dIn) {
                for (int i = lane; i < chunkLen; i += 32) {
                    const float wv = moeLoadDenseW(wRow + hBase + i);
                    acc[0] = fmaf(sInter[0][i], wv, acc[0]);
                    if (validT > 1) acc[1] = fmaf(sInter[1][i], wv, acc[1]);
                    if (validT > 2) acc[2] = fmaf(sInter[2][i], wv, acc[2]);
                    if (validT > 3) acc[3] = fmaf(sInter[3][i], wv, acc[3]);
                }
            }
            __syncthreads();
        }

        if (d < dIn) {
            #pragma unroll
            for (int ti = 0; ti < MOE_FFN_TILE_T; ++ti) {
                if (ti < validT) {
                    const float v = moeWarpReduceSum(acc[ti]);
                    if (lane == 0) {
                        atomicAdd(&outF32[sToks[ti] * dIn + d], sWgts[ti] * v);
                    }
                }
            }
        }
        __syncthreads();
    }
}

SD_KERNEL __launch_bounds__(256, 4) void moeCastF32ToOutKernel(
    const float* __restrict__ src, void* __restrict__ dst, int outTypeCode, LongType n) {
    const LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        moeStoreFloat(dst, outTypeCode, i, src[i]);
    }
}

template <typename W>
static void launchMoeIndexedFfnDenseDecode_(
    cudaStream_t stream, const void* xBuf, int xTypeCode,
    const void* wUpBuf, const void* wDownBuf,
    const void* idxBuf, bool idxIsInt64,
    const void* wgtBuf, int wgtTypeCode,
    void* outBuf, int outTypeCode,
    float* inter, LongType numTokens, LongType numExperts,
    LongType dIn, LongType hExp, int topK, int actKind, float clampScale) {
    const dim3 upGrid(static_cast<unsigned int>((hExp + MOE_FFN_WARPS - 1) / MOE_FFN_WARPS),
                      static_cast<unsigned int>(numTokens * topK));
    moeIndexedUpActDenseDecodeKernel<W><<<upGrid, MOE_FFN_THREADS, 0, stream>>>(
        xBuf, xTypeCode, reinterpret_cast<const W*>(wUpBuf), idxBuf, idxIsInt64,
        inter, numExperts, dIn, hExp, topK, actKind, clampScale);
    const dim3 dnGrid(static_cast<unsigned int>((dIn + MOE_FFN_WARPS - 1) / MOE_FFN_WARPS),
                      static_cast<unsigned int>(numTokens));
    moeIndexedDownSumDenseDecodeKernel<W><<<dnGrid, MOE_FFN_THREADS, 0, stream>>>(
        inter, reinterpret_cast<const W*>(wDownBuf), idxBuf, idxIsInt64,
        wgtBuf, wgtTypeCode, outBuf, outTypeCode, numExperts, dIn, hExp, topK);
}

template <typename W>
static void launchMoeIndexedFfnDensePrefill_(
    cudaStream_t stream, const void* xBuf, int xTypeCode,
    const void* wUpBuf, const void* wDownBuf,
    const void* wgtBuf, int wgtTypeCode,
    const int32_t* expertOffsets, const int32_t* sortedSlots,
    float* inter, float* outF32, LongType numExperts,
    LongType dIn, LongType hExp, int topK, int actKind, float clampScale) {
    const dim3 upGrid(static_cast<unsigned int>((hExp + MOE_FFN_WARPS - 1) / MOE_FFN_WARPS),
                      static_cast<unsigned int>(numExperts));
    moeGroupedUpActDensePrefillKernel<W><<<upGrid, MOE_FFN_THREADS, 0, stream>>>(
        xBuf, xTypeCode, reinterpret_cast<const W*>(wUpBuf),
        expertOffsets, sortedSlots, inter, dIn, hExp, topK, actKind, clampScale);
    const dim3 dnGrid(static_cast<unsigned int>((dIn + MOE_FFN_WARPS - 1) / MOE_FFN_WARPS),
                      static_cast<unsigned int>(numExperts));
    moeGroupedDownAccumDensePrefillKernel<W><<<dnGrid, MOE_FFN_THREADS, 0, stream>>>(
        inter, reinterpret_cast<const W*>(wDownBuf), wgtBuf, wgtTypeCode,
        expertOffsets, sortedSlots, outF32, dIn, hExp, topK);
}

static bool moeDeviceHasAmpereOrNewer(int deviceId) {
    static int cachedMajor[16] = {0};
    if (deviceId >= 0 && deviceId < 16 && cachedMajor[deviceId] != 0) {
        return cachedMajor[deviceId] >= 8;
    }
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, deviceId) != cudaSuccess) {
        return false;
    }
    if (deviceId >= 0 && deviceId < 16) cachedMajor[deviceId] = major;
    return major >= 8;
}

static void launchMoeGroupedSplitMxfp4TcPrefill_(
    cudaStream_t stream,
    const void* xBuf, int xTypeCode,
    const uint8_t* wUp, const uint8_t* wUpScale,
    const uint8_t* wDown, const uint8_t* wDownScale,
    const void* wgtBuf, int wgtTypeCode,
    const int32_t* expertOffsets,
    const int4* dnTiles, const int32_t* dnTileCount, int maxDnTiles,
    const int32_t* sortedSlots,
    void* interBf16, float* outF32,
    LongType numExperts, LongType dIn, LongType hExp, int topK,
    int actKind, float clampScale);

}  // namespace

void moeIndexedFfn(LaunchContext* context,
                     NDArray* x,
                     NDArray* wUp,
                     NDArray* wDown,
                     NDArray* topkIdx,
                     NDArray* topkWeights,
                     NDArray* wUpScale,
                     NDArray* wDownScale,
                     NDArray* output,
                     int actKind,
                     float clampScale) {
    const LongType dIn = x->sizeAt(-1);
    const LongType numTokens = dIn > 0 ? (x->lengthOf() / dIn) : 0;
    const LongType numExperts = wUp->sizeAt(0);
    const LongType hExp = wUp->sizeAt(1);
    const int topK = static_cast<int>(topkIdx->sizeAt(-1));
    if (numTokens <= 0 || dIn <= 0 || hExp <= 0 || topK <= 0) return;

    const bool isMxfp4 = (wUp->dataType() == DataType::UINT8);
    if (isMxfp4) {
        NDArray::prepareSpecialUse({output}, {x, wUp, wDown, topkIdx, topkWeights, wUpScale, wDownScale});
    } else {
        NDArray::prepareSpecialUse({output}, {x, wUp, wDown, topkIdx, topkWeights});
    }

    auto* streamPtr = context->getCudaStream();
    cudaStream_t stream = *streamPtr;
    const bool capturing = DebugHelper::streamIsBeingCaptured(streamPtr);
    const int deviceId = context->getDeviceID();

    const int xTypeCode = moeFloatTypeCode(x->dataType());
    const int wgtTypeCode = moeFloatTypeCode(topkWeights->dataType());
    const int outTypeCode = moeFloatTypeCode(output->dataType());
    const bool idxIsInt64 = (topkIdx->dataType() == DataType::INT64);

    const LongType totalSlots = numTokens * static_cast<LongType>(topK);
    const bool usePrefill = (numTokens > MOE_FFN_PREFILL_THRESHOLD);
    const bool useGroupedVerifyMxfp4 = isMxfp4 && !usePrefill && numTokens >= 2
        && dIn > 0 && dIn <= 768 && (dIn & 31) == 0 && hExp >= 64 && (hExp & 31) == 0;
    const bool useSplitMxfp4Tc = isMxfp4 && usePrefill
        && moeDeviceHasAmpereOrNewer(deviceId)
        && (totalSlots >= numExperts)
        && dIn > 0 && dIn <= 768 && (dIn & 127) == 0
        && hExp >= 512 && (hExp & 511) == 0
        && ((reinterpret_cast<uintptr_t>(wUp->specialBuffer()) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(wDown->specialBuffer()) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(wDownScale->specialBuffer()) & 15u) == 0u);
    const bool needsGrouping = usePrefill || useGroupedVerifyMxfp4;
    const bool outNeedsF32Temp = needsGrouping && (outTypeCode != 0);

    const bool useCompactTiles = useSplitMxfp4Tc || useGroupedVerifyMxfp4;
    const int dnTileM = useSplitMxfp4Tc ? 128 : 4;
    const int maxDnTiles = useCompactTiles
        ? static_cast<int>(std::min<LongType>(totalSlots, numExperts + (totalSlots + dnTileM - 1) / dnTileM)) : 0;

    size_t interBytes = moeAlign256(static_cast<size_t>(totalSlots) * static_cast<size_t>(hExp)
        * (useSplitMxfp4Tc ? sizeof(uint16_t) : sizeof(float)));
    size_t countsBytes = needsGrouping ? moeAlign256(static_cast<size_t>(numExperts) * sizeof(int32_t)) : 0;
    size_t offsetsBytes = needsGrouping ? moeAlign256(static_cast<size_t>(numExperts + 1) * sizeof(int32_t)) : 0;
    size_t cursorsBytes = needsGrouping ? moeAlign256(static_cast<size_t>(numExperts) * sizeof(int32_t)) : 0;
    size_t sortedBytes = needsGrouping ? moeAlign256(static_cast<size_t>(totalSlots) * sizeof(int32_t)) : 0;
    size_t dnTilesBytes = useCompactTiles ? moeAlign256(static_cast<size_t>(maxDnTiles) * sizeof(int4)) : 0;
    size_t dnCountBytes = useCompactTiles ? moeAlign256(sizeof(int32_t)) : 0;
    size_t outF32Bytes = outNeedsF32Temp
        ? moeAlign256(static_cast<size_t>(numTokens) * static_cast<size_t>(dIn) * sizeof(float)) : 0;

    const size_t totalScratchBytes = interBytes + countsBytes + offsetsBytes + cursorsBytes
        + sortedBytes + dnTilesBytes + dnCountBytes + outF32Bytes;
    void* slab = acquireMoeIndexedFfnScratch(deviceId, stream, totalScratchBytes, capturing);
    if (slab == nullptr) {
        THROW_EXCEPTION("moeIndexedFfn CUDA: failed to allocate scratch slab");
    }

    char* cursor = static_cast<char*>(slab);
    float* inter = reinterpret_cast<float*>(cursor);
    cursor += interBytes;

    const void* xBuf = x->specialBuffer();
    const void* wUpBuf = wUp->specialBuffer();
    const void* wDownBuf = wDown->specialBuffer();
    const void* idxBuf = topkIdx->specialBuffer();
    const void* wgtBuf = topkWeights->specialBuffer();
    void* outBuf = output->specialBuffer();

    if (!needsGrouping) {
        if (isMxfp4) {
            const uint8_t* wUpScalePtr = reinterpret_cast<const uint8_t*>(wUpScale->specialBuffer());
            const uint8_t* wDownScalePtr = reinterpret_cast<const uint8_t*>(wDownScale->specialBuffer());
            if (dIn > 0 && dIn <= 768 && (dIn & 31) == 0 && hExp >= 64) {
                const dim3 upGrid(static_cast<unsigned int>((hExp + MOE_FFN_WARPS * 8 - 1) / (MOE_FFN_WARPS * 8)),
                                  static_cast<unsigned int>(totalSlots));
                moeIndexedUpActMxfp4Pack4DecodeKernel<<<upGrid, MOE_FFN_THREADS, 0, stream>>>(
                    xBuf, xTypeCode,
                    reinterpret_cast<const uint8_t*>(wUpBuf), wUpScalePtr,
                    idxBuf, idxIsInt64, inter, numExperts, dIn, hExp, topK, actKind, clampScale);
            } else {
                const dim3 upGrid(static_cast<unsigned int>((hExp + MOE_FFN_WARPS - 1) / MOE_FFN_WARPS),
                                  static_cast<unsigned int>(totalSlots));
                moeIndexedUpActMxfp4DecodeKernel<<<upGrid, MOE_FFN_THREADS, 0, stream>>>(
                    xBuf, xTypeCode,
                    reinterpret_cast<const uint8_t*>(wUpBuf), wUpScalePtr,
                    idxBuf, idxIsInt64, inter, numExperts, dIn, hExp, topK, actKind, clampScale);
            }
            const dim3 dnGrid(static_cast<unsigned int>((dIn + MOE_FFN_WARPS - 1) / MOE_FFN_WARPS),
                              static_cast<unsigned int>(numTokens));
            if (hExp > 0 && hExp <= 4096 && (hExp & 31) == 0) {
                moeIndexedDownSumMxfp4FastDecodeKernel<<<dnGrid, MOE_FFN_THREADS, 0, stream>>>(
                    inter,
                    reinterpret_cast<const uint8_t*>(wDownBuf), wDownScalePtr,
                    idxBuf, idxIsInt64, wgtBuf, wgtTypeCode, outBuf, outTypeCode,
                    numExperts, dIn, hExp, topK);
            } else {
                moeIndexedDownSumMxfp4DecodeKernel<<<dnGrid, MOE_FFN_THREADS, 0, stream>>>(
                    inter,
                    reinterpret_cast<const uint8_t*>(wDownBuf), wDownScalePtr,
                    idxBuf, idxIsInt64, wgtBuf, wgtTypeCode, outBuf, outTypeCode,
                    numExperts, dIn, hExp, topK);
            }
        } else {
            BUILD_SINGLE_SELECTOR(wUp->dataType(), launchMoeIndexedFfnDenseDecode_,
                                  (stream, xBuf, xTypeCode, wUpBuf, wDownBuf, idxBuf, idxIsInt64,
                                   wgtBuf, wgtTypeCode, outBuf, outTypeCode, inter, numTokens,
                                   numExperts, dIn, hExp, topK, actKind, clampScale),
                                  SD_FLOAT_TYPES);
        }
    } else {
        int32_t* expertCounts = reinterpret_cast<int32_t*>(cursor); cursor += countsBytes;
        int32_t* expertOffsets = reinterpret_cast<int32_t*>(cursor); cursor += offsetsBytes;
        int32_t* expertCursors = reinterpret_cast<int32_t*>(cursor); cursor += cursorsBytes;
        int32_t* sortedSlots = reinterpret_cast<int32_t*>(cursor); cursor += sortedBytes;
        int4* dnTiles = useCompactTiles ? reinterpret_cast<int4*>(cursor) : nullptr; cursor += dnTilesBytes;
        int32_t* dnTileCount = useCompactTiles ? reinterpret_cast<int32_t*>(cursor) : nullptr; cursor += dnCountBytes;
        float* outF32 = outNeedsF32Temp ? reinterpret_cast<float*>(cursor) : reinterpret_cast<float*>(outBuf);

        (void)cudaMemsetAsync(expertCounts, 0, static_cast<size_t>(numExperts) * sizeof(int32_t), stream);
        (void)cudaMemsetAsync(outF32, 0, static_cast<size_t>(numTokens) * static_cast<size_t>(dIn) * sizeof(float), stream);

        const unsigned int slotBlocks = static_cast<unsigned int>((totalSlots + 255) / 256);
        moeGroupCountKernel<<<slotBlocks, 256, 0, stream>>>(
            idxBuf, idxIsInt64, expertCounts, totalSlots, numExperts);
        moeGroupPrefixSumKernel<<<1, 256, 0, stream>>>(
            expertCounts, expertOffsets, expertCursors, static_cast<int>(numExperts),
            nullptr, nullptr, 0,
            dnTiles, dnTileCount, useCompactTiles ? dnTileM : 0);
        moeGroupScatterKernel<<<slotBlocks, 256, 0, stream>>>(
            idxBuf, idxIsInt64, expertCursors, sortedSlots, totalSlots, numExperts);

        if (isMxfp4) {
            const uint8_t* wUpScalePtr = reinterpret_cast<const uint8_t*>(wUpScale->specialBuffer());
            const uint8_t* wDownScalePtr = reinterpret_cast<const uint8_t*>(wDownScale->specialBuffer());
            if (useGroupedVerifyMxfp4) {
                const dim3 upGrid(static_cast<unsigned int>((hExp + MOE_FFN_WARPS * 4 - 1) / (MOE_FFN_WARPS * 4)),
                                  static_cast<unsigned int>(maxDnTiles));
                moeGroupedUpActMxfp4VerifyKernel<<<upGrid, MOE_FFN_THREADS, 0, stream>>>(
                    xBuf, xTypeCode,
                    reinterpret_cast<const uint8_t*>(wUpBuf), wUpScalePtr,
                    dnTiles, dnTileCount, sortedSlots, inter, dIn, hExp, topK, actKind, clampScale);
                const dim3 dnGrid(static_cast<unsigned int>((dIn + MOE_FFN_WARPS * 2 - 1) / (MOE_FFN_WARPS * 2)),
                                  static_cast<unsigned int>(maxDnTiles));
                moeGroupedDownAccumMxfp4VerifyKernel<<<dnGrid, MOE_FFN_THREADS, 0, stream>>>(
                    inter,
                    reinterpret_cast<const uint8_t*>(wDownBuf), wDownScalePtr,
                    wgtBuf, wgtTypeCode, dnTiles, dnTileCount, sortedSlots, outF32, dIn, hExp, topK);
            } else if (useSplitMxfp4Tc) {
                launchMoeGroupedSplitMxfp4TcPrefill_(
                    stream, xBuf, xTypeCode,
                    reinterpret_cast<const uint8_t*>(wUpBuf), wUpScalePtr,
                    reinterpret_cast<const uint8_t*>(wDownBuf), wDownScalePtr,
                    wgtBuf, wgtTypeCode, expertOffsets,
                    dnTiles, dnTileCount, maxDnTiles, sortedSlots,
                    inter, outF32, numExperts, dIn, hExp, topK, actKind, clampScale);
            } else {
                const dim3 upGrid(static_cast<unsigned int>((hExp + MOE_FFN_WARPS - 1) / MOE_FFN_WARPS),
                                  static_cast<unsigned int>(numExperts));
                moeGroupedUpActMxfp4PrefillKernel<<<upGrid, MOE_FFN_THREADS, 0, stream>>>(
                    xBuf, xTypeCode,
                    reinterpret_cast<const uint8_t*>(wUpBuf), wUpScalePtr,
                    expertOffsets, sortedSlots, inter, dIn, hExp, topK, actKind, clampScale);
                const dim3 dnGrid(static_cast<unsigned int>((dIn + MOE_FFN_WARPS - 1) / MOE_FFN_WARPS),
                                  static_cast<unsigned int>(numExperts));
                moeGroupedDownAccumMxfp4PrefillKernel<<<dnGrid, MOE_FFN_THREADS, 0, stream>>>(
                    inter,
                    reinterpret_cast<const uint8_t*>(wDownBuf), wDownScalePtr,
                    wgtBuf, wgtTypeCode, expertOffsets, sortedSlots, outF32, dIn, hExp, topK);
            }
        } else {
            BUILD_SINGLE_SELECTOR(wUp->dataType(), launchMoeIndexedFfnDensePrefill_,
                                  (stream, xBuf, xTypeCode, wUpBuf, wDownBuf, wgtBuf, wgtTypeCode,
                                   expertOffsets, sortedSlots, inter, outF32, numExperts,
                                   dIn, hExp, topK, actKind, clampScale),
                                  SD_FLOAT_TYPES);
        }

        if (outNeedsF32Temp) {
            const LongType nOut = numTokens * dIn;
            const unsigned int castBlocks = static_cast<unsigned int>((nOut + 255) / 256);
            moeCastF32ToOutKernel<<<castBlocks, 256, 0, stream>>>(outF32, outBuf, outTypeCode, nOut);
        }
    }

    DebugHelper::checkGlobalErrorCode("moeIndexedFfn failed");
    if (isMxfp4) {
        NDArray::registerSpecialUse({output}, {x, wUp, wDown, topkIdx, topkWeights, wUpScale, wDownScale});
    } else {
        NDArray::registerSpecialUse({output}, {x, wUp, wDown, topkIdx, topkWeights});
    }
}

namespace {

constexpr int MOE_FFN_EXT_CHUNK_K = 256;

SD_DEVICE SD_INLINE uint16_t moeReadU16(const uint8_t* __restrict__ p) {
    if ((reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
        return __ldg(reinterpret_cast<const uint16_t*>(p));
    }
    return static_cast<uint16_t>(__ldg(p)) | (static_cast<uint16_t>(__ldg(p + 1)) << 8);
}

SD_DEVICE SD_INLINE uint32_t moeReadU32(const uint8_t* __restrict__ p) {
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
        return __ldg(reinterpret_cast<const uint32_t*>(p));
    }
    if ((reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
        const uint16_t lo = __ldg(reinterpret_cast<const uint16_t*>(p));
        const uint16_t hi = __ldg(reinterpret_cast<const uint16_t*>(p + 2));
        return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
    return static_cast<uint32_t>(__ldg(p))
         | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
         | (static_cast<uint32_t>(__ldg(p + 2)) << 16)
         | (static_cast<uint32_t>(__ldg(p + 3)) << 24);
}

SD_DEVICE SD_INLINE float moeReadHalf(const uint8_t* __restrict__ p) {
    const uint16_t bits = moeReadU16(p);
    __half h;
    memcpy(&h, &bits, sizeof(uint16_t));
    return __half2float(h);
}

SD_DEVICE SD_INLINE float moeGgmlMxfp4HalfScale(uint8_t e) {
    const uint32_t bits = (e < 2u) ? (0x00200000u << e) : ((static_cast<uint32_t>(e) - 1u) << 23);
    return __uint_as_float(bits);
}

SD_DEVICE SD_INLINE float moeGgmlMxfp4Lut(int nib) {
    // Round 147: register-only bit-exact MXFP4 decode ({0,1,2,3,4,6,8,12} packed in 0xC8643210u).
    // Eliminates up to 16-way divergent constant-cache LDC replay across warp lanes.
    const int mag = static_cast<int>((0xC8643210u >> ((nib & 7) << 2)) & 0xFu);
    return static_cast<float>((nib & 8) ? -mag : mag);
}

SD_DEVICE SD_INLINE float moeIq4nlLut(int q) {
    // Round 158: bit-exact register-only kvalues_iq4nl decode:
    // {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}
    const uint32_t wLo = (q & 4) ? 0xF6EADDCFu : 0xBFAD9881u;
    const uint32_t wHi = (q & 4) ? 0x71594535u : 0x26190D01u;
    const uint32_t w = (q & 8) ? wHi : wLo;
    return static_cast<float>(static_cast<int8_t>((w >> ((q & 3) << 3)) & 0xFFu));
}

__device__ __noinline__ float moeDecodeGgmlElem(const uint8_t* __restrict__ blkPtr, int quantType, int inBlk) {
    kernelspec::ggml::ScalarAccess access{blkPtr};
    return static_cast<float>(kernelspec::ggml::decode(access, quantType, inBlk));
}

template <int kTileT>
SD_DEVICE SD_INLINE void moeFmaTile(const float sX[kTileT][MOE_FFN_EXT_CHUNK_K],
                                    int kIdx, int validT, float w, float acc[kTileT]) {
    #pragma unroll
    for (int ti = 0; ti < kTileT; ++ti) {
        if (kTileT == 1 || ti < validT) {
            acc[ti] = fmaf(sX[ti][kIdx], w, acc[ti]);
        }
    }
}

// Unified bank-conflict-free warp-cooperative dot product over one MOE_FFN_EXT_CHUNK_K (256) chunk.
// kQuant specializations:
//   23 = GGML MXFP4 (32 elems, 17B) — 2 blocks/step across 32 lanes, 0 bank conflicts, 16B coalesced!
//    4 = GGML Q8_0  (32 elems, 34B)
//    8 = GGML Q4_K  (256 elems, 144B)
//    9 = GGML Q5_K  (256 elems, 176B)
//   10 = GGML Q6_K  (256 elems, 210B)
//   14 = GGML IQ3_XXS (256 elems, 98B)
//   17 = GGML IQ3_S (256 elems, 110B)
//   19 = GGML IQ4_XS (256 elems, 136B)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Two-stage cp.async.cg.shared.global.L2::128B helpers for sm_80+ MoE Tensor Core prefill (llama.cpp PR #34310).
SD_DEVICE SD_INLINE void moeCpAsync16_(void* smemDst, const void* gmemSrc) {
    const uint32_t smemAddr = static_cast<uint32_t>(__cvta_generic_to_shared(smemDst));
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
                 :: "r"(smemAddr), "l"(gmemSrc) : "memory");
}

SD_DEVICE SD_INLINE void moeCpAsyncCommit_() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
SD_DEVICE SD_INLINE void moeCpAsyncWaitGroup_() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

SD_DEVICE SD_INLINE void moeCpAsyncWaitAll_() {
    asm volatile("cp.async.wait_all;\n" ::: "memory");
}

SD_DEVICE SD_INLINE int moeStageRawBytesCpAsyncNoSync_(
    uint16_t* __restrict__ dstRow, const uint8_t* __restrict__ srcBytes, int nBytes, int lane) {
    if (nBytes <= 0) return 0;
    uint8_t* dstBytes = reinterpret_cast<uint8_t*>(dstRow);
    uint4* dstU4 = reinterpret_cast<uint4*>(dstRow);
    const uintptr_t sAddr = reinterpret_cast<uintptr_t>(srcBytes);
    const uintptr_t first16 = (sAddr + 15u) & ~static_cast<uintptr_t>(15u);
    const int head = (first16 <= sAddr + static_cast<uintptr_t>(nBytes))
        ? static_cast<int>(first16 - sAddr) : nBytes;
    const int nVec16 = (nBytes - head) >> 4;
    const int tailOff = head + (nVec16 << 4);
    const int tailLen = nBytes - tailOff;
    if (lane < nVec16) {
        moeCpAsync16_(&dstU4[1 + lane], reinterpret_cast<const uint4*>(first16) + lane);
    }
    if (lane < head) {
        dstBytes[(16 - head) + lane] = __ldg(srcBytes + lane);
    }
    if (lane < tailLen) {
        dstBytes[16 + (nVec16 << 4) + lane] = __ldg(srcBytes + tailOff + lane);
    }
    return head;
}
#endif

// Round 147 / Round 161 / Round 166: Zero-OOB single-wave 128-bit LDG.128 warp staging (nBytes <= 512, zero loop!).
// Returns head offset in [0..15] so caller can batch multiple rows' LDG.128s before a single __syncwarp().
SD_DEVICE SD_INLINE int moeStageRawBytesInPlaceNoSync(
    uint16_t* __restrict__ dstRow, const uint8_t* __restrict__ srcBytes, int nBytes, int lane) {
    if (nBytes <= 0) return 0;
    uint8_t* dstBytes = reinterpret_cast<uint8_t*>(dstRow);
    uint4* dstU4 = reinterpret_cast<uint4*>(dstRow);
    const uintptr_t sAddr = reinterpret_cast<uintptr_t>(srcBytes);
    const uintptr_t first16 = (sAddr + 15u) & ~static_cast<uintptr_t>(15u);
    const int head = (first16 <= sAddr + static_cast<uintptr_t>(nBytes))
        ? static_cast<int>(first16 - sAddr) : nBytes;
    const int nVec16 = (nBytes - head) >> 4;
    const int tailOff = head + (nVec16 << 4);
    const int tailLen = nBytes - tailOff;
    if (lane < nVec16) {
        dstU4[1 + lane] = __ldg(reinterpret_cast<const uint4*>(first16) + lane);
    }
    if (lane < head) {
        dstBytes[(16 - head) + lane] = __ldg(srcBytes + lane);
    }
    if (lane < tailLen) {
        dstBytes[16 + (nVec16 << 4) + lane] = __ldg(srcBytes + tailOff + lane);
    }
    return head;
}

SD_DEVICE SD_INLINE const uint8_t* moeStageRawBytesInPlace(
    uint16_t* __restrict__ dstRow, const uint8_t* __restrict__ srcBytes, int nBytes, int lane) {
    const int head = moeStageRawBytesInPlaceNoSync(dstRow, srcBytes, nBytes, lane);
    __syncwarp();
    return reinterpret_cast<const uint8_t*>(dstRow) + (16 - head);
}

// Multi-wave (>512B) LDG.128 burst staging for 8-superblock IQ3 decode bursts (up to 880B = 55 uint4s).
SD_DEVICE SD_INLINE const uint8_t* moeStageRawBytesBurst(
    uint16_t* __restrict__ dstRow, const uint8_t* __restrict__ srcBytes, int nBytes, int lane) {
    uint8_t* dstBytes = reinterpret_cast<uint8_t*>(dstRow);
    uint4* dstU4 = reinterpret_cast<uint4*>(dstRow);
    const uintptr_t sAddr = reinterpret_cast<uintptr_t>(srcBytes);
    const uintptr_t first16 = (sAddr + 15u) & ~static_cast<uintptr_t>(15u);
    const int head = (first16 <= sAddr + static_cast<uintptr_t>(nBytes))
        ? static_cast<int>(first16 - sAddr) : nBytes;
    const int nVec16 = (nBytes - head) >> 4;
    const int tailOff = head + (nVec16 << 4);
    const int tailLen = nBytes - tailOff;
    for (int v = lane; v < nVec16; v += 32) {
        dstU4[1 + v] = __ldg(reinterpret_cast<const uint4*>(first16) + v);
    }
    if (lane < head) {
        dstBytes[(16 - head) + lane] = __ldg(srcBytes + lane);
    }
    if (lane < tailLen) {
        dstBytes[16 + (nVec16 << 4) + lane] = __ldg(srcBytes + tailOff + lane);
    }
    __syncwarp();
    return dstBytes + (16 - head);
}

SD_DEVICE SD_INLINE uint16_t moeReadSmemU16(const uint8_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
        return *reinterpret_cast<const uint16_t*>(p);
    }
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

SD_DEVICE SD_INLINE float moeReadSmemHalf(const uint8_t* p) {
    const uint16_t bits = moeReadSmemU16(p);
    __half h;
    memcpy(&h, &bits, sizeof(uint16_t));
    return __half2float(h);
}

SD_DEVICE SD_INLINE uint32_t moeReadSmemU32(const uint8_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
        return *reinterpret_cast<const uint32_t*>(p);
    }
    if ((reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
        const uint16_t lo = *reinterpret_cast<const uint16_t*>(p);
        const uint16_t hi = *reinterpret_cast<const uint16_t*>(p + 2);
        return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8)
         | (static_cast<uint32_t>(p[2]) << 16)
         | (static_cast<uint32_t>(p[3]) << 24);
}

// Round 164: 100% branchless 32-bit SMEM unaligned read via 2x aligned LDS.32 + single-cycle
// hardware __funnelshift_r (SHF.R.WRAP). Requires >= 4B tail padding past p in a 4B-aligned SMEM
// buffer (guaranteed for sW32 and sWStage). Eliminates 3-way warp divergence on 17B MXFP4 & IQ3_XXS.
SD_DEVICE SD_INLINE uint32_t moeReadSmemU32Branchless(const uint8_t* p) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const uint32_t shift = static_cast<uint32_t>(addr & 3u) << 3;
    const uint32_t* p4 = reinterpret_cast<const uint32_t*>(addr & ~static_cast<uintptr_t>(3u));
    return __funnelshift_r(p4[0], p4[1], shift);
}

//   -1 = Dense float/fp16/bf16/f64
//   -2 = Generic runtime fallback (other GGML formats or mixed gate/up quant)
template <int kQuant, int kTileT, bool kStaged = false>
SD_DEVICE SD_INLINE void moeDotExtChunkT(const float sX[kTileT][MOE_FFN_EXT_CHUNK_K], int validT,
                                         const uint8_t* __restrict__ wRow,
                                         int wTypeCode, int runtimeQuant,
                                         LongType kBase, int chunkLen, int lane,
                                         float acc[kTileT],
                                         const uint32_t* __restrict__ sIq3Grid = nullptr,
                                         uint16_t* __restrict__ sWStage = nullptr) {
    if constexpr (kQuant == -1) {
        for (int i = lane; i < chunkLen; i += 32) {
            const float w = moeLoadFloat(wRow, wTypeCode, kBase + i);
            moeFmaTile<kTileT>(sX, i, validT, w, acc);
        }
    } else if constexpr (kQuant == 23) {
        // GGML MXFP4: 17 bytes per 32 elements. Process 2 blocks (64 elems) per iteration across all 32 lanes.
        // Lanes 0..15 handle block pair+0 (j=0..15), lanes 16..31 handle block pair+1 (j=0..15).
        // Swapped lo/hi order between half-warps maps all 32 lanes to 32 distinct SMEM banks (0 bank conflicts).
        const int nBlocksChunk = chunkLen >> 5;
        const int blkInPair = lane >> 4;
        const int j = lane & 15;
        const LongType baseBlk = kBase >> 5;
        for (int blkPair = 0; blkPair < nBlocksChunk; blkPair += 2) {
            const int bLocal = blkPair + blkInPair;
            if (bLocal < nBlocksChunk) {
                const uint8_t* blk = wRow + (baseBlk + bLocal) * 17;
                const float d = moeGgmlMxfp4HalfScale(__ldg(blk));
                const uint8_t packed = __ldg(blk + 1 + j);
                const float wLo = moeGgmlMxfp4Lut(packed & 0x0F) * d;
                const float wHi = moeGgmlMxfp4Lut(packed >> 4) * d;
                const int kOff = bLocal << 5;
                const int offA = kOff + (blkInPair << 4) + j;
                const int offB = kOff + ((1 - blkInPair) << 4) + j;
                const float wA = (blkInPair == 0) ? wLo : wHi;
                const float wB = (blkInPair == 0) ? wHi : wLo;
                #pragma unroll
                for (int ti = 0; ti < kTileT; ++ti) {
                    if (kTileT == 1 || ti < validT) {
                        acc[ti] = fmaf(sX[ti][offA], wA, acc[ti]);
                        acc[ti] = fmaf(sX[ti][offB], wB, acc[ti]);
                    }
                }
            }
        }
    } else if constexpr (kQuant == 4) {
        // Round 142: 4 lanes per 32-elem Q8_0 block (all 8 blocks in one shot, 8x fewer scale decodes,
        // 128-bit float4 SMEM loads, factored scale multiply!).
        const int nBlocksChunk = chunkLen >> 5;
        const int bLocal = lane >> 2;
        const int sub = lane & 3;
        const int groupLeader = lane & ~3;
        float dVal = 0.0f;
        if (bLocal < nBlocksChunk && sub == 0) {
            dVal = moeReadHalf(wRow + ((kBase >> 5) + bLocal) * 34);
        }
        const float d = __shfl_sync(0xffffffffu, dVal, groupLeader);
        if (bLocal < nBlocksChunk) {
            const uint8_t* blk = wRow + ((kBase >> 5) + bLocal) * 34;
            const uint8_t* qPtr = blk + 2 + (sub << 3);
            const float q0 = static_cast<float>(static_cast<int8_t>(__ldg(qPtr + 0)));
            const float q1 = static_cast<float>(static_cast<int8_t>(__ldg(qPtr + 1)));
            const float q2 = static_cast<float>(static_cast<int8_t>(__ldg(qPtr + 2)));
            const float q3 = static_cast<float>(static_cast<int8_t>(__ldg(qPtr + 3)));
            const float q4 = static_cast<float>(static_cast<int8_t>(__ldg(qPtr + 4)));
            const float q5 = static_cast<float>(static_cast<int8_t>(__ldg(qPtr + 5)));
            const float q6 = static_cast<float>(static_cast<int8_t>(__ldg(qPtr + 6)));
            const float q7 = static_cast<float>(static_cast<int8_t>(__ldg(qPtr + 7)));
            const int base = (bLocal << 5) + (sub << 3);
            #pragma unroll
            for (int ti = 0; ti < kTileT; ++ti) {
                if (kTileT == 1 || ti < validT) {
                    const float4 x0 = *reinterpret_cast<const float4*>(sX[ti] + base);
                    const float4 x1 = *reinterpret_cast<const float4*>(sX[ti] + base + 4);
                    const float dot = fmaf(x0.x, q0, fmaf(x0.y, q1, fmaf(x0.z, q2, fmaf(x0.w, q3,
                                      fmaf(x1.x, q4, fmaf(x1.y, q5, fmaf(x1.z, q6, x1.w * q7)))))));
                    acc[ti] = fmaf(d, dot, acc[ti]);
                }
            }
        }
    } else if constexpr (kQuant == 8 || kQuant == 9) {
        // Round 142: 4-elem/lane vectorized Q4_K (144B/256) and Q5_K (176B/256) decode dot product:
        // 3 uint32_t scale header loads, 1 scale pair/lane (4x less math), 1 coalesced uint32_t qs load
        // (+ qh4 for Q5_K), 2x 128-bit float4 SMEM loads, factored dsc/dmn!
        constexpr int kBlockBytes = (kQuant == 8) ? 144 : 176;
        constexpr int kQsOff = (kQuant == 8) ? 16 : 48;
        const uint8_t* blk = wRow + (kBase >> 8) * kBlockBytes;
        const float d = moeReadHalf(blk);
        const float dmin = moeReadHalf(blk + 2);
        const uint32_t scW0 = moeReadU32(blk + 4);
        const uint32_t scW1 = moeReadU32(blk + 8);
        const int p = lane >> 3;
        const int g4 = lane & 7;
        const int s0 = p * 2;
        const int s1 = s0 + 1;
        const int sh0 = (s0 & 3) * 8;
        const int sh1 = (s1 & 3) * 8;
        const uint32_t ls0 = (scW0 >> sh0) & 255u;
        const uint32_t lm0 = (scW1 >> sh0) & 255u;
        const uint32_t ls1 = (scW0 >> sh1) & 255u;
        const uint32_t lm1 = (scW1 >> sh1) & 255u;
        int sc0, mn0, sc1, mn1;
        if (p < 2) {
            sc0 = static_cast<int>(ls0 & 63u); mn0 = static_cast<int>(lm0 & 63u);
            sc1 = static_cast<int>(ls1 & 63u); mn1 = static_cast<int>(lm1 & 63u);
        } else {
            const uint32_t scW2 = moeReadU32(blk + 12);
            const uint32_t pk0 = (scW2 >> sh0) & 255u;
            const uint32_t pk1 = (scW2 >> sh1) & 255u;
            sc0 = static_cast<int>((pk0 & 15u) | ((ls0 >> 6) << 4));
            mn0 = static_cast<int>((pk0 >> 4) | ((lm0 >> 6) << 4));
            sc1 = static_cast<int>((pk1 & 15u) | ((ls1 >> 6) << 4));
            mn1 = static_cast<int>((pk1 >> 4) | ((lm1 >> 6) << 4));
        }
        const float dsc0 = d * static_cast<float>(sc0);
        const float dmn0 = dmin * static_cast<float>(mn0);
        const float dsc1 = d * static_cast<float>(sc1);
        const float dmn1 = dmin * static_cast<float>(mn1);
        const uint32_t q4 = moeReadU32(blk + kQsOff + p * 32 + (g4 << 2));
        const uint32_t qh4 = (kQuant == 9) ? moeReadU32(blk + 16 + (g4 << 2)) : 0u;
        float q0f[4], q1f[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t qb = (q4 >> (k * 8)) & 255u;
            int q0i = static_cast<int>(qb & 15u);
            int q1i = static_cast<int>(qb >> 4);
            if constexpr (kQuant == 9) {
                const uint32_t qhb = (qh4 >> (k * 8)) & 255u;
                q0i |= static_cast<int>(((qhb >> s0) & 1u) << 4);
                q1i |= static_cast<int>(((qhb >> s1) & 1u) << 4);
            }
            q0f[k] = static_cast<float>(q0i);
            q1f[k] = static_cast<float>(q1i);
        }
        const int base0 = (s0 << 5) + (g4 << 2);
        const int base1 = (s1 << 5) + (g4 << 2);
        if (chunkLen >= 256) {
            #pragma unroll
            for (int ti = 0; ti < kTileT; ++ti) {
                if (kTileT == 1 || ti < validT) {
                    const float4 x0 = *reinterpret_cast<const float4*>(sX[ti] + base0);
                    const float4 x1 = *reinterpret_cast<const float4*>(sX[ti] + base1);
                    const float dot0 = fmaf(x0.x, q0f[0], fmaf(x0.y, q0f[1], fmaf(x0.z, q0f[2], x0.w * q0f[3])));
                    const float sum0 = (x0.x + x0.y) + (x0.z + x0.w);
                    const float dot1 = fmaf(x1.x, q1f[0], fmaf(x1.y, q1f[1], fmaf(x1.z, q1f[2], x1.w * q1f[3])));
                    const float sum1 = (x1.x + x1.y) + (x1.z + x1.w);
                    acc[ti] = fmaf(dsc0, dot0, fmaf(-dmn0, sum0, fmaf(dsc1, dot1, fmaf(-dmn1, sum1, acc[ti]))));
                }
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (base0 + k < chunkLen) moeFmaTile<kTileT>(sX, base0 + k, validT, fmaf(dsc0, q0f[k], -dmn0), acc);
                if (base1 + k < chunkLen) moeFmaTile<kTileT>(sX, base1 + k, validT, fmaf(dsc1, q1f[k], -dmn1), acc);
            }
        }
    } else if constexpr (kQuant == 10) {
        // Round 142: 4-elem/lane vectorized Q6_K (210B/256) decode dot product:
        // 2 uint32_t loads (ql4/qh4) + 2 scale bytes + 2x 128-bit float4 SMEM loads + factored scales!
        const uint8_t* blk = wRow + (kBase >> 8) * 210;
        const float d = moeReadHalf(blk + 208);
        const int half = lane >> 4;
        const int qPair = (lane >> 3) & 1;
        const int g4 = lane & 7;
        const int half16 = g4 >> 2;
        const int scLoIdx = 192 + half * 8 + qPair * 2 + half16;
        const int scHiIdx = scLoIdx + 4;
        const int qhShiftLo = qPair * 2;
        const int qhShiftHi = qhShiftLo + 4;
        const uint32_t ql4 = moeReadU32(blk + half * 64 + qPair * 32 + (g4 << 2));
        const uint32_t qh4 = moeReadU32(blk + 128 + half * 32 + (g4 << 2));
        const float dsLo = d * static_cast<float>(static_cast<int8_t>(__ldg(blk + scLoIdx)));
        const float dsHi = d * static_cast<float>(static_cast<int8_t>(__ldg(blk + scHiIdx)));
        float qLo[4], qHi[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t qlb = (ql4 >> (k * 8)) & 255u;
            const uint32_t qhb = (qh4 >> (k * 8)) & 255u;
            qLo[k] = static_cast<float>(static_cast<int>((qlb & 15u) | (((qhb >> qhShiftLo) & 3u) << 4)) - 32);
            qHi[k] = static_cast<float>(static_cast<int>((qlb >> 4) | (((qhb >> qhShiftHi) & 3u) << 4)) - 32);
        }
        const int baseLo = half * 128 + qPair * 32 + (g4 << 2);
        const int baseHi = baseLo + 64;
        if (chunkLen >= 256) {
            #pragma unroll
            for (int ti = 0; ti < kTileT; ++ti) {
                if (kTileT == 1 || ti < validT) {
                    const float4 xLo = *reinterpret_cast<const float4*>(sX[ti] + baseLo);
                    const float4 xHi = *reinterpret_cast<const float4*>(sX[ti] + baseHi);
                    const float dLo = fmaf(xLo.x, qLo[0], fmaf(xLo.y, qLo[1], fmaf(xLo.z, qLo[2], xLo.w * qLo[3])));
                    const float dHi = fmaf(xHi.x, qHi[0], fmaf(xHi.y, qHi[1], fmaf(xHi.z, qHi[2], xHi.w * qHi[3])));
                    acc[ti] = fmaf(dsLo, dLo, fmaf(dsHi, dHi, acc[ti]));
                }
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (baseLo + k < chunkLen) moeFmaTile<kTileT>(sX, baseLo + k, validT, dsLo * qLo[k], acc);
                if (baseHi + k < chunkLen) moeFmaTile<kTileT>(sX, baseHi + k, validT, dsHi * qHi[k], acc);
            }
        }
    } else if constexpr (kQuant == 19) {
        // Round 158: 4-elem/lane vectorized GGML IQ4_XS (136B/256) decode dot product:
        // 4 lanes per 32-elem group (g = lane >> 2, sub4 = lane & 3), 1 coalesced 128B-line uint32_t qs load,
        // 1 scale decode per lane (8x fewer), register-only moeIq4nlLut (0 LDC replay), 2x 128-bit float4 SMEM loads!
        const uint8_t* blk = wRow + (kBase >> 8) * 136;
        const float d0 = moeReadHalf(blk);
        const uint16_t scalesH = moeReadU16(blk + 2);
        const uint32_t scalesL = moeReadU32(blk + 4);
        const int g = lane >> 2;
        const int sub4 = lane & 3;
        const int sc = static_cast<int>(((scalesL >> (g * 4)) & 15u) | (((scalesH >> (2 * g)) & 3u) << 4));
        const float dg = d0 * static_cast<float>(sc - 32);
        const uint32_t q4 = moeReadU32(blk + 8 + (lane << 2));
        float wLo[4], wHi[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t qb = (q4 >> (k * 8)) & 255u;
            wLo[k] = moeIq4nlLut(static_cast<int>(qb & 15u));
            wHi[k] = moeIq4nlLut(static_cast<int>(qb >> 4));
        }
        const int baseLo = (g << 5) + (sub4 << 2);
        const int baseHi = baseLo + 16;
        if (chunkLen >= 256) {
            #pragma unroll
            for (int ti = 0; ti < kTileT; ++ti) {
                if (kTileT == 1 || ti < validT) {
                    const float4 xLo = *reinterpret_cast<const float4*>(sX[ti] + baseLo);
                    const float4 xHi = *reinterpret_cast<const float4*>(sX[ti] + baseHi);
                    const float dLo = fmaf(xLo.x, wLo[0], fmaf(xLo.y, wLo[1], fmaf(xLo.z, wLo[2], xLo.w * wLo[3])));
                    const float dHi = fmaf(xHi.x, wHi[0], fmaf(xHi.y, wHi[1], fmaf(xHi.z, wHi[2], xHi.w * wHi[3])));
                    acc[ti] = fmaf(dg, dLo + dHi, acc[ti]);
                }
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (baseLo + k < chunkLen) moeFmaTile<kTileT>(sX, baseLo + k, validT, dg * wLo[k], acc);
                if (baseHi + k < chunkLen) moeFmaTile<kTileT>(sX, baseHi + k, validT, dg * wHi[k], acc);
            }
        }
    } else if constexpr (kQuant == 17) {
        // Round 161: Compile-time kStaged LDG.128 warp-SMEM staging (110B IQ3_S block -> 1 wave of LDG.128)
        // + 2 KB SMEM-cached iq3s_grid (eliminates 32-way constant-cache serialization on random idx9).
        const uint8_t* gBlk = wRow + (kBase >> 8) * 110;
        const uint8_t* blk = kStaged ? moeStageRawBytesInPlace(sWStage, gBlk, 110, lane) : gBlk;
        const float d0 = kStaged ? moeReadSmemHalf(blk) : moeReadHalf(blk);
        for (int pass = 0; pass < 2; ++pass) {
            const int entry = lane + pass * 32;
            const int elemBase = entry << 2;
            if (elemBase < chunkLen) {
                const int g = entry >> 3;
                const int q4 = entry & 7;
                const int l = q4 >> 1;
                const int baseComp = (q4 & 1) << 2;
                const uint8_t scByte = kStaged ? blk[106 + (g >> 1)] : __ldg(blk + 106 + (g >> 1));
                const int sc = (scByte >> (4 * (g & 1))) & 15;
                const float dg = d0 * static_cast<float>(1 + 2 * sc);
                const uint8_t qh = kStaged ? blk[66 + g] : __ldg(blk + 66 + g);
                const uint8_t qLow = kStaged ? blk[2 + entry] : __ldg(blk + 2 + entry);
                const int idx9 = static_cast<int>(qLow) | (((qh >> q4) & 1) << 8);
                const uint8_t sg = kStaged ? blk[74 + g * 4 + l] : __ldg(blk + 74 + g * 4 + l);
                const uint32_t gWord = kStaged
                    ? sIq3Grid[idx9]
                    : static_cast<uint32_t>(kernelspec::ggml::device_tables::iq3s_grid[idx9]);
                const float w0 = static_cast<float>(gWord & 255u) * (((sg >> (baseComp + 0)) & 1) ? -1.0f : 1.0f);
                const float w1 = static_cast<float>((gWord >> 8) & 255u) * (((sg >> (baseComp + 1)) & 1) ? -1.0f : 1.0f);
                const float w2 = static_cast<float>((gWord >> 16) & 255u) * (((sg >> (baseComp + 2)) & 1) ? -1.0f : 1.0f);
                const float w3 = static_cast<float>((gWord >> 24) & 255u) * (((sg >> (baseComp + 3)) & 1) ? -1.0f : 1.0f);
                if (elemBase + 4 <= chunkLen) {
                    #pragma unroll
                    for (int ti = 0; ti < kTileT; ++ti) {
                        if (kTileT == 1 || ti < validT) {
                            const float4 xv = *reinterpret_cast<const float4*>(sX[ti] + elemBase);
                            const float dot = fmaf(xv.x, w0, fmaf(xv.y, w1, fmaf(xv.z, w2, xv.w * w3)));
                            acc[ti] = fmaf(dg, dot, acc[ti]);
                        }
                    }
                } else {
                    if (elemBase + 0 < chunkLen) moeFmaTile<kTileT>(sX, elemBase + 0, validT, dg * w0, acc);
                    if (elemBase + 1 < chunkLen) moeFmaTile<kTileT>(sX, elemBase + 1, validT, dg * w1, acc);
                    if (elemBase + 2 < chunkLen) moeFmaTile<kTileT>(sX, elemBase + 2, validT, dg * w2, acc);
                    if (elemBase + 3 < chunkLen) moeFmaTile<kTileT>(sX, elemBase + 3, validT, dg * w3, acc);
                }
            }
        }
        if constexpr (kStaged) __syncwarp();
    } else if constexpr (kQuant == 14) {
        // Round 161: Compile-time kStaged LDG.128 warp-SMEM staging (98B IQ3_XXS block -> 1 wave of LDG.128,
        // eliminating 4x byte loads per aux word) + 1 KB SMEM-cached iq3xxs_grid (zero constant-cache serialization).
        const uint8_t* gBlk = wRow + (kBase >> 8) * 98;
        const uint8_t* blk = kStaged ? moeStageRawBytesInPlace(sWStage, gBlk, 98, lane) : gBlk;
        const float d0 = kStaged ? moeReadSmemHalf(blk) : moeReadHalf(blk);
        for (int pass = 0; pass < 2; ++pass) {
            const int entry = lane + pass * 32;
            const int elemBase = entry << 2;
            if (elemBase < chunkLen) {
                const int g = entry >> 3;
                const int q4 = entry & 7;
                const int l = q4 >> 1;
                const int baseComp = (q4 & 1) << 2;
                const uint32_t aux = kStaged ? moeReadSmemU32(blk + 66 + g * 4) : moeReadU32(blk + 66 + g * 4);
                const int sc = static_cast<int>((aux >> 28) & 15u);
                const float dg = (d0 * (static_cast<float>(sc) + 0.5f)) * 0.5f;
                const int idx8 = static_cast<int>(kStaged ? blk[2 + entry] : __ldg(blk + 2 + entry));
                const uint32_t signs7 = (aux >> (7 * l)) & 127u;
                const uint32_t signs = signs7 | ((static_cast<uint32_t>(__popc(signs7)) & 1u) << 7);
                const uint32_t gWord = kStaged
                    ? sIq3Grid[idx8]
                    : static_cast<uint32_t>(kernelspec::ggml::device_tables::iq3xxs_grid[idx8]);
                const float w0 = static_cast<float>(gWord & 255u) * (((signs >> (baseComp + 0)) & 1u) ? -1.0f : 1.0f);
                const float w1 = static_cast<float>((gWord >> 8) & 255u) * (((signs >> (baseComp + 1)) & 1u) ? -1.0f : 1.0f);
                const float w2 = static_cast<float>((gWord >> 16) & 255u) * (((signs >> (baseComp + 2)) & 1u) ? -1.0f : 1.0f);
                const float w3 = static_cast<float>((gWord >> 24) & 255u) * (((signs >> (baseComp + 3)) & 1u) ? -1.0f : 1.0f);
                if (elemBase + 4 <= chunkLen) {
                    #pragma unroll
                    for (int ti = 0; ti < kTileT; ++ti) {
                        if (kTileT == 1 || ti < validT) {
                            const float4 xv = *reinterpret_cast<const float4*>(sX[ti] + elemBase);
                            const float dot = fmaf(xv.x, w0, fmaf(xv.y, w1, fmaf(xv.z, w2, xv.w * w3)));
                            acc[ti] = fmaf(dg, dot, acc[ti]);
                        }
                    }
                } else {
                    if (elemBase + 0 < chunkLen) moeFmaTile<kTileT>(sX, elemBase + 0, validT, dg * w0, acc);
                    if (elemBase + 1 < chunkLen) moeFmaTile<kTileT>(sX, elemBase + 1, validT, dg * w1, acc);
                    if (elemBase + 2 < chunkLen) moeFmaTile<kTileT>(sX, elemBase + 2, validT, dg * w2, acc);
                    if (elemBase + 3 < chunkLen) moeFmaTile<kTileT>(sX, elemBase + 3, validT, dg * w3, acc);
                }
            }
        }
        if constexpr (kStaged) __syncwarp();
    } else {
        // Generic runtime fallback (uncommon GGML types or mixed gate/up quant)
        if (runtimeQuant < 0) {
            for (int i = lane; i < chunkLen; i += 32) {
                moeFmaTile<kTileT>(sX, i, validT, moeLoadFloat(wRow, wTypeCode, kBase + i), acc);
            }
        } else if (runtimeQuant == 23) {
            moeDotExtChunkT<23, kTileT>(sX, validT, wRow, wTypeCode, 23, kBase, chunkLen, lane, acc);
        } else {
            const int epb = kernelspec::ggml::blockElements(runtimeQuant);
            const int bpb = kernelspec::ggml::blockBytes(runtimeQuant);
            const int shift = (epb == 32) ? 5 : 8;
            const int mask = epb - 1;
            for (int i = lane; i < chunkLen; i += 32) {
                const LongType kIdx = kBase + i;
                const LongType blk = kIdx >> shift;
                const int inBlk = static_cast<int>(kIdx & mask);
                const float w = moeDecodeGgmlElem(wRow + blk * bpb, runtimeQuant, inBlk);
                moeFmaTile<kTileT>(sX, i, validT, w, acc);
            }
        }
    }
}

// Coalesced-SMEM, bank-conflict-free MXFP4 dot product over up to 1024 elements (32 blocks = 544B).
// Round 162: Upgraded from 5-wave LDG.32 + 16x LDS.U8 to strictly-in-bounds 128-bit LDG.128 (uint4)
// warp staging (1 wave for dIn=768 / 1-2 waves for 1024) + 4x 32-bit packed SMEM word reads.
SD_DEVICE SD_INLINE void moeDotMxfp4Chunk1024(
    const float* __restrict__ sPad,
    uint32_t* __restrict__ sW32Warp,
    const uint8_t* __restrict__ wRow,
    LongType kBase, int chunkLen, int lane, float& acc) {
    const int nBlocksChunk = chunkLen >> 5;
    if (nBlocksChunk <= 0) return;
    const uint8_t* rowPtr = wRow + (kBase >> 5) * 17;
    const int nBytes = nBlocksChunk * 17;
    uint8_t* dstBytes = reinterpret_cast<uint8_t*>(sW32Warp);
    uint4* dstU4 = reinterpret_cast<uint4*>(sW32Warp);
    const uintptr_t sAddr = reinterpret_cast<uintptr_t>(rowPtr);
    const uintptr_t first16 = (sAddr + 15u) & ~static_cast<uintptr_t>(15u);
    const int head = (first16 <= sAddr + static_cast<uintptr_t>(nBytes))
        ? static_cast<int>(first16 - sAddr) : nBytes;
    const int nVec16 = (nBytes - head) >> 4;
    const int tailOff = head + (nVec16 << 4);
    const int tailLen = nBytes - tailOff;
    for (int v = lane; v < nVec16; v += 32) {
        dstU4[1 + v] = __ldg(reinterpret_cast<const uint4*>(first16) + v);
    }
    if (lane < head) {
        dstBytes[(16 - head) + lane] = __ldg(rowPtr + lane);
    }
    if (lane < tailLen) {
        dstBytes[16 + (nVec16 << 4) + lane] = __ldg(rowPtr + tailOff + lane);
    }
    __syncwarp();

    if (lane < nBlocksChunk) {
        const uint8_t* blk = dstBytes + (16 - head) + lane * 17;
        const float d = moeGgmlMxfp4HalfScale(blk[0]);
        const float* xBlk = sPad + lane * 36;
        const uintptr_t wAddr = reinterpret_cast<uintptr_t>(blk + 1);
        const uint32_t shift = static_cast<uint32_t>(wAddr & 3u) << 3;
        const uint32_t* wp = reinterpret_cast<const uint32_t*>(wAddr & ~static_cast<uintptr_t>(3u));
        uint32_t wPrev = wp[0];
        float bs = 0.0f;
        #pragma unroll 1
        for (int j4 = 0; j4 < 4; ++j4) {
            const uint32_t wNext = wp[j4 + 1];
            const uint32_t p4 = __funnelshift_r(wPrev, wNext, shift);
            wPrev = wNext;
            const int jBase = j4 << 2;
            const float4 xLo = *reinterpret_cast<const float4*>(xBlk + jBase);
            const float4 xHi = *reinterpret_cast<const float4*>(xBlk + 16 + jBase);
            bs = fmaf(xLo.x, moeGgmlMxfp4Lut(p4 & 0x0Fu), bs);
            bs = fmaf(xHi.x, moeGgmlMxfp4Lut((p4 >> 4) & 0x0Fu), bs);
            bs = fmaf(xLo.y, moeGgmlMxfp4Lut((p4 >> 8) & 0x0Fu), bs);
            bs = fmaf(xHi.y, moeGgmlMxfp4Lut((p4 >> 12) & 0x0Fu), bs);
            bs = fmaf(xLo.z, moeGgmlMxfp4Lut((p4 >> 16) & 0x0Fu), bs);
            bs = fmaf(xHi.z, moeGgmlMxfp4Lut((p4 >> 20) & 0x0Fu), bs);
            bs = fmaf(xLo.w, moeGgmlMxfp4Lut((p4 >> 24) & 0x0Fu), bs);
            bs = fmaf(xHi.w, moeGgmlMxfp4Lut(p4 >> 28), bs);
        }
        acc = fmaf(bs, d, acc);
    }
    __syncwarp();
}

// Round 163b + Round 164 + Round 165: Unified 1..8-superblock contiguous LDG.128 burst for IQ3_S (up to 880B = 55 uint4s)
// and IQ3_XXS (up to 784B = 49 uint4s). Streams activations directly via coalesced L1-cached float4 __ldg (eliminates
// 8 KB sInter SMEM + 20 __syncthreads() barriers, unlocking full 8 CTAs/SM + 80 KB L1 cache on sm_121), with
// branchless __funnelshift_r aux read, hoisted sign shift s4, and unrolled 2-pass overlap.
template <int kQuant>
SD_DEVICE SD_INLINE void moeDotIq3BurstChunk(
    const float* __restrict__ xInterBase,
    const uint32_t* __restrict__ sIq3Grid,
    uint16_t* __restrict__ sWStage,
    const uint8_t* __restrict__ wRow,
    int sbBase, int nBlk, int lane, float& acc) {
    if (nBlk <= 0) return;
    constexpr int kBpb = (kQuant == 17) ? 110 : 98;
    const uint8_t* gPtr = wRow + static_cast<LongType>(sbBase) * kBpb;
    const uint8_t* stagedBase = moeStageRawBytesBurst(sWStage, gPtr, nBlk * kBpb, lane);
    #pragma unroll 1
    for (int b = 0; b < nBlk; ++b) {
        const uint8_t* blk = stagedBase + b * kBpb;
        const float* xSb = xInterBase + b * MOE_FFN_EXT_CHUNK_K;
        const float d0 = moeReadSmemHalf(blk);
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int entry = lane + pass * 32;
            const int elemBase = entry << 2;
            const int g = entry >> 3;
            const int q4 = entry & 7;
            const int l = q4 >> 1;
            const int baseComp = (q4 & 1) << 2;
            float dg;
            uint32_t gWord;
            uint32_t sg;
            if constexpr (kQuant == 17) {
                const uint8_t scByte = blk[106 + (g >> 1)];
                const int sc = (scByte >> (4 * (g & 1))) & 15;
                dg = d0 * static_cast<float>(1 + 2 * sc);
                const uint8_t qh = blk[66 + g];
                const uint8_t qLow = blk[2 + entry];
                const int idx9 = static_cast<int>(qLow) | (((qh >> q4) & 1) << 8);
                sg = blk[74 + g * 4 + l];
                gWord = sIq3Grid[idx9];
            } else {
                const uint32_t aux = moeReadSmemU32Branchless(blk + 66 + g * 4);
                const int sc = static_cast<int>((aux >> 28) & 15u);
                dg = (d0 * (static_cast<float>(sc) + 0.5f)) * 0.5f;
                const int idx8 = static_cast<int>(blk[2 + entry]);
                const uint32_t signs7 = (aux >> (7 * l)) & 127u;
                sg = signs7 | ((static_cast<uint32_t>(__popc(signs7)) & 1u) << 7);
                gWord = sIq3Grid[idx8];
            }
            const float f0 = static_cast<float>(gWord & 255u);
            const float f1 = static_cast<float>((gWord >> 8) & 255u);
            const float f2 = static_cast<float>((gWord >> 16) & 255u);
            const float f3 = static_cast<float>(gWord >> 24);
            const uint32_t s4 = sg >> baseComp;
            const float w0 = (s4 & 1u) ? -f0 : f0;
            const float w1 = (s4 & 2u) ? -f1 : f1;
            const float w2 = (s4 & 4u) ? -f2 : f2;
            const float w3 = (s4 & 8u) ? -f3 : f3;
            // inter is 256B-aligned device scratch and hExp % 256 == 0 for IQ3 => guaranteed 16B-aligned float4.
            const float4 xv = __ldg(reinterpret_cast<const float4*>(xSb + elemBase));
            const float dot = fmaf(xv.x, w0, fmaf(xv.y, w1, fmaf(xv.z, w2, xv.w * w3)));
            acc = fmaf(dg, dot, acc);
        }
    }
    __syncwarp();
}

// Round 163b + Round 164: Specialized MXFP4 non-SwiGLU Up decode kernel for narrow dIn <= 768 (e.g. NemoChonk
// dIn=768, hExp=4096): 32 rows/CTA (2x 4-row sub-warp groups, 8 lanes/row => 100% 32/32 active lanes),
// 8x fewer sPad loads/barriers (10,240->1,280), 102-uint4 contiguous LDG.128 burst, stride-36 16B-aligned sPad
// with float4 LDS.128 (0 bank conflicts across 8-lane sub-warps + 4-way multicast), and 100% branchless
// 5-word aligned LDS.32 + __funnelshift_r weight unpack (zero 3-way warp divergence).
SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, 6) void moeIndexedUpMxfp4Pack4Kernel(
    const void* __restrict__ xBuf, int xTypeCode,
    const uint8_t* __restrict__ wUp, LongType upRowBytes,
    const void* __restrict__ topkIdx, bool idxIsInt64,
    float* __restrict__ inter,
    LongType numExperts, LongType dIn, LongType hExp, int topK,
    int actKind, float clampScale) {
    __shared__ __align__(16) float sPad[24 * 36];         // 3,456 B (16B-aligned float4 LDS.128, 0 bank conflicts for 8-lane sub-warp)
    __shared__ __align__(16) uint32_t sW32[MOE_FFN_WARPS][424]; // 6,784 B (4 * 408B = 1,632B + 64B pad)

    const int warpId = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const LongType slot = static_cast<LongType>(blockIdx.y);
    const LongType ctaRowBase = static_cast<LongType>(blockIdx.x) * (MOE_FFN_WARPS * 8);
    const LongType e = moeLoadIndex(topkIdx, idxIsInt64, slot);

    if (e < 0 || e >= numExperts) {
        if (threadIdx.x < MOE_FFN_WARPS * 8) {
            const LongType h = ctaRowBase + threadIdx.x;
            if (h < hExp) inter[slot * hExp + h] = 0.0f;
        }
        return;
    }

    {
        const LongType tok = slot / topK;
        const int dInInt = static_cast<int>(dIn);
        for (int i = threadIdx.x; i < dInInt; i += MOE_FFN_THREADS) {
            sPad[(i >> 5) * 36 + (i & 31)] = moeLoadFloat(xBuf, xTypeCode, tok * dIn + i);
        }
    }
    __syncthreads();

    const int nBlocks = static_cast<int>(dIn) >> 5;
    const int rowBytesInt = static_cast<int>(upRowBytes);
    const int subWarp = lane >> 3;  // 0..3: 4 rows concurrently per warp
    const int subLane = lane & 7;   // 0..7: 8 lanes/row (3 blocks/lane for dIn=768)

    #pragma unroll 1
    for (int g = 0; g < 2; ++g) {
        const LongType hGroup = ctaRowBase + warpId * 8 + g * 4;
        if (hGroup >= hExp) break;
        const int validRows = static_cast<int>((hExp - hGroup < 4) ? (hExp - hGroup) : 4);
        const uint8_t* stagedBase;
        {
            const uint8_t* groupPtr = wUp + (e * hExp + hGroup) * upRowBytes;
            const int nBytes = validRows * rowBytesInt;
            uint8_t* dstBytes = reinterpret_cast<uint8_t*>(sW32[warpId]);
            uint4* dstU4 = reinterpret_cast<uint4*>(sW32[warpId]);
            const uintptr_t sAddr = reinterpret_cast<uintptr_t>(groupPtr);
            const uintptr_t first16 = (sAddr + 15u) & ~static_cast<uintptr_t>(15u);
            const int head = (first16 <= sAddr + static_cast<uintptr_t>(nBytes))
                ? static_cast<int>(first16 - sAddr) : nBytes;
            const int nVec16 = (nBytes - head) >> 4;
            const int tailOff = head + (nVec16 << 4);
            const int tailLen = nBytes - tailOff;
            for (int v = lane; v < nVec16; v += 32) {
                dstU4[1 + v] = __ldg(reinterpret_cast<const uint4*>(first16) + v);
            }
            if (lane < head) {
                dstBytes[(16 - head) + lane] = __ldg(groupPtr + lane);
            }
            if (lane < tailLen) {
                dstBytes[16 + (nVec16 << 4) + lane] = __ldg(groupPtr + tailOff + lane);
            }
            stagedBase = dstBytes + (16 - head);
        }
        __syncwarp();

        float acc = 0.0f;
        if (subWarp < validRows) {
            const uint8_t* rowBase = stagedBase + subWarp * rowBytesInt;
            #pragma unroll 1
            for (int b = subLane; b < nBlocks; b += 8) {
                const uint8_t* blk = rowBase + b * 17;
                const float d = moeGgmlMxfp4HalfScale(blk[0]);
                const float* xBlk = sPad + b * 36;
                const uintptr_t qAddr = reinterpret_cast<uintptr_t>(blk + 1);
                const uint32_t qShift = static_cast<uint32_t>(qAddr & 3u) << 3;
                const uint32_t* qW = reinterpret_cast<const uint32_t*>(qAddr & ~static_cast<uintptr_t>(3u));
                uint32_t prevW = qW[0];
                float bs = 0.0f;
                #pragma unroll 1
                for (int j4 = 0; j4 < 4; ++j4) {
                    const int jBase = j4 << 2;
                    const uint32_t nextW = qW[j4 + 1];
                    const uint32_t p4 = __funnelshift_r(prevW, nextW, qShift);
                    prevW = nextW;
                    const float4 xLo = *reinterpret_cast<const float4*>(xBlk + jBase);
                    const float4 xHi = *reinterpret_cast<const float4*>(xBlk + jBase + 16);
                    bs = fmaf(xLo.x, moeGgmlMxfp4Lut(p4 & 0x0Fu), bs);
                    bs = fmaf(xHi.x, moeGgmlMxfp4Lut((p4 >> 4) & 0x0Fu), bs);
                    bs = fmaf(xLo.y, moeGgmlMxfp4Lut((p4 >> 8) & 0x0Fu), bs);
                    bs = fmaf(xHi.y, moeGgmlMxfp4Lut((p4 >> 12) & 0x0Fu), bs);
                    bs = fmaf(xLo.z, moeGgmlMxfp4Lut((p4 >> 16) & 0x0Fu), bs);
                    bs = fmaf(xHi.z, moeGgmlMxfp4Lut((p4 >> 20) & 0x0Fu), bs);
                    bs = fmaf(xLo.w, moeGgmlMxfp4Lut((p4 >> 24) & 0x0Fu), bs);
                    bs = fmaf(xHi.w, moeGgmlMxfp4Lut(p4 >> 28), bs);
                }
                acc = fmaf(bs, d, acc);
            }
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 4);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        if (subLane == 0 && subWarp < validRows) {
            inter[slot * hExp + hGroup + subWarp] = moeApplyAct(acc, actKind, clampScale);
        }
        __syncwarp();
    }
}

template <int kQuant, bool kIsSwiGlu>
SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, (kQuant == 23) ? 8 : 4) void moeIndexedUpExtDecodeKernelT(
    const void* __restrict__ xBuf, int xTypeCode,
    const uint8_t* __restrict__ wGate, int gateTypeCode, int gateQuant, LongType gateRowBytes,
    const uint8_t* __restrict__ wUp, int upTypeCode, int upQuant, LongType upRowBytes,
    const void* __restrict__ topkIdx, bool idxIsInt64,
    float* __restrict__ inter,
    LongType numExperts, LongType dIn, LongType hExp, int topK,
    int actKind, float clampScale, bool fusedGateUp) {
    constexpr int kDecChunks = (kQuant == 23) ? 1 : 8; // 8 * 256 = 2048 floats (8 KB SMEM)
    constexpr int kIq3GridWords = (kQuant == 17) ? 512 : ((kQuant == 14) ? 256 : 1);
    constexpr bool kUseIq3Smem = (kQuant == 17 || kQuant == 14);
    __shared__ __align__(16) float sX[kDecChunks][(kQuant == 23) ? 1 : MOE_FFN_EXT_CHUNK_K];
    __shared__ __align__(16) float sPad[(kQuant == 23) ? (32 * 36) : 1];
    __shared__ __align__(16) uint32_t sW32[MOE_FFN_WARPS][(kQuant == 23) ? 148 : 1];
    __shared__ uint32_t sIq3Grid[kIq3GridWords];
    __shared__ __align__(16) uint16_t sWStage[MOE_FFN_WARPS][kUseIq3Smem ? 72 : 1];

    if constexpr (kQuant == 17) {
        for (int i = threadIdx.x; i < 512; i += MOE_FFN_THREADS) {
            sIq3Grid[i] = static_cast<uint32_t>(kernelspec::ggml::device_tables::iq3s_grid[i]);
        }
    } else if constexpr (kQuant == 14) {
        for (int i = threadIdx.x; i < 256; i += MOE_FFN_THREADS) {
            sIq3Grid[i] = static_cast<uint32_t>(kernelspec::ggml::device_tables::iq3xxs_grid[i]);
        }
    }

    const int warpId = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const LongType slot = static_cast<LongType>(blockIdx.y);
    const LongType tok = slot / topK;
    const LongType h = static_cast<LongType>(blockIdx.x) * MOE_FFN_WARPS + warpId;
    const LongType e = moeLoadIndex(topkIdx, idxIsInt64, slot);

    if (e < 0 || e >= numExperts) {
        if (lane == 0 && h < hExp) inter[slot * hExp + h] = 0.0f;
        return;
    }

    const uint8_t* wUpRow = nullptr;
    const uint8_t* wGateRow = nullptr;
    if (h < hExp) {
        if (fusedGateUp) {
            wGateRow = wUp + (e * (2 * hExp) + h) * upRowBytes;
            wUpRow = wUp + (e * (2 * hExp) + hExp + h) * upRowBytes;
        } else {
            wUpRow = wUp + (e * hExp + h) * upRowBytes;
            if constexpr (kIsSwiGlu) wGateRow = wGate + (e * hExp + h) * gateRowBytes;
        }
    }

    float upAcc[1] = {0.0f};
    float gateAcc[1] = {0.0f};
    if constexpr (kQuant == 23) {
        constexpr int kChunk = 1024;
        for (LongType kBase = 0; kBase < dIn; kBase += kChunk) {
            const int chunkLen = static_cast<int>((dIn - kBase < kChunk) ? (dIn - kBase) : kChunk);
            for (int i = threadIdx.x; i < chunkLen; i += MOE_FFN_THREADS) {
                sPad[(i >> 5) * 36 + (i & 31)] = moeLoadFloat(xBuf, xTypeCode, tok * dIn + kBase + i);
            }
            __syncthreads();

            if (h < hExp) {
                moeDotMxfp4Chunk1024(sPad, sW32[warpId], wUpRow, kBase, chunkLen, lane, upAcc[0]);
                if constexpr (kIsSwiGlu) {
                    moeDotMxfp4Chunk1024(sPad, sW32[warpId], wGateRow, kBase, chunkLen, lane, gateAcc[0]);
                }
            }
            if (kBase + kChunk < dIn) {
                __syncthreads();
            }
        }
    } else {
        // Round 158: stage up to 8 super-blocks (2048 elems, 8 KB) per barrier so Qwen4 dIn=2048
        // executes with 1 __syncthreads() instead of 16, unlocking continuous warp DRAM streaming.
        constexpr LongType kBigChunk = static_cast<LongType>(kDecChunks) * MOE_FFN_EXT_CHUNK_K;
        float* sXFlat = &sX[0][0];
        for (LongType kBase = 0; kBase < dIn; kBase += kBigChunk) {
            const int bigLen = static_cast<int>((dIn - kBase < kBigChunk) ? (dIn - kBase) : kBigChunk);
            for (int i = threadIdx.x; i < bigLen; i += MOE_FFN_THREADS) {
                sXFlat[i] = moeLoadFloat(xBuf, xTypeCode, tok * dIn + kBase + i);
            }
            __syncthreads();

            if (h < hExp) {
                for (int sbOff = 0, sb = 0; sbOff < bigLen; sbOff += MOE_FFN_EXT_CHUNK_K, ++sb) {
                    const int chunkLen = (bigLen - sbOff < MOE_FFN_EXT_CHUNK_K) ? (bigLen - sbOff) : MOE_FFN_EXT_CHUNK_K;
                    moeDotExtChunkT<kQuant, 1, kUseIq3Smem>(&sX[sb], 1, wUpRow, upTypeCode, upQuant, kBase + sbOff, chunkLen, lane, upAcc,
                                                            sIq3Grid, sWStage[warpId]);
                    if constexpr (kIsSwiGlu) {
                        moeDotExtChunkT<kQuant, 1, kUseIq3Smem>(&sX[sb], 1, wGateRow, fusedGateUp ? upTypeCode : gateTypeCode,
                                                                fusedGateUp ? upQuant : gateQuant, kBase + sbOff, chunkLen, lane, gateAcc,
                                                                sIq3Grid, sWStage[warpId]);
                    }
                }
            }
            if (kBase + kBigChunk < dIn) {
                __syncthreads();
            }
        }
    }

    if (h < hExp) {
        const float uv = moeWarpReduceSum(upAcc[0]);
        if constexpr (kIsSwiGlu) {
            const float gv = moeWarpReduceSum(gateAcc[0]);
            if (lane == 0) {
                inter[slot * hExp + h] = (gv / (1.0f + expf(-gv))) * uv;
            }
        } else if (lane == 0) {
            inter[slot * hExp + h] = moeApplyAct(uv, actKind, clampScale);
        }
    }
}

template <int kQuant, int kWarpsPerRow = 1>
SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, (kQuant == 23 || kQuant == 17 || kQuant == 14) ? 8 : 4) void moeIndexedDownExtDecodeKernelT(
    const float* __restrict__ inter,
    const uint8_t* __restrict__ wDown, int downTypeCode, int downQuant, LongType downRowBytes,
    const void* __restrict__ topkIdx, bool idxIsInt64,
    const void* __restrict__ topkWeights, int wgtTypeCode,
    void* __restrict__ outBuf, int outTypeCode,
    LongType numExperts, LongType dIn, LongType hExp, int topK) {
    static_assert(kWarpsPerRow == 1 || kWarpsPerRow == 2, "kWarpsPerRow must be 1 or 2");
    constexpr int kRowsPerCta = MOE_FFN_WARPS / kWarpsPerRow;
    constexpr bool kUseIq3Smem = (kQuant == 17 || kQuant == 14);
    constexpr int kDecChunks = (kQuant == 23 || kUseIq3Smem) ? 1 : 8; // 8 * 256 = 2048 floats for non-MXFP4/IQ3
    constexpr int kMxfp4Blocks = (kQuant == 23) ? (32 * kWarpsPerRow) : 1; // 32 (1024) or 64 (2048) blocks
    constexpr int kIq3GridWords = (kQuant == 17) ? 512 : ((kQuant == 14) ? 256 : 1);
    __shared__ __align__(16) float sInter[kDecChunks][(kQuant == 23 || kUseIq3Smem) ? 1 : MOE_FFN_EXT_CHUNK_K];
    __shared__ __align__(16) float sPad[(kQuant == 23) ? (kMxfp4Blocks * 36) : 1];
    __shared__ __align__(16) uint32_t sW32[MOE_FFN_WARPS][(kQuant == 23) ? 148 : 1];
    __shared__ uint32_t sIq3Grid[kIq3GridWords];
    __shared__ __align__(16) uint16_t sWStage[MOE_FFN_WARPS][kUseIq3Smem ? 464 : 1]; // up to 8 superblocks (880B) + 32B align
    __shared__ float sPairAcc[kRowsPerCta][kWarpsPerRow];

    if constexpr (kQuant == 17) {
        for (int i = threadIdx.x; i < 512; i += MOE_FFN_THREADS) {
            sIq3Grid[i] = static_cast<uint32_t>(kernelspec::ggml::device_tables::iq3s_grid[i]);
        }
        __syncthreads();
    } else if constexpr (kQuant == 14) {
        for (int i = threadIdx.x; i < 256; i += MOE_FFN_THREADS) {
            sIq3Grid[i] = static_cast<uint32_t>(kernelspec::ggml::device_tables::iq3xxs_grid[i]);
        }
        __syncthreads();
    }

    const int warpId = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rowInCta = (kWarpsPerRow == 1) ? warpId : (warpId >> 1);
    const int half = (kWarpsPerRow == 1) ? 0 : (warpId & 1);
    const LongType tok = static_cast<LongType>(blockIdx.y);
    const LongType d = static_cast<LongType>(blockIdx.x) * kRowsPerCta + rowInCta;

    float totalAcc = 0.0f;
    if constexpr (kQuant == 23) {
        for (int k = 0; k < topK; ++k) {
            const LongType slot = tok * topK + k;
            const LongType e = moeLoadIndex(topkIdx, idxIsInt64, slot);
            if (e < 0 || e >= numExperts) continue;

            const float rw = moeLoadFloat(topkWeights, wgtTypeCode, slot);
            const uint8_t* wRow = (d < dIn) ? (wDown + (e * dIn + d) * downRowBytes) : nullptr;

            float expertAcc[1] = {0.0f};
            constexpr int kChunk = 1024 * kWarpsPerRow;
            for (LongType hBase = 0; hBase < hExp; hBase += kChunk) {
                const int chunkLen = static_cast<int>((hExp - hBase < kChunk) ? (hExp - hBase) : kChunk);
                for (int i = threadIdx.x; i < chunkLen; i += MOE_FFN_THREADS) {
                    sPad[(i >> 5) * 36 + (i & 31)] = __ldg(inter + slot * hExp + hBase + i);
                }
                __syncthreads();

                if (d < dIn) {
                    if constexpr (kWarpsPerRow == 1) {
                        moeDotMxfp4Chunk1024(sPad, sW32[warpId], wRow, hBase, chunkLen, lane, expertAcc[0]);
                    } else {
                        const int subOff = half * 1024;
                        if (subOff < chunkLen) {
                            const int subLen = (chunkLen - subOff < 1024) ? (chunkLen - subOff) : 1024;
                            moeDotMxfp4Chunk1024(sPad + half * (32 * 36), sW32[warpId], wRow, hBase + subOff, subLen, lane, expertAcc[0]);
                        }
                    }
                }
                if (hBase + kChunk < hExp || k + 1 < topK) {
                    __syncthreads();
                }
            }

            if (d < dIn) {
                const float ev = moeWarpReduceSum(expertAcc[0]);
                if (lane == 0) totalAcc = fmaf(rw, ev, totalAcc);
            }
        }
    } else if constexpr (kUseIq3Smem) {
        // Round 165: 100% barrier-free L1-cached activation streaming + 8-superblock contiguous LDG.128 burst
        // (eliminates 8 KB sInter SMEM + 20 __syncthreads() barriers, unlocking full 8 CTAs/SM + 80 KB L1 cache).
        if (d < dIn) {
            const int nTotalSb = static_cast<int>(hExp >> 8);
            const int firstHalf = (nTotalSb + 1) >> 1;
            const int sbStart = (kWarpsPerRow == 2 && half == 1) ? firstHalf : 0;
            const int sbEnd = (kWarpsPerRow == 2 && half == 0) ? firstHalf : nTotalSb;
            for (int k = 0; k < topK; ++k) {
                const LongType slot = tok * topK + k;
                const LongType e = moeLoadIndex(topkIdx, idxIsInt64, slot);
                if (e < 0 || e >= numExperts) continue;
                const float rw = moeLoadFloat(topkWeights, wgtTypeCode, slot);
                const uint8_t* wRow = wDown + (e * dIn + d) * downRowBytes;
                const float* interRow = inter + slot * hExp;
                float expertAcc = 0.0f;
                for (int sb = sbStart; sb < sbEnd; sb += 8) {
                    const int nBlk = (sbEnd - sb < 8) ? (sbEnd - sb) : 8;
                    moeDotIq3BurstChunk<kQuant>(
                        interRow + static_cast<LongType>(sb) * MOE_FFN_EXT_CHUNK_K, sIq3Grid, sWStage[warpId], wRow, sb, nBlk, lane, expertAcc);
                }
                const float ev = moeWarpReduceSum(expertAcc);
                if (lane == 0) totalAcc = fmaf(rw, ev, totalAcc);
            }
        }
    } else {
        // Round 158 + Round 162: batch up to kDecChunks * 256 (2048 floats, 8 KB) per barrier;
        // when kWarpsPerRow == 2 (small dIn, large hExp, e.g. NemoChonk dIn=768 hExp=4096),
        // warp pairs split super-blocks in parallel to double CTAs (192->384 = 8 CTAs/SM).
        constexpr LongType kBigChunk = static_cast<LongType>(kDecChunks) * MOE_FFN_EXT_CHUNK_K;
        float* sInterFlat = &sInter[0][0];
        if (kWarpsPerRow == 1 && hExp > 0 && hExp <= kBigChunk && (hExp % MOE_FFN_EXT_CHUNK_K) == 0) {
            const int blocksPerExp = static_cast<int>(hExp / MOE_FFN_EXT_CHUNK_K);
            const int expPerBatch = kDecChunks / blocksPerExp;
            for (int k0 = 0; k0 < topK; k0 += expPerBatch) {
                const int batchK = (topK - k0 < expPerBatch) ? (topK - k0) : expPerBatch;
                const int totalLoad = batchK * static_cast<int>(hExp);
                const float* interBase = inter + (tok * topK + k0) * hExp;
                for (int i = threadIdx.x; i < totalLoad; i += MOE_FFN_THREADS) {
                    sInterFlat[i] = __ldg(interBase + i);
                }
                __syncthreads();

                if (d < dIn) {
                    for (int bk = 0; bk < batchK; ++bk) {
                        const LongType slot = tok * topK + k0 + bk;
                        const LongType e = moeLoadIndex(topkIdx, idxIsInt64, slot);
                        if (e < 0 || e >= numExperts) continue;
                        const float rw = moeLoadFloat(topkWeights, wgtTypeCode, slot);
                        const uint8_t* wRow = wDown + (e * dIn + d) * downRowBytes;
                        float expertAcc[1] = {0.0f};
                        for (int sb = 0; sb < blocksPerExp; ++sb) {
                            moeDotExtChunkT<kQuant, 1, false>(
                                &sInter[bk * blocksPerExp + sb], 1, wRow, downTypeCode, downQuant,
                                static_cast<LongType>(sb) * MOE_FFN_EXT_CHUNK_K, MOE_FFN_EXT_CHUNK_K, lane, expertAcc,
                                sIq3Grid, sWStage[warpId]);
                        }
                        const float ev = moeWarpReduceSum(expertAcc[0]);
                        if (lane == 0) totalAcc = fmaf(rw, ev, totalAcc);
                    }
                }
                if (k0 + expPerBatch < topK) {
                    __syncthreads();
                }
            }
        } else {
            for (int k = 0; k < topK; ++k) {
                const LongType slot = tok * topK + k;
                const LongType e = moeLoadIndex(topkIdx, idxIsInt64, slot);
                if (e < 0 || e >= numExperts) continue;

                const float rw = moeLoadFloat(topkWeights, wgtTypeCode, slot);
                const uint8_t* wRow = (d < dIn) ? (wDown + (e * dIn + d) * downRowBytes) : nullptr;
                float expertAcc[1] = {0.0f};
                for (LongType hBase = 0; hBase < hExp; hBase += kBigChunk) {
                    const int bigLen = static_cast<int>((hExp - hBase < kBigChunk) ? (hExp - hBase) : kBigChunk);
                    for (int i = threadIdx.x; i < bigLen; i += MOE_FFN_THREADS) {
                        sInterFlat[i] = __ldg(inter + slot * hExp + hBase + i);
                    }
                    __syncthreads();

                    if (d < dIn) {
                        const int nSb = (bigLen + MOE_FFN_EXT_CHUNK_K - 1) / MOE_FFN_EXT_CHUNK_K;
                        for (int sb = half; sb < nSb; sb += kWarpsPerRow) {
                            const int sbOff = sb * MOE_FFN_EXT_CHUNK_K;
                            const int chunkLen = (bigLen - sbOff < MOE_FFN_EXT_CHUNK_K) ? (bigLen - sbOff) : MOE_FFN_EXT_CHUNK_K;
                            moeDotExtChunkT<kQuant, 1, false>(&sInter[sb], 1, wRow, downTypeCode, downQuant, hBase + sbOff, chunkLen, lane, expertAcc,
                                                              sIq3Grid, sWStage[warpId]);
                        }
                    }
                    if (hBase + kBigChunk < hExp || k + 1 < topK) {
                        __syncthreads();
                    }
                }
                if (d < dIn) {
                    const float ev = moeWarpReduceSum(expertAcc[0]);
                    if (lane == 0) totalAcc = fmaf(rw, ev, totalAcc);
                }
            }
        }
    }

    if constexpr (kWarpsPerRow == 1) {
        if (d < dIn && lane == 0) {
            moeStoreFloat(outBuf, outTypeCode, tok * dIn + d, totalAcc);
        }
    } else {
        if (lane == 0) {
            sPairAcc[rowInCta][half] = totalAcc;
        }
        __syncthreads();
        if (d < dIn && half == 0 && lane == 0) {
            moeStoreFloat(outBuf, outTypeCode, tok * dIn + d, sPairAcc[rowInCta][0] + sPairAcc[rowInCta][1]);
        }
    }
}

template <int kQuant, bool kIsSwiGlu>
SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, 3) void moeGroupedUpExtPrefillKernelT(
    const void* __restrict__ xBuf, int xTypeCode,
    const uint8_t* __restrict__ wGate, int gateTypeCode, int gateQuant, LongType gateRowBytes,
    const uint8_t* __restrict__ wUp, int upTypeCode, int upQuant, LongType upRowBytes,
    const int32_t* __restrict__ expertOffsets,
    const int32_t* __restrict__ sortedSlots,
    float* __restrict__ inter,
    LongType dIn, LongType hExp, int topK,
    int actKind, float clampScale, bool fusedGateUp) {
    constexpr int kTileT = kIsSwiGlu ? 8 : 16;
    __shared__ __align__(16) float sX[kTileT][MOE_FFN_EXT_CHUNK_K];
    __shared__ int32_t sSlots[kTileT];
    __shared__ LongType sToks[kTileT];

    const int e = static_cast<int>(blockIdx.y);
    const int start = expertOffsets[e];
    const int end = expertOffsets[e + 1];
    if (start >= end) return;

    const int warpId = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const LongType h = static_cast<LongType>(blockIdx.x) * MOE_FFN_WARPS + warpId;
    const uint8_t* wUpRow = nullptr;
    const uint8_t* wGateRow = nullptr;
    if (h < hExp) {
        if (fusedGateUp) {
            wGateRow = wUp + (static_cast<LongType>(e) * (2 * hExp) + h) * upRowBytes;
            wUpRow = wUp + (static_cast<LongType>(e) * (2 * hExp) + hExp + h) * upRowBytes;
        } else {
            wUpRow = wUp + (static_cast<LongType>(e) * hExp + h) * upRowBytes;
            if constexpr (kIsSwiGlu) wGateRow = wGate + (static_cast<LongType>(e) * hExp + h) * gateRowBytes;
        }
    }

    for (int pos = start; pos < end; pos += kTileT) {
        const int validT = (end - pos < kTileT) ? (end - pos) : kTileT;
        if (threadIdx.x < validT) {
            const int32_t sl = sortedSlots[pos + threadIdx.x];
            sSlots[threadIdx.x] = sl;
            sToks[threadIdx.x] = static_cast<LongType>(sl) / topK;
        }
        __syncthreads();

        float upAcc[kTileT];
        float gateAcc[kTileT];
        #pragma unroll
        for (int ti = 0; ti < kTileT; ++ti) {
            upAcc[ti] = 0.0f;
            if constexpr (kIsSwiGlu) gateAcc[ti] = 0.0f;
        }

        for (LongType kBase = 0; kBase < dIn; kBase += MOE_FFN_EXT_CHUNK_K) {
            const int chunkLen = static_cast<int>((dIn - kBase < MOE_FFN_EXT_CHUNK_K) ? (dIn - kBase) : MOE_FFN_EXT_CHUNK_K);
            const int totalLoad = validT * chunkLen;
            for (int idx = threadIdx.x; idx < totalLoad; idx += MOE_FFN_THREADS) {
                const int ti = idx / chunkLen;
                const int ci = idx - ti * chunkLen;
                sX[ti][ci] = moeLoadFloat(xBuf, xTypeCode, sToks[ti] * dIn + kBase + ci);
            }
            __syncthreads();

            if (h < hExp) {
                moeDotExtChunkT<kQuant, kTileT>(sX, validT, wUpRow, upTypeCode, upQuant, kBase, chunkLen, lane, upAcc);
                if constexpr (kIsSwiGlu) {
                    moeDotExtChunkT<kQuant, kTileT>(sX, validT, wGateRow, fusedGateUp ? upTypeCode : gateTypeCode,
                                                    fusedGateUp ? upQuant : gateQuant, kBase, chunkLen, lane, gateAcc);
                }
            }
            __syncthreads();
        }

        if (h < hExp) {
            #pragma unroll
            for (int ti = 0; ti < kTileT; ++ti) {
                if (ti < validT) {
                    const float uv = moeWarpReduceSum(upAcc[ti]);
                    if constexpr (kIsSwiGlu) {
                        const float gv = moeWarpReduceSum(gateAcc[ti]);
                        if (lane == 0) {
                            inter[static_cast<LongType>(sSlots[ti]) * hExp + h] = (gv / (1.0f + expf(-gv))) * uv;
                        }
                    } else if (lane == 0) {
                        inter[static_cast<LongType>(sSlots[ti]) * hExp + h] = moeApplyAct(uv, actKind, clampScale);
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <int kQuant>
SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, 3) void moeGroupedDownExtPrefillKernelT(
    const float* __restrict__ inter,
    const uint8_t* __restrict__ wDown, int downTypeCode, int downQuant, LongType downRowBytes,
    const void* __restrict__ topkWeights, int wgtTypeCode,
    const int32_t* __restrict__ expertOffsets,
    const int32_t* __restrict__ sortedSlots,
    float* __restrict__ outF32,
    LongType dIn, LongType hExp, int topK) {
    constexpr int kTileT = 16;
    __shared__ __align__(16) float sInter[kTileT][MOE_FFN_EXT_CHUNK_K];
    __shared__ int32_t sSlots[kTileT];
    __shared__ LongType sToks[kTileT];
    __shared__ float sWgts[kTileT];

    const int e = static_cast<int>(blockIdx.y);
    const int start = expertOffsets[e];
    const int end = expertOffsets[e + 1];
    if (start >= end) return;

    const int warpId = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const LongType d = static_cast<LongType>(blockIdx.x) * MOE_FFN_WARPS + warpId;
    const uint8_t* wRow = (d < dIn) ? (wDown + (static_cast<LongType>(e) * dIn + d) * downRowBytes) : nullptr;

    for (int pos = start; pos < end; pos += kTileT) {
        const int validT = (end - pos < kTileT) ? (end - pos) : kTileT;
        if (threadIdx.x < validT) {
            const int32_t sl = sortedSlots[pos + threadIdx.x];
            sSlots[threadIdx.x] = sl;
            sToks[threadIdx.x] = static_cast<LongType>(sl) / topK;
            sWgts[threadIdx.x] = moeLoadFloat(topkWeights, wgtTypeCode, static_cast<LongType>(sl));
        }
        __syncthreads();

        float acc[kTileT];
        #pragma unroll
        for (int ti = 0; ti < kTileT; ++ti) acc[ti] = 0.0f;

        for (LongType hBase = 0; hBase < hExp; hBase += MOE_FFN_EXT_CHUNK_K) {
            const int chunkLen = static_cast<int>((hExp - hBase < MOE_FFN_EXT_CHUNK_K) ? (hExp - hBase) : MOE_FFN_EXT_CHUNK_K);
            const int totalLoad = validT * chunkLen;
            for (int idx = threadIdx.x; idx < totalLoad; idx += MOE_FFN_THREADS) {
                const int ti = idx / chunkLen;
                const int ci = idx - ti * chunkLen;
                sInter[ti][ci] = __ldg(inter + static_cast<LongType>(sSlots[ti]) * hExp + hBase + ci);
            }
            __syncthreads();

            if (d < dIn) {
                moeDotExtChunkT<kQuant, kTileT>(sInter, validT, wRow, downTypeCode, downQuant, hBase, chunkLen, lane, acc);
            }
            __syncthreads();
        }

        if (d < dIn) {
            #pragma unroll
            for (int ti = 0; ti < kTileT; ++ti) {
                if (ti < validT) {
                    const float v = moeWarpReduceSum(acc[ti]);
                    if (lane == 0) {
                        atomicAdd(&outF32[sToks[ti] * dIn + d], sWgts[ti] * v);
                    }
                }
            }
        }
        __syncthreads();
    }
}

static inline int moeExtDispatchKey(int q) {
    if (q < 0) return -1;
    switch (q) {
        case 23: case 8: case 9: case 10: case 19: case 17: case 14: case 4:
            return q;
        default:
            return -2;
    }
}

template <bool kIsSwiGlu>
static void launchMoeIndexedUpExtDecode_(
    int dispatchKey, dim3 grid, cudaStream_t stream,
    const void* xBuf, int xTypeCode,
    const uint8_t* wGateBuf, int gateTypeCode, int gateQuant, LongType gateRowBytes,
    const uint8_t* wUpBuf, int upTypeCode, int upQuant, LongType upRowBytes,
    const void* idxBuf, bool idxIsInt64, float* inter,
    LongType numExperts, LongType dIn, LongType hExp, int topK,
    int actKind, float clampScale, bool fusedGateUp) {
    #define MOE_LAUNCH_UP_DEC(Q) \
        moeIndexedUpExtDecodeKernelT<Q, kIsSwiGlu><<<grid, MOE_FFN_THREADS, 0, stream>>>( \
            xBuf, xTypeCode, wGateBuf, gateTypeCode, gateQuant, gateRowBytes, \
            wUpBuf, upTypeCode, upQuant, upRowBytes, idxBuf, idxIsInt64, inter, \
            numExperts, dIn, hExp, topK, actKind, clampScale, fusedGateUp)
    switch (dispatchKey) {
        case 23: MOE_LAUNCH_UP_DEC(23); break;
        case 8:  MOE_LAUNCH_UP_DEC(8);  break;
        case 9:  MOE_LAUNCH_UP_DEC(9);  break;
        case 10: MOE_LAUNCH_UP_DEC(10); break;
        case 19: MOE_LAUNCH_UP_DEC(19); break;
        case 17: MOE_LAUNCH_UP_DEC(17); break;
        case 14: MOE_LAUNCH_UP_DEC(14); break;
        case 4:  MOE_LAUNCH_UP_DEC(4);  break;
        case -1: MOE_LAUNCH_UP_DEC(-1); break;
        default: MOE_LAUNCH_UP_DEC(-2); break;
    }
    #undef MOE_LAUNCH_UP_DEC
}

static void launchMoeIndexedDownExtDecode_(
    int dispatchKey, dim3 grid, cudaStream_t stream,
    const float* inter, const uint8_t* wDownBuf, int downTypeCode, int downQuant, LongType downRowBytes,
    const void* idxBuf, bool idxIsInt64, const void* wgtBuf, int wgtTypeCode,
    void* outBuf, int outTypeCode, LongType numExperts, LongType dIn, LongType hExp, int topK,
    bool splitWarpsPerRow = false) {
    if (splitWarpsPerRow) {
        #define MOE_LAUNCH_DN_DEC2(Q) \
            moeIndexedDownExtDecodeKernelT<Q, 2><<<grid, MOE_FFN_THREADS, 0, stream>>>( \
                inter, wDownBuf, downTypeCode, downQuant, downRowBytes, \
                idxBuf, idxIsInt64, wgtBuf, wgtTypeCode, outBuf, outTypeCode, \
                numExperts, dIn, hExp, topK)
        switch (dispatchKey) {
            case 23: MOE_LAUNCH_DN_DEC2(23); return;
            case 17: MOE_LAUNCH_DN_DEC2(17); return;
            case 14: MOE_LAUNCH_DN_DEC2(14); return;
            default: break;
        }
        #undef MOE_LAUNCH_DN_DEC2
    }
    #define MOE_LAUNCH_DN_DEC(Q) \
        moeIndexedDownExtDecodeKernelT<Q, 1><<<grid, MOE_FFN_THREADS, 0, stream>>>( \
            inter, wDownBuf, downTypeCode, downQuant, downRowBytes, \
            idxBuf, idxIsInt64, wgtBuf, wgtTypeCode, outBuf, outTypeCode, \
            numExperts, dIn, hExp, topK)
    switch (dispatchKey) {
        case 23: MOE_LAUNCH_DN_DEC(23); break;
        case 8:  MOE_LAUNCH_DN_DEC(8);  break;
        case 9:  MOE_LAUNCH_DN_DEC(9);  break;
        case 10: MOE_LAUNCH_DN_DEC(10); break;
        case 19: MOE_LAUNCH_DN_DEC(19); break;
        case 17: MOE_LAUNCH_DN_DEC(17); break;
        case 14: MOE_LAUNCH_DN_DEC(14); break;
        case 4:  MOE_LAUNCH_DN_DEC(4);  break;
        case -1: MOE_LAUNCH_DN_DEC(-1); break;
        default: MOE_LAUNCH_DN_DEC(-2); break;
    }
    #undef MOE_LAUNCH_DN_DEC
}

template <bool kIsSwiGlu>
static void launchMoeGroupedUpExtPrefill_(
    int dispatchKey, dim3 grid, cudaStream_t stream,
    const void* xBuf, int xTypeCode,
    const uint8_t* wGateBuf, int gateTypeCode, int gateQuant, LongType gateRowBytes,
    const uint8_t* wUpBuf, int upTypeCode, int upQuant, LongType upRowBytes,
    const int32_t* expertOffsets, const int32_t* sortedSlots, float* inter,
    LongType dIn, LongType hExp, int topK, int actKind, float clampScale, bool fusedGateUp) {
    #define MOE_LAUNCH_UP_PRE(Q) \
        moeGroupedUpExtPrefillKernelT<Q, kIsSwiGlu><<<grid, MOE_FFN_THREADS, 0, stream>>>( \
            xBuf, xTypeCode, wGateBuf, gateTypeCode, gateQuant, gateRowBytes, \
            wUpBuf, upTypeCode, upQuant, upRowBytes, expertOffsets, sortedSlots, inter, \
            dIn, hExp, topK, actKind, clampScale, fusedGateUp)
    switch (dispatchKey) {
        case 23: MOE_LAUNCH_UP_PRE(23); break;
        case 8:  MOE_LAUNCH_UP_PRE(8);  break;
        case 9:  MOE_LAUNCH_UP_PRE(9);  break;
        case 10: MOE_LAUNCH_UP_PRE(10); break;
        case 19: MOE_LAUNCH_UP_PRE(19); break;
        case 17: MOE_LAUNCH_UP_PRE(17); break;
        case 14: MOE_LAUNCH_UP_PRE(14); break;
        case 4:  MOE_LAUNCH_UP_PRE(4);  break;
        case -1: MOE_LAUNCH_UP_PRE(-1); break;
        default: MOE_LAUNCH_UP_PRE(-2); break;
    }
    #undef MOE_LAUNCH_UP_PRE
}

static void launchMoeGroupedDownExtPrefill_(
    int dispatchKey, dim3 grid, cudaStream_t stream,
    const float* inter, const uint8_t* wDownBuf, int downTypeCode, int downQuant, LongType downRowBytes,
    const void* wgtBuf, int wgtTypeCode, const int32_t* expertOffsets, const int32_t* sortedSlots,
    float* outF32, LongType dIn, LongType hExp, int topK) {
    #define MOE_LAUNCH_DN_PRE(Q) \
        moeGroupedDownExtPrefillKernelT<Q><<<grid, MOE_FFN_THREADS, 0, stream>>>( \
            inter, wDownBuf, downTypeCode, downQuant, downRowBytes, \
            wgtBuf, wgtTypeCode, expertOffsets, sortedSlots, outF32, dIn, hExp, topK)
    switch (dispatchKey) {
        case 23: MOE_LAUNCH_DN_PRE(23); break;
        case 8:  MOE_LAUNCH_DN_PRE(8);  break;
        case 9:  MOE_LAUNCH_DN_PRE(9);  break;
        case 10: MOE_LAUNCH_DN_PRE(10); break;
        case 19: MOE_LAUNCH_DN_PRE(19); break;
        case 17: MOE_LAUNCH_DN_PRE(17); break;
        case 14: MOE_LAUNCH_DN_PRE(14); break;
        case 4:  MOE_LAUNCH_DN_PRE(4);  break;
        case -1: MOE_LAUNCH_DN_PRE(-1); break;
        default: MOE_LAUNCH_DN_PRE(-2); break;
    }
    #undef MOE_LAUNCH_DN_PRE
}

// ============================================================================
// Round 126: sm_80+ BF16 Tensor Core (mma.sync.aligned.m16n8k16) Grouped MoE
// Prefill kernels for ALL 8 GGML quant formats + Dense.
// - Tile: BM=32 tokens x BN=32 output rows x BK=256 (1 GGML super-block)
// - Padded SMEM stride = 264 BF16 (528B = 132 words; 132 % 32 == 4 -> 0 bank conflicts!)
// - 4 warps (2x2 warp grid): each warp computes 16x16 via 2 m16n8k16 tiles (8-16 acc regs -> STACK:0)
// - 4x fewer weight dequant passes + 16x Tensor Core FMA throughput vs scalar prefill
// ============================================================================
constexpr int MOE_TC_BM = 32;
constexpr int MOE_TC_BN = 32;
constexpr int MOE_TC_BK = 256;
constexpr int MOE_TC_STRIDE = 264;
constexpr int MOE_TC_HALF_BK = 128;
constexpr int MOE_TC_HALF_STRIDE = 136;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
SD_DEVICE SD_INLINE uint16_t moeFloatToBf16Bits(float f) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(f));
}

SD_DEVICE SD_INLINE void moeMmaM16N8K16Bf16(
    float acc[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

SD_DEVICE SD_INLINE void moeLdMatrixX4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smemPtr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smemPtr));
    asm volatile(
        "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

SD_DEVICE SD_INLINE void moeLdMatrixX2(
    uint32_t& r0, uint32_t& r1, const void* smemPtr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smemPtr));
    asm volatile(
        "ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr));
}

SD_DEVICE SD_INLINE uint32_t moePack2Bf16Bits(float f0, float f1) {
    // Round 147: single hardware cvt.rn.bf16x2.f32 instruction (100% bit-exact IEEE RN-even).
    const __nv_bfloat162 b = __floats2bfloat162_rn(f0, f1);
    return *reinterpret_cast<const uint32_t*>(&b);
}

template <int kQuant>
SD_DEVICE SD_INLINE LongType moeQuantChunkByteOffset(LongType kBase) {
    if constexpr (kQuant == 23) return (kBase >> 5) * 17;
    else if constexpr (kQuant == 4) return (kBase >> 5) * 34;
    else if constexpr (kQuant == 8) return (kBase >> 8) * 144;
    else if constexpr (kQuant == 9) return (kBase >> 8) * 176;
    else if constexpr (kQuant == 10) return (kBase >> 8) * 210;
    else if constexpr (kQuant == 19) return (kBase >> 8) * 136;
    else if constexpr (kQuant == 17) return (kBase >> 8) * 110;
    else if constexpr (kQuant == 14) return (kBase >> 8) * 98;
    else return 0;
}

template <int kQuant>
SD_DEVICE SD_INLINE int moeQuantChunkByteCount(int chunkLen) {
    if constexpr (kQuant == 23) return (chunkLen >> 5) * 17;
    else if constexpr (kQuant == 4) return (chunkLen >> 5) * 34;
    else if constexpr (kQuant == 8) return 144;
    else if constexpr (kQuant == 9) return 176;
    else if constexpr (kQuant == 10) return 210;
    else if constexpr (kQuant == 19) return 136;
    else if constexpr (kQuant == 17) return 110;
    else if constexpr (kQuant == 14) return 98;
    else return 0;
}

// Round 171: XOR-swizzle helpers for bank-conflict-free 32x256 SMEM (16,384 B exact, 3 CTAs/SM on sm_121/sm_89).
template <bool kSwz>
SD_DEVICE SD_INLINE int moeTcSwzChunk8(int row, int chunk8) {
    if constexpr (kSwz) return chunk8 ^ (row & 7);
    else return chunk8;
}

template <bool kSwz>
SD_DEVICE SD_INLINE int moeTcSwzU2(int row, int u2Idx) {
    if constexpr (kSwz) return (((u2Idx >> 1) ^ (row & 7)) << 1) | (u2Idx & 1);
    else return u2Idx;
}

// Round 166 + Round 171: Dequantize already-staged SMEM compressed weight bytes (after 8-row overlapped LDG.128 burst)
// in-place to BF16 in dstRow (plain or XOR-swizzled when kSwzB == true).
template <int kQuant, bool kSwzB = false>
SD_DEVICE SD_INLINE void moeDequantStagedToBf16T(
    const uint8_t* __restrict__ raw,
    int chunkLen, int lane, uint16_t* __restrict__ dstRow,
    const uint32_t* __restrict__ sIq3Grid, int row = 0) {
    if constexpr (kQuant == 23) {
        const int nBlocksChunk = chunkLen >> 5;
        const int bLocal = lane >> 2;   // 0..7
        const int sub = lane & 3;       // 0..3
        const int j0 = sub << 2;        // 0, 4, 8, 12
        uint2 pLo = make_uint2(0u, 0u);
        uint2 pHi = make_uint2(0u, 0u);
        if (bLocal < nBlocksChunk) {
            const uint8_t* blk = raw + bLocal * 17;
            const float d = moeGgmlMxfp4HalfScale(blk[0]);
            const uint32_t p4 = moeReadSmemU32Branchless(blk + 1 + j0);
            pLo = make_uint2(
                moePack2Bf16Bits(moeGgmlMxfp4Lut(p4 & 0x0Fu) * d, moeGgmlMxfp4Lut((p4 >> 8) & 0x0Fu) * d),
                moePack2Bf16Bits(moeGgmlMxfp4Lut((p4 >> 16) & 0x0Fu) * d, moeGgmlMxfp4Lut((p4 >> 24) & 0x0Fu) * d));
            pHi = make_uint2(
                moePack2Bf16Bits(moeGgmlMxfp4Lut((p4 >> 4) & 0x0Fu) * d, moeGgmlMxfp4Lut((p4 >> 12) & 0x0Fu) * d),
                moePack2Bf16Bits(moeGgmlMxfp4Lut((p4 >> 20) & 0x0Fu) * d, moeGgmlMxfp4Lut(p4 >> 28) * d));
        }
        __syncwarp();
        uint2* dstU2 = reinterpret_cast<uint2*>(dstRow);
        const int u2Base = bLocal << 3;
        dstU2[moeTcSwzU2<kSwzB>(row, u2Base + sub)] = pLo;
        dstU2[moeTcSwzU2<kSwzB>(row, u2Base + 4 + sub)] = pHi;
    } else if constexpr (kQuant == 4) {
        const int nBlocksChunk = chunkLen >> 5;
        const int bLocal = lane >> 2;
        const int sub = lane & 3;
        uint4 packed = make_uint4(0u, 0u, 0u, 0u);
        if (bLocal < nBlocksChunk) {
            const uint8_t* blk = raw + bLocal * 34;
            const float d = moeReadSmemHalf(blk);
            const uint8_t* qPtr = blk + 2 + (sub << 3);
            const uint32_t qLo = moeReadSmemU32(qPtr);
            const uint32_t qHi = moeReadSmemU32(qPtr + 4);
            packed.x = moePack2Bf16Bits(d * static_cast<float>(static_cast<int8_t>(qLo & 255u)),
                                        d * static_cast<float>(static_cast<int8_t>((qLo >> 8) & 255u)));
            packed.y = moePack2Bf16Bits(d * static_cast<float>(static_cast<int8_t>((qLo >> 16) & 255u)),
                                        d * static_cast<float>(static_cast<int8_t>(qLo >> 24)));
            packed.z = moePack2Bf16Bits(d * static_cast<float>(static_cast<int8_t>(qHi & 255u)),
                                        d * static_cast<float>(static_cast<int8_t>((qHi >> 8) & 255u)));
            packed.w = moePack2Bf16Bits(d * static_cast<float>(static_cast<int8_t>((qHi >> 16) & 255u)),
                                        d * static_cast<float>(static_cast<int8_t>(qHi >> 24)));
        }
        __syncwarp();
        reinterpret_cast<uint4*>(dstRow)[moeTcSwzChunk8<kSwzB>(row, lane)] = packed;
    } else if constexpr (kQuant == 8 || kQuant == 9) {
        constexpr int kQsOff = (kQuant == 8) ? 16 : 48;
        const uint8_t* blk = raw;
        const float d = moeReadSmemHalf(blk);
        const float dmin = moeReadSmemHalf(blk + 2);
        const uint32_t scW0 = moeReadSmemU32(blk + 4);
        const uint32_t scW1 = moeReadSmemU32(blk + 8);
        const uint32_t scW2 = moeReadSmemU32(blk + 12);
        const int p = lane >> 3;
        const int g4 = lane & 7;
        const int s0 = p * 2;
        const int s1 = s0 + 1;
        const int sh0 = (s0 & 3) * 8;
        const int sh1 = (s1 & 3) * 8;
        const uint32_t ls0 = (scW0 >> sh0) & 255u;
        const uint32_t lm0 = (scW1 >> sh0) & 255u;
        const uint32_t ls1 = (scW0 >> sh1) & 255u;
        const uint32_t lm1 = (scW1 >> sh1) & 255u;
        int sc0, mn0, sc1, mn1;
        if (p < 2) {
            sc0 = static_cast<int>(ls0 & 63u); mn0 = static_cast<int>(lm0 & 63u);
            sc1 = static_cast<int>(ls1 & 63u); mn1 = static_cast<int>(lm1 & 63u);
        } else {
            const uint32_t pk0 = (scW2 >> sh0) & 255u;
            const uint32_t pk1 = (scW2 >> sh1) & 255u;
            sc0 = static_cast<int>((pk0 & 15u) | ((ls0 >> 6) << 4));
            mn0 = static_cast<int>((pk0 >> 4) | ((lm0 >> 6) << 4));
            sc1 = static_cast<int>((pk1 & 15u) | ((ls1 >> 6) << 4));
            mn1 = static_cast<int>((pk1 >> 4) | ((lm1 >> 6) << 4));
        }
        const float dsc0 = d * static_cast<float>(sc0);
        const float dmn0 = dmin * static_cast<float>(mn0);
        const float dsc1 = d * static_cast<float>(sc1);
        const float dmn1 = dmin * static_cast<float>(mn1);
        const uint32_t q4 = moeReadSmemU32(blk + kQsOff + p * 32 + (g4 << 2));
        const uint32_t qh4 = (kQuant == 9) ? moeReadSmemU32(blk + 16 + (g4 << 2)) : 0u;
        float v0[4], v1[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t qb = (q4 >> (k * 8)) & 255u;
            int q0 = static_cast<int>(qb & 15u);
            int q1 = static_cast<int>(qb >> 4);
            if constexpr (kQuant == 9) {
                const uint32_t qhb = (qh4 >> (k * 8)) & 255u;
                q0 |= static_cast<int>(((qhb >> s0) & 1u) << 4);
                q1 |= static_cast<int>(((qhb >> s1) & 1u) << 4);
            }
            v0[k] = fmaf(dsc0, static_cast<float>(q0), -dmn0);
            v1[k] = fmaf(dsc1, static_cast<float>(q1), -dmn1);
        }
        const int u2Idx0 = (s0 << 3) + g4;
        const int u2Idx1 = (s1 << 3) + g4;
        uint2 pk0, pk1;
        if (chunkLen >= 256) {
            pk0 = make_uint2(moePack2Bf16Bits(v0[0], v0[1]), moePack2Bf16Bits(v0[2], v0[3]));
            pk1 = make_uint2(moePack2Bf16Bits(v1[0], v1[1]), moePack2Bf16Bits(v1[2], v1[3]));
        } else {
            const int base0 = u2Idx0 << 2;
            const int base1 = u2Idx1 << 2;
            pk0 = make_uint2(
                moePack2Bf16Bits((base0 + 0 < chunkLen) ? v0[0] : 0.0f, (base0 + 1 < chunkLen) ? v0[1] : 0.0f),
                moePack2Bf16Bits((base0 + 2 < chunkLen) ? v0[2] : 0.0f, (base0 + 3 < chunkLen) ? v0[3] : 0.0f));
            pk1 = make_uint2(
                moePack2Bf16Bits((base1 + 0 < chunkLen) ? v1[0] : 0.0f, (base1 + 1 < chunkLen) ? v1[1] : 0.0f),
                moePack2Bf16Bits((base1 + 2 < chunkLen) ? v1[2] : 0.0f, (base1 + 3 < chunkLen) ? v1[3] : 0.0f));
        }
        __syncwarp();
        uint2* dstU2 = reinterpret_cast<uint2*>(dstRow);
        dstU2[moeTcSwzU2<kSwzB>(row, u2Idx0)] = pk0;
        dstU2[moeTcSwzU2<kSwzB>(row, u2Idx1)] = pk1;
    } else if constexpr (kQuant == 10) {
        const uint8_t* blk = raw;
        const float d = moeReadSmemHalf(blk + 208);
        const int half = lane >> 4;
        const int qPair = (lane >> 3) & 1;
        const int g4 = lane & 7;
        const int half16 = g4 >> 2;
        const int scLoIdx = 192 + half * 8 + qPair * 2 + half16;
        const int scHiIdx = scLoIdx + 4;
        const int qhShiftLo = qPair * 2;
        const int qhShiftHi = qhShiftLo + 4;
        const uint32_t ql4 = moeReadSmemU32(blk + half * 64 + qPair * 32 + (g4 << 2));
        const uint32_t qh4 = moeReadSmemU32(blk + 128 + half * 32 + (g4 << 2));
        const float dsLo = d * static_cast<float>(static_cast<int8_t>(blk[scLoIdx]));
        const float dsHi = d * static_cast<float>(static_cast<int8_t>(blk[scHiIdx]));
        float vLo[4], vHi[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t qlb = (ql4 >> (k * 8)) & 255u;
            const uint32_t qhb = (qh4 >> (k * 8)) & 255u;
            vLo[k] = dsLo * static_cast<float>(static_cast<int>((qlb & 15u) | (((qhb >> qhShiftLo) & 3u) << 4)) - 32);
            vHi[k] = dsHi * static_cast<float>(static_cast<int>((qlb >> 4) | (((qhb >> qhShiftHi) & 3u) << 4)) - 32);
        }
        const int u2Lo = half * 32 + qPair * 8 + g4;
        const int u2Hi = u2Lo + 16;
        uint2 pkLo, pkHi;
        if (chunkLen >= 256) {
            pkLo = make_uint2(moePack2Bf16Bits(vLo[0], vLo[1]), moePack2Bf16Bits(vLo[2], vLo[3]));
            pkHi = make_uint2(moePack2Bf16Bits(vHi[0], vHi[1]), moePack2Bf16Bits(vHi[2], vHi[3]));
        } else {
            const int baseLo = u2Lo << 2;
            const int baseHi = u2Hi << 2;
            pkLo = make_uint2(
                moePack2Bf16Bits((baseLo + 0 < chunkLen) ? vLo[0] : 0.0f, (baseLo + 1 < chunkLen) ? vLo[1] : 0.0f),
                moePack2Bf16Bits((baseLo + 2 < chunkLen) ? vLo[2] : 0.0f, (baseLo + 3 < chunkLen) ? vLo[3] : 0.0f));
            pkHi = make_uint2(
                moePack2Bf16Bits((baseHi + 0 < chunkLen) ? vHi[0] : 0.0f, (baseHi + 1 < chunkLen) ? vHi[1] : 0.0f),
                moePack2Bf16Bits((baseHi + 2 < chunkLen) ? vHi[2] : 0.0f, (baseHi + 3 < chunkLen) ? vHi[3] : 0.0f));
        }
        __syncwarp();
        uint2* dstU2 = reinterpret_cast<uint2*>(dstRow);
        dstU2[moeTcSwzU2<kSwzB>(row, u2Lo)] = pkLo;
        dstU2[moeTcSwzU2<kSwzB>(row, u2Hi)] = pkHi;
    } else if constexpr (kQuant == 19) {
        const uint8_t* blk = raw;
        const float d0 = moeReadSmemHalf(blk);
        const uint16_t scalesH = moeReadSmemU16(blk + 2);
        const int g = lane >> 2;        // 0..7
        const int sub = lane & 3;       // 0..3
        const int j0 = sub << 2;        // 0, 4, 8, 12
        const int sc = ((blk[4 + (g >> 1)] >> (4 * (g & 1))) & 15)
                     | (((scalesH >> (2 * g)) & 3) << 4);
        const float dg = d0 * static_cast<float>(sc - 32);
        const uint32_t q4 = moeReadSmemU32(blk + 8 + g * 16 + j0);
        float vLo[4], vHi[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t qb = (q4 >> (k * 8)) & 255u;
            vLo[k] = dg * static_cast<float>(kernelspec::ggml::device_tables::kvalues_iq4nl[qb & 15u]);
            vHi[k] = dg * static_cast<float>(kernelspec::ggml::device_tables::kvalues_iq4nl[qb >> 4]);
        }
        const int u2Lo = (g << 3) + sub;
        const int u2Hi = u2Lo + 4;
        uint2 pkLo, pkHi;
        if (chunkLen >= 256) {
            pkLo = make_uint2(moePack2Bf16Bits(vLo[0], vLo[1]), moePack2Bf16Bits(vLo[2], vLo[3]));
            pkHi = make_uint2(moePack2Bf16Bits(vHi[0], vHi[1]), moePack2Bf16Bits(vHi[2], vHi[3]));
        } else {
            const int baseLo = u2Lo << 2;
            const int baseHi = u2Hi << 2;
            pkLo = make_uint2(
                moePack2Bf16Bits((baseLo + 0 < chunkLen) ? vLo[0] : 0.0f, (baseLo + 1 < chunkLen) ? vLo[1] : 0.0f),
                moePack2Bf16Bits((baseLo + 2 < chunkLen) ? vLo[2] : 0.0f, (baseLo + 3 < chunkLen) ? vLo[3] : 0.0f));
            pkHi = make_uint2(
                moePack2Bf16Bits((baseHi + 0 < chunkLen) ? vHi[0] : 0.0f, (baseHi + 1 < chunkLen) ? vHi[1] : 0.0f),
                moePack2Bf16Bits((baseHi + 2 < chunkLen) ? vHi[2] : 0.0f, (baseHi + 3 < chunkLen) ? vHi[3] : 0.0f));
        }
        __syncwarp();
        uint2* dstU2 = reinterpret_cast<uint2*>(dstRow);
        dstU2[moeTcSwzU2<kSwzB>(row, u2Lo)] = pkLo;
        dstU2[moeTcSwzU2<kSwzB>(row, u2Hi)] = pkHi;
    } else if constexpr (kQuant == 17) {
        const uint8_t* blk = raw;
        const float d0 = moeReadSmemHalf(blk);
        uint2 pk[2];
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int entry = lane + pass * 32;
            const int elemBase = entry << 2;
            if (elemBase < chunkLen) {
                const int g = entry >> 3;
                const int q4 = entry & 7;
                const int l = q4 >> 1;
                const int baseComp = (q4 & 1) << 2;
                const int sc = (blk[106 + (g >> 1)] >> (4 * (g & 1))) & 15;
                const float dg = d0 * static_cast<float>(1 + 2 * sc);
                const uint8_t qh = blk[66 + g];
                const int idx9 = static_cast<int>(blk[2 + entry]) | (((qh >> q4) & 1) << 8);
                const uint32_t s4 = static_cast<uint32_t>(blk[74 + g * 4 + l]) >> baseComp;
                const uint32_t gWord = sIq3Grid[idx9];
                const float f0 = dg * static_cast<float>(gWord & 255u);
                const float f1 = dg * static_cast<float>((gWord >> 8) & 255u);
                const float f2 = dg * static_cast<float>((gWord >> 16) & 255u);
                const float f3 = dg * static_cast<float>(gWord >> 24);
                const float v0 = (s4 & 1u) ? -f0 : f0;
                const float v1 = (s4 & 2u) ? -f1 : f1;
                const float v2 = (s4 & 4u) ? -f2 : f2;
                const float v3 = (s4 & 8u) ? -f3 : f3;
                pk[pass] = make_uint2(moePack2Bf16Bits(v0, v1), moePack2Bf16Bits(v2, v3));
            } else {
                pk[pass] = make_uint2(0u, 0u);
            }
        }
        __syncwarp();
        uint2* dstU2 = reinterpret_cast<uint2*>(dstRow);
        dstU2[moeTcSwzU2<kSwzB>(row, lane)] = pk[0];
        dstU2[moeTcSwzU2<kSwzB>(row, lane + 32)] = pk[1];
    } else if constexpr (kQuant == 14) {
        const uint8_t* blk = raw;
        const float d0 = moeReadSmemHalf(blk);
        uint2 pk[2];
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int entry = lane + pass * 32;
            const int elemBase = entry << 2;
            if (elemBase < chunkLen) {
                const int g = entry >> 3;
                const int q4 = entry & 7;
                const int l = q4 >> 1;
                const int baseComp = (q4 & 1) << 2;
                const uint32_t aux = moeReadSmemU32Branchless(blk + 66 + g * 4);
                const int sc = static_cast<int>((aux >> 28) & 15u);
                const float dg = (d0 * (static_cast<float>(sc) + 0.5f)) * 0.5f;
                const int idx8 = static_cast<int>(blk[2 + entry]);
                const uint32_t signs7 = (aux >> (7 * l)) & 127u;
                const uint32_t sg = signs7 | ((static_cast<uint32_t>(__popc(signs7)) & 1u) << 7);
                const uint32_t s4 = sg >> baseComp;
                const uint32_t gWord = sIq3Grid[idx8];
                const float f0 = dg * static_cast<float>(gWord & 255u);
                const float f1 = dg * static_cast<float>((gWord >> 8) & 255u);
                const float f2 = dg * static_cast<float>((gWord >> 16) & 255u);
                const float f3 = dg * static_cast<float>(gWord >> 24);
                const float v0 = (s4 & 1u) ? -f0 : f0;
                const float v1 = (s4 & 2u) ? -f1 : f1;
                const float v2 = (s4 & 4u) ? -f2 : f2;
                const float v3 = (s4 & 8u) ? -f3 : f3;
                pk[pass] = make_uint2(moePack2Bf16Bits(v0, v1), moePack2Bf16Bits(v2, v3));
            } else {
                pk[pass] = make_uint2(0u, 0u);
            }
        }
        __syncwarp();
        uint2* dstU2 = reinterpret_cast<uint2*>(dstRow);
        dstU2[moeTcSwzU2<kSwzB>(row, lane)] = pk[0];
        dstU2[moeTcSwzU2<kSwzB>(row, lane + 32)] = pk[1];
    }
}

template <int kQuant, bool kSwzB = false>
SD_DEVICE SD_INLINE void moeDequantExtChunkToBf16T(
    const uint8_t* __restrict__ wRow, int wTypeCode,
    LongType kBase, int chunkLen, int lane, uint16_t* __restrict__ dstRow,
    const uint32_t* __restrict__ sIq3Grid = nullptr, int row = 0) {
    if constexpr (kQuant == -1) {
        if (wTypeCode == 2) {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(wRow) + kBase;
            if (chunkLen == MOE_TC_BK && (reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
                reinterpret_cast<uint4*>(dstRow)[moeTcSwzChunk8<kSwzB>(row, lane)] = __ldg(reinterpret_cast<const uint4*>(src) + lane);
            } else {
                for (int i = lane; i < MOE_TC_BK; i += 32) {
                    const int dstI = (moeTcSwzChunk8<kSwzB>(row, i >> 3) << 3) | (i & 7);
                    dstRow[dstI] = (i < chunkLen) ? __ldg(src + i) : 0u;
                }
            }
        } else {
            for (int i = lane; i < MOE_TC_BK; i += 32) {
                const int dstI = (moeTcSwzChunk8<kSwzB>(row, i >> 3) << 3) | (i & 7);
                dstRow[dstI] = (i < chunkLen) ? moeFloatToBf16Bits(moeLoadFloat(wRow, wTypeCode, kBase + i)) : 0u;
            }
        }
    } else {
        const uint8_t* raw = moeStageRawBytesInPlace(
            dstRow, wRow + moeQuantChunkByteOffset<kQuant>(kBase), moeQuantChunkByteCount<kQuant>(chunkLen), lane);
        moeDequantStagedToBf16T<kQuant, kSwzB>(raw, chunkLen, lane, dstRow, sIq3Grid, row);
    }
}
#endif

template <int kQuant, bool kIsSwiGlu>
SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, 2) void moeGroupedUpExtPrefillTcKernelT(
    const void* __restrict__ xBuf, int xTypeCode,
    const uint8_t* __restrict__ wGate, int gateTypeCode, LongType gateRowBytes,
    const uint8_t* __restrict__ wUp, int upTypeCode, LongType upRowBytes,
    const int4* __restrict__ upTiles,
    const int32_t* __restrict__ upTileCount,
    const int32_t* __restrict__ sortedSlots,
    void* __restrict__ interBuf,
    LongType dIn, LongType hExp, int topK,
    int actKind, float clampScale, bool fusedGateUp, bool interBf16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // Two-stage cp.async double-buffered sA[2][32][136] + cp.async weight staging (llama.cpp PR #34310).
    // Overlaps global->SMEM BF16 activation transfers with mma.sync.aligned.m16n8k16 Tensor Core compute
    // and eliminates redundant Gate sA reloads on validT <= 32 SwiGLU (~35 KB SMEM, 2 CTAs/SM on sm_86/89/121).
    constexpr int kMaxSub = kIsSwiGlu ? 2 : 4;
    constexpr int kMaxM = MOE_TC_BM * kMaxSub;
    constexpr int kIq3GridWords = (kQuant == 17) ? 512 : ((kQuant == 14) ? 256 : 1);
    __shared__ __align__(16) uint16_t sA[2][MOE_TC_BM][MOE_TC_HALF_STRIDE];
    __shared__ __align__(16) uint16_t sB[MOE_TC_BN][MOE_TC_STRIDE];
    __shared__ int32_t sToks[kMaxM];
    __shared__ uint32_t sIq3Grid[kIq3GridWords];

    const int ti = static_cast<int>(blockIdx.x);
    if (ti >= __ldg(upTileCount)) return;
    const int4 mt = __ldg(upTiles + ti);
    const int e = mt.x;
    const int pos = mt.y;
    const int validT = mt.z;

    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (kQuant == 17) {
        for (int i = tid; i < 512; i += MOE_FFN_THREADS) {
            sIq3Grid[i] = static_cast<uint32_t>(kernelspec::ggml::device_tables::iq3s_grid[i]);
        }
    } else if constexpr (kQuant == 14) {
        for (int i = tid; i < 256; i += MOE_FFN_THREADS) {
            sIq3Grid[i] = static_cast<uint32_t>(kernelspec::ggml::device_tables::iq3xxs_grid[i]);
        }
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warpM = warp >> 1;   // 0..1 -> M [0..15] or [16..31]
    const int warpN = warp & 1;    // 0..1 -> N [0..15] or [16..31]
    const int group = lane >> 2;   // 0..7
    const int member = lane & 3;   // 0..3
    const int rInW = lane >> 4;    // 0..1
    const int cVec = lane & 15;    // 0..15 (16 uint4 = 128 BF16)
    const LongType blockN = static_cast<LongType>(blockIdx.y) * MOE_TC_BN;
    const bool canCoalesceBf16 = interBf16 && (blockN + MOE_TC_BN <= hExp) && ((hExp & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(interBuf) & 15u) == 0u);

    const int aLdRowFull = warpM * 16 + (lane & 15);
    const int aLdColOff = (lane >> 4) * 8;
    const int bLdRowFull = warpN * 16 + ((lane >> 4) * 8) + (lane & 7);
    const int bLdRowHalf = warp * 8 + (lane & 7);
    const int bLdColOff = ((lane >> 3) & 1) * 8;

    auto loadSAHalfAsync = [&](int stage, int rowOffM, int subValid, int activeM, LongType kOff, int halfLen) {
        #pragma unroll 1
        for (int r = warp * 2 + rInW; r < activeM; r += 8) {
            if (r < subValid) {
                const LongType rowOff = static_cast<LongType>(sToks[rowOffM + r]) * dIn + kOff;
                if (xTypeCode == 2) {
                    const uint16_t* xRow = reinterpret_cast<const uint16_t*>(xBuf) + rowOff;
                    if (halfLen == MOE_TC_HALF_BK && (reinterpret_cast<uintptr_t>(xRow) & 15u) == 0u) {
                        moeCpAsync16_(&reinterpret_cast<uint4*>(sA[stage][r])[cVec],
                                      reinterpret_cast<const uint4*>(xRow) + cVec);
                    } else {
                        #pragma unroll
                        for (int c = cVec; c < MOE_TC_HALF_BK; c += 16) {
                            sA[stage][r][c] = (c < halfLen) ? __ldg(xRow + c) : 0u;
                        }
                    }
                } else if (xTypeCode == 0 && halfLen == MOE_TC_HALF_BK &&
                           (reinterpret_cast<uintptr_t>(reinterpret_cast<const float*>(xBuf) + rowOff) & 15u) == 0u) {
                    const float4* xRow4 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(xBuf) + rowOff);
                    uint32_t* dst32 = reinterpret_cast<uint32_t*>(sA[stage][r]);
                    const float4 v0 = __ldg(xRow4 + cVec);
                    const float4 v1 = __ldg(xRow4 + cVec + 16);
                    dst32[cVec * 2] = moePack2Bf16Bits(v0.x, v0.y);
                    dst32[cVec * 2 + 1] = moePack2Bf16Bits(v0.z, v0.w);
                    dst32[(cVec + 16) * 2] = moePack2Bf16Bits(v1.x, v1.y);
                    dst32[(cVec + 16) * 2 + 1] = moePack2Bf16Bits(v1.z, v1.w);
                } else {
                    #pragma unroll
                    for (int c = cVec; c < MOE_TC_HALF_BK; c += 16) {
                        sA[stage][r][c] = (c < halfLen) ? moeFloatToBf16Bits(moeLoadFloat(xBuf, xTypeCode, rowOff + c)) : 0u;
                    }
                }
            } else {
                reinterpret_cast<uint4*>(sA[stage][r])[cVec] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        moeCpAsyncCommit_();
    };

    auto loadSBUp = [&](LongType kBase, int chunkLen) {
        if constexpr (kQuant == -1) {
            for (int r = warp; r < MOE_TC_BN; r += MOE_FFN_WARPS) {
                const LongType h = blockN + r;
                if (h < hExp) {
                    const uint8_t* wRow = fusedGateUp
                        ? (wUp + (static_cast<LongType>(e) * (2 * hExp) + hExp + h) * upRowBytes)
                        : (wUp + (static_cast<LongType>(e) * hExp + h) * upRowBytes);
                    moeDequantExtChunkToBf16T<kQuant, false>(wRow, upTypeCode, kBase, chunkLen, lane, sB[r], sIq3Grid, r);
                } else {
                    reinterpret_cast<uint4*>(sB[r])[lane] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            const int rBase = warp * 8;
            const LongType chunkByteOff = moeQuantChunkByteOffset<kQuant>(kBase);
            const int chunkByteCnt = moeQuantChunkByteCount<kQuant>(chunkLen);
            const uint8_t* wExpertBase = fusedGateUp
                ? (wUp + (static_cast<LongType>(e) * (2 * hExp) + hExp) * upRowBytes)
                : (wUp + static_cast<LongType>(e) * hExp * upRowBytes);
            uint32_t headPack = 0u;
            #pragma unroll
            for (int ri = 0; ri < 8; ++ri) {
                const LongType h = blockN + rBase + ri;
                if (h < hExp) {
                    const int hd = moeStageRawBytesCpAsyncNoSync_(
                        sB[rBase + ri], wExpertBase + h * upRowBytes + chunkByteOff, chunkByteCnt, lane);
                    headPack |= (static_cast<uint32_t>(hd) & 15u) << (ri * 4);
                }
            }
            moeCpAsyncCommit_();
            moeCpAsyncWaitGroup_<0>();
            __syncwarp();
            #pragma unroll 1
            for (int ri = 0; ri < 8; ++ri) {
                const LongType h = blockN + rBase + ri;
                if (h < hExp) {
                    const int hd = static_cast<int>((headPack >> (ri * 4)) & 15u);
                    const uint8_t* raw = reinterpret_cast<const uint8_t*>(sB[rBase + ri]) + (16 - hd);
                    moeDequantStagedToBf16T<kQuant, false>(raw, chunkLen, lane, sB[rBase + ri], sIq3Grid, rBase + ri);
                } else {
                    reinterpret_cast<uint4*>(sB[rBase + ri])[lane] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    };

    auto loadSBGate = [&](LongType kBase, int chunkLen) {
        if constexpr (kQuant == -1) {
            for (int r = warp; r < MOE_TC_BN; r += MOE_FFN_WARPS) {
                const LongType h = blockN + r;
                if (h < hExp) {
                    const uint8_t* wRow = fusedGateUp
                        ? (wUp + (static_cast<LongType>(e) * (2 * hExp) + h) * upRowBytes)
                        : (wGate + (static_cast<LongType>(e) * hExp + h) * gateRowBytes);
                    moeDequantExtChunkToBf16T<kQuant, false>(wRow, fusedGateUp ? upTypeCode : gateTypeCode,
                                                             kBase, chunkLen, lane, sB[r], sIq3Grid, r);
                } else {
                    reinterpret_cast<uint4*>(sB[r])[lane] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            const int rBase = warp * 8;
            const LongType chunkByteOff = moeQuantChunkByteOffset<kQuant>(kBase);
            const int chunkByteCnt = moeQuantChunkByteCount<kQuant>(chunkLen);
            const LongType rowStride = fusedGateUp ? upRowBytes : gateRowBytes;
            const uint8_t* wExpertBase = fusedGateUp
                ? (wUp + static_cast<LongType>(e) * (2 * hExp) * upRowBytes)
                : (wGate + static_cast<LongType>(e) * hExp * gateRowBytes);
            uint32_t headPack = 0u;
            #pragma unroll
            for (int ri = 0; ri < 8; ++ri) {
                const LongType h = blockN + rBase + ri;
                if (h < hExp) {
                    const int hd = moeStageRawBytesCpAsyncNoSync_(
                        sB[rBase + ri], wExpertBase + h * rowStride + chunkByteOff, chunkByteCnt, lane);
                    headPack |= (static_cast<uint32_t>(hd) & 15u) << (ri * 4);
                }
            }
            moeCpAsyncCommit_();
            moeCpAsyncWaitGroup_<0>();
            __syncwarp();
            #pragma unroll 1
            for (int ri = 0; ri < 8; ++ri) {
                const LongType h = blockN + rBase + ri;
                if (h < hExp) {
                    const int hd = static_cast<int>((headPack >> (ri * 4)) & 15u);
                    const uint8_t* raw = reinterpret_cast<const uint8_t*>(sB[rBase + ri]) + (16 - hd);
                    moeDequantStagedToBf16T<kQuant, false>(raw, chunkLen, lane, sB[rBase + ri], sIq3Grid, rBase + ri);
                } else {
                    reinterpret_cast<uint4*>(sB[rBase + ri])[lane] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    };

    auto mmaFullHalf = [&](float acc[2][4], int stage, int bOff) {
        #pragma unroll
        for (int k16 = 0; k16 < MOE_TC_HALF_BK; k16 += 16) {
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            moeLdMatrixX4(a0, a1, a2, a3, &sA[stage][aLdRowFull][k16 + aLdColOff]);
            moeLdMatrixX4(b0, b1, b2, b3, &sB[bLdRowFull][bOff + k16 + bLdColOff]);
            moeMmaM16N8K16Bf16(acc[0], a0, a1, a2, a3, b0, b1);
            moeMmaM16N8K16Bf16(acc[1], a0, a1, a2, a3, b2, b3);
        }
    };

    auto mmaHalfM = [&](float acc[4], int stage, int aLdRow, int bOff) {
        #pragma unroll
        for (int k16 = 0; k16 < MOE_TC_HALF_BK; k16 += 16) {
            uint32_t a0, a1, a2, a3, b0, b1;
            moeLdMatrixX4(a0, a1, a2, a3, &sA[stage][aLdRow][k16 + aLdColOff]);
            moeLdMatrixX2(b0, b1, &sB[bLdRowHalf][bOff + k16 + bLdColOff]);
            moeMmaM16N8K16Bf16(acc, a0, a1, a2, a3, b0, b1);
        }
    };

    auto storePair = [&](int pos, int rowOffM, int r, int subValid, LongType c0, float u0, float g0, float u1, float g1) {
        if (r >= subValid || c0 >= hExp) return;
        const float v0 = kIsSwiGlu ? ((g0 / (1.0f + expf(-g0))) * u0) : moeApplyAct(u0, actKind, clampScale);
        const bool has1 = (c0 + 1 < hExp);
        const float v1 = has1 ? (kIsSwiGlu ? ((g1 / (1.0f + expf(-g1))) * u1) : moeApplyAct(u1, actKind, clampScale)) : 0.0f;
        const LongType rowIdx = interBf16 ? static_cast<LongType>(pos + rowOffM + r) : static_cast<LongType>(sortedSlots[pos + rowOffM + r]);
        const LongType rowOff = rowIdx * hExp + c0;
        if (interBf16) {
            uint16_t* dst16 = reinterpret_cast<uint16_t*>(interBuf) + rowOff;
            if (has1 && ((reinterpret_cast<uintptr_t>(dst16) & 3u) == 0u)) {
                *reinterpret_cast<uint32_t*>(dst16) = moePack2Bf16Bits(v0, v1);
            } else {
                dst16[0] = moeFloatToBf16Bits(v0);
                if (has1) dst16[1] = moeFloatToBf16Bits(v1);
            }
        } else {
            float* dstF = reinterpret_cast<float*>(interBuf) + rowOff;
            dstF[0] = v0;
            if (has1) dstF[1] = v1;
        }
    };

    auto storeFullTile = [&](int pos, int rowOffM, int subValid, const float uAcc[2][4], const float gAcc[2][4]) {
        const int r0 = warpM * 16 + group;
        const int r1 = r0 + 8;
        if (canCoalesceBf16) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int cLocal = warpN * 16 + nt * 8 + member * 2;
                const float v0 = kIsSwiGlu ? ((gAcc[nt][0] / (1.0f + expf(-gAcc[nt][0]))) * uAcc[nt][0]) : moeApplyAct(uAcc[nt][0], actKind, clampScale);
                const float v1 = kIsSwiGlu ? ((gAcc[nt][1] / (1.0f + expf(-gAcc[nt][1]))) * uAcc[nt][1]) : moeApplyAct(uAcc[nt][1], actKind, clampScale);
                const float v2 = kIsSwiGlu ? ((gAcc[nt][2] / (1.0f + expf(-gAcc[nt][2]))) * uAcc[nt][2]) : moeApplyAct(uAcc[nt][2], actKind, clampScale);
                const float v3 = kIsSwiGlu ? ((gAcc[nt][3] / (1.0f + expf(-gAcc[nt][3]))) * uAcc[nt][3]) : moeApplyAct(uAcc[nt][3], actKind, clampScale);
                *reinterpret_cast<uint32_t*>(&sA[0][r0][cLocal]) = moePack2Bf16Bits(v0, v1);
                *reinterpret_cast<uint32_t*>(&sA[0][r1][cLocal]) = moePack2Bf16Bits(v2, v3);
            }
            __syncthreads();
            const int rr = tid >> 2;
            const int cc = (tid & 3) << 3;
            if (rr < subValid) {
                uint16_t* dstRow = reinterpret_cast<uint16_t*>(interBuf)
                    + static_cast<LongType>(pos + rowOffM + rr) * hExp + blockN + cc;
                *reinterpret_cast<uint4*>(dstRow) = *reinterpret_cast<const uint4*>(&sA[0][rr][cc]);
            }
            __syncthreads();
        } else {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const LongType c0 = blockN + warpN * 16 + nt * 8 + member * 2;
                storePair(pos, rowOffM, r0, subValid, c0, uAcc[nt][0], gAcc[nt][0], uAcc[nt][1], gAcc[nt][1]);
                storePair(pos, rowOffM, r1, subValid, c0, uAcc[nt][2], gAcc[nt][2], uAcc[nt][3], gAcc[nt][3]);
            }
        }
    };

    if (tid < validT) {
        const int32_t sl = sortedSlots[pos + tid];
        sToks[tid] = static_cast<int32_t>(static_cast<uint32_t>(sl) / static_cast<uint32_t>(topK));
    }
    __syncthreads();

    if (validT <= MOE_TC_BM) {
        const bool halfM = (validT <= 16);
        const int activeM = halfM ? 16 : MOE_TC_BM;
        const int aLdRow = (halfM ? 0 : (warpM * 16)) + (lane & 15);
        float upAcc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        float gateAcc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

        for (LongType kBase = 0; kBase < dIn; kBase += MOE_TC_BK) {
            const int chunkLen = static_cast<int>((dIn - kBase < MOE_TC_BK) ? (dIn - kBase) : MOE_TC_BK);
            const int len0 = (chunkLen < MOE_TC_HALF_BK) ? chunkLen : MOE_TC_HALF_BK;
            const int len1 = chunkLen - MOE_TC_HALF_BK;
            const bool hasH1 = (len1 > 0);
            loadSBUp(kBase, chunkLen);
            loadSAHalfAsync(0, 0, validT, activeM, kBase, len0);
            if (hasH1) {
                loadSAHalfAsync(1, 0, validT, activeM, kBase + MOE_TC_HALF_BK, len1);
                moeCpAsyncWaitGroup_<1>();
            } else {
                moeCpAsyncWaitGroup_<0>();
            }
            __syncthreads();
            if (halfM) mmaHalfM(upAcc[0], 0, aLdRow, 0); else mmaFullHalf(upAcc, 0, 0);

            if (hasH1) {
                moeCpAsyncWaitGroup_<0>();
                __syncthreads();
                if (halfM) mmaHalfM(upAcc[0], 1, aLdRow, MOE_TC_HALF_BK); else mmaFullHalf(upAcc, 1, MOE_TC_HALF_BK);
            }
            __syncthreads();

            if constexpr (kIsSwiGlu) {
                // Both half 0 (sA[0]) and half 1 (sA[1]) are already resident in SMEM — zero Gate sA reloads!
                loadSBGate(kBase, chunkLen);
                __syncthreads();
                if (halfM) mmaHalfM(gateAcc[0], 0, aLdRow, 0); else mmaFullHalf(gateAcc, 0, 0);
                if (hasH1) {
                    if (halfM) mmaHalfM(gateAcc[0], 1, aLdRow, MOE_TC_HALF_BK); else mmaFullHalf(gateAcc, 1, MOE_TC_HALF_BK);
                }
                __syncthreads();
            }
        }

            if (halfM) {
                const int r0 = group;
                const int r1 = group + 8;
                if (canCoalesceBf16) {
                    const int cLocal = warp * 8 + member * 2;
                    const float v0 = kIsSwiGlu ? ((gateAcc[0][0] / (1.0f + expf(-gateAcc[0][0]))) * upAcc[0][0]) : moeApplyAct(upAcc[0][0], actKind, clampScale);
                    const float v1 = kIsSwiGlu ? ((gateAcc[0][1] / (1.0f + expf(-gateAcc[0][1]))) * upAcc[0][1]) : moeApplyAct(upAcc[0][1], actKind, clampScale);
                    const float v2 = kIsSwiGlu ? ((gateAcc[0][2] / (1.0f + expf(-gateAcc[0][2]))) * upAcc[0][2]) : moeApplyAct(upAcc[0][2], actKind, clampScale);
                    const float v3 = kIsSwiGlu ? ((gateAcc[0][3] / (1.0f + expf(-gateAcc[0][3]))) * upAcc[0][3]) : moeApplyAct(upAcc[0][3], actKind, clampScale);
                    *reinterpret_cast<uint32_t*>(&sA[0][r0][cLocal]) = moePack2Bf16Bits(v0, v1);
                    *reinterpret_cast<uint32_t*>(&sA[0][r1][cLocal]) = moePack2Bf16Bits(v2, v3);
                    __syncthreads();
                    const int rr = tid >> 2;
                    const int cc = (tid & 3) << 3;
                    if (rr < validT) {
                        uint16_t* dstRow = reinterpret_cast<uint16_t*>(interBuf)
                            + static_cast<LongType>(pos + rr) * hExp + blockN + cc;
                        *reinterpret_cast<uint4*>(dstRow) = *reinterpret_cast<const uint4*>(&sA[0][rr][cc]);
                    }
                    __syncthreads();
                } else {
                    const LongType c0 = blockN + warp * 8 + member * 2;
                    storePair(pos, 0, r0, validT, c0, upAcc[0][0], gateAcc[0][0], upAcc[0][1], gateAcc[0][1]);
                    storePair(pos, 0, r1, validT, c0, upAcc[0][2], gateAcc[0][2], upAcc[0][3], gateAcc[0][3]);
                }
            } else {
                storeFullTile(pos, 0, validT, upAcc, gateAcc);
            }
        } else if constexpr (kIsSwiGlu) {
            // 2-M-tile (33..64 tokens) two-stage cp.async pipelined snake-order weight & sA reuse
            float upAcc0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float upAcc1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float gateAcc0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float gateAcc1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            const int subValid1 = validT - MOE_TC_BM;

            for (LongType kBase = 0; kBase < dIn; kBase += MOE_TC_BK) {
                const int chunkLen = static_cast<int>((dIn - kBase < MOE_TC_BK) ? (dIn - kBase) : MOE_TC_BK);
                const int nHalves = (chunkLen > MOE_TC_HALF_BK) ? 2 : 1;
                loadSBUp(kBase, chunkLen);
                #pragma unroll 1
                for (int h = 0; h < nHalves; ++h) {
                    const int kh = h * MOE_TC_HALF_BK;
                    const int hLen = (chunkLen - kh < MOE_TC_HALF_BK) ? (chunkLen - kh) : MOE_TC_HALF_BK;
                    loadSAHalfAsync(0, 0, MOE_TC_BM, MOE_TC_BM, kBase + kh, hLen);
                    loadSAHalfAsync(1, MOE_TC_BM, subValid1, MOE_TC_BM, kBase + kh, hLen);
                    moeCpAsyncWaitGroup_<1>();
                    __syncthreads();
                    mmaFullHalf(upAcc0, 0, kh);
                    moeCpAsyncWaitGroup_<0>();
                    __syncthreads();
                    mmaFullHalf(upAcc1, 1, kh);
                    __syncthreads();
                }

                // Both sA[0] (M0, lastHalf) and sA[1] (M1, lastHalf) are ALREADY resident in SMEM!
                loadSBGate(kBase, chunkLen);
                #pragma unroll 1
                for (int hi = 0; hi < nHalves; ++hi) {
                    const int h = (nHalves - 1) - hi;
                    const int kh = h * MOE_TC_HALF_BK;
                    const int hLen = (chunkLen - kh < MOE_TC_HALF_BK) ? (chunkLen - kh) : MOE_TC_HALF_BK;
                    if (hi == 0) {
                        __syncthreads();
                        mmaFullHalf(gateAcc1, 1, kh);
                        mmaFullHalf(gateAcc0, 0, kh);
                        __syncthreads();
                    } else {
                        loadSAHalfAsync(0, 0, MOE_TC_BM, MOE_TC_BM, kBase + kh, hLen);
                        loadSAHalfAsync(1, MOE_TC_BM, subValid1, MOE_TC_BM, kBase + kh, hLen);
                        moeCpAsyncWaitGroup_<1>();
                        __syncthreads();
                        mmaFullHalf(gateAcc0, 0, kh);
                        moeCpAsyncWaitGroup_<0>();
                        __syncthreads();
                        mmaFullHalf(gateAcc1, 1, kh);
                        __syncthreads();
                    }
                }
            }

            storeFullTile(pos, 0, MOE_TC_BM, upAcc0, gateAcc0);
            storeFullTile(pos, MOE_TC_BM, subValid1, upAcc1, gateAcc1);
        } else if (validT <= MOE_TC_BM * 2) {
            float upAcc0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float upAcc1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            const float dummyGate[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            const int subValid1 = validT - MOE_TC_BM;

            for (LongType kBase = 0; kBase < dIn; kBase += MOE_TC_BK) {
                const int chunkLen = static_cast<int>((dIn - kBase < MOE_TC_BK) ? (dIn - kBase) : MOE_TC_BK);
                const int nHalves = (chunkLen > MOE_TC_HALF_BK) ? 2 : 1;
                loadSBUp(kBase, chunkLen);
                #pragma unroll 1
                for (int h = 0; h < nHalves; ++h) {
                    const int kh = h * MOE_TC_HALF_BK;
                    const int hLen = (chunkLen - kh < MOE_TC_HALF_BK) ? (chunkLen - kh) : MOE_TC_HALF_BK;
                    loadSAHalfAsync(0, 0, MOE_TC_BM, MOE_TC_BM, kBase + kh, hLen);
                    loadSAHalfAsync(1, MOE_TC_BM, subValid1, MOE_TC_BM, kBase + kh, hLen);
                    moeCpAsyncWaitGroup_<1>();
                    __syncthreads();
                    mmaFullHalf(upAcc0, 0, kh);
                    moeCpAsyncWaitGroup_<0>();
                    __syncthreads();
                    mmaFullHalf(upAcc1, 1, kh);
                    __syncthreads();
                }
            }

            storeFullTile(pos, 0, MOE_TC_BM, upAcc0, dummyGate);
            storeFullTile(pos, MOE_TC_BM, subValid1, upAcc1, dummyGate);
        } else {
            float upAcc0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float upAcc1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float upAcc2[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float upAcc3[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            const float dummyGate[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            const bool has3 = (validT > MOE_TC_BM * 3);
            const int subValid2 = has3 ? MOE_TC_BM : (validT - MOE_TC_BM * 2);
            const int subValid3 = has3 ? (validT - MOE_TC_BM * 3) : 0;

            for (LongType kBase = 0; kBase < dIn; kBase += MOE_TC_BK) {
                const int chunkLen = static_cast<int>((dIn - kBase < MOE_TC_BK) ? (dIn - kBase) : MOE_TC_BK);
                const int nHalves = (chunkLen > MOE_TC_HALF_BK) ? 2 : 1;
                loadSBUp(kBase, chunkLen);
                #pragma unroll 1
                for (int h = 0; h < nHalves; ++h) {
                    const int kh = h * MOE_TC_HALF_BK;
                    const int hLen = (chunkLen - kh < MOE_TC_HALF_BK) ? (chunkLen - kh) : MOE_TC_HALF_BK;
                    loadSAHalfAsync(0, 0, MOE_TC_BM, MOE_TC_BM, kBase + kh, hLen);
                    loadSAHalfAsync(1, MOE_TC_BM, MOE_TC_BM, MOE_TC_BM, kBase + kh, hLen);
                    moeCpAsyncWaitGroup_<1>();
                    __syncthreads();
                    mmaFullHalf(upAcc0, 0, kh);
                    __syncthreads();

                    loadSAHalfAsync(0, MOE_TC_BM * 2, subValid2, MOE_TC_BM, kBase + kh, hLen);
                    moeCpAsyncWaitGroup_<1>();
                    __syncthreads();
                    mmaFullHalf(upAcc1, 1, kh);

                    if (has3) {
                        __syncthreads();
                        loadSAHalfAsync(1, MOE_TC_BM * 3, subValid3, MOE_TC_BM, kBase + kh, hLen);
                        moeCpAsyncWaitGroup_<1>();
                        __syncthreads();
                        mmaFullHalf(upAcc2, 0, kh);
                        moeCpAsyncWaitGroup_<0>();
                        __syncthreads();
                        mmaFullHalf(upAcc3, 1, kh);
                        __syncthreads();
                    } else {
                        moeCpAsyncWaitGroup_<0>();
                        __syncthreads();
                        mmaFullHalf(upAcc2, 0, kh);
                        __syncthreads();
                    }
                }
            }

            storeFullTile(pos, 0, MOE_TC_BM, upAcc0, dummyGate);
            storeFullTile(pos, MOE_TC_BM, MOE_TC_BM, upAcc1, dummyGate);
            storeFullTile(pos, MOE_TC_BM * 2, subValid2, upAcc2, dummyGate);
            if (has3) {
                storeFullTile(pos, MOE_TC_BM * 3, subValid3, upAcc3, dummyGate);
            }
        }
#endif
}

template <int kQuant>
SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, 2) void moeGroupedDownExtPrefillTcKernelT(
    const void* __restrict__ interBuf,
    const uint8_t* __restrict__ wDown, int downTypeCode, LongType downRowBytes,
    const void* __restrict__ topkWeights, int wgtTypeCode,
    const int4* __restrict__ dnTiles,
    const int32_t* __restrict__ dnTileCount,
    const int32_t* __restrict__ sortedSlots,
    float* __restrict__ outF32,
    LongType dIn, LongType hExp, int topK, bool interBf16, bool swapGrid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // Round 169 + Round 172 + Round 173 + PR #34310 cp.async double-buffered pipeline:
    // Flat Split-M (1 CTA per (expert, mTile <= 128)) + 2-stage sA[2][32][136] (35.8KB SMEM -> 2 CTAs/SM
    // on sm_86/sm_89, 4 CTAs/SM on sm_80/sm_90) + cp.async weight staging & contiguous sorted interBuf loads.
    // swapGrid=(nTiles>=48): (tiles,nTiles) for wide dIn (Qwen4), (nTiles,tiles) for narrow dIn (NemoChonk).
    constexpr int kMaxM = MOE_TC_BM * 4;
    constexpr int kIq3GridWords = (kQuant == 17) ? 512 : ((kQuant == 14) ? 256 : 1);
    __shared__ __align__(16) uint16_t sA[2][MOE_TC_BM][MOE_TC_HALF_STRIDE];
    __shared__ __align__(16) uint16_t sB[MOE_TC_BN][MOE_TC_STRIDE];
    __shared__ int32_t sSlots[kMaxM];
    __shared__ int32_t sToks[kMaxM];
    __shared__ float sWgts[kMaxM];
    __shared__ uint32_t sIq3Grid[kIq3GridWords];

    const int ti = static_cast<int>(swapGrid ? blockIdx.x : blockIdx.y);
    if (ti >= __ldg(dnTileCount)) return;
    const int4 mt = __ldg(dnTiles + ti);
    const int e = mt.x;
    const int pos = mt.y;
    const int validT = mt.z;

    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (kQuant == 17) {
        for (int i = tid; i < 512; i += MOE_FFN_THREADS) {
            sIq3Grid[i] = static_cast<uint32_t>(kernelspec::ggml::device_tables::iq3s_grid[i]);
        }
    } else if constexpr (kQuant == 14) {
        for (int i = tid; i < 256; i += MOE_FFN_THREADS) {
            sIq3Grid[i] = static_cast<uint32_t>(kernelspec::ggml::device_tables::iq3xxs_grid[i]);
        }
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warpM = warp >> 1;
    const int warpN = warp & 1;
    const int group = lane >> 2;
    const int member = lane & 3;
    const int rInW = lane >> 4;
    const int cVec = lane & 15;
    const LongType blockN = static_cast<LongType>(swapGrid ? blockIdx.y : blockIdx.x) * MOE_TC_BN;

    const int aLdRowFull = warpM * 16 + (lane & 15);
    const int aLdColOff = (lane >> 4) * 8;
    const int bLdRowFull = warpN * 16 + ((lane >> 4) * 8) + (lane & 7);
    const int bLdRowHalf = warp * 8 + (lane & 7);
    const int bLdColOff = ((lane >> 3) & 1) * 8;

    auto loadSAHalfAsync = [&](int stage, int pos, int rowOffM, int subValid, int activeM, LongType hOff, int halfLen) {
        for (int r = warp * 2 + rInW; r < activeM; r += 8) {
            if (r < subValid) {
                const LongType rowIdx = interBf16
                    ? static_cast<LongType>(pos + rowOffM + r)
                    : static_cast<LongType>(sSlots[rowOffM + r]);
                const LongType rowOff = rowIdx * hExp + hOff;
                if (interBf16) {
                    const uint16_t* inRow16 = reinterpret_cast<const uint16_t*>(interBuf) + rowOff;
                    if (halfLen == MOE_TC_HALF_BK && (reinterpret_cast<uintptr_t>(inRow16) & 15u) == 0u) {
                        moeCpAsync16_(reinterpret_cast<uint4*>(sA[stage][r]) + cVec,
                                      reinterpret_cast<const uint4*>(inRow16) + cVec);
                    } else {
                        #pragma unroll
                        for (int c = cVec; c < MOE_TC_HALF_BK; c += 16) {
                            sA[stage][r][c] = (c < halfLen) ? __ldg(inRow16 + c) : 0u;
                        }
                    }
                } else {
                    const float* inRow = reinterpret_cast<const float*>(interBuf) + rowOff;
                    if (halfLen == MOE_TC_HALF_BK && (reinterpret_cast<uintptr_t>(inRow) & 15u) == 0u) {
                        const float4* inRow4 = reinterpret_cast<const float4*>(inRow);
                        uint32_t* dst32 = reinterpret_cast<uint32_t*>(sA[stage][r]);
                        const float4 v0 = __ldg(inRow4 + cVec);
                        const float4 v1 = __ldg(inRow4 + cVec + 16);
                        dst32[cVec * 2] = moePack2Bf16Bits(v0.x, v0.y);
                        dst32[cVec * 2 + 1] = moePack2Bf16Bits(v0.z, v0.w);
                        dst32[(cVec + 16) * 2] = moePack2Bf16Bits(v1.x, v1.y);
                        dst32[(cVec + 16) * 2 + 1] = moePack2Bf16Bits(v1.z, v1.w);
                    } else {
                        #pragma unroll
                        for (int c = cVec; c < MOE_TC_HALF_BK; c += 16) {
                            sA[stage][r][c] = (c < halfLen) ? moeFloatToBf16Bits(__ldg(inRow + c)) : 0u;
                        }
                    }
                }
            } else {
                reinterpret_cast<uint4*>(sA[stage][r])[cVec] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        moeCpAsyncCommit_();
    };

    auto loadSB = [&](LongType hBase, int chunkLen) {
        if constexpr (kQuant == -1) {
            for (int r = warp; r < MOE_TC_BN; r += MOE_FFN_WARPS) {
                const LongType d = blockN + r;
                if (d < dIn) {
                    const uint8_t* wRow = wDown + (static_cast<LongType>(e) * dIn + d) * downRowBytes;
                    moeDequantExtChunkToBf16T<kQuant>(wRow, downTypeCode, hBase, chunkLen, lane, sB[r], sIq3Grid);
                } else {
                    reinterpret_cast<uint4*>(sB[r])[lane] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            const int rBase = warp * 8;
            const LongType chunkByteOff = moeQuantChunkByteOffset<kQuant>(hBase);
            const int chunkByteCnt = moeQuantChunkByteCount<kQuant>(chunkLen);
            const uint8_t* wExpertBase = wDown + static_cast<LongType>(e) * dIn * downRowBytes;
            uint32_t headPack = 0u;
            #pragma unroll
            for (int ri = 0; ri < 8; ++ri) {
                const LongType d = blockN + rBase + ri;
                if (d < dIn) {
                    const int hd = moeStageRawBytesCpAsyncNoSync_(
                        sB[rBase + ri], wExpertBase + d * downRowBytes + chunkByteOff, chunkByteCnt, lane);
                    headPack |= (static_cast<uint32_t>(hd) & 15u) << (ri * 4);
                }
            }
            moeCpAsyncCommit_();
            moeCpAsyncWaitGroup_<0>();
            __syncwarp();
            #pragma unroll 1
            for (int ri = 0; ri < 8; ++ri) {
                const LongType d = blockN + rBase + ri;
                if (d < dIn) {
                    const int hd = static_cast<int>((headPack >> (ri * 4)) & 15u);
                    const uint8_t* raw = reinterpret_cast<const uint8_t*>(sB[rBase + ri]) + (16 - hd);
                    moeDequantStagedToBf16T<kQuant>(raw, chunkLen, lane, sB[rBase + ri], sIq3Grid);
                } else {
                    reinterpret_cast<uint4*>(sB[rBase + ri])[lane] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    };

    auto mmaFullHalf = [&](float acc[2][4], int stage, int bOff) {
        #pragma unroll
        for (int k16 = 0; k16 < MOE_TC_HALF_BK; k16 += 16) {
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            moeLdMatrixX4(a0, a1, a2, a3, &sA[stage][aLdRowFull][k16 + aLdColOff]);
            moeLdMatrixX4(b0, b1, b2, b3, &sB[bLdRowFull][bOff + k16 + bLdColOff]);
            moeMmaM16N8K16Bf16(acc[0], a0, a1, a2, a3, b0, b1);
            moeMmaM16N8K16Bf16(acc[1], a0, a1, a2, a3, b2, b3);
        }
    };

    auto mmaHalfM = [&](float acc[4], int stage, int aLdRow, int bOff) {
        #pragma unroll
        for (int k16 = 0; k16 < MOE_TC_HALF_BK; k16 += 16) {
            uint32_t a0, a1, a2, a3, b0, b1;
            moeLdMatrixX4(a0, a1, a2, a3, &sA[stage][aLdRow][k16 + aLdColOff]);
            moeLdMatrixX2(b0, b1, &sB[bLdRowHalf][bOff + k16 + bLdColOff]);
            moeMmaM16N8K16Bf16(acc, a0, a1, a2, a3, b0, b1);
        }
    };

    auto storeFullTile = [&](int rowOffM, int subValid, const float acc[2][4]) {
        const int r0 = warpM * 16 + group;
        const int r1 = r0 + 8;
        const bool ok0 = (r0 < subValid);
        const bool ok1 = (r1 < subValid);
        const LongType base0 = ok0 ? (static_cast<LongType>(sToks[rowOffM + r0]) * dIn) : 0;
        const LongType base1 = ok1 ? (static_cast<LongType>(sToks[rowOffM + r1]) * dIn) : 0;
        const float w0 = ok0 ? sWgts[rowOffM + r0] : 0.0f;
        const float w1 = ok1 ? sWgts[rowOffM + r1] : 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const LongType c0 = blockN + warpN * 16 + nt * 8 + member * 2;
            const LongType c1 = c0 + 1;
            if (ok0 && c0 < dIn) atomicAdd(outF32 + base0 + c0, w0 * acc[nt][0]);
            if (ok0 && c1 < dIn) atomicAdd(outF32 + base0 + c1, w0 * acc[nt][1]);
            if (ok1 && c0 < dIn) atomicAdd(outF32 + base1 + c0, w1 * acc[nt][2]);
            if (ok1 && c1 < dIn) atomicAdd(outF32 + base1 + c1, w1 * acc[nt][3]);
        }
    };

    if (tid < validT) {
        const int32_t sl = sortedSlots[pos + tid];
        sSlots[tid] = sl;
        sToks[tid] = static_cast<int32_t>(static_cast<uint32_t>(sl) / static_cast<uint32_t>(topK));
        sWgts[tid] = moeLoadFloat(topkWeights, wgtTypeCode, sl);
    }
    __syncthreads();

        if (validT <= MOE_TC_BM) {
            const bool halfM = (validT <= 16);
            const int activeM = halfM ? 16 : MOE_TC_BM;
            const int aLdRow = (halfM ? 0 : (warpM * 16)) + (lane & 15);
            float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

            for (LongType hBase = 0; hBase < hExp; hBase += MOE_TC_BK) {
                const int chunkLen = static_cast<int>((hExp - hBase < MOE_TC_BK) ? (hExp - hBase) : MOE_TC_BK);
                const int nHalves = (chunkLen > MOE_TC_HALF_BK) ? 2 : 1;
                loadSB(hBase, chunkLen);
                const int hLen0 = (chunkLen < MOE_TC_HALF_BK) ? chunkLen : MOE_TC_HALF_BK;
                loadSAHalfAsync(0, pos, 0, validT, activeM, hBase, hLen0);
                if (nHalves == 2) {
                    const int hLen1 = chunkLen - MOE_TC_HALF_BK;
                    loadSAHalfAsync(1, pos, 0, validT, activeM, hBase + MOE_TC_HALF_BK, hLen1);
                    moeCpAsyncWaitGroup_<1>();
                    __syncthreads();
                    if (halfM) mmaHalfM(acc[0], 0, aLdRow, 0); else mmaFullHalf(acc, 0, 0);
                    moeCpAsyncWaitGroup_<0>();
                    __syncthreads();
                    if (halfM) mmaHalfM(acc[0], 1, aLdRow, MOE_TC_HALF_BK); else mmaFullHalf(acc, 1, MOE_TC_HALF_BK);
                    __syncthreads();
                } else {
                    moeCpAsyncWaitGroup_<0>();
                    __syncthreads();
                    if (halfM) mmaHalfM(acc[0], 0, aLdRow, 0); else mmaFullHalf(acc, 0, 0);
                    __syncthreads();
                }
            }

            if (halfM) {
                const int r0 = group;
                const int r1 = group + 8;
                const LongType c0 = blockN + warp * 8 + member * 2;
                const LongType c1 = c0 + 1;
                if (r0 < validT && c0 < dIn) atomicAdd(outF32 + static_cast<LongType>(sToks[r0]) * dIn + c0, sWgts[r0] * acc[0][0]);
                if (r0 < validT && c1 < dIn) atomicAdd(outF32 + static_cast<LongType>(sToks[r0]) * dIn + c1, sWgts[r0] * acc[0][1]);
                if (r1 < validT && c0 < dIn) atomicAdd(outF32 + static_cast<LongType>(sToks[r1]) * dIn + c0, sWgts[r1] * acc[0][2]);
                if (r1 < validT && c1 < dIn) atomicAdd(outF32 + static_cast<LongType>(sToks[r1]) * dIn + c1, sWgts[r1] * acc[0][3]);
            } else {
                storeFullTile(0, validT, acc);
            }
        } else if (validT <= MOE_TC_BM * 2) {
            float acc0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float acc1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            const int subValid1 = validT - MOE_TC_BM;

            for (LongType hBase = 0; hBase < hExp; hBase += MOE_TC_BK) {
                const int chunkLen = static_cast<int>((hExp - hBase < MOE_TC_BK) ? (hExp - hBase) : MOE_TC_BK);
                const int nHalves = (chunkLen > MOE_TC_HALF_BK) ? 2 : 1;
                loadSB(hBase, chunkLen);
                #pragma unroll 1
                for (int h = 0; h < nHalves; ++h) {
                    const int kh = h * MOE_TC_HALF_BK;
                    const int hLen = (chunkLen - kh < MOE_TC_HALF_BK) ? (chunkLen - kh) : MOE_TC_HALF_BK;
                    loadSAHalfAsync(0, pos, 0, MOE_TC_BM, MOE_TC_BM, hBase + kh, hLen);
                    loadSAHalfAsync(1, pos, MOE_TC_BM, subValid1, MOE_TC_BM, hBase + kh, hLen);
                    moeCpAsyncWaitGroup_<1>();
                    __syncthreads();
                    mmaFullHalf(acc0, 0, kh);
                    moeCpAsyncWaitGroup_<0>();
                    __syncthreads();
                    mmaFullHalf(acc1, 1, kh);
                    __syncthreads();
                }
            }

            storeFullTile(0, MOE_TC_BM, acc0);
            storeFullTile(MOE_TC_BM, subValid1, acc1);
        } else {
            float acc0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float acc1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float acc2[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float acc3[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            const bool has3 = (validT > MOE_TC_BM * 3);
            const int subValid2 = has3 ? MOE_TC_BM : (validT - MOE_TC_BM * 2);
            const int subValid3 = has3 ? (validT - MOE_TC_BM * 3) : 0;

            for (LongType hBase = 0; hBase < hExp; hBase += MOE_TC_BK) {
                const int chunkLen = static_cast<int>((hExp - hBase < MOE_TC_BK) ? (hExp - hBase) : MOE_TC_BK);
                const int nHalves = (chunkLen > MOE_TC_HALF_BK) ? 2 : 1;
                loadSB(hBase, chunkLen);
                #pragma unroll 1
                for (int h = 0; h < nHalves; ++h) {
                    const int kh = h * MOE_TC_HALF_BK;
                    const int hLen = (chunkLen - kh < MOE_TC_HALF_BK) ? (chunkLen - kh) : MOE_TC_HALF_BK;
                    loadSAHalfAsync(0, pos, 0, MOE_TC_BM, MOE_TC_BM, hBase + kh, hLen);
                    loadSAHalfAsync(1, pos, MOE_TC_BM, MOE_TC_BM, MOE_TC_BM, hBase + kh, hLen);
                    moeCpAsyncWaitGroup_<1>();
                    __syncthreads();
                    mmaFullHalf(acc0, 0, kh);
                    __syncthreads();

                    loadSAHalfAsync(0, pos, MOE_TC_BM * 2, subValid2, MOE_TC_BM, hBase + kh, hLen);
                    moeCpAsyncWaitGroup_<1>();
                    __syncthreads();
                    mmaFullHalf(acc1, 1, kh);
                    __syncthreads();

                    if (has3) {
                        loadSAHalfAsync(1, pos, MOE_TC_BM * 3, subValid3, MOE_TC_BM, hBase + kh, hLen);
                        moeCpAsyncWaitGroup_<1>();
                        __syncthreads();
                        mmaFullHalf(acc2, 0, kh);
                        moeCpAsyncWaitGroup_<0>();
                        __syncthreads();
                        mmaFullHalf(acc3, 1, kh);
                        __syncthreads();
                    } else {
                        moeCpAsyncWaitGroup_<0>();
                        __syncthreads();
                        mmaFullHalf(acc2, 0, kh);
                        __syncthreads();
                    }
                }
            }

            storeFullTile(0, MOE_TC_BM, acc0);
            storeFullTile(MOE_TC_BM, MOE_TC_BM, acc1);
            storeFullTile(MOE_TC_BM * 2, subValid2, acc2);
            if (has3) {
                storeFullTile(MOE_TC_BM * 3, subValid3, acc3);
            }
        }
#endif
}

// Round 169: Specialized Contiguous-Raw MXFP4 Prefill Up TC kernel for dIn <= 768 (e.g. NemoChonk dIn=768, hExp=4096).
// Loads all <=32 x upRowBytes (<=13,056B) ONCE via 128-thread contiguous LDG.128 outside the pos loop (zero weight
// DRAM re-reads even on >128-token hot experts!), dequantizes 128 K-elems at a time from sRaw -> sB with all 32 lanes
// active and zero __syncwarp() barriers, fits 3 CTAs/SM (31KB SMEM), and writes coalesced STG.128 to sorted interBuf.
SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, 3) void moeGroupedUpMxfp4ContigRawTcKernel(
    const void* __restrict__ xBuf, int xTypeCode,
    const uint8_t* __restrict__ wUp, LongType upRowBytes,
    const int32_t* __restrict__ expertOffsets,
    const int32_t* __restrict__ sortedSlots,
    void* __restrict__ interBuf,
    LongType dIn, LongType hExp, int topK,
    int actKind, float clampScale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kMaxM = MOE_TC_BM * 4;
    __shared__ __align__(16) uint8_t sRaw[32 * 408 + 32]; // 13,088 B (supports upRowBytes <= 408 -> dIn <= 768)
    __shared__ __align__(16) uint16_t sA[MOE_TC_BM][MOE_TC_HALF_STRIDE]; // 8,704 B
    __shared__ __align__(16) uint16_t sB[MOE_TC_BN][MOE_TC_HALF_STRIDE]; // 8,704 B
    __shared__ int32_t sToks[kMaxM];                                     //   512 B -> 31,008 B (3 CTAs/SM!)

    const int e = static_cast<int>(blockIdx.x);
    const int start = expertOffsets[e];
    const int end = expertOffsets[e + 1];
    if (start >= end) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warpM = warp >> 1;
    const int warpN = warp & 1;
    const int group = lane >> 2;
    const int member = lane & 3;
    const int rInW = lane >> 4;
    const int l16 = lane & 15;
    const int bLocal = l16 >> 2;
    const int sub = l16 & 3;
    const int j0 = sub << 2;
    const LongType blockN = static_cast<LongType>(blockIdx.y) * MOE_TC_BN;
    const int rowsInTile = (hExp - blockN < MOE_TC_BN) ? static_cast<int>(hExp - blockN) : MOE_TC_BN;
    if (rowsInTile <= 0) return;

    // 100% zero-OOB 128-thread contiguous LDG.128 staging of the entire [rowsInTile x upRowBytes] tile ONCE per CTA!
    const uint8_t* tileBase = wUp + (static_cast<LongType>(e) * hExp + blockN) * upRowBytes;
    const int totalBytes = rowsInTile * static_cast<int>(upRowBytes);
    const uintptr_t baseAddr = reinterpret_cast<uintptr_t>(tileBase);
    const uintptr_t first16 = (baseAddr + 15u) & ~static_cast<uintptr_t>(15u);
    const int head = (first16 <= baseAddr + static_cast<uintptr_t>(totalBytes))
        ? static_cast<int>(first16 - baseAddr) : totalBytes;
    const int nVec16 = (totalBytes - head) >> 4;
    uint4* dstU4 = reinterpret_cast<uint4*>(sRaw);
    for (int v = tid; v < nVec16; v += MOE_FFN_THREADS) {
        dstU4[1 + v] = __ldg(reinterpret_cast<const uint4*>(first16) + v);
    }
    if (tid < head) {
        sRaw[(16 - head) + tid] = __ldg(tileBase + tid);
    }
    const int tailOff = head + (nVec16 << 4);
    const int tailLen = totalBytes - tailOff;
    if (tid < tailLen) {
        sRaw[16 + (nVec16 << 4) + tid] = __ldg(tileBase + tailOff + tid);
    }
    const uint8_t* rawBase = sRaw + (16 - head);
    const int rowStrideBytes = static_cast<int>(upRowBytes);
    const bool canCoalesceBf16 = (rowsInTile == MOE_TC_BN) && ((hExp & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(interBuf) & 15u) == 0u);

    const int aLdRowFull = warpM * 16 + (lane & 15);
    const int aLdColOff = (lane >> 4) * 8;
    const int bLdRowFull = warpN * 16 + ((lane >> 4) * 8) + (lane & 7);
    const int bLdRowHalf = warp * 8 + (lane & 7);
    const int bLdColOff = ((lane >> 3) & 1) * 8;

    auto dequant128 = [&](int k) {
        const int kByteOff = (k >> 5) * 17;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int r = warp * 8 + step * 2 + rInW;
            if (r < rowsInTile) {
                const uint8_t* blk = rawBase + r * rowStrideBytes + kByteOff + bLocal * 17;
                const float d = moeGgmlMxfp4HalfScale(blk[0]);
                const uint32_t p4 = moeReadSmemU32Branchless(blk + 1 + j0);
                const uint2 pLo = make_uint2(
                    moePack2Bf16Bits(moeGgmlMxfp4Lut(p4 & 0x0Fu) * d, moeGgmlMxfp4Lut((p4 >> 8) & 0x0Fu) * d),
                    moePack2Bf16Bits(moeGgmlMxfp4Lut((p4 >> 16) & 0x0Fu) * d, moeGgmlMxfp4Lut((p4 >> 24) & 0x0Fu) * d));
                const uint2 pHi = make_uint2(
                    moePack2Bf16Bits(moeGgmlMxfp4Lut((p4 >> 4) & 0x0Fu) * d, moeGgmlMxfp4Lut((p4 >> 12) & 0x0Fu) * d),
                    moePack2Bf16Bits(moeGgmlMxfp4Lut((p4 >> 20) & 0x0Fu) * d, moeGgmlMxfp4Lut(p4 >> 28) * d));
                uint2* dstU2 = reinterpret_cast<uint2*>(sB[r]);
                const int u2Base = bLocal << 3;
                dstU2[u2Base + sub] = pLo;
                dstU2[u2Base + 4 + sub] = pHi;
            } else {
                reinterpret_cast<uint4*>(sB[r])[l16] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto loadSA = [&](int rowOffM, int subValid, int activeM, int k) {
        for (int r = warp * 2 + rInW; r < activeM; r += 8) {
            if (r < subValid) {
                const LongType rowOff = static_cast<LongType>(sToks[rowOffM + r]) * dIn + k;
                if (xTypeCode == 2) {
                    const uint16_t* xRow = reinterpret_cast<const uint16_t*>(xBuf) + rowOff;
                    if ((reinterpret_cast<uintptr_t>(xRow) & 15u) == 0u) {
                        reinterpret_cast<uint4*>(sA[r])[l16] = __ldg(reinterpret_cast<const uint4*>(xRow) + l16);
                    } else {
                        #pragma unroll
                        for (int c = l16; c < MOE_TC_HALF_BK; c += 16) {
                            sA[r][c] = __ldg(xRow + c);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int c = l16; c < MOE_TC_HALF_BK; c += 16) {
                        sA[r][c] = moeFloatToBf16Bits(moeLoadFloat(xBuf, xTypeCode, rowOff + c));
                    }
                }
            } else {
                reinterpret_cast<uint4*>(sA[r])[l16] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto mma128Full = [&](float acc[2][4]) {
        #pragma unroll
        for (int k16 = 0; k16 < MOE_TC_HALF_BK; k16 += 16) {
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            moeLdMatrixX4(a0, a1, a2, a3, &sA[aLdRowFull][k16 + aLdColOff]);
            moeLdMatrixX4(b0, b1, b2, b3, &sB[bLdRowFull][k16 + bLdColOff]);
            moeMmaM16N8K16Bf16(acc[0], a0, a1, a2, a3, b0, b1);
            moeMmaM16N8K16Bf16(acc[1], a0, a1, a2, a3, b2, b3);
        }
    };

    auto mma128HalfM = [&](float acc[4], int aLdRow) {
        #pragma unroll
        for (int k16 = 0; k16 < MOE_TC_HALF_BK; k16 += 16) {
            uint32_t a0, a1, a2, a3, b0, b1;
            moeLdMatrixX4(a0, a1, a2, a3, &sA[aLdRow][k16 + aLdColOff]);
            moeLdMatrixX2(b0, b1, &sB[bLdRowHalf][k16 + bLdColOff]);
            moeMmaM16N8K16Bf16(acc, a0, a1, a2, a3, b0, b1);
        }
    };

    auto storeFullTile = [&](int pos, int rowOffM, int subValid, const float uAcc[2][4]) {
        const int r0 = warpM * 16 + group;
        const int r1 = r0 + 8;
        if (canCoalesceBf16) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int cLocal = warpN * 16 + nt * 8 + member * 2;
                *reinterpret_cast<uint32_t*>(&sA[r0][cLocal]) = moePack2Bf16Bits(
                    moeApplyAct(uAcc[nt][0], actKind, clampScale), moeApplyAct(uAcc[nt][1], actKind, clampScale));
                *reinterpret_cast<uint32_t*>(&sA[r1][cLocal]) = moePack2Bf16Bits(
                    moeApplyAct(uAcc[nt][2], actKind, clampScale), moeApplyAct(uAcc[nt][3], actKind, clampScale));
            }
            __syncthreads();
            const int rr = tid >> 2;
            const int cc = (tid & 3) << 3;
            if (rr < subValid) {
                uint16_t* dstRow = reinterpret_cast<uint16_t*>(interBuf)
                    + static_cast<LongType>(pos + rowOffM + rr) * hExp + blockN + cc;
                *reinterpret_cast<uint4*>(dstRow) = *reinterpret_cast<const uint4*>(&sA[rr][cc]);
            }
            __syncthreads();
        } else {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const LongType c0 = blockN + warpN * 16 + nt * 8 + member * 2;
                const bool has1 = (c0 + 1 < hExp);
                if (r0 < subValid && c0 < hExp) {
                    uint16_t* dst16 = reinterpret_cast<uint16_t*>(interBuf)
                        + static_cast<LongType>(pos + rowOffM + r0) * hExp + c0;
                    const float v0 = moeApplyAct(uAcc[nt][0], actKind, clampScale);
                    const float v1 = has1 ? moeApplyAct(uAcc[nt][1], actKind, clampScale) : 0.0f;
                    if (has1 && ((reinterpret_cast<uintptr_t>(dst16) & 3u) == 0u)) {
                        *reinterpret_cast<uint32_t*>(dst16) = moePack2Bf16Bits(v0, v1);
                    } else {
                        dst16[0] = moeFloatToBf16Bits(v0);
                        if (has1) dst16[1] = moeFloatToBf16Bits(v1);
                    }
                }
                if (r1 < subValid && c0 < hExp) {
                    uint16_t* dst16 = reinterpret_cast<uint16_t*>(interBuf)
                        + static_cast<LongType>(pos + rowOffM + r1) * hExp + c0;
                    const float v2 = moeApplyAct(uAcc[nt][2], actKind, clampScale);
                    const float v3 = has1 ? moeApplyAct(uAcc[nt][3], actKind, clampScale) : 0.0f;
                    if (has1 && ((reinterpret_cast<uintptr_t>(dst16) & 3u) == 0u)) {
                        *reinterpret_cast<uint32_t*>(dst16) = moePack2Bf16Bits(v2, v3);
                    } else {
                        dst16[0] = moeFloatToBf16Bits(v2);
                        if (has1) dst16[1] = moeFloatToBf16Bits(v3);
                    }
                }
            }
        }
    };

    const int dInInt = static_cast<int>(dIn);
    for (int pos = start; pos < end; pos += kMaxM) {
        const int validT = (end - pos < kMaxM) ? (end - pos) : kMaxM;
        if (tid < validT) {
            sToks[tid] = static_cast<int32_t>(static_cast<LongType>(sortedSlots[pos + tid]) / topK);
        }
        __syncthreads();

        if (validT <= MOE_TC_BM) {
            const bool halfM = (validT <= 16);
            const int activeM = halfM ? 16 : MOE_TC_BM;
            const int aLdRow = (halfM ? 0 : (warpM * 16)) + (lane & 15);
            float acc0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            #pragma unroll 1
            for (int k = 0; k < dInInt; k += MOE_TC_HALF_BK) {
                dequant128(k);
                loadSA(0, validT, activeM, k);
                __syncthreads();
                if (halfM) mma128HalfM(acc0[0], aLdRow); else mma128Full(acc0);
                __syncthreads();
            }
            if (halfM) {
                const int r0 = group;
                const int r1 = group + 8;
                if (canCoalesceBf16) {
                    const int cLocal = warp * 8 + member * 2;
                    *reinterpret_cast<uint32_t*>(&sA[r0][cLocal]) = moePack2Bf16Bits(
                        moeApplyAct(acc0[0][0], actKind, clampScale), moeApplyAct(acc0[0][1], actKind, clampScale));
                    *reinterpret_cast<uint32_t*>(&sA[r1][cLocal]) = moePack2Bf16Bits(
                        moeApplyAct(acc0[0][2], actKind, clampScale), moeApplyAct(acc0[0][3], actKind, clampScale));
                    __syncthreads();
                    const int rr = tid >> 2;
                    const int cc = (tid & 3) << 3;
                    if (rr < validT) {
                        uint16_t* dstRow = reinterpret_cast<uint16_t*>(interBuf)
                            + static_cast<LongType>(pos + rr) * hExp + blockN + cc;
                        *reinterpret_cast<uint4*>(dstRow) = *reinterpret_cast<const uint4*>(&sA[rr][cc]);
                    }
                    __syncthreads();
                } else {
                    const LongType c0 = blockN + warp * 8 + member * 2;
                    const bool has1 = (c0 + 1 < hExp);
                    if (r0 < validT && c0 < hExp) {
                        uint16_t* dst16 = reinterpret_cast<uint16_t*>(interBuf) + static_cast<LongType>(pos + r0) * hExp + c0;
                        dst16[0] = moeFloatToBf16Bits(moeApplyAct(acc0[0][0], actKind, clampScale));
                        if (has1) dst16[1] = moeFloatToBf16Bits(moeApplyAct(acc0[0][1], actKind, clampScale));
                    }
                    if (r1 < validT && c0 < hExp) {
                        uint16_t* dst16 = reinterpret_cast<uint16_t*>(interBuf) + static_cast<LongType>(pos + r1) * hExp + c0;
                        dst16[0] = moeFloatToBf16Bits(moeApplyAct(acc0[0][2], actKind, clampScale));
                        if (has1) dst16[1] = moeFloatToBf16Bits(moeApplyAct(acc0[0][3], actKind, clampScale));
                    }
                }
            } else {
                storeFullTile(pos, 0, validT, acc0);
            }
        } else if (validT <= MOE_TC_BM * 2) {
            float acc0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float acc1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            const int subValid1 = validT - MOE_TC_BM;
            #pragma unroll 1
            for (int k = 0; k < dInInt; k += MOE_TC_HALF_BK) {
                dequant128(k);
                loadSA(0, MOE_TC_BM, MOE_TC_BM, k);
                __syncthreads();
                mma128Full(acc0);
                __syncthreads();
                loadSA(MOE_TC_BM, subValid1, MOE_TC_BM, k);
                __syncthreads();
                mma128Full(acc1);
                __syncthreads();
            }
            storeFullTile(pos, 0, MOE_TC_BM, acc0);
            storeFullTile(pos, MOE_TC_BM, subValid1, acc1);
        } else {
            float acc0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float acc1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float acc2[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float acc3[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            const bool has3 = (validT > MOE_TC_BM * 3);
            const int subValid2 = has3 ? MOE_TC_BM : (validT - MOE_TC_BM * 2);
            const int subValid3 = has3 ? (validT - MOE_TC_BM * 3) : 0;
            #pragma unroll 1
            for (int k = 0; k < dInInt; k += MOE_TC_HALF_BK) {
                dequant128(k);
                loadSA(0, MOE_TC_BM, MOE_TC_BM, k);
                __syncthreads();
                mma128Full(acc0);
                __syncthreads();
                loadSA(MOE_TC_BM, MOE_TC_BM, MOE_TC_BM, k);
                __syncthreads();
                mma128Full(acc1);
                __syncthreads();
                loadSA(MOE_TC_BM * 2, subValid2, MOE_TC_BM, k);
                __syncthreads();
                mma128Full(acc2);
                __syncthreads();
                if (has3) {
                    loadSA(MOE_TC_BM * 3, subValid3, MOE_TC_BM, k);
                    __syncthreads();
                    mma128Full(acc3);
                    __syncthreads();
                }
            }
            storeFullTile(pos, 0, MOE_TC_BM, acc0);
            storeFullTile(pos, MOE_TC_BM, MOE_TC_BM, acc1);
            storeFullTile(pos, MOE_TC_BM * 2, subValid2, acc2);
            if (has3) storeFullTile(pos, MOE_TC_BM * 3, subValid3, acc3);
        }
        __syncthreads();
    }
#endif
}

// Round 169: Specialized 512-elem sRaw-staged MXFP4 Prefill Down TC kernel (hExp multiple of 512, sorted BF16 interBuf).
// Stages 512 K-elems (272B/row) via zero-OOB pure LDG.128 into sRaw[32][288] (9.2KB) + sA[32][136] + sB[32][136] = 27.6KB
// (3 CTAs/SM, STACK:0), dequantizing 4x128 from sRaw -> sB with all 32 lanes active and zero __syncwarp() barriers!
SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, 3) void moeGroupedDownMxfp4Sraw512TcKernel(
    const void* __restrict__ interBuf,
    const uint8_t* __restrict__ wDown, const uint8_t* __restrict__ wDownEnd, LongType downRowBytes,
    const void* __restrict__ topkWeights, int wgtTypeCode,
    const int4* __restrict__ dnTiles,
    const int32_t* __restrict__ dnTileCount,
    const int32_t* __restrict__ sortedSlots,
    float* __restrict__ outF32,
    LongType dIn, LongType hExp, int topK, bool swapGrid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kMaxM = MOE_TC_BM * 4;
    __shared__ __align__(16) uint8_t sRaw[MOE_TC_BN][288];               // 9,216 B (>= ceil((15+272)/16)*16 = 288B)
    __shared__ __align__(16) uint16_t sA[MOE_TC_BM][MOE_TC_HALF_STRIDE]; // 8,704 B
    __shared__ __align__(16) uint16_t sB[MOE_TC_BN][MOE_TC_HALF_STRIDE]; // 8,704 B
    __shared__ int32_t sToks[kMaxM];
    __shared__ float sWgts[kMaxM];                                       // Total = 27,648 B -> 3 CTAs/SM!

    const int ti = static_cast<int>(swapGrid ? blockIdx.x : blockIdx.y);
    if (ti >= __ldg(dnTileCount)) return;
    const int4 mt = __ldg(dnTiles + ti);
    const int e = mt.x;
    const int pos = mt.y;
    const int validT = mt.z;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warpM = warp >> 1;
    const int warpN = warp & 1;
    const int group = lane >> 2;
    const int member = lane & 3;
    const int rInW = lane >> 4;
    const int l16 = lane & 15;
    const int bLocal = l16 >> 2;
    const int sub = l16 & 3;
    const int j0 = sub << 2;
    const LongType blockN = static_cast<LongType>(swapGrid ? blockIdx.y : blockIdx.x) * MOE_TC_BN;
    const uint8_t* wE = wDown + static_cast<LongType>(e) * dIn * downRowBytes;

    const int aLdRowFull = warpM * 16 + (lane & 15);
    const int aLdColOff = (lane >> 4) * 8;
    const int bLdRowFull = warpN * 16 + ((lane >> 4) * 8) + (lane & 7);
    const int bLdRowHalf = warp * 8 + (lane & 7);
    const int bLdColOff = ((lane >> 3) & 1) * 8;

    auto stage512 = [&](LongType hBase, uint32_t& offPack) {
        const int rBase = warp * 8;
        const LongType byteOff = (hBase >> 5) * 17;
        offPack = 0u;
        #pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            const LongType d = blockN + rBase + ri;
            if (d < dIn) {
                const uint8_t* src = wE + d * downRowBytes + byteOff;
                const uintptr_t sAddr = reinterpret_cast<uintptr_t>(src);
                const uintptr_t base16 = sAddr & ~static_cast<uintptr_t>(15u);
                const int off = static_cast<int>(sAddr - base16);
                const int nVec16 = (off + 272 + 15) >> 4;
                if (reinterpret_cast<const uint8_t*>(base16) + (nVec16 << 4) <= wDownEnd) {
                    if (lane < nVec16) {
                        reinterpret_cast<uint4*>(sRaw[rBase + ri])[lane] =
                            __ldg(reinterpret_cast<const uint4*>(base16) + lane);
                    }
                    offPack |= (static_cast<uint32_t>(off) & 15u) << (ri * 4);
                } else {
                    // Safe zero-OOB fallback for the very last 15B of the tensor
                    const int hd = moeStageRawBytesInPlaceNoSync(
                        reinterpret_cast<uint16_t*>(sRaw[rBase + ri]), src, 272, lane);
                    offPack |= (static_cast<uint32_t>((16 - hd) & 15) << (ri * 4));
                }
            }
        }
        __syncwarp();
    };

    auto dequant128FromRaw = [&](int sub128, uint32_t offPack) {
        const int rBase = warp * 8;
        const int subOff = sub128 * 68;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int ri = step * 2 + rInW;
            const int r = rBase + ri;
            if (blockN + r < dIn) {
                const int off = static_cast<int>((offPack >> (ri * 4)) & 15u);
                const uint8_t* blk = sRaw[r] + off + subOff + bLocal * 17;
                const float d = moeGgmlMxfp4HalfScale(blk[0]);
                const uint32_t p4 = moeReadSmemU32Branchless(blk + 1 + j0);
                const uint2 pLo = make_uint2(
                    moePack2Bf16Bits(moeGgmlMxfp4Lut(p4 & 0x0Fu) * d, moeGgmlMxfp4Lut((p4 >> 8) & 0x0Fu) * d),
                    moePack2Bf16Bits(moeGgmlMxfp4Lut((p4 >> 16) & 0x0Fu) * d, moeGgmlMxfp4Lut((p4 >> 24) & 0x0Fu) * d));
                const uint2 pHi = make_uint2(
                    moePack2Bf16Bits(moeGgmlMxfp4Lut((p4 >> 4) & 0x0Fu) * d, moeGgmlMxfp4Lut((p4 >> 12) & 0x0Fu) * d),
                    moePack2Bf16Bits(moeGgmlMxfp4Lut((p4 >> 20) & 0x0Fu) * d, moeGgmlMxfp4Lut(p4 >> 28) * d));
                uint2* dstU2 = reinterpret_cast<uint2*>(sB[r]);
                const int u2Base = bLocal << 3;
                dstU2[u2Base + sub] = pLo;
                dstU2[u2Base + 4 + sub] = pHi;
            } else {
                reinterpret_cast<uint4*>(sB[r])[l16] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto loadSA = [&](int pos, int rowOffM, int subValid, int activeM, LongType hOff) {
        for (int r = warp * 2 + rInW; r < activeM; r += 8) {
            if (r < subValid) {
                const uint16_t* inRow16 = reinterpret_cast<const uint16_t*>(interBuf)
                    + static_cast<LongType>(pos + rowOffM + r) * hExp + hOff;
                reinterpret_cast<uint4*>(sA[r])[l16] = __ldg(reinterpret_cast<const uint4*>(inRow16) + l16);
            } else {
                reinterpret_cast<uint4*>(sA[r])[l16] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto mma128Full = [&](float acc[2][4]) {
        #pragma unroll
        for (int k16 = 0; k16 < MOE_TC_HALF_BK; k16 += 16) {
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            moeLdMatrixX4(a0, a1, a2, a3, &sA[aLdRowFull][k16 + aLdColOff]);
            moeLdMatrixX4(b0, b1, b2, b3, &sB[bLdRowFull][k16 + bLdColOff]);
            moeMmaM16N8K16Bf16(acc[0], a0, a1, a2, a3, b0, b1);
            moeMmaM16N8K16Bf16(acc[1], a0, a1, a2, a3, b2, b3);
        }
    };

    auto mma128HalfM = [&](float acc[4], int aLdRow) {
        #pragma unroll
        for (int k16 = 0; k16 < MOE_TC_HALF_BK; k16 += 16) {
            uint32_t a0, a1, a2, a3, b0, b1;
            moeLdMatrixX4(a0, a1, a2, a3, &sA[aLdRow][k16 + aLdColOff]);
            moeLdMatrixX2(b0, b1, &sB[bLdRowHalf][k16 + bLdColOff]);
            moeMmaM16N8K16Bf16(acc, a0, a1, a2, a3, b0, b1);
        }
    };

    auto storeFullTile = [&](int rowOffM, int subValid, const float acc[2][4]) {
        const int r0 = warpM * 16 + group;
        const int r1 = r0 + 8;
        const bool ok0 = (r0 < subValid);
        const bool ok1 = (r1 < subValid);
        const LongType base0 = ok0 ? (static_cast<LongType>(sToks[rowOffM + r0]) * dIn) : 0;
        const LongType base1 = ok1 ? (static_cast<LongType>(sToks[rowOffM + r1]) * dIn) : 0;
        const float w0 = ok0 ? sWgts[rowOffM + r0] : 0.0f;
        const float w1 = ok1 ? sWgts[rowOffM + r1] : 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const LongType c0 = blockN + warpN * 16 + nt * 8 + member * 2;
            const LongType c1 = c0 + 1;
            if (ok0 && c0 < dIn) atomicAdd(outF32 + base0 + c0, w0 * acc[nt][0]);
            if (ok0 && c1 < dIn) atomicAdd(outF32 + base0 + c1, w0 * acc[nt][1]);
            if (ok1 && c0 < dIn) atomicAdd(outF32 + base1 + c0, w1 * acc[nt][2]);
            if (ok1 && c1 < dIn) atomicAdd(outF32 + base1 + c1, w1 * acc[nt][3]);
        }
    };

    if (tid < validT) {
        const int32_t sl = sortedSlots[pos + tid];
        sToks[tid] = static_cast<int32_t>(static_cast<uint32_t>(sl) / static_cast<uint32_t>(topK));
        sWgts[tid] = moeLoadFloat(topkWeights, wgtTypeCode, sl);
    }
    __syncthreads();

        if (validT <= MOE_TC_BM) {
            const bool halfM = (validT <= 16);
            const int activeM = halfM ? 16 : MOE_TC_BM;
            const int aLdRow = (halfM ? 0 : (warpM * 16)) + (lane & 15);
            float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            for (LongType hBase = 0; hBase < hExp; hBase += 512) {
                uint32_t offPack;
                stage512(hBase, offPack);
                #pragma unroll 1
                for (int s = 0; s < 4; ++s) {
                    dequant128FromRaw(s, offPack);
                    loadSA(pos, 0, validT, activeM, hBase + s * MOE_TC_HALF_BK);
                    __syncthreads();
                    if (halfM) mma128HalfM(acc[0], aLdRow); else mma128Full(acc);
                    __syncthreads();
                }
            }
            if (halfM) {
                const int r0 = group;
                const int r1 = group + 8;
                const LongType c0 = blockN + warp * 8 + member * 2;
                const LongType c1 = c0 + 1;
                if (r0 < validT && c0 < dIn) atomicAdd(outF32 + static_cast<LongType>(sToks[r0]) * dIn + c0, sWgts[r0] * acc[0][0]);
                if (r0 < validT && c1 < dIn) atomicAdd(outF32 + static_cast<LongType>(sToks[r0]) * dIn + c1, sWgts[r0] * acc[0][1]);
                if (r1 < validT && c0 < dIn) atomicAdd(outF32 + static_cast<LongType>(sToks[r1]) * dIn + c0, sWgts[r1] * acc[0][2]);
                if (r1 < validT && c1 < dIn) atomicAdd(outF32 + static_cast<LongType>(sToks[r1]) * dIn + c1, sWgts[r1] * acc[0][3]);
            } else {
                storeFullTile(0, validT, acc);
            }
        } else if (validT <= MOE_TC_BM * 2) {
            float acc0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float acc1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            const int subValid1 = validT - MOE_TC_BM;
            for (LongType hBase = 0; hBase < hExp; hBase += 512) {
                uint32_t offPack;
                stage512(hBase, offPack);
                #pragma unroll 1
                for (int s = 0; s < 4; ++s) {
                    const LongType hk = hBase + s * MOE_TC_HALF_BK;
                    dequant128FromRaw(s, offPack);
                    loadSA(pos, 0, MOE_TC_BM, MOE_TC_BM, hk);
                    __syncthreads();
                    mma128Full(acc0);
                    __syncthreads();
                    loadSA(pos, MOE_TC_BM, subValid1, MOE_TC_BM, hk);
                    __syncthreads();
                    mma128Full(acc1);
                    __syncthreads();
                }
            }
            storeFullTile(0, MOE_TC_BM, acc0);
            storeFullTile(MOE_TC_BM, subValid1, acc1);
        } else {
            float acc0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float acc1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float acc2[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float acc3[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            const bool has3 = (validT > MOE_TC_BM * 3);
            const int subValid2 = has3 ? MOE_TC_BM : (validT - MOE_TC_BM * 2);
            const int subValid3 = has3 ? (validT - MOE_TC_BM * 3) : 0;
            for (LongType hBase = 0; hBase < hExp; hBase += 512) {
                uint32_t offPack;
                stage512(hBase, offPack);
                #pragma unroll 1
                for (int s = 0; s < 4; ++s) {
                    const LongType hk = hBase + s * MOE_TC_HALF_BK;
                    dequant128FromRaw(s, offPack);
                    loadSA(pos, 0, MOE_TC_BM, MOE_TC_BM, hk);
                    __syncthreads();
                    mma128Full(acc0);
                    __syncthreads();
                    loadSA(pos, MOE_TC_BM, MOE_TC_BM, MOE_TC_BM, hk);
                    __syncthreads();
                    mma128Full(acc1);
                    __syncthreads();
                    loadSA(pos, MOE_TC_BM * 2, subValid2, MOE_TC_BM, hk);
                    __syncthreads();
                    mma128Full(acc2);
                    __syncthreads();
                    if (has3) {
                        loadSA(pos, MOE_TC_BM * 3, subValid3, MOE_TC_BM, hk);
                        __syncthreads();
                        mma128Full(acc3);
                        __syncthreads();
                    }
                }
            }
            storeFullTile(0, MOE_TC_BM, acc0);
            storeFullTile(MOE_TC_BM, MOE_TC_BM, acc1);
            storeFullTile(MOE_TC_BM * 2, subValid2, acc2);
            if (has3) storeFullTile(MOE_TC_BM * 3, subValid3, acc3);
        }
#endif
}

template <typename KernelT>
static void moeSetMaxSmemCarveoutOnce(KernelT kernel) {
    static const bool done = [&]() {
        (void)cudaFuncSetAttribute(
            reinterpret_cast<const void*>(kernel),
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared);
        (void)cudaGetLastError();
        return true;
    }();
    (void)done;
}

// Round 177: Split-Scale MXFP4 (PackMxfp4RoutedExperts: U8 [E,hExp,dIn/2] + UE8M0 [E,hExp,dIn/32])
// Contiguous-Raw Prefill Up Tensor Core kernel (dIn <= 768, dIn % 128 == 0, sorted BF16 interBuf).
// Stages entire [<=32 x dIn/2] packed weights + [<=32 x dIn/32] scales ONCE per CTA via pure 16B-aligned
// LDG.128, dequantizes 128 K-elems -> sB with hardware e2m1x2 -> single uint4 STS.128 (30,976 B -> 3 CTAs/SM, STACK:0)!
SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, 3) void moeGroupedUpSplitMxfp4ContigRawTcKernel(
    const void* __restrict__ xBuf, int xTypeCode,
    const uint8_t* __restrict__ wUp,
    const uint8_t* __restrict__ wUpScale,
    const int32_t* __restrict__ expertOffsets,
    const int32_t* __restrict__ sortedSlots,
    void* __restrict__ interBf16,
    LongType dIn, LongType hExp, int topK,
    int actKind, float clampScale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kMaxM = MOE_TC_BM * 4;
    __shared__ __align__(16) uint8_t sRawW[MOE_TC_BN][384];               // 12,288 B (dIn <= 768)
    __shared__ __align__(16) uint8_t sRawS[MOE_TC_BN][24];                //    768 B
    __shared__ __align__(16) uint16_t sA[MOE_TC_BM][MOE_TC_HALF_STRIDE];  //  8,704 B
    __shared__ __align__(16) uint16_t sB[MOE_TC_BN][MOE_TC_HALF_STRIDE];  //  8,704 B
    __shared__ int32_t sToks[kMaxM];                                      //    512 B -> 30,976 B (3 CTAs/SM!)

    const int e = static_cast<int>(blockIdx.x);
    const int start = expertOffsets[e];
    const int end = expertOffsets[e + 1];
    if (start >= end) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warpM = warp >> 1;
    const int warpN = warp & 1;
    const int group = lane >> 2;
    const int member = lane & 3;
    const int rInW = lane >> 4;
    const int l16 = lane & 15;
    const int bLocal = l16 >> 2;
    const int sub = l16 & 3;

    const LongType blockN = static_cast<LongType>(blockIdx.y) * MOE_TC_BN;
    const int rowsInTile = (hExp - blockN < MOE_TC_BN) ? static_cast<int>(hExp - blockN) : MOE_TC_BN;
    if (rowsInTile <= 0) return;

    const int packedStride = static_cast<int>(dIn >> 1);
    const int scaleStride = static_cast<int>(dIn >> 5);
    const uint8_t* wTileBase = wUp + (static_cast<LongType>(e) * hExp + blockN) * packedStride;
    const uint8_t* sTileBase = wUpScale + (static_cast<LongType>(e) * hExp + blockN) * scaleStride;

    const int vecsPerRow = packedStride >> 4;
    const int totalVecs = rowsInTile * vecsPerRow;
    for (int v = tid; v < totalVecs; v += MOE_FFN_THREADS) {
        const int r = v / vecsPerRow;
        const int c = v - r * vecsPerRow;
        reinterpret_cast<uint4*>(sRawW[r])[c] = __ldg(reinterpret_cast<const uint4*>(wTileBase + r * packedStride) + c);
    }
    const int totalScales = rowsInTile * scaleStride;
    for (int i = tid; i < totalScales; i += MOE_FFN_THREADS) {
        const int r = i / scaleStride;
        const int c = i - r * scaleStride;
        sRawS[r][c] = __ldg(sTileBase + r * scaleStride + c);
    }

    const bool canCoalesceBf16 = (rowsInTile == MOE_TC_BN) && ((hExp & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(interBf16) & 15u) == 0u);
    const int aLdRowFull = warpM * 16 + (lane & 15);
    const int aLdColOff = (lane >> 4) * 8;
    const int bLdRowFull = warpN * 16 + ((lane >> 4) * 8) + (lane & 7);
    const int bLdRowHalf = warp * 8 + (lane & 7);
    const int bLdColOff = ((lane >> 3) & 1) * 8;

    auto dequant128 = [&](int k) {
        const int kWOff = k >> 1;
        const int kSOff = k >> 5;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int r = warp * 8 + step * 2 + rInW;
            if (r < rowsInTile) {
                const uint32_t p4 = reinterpret_cast<const uint32_t*>(sRawW[r] + kWOff + (bLocal << 4))[sub];
                float extra = 1.0f;
                float sc = moeMxfp4BlockScale(sRawS[r][kSOff + bLocal], extra);
                if (extra != 1.0f) sc *= extra;
                const float2 f0 = moeDecodeE2m1Byte(p4 & 0xFFu);
                const float2 f1 = moeDecodeE2m1Byte((p4 >> 8) & 0xFFu);
                const float2 f2 = moeDecodeE2m1Byte((p4 >> 16) & 0xFFu);
                const float2 f3 = moeDecodeE2m1Byte(p4 >> 24);
                reinterpret_cast<uint4*>(sB[r])[l16] = make_uint4(
                    moePack2Bf16Bits(f0.x * sc, f0.y * sc),
                    moePack2Bf16Bits(f1.x * sc, f1.y * sc),
                    moePack2Bf16Bits(f2.x * sc, f2.y * sc),
                    moePack2Bf16Bits(f3.x * sc, f3.y * sc));
            } else {
                reinterpret_cast<uint4*>(sB[r])[l16] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto loadSA = [&](int rowOffM, int subValid, int activeM, int k) {
        for (int r = warp * 2 + rInW; r < activeM; r += 8) {
            if (r < subValid) {
                const LongType rowOff = static_cast<LongType>(sToks[rowOffM + r]) * dIn + k;
                if (xTypeCode == 2) {
                    const uint16_t* xRow = reinterpret_cast<const uint16_t*>(xBuf) + rowOff;
                    if ((reinterpret_cast<uintptr_t>(xRow) & 15u) == 0u) {
                        reinterpret_cast<uint4*>(sA[r])[l16] = __ldg(reinterpret_cast<const uint4*>(xRow) + l16);
                    } else {
                        #pragma unroll
                        for (int c = l16; c < MOE_TC_HALF_BK; c += 16) {
                            sA[r][c] = __ldg(xRow + c);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int c = l16; c < MOE_TC_HALF_BK; c += 16) {
                        sA[r][c] = moeFloatToBf16Bits(moeLoadFloat(xBuf, xTypeCode, rowOff + c));
                    }
                }
            } else {
                reinterpret_cast<uint4*>(sA[r])[l16] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto mma128Full = [&](float acc[2][4]) {
        #pragma unroll
        for (int k16 = 0; k16 < MOE_TC_HALF_BK; k16 += 16) {
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            moeLdMatrixX4(a0, a1, a2, a3, &sA[aLdRowFull][k16 + aLdColOff]);
            moeLdMatrixX4(b0, b1, b2, b3, &sB[bLdRowFull][k16 + bLdColOff]);
            moeMmaM16N8K16Bf16(acc[0], a0, a1, a2, a3, b0, b1);
            moeMmaM16N8K16Bf16(acc[1], a0, a1, a2, a3, b2, b3);
        }
    };

    auto mma128HalfM = [&](float acc[4], int aLdRow) {
        #pragma unroll
        for (int k16 = 0; k16 < MOE_TC_HALF_BK; k16 += 16) {
            uint32_t a0, a1, a2, a3, b0, b1;
            moeLdMatrixX4(a0, a1, a2, a3, &sA[aLdRow][k16 + aLdColOff]);
            moeLdMatrixX2(b0, b1, &sB[bLdRowHalf][k16 + bLdColOff]);
            moeMmaM16N8K16Bf16(acc, a0, a1, a2, a3, b0, b1);
        }
    };

    auto storeFullTile = [&](int pos, int rowOffM, int subValid, const float uAcc[2][4]) {
        const int r0 = warpM * 16 + group;
        const int r1 = r0 + 8;
        if (canCoalesceBf16) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int cLocal = warpN * 16 + nt * 8 + member * 2;
                *reinterpret_cast<uint32_t*>(&sA[r0][cLocal]) = moePack2Bf16Bits(
                    moeApplyAct(uAcc[nt][0], actKind, clampScale), moeApplyAct(uAcc[nt][1], actKind, clampScale));
                *reinterpret_cast<uint32_t*>(&sA[r1][cLocal]) = moePack2Bf16Bits(
                    moeApplyAct(uAcc[nt][2], actKind, clampScale), moeApplyAct(uAcc[nt][3], actKind, clampScale));
            }
            __syncthreads();
            const int rr = tid >> 2;
            const int cc = (tid & 3) << 3;
            if (rr < subValid) {
                uint16_t* dstRow = reinterpret_cast<uint16_t*>(interBf16)
                    + static_cast<LongType>(pos + rowOffM + rr) * hExp + blockN + cc;
                *reinterpret_cast<uint4*>(dstRow) = *reinterpret_cast<const uint4*>(&sA[rr][cc]);
            }
            __syncthreads();
        } else {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const LongType c0 = blockN + warpN * 16 + nt * 8 + member * 2;
                const bool has1 = (c0 + 1 < hExp);
                if (r0 < subValid && c0 < hExp) {
                    uint16_t* dst16 = reinterpret_cast<uint16_t*>(interBf16)
                        + static_cast<LongType>(pos + rowOffM + r0) * hExp + c0;
                    dst16[0] = moeFloatToBf16Bits(moeApplyAct(uAcc[nt][0], actKind, clampScale));
                    if (has1) dst16[1] = moeFloatToBf16Bits(moeApplyAct(uAcc[nt][1], actKind, clampScale));
                }
                if (r1 < subValid && c0 < hExp) {
                    uint16_t* dst16 = reinterpret_cast<uint16_t*>(interBf16)
                        + static_cast<LongType>(pos + rowOffM + r1) * hExp + c0;
                    dst16[0] = moeFloatToBf16Bits(moeApplyAct(uAcc[nt][2], actKind, clampScale));
                    if (has1) dst16[1] = moeFloatToBf16Bits(moeApplyAct(uAcc[nt][3], actKind, clampScale));
                }
            }
        }
    };

    const int dInInt = static_cast<int>(dIn);
    for (int pos = start; pos < end; pos += kMaxM) {
        const int validT = (end - pos < kMaxM) ? (end - pos) : kMaxM;
        if (tid < validT) {
            sToks[tid] = static_cast<int32_t>(static_cast<uint32_t>(sortedSlots[pos + tid]) / static_cast<uint32_t>(topK));
        }
        __syncthreads();

        if (validT <= MOE_TC_BM) {
            const bool halfM = (validT <= 16);
            const int activeM = halfM ? 16 : MOE_TC_BM;
            const int aLdRow = (halfM ? 0 : (warpM * 16)) + (lane & 15);
            float acc0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            #pragma unroll 1
            for (int k = 0; k < dInInt; k += MOE_TC_HALF_BK) {
                dequant128(k);
                loadSA(0, validT, activeM, k);
                __syncthreads();
                if (halfM) mma128HalfM(acc0[0], aLdRow); else mma128Full(acc0);
                __syncthreads();
            }
            if (halfM) {
                const int r0 = group;
                const int r1 = group + 8;
                if (canCoalesceBf16) {
                    const int cLocal = warp * 8 + member * 2;
                    *reinterpret_cast<uint32_t*>(&sA[r0][cLocal]) = moePack2Bf16Bits(
                        moeApplyAct(acc0[0][0], actKind, clampScale), moeApplyAct(acc0[0][1], actKind, clampScale));
                    *reinterpret_cast<uint32_t*>(&sA[r1][cLocal]) = moePack2Bf16Bits(
                        moeApplyAct(acc0[0][2], actKind, clampScale), moeApplyAct(acc0[0][3], actKind, clampScale));
                    __syncthreads();
                    const int rr = tid >> 2;
                    const int cc = (tid & 3) << 3;
                    if (rr < validT) {
                        uint16_t* dstRow = reinterpret_cast<uint16_t*>(interBf16)
                            + static_cast<LongType>(pos + rr) * hExp + blockN + cc;
                        *reinterpret_cast<uint4*>(dstRow) = *reinterpret_cast<const uint4*>(&sA[rr][cc]);
                    }
                    __syncthreads();
                } else {
                    const LongType c0 = blockN + warp * 8 + member * 2;
                    const bool has1 = (c0 + 1 < hExp);
                    if (r0 < validT && c0 < hExp) {
                        uint16_t* dst16 = reinterpret_cast<uint16_t*>(interBf16) + static_cast<LongType>(pos + r0) * hExp + c0;
                        dst16[0] = moeFloatToBf16Bits(moeApplyAct(acc0[0][0], actKind, clampScale));
                        if (has1) dst16[1] = moeFloatToBf16Bits(moeApplyAct(acc0[0][1], actKind, clampScale));
                    }
                    if (r1 < validT && c0 < hExp) {
                        uint16_t* dst16 = reinterpret_cast<uint16_t*>(interBf16) + static_cast<LongType>(pos + r1) * hExp + c0;
                        dst16[0] = moeFloatToBf16Bits(moeApplyAct(acc0[0][2], actKind, clampScale));
                        if (has1) dst16[1] = moeFloatToBf16Bits(moeApplyAct(acc0[0][3], actKind, clampScale));
                    }
                }
            } else {
                storeFullTile(pos, 0, validT, acc0);
            }
        } else if (validT <= MOE_TC_BM * 2) {
            float acc0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float acc1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            const int subValid1 = validT - MOE_TC_BM;
            #pragma unroll 1
            for (int k = 0; k < dInInt; k += MOE_TC_HALF_BK) {
                dequant128(k);
                loadSA(0, MOE_TC_BM, MOE_TC_BM, k);
                __syncthreads();
                mma128Full(acc0);
                __syncthreads();
                loadSA(MOE_TC_BM, subValid1, MOE_TC_BM, k);
                __syncthreads();
                mma128Full(acc1);
                __syncthreads();
            }
            storeFullTile(pos, 0, MOE_TC_BM, acc0);
            storeFullTile(pos, MOE_TC_BM, subValid1, acc1);
        } else {
            float acc0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float acc1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float acc2[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float acc3[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            const bool has3 = (validT > MOE_TC_BM * 3);
            const int subValid2 = has3 ? MOE_TC_BM : (validT - MOE_TC_BM * 2);
            const int subValid3 = has3 ? (validT - MOE_TC_BM * 3) : 0;
            #pragma unroll 1
            for (int k = 0; k < dInInt; k += MOE_TC_HALF_BK) {
                dequant128(k);
                loadSA(0, MOE_TC_BM, MOE_TC_BM, k);
                __syncthreads();
                mma128Full(acc0);
                __syncthreads();
                loadSA(MOE_TC_BM, MOE_TC_BM, MOE_TC_BM, k);
                __syncthreads();
                mma128Full(acc1);
                __syncthreads();
                loadSA(MOE_TC_BM * 2, subValid2, MOE_TC_BM, k);
                __syncthreads();
                mma128Full(acc2);
                __syncthreads();
                if (has3) {
                    loadSA(MOE_TC_BM * 3, subValid3, MOE_TC_BM, k);
                    __syncthreads();
                    mma128Full(acc3);
                    __syncthreads();
                }
            }
            storeFullTile(pos, 0, MOE_TC_BM, acc0);
            storeFullTile(pos, MOE_TC_BM, MOE_TC_BM, acc1);
            storeFullTile(pos, MOE_TC_BM * 2, subValid2, acc2);
            if (has3) storeFullTile(pos, MOE_TC_BM * 3, subValid3, acc3);
        }
        __syncthreads();
    }
#endif
}

// Round 177: Split-Scale MXFP4 512-elem sRaw-staged Prefill Down Tensor Core kernel
// (hExp multiple of 512, Flat Split-M descriptors dnTiles/dnTileCount, sorted BF16 interBf16).
// Stages 512 K-elems (256B packed + 16B UE8M0 scales per row) via 100% aligned uint4 LDG.128 -> 27,136 B SMEM (3 CTAs/SM, STACK:0)!
SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, 3) void moeGroupedDownSplitMxfp4Sraw512TcKernel(
    const void* __restrict__ interBf16,
    const uint8_t* __restrict__ wDown,
    const uint8_t* __restrict__ wDownScale,
    const void* __restrict__ topkWeights, int wgtTypeCode,
    const int4* __restrict__ dnTiles,
    const int32_t* __restrict__ dnTileCount,
    const int32_t* __restrict__ sortedSlots,
    float* __restrict__ outF32,
    LongType dIn, LongType hExp, int topK, bool swapGrid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kMaxM = MOE_TC_BM * 4;
    __shared__ __align__(16) uint8_t sRawW[MOE_TC_BN][256];               //  8,192 B (512 elems packed)
    __shared__ __align__(16) uint8_t sRawS[MOE_TC_BN][16];                //    512 B (16 UE8M0 scales)
    __shared__ __align__(16) uint16_t sA[MOE_TC_BM][MOE_TC_HALF_STRIDE];  //  8,704 B
    __shared__ __align__(16) uint16_t sB[MOE_TC_BN][MOE_TC_HALF_STRIDE];  //  8,704 B
    __shared__ int32_t sToks[kMaxM];                                      //    512 B
    __shared__ float sWgts[kMaxM];                                        //    512 B -> 27,136 B (3 CTAs/SM!)

    const int ti = static_cast<int>(swapGrid ? blockIdx.x : blockIdx.y);
    if (ti >= __ldg(dnTileCount)) return;
    const int4 mt = __ldg(dnTiles + ti);
    const int e = mt.x;
    const int pos = mt.y;
    const int validT = mt.z;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warpM = warp >> 1;
    const int warpN = warp & 1;
    const int group = lane >> 2;
    const int member = lane & 3;
    const int rInW = lane >> 4;
    const int l16 = lane & 15;
    const int bLocal = l16 >> 2;
    const int sub = l16 & 3;

    const LongType blockN = static_cast<LongType>(swapGrid ? blockIdx.y : blockIdx.x) * MOE_TC_BN;
    const LongType packedStride = hExp >> 1;
    const LongType scaleStride = hExp >> 5;
    const uint8_t* wE = wDown + static_cast<LongType>(e) * dIn * packedStride;
    const uint8_t* sE = wDownScale + static_cast<LongType>(e) * dIn * scaleStride;

    const int aLdRowFull = warpM * 16 + (lane & 15);
    const int aLdColOff = (lane >> 4) * 8;
    const int bLdRowFull = warpN * 16 + ((lane >> 4) * 8) + (lane & 7);
    const int bLdRowHalf = warp * 8 + (lane & 7);
    const int bLdColOff = ((lane >> 3) & 1) * 8;

    auto stage512 = [&](LongType hBase) {
        const int rBase = warp * 8;
        const LongType wOff = hBase >> 1;
        const LongType sOff = hBase >> 5;
        #pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            const LongType d = blockN + rBase + ri;
            if (d < dIn) {
                if (lane < 16) {
                    reinterpret_cast<uint4*>(sRawW[rBase + ri])[lane] =
                        __ldg(reinterpret_cast<const uint4*>(wE + d * packedStride + wOff) + lane);
                } else if (lane == 16) {
                    *reinterpret_cast<uint4*>(sRawS[rBase + ri]) =
                        __ldg(reinterpret_cast<const uint4*>(sE + d * scaleStride + sOff));
                }
            }
        }
        __syncwarp();
    };

    auto dequant128FromRaw = [&](int sub128) {
        const int rBase = warp * 8;
        const int subWOff = sub128 * 64;
        const int subSOff = sub128 * 4;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int ri = step * 2 + rInW;
            const int r = rBase + ri;
            if (blockN + r < dIn) {
                const uint32_t p4 = reinterpret_cast<const uint32_t*>(sRawW[r] + subWOff + (bLocal << 4))[sub];
                float extra = 1.0f;
                float sc = moeMxfp4BlockScale(sRawS[r][subSOff + bLocal], extra);
                if (extra != 1.0f) sc *= extra;
                const float2 f0 = moeDecodeE2m1Byte(p4 & 0xFFu);
                const float2 f1 = moeDecodeE2m1Byte((p4 >> 8) & 0xFFu);
                const float2 f2 = moeDecodeE2m1Byte((p4 >> 16) & 0xFFu);
                const float2 f3 = moeDecodeE2m1Byte(p4 >> 24);
                reinterpret_cast<uint4*>(sB[r])[l16] = make_uint4(
                    moePack2Bf16Bits(f0.x * sc, f0.y * sc),
                    moePack2Bf16Bits(f1.x * sc, f1.y * sc),
                    moePack2Bf16Bits(f2.x * sc, f2.y * sc),
                    moePack2Bf16Bits(f3.x * sc, f3.y * sc));
            } else {
                reinterpret_cast<uint4*>(sB[r])[l16] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto loadSA = [&](int rowOffM, int subValid, int activeM, LongType hOff) {
        for (int r = warp * 2 + rInW; r < activeM; r += 8) {
            if (r < subValid) {
                const uint16_t* inRow16 = reinterpret_cast<const uint16_t*>(interBf16)
                    + static_cast<LongType>(pos + rowOffM + r) * hExp + hOff;
                reinterpret_cast<uint4*>(sA[r])[l16] = __ldg(reinterpret_cast<const uint4*>(inRow16) + l16);
            } else {
                reinterpret_cast<uint4*>(sA[r])[l16] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto mma128Full = [&](float acc[2][4]) {
        #pragma unroll
        for (int k16 = 0; k16 < MOE_TC_HALF_BK; k16 += 16) {
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            moeLdMatrixX4(a0, a1, a2, a3, &sA[aLdRowFull][k16 + aLdColOff]);
            moeLdMatrixX4(b0, b1, b2, b3, &sB[bLdRowFull][k16 + bLdColOff]);
            moeMmaM16N8K16Bf16(acc[0], a0, a1, a2, a3, b0, b1);
            moeMmaM16N8K16Bf16(acc[1], a0, a1, a2, a3, b2, b3);
        }
    };

    auto mma128HalfM = [&](float acc[4], int aLdRow) {
        #pragma unroll
        for (int k16 = 0; k16 < MOE_TC_HALF_BK; k16 += 16) {
            uint32_t a0, a1, a2, a3, b0, b1;
            moeLdMatrixX4(a0, a1, a2, a3, &sA[aLdRow][k16 + aLdColOff]);
            moeLdMatrixX2(b0, b1, &sB[bLdRowHalf][k16 + bLdColOff]);
            moeMmaM16N8K16Bf16(acc, a0, a1, a2, a3, b0, b1);
        }
    };

    auto storeFullTile = [&](int rowOffM, int subValid, const float acc[2][4]) {
        const int r0 = warpM * 16 + group;
        const int r1 = r0 + 8;
        const bool ok0 = (r0 < subValid);
        const bool ok1 = (r1 < subValid);
        const LongType base0 = ok0 ? (static_cast<LongType>(sToks[rowOffM + r0]) * dIn) : 0;
        const LongType base1 = ok1 ? (static_cast<LongType>(sToks[rowOffM + r1]) * dIn) : 0;
        const float w0 = ok0 ? sWgts[rowOffM + r0] : 0.0f;
        const float w1 = ok1 ? sWgts[rowOffM + r1] : 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const LongType c0 = blockN + warpN * 16 + nt * 8 + member * 2;
            const LongType c1 = c0 + 1;
            if (ok0 && c0 < dIn) atomicAdd(outF32 + base0 + c0, w0 * acc[nt][0]);
            if (ok0 && c1 < dIn) atomicAdd(outF32 + base0 + c1, w0 * acc[nt][1]);
            if (ok1 && c0 < dIn) atomicAdd(outF32 + base1 + c0, w1 * acc[nt][2]);
            if (ok1 && c1 < dIn) atomicAdd(outF32 + base1 + c1, w1 * acc[nt][3]);
        }
    };

    if (tid < validT) {
        const int32_t sl = sortedSlots[pos + tid];
        sToks[tid] = static_cast<int32_t>(static_cast<uint32_t>(sl) / static_cast<uint32_t>(topK));
        sWgts[tid] = moeLoadFloat(topkWeights, wgtTypeCode, sl);
    }
    __syncthreads();

    if (validT <= MOE_TC_BM) {
        const bool halfM = (validT <= 16);
        const int activeM = halfM ? 16 : MOE_TC_BM;
        const int aLdRow = (halfM ? 0 : (warpM * 16)) + (lane & 15);
        float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        for (LongType hBase = 0; hBase < hExp; hBase += 512) {
            stage512(hBase);
            #pragma unroll 1
            for (int s = 0; s < 4; ++s) {
                dequant128FromRaw(s);
                loadSA(0, validT, activeM, hBase + s * MOE_TC_HALF_BK);
                __syncthreads();
                if (halfM) mma128HalfM(acc[0], aLdRow); else mma128Full(acc);
                __syncthreads();
            }
        }
        if (halfM) {
            const int r0 = group;
            const int r1 = group + 8;
            const LongType c0 = blockN + warp * 8 + member * 2;
            const LongType c1 = c0 + 1;
            if (r0 < validT && c0 < dIn) atomicAdd(outF32 + static_cast<LongType>(sToks[r0]) * dIn + c0, sWgts[r0] * acc[0][0]);
            if (r0 < validT && c1 < dIn) atomicAdd(outF32 + static_cast<LongType>(sToks[r0]) * dIn + c1, sWgts[r0] * acc[0][1]);
            if (r1 < validT && c0 < dIn) atomicAdd(outF32 + static_cast<LongType>(sToks[r1]) * dIn + c0, sWgts[r1] * acc[0][2]);
            if (r1 < validT && c1 < dIn) atomicAdd(outF32 + static_cast<LongType>(sToks[r1]) * dIn + c1, sWgts[r1] * acc[0][3]);
        } else {
            storeFullTile(0, validT, acc);
        }
    } else if (validT <= MOE_TC_BM * 2) {
        float acc0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        float acc1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        const int subValid1 = validT - MOE_TC_BM;
        for (LongType hBase = 0; hBase < hExp; hBase += 512) {
            stage512(hBase);
            #pragma unroll 1
            for (int s = 0; s < 4; ++s) {
                const LongType hOff = hBase + s * MOE_TC_HALF_BK;
                dequant128FromRaw(s);
                loadSA(0, MOE_TC_BM, MOE_TC_BM, hOff);
                __syncthreads();
                mma128Full(acc0);
                __syncthreads();
                loadSA(MOE_TC_BM, subValid1, MOE_TC_BM, hOff);
                __syncthreads();
                mma128Full(acc1);
                __syncthreads();
            }
        }
        storeFullTile(0, MOE_TC_BM, acc0);
        storeFullTile(MOE_TC_BM, subValid1, acc1);
    } else {
        float acc0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        float acc1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        float acc2[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        float acc3[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        const bool has3 = (validT > MOE_TC_BM * 3);
        const int subValid2 = has3 ? MOE_TC_BM : (validT - MOE_TC_BM * 2);
        const int subValid3 = has3 ? (validT - MOE_TC_BM * 3) : 0;
        for (LongType hBase = 0; hBase < hExp; hBase += 512) {
            stage512(hBase);
            #pragma unroll 1
            for (int s = 0; s < 4; ++s) {
                const LongType hOff = hBase + s * MOE_TC_HALF_BK;
                dequant128FromRaw(s);
                loadSA(0, MOE_TC_BM, MOE_TC_BM, hOff);
                __syncthreads();
                mma128Full(acc0);
                __syncthreads();
                loadSA(MOE_TC_BM, MOE_TC_BM, MOE_TC_BM, hOff);
                __syncthreads();
                mma128Full(acc1);
                __syncthreads();
                loadSA(MOE_TC_BM * 2, subValid2, MOE_TC_BM, hOff);
                __syncthreads();
                mma128Full(acc2);
                __syncthreads();
                if (has3) {
                    loadSA(MOE_TC_BM * 3, subValid3, MOE_TC_BM, hOff);
                    __syncthreads();
                    mma128Full(acc3);
                    __syncthreads();
                }
            }
        }
        storeFullTile(0, MOE_TC_BM, acc0);
        storeFullTile(MOE_TC_BM, MOE_TC_BM, acc1);
        storeFullTile(MOE_TC_BM * 2, subValid2, acc2);
        if (has3) storeFullTile(MOE_TC_BM * 3, subValid3, acc3);
    }
#endif
}

static void launchMoeGroupedSplitMxfp4TcPrefill_(
    cudaStream_t stream,
    const void* xBuf, int xTypeCode,
    const uint8_t* wUp, const uint8_t* wUpScale,
    const uint8_t* wDown, const uint8_t* wDownScale,
    const void* wgtBuf, int wgtTypeCode,
    const int32_t* expertOffsets,
    const int4* dnTiles, const int32_t* dnTileCount, int maxDnTiles,
    const int32_t* sortedSlots,
    void* interBf16, float* outF32,
    LongType numExperts, LongType dIn, LongType hExp, int topK,
    int actKind, float clampScale) {
    const unsigned int upNTiles = static_cast<unsigned int>((hExp + MOE_TC_BN - 1) / MOE_TC_BN);
    const dim3 upGrid(static_cast<unsigned int>(numExperts), upNTiles);
    moeSetMaxSmemCarveoutOnce(moeGroupedUpSplitMxfp4ContigRawTcKernel);
    moeGroupedUpSplitMxfp4ContigRawTcKernel<<<upGrid, MOE_FFN_THREADS, 0, stream>>>(
        xBuf, xTypeCode, wUp, wUpScale, expertOffsets, sortedSlots,
        interBf16, dIn, hExp, topK, actKind, clampScale);

    const unsigned int dnNTiles = static_cast<unsigned int>((dIn + MOE_TC_BN - 1) / MOE_TC_BN);
    const bool swapDownGrid = (dnNTiles >= 48u);
    const dim3 dnGrid = swapDownGrid
        ? dim3(static_cast<unsigned int>(maxDnTiles), dnNTiles)
        : dim3(dnNTiles, static_cast<unsigned int>(maxDnTiles));
    moeSetMaxSmemCarveoutOnce(moeGroupedDownSplitMxfp4Sraw512TcKernel);
    moeGroupedDownSplitMxfp4Sraw512TcKernel<<<dnGrid, MOE_FFN_THREADS, 0, stream>>>(
        interBf16, wDown, wDownScale, wgtBuf, wgtTypeCode,
        dnTiles, dnTileCount, sortedSlots, outF32, dIn, hExp, topK, swapDownGrid);
}

template <bool kIsSwiGlu>
static void launchMoeGroupedUpExtPrefillTc_(
    int dispatchKey, dim3 grid, cudaStream_t stream,
    const void* xBuf, int xTypeCode,
    const uint8_t* wGateBuf, int gateTypeCode, LongType gateRowBytes,
    const uint8_t* wUpBuf, int upTypeCode, LongType upRowBytes,
    const int4* upTiles, const int32_t* upTileCount, const int32_t* sortedSlots, void* inter,
    LongType dIn, LongType hExp, int topK, int actKind, float clampScale, bool fusedGateUp, bool interBf16) {
    #define MOE_LAUNCH_UP_TC(Q) do { \
        moeSetMaxSmemCarveoutOnce(moeGroupedUpExtPrefillTcKernelT<Q, kIsSwiGlu>); \
        moeGroupedUpExtPrefillTcKernelT<Q, kIsSwiGlu><<<grid, MOE_FFN_THREADS, 0, stream>>>( \
            xBuf, xTypeCode, wGateBuf, gateTypeCode, gateRowBytes, \
            wUpBuf, upTypeCode, upRowBytes, upTiles, upTileCount, sortedSlots, inter, \
            dIn, hExp, topK, actKind, clampScale, fusedGateUp, interBf16); \
    } while (0)
    switch (dispatchKey) {
        case 23: MOE_LAUNCH_UP_TC(23); break;
        case 8:  MOE_LAUNCH_UP_TC(8);  break;
        case 9:  MOE_LAUNCH_UP_TC(9);  break;
        case 10: MOE_LAUNCH_UP_TC(10); break;
        case 19: MOE_LAUNCH_UP_TC(19); break;
        case 17: MOE_LAUNCH_UP_TC(17); break;
        case 14: MOE_LAUNCH_UP_TC(14); break;
        case 4:  MOE_LAUNCH_UP_TC(4);  break;
        default: MOE_LAUNCH_UP_TC(-1); break;
    }
    #undef MOE_LAUNCH_UP_TC
}

static void launchMoeGroupedDownExtPrefillTc_(
    int dispatchKey, dim3 grid, cudaStream_t stream,
    const void* inter, const uint8_t* wDownBuf, int downTypeCode, LongType downRowBytes,
    const void* wgtBuf, int wgtTypeCode, const int4* dnTiles, const int32_t* dnTileCount, const int32_t* sortedSlots,
    float* outF32, LongType dIn, LongType hExp, int topK, bool interBf16, bool swapGrid) {
    #define MOE_LAUNCH_DN_TC(Q) do { \
        moeSetMaxSmemCarveoutOnce(moeGroupedDownExtPrefillTcKernelT<Q>); \
        moeGroupedDownExtPrefillTcKernelT<Q><<<grid, MOE_FFN_THREADS, 0, stream>>>( \
            inter, wDownBuf, downTypeCode, downRowBytes, wgtBuf, wgtTypeCode, \
            dnTiles, dnTileCount, sortedSlots, outF32, dIn, hExp, topK, interBf16, swapGrid); \
    } while (0)
    switch (dispatchKey) {
        case 23: MOE_LAUNCH_DN_TC(23); break;
        case 8:  MOE_LAUNCH_DN_TC(8);  break;
        case 9:  MOE_LAUNCH_DN_TC(9);  break;
        case 10: MOE_LAUNCH_DN_TC(10); break;
        case 19: MOE_LAUNCH_DN_TC(19); break;
        case 17: MOE_LAUNCH_DN_TC(17); break;
        case 14: MOE_LAUNCH_DN_TC(14); break;
        case 4:  MOE_LAUNCH_DN_TC(4);  break;
        default: MOE_LAUNCH_DN_TC(-1); break;
    }
    #undef MOE_LAUNCH_DN_TC
}

// =================================================================================================
// Round 178: ModelOpt Split-Scale NVFP4 Routed MoE (UINT8 E2M1 + E4M3FN group-16 + F32 global_scale)
// =================================================================================================

// Decode NVFP4 E4M3FN block scale paired with moeDecodeE2m1Byte.
// On sm_89/sm_90 (non-Blackwell e2m1x2), moeDecodeE2m1Byte returns values scaled by 1/64, so fold *64 here.
SD_DEVICE SD_INLINE float moeNvfp4E4M3ToFloat(uint8_t b) {
    const uint32_t exp = (b >> 3) & 0x0Fu;
    const uint32_t mant = b & 0x07u;
    float s;
    if (exp == 0u) {
        const float mag = static_cast<float>(mant) * (1.0f / 512.0f);
        s = (b & 0x80u) ? -mag : mag;
    } else if (exp == 15u && mant == 7u) {
        return 0.0f;
    } else {
        const uint32_t bits = (static_cast<uint32_t>(b & 0x80u) << 24) | ((exp + 120u) << 23) | (mant << 20);
        s = __uint_as_float(bits);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && \
    !(__CUDA_ARCH__ >= 1000 && defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && \
      (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)))
    return s * 64.0f;
#else
    return s;
#endif
}

// Dot 32 FP32 elements from SMEM x32 against 16 packed NVFP4 bytes (two 16-elem E4M3FN blocks).
SD_DEVICE SD_INLINE float moeDotNvfp4Block32(
    const float* __restrict__ x32,
    const uint8_t* __restrict__ w16,
    uint8_t sLoByte,
    uint8_t sHiByte) {
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w16));
    const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
    const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x32);
    float sumLo = 0.0f;
    float sumHi = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t u = words[i];
        const float4 xv0 = x4[i * 2];
        const float4 xv1 = x4[i * 2 + 1];
        const float2 a0 = moeDecodeE2m1Byte(u & 0xFFu);
        const float2 a1 = moeDecodeE2m1Byte((u >> 8) & 0xFFu);
        const float2 a2 = moeDecodeE2m1Byte((u >> 16) & 0xFFu);
        const float2 a3 = moeDecodeE2m1Byte(u >> 24);
        sumLo = fmaf(xv0.x, a0.x, sumLo);
        sumLo = fmaf(xv0.y, a0.y, sumLo);
        sumLo = fmaf(xv0.z, a1.x, sumLo);
        sumLo = fmaf(xv0.w, a1.y, sumLo);
        sumLo = fmaf(xv1.x, a2.x, sumLo);
        sumLo = fmaf(xv1.y, a2.y, sumLo);
        sumLo = fmaf(xv1.z, a3.x, sumLo);
        sumLo = fmaf(xv1.w, a3.y, sumLo);
    }
    #pragma unroll
    for (int i = 2; i < 4; ++i) {
        const uint32_t u = words[i];
        const float4 xv0 = x4[i * 2];
        const float4 xv1 = x4[i * 2 + 1];
        const float2 a0 = moeDecodeE2m1Byte(u & 0xFFu);
        const float2 a1 = moeDecodeE2m1Byte((u >> 8) & 0xFFu);
        const float2 a2 = moeDecodeE2m1Byte((u >> 16) & 0xFFu);
        const float2 a3 = moeDecodeE2m1Byte(u >> 24);
        sumHi = fmaf(xv0.x, a0.x, sumHi);
        sumHi = fmaf(xv0.y, a0.y, sumHi);
        sumHi = fmaf(xv0.z, a1.x, sumHi);
        sumHi = fmaf(xv0.w, a1.y, sumHi);
        sumHi = fmaf(xv1.x, a2.x, sumHi);
        sumHi = fmaf(xv1.y, a2.y, sumHi);
        sumHi = fmaf(xv1.z, a3.x, sumHi);
        sumHi = fmaf(xv1.w, a3.y, sumHi);
    }
    return fmaf(sumLo, moeNvfp4E4M3ToFloat(sLoByte), sumHi * moeNvfp4E4M3ToFloat(sHiByte));
}

// Generic fallback for arbitrary NVFP4 shapes (divisible by 16): 1 warp per output row.
SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, 4) void moeIndexedGateUpNvfp4GenericKernel(
    const void* __restrict__ x, int xTypeCode,
    const uint8_t* __restrict__ wUp, const uint8_t* __restrict__ wUpScale,
    const float* __restrict__ wUpGlobal,
    const void* __restrict__ topkIdx, bool idxIsInt64,
    float* __restrict__ inter,
    LongType numExperts, LongType dIn, LongType hExp, int topK,
    int actKind, float clampScale) {
    const LongType slot = static_cast<LongType>(blockIdx.y);
    const LongType token = slot / static_cast<LongType>(topK);
    const LongType e = idxIsInt64
        ? static_cast<LongType>(reinterpret_cast<const int64_t*>(topkIdx)[slot])
        : static_cast<LongType>(reinterpret_cast<const int32_t*>(topkIdx)[slot]);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const LongType h = static_cast<LongType>(blockIdx.x) * MOE_FFN_WARPS + warp;
    if (h >= hExp) return;
    if (e < 0 || e >= numExperts) {
        if (lane == 0) inter[slot * hExp + h] = 0.0f;
        return;
    }

    const bool isSwiGlu = (actKind == 3);
    const LongType mUp = isSwiGlu ? (2 * hExp) : hExp;
    const LongType packedStride = dIn >> 1;
    const LongType scaleStride = dIn >> 4;
    const LongType nBlocks16 = dIn >> 4;
    const LongType xBase = token * dIn;
    const uint8_t* wGateRow = wUp + (e * mUp + h) * packedStride;
    const uint8_t* sGateRow = wUpScale + (e * mUp + h) * scaleStride;
    const uint8_t* wUpRow = isSwiGlu ? (wUp + (e * mUp + h + hExp) * packedStride) : nullptr;
    const uint8_t* sUpRow = isSwiGlu ? (wUpScale + (e * mUp + h + hExp) * scaleStride) : nullptr;

    float accG = 0.0f;
    float accU = 0.0f;
    for (LongType b = lane; b < nBlocks16; b += 32) {
        const LongType kOff = b << 4;
        const float sg = moeNvfp4E4M3ToFloat(__ldg(sGateRow + b));
        const uint8_t* wg = wGateRow + (b << 3);
        float sumG = 0.0f;
        float sumU = 0.0f;
        const float su = isSwiGlu ? moeNvfp4E4M3ToFloat(__ldg(sUpRow + b)) : 0.0f;
        const uint8_t* wu = isSwiGlu ? (wUpRow + (b << 3)) : nullptr;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float x0 = moeLoadFloat(x, xTypeCode, xBase + kOff + j * 2);
            const float x1 = moeLoadFloat(x, xTypeCode, xBase + kOff + j * 2 + 1);
            const float2 fg = moeDecodeE2m1Byte(__ldg(wg + j));
            sumG = fmaf(x0, fg.x, sumG);
            sumG = fmaf(x1, fg.y, sumG);
            if (isSwiGlu) {
                const float2 fu = moeDecodeE2m1Byte(__ldg(wu + j));
                sumU = fmaf(x0, fu.x, sumU);
                sumU = fmaf(x1, fu.y, sumU);
            }
        }
        accG = fmaf(sumG, sg, accG);
        if (isSwiGlu) accU = fmaf(sumU, su, accU);
    }
    accG = moeWarpReduceSum(accG);
    if (isSwiGlu) accU = moeWarpReduceSum(accU);
    if (lane == 0) {
        if (isSwiGlu) {
            const float gv = accG * __ldg(wUpGlobal + e * 2);
            const float uv = accU * __ldg(wUpGlobal + e * 2 + 1);
            inter[slot * hExp + h] = (gv / (1.0f + expf(-gv))) * uv;
        } else {
            const float v = accG * __ldg(wUpGlobal + e);
            inter[slot * hExp + h] = moeApplyAct(v, actKind, clampScale);
        }
    }
}

SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, 4) void moeIndexedDownNvfp4GenericKernel(
    const float* __restrict__ inter,
    const uint8_t* __restrict__ wDown, const uint8_t* __restrict__ wDownScale,
    const float* __restrict__ wDownGlobal,
    const void* __restrict__ topkIdx, bool idxIsInt64,
    const void* __restrict__ topkWeights, int wgtTypeCode,
    void* __restrict__ output, int outTypeCode,
    LongType numExperts, LongType dIn, LongType hExp, int topK) {
    const LongType token = static_cast<LongType>(blockIdx.y);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const LongType d = static_cast<LongType>(blockIdx.x) * MOE_FFN_WARPS + warp;
    if (d >= dIn) return;

    const LongType packedStride = hExp >> 1;
    const LongType scaleStride = hExp >> 4;
    const LongType nBlocks16 = hExp >> 4;
    float total = 0.0f;
    for (int k = 0; k < topK; ++k) {
        const LongType slot = token * static_cast<LongType>(topK) + k;
        const LongType e = idxIsInt64
            ? static_cast<LongType>(reinterpret_cast<const int64_t*>(topkIdx)[slot])
            : static_cast<LongType>(reinterpret_cast<const int32_t*>(topkIdx)[slot]);
        if (e < 0 || e >= numExperts) continue;
        const float* inRow = inter + slot * hExp;
        const uint8_t* wRow = wDown + (e * dIn + d) * packedStride;
        const uint8_t* sRow = wDownScale + (e * dIn + d) * scaleStride;
        float acc = 0.0f;
        for (LongType b = lane; b < nBlocks16; b += 32) {
            const LongType kOff = b << 4;
            const float sc = moeNvfp4E4M3ToFloat(__ldg(sRow + b));
            const uint8_t* wb = wRow + (b << 3);
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 fv = moeDecodeE2m1Byte(__ldg(wb + j));
                sum = fmaf(inRow[kOff + j * 2], fv.x, sum);
                sum = fmaf(inRow[kOff + j * 2 + 1], fv.y, sum);
            }
            acc = fmaf(sum, sc, acc);
        }
        acc = moeWarpReduceSum(acc);
        if (lane == 0) {
            const float rw = moeLoadFloat(topkWeights, wgtTypeCode, slot);
            total = fmaf(rw * __ldg(wDownGlobal + e), acc, total);
        }
    }
    if (lane == 0) {
        moeStoreFloat(output, outTypeCode, token * dIn + d, total);
    }
}

// Fast T=1 decode: SMEM-resident x (dynamic SMEM dIn*4 B <= 16 KB), fused gate+up in 1 pass over sX!
SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, 4) void moeIndexedGateUpNvfp4FastDecodeKernel(
    const void* __restrict__ x, int xTypeCode,
    const uint8_t* __restrict__ wUp, const uint8_t* __restrict__ wUpScale,
    const float* __restrict__ wUpGlobal,
    const void* __restrict__ topkIdx, bool idxIsInt64,
    float* __restrict__ inter,
    LongType numExperts, LongType dIn, LongType hExp, int topK,
    int actKind, float clampScale) {
    extern __shared__ float sX[];
    const LongType slot = static_cast<LongType>(blockIdx.y);
    const LongType token = slot / static_cast<LongType>(topK);
    const LongType e = idxIsInt64
        ? static_cast<LongType>(reinterpret_cast<const int64_t*>(topkIdx)[slot])
        : static_cast<LongType>(reinterpret_cast<const int32_t*>(topkIdx)[slot]);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const LongType hBase = static_cast<LongType>(blockIdx.x) * (MOE_FFN_WARPS * 2);

    if (e < 0 || e >= numExperts) {
        if (lane == 0) {
            for (int r = 0; r < 2; ++r) {
                const LongType h = hBase + warp * 2 + r;
                if (h < hExp) inter[slot * hExp + h] = 0.0f;
            }
        }
        return;
    }

    const LongType xBase = token * dIn;
    for (int i = tid; i < static_cast<int>(dIn); i += MOE_FFN_THREADS) {
        sX[i] = moeLoadFloat(x, xTypeCode, xBase + i);
    }
    __syncthreads();

    const bool isSwiGlu = (actKind == 3);
    const LongType mUp = isSwiGlu ? (2 * hExp) : hExp;
    const LongType packedStride = dIn >> 1;
    const LongType scaleStride = dIn >> 4;
    const int nBlocks32 = static_cast<int>(dIn >> 5);
    const uint8_t* wE = wUp + e * mUp * packedStride;
    const uint8_t* sE = wUpScale + e * mUp * scaleStride;
    const float gGate = isSwiGlu ? __ldg(wUpGlobal + e * 2) : __ldg(wUpGlobal + e);
    const float gUp = isSwiGlu ? __ldg(wUpGlobal + e * 2 + 1) : 1.0f;

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const LongType h = hBase + warp * 2 + r;
        if (h >= hExp) continue;
        const uint8_t* wgRow = wE + h * packedStride;
        const uint8_t* sgRow = sE + h * scaleStride;
        const uint8_t* wuRow = isSwiGlu ? (wE + (h + hExp) * packedStride) : nullptr;
        const uint8_t* suRow = isSwiGlu ? (sE + (h + hExp) * scaleStride) : nullptr;
        float accG = 0.0f;
        float accU = 0.0f;
        for (int b = lane; b < nBlocks32; b += 32) {
            const float* xb = sX + (b << 5);
            const uint16_t s2g = moeReadU16(sgRow + (b << 1));
            accG += moeDotNvfp4Block32(xb, wgRow + (b << 4),
                                       static_cast<uint8_t>(s2g & 0xFFu),
                                       static_cast<uint8_t>(s2g >> 8));
            if (isSwiGlu) {
                const uint16_t s2u = moeReadU16(suRow + (b << 1));
                accU += moeDotNvfp4Block32(xb, wuRow + (b << 4),
                                           static_cast<uint8_t>(s2u & 0xFFu),
                                           static_cast<uint8_t>(s2u >> 8));
            }
        }
        accG = moeWarpReduceSum(accG);
        if (isSwiGlu) accU = moeWarpReduceSum(accU);
        if (lane == 0) {
            if (isSwiGlu) {
                const float gv = accG * gGate;
                const float uv = accU * gUp;
                inter[slot * hExp + h] = (gv / (1.0f + expf(-gv))) * uv;
            } else {
                inter[slot * hExp + h] = moeApplyAct(accG * gGate, actKind, clampScale);
            }
        }
    }
}

// Fast T=1 decode Down: SMEM-resident inter (hExp*4 B <= 16 KB), 16-lane half-warp rows when hExp<=512
// so all 32 lanes stay 100% active on Qwen4 hExp=512 (1 uint4 load/lane/row)!
SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, 4) void moeIndexedDownNvfp4FastDecodeKernel(
    const float* __restrict__ inter,
    const uint8_t* __restrict__ wDown, const uint8_t* __restrict__ wDownScale,
    const float* __restrict__ wDownGlobal,
    const void* __restrict__ topkIdx, bool idxIsInt64,
    const void* __restrict__ topkWeights, int wgtTypeCode,
    void* __restrict__ output, int outTypeCode,
    LongType numExperts, LongType dIn, LongType hExp, int topK) {
    extern __shared__ float sInter[];
    const LongType token = static_cast<LongType>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int halfWarp = tid >> 4;   // 0..7 (8 rows per CTA!)
    const int lane16 = tid & 15;     // 0..15
    const LongType d = static_cast<LongType>(blockIdx.x) * (MOE_FFN_WARPS * 2) + halfWarp;
    const bool validD = (d < dIn);

    const LongType packedStride = hExp >> 1;
    const LongType scaleStride = hExp >> 4;
    const int nBlocks32 = static_cast<int>(hExp >> 5);
    float total = 0.0f;

    for (int k = 0; k < topK; ++k) {
        const LongType slot = token * static_cast<LongType>(topK) + k;
        const LongType e = idxIsInt64
            ? static_cast<LongType>(reinterpret_cast<const int64_t*>(topkIdx)[slot])
            : static_cast<LongType>(reinterpret_cast<const int32_t*>(topkIdx)[slot]);
        if (e < 0 || e >= numExperts) continue;

        const float* inRow = inter + slot * hExp;
        for (int i = tid; i < static_cast<int>(hExp); i += MOE_FFN_THREADS) {
            sInter[i] = __ldg(inRow + i);
        }
        __syncthreads();

        if (validD) {
            const uint8_t* wRow = wDown + (e * dIn + d) * packedStride;
            const uint8_t* sRow = wDownScale + (e * dIn + d) * scaleStride;
            float acc = 0.0f;
            for (int b = lane16; b < nBlocks32; b += 16) {
                const uint16_t s2 = moeReadU16(sRow + (b << 1));
                acc += moeDotNvfp4Block32(sInter + (b << 5), wRow + (b << 4),
                                          static_cast<uint8_t>(s2 & 0xFFu),
                                          static_cast<uint8_t>(s2 >> 8));
            }
            #pragma unroll
            for (int off = 8; off >= 1; off >>= 1) {
                acc += __shfl_down_sync(0xFFFFFFFFu, acc, off, 16);
            }
            if (lane16 == 0) {
                const float rw = moeLoadFloat(topkWeights, wgtTypeCode, slot);
                total = fmaf(rw * __ldg(wDownGlobal + e), acc, total);
            }
        }
        __syncthreads();
    }
    if (validD && lane16 == 0) {
        moeStoreFloat(output, outTypeCode, token * dIn + d, total);
    }
}

// Basalt PR #5666: Unrolled dIn=2816 (Gemma-4 26B A4B, nBlocks32=88) NVFP4 Gate+Up fast decode.
// Unrolls the 3 K-passes (b = lane, lane+32, lane+64 for lane<24) and reuses each SMEM x32 load
// across BOTH rows owned by the warp (2x lower SMEM bandwidth, zero dynamic loop overhead, bit-exact).
SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, 4) void moeIndexedGateUpNvfp4Unrolled2816Kernel(
    const void* __restrict__ x, int xTypeCode,
    const uint8_t* __restrict__ wUp, const uint8_t* __restrict__ wUpScale,
    const float* __restrict__ wUpGlobal,
    const void* __restrict__ topkIdx, bool idxIsInt64,
    float* __restrict__ inter,
    LongType numExperts, LongType hExp, int topK,
    int actKind, float clampScale) {
    constexpr LongType kDIn = 2816;
    constexpr LongType kPackedStride = kDIn >> 1;  // 1408
    constexpr LongType kScaleStride = kDIn >> 4;   // 176 (KC = 176)
    extern __shared__ float sX[];
    const LongType slot = static_cast<LongType>(blockIdx.y);
    const LongType token = slot / static_cast<LongType>(topK);
    const LongType e = idxIsInt64
        ? static_cast<LongType>(reinterpret_cast<const int64_t*>(topkIdx)[slot])
        : static_cast<LongType>(reinterpret_cast<const int32_t*>(topkIdx)[slot]);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const LongType h0 = static_cast<LongType>(blockIdx.x) * (MOE_FFN_WARPS * 2) + warp * 2;
    const LongType h1 = h0 + 1;
    const bool valid0 = (h0 < hExp);
    const bool valid1 = (h1 < hExp);

    if (e < 0 || e >= numExperts) {
        if (lane == 0) {
            if (valid0) inter[slot * hExp + h0] = 0.0f;
            if (valid1) inter[slot * hExp + h1] = 0.0f;
        }
        return;
    }

    const LongType xBase = token * kDIn;
    #pragma unroll 4
    for (int i = tid; i < static_cast<int>(kDIn); i += MOE_FFN_THREADS) {
        sX[i] = moeLoadFloat(x, xTypeCode, xBase + i);
    }
    __syncthreads();
    if (!valid0) return;

    const bool isSwiGlu = (actKind == 3);
    const LongType mUp = isSwiGlu ? (2 * hExp) : hExp;
    const uint8_t* wE = wUp + e * mUp * kPackedStride;
    const uint8_t* sE = wUpScale + e * mUp * kScaleStride;
    const float gGate = isSwiGlu ? __ldg(wUpGlobal + e * 2) : __ldg(wUpGlobal + e);
    const float gUp = isSwiGlu ? __ldg(wUpGlobal + e * 2 + 1) : 1.0f;

    const uint8_t* wg0 = wE + h0 * kPackedStride;
    const uint8_t* sg0 = sE + h0 * kScaleStride;
    const uint8_t* wu0 = isSwiGlu ? (wE + (h0 + hExp) * kPackedStride) : nullptr;
    const uint8_t* su0 = isSwiGlu ? (sE + (h0 + hExp) * kScaleStride) : nullptr;

    const uint8_t* wg1 = valid1 ? (wE + h1 * kPackedStride) : nullptr;
    const uint8_t* sg1 = valid1 ? (sE + h1 * kScaleStride) : nullptr;
    const uint8_t* wu1 = (valid1 && isSwiGlu) ? (wE + (h1 + hExp) * kPackedStride) : nullptr;
    const uint8_t* su1 = (valid1 && isSwiGlu) ? (sE + (h1 + hExp) * kScaleStride) : nullptr;

    float accG0 = 0.0f, accU0 = 0.0f;
    float accG1 = 0.0f, accU1 = 0.0f;

    auto accumBlock = [&](int b) {
        const float* xb = sX + (b << 5);
        const int wOff = b << 4;
        const int sOff = b << 1;
        const uint16_t s2g0 = moeReadU16(sg0 + sOff);
        accG0 += moeDotNvfp4Block32(xb, wg0 + wOff, static_cast<uint8_t>(s2g0 & 0xFFu), static_cast<uint8_t>(s2g0 >> 8));
        if (isSwiGlu) {
            const uint16_t s2u0 = moeReadU16(su0 + sOff);
            accU0 += moeDotNvfp4Block32(xb, wu0 + wOff, static_cast<uint8_t>(s2u0 & 0xFFu), static_cast<uint8_t>(s2u0 >> 8));
        }
        if (valid1) {
            const uint16_t s2g1 = moeReadU16(sg1 + sOff);
            accG1 += moeDotNvfp4Block32(xb, wg1 + wOff, static_cast<uint8_t>(s2g1 & 0xFFu), static_cast<uint8_t>(s2g1 >> 8));
            if (isSwiGlu) {
                const uint16_t s2u1 = moeReadU16(su1 + sOff);
                accU1 += moeDotNvfp4Block32(xb, wu1 + wOff, static_cast<uint8_t>(s2u1 & 0xFFu), static_cast<uint8_t>(s2u1 >> 8));
            }
        }
    };

    // Unrolled 88 blocks32 = 32 + 32 + 24 (matches Basalt PR #5666 KC=176 / 2816-wide unroll).
    accumBlock(lane);
    accumBlock(lane + 32);
    if (lane < 24) {
        accumBlock(lane + 64);
    }

    accG0 = moeWarpReduceSum(accG0);
    if (isSwiGlu) accU0 = moeWarpReduceSum(accU0);
    if (valid1) {
        accG1 = moeWarpReduceSum(accG1);
        if (isSwiGlu) accU1 = moeWarpReduceSum(accU1);
    }
    if (lane == 0) {
        if (isSwiGlu) {
            const float gv0 = accG0 * gGate;
            inter[slot * hExp + h0] = (gv0 / (1.0f + expf(-gv0))) * (accU0 * gUp);
            if (valid1) {
                const float gv1 = accG1 * gGate;
                inter[slot * hExp + h1] = (gv1 / (1.0f + expf(-gv1))) * (accU1 * gUp);
            }
        } else {
            inter[slot * hExp + h0] = moeApplyAct(accG0 * gGate, actKind, clampScale);
            if (valid1) {
                inter[slot * hExp + h1] = moeApplyAct(accG1 * gGate, actKind, clampScale);
            }
        }
    }
}

// Basalt PR #5666: 4-rows-per-warp (8-lane quarter-warp, 16 rows/CTA) NVFP4 Down fast decode.
// For Gemma-4 hExp=704 (nBlocks32=22), eliminates the 10/16 idle half-warp lanes on the tail pass
// (raising active lane efficiency from 68.75% to 91.7%) and doubles SMEM sInter reuse across 16 rows/CTA.
template <int kFixedBlocks32>
SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, 4) void moeIndexedDownNvfp4Sub8Kernel(
    const float* __restrict__ inter,
    const uint8_t* __restrict__ wDown, const uint8_t* __restrict__ wDownScale,
    const float* __restrict__ wDownGlobal,
    const void* __restrict__ topkIdx, bool idxIsInt64,
    const void* __restrict__ topkWeights, int wgtTypeCode,
    void* __restrict__ output, int outTypeCode,
    LongType numExperts, LongType dIn, LongType hExp, int topK) {
    extern __shared__ float sInter[];
    const LongType token = static_cast<LongType>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int quarterWarp = tid >> 3;  // 0..15 (16 rows per 128-thread CTA, 4 rows per warp!)
    const int lane8 = tid & 7;         // 0..7
    const LongType d = static_cast<LongType>(blockIdx.x) * (MOE_FFN_WARPS * 4) + quarterWarp;
    const bool validD = (d < dIn);

    const LongType packedStride = hExp >> 1;
    const LongType scaleStride = hExp >> 4;
    const int nBlocks32 = (kFixedBlocks32 > 0) ? kFixedBlocks32 : static_cast<int>(hExp >> 5);
    float total = 0.0f;

    for (int k = 0; k < topK; ++k) {
        const LongType slot = token * static_cast<LongType>(topK) + k;
        const LongType e = idxIsInt64
            ? static_cast<LongType>(reinterpret_cast<const int64_t*>(topkIdx)[slot])
            : static_cast<LongType>(reinterpret_cast<const int32_t*>(topkIdx)[slot]);
        if (e < 0 || e >= numExperts) continue;

        const float* inRow = inter + slot * hExp;
        for (int i = tid; i < static_cast<int>(hExp); i += MOE_FFN_THREADS) {
            sInter[i] = __ldg(inRow + i);
        }
        __syncthreads();

        if (validD) {
            const uint8_t* wRow = wDown + (e * dIn + d) * packedStride;
            const uint8_t* sRow = wDownScale + (e * dIn + d) * scaleStride;
            float acc = 0.0f;
            if constexpr (kFixedBlocks32 == 22) {
                // Exact Gemma-4 hExp=704 unroll: 3 passes of 8 lanes (0..7, 8..15, 16..21).
                const uint16_t s0 = moeReadU16(sRow + (lane8 << 1));
                acc += moeDotNvfp4Block32(sInter + (lane8 << 5), wRow + (lane8 << 4),
                                          static_cast<uint8_t>(s0 & 0xFFu), static_cast<uint8_t>(s0 >> 8));
                const int b1 = lane8 + 8;
                const uint16_t s1 = moeReadU16(sRow + (b1 << 1));
                acc += moeDotNvfp4Block32(sInter + (b1 << 5), wRow + (b1 << 4),
                                          static_cast<uint8_t>(s1 & 0xFFu), static_cast<uint8_t>(s1 >> 8));
                if (lane8 < 6) {
                    const int b2 = lane8 + 16;
                    const uint16_t s2 = moeReadU16(sRow + (b2 << 1));
                    acc += moeDotNvfp4Block32(sInter + (b2 << 5), wRow + (b2 << 4),
                                              static_cast<uint8_t>(s2 & 0xFFu), static_cast<uint8_t>(s2 >> 8));
                }
            } else {
                for (int b = lane8; b < nBlocks32; b += 8) {
                    const uint16_t s2 = moeReadU16(sRow + (b << 1));
                    acc += moeDotNvfp4Block32(sInter + (b << 5), wRow + (b << 4),
                                              static_cast<uint8_t>(s2 & 0xFFu), static_cast<uint8_t>(s2 >> 8));
                }
            }
            #pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                acc += __shfl_down_sync(0xFFFFFFFFu, acc, off, 8);
            }
            if (lane8 == 0) {
                const float rw = moeLoadFloat(topkWeights, wgtTypeCode, slot);
                total = fmaf(rw * __ldg(wDownGlobal + e), acc, total);
            }
        }
        __syncthreads();
    }
    if (validD && lane8 == 0) {
        moeStoreFloat(output, outTypeCode, token * dIn + d, total);
    }
}

// Load 8 BF16 elements from 16B-aligned SMEM pointer and dot against 4 pre-decoded float2 weights.
SD_DEVICE SD_INLINE float moeDot8Bf16Smem(
    const uint16_t* __restrict__ p8,
    float2 a0, float2 a1, float2 a2, float2 a3) {
    const uint4 raw = *reinterpret_cast<const uint4*>(p8);
    auto b2f = [](uint32_t pair) -> float2 {
        __nv_bfloat162 bh;
        memcpy(&bh, &pair, sizeof(uint32_t));
        return __bfloat1622float2(bh);
    };
    const float2 x0 = b2f(raw.x);
    const float2 x1 = b2f(raw.y);
    const float2 x2 = b2f(raw.z);
    const float2 x3 = b2f(raw.w);
    return fmaf(x0.x, a0.x, fmaf(x0.y, a0.y, fmaf(x1.x, a1.x, fmaf(x1.y, a1.y,
           fmaf(x2.x, a2.x, fmaf(x2.y, a2.y, fmaf(x3.x, a3.x, x3.y * a3.y)))))));
}

SD_DEVICE SD_INLINE float moeDot8F32Smem(
    const float* __restrict__ p8,
    float2 a0, float2 a1, float2 a2, float2 a3) {
    const float4 x0 = *reinterpret_cast<const float4*>(p8);
    const float4 x1 = *reinterpret_cast<const float4*>(p8 + 4);
    return fmaf(x0.x, a0.x, fmaf(x0.y, a0.y, fmaf(x0.z, a1.x, fmaf(x0.w, a1.y,
           fmaf(x1.x, a2.x, fmaf(x1.y, a2.y, fmaf(x1.z, a3.x, x1.w * a3.y)))))));
}

SD_DEVICE SD_INLINE uint16_t moeLoadBf16Bits(const void* __restrict__ buf, int typeCode, LongType idx) {
    if (typeCode == 2) {
        return reinterpret_cast<const uint16_t*>(buf)[idx];
    }
    const float v = moeLoadFloat(buf, typeCode, idx);
    const __nv_bfloat16 bh = __float2bfloat16(v);
    uint16_t bits = 0u;
    memcpy(&bits, &bh, sizeof(uint16_t));
    return bits;
}

// Decode 32 packed NVFP4 weights (uint4) ONCE and accumulate against up to TileM tokens in SMEM.
template <int TileM, bool Bf16Smem>
SD_DEVICE SD_INLINE void moeAccumNvfp4Words32(
    const void* __restrict__ sBase,
    int strideElems,
    int xOff,
    int cnt,
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    float sLo, float sHi,
    float acc[TileM]) {
    float tmp[TileM];
    auto accumWord = [&](uint32_t u, int wordOff, bool init) {
        const float2 a0 = moeDecodeE2m1Byte(u & 0xFFu);
        const float2 a1 = moeDecodeE2m1Byte((u >> 8) & 0xFFu);
        const float2 a2 = moeDecodeE2m1Byte((u >> 16) & 0xFFu);
        const float2 a3 = moeDecodeE2m1Byte(u >> 24);
        #pragma unroll
        for (int m = 0; m < TileM; ++m) {
            if (m < cnt) {
                float d;
                if constexpr (Bf16Smem) {
                    const uint16_t* p = reinterpret_cast<const uint16_t*>(sBase) + m * strideElems + xOff + wordOff;
                    d = moeDot8Bf16Smem(p, a0, a1, a2, a3);
                } else {
                    const float* p = reinterpret_cast<const float*>(sBase) + m * strideElems + xOff + wordOff;
                    d = moeDot8F32Smem(p, a0, a1, a2, a3);
                }
                tmp[m] = init ? d : (tmp[m] + d);
            }
        }
    };

    accumWord(w0, 0, true);
    accumWord(w1, 8, false);
    #pragma unroll
    for (int m = 0; m < TileM; ++m) {
        if (m < cnt) acc[m] = fmaf(tmp[m], sLo, acc[m]);
    }
    accumWord(w2, 16, true);
    accumWord(w3, 24, false);
    #pragma unroll
    for (int m = 0; m < TileM; ++m) {
        if (m < cnt) acc[m] = fmaf(tmp[m], sHi, acc[m]);
    }
}

// Round 182: Fast T=2..16 MTP / DFlash2 Verify GateUp:
// - Bf16Smem=true: TileM=8 in 32KB BF16 SMEM (0 duplicate expert weight reads on W=8!), 16 rows/CTA (2x fewer sX reloads),
//   decode-once FP4 nibbles reused across all cnt (1..8) tokens, split Gate/Up passes (REG<=80, STACK:0 LOCAL:0, 3 CTAs/SM!).
// - Bf16Smem=false: TileM=4 in 32KB FP32 SMEM for exact FP32 inputs.
template <int TileM, bool Bf16Smem>
SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, 3) void moeGroupedGateUpNvfp4VerifyKernel(
    const void* __restrict__ x, int xTypeCode,
    const uint8_t* __restrict__ wUp, const uint8_t* __restrict__ wUpScale,
    const float* __restrict__ wUpGlobal,
    const int4* __restrict__ tiles,
    const int32_t* __restrict__ tileCount,
    const int32_t* __restrict__ sortedSlots,
    float* __restrict__ interSorted,
    LongType dIn, LongType hExp, int topK,
    int actKind, float clampScale) {
    extern __shared__ uint4 sVerifyGateUpBuf[];
    uint8_t* sGateUp = reinterpret_cast<uint8_t*>(sVerifyGateUpBuf);
    const int tileIdx = static_cast<int>(blockIdx.y);
    if (tileIdx >= __ldg(tileCount)) return;
    const int4 tile = __ldg(tiles + tileIdx);
    const int e = tile.x;
    const int pos = tile.y;
    const int cnt = tile.z;  // 1..TileM

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const LongType hBase = static_cast<LongType>(blockIdx.x) * (MOE_FFN_WARPS * 4);  // 16 rows/CTA

    const bool isSwiGlu = (actKind == 3);
    const LongType mUp = isSwiGlu ? (2 * hExp) : hExp;
    const LongType packedStride = dIn >> 1;
    const LongType scaleStride = dIn >> 4;
    const int nBlocks32 = static_cast<int>(dIn >> 5);
    const int dInInt = static_cast<int>(dIn);
    const uint8_t* wE = wUp + static_cast<LongType>(e) * mUp * packedStride;
    const uint8_t* sE = wUpScale + static_cast<LongType>(e) * mUp * scaleStride;
    const float gGate = isSwiGlu ? __ldg(wUpGlobal + e * 2) : __ldg(wUpGlobal + e);
    const float gUp = isSwiGlu ? __ldg(wUpGlobal + e * 2 + 1) : 1.0f;

    for (int bi = 0; bi < cnt; ++bi) {
        const int32_t sl = __ldg(sortedSlots + pos + bi);
        const LongType tok = static_cast<LongType>(static_cast<uint32_t>(sl) / static_cast<uint32_t>(topK));
        const LongType xBase = tok * dIn;
        if constexpr (Bf16Smem) {
            uint16_t* dst = reinterpret_cast<uint16_t*>(sGateUp) + bi * dInInt;
            if (xTypeCode == 2) {
                const uint4* xVec = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(x) + xBase);
                uint4* dVec = reinterpret_cast<uint4*>(dst);
                const int nVec = dInInt >> 3;
                for (int i = tid; i < nVec; i += MOE_FFN_THREADS) {
                    dVec[i] = __ldg(xVec + i);
                }
            } else {
                for (int i = tid; i < dInInt; i += MOE_FFN_THREADS) {
                    dst[i] = moeLoadBf16Bits(x, xTypeCode, xBase + i);
                }
            }
        } else {
            float* dst = reinterpret_cast<float*>(sGateUp) + bi * dInInt;
            for (int i = tid; i < dInInt; i += MOE_FFN_THREADS) {
                dst[i] = moeLoadFloat(x, xTypeCode, xBase + i);
            }
        }
    }
    __syncthreads();

    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const LongType h = hBase + warp * 4 + r;
        if (h >= hExp) continue;
        // Pass 1: Gate projection (read wgRow ONCE across up to TileM tokens)
        const uint8_t* wgRow = wE + h * packedStride;
        const uint8_t* sgRow = sE + h * scaleStride;
        float g[TileM];
        #pragma unroll
        for (int m = 0; m < TileM; ++m) g[m] = 0.0f;
        if (nBlocks32 == 64) {
            // Round 183 fast path (dIn=2048): issue both b=lane and b=lane+32 LDG.128/LDG.16 upfront
            // so both 16-byte row halves overlap in flight to LPDDR5X!
            const uint4 wv0 = __ldg(reinterpret_cast<const uint4*>(wgRow + (lane << 4)));
            const uint16_t s20 = moeReadU16(sgRow + (lane << 1));
            const int b1 = lane + 32;
            const uint4 wv1 = __ldg(reinterpret_cast<const uint4*>(wgRow + (b1 << 4)));
            const uint16_t s21 = moeReadU16(sgRow + (b1 << 1));
            moeAccumNvfp4Words32<TileM, Bf16Smem>(
                sGateUp, dInInt, lane << 5, cnt, wv0.x, wv0.y, wv0.z, wv0.w,
                moeNvfp4E4M3ToFloat(static_cast<uint8_t>(s20 & 0xFFu)),
                moeNvfp4E4M3ToFloat(static_cast<uint8_t>(s20 >> 8)), g);
            moeAccumNvfp4Words32<TileM, Bf16Smem>(
                sGateUp, dInInt, b1 << 5, cnt, wv1.x, wv1.y, wv1.z, wv1.w,
                moeNvfp4E4M3ToFloat(static_cast<uint8_t>(s21 & 0xFFu)),
                moeNvfp4E4M3ToFloat(static_cast<uint8_t>(s21 >> 8)), g);
        } else {
            for (int b = lane; b < nBlocks32; b += 32) {
                const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wgRow + (b << 4)));
                const uint16_t s2 = moeReadU16(sgRow + (b << 1));
                const float sLo = moeNvfp4E4M3ToFloat(static_cast<uint8_t>(s2 & 0xFFu));
                const float sHi = moeNvfp4E4M3ToFloat(static_cast<uint8_t>(s2 >> 8));
                moeAccumNvfp4Words32<TileM, Bf16Smem>(
                    sGateUp, dInInt, b << 5, cnt, wv.x, wv.y, wv.z, wv.w, sLo, sHi, g);
            }
        }
        #pragma unroll
        for (int m = 0; m < TileM; ++m) {
            if (m < cnt) g[m] = moeWarpReduceSum(g[m]);
        }

        if (!isSwiGlu) {
            if (lane == 0) {
                #pragma unroll
                for (int m = 0; m < TileM; ++m) {
                    if (m < cnt) {
                        interSorted[static_cast<LongType>(pos + m) * hExp + h] =
                            moeApplyAct(g[m] * gGate, actKind, clampScale);
                    }
                }
            }
            continue;
        }

        // Pass 2: Up projection (read wuRow ONCE across up to TileM tokens; fuse SwiGLU at store)
        const uint8_t* wuRow = wE + (h + hExp) * packedStride;
        const uint8_t* suRow = sE + (h + hExp) * scaleStride;
        float u[TileM];
        #pragma unroll
        for (int m = 0; m < TileM; ++m) u[m] = 0.0f;
        if (nBlocks32 == 64) {
            const uint4 wv0 = __ldg(reinterpret_cast<const uint4*>(wuRow + (lane << 4)));
            const uint16_t s20 = moeReadU16(suRow + (lane << 1));
            const int b1 = lane + 32;
            const uint4 wv1 = __ldg(reinterpret_cast<const uint4*>(wuRow + (b1 << 4)));
            const uint16_t s21 = moeReadU16(suRow + (b1 << 1));
            moeAccumNvfp4Words32<TileM, Bf16Smem>(
                sGateUp, dInInt, lane << 5, cnt, wv0.x, wv0.y, wv0.z, wv0.w,
                moeNvfp4E4M3ToFloat(static_cast<uint8_t>(s20 & 0xFFu)),
                moeNvfp4E4M3ToFloat(static_cast<uint8_t>(s20 >> 8)), u);
            moeAccumNvfp4Words32<TileM, Bf16Smem>(
                sGateUp, dInInt, b1 << 5, cnt, wv1.x, wv1.y, wv1.z, wv1.w,
                moeNvfp4E4M3ToFloat(static_cast<uint8_t>(s21 & 0xFFu)),
                moeNvfp4E4M3ToFloat(static_cast<uint8_t>(s21 >> 8)), u);
        } else {
            for (int b = lane; b < nBlocks32; b += 32) {
                const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wuRow + (b << 4)));
                const uint16_t s2 = moeReadU16(suRow + (b << 1));
                const float sLo = moeNvfp4E4M3ToFloat(static_cast<uint8_t>(s2 & 0xFFu));
                const float sHi = moeNvfp4E4M3ToFloat(static_cast<uint8_t>(s2 >> 8));
                moeAccumNvfp4Words32<TileM, Bf16Smem>(
                    sGateUp, dInInt, b << 5, cnt, wv.x, wv.y, wv.z, wv.w, sLo, sHi, u);
            }
        }
        #pragma unroll
        for (int m = 0; m < TileM; ++m) {
            if (m < cnt) u[m] = moeWarpReduceSum(u[m]);
        }

        if (lane == 0) {
            #pragma unroll
            for (int m = 0; m < TileM; ++m) {
                if (m < cnt) {
                    const float gv = g[m] * gGate;
                    interSorted[static_cast<LongType>(pos + m) * hExp + h] =
                        (gv / (1.0f + expf(-gv))) * (u[m] * gUp);
                }
            }
        }
    }
}

// Round 183: Tile-compacted Down Verify:
// - 8 output rows/half-warp = 64 rows/CTA (dnGrid.x = 32 on dIn=2048 -> 2x fewer CTAs & 2x fewer sDown reloads!)
// - Bf16Smem=true: 8KB SMEM for hExp=512, TileM=8 -> __launch_bounds__(128, 6) = 6 CTAs/SM (24 warps/SM)
// - 2-stage row-to-row LDG.128/LDG.16 software pipelining when nBlocks32 == 16 (hExp=512): overlaps row r+1's
//   DRAM fetch with row r's FMA + red16 shuffle + atomicAdd!
template <int TileM, bool Bf16Smem>
SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, Bf16Smem ? 6 : 4) void moeGroupedDownNvfp4VerifyKernel(
    const float* __restrict__ interSorted,
    const uint8_t* __restrict__ wDown, const uint8_t* __restrict__ wDownScale,
    const float* __restrict__ wDownGlobal,
    const void* __restrict__ topkWeights, int wgtTypeCode,
    const int4* __restrict__ tiles,
    const int32_t* __restrict__ tileCount,
    const int32_t* __restrict__ sortedSlots,
    float* __restrict__ outF32,
    LongType dIn, LongType hExp, int topK) {
    extern __shared__ uint4 sVerifyDownBuf[];
    uint8_t* sDown = reinterpret_cast<uint8_t*>(sVerifyDownBuf);
    __shared__ LongType sTok[TileM];
    __shared__ float sRw[TileM];

    const int tileIdx = static_cast<int>(blockIdx.y);
    if (tileIdx >= __ldg(tileCount)) return;
    const int4 tile = __ldg(tiles + tileIdx);
    const int e = tile.x;
    const int pos = tile.y;
    const int cnt = tile.z;  // 1..TileM

    const int tid = static_cast<int>(threadIdx.x);
    const int halfWarp = tid >> 4;   // 0..7
    const int lane16 = tid & 15;     // 0..15
    constexpr int kRowsPerHalfWarp = 8;
    const LongType dBase = static_cast<LongType>(blockIdx.x) * (MOE_FFN_WARPS * 2 * kRowsPerHalfWarp);  // 64 rows/CTA

    const LongType packedStride = hExp >> 1;
    const LongType scaleStride = hExp >> 4;
    const int nBlocks32 = static_cast<int>(hExp >> 5);
    const int hExpInt = static_cast<int>(hExp);
    const float gDn = __ldg(wDownGlobal + e);

    if (tid < cnt) {
        const int32_t sl = __ldg(sortedSlots + pos + tid);
        sTok[tid] = static_cast<LongType>(static_cast<uint32_t>(sl) / static_cast<uint32_t>(topK));
        sRw[tid] = moeLoadFloat(topkWeights, wgtTypeCode, sl) * gDn;
    }

    for (int bi = 0; bi < cnt; ++bi) {
        const float* src = interSorted + static_cast<LongType>(pos + bi) * hExp;
        if constexpr (Bf16Smem) {
            uint16_t* dst = reinterpret_cast<uint16_t*>(sDown) + bi * hExpInt;
            const float4* sVec = reinterpret_cast<const float4*>(src);
            uint2* dVec = reinterpret_cast<uint2*>(dst);
            const int nVec = hExpInt >> 2;
            for (int i = tid; i < nVec; i += MOE_FFN_THREADS) {
                const float4 v = __ldg(sVec + i);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                dVec[i] = make_uint2(moePack2Bf16Bits(v.x, v.y), moePack2Bf16Bits(v.z, v.w));
#else
                const __nv_bfloat16 b0 = __float2bfloat16(v.x);
                const __nv_bfloat16 b1 = __float2bfloat16(v.y);
                const __nv_bfloat16 b2 = __float2bfloat16(v.z);
                const __nv_bfloat16 b3 = __float2bfloat16(v.w);
                uint16_t u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
                memcpy(&u0, &b0, 2); memcpy(&u1, &b1, 2); memcpy(&u2, &b2, 2); memcpy(&u3, &b3, 2);
                dVec[i] = make_uint2(static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16),
                                     static_cast<uint32_t>(u2) | (static_cast<uint32_t>(u3) << 16));
#endif
            }
        } else {
            float* dst = reinterpret_cast<float*>(sDown) + bi * hExpInt;
            const float4* sVec = reinterpret_cast<const float4*>(src);
            float4* dVec = reinterpret_cast<float4*>(dst);
            const int nVec = hExpInt >> 2;
            for (int i = tid; i < nVec; i += MOE_FFN_THREADS) {
                dVec[i] = __ldg(sVec + i);
            }
        }
    }
    __syncthreads();

    auto red16 = [](float v) -> float {
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            v += __shfl_down_sync(0xFFFFFFFFu, v, off, 16);
        }
        return v;
    };

    const LongType dStart = dBase + static_cast<LongType>(halfWarp) * kRowsPerHalfWarp;
    if (dStart >= dIn) return;
    const int nRows = static_cast<int>(min(static_cast<LongType>(kRowsPerHalfWarp), dIn - dStart));
    const uint8_t* wE = wDown + (static_cast<LongType>(e) * dIn + dStart) * packedStride;
    const uint8_t* sE = wDownScale + (static_cast<LongType>(e) * dIn + dStart) * scaleStride;

    if (nBlocks32 == 16) {
        // Software-pipelined 2-stage row prefetch for hExp=512 (exact 16 blocks/row -> 1 LDG.128 per lane16):
        // overlap row r+1's weight/scale DRAM load with row r's FMA + red16 shuffle + atomicAdd!
        uint4 wvCur = __ldg(reinterpret_cast<const uint4*>(wE + (lane16 << 4)));
        uint16_t s2Cur = moeReadU16(sE + (lane16 << 1));
        #pragma unroll 1
        for (int r = 0; r < nRows; ++r) {
            uint4 wvNext{};
            uint16_t s2Next = 0u;
            if (r + 1 < nRows) {
                wvNext = __ldg(reinterpret_cast<const uint4*>(
                    wE + static_cast<LongType>(r + 1) * packedStride + (lane16 << 4)));
                s2Next = moeReadU16(
                    sE + static_cast<LongType>(r + 1) * scaleStride + (lane16 << 1));
            }
            float a[TileM];
            #pragma unroll
            for (int m = 0; m < TileM; ++m) a[m] = 0.0f;
            const float sLo = moeNvfp4E4M3ToFloat(static_cast<uint8_t>(s2Cur & 0xFFu));
            const float sHi = moeNvfp4E4M3ToFloat(static_cast<uint8_t>(s2Cur >> 8));
            moeAccumNvfp4Words32<TileM, Bf16Smem>(
                sDown, hExpInt, lane16 << 5, cnt, wvCur.x, wvCur.y, wvCur.z, wvCur.w, sLo, sHi, a);
            #pragma unroll
            for (int m = 0; m < TileM; ++m) {
                if (m < cnt) a[m] = red16(a[m]);
            }
            if (lane16 == 0) {
                const LongType d = dStart + r;
                #pragma unroll
                for (int m = 0; m < TileM; ++m) {
                    if (m < cnt) atomicAdd(outF32 + sTok[m] * dIn + d, sRw[m] * a[m]);
                }
            }
            wvCur = wvNext;
            s2Cur = s2Next;
        }
    } else {
        #pragma unroll 1
        for (int r = 0; r < nRows; ++r) {
            const LongType d = dStart + r;
            const uint8_t* wRow = wE + static_cast<LongType>(r) * packedStride;
            const uint8_t* sRow = sE + static_cast<LongType>(r) * scaleStride;
            float a[TileM];
            #pragma unroll
            for (int m = 0; m < TileM; ++m) a[m] = 0.0f;
            for (int b = lane16; b < nBlocks32; b += 16) {
                const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wRow + (b << 4)));
                const uint16_t s2 = moeReadU16(sRow + (b << 1));
                const float sLo = moeNvfp4E4M3ToFloat(static_cast<uint8_t>(s2 & 0xFFu));
                const float sHi = moeNvfp4E4M3ToFloat(static_cast<uint8_t>(s2 >> 8));
                moeAccumNvfp4Words32<TileM, Bf16Smem>(
                    sDown, hExpInt, b << 5, cnt, wv.x, wv.y, wv.z, wv.w, sLo, sHi, a);
            }
            #pragma unroll
            for (int m = 0; m < TileM; ++m) {
                if (m < cnt) a[m] = red16(a[m]);
            }
            if (lane16 == 0) {
                #pragma unroll
                for (int m = 0; m < TileM; ++m) {
                    if (m < cnt) atomicAdd(outF32 + sTok[m] * dIn + d, sRw[m] * a[m]);
                }
            }
        }
    }
}

// Round 180: Fast T>16 Prefill BF16 m16n8k16 Tensor Core Grouped GateUp.
// - Direct 128-thread coalesced LDG.128 + LDG.16 dequant straight into sB (0 sRawW/sRawS SMEM bounce, 4x warp efficiency!)
// - Holds sA[64][128] (16 KB) + sB[32][128] (8 KB) + sToks (0.5 KB) = 25,088 B -> 4 CTAs/SM on sm_89/sm_121!
// - Loads sA ONCE for BOTH Gate & Up, and loads/dequants wGate/wUp ONCE per 64 tokens (2-4x fewer weight reads & 2x fewer activation reads!).
SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, 4) void moeGroupedGateUpNvfp4TcKernel(
    const void* __restrict__ x, int xTypeCode,
    const uint8_t* __restrict__ wUp, const uint8_t* __restrict__ wUpScale,
    const float* __restrict__ wUpGlobal,
    const int4* __restrict__ upTiles,
    const int32_t* __restrict__ upTileCount,
    const int32_t* __restrict__ sortedSlots,
    void* __restrict__ interBf16,
    LongType dIn, LongType hExp, int topK,
    int actKind, float clampScale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kMaxM = 128;
    constexpr int kChunkM = MOE_TC_BM * 2;                                // 64 tokens/pass
    __shared__ alignas(16) uint16_t sA[kChunkM][MOE_TC_HALF_BK];          // 16,384 B
    __shared__ alignas(16) uint16_t sB[MOE_TC_BN][MOE_TC_HALF_BK];        //  8,192 B
    __shared__ int32_t sToks[kMaxM];                                      //    512 B -> 25,088 B (4 CTAs/SM!)

    const int ti = static_cast<int>(blockIdx.y);
    if (ti >= __ldg(upTileCount)) return;
    const int4 mt = __ldg(upTiles + ti);
    const int e = mt.x;
    const int pos = mt.y;
    const int validT = mt.z;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warpM = warp >> 1;
    const int warpN = warp & 1;
    const int group = lane >> 2;
    const int member = lane & 3;
    const int rInW = lane >> 4;
    const int l16 = lane & 15;

    const bool isSwiGlu = (actKind == 3);
    const LongType mUp = isSwiGlu ? (2 * hExp) : hExp;
    const LongType blockN = static_cast<LongType>(blockIdx.x) * MOE_TC_BN;
    const LongType packedStride = dIn >> 1;
    const LongType scaleStride = dIn >> 4;
    const uint8_t* wE = wUp + static_cast<LongType>(e) * mUp * packedStride;
    const uint8_t* sE = wUpScale + static_cast<LongType>(e) * mUp * scaleStride;
    const float gGate = isSwiGlu ? __ldg(wUpGlobal + e * 2) : __ldg(wUpGlobal + e);
    const float gUp = isSwiGlu ? __ldg(wUpGlobal + e * 2 + 1) : 1.0f;

    const int aLdRowFull = warpM * 16 + (lane & 15);
    const int aLdColOff = (lane >> 4) * 8;
    const int bLdRowFull = warpN * 16 + ((lane >> 4) * 8) + (lane & 7);
    const int bLdColOff = ((lane >> 3) & 1) * 8;

    if (tid < validT) {
        const int32_t sl = __ldg(sortedSlots + pos + tid);
        sToks[tid] = static_cast<int32_t>(static_cast<uint32_t>(sl) / static_cast<uint32_t>(topK));
    }
    __syncthreads();

    auto unpack8ToBf16 = [](uint32_t p4, float sc) -> uint4 {
        const float2 f0 = moeDecodeE2m1Byte(p4 & 0xFFu);
        const float2 f1 = moeDecodeE2m1Byte((p4 >> 8) & 0xFFu);
        const float2 f2 = moeDecodeE2m1Byte((p4 >> 16) & 0xFFu);
        const float2 f3 = moeDecodeE2m1Byte(p4 >> 24);
        return make_uint4(
            moePack2Bf16Bits(f0.x * sc, f0.y * sc),
            moePack2Bf16Bits(f1.x * sc, f1.y * sc),
            moePack2Bf16Bits(f2.x * sc, f2.y * sc),
            moePack2Bf16Bits(f3.x * sc, f3.y * sc));
    };

    // All 128 threads participate: 4 threads per row, each thread reads 1 uint4 (32 E2M1 weights = 2 blocks) + 1 uint16 (2 scales).
    auto dequant128Direct = [&](LongType rowOffset, LongType kOff) {
        const int r = tid >> 2;      // 0..31
        const int c4 = tid & 3;      // 0..3
        uint4* dst4 = reinterpret_cast<uint4*>(sB[r]) + (c4 << 2);
        const LongType h = blockN + r;
        if (h < hExp) {
            const LongType row = rowOffset + h;
            const uint4 w16 = __ldg(reinterpret_cast<const uint4*>(wE + row * packedStride + (kOff >> 1)) + c4);
            const uint16_t s2 = __ldg(reinterpret_cast<const uint16_t*>(sE + row * scaleStride + (kOff >> 4)) + c4);
            const float sc0 = moeNvfp4E4M3ToFloat(static_cast<uint8_t>(s2 & 0xFFu));
            const float sc1 = moeNvfp4E4M3ToFloat(static_cast<uint8_t>(s2 >> 8));
            dst4[0] = unpack8ToBf16(w16.x, sc0);
            dst4[1] = unpack8ToBf16(w16.y, sc0);
            dst4[2] = unpack8ToBf16(w16.z, sc1);
            dst4[3] = unpack8ToBf16(w16.w, sc1);
        } else {
            dst4[0] = make_uint4(0u, 0u, 0u, 0u);
            dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            dst4[2] = make_uint4(0u, 0u, 0u, 0u);
            dst4[3] = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto loadSA = [&](int rowOffM, int chunkValid, int rowsToFill, LongType kOff) {
        for (int r = warp * 2 + rInW; r < rowsToFill; r += 8) {
            if (r < chunkValid) {
                const LongType tok = static_cast<LongType>(sToks[rowOffM + r]);
                const LongType base = tok * dIn + kOff;
                if (xTypeCode == 2) {
                    const uint16_t* xRow16 = reinterpret_cast<const uint16_t*>(x) + base;
                    reinterpret_cast<uint4*>(sA[r])[l16] = __ldg(reinterpret_cast<const uint4*>(xRow16) + l16);
                } else {
                    const int col = l16 * 8;
                    reinterpret_cast<uint4*>(sA[r])[l16] = make_uint4(
                        moePack2Bf16Bits(moeLoadFloat(x, xTypeCode, base + col + 0), moeLoadFloat(x, xTypeCode, base + col + 1)),
                        moePack2Bf16Bits(moeLoadFloat(x, xTypeCode, base + col + 2), moeLoadFloat(x, xTypeCode, base + col + 3)),
                        moePack2Bf16Bits(moeLoadFloat(x, xTypeCode, base + col + 4), moeLoadFloat(x, xTypeCode, base + col + 5)),
                        moePack2Bf16Bits(moeLoadFloat(x, xTypeCode, base + col + 6), moeLoadFloat(x, xTypeCode, base + col + 7)));
                }
            } else {
                reinterpret_cast<uint4*>(sA[r])[l16] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto mma128Full = [&](float acc[2][4], int aRowBase) {
        #pragma unroll
        for (int k16 = 0; k16 < MOE_TC_HALF_BK; k16 += 16) {
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            moeLdMatrixX4(a0, a1, a2, a3, &sA[aRowBase + aLdRowFull][k16 + aLdColOff]);
            moeLdMatrixX4(b0, b1, b2, b3, &sB[bLdRowFull][k16 + bLdColOff]);
            moeMmaM16N8K16Bf16(acc[0], a0, a1, a2, a3, b0, b1);
            moeMmaM16N8K16Bf16(acc[1], a0, a1, a2, a3, b2, b3);
        }
    };

    auto storeOutTile = [&](int rowOffM, int subValid, const float accG[2][4], const float accU[2][4]) {
        uint16_t* out16 = reinterpret_cast<uint16_t*>(interBf16);
        const int r0 = warpM * 16 + group;
        const int r1 = r0 + 8;
        const bool ok0 = (r0 < subValid);
        const bool ok1 = (r1 < subValid);
        const LongType dst0 = ok0 ? (static_cast<LongType>(pos + rowOffM + r0) * hExp) : 0;
        const LongType dst1 = ok1 ? (static_cast<LongType>(pos + rowOffM + r1) * hExp) : 0;
        auto finishVal = [&](float gRaw, float uRaw) -> uint16_t {
            float v;
            if (isSwiGlu) {
                const float gv = gRaw * gGate;
                const float uv = uRaw * gUp;
                v = (gv / (1.0f + expf(-gv))) * uv;
            } else {
                v = moeApplyAct(gRaw * gGate, actKind, clampScale);
            }
            return moeFloatToBf16Bits(v);
        };
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const LongType c0 = blockN + warpN * 16 + nt * 8 + member * 2;
            const LongType c1 = c0 + 1;
            if (ok0 && c0 < hExp) out16[dst0 + c0] = finishVal(accG[nt][0], accU[nt][0]);
            if (ok0 && c1 < hExp) out16[dst0 + c1] = finishVal(accG[nt][1], accU[nt][1]);
            if (ok1 && c0 < hExp) out16[dst1 + c0] = finishVal(accG[nt][2], accU[nt][2]);
            if (ok1 && c1 < hExp) out16[dst1 + c1] = finishVal(accG[nt][3], accU[nt][3]);
        }
    };

    for (int chunkM = 0; chunkM < validT; chunkM += kChunkM) {
        const int chunkValid = (validT - chunkM < kChunkM) ? (validT - chunkM) : kChunkM;
        if (chunkValid <= MOE_TC_BM) {
            float accG0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float accU0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            for (LongType kOff = 0; kOff < dIn; kOff += MOE_TC_HALF_BK) {
                loadSA(chunkM, chunkValid, MOE_TC_BM, kOff);
                dequant128Direct(0, kOff);
                __syncthreads();
                mma128Full(accG0, 0);
                __syncthreads();
                if (isSwiGlu) {
                    dequant128Direct(hExp, kOff);
                    __syncthreads();
                    mma128Full(accU0, 0);
                    __syncthreads();
                }
            }
            storeOutTile(chunkM, chunkValid, accG0, accU0);
        } else {
            float accG0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float accG1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float accU0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float accU1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            for (LongType kOff = 0; kOff < dIn; kOff += MOE_TC_HALF_BK) {
                loadSA(chunkM, chunkValid, kChunkM, kOff);
                dequant128Direct(0, kOff);
                __syncthreads();
                mma128Full(accG0, 0);
                mma128Full(accG1, MOE_TC_BM);
                __syncthreads();
                if (isSwiGlu) {
                    dequant128Direct(hExp, kOff);
                    __syncthreads();
                    mma128Full(accU0, 0);
                    mma128Full(accU1, MOE_TC_BM);
                    __syncthreads();
                }
            }
            storeOutTile(chunkM, MOE_TC_BM, accG0, accU0);
            storeOutTile(chunkM + MOE_TC_BM, chunkValid - MOE_TC_BM, accG1, accU1);
        }
    }
#endif
}

// Round 180: Fast T>16 Prefill BF16 m16n8k16 Tensor Core Grouped Down.
// Direct 128-thread coalesced LDG.128 + LDG.16 dequant straight into sB (17.4 KB SMEM -> 4+ CTAs/SM, 0 sRawW/sRawS!).
SD_KERNEL __launch_bounds__(MOE_FFN_THREADS, 4) void moeGroupedDownNvfp4TcKernel(
    const void* __restrict__ interBf16,
    const uint8_t* __restrict__ wDown, const uint8_t* __restrict__ wDownScale,
    const float* __restrict__ wDownGlobal,
    const void* __restrict__ topkWeights, int wgtTypeCode,
    const int4* __restrict__ dnTiles,
    const int32_t* __restrict__ dnTileCount,
    const int32_t* __restrict__ sortedSlots,
    float* __restrict__ outF32,
    LongType dIn, LongType hExp, int topK, bool swapGrid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kMaxM = 128;
    __shared__ alignas(16) uint16_t sA[MOE_TC_BM][MOE_TC_HALF_BK];        //  8,192 B
    __shared__ alignas(16) uint16_t sB[MOE_TC_BN][MOE_TC_HALF_BK];        //  8,192 B
    __shared__ int32_t sToks[kMaxM];                                      //    512 B
    __shared__ float sWgts[kMaxM];                                        //    512 B -> 17,408 B (5+ CTAs/SM!)

    const int ti = static_cast<int>(swapGrid ? blockIdx.x : blockIdx.y);
    if (ti >= __ldg(dnTileCount)) return;
    const int4 mt = __ldg(dnTiles + ti);
    const int e = mt.x;
    const int pos = mt.y;
    const int validT = mt.z;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warpM = warp >> 1;
    const int warpN = warp & 1;
    const int group = lane >> 2;
    const int member = lane & 3;
    const int rInW = lane >> 4;
    const int l16 = lane & 15;

    const LongType blockN = static_cast<LongType>(swapGrid ? blockIdx.y : blockIdx.x) * MOE_TC_BN;
    const LongType packedStride = hExp >> 1;
    const LongType scaleStride = hExp >> 4;
    const uint8_t* wE = wDown + static_cast<LongType>(e) * dIn * packedStride;
    const uint8_t* sE = wDownScale + static_cast<LongType>(e) * dIn * scaleStride;
    const float gDn = __ldg(wDownGlobal + e);

    const int aLdRowFull = warpM * 16 + (lane & 15);
    const int aLdColOff = (lane >> 4) * 8;
    const int bLdRowFull = warpN * 16 + ((lane >> 4) * 8) + (lane & 7);
    const int bLdColOff = ((lane >> 3) & 1) * 8;

    if (tid < validT) {
        const int32_t sl = __ldg(sortedSlots + pos + tid);
        sToks[tid] = static_cast<int32_t>(static_cast<uint32_t>(sl) / static_cast<uint32_t>(topK));
        sWgts[tid] = moeLoadFloat(topkWeights, wgtTypeCode, sl) * gDn;
    }
    __syncthreads();

    auto unpack8ToBf16 = [](uint32_t p4, float sc) -> uint4 {
        const float2 f0 = moeDecodeE2m1Byte(p4 & 0xFFu);
        const float2 f1 = moeDecodeE2m1Byte((p4 >> 8) & 0xFFu);
        const float2 f2 = moeDecodeE2m1Byte((p4 >> 16) & 0xFFu);
        const float2 f3 = moeDecodeE2m1Byte(p4 >> 24);
        return make_uint4(
            moePack2Bf16Bits(f0.x * sc, f0.y * sc),
            moePack2Bf16Bits(f1.x * sc, f1.y * sc),
            moePack2Bf16Bits(f2.x * sc, f2.y * sc),
            moePack2Bf16Bits(f3.x * sc, f3.y * sc));
    };

    auto dequant128Direct = [&](LongType hOff) {
        const int r = tid >> 2;      // 0..31
        const int c4 = tid & 3;      // 0..3
        uint4* dst4 = reinterpret_cast<uint4*>(sB[r]) + (c4 << 2);
        const LongType d = blockN + r;
        if (d < dIn) {
            const uint4 w16 = __ldg(reinterpret_cast<const uint4*>(wE + d * packedStride + (hOff >> 1)) + c4);
            const uint16_t s2 = __ldg(reinterpret_cast<const uint16_t*>(sE + d * scaleStride + (hOff >> 4)) + c4);
            const float sc0 = moeNvfp4E4M3ToFloat(static_cast<uint8_t>(s2 & 0xFFu));
            const float sc1 = moeNvfp4E4M3ToFloat(static_cast<uint8_t>(s2 >> 8));
            dst4[0] = unpack8ToBf16(w16.x, sc0);
            dst4[1] = unpack8ToBf16(w16.y, sc0);
            dst4[2] = unpack8ToBf16(w16.z, sc1);
            dst4[3] = unpack8ToBf16(w16.w, sc1);
        } else {
            dst4[0] = make_uint4(0u, 0u, 0u, 0u);
            dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            dst4[2] = make_uint4(0u, 0u, 0u, 0u);
            dst4[3] = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto loadSA = [&](int rowOffM, int subValid, LongType hOff) {
        for (int r = warp * 2 + rInW; r < MOE_TC_BM; r += 8) {
            if (r < subValid) {
                const uint16_t* inRow16 = reinterpret_cast<const uint16_t*>(interBf16)
                    + static_cast<LongType>(pos + rowOffM + r) * hExp + hOff;
                reinterpret_cast<uint4*>(sA[r])[l16] = __ldg(reinterpret_cast<const uint4*>(inRow16) + l16);
            } else {
                reinterpret_cast<uint4*>(sA[r])[l16] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto mma128Full = [&](float acc[2][4]) {
        #pragma unroll
        for (int k16 = 0; k16 < MOE_TC_HALF_BK; k16 += 16) {
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            moeLdMatrixX4(a0, a1, a2, a3, &sA[aLdRowFull][k16 + aLdColOff]);
            moeLdMatrixX4(b0, b1, b2, b3, &sB[bLdRowFull][k16 + bLdColOff]);
            moeMmaM16N8K16Bf16(acc[0], a0, a1, a2, a3, b0, b1);
            moeMmaM16N8K16Bf16(acc[1], a0, a1, a2, a3, b2, b3);
        }
    };

    auto storeFullTile = [&](int rowOffM, int subValid, const float acc[2][4]) {
        const int r0 = warpM * 16 + group;
        const int r1 = r0 + 8;
        const bool ok0 = (r0 < subValid);
        const bool ok1 = (r1 < subValid);
        const LongType base0 = ok0 ? (static_cast<LongType>(sToks[rowOffM + r0]) * dIn) : 0;
        const LongType base1 = ok1 ? (static_cast<LongType>(sToks[rowOffM + r1]) * dIn) : 0;
        const float w0 = ok0 ? sWgts[rowOffM + r0] : 0.0f;
        const float w1 = ok1 ? sWgts[rowOffM + r1] : 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const LongType c0 = blockN + warpN * 16 + nt * 8 + member * 2;
            const LongType c1 = c0 + 1;
            if (ok0 && c0 < dIn) atomicAdd(outF32 + base0 + c0, w0 * acc[nt][0]);
            if (ok0 && c1 < dIn) atomicAdd(outF32 + base0 + c1, w0 * acc[nt][1]);
            if (ok1 && c0 < dIn) atomicAdd(outF32 + base1 + c0, w1 * acc[nt][2]);
            if (ok1 && c1 < dIn) atomicAdd(outF32 + base1 + c1, w1 * acc[nt][3]);
        }
    };

    // Up to 4 sub-tiles of 32 tokens (128 tokens total), reusing sB across all active sub-tiles!
    const int nSub = (validT + MOE_TC_BM - 1) / MOE_TC_BM;
    if (nSub == 1) {
        float acc0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        for (LongType hOff = 0; hOff < hExp; hOff += MOE_TC_HALF_BK) {
            dequant128Direct(hOff);
            loadSA(0, validT, hOff);
            __syncthreads();
            mma128Full(acc0);
            __syncthreads();
        }
        storeFullTile(0, validT, acc0);
    } else if (nSub == 2) {
        float acc0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        float acc1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        const int sv1 = validT - MOE_TC_BM;
        for (LongType hOff = 0; hOff < hExp; hOff += MOE_TC_HALF_BK) {
            dequant128Direct(hOff);
            loadSA(0, MOE_TC_BM, hOff);
            __syncthreads();
            mma128Full(acc0);
            __syncthreads();
            loadSA(MOE_TC_BM, sv1, hOff);
            __syncthreads();
            mma128Full(acc1);
            __syncthreads();
        }
        storeFullTile(0, MOE_TC_BM, acc0);
        storeFullTile(MOE_TC_BM, sv1, acc1);
    } else {
        float acc0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        float acc1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        float acc2[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        float acc3[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        const bool has3 = (validT > MOE_TC_BM * 3);
        const int sv2 = has3 ? MOE_TC_BM : (validT - MOE_TC_BM * 2);
        const int sv3 = has3 ? (validT - MOE_TC_BM * 3) : 0;
        for (LongType hOff = 0; hOff < hExp; hOff += MOE_TC_HALF_BK) {
            dequant128Direct(hOff);
            loadSA(0, MOE_TC_BM, hOff);
            __syncthreads();
            mma128Full(acc0);
            __syncthreads();
            loadSA(MOE_TC_BM, MOE_TC_BM, hOff);
            __syncthreads();
            mma128Full(acc1);
            __syncthreads();
            loadSA(MOE_TC_BM * 2, sv2, hOff);
            __syncthreads();
            mma128Full(acc2);
            __syncthreads();
            if (has3) {
                loadSA(MOE_TC_BM * 3, sv3, hOff);
                __syncthreads();
                mma128Full(acc3);
                __syncthreads();
            }
        }
        storeFullTile(0, MOE_TC_BM, acc0);
        storeFullTile(MOE_TC_BM, MOE_TC_BM, acc1);
        storeFullTile(MOE_TC_BM * 2, sv2, acc2);
        if (has3) storeFullTile(MOE_TC_BM * 3, sv3, acc3);
    }
#endif
}

}  // namespace

void moeIndexedFfnNvfp4(LaunchContext* context,
                        NDArray* x,
                        NDArray* wUp,
                        NDArray* wDown,
                        NDArray* topkIdx,
                        NDArray* topkWeights,
                        NDArray* wUpScale,
                        NDArray* wDownScale,
                        NDArray* wUpGlobal,
                        NDArray* wDownGlobal,
                        NDArray* output,
                        int actKind,
                        float clampScale) {
    const LongType dIn = x->sizeAt(-1);
    const LongType numTokens = dIn > 0 ? (x->lengthOf() / dIn) : 0;
    const LongType numExperts = wUp->sizeAt(0);
    const bool isSwiGlu = (actKind == 3);
    const LongType hExp = isSwiGlu ? (wUp->sizeAt(1) / 2) : wUp->sizeAt(1);
    const int topK = static_cast<int>(topkIdx->sizeAt(-1));
    if (numTokens <= 0 || dIn <= 0 || hExp <= 0 || topK <= 0) return;

    NDArray::prepareSpecialUse({output}, {x, wUp, wDown, topkIdx, topkWeights, wUpScale, wDownScale, wUpGlobal, wDownGlobal});

    auto* streamPtr = context->getCudaStream();
    cudaStream_t stream = *streamPtr;
    const bool capturing = DebugHelper::streamIsBeingCaptured(streamPtr);
    const int deviceId = context->getDeviceID();

    const int xTypeCode = moeFloatTypeCode(x->dataType());
    const int wgtTypeCode = moeFloatTypeCode(topkWeights->dataType());
    const int outTypeCode = moeFloatTypeCode(output->dataType());
    const bool idxIsInt64 = (topkIdx->dataType() == DataType::INT64);

    const LongType totalSlots = numTokens * static_cast<LongType>(topK);
    const uint8_t* wUpPtr = reinterpret_cast<const uint8_t*>(wUp->specialBuffer());
    const uint8_t* wDownPtr = reinterpret_cast<const uint8_t*>(wDown->specialBuffer());
    const uint8_t* sUpPtr = reinterpret_cast<const uint8_t*>(wUpScale->specialBuffer());
    const uint8_t* sDownPtr = reinterpret_cast<const uint8_t*>(wDownScale->specialBuffer());
    const float* gUpPtr = reinterpret_cast<const float*>(wUpGlobal->specialBuffer());
    const float* gDownPtr = reinterpret_cast<const float*>(wDownGlobal->specialBuffer());
    const void* xBuf = x->specialBuffer();
    const void* idxBuf = topkIdx->specialBuffer();
    const void* wgtBuf = topkWeights->specialBuffer();
    void* outBuf = output->specialBuffer();

    const bool ptrAligned16 = ((reinterpret_cast<uintptr_t>(wUpPtr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(wDownPtr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(sUpPtr) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(sDownPtr) & 15u) == 0u);
    const bool useNvfp4Tc = (numTokens > MOE_FFN_PREFILL_THRESHOLD)
        && moeDeviceHasAmpereOrNewer(deviceId)
        && ptrAligned16
        && (dIn >= 256) && ((dIn & 255) == 0)
        && (hExp >= 256) && ((hExp & 255) == 0);
    const bool useNvfp4Verify = !useNvfp4Tc && (numTokens >= 2)
        && ptrAligned16
        && (dIn > 0 && dIn <= 2048 && (dIn & 31) == 0)
        && (hExp > 0 && hExp <= 2048 && (hExp & 31) == 0);
    const bool useNvfp4FastDecode = !useNvfp4Tc && !useNvfp4Verify
        && ptrAligned16
        && (dIn > 0 && dIn <= 4096 && (dIn & 31) == 0)
        && (hExp > 0 && hExp <= 4096 && (hExp & 31) == 0);

    const bool verifyUseBf16Smem = useNvfp4Verify && (xTypeCode == 1 || xTypeCode == 2);
    const bool needsGrouping = useNvfp4Tc || useNvfp4Verify;
    const bool outNeedsF32Temp = needsGrouping && (outTypeCode != 0);
    const int tileM = useNvfp4Tc ? 128 : (verifyUseBf16Smem ? 8 : 4);
    const int maxTiles = needsGrouping
        ? static_cast<int>(std::min<LongType>(totalSlots, numExperts + (totalSlots + tileM - 1) / tileM))
        : 0;

    size_t interBytes = moeAlign256(static_cast<size_t>(totalSlots) * static_cast<size_t>(hExp)
        * (useNvfp4Tc ? sizeof(uint16_t) : sizeof(float)));
    size_t countsBytes = needsGrouping ? moeAlign256(static_cast<size_t>(numExperts) * sizeof(int32_t)) : 0;
    size_t offsetsBytes = needsGrouping ? moeAlign256(static_cast<size_t>(numExperts + 1) * sizeof(int32_t)) : 0;
    size_t cursorsBytes = needsGrouping ? moeAlign256(static_cast<size_t>(numExperts) * sizeof(int32_t)) : 0;
    size_t sortedBytes = needsGrouping ? moeAlign256(static_cast<size_t>(totalSlots) * sizeof(int32_t)) : 0;
    size_t tilesBytes = needsGrouping ? moeAlign256(static_cast<size_t>(maxTiles) * sizeof(int4)) : 0;
    size_t tileCountBytes = needsGrouping ? moeAlign256(sizeof(int32_t)) : 0;
    size_t outF32Bytes = outNeedsF32Temp
        ? moeAlign256(static_cast<size_t>(numTokens) * static_cast<size_t>(dIn) * sizeof(float)) : 0;

    const size_t totalScratchBytes = interBytes + countsBytes + offsetsBytes + cursorsBytes
        + sortedBytes + tilesBytes + tileCountBytes + outF32Bytes;
    void* slab = acquireMoeIndexedFfnScratch(deviceId, stream, totalScratchBytes, capturing);
    if (slab == nullptr) {
        THROW_EXCEPTION("moeIndexedFfnNvfp4 CUDA: failed to allocate scratch slab");
    }

    char* cursor = static_cast<char*>(slab);
    void* interPtr = cursor; cursor += interBytes;

    if (!needsGrouping) {
        float* interF32 = reinterpret_cast<float*>(interPtr);
        if (useNvfp4FastDecode) {
            const dim3 upGrid(static_cast<unsigned int>((hExp + MOE_FFN_WARPS * 2 - 1) / (MOE_FFN_WARPS * 2)),
                              static_cast<unsigned int>(totalSlots));
            const size_t upSmem = static_cast<size_t>(dIn) * sizeof(float);
            if (dIn == 2816) {
                moeIndexedGateUpNvfp4Unrolled2816Kernel<<<upGrid, MOE_FFN_THREADS, upSmem, stream>>>(
                    xBuf, xTypeCode, wUpPtr, sUpPtr, gUpPtr, idxBuf, idxIsInt64,
                    interF32, numExperts, hExp, topK, actKind, clampScale);
            } else {
                moeIndexedGateUpNvfp4FastDecodeKernel<<<upGrid, MOE_FFN_THREADS, upSmem, stream>>>(
                    xBuf, xTypeCode, wUpPtr, sUpPtr, gUpPtr, idxBuf, idxIsInt64,
                    interF32, numExperts, dIn, hExp, topK, actKind, clampScale);
            }

            const size_t dnSmem = static_cast<size_t>(hExp) * sizeof(float);
            const int dnBlocks32 = static_cast<int>(hExp >> 5);
            const bool useSub8Down = (hExp <= 1024) && ((dnBlocks32 & 15) > 0) && ((dnBlocks32 & 15) <= 8);
            if (hExp == 704) {
                const dim3 dnGrid(static_cast<unsigned int>((dIn + MOE_FFN_WARPS * 4 - 1) / (MOE_FFN_WARPS * 4)),
                                  static_cast<unsigned int>(numTokens));
                moeIndexedDownNvfp4Sub8Kernel<22><<<dnGrid, MOE_FFN_THREADS, dnSmem, stream>>>(
                    interF32, wDownPtr, sDownPtr, gDownPtr, idxBuf, idxIsInt64,
                    wgtBuf, wgtTypeCode, outBuf, outTypeCode, numExperts, dIn, hExp, topK);
            } else if (useSub8Down) {
                const dim3 dnGrid(static_cast<unsigned int>((dIn + MOE_FFN_WARPS * 4 - 1) / (MOE_FFN_WARPS * 4)),
                                  static_cast<unsigned int>(numTokens));
                moeIndexedDownNvfp4Sub8Kernel<0><<<dnGrid, MOE_FFN_THREADS, dnSmem, stream>>>(
                    interF32, wDownPtr, sDownPtr, gDownPtr, idxBuf, idxIsInt64,
                    wgtBuf, wgtTypeCode, outBuf, outTypeCode, numExperts, dIn, hExp, topK);
            } else {
                const dim3 dnGrid(static_cast<unsigned int>((dIn + MOE_FFN_WARPS * 2 - 1) / (MOE_FFN_WARPS * 2)),
                                  static_cast<unsigned int>(numTokens));
                moeIndexedDownNvfp4FastDecodeKernel<<<dnGrid, MOE_FFN_THREADS, dnSmem, stream>>>(
                    interF32, wDownPtr, sDownPtr, gDownPtr, idxBuf, idxIsInt64,
                    wgtBuf, wgtTypeCode, outBuf, outTypeCode, numExperts, dIn, hExp, topK);
            }
        } else {
            const dim3 upGrid(static_cast<unsigned int>((hExp + MOE_FFN_WARPS - 1) / MOE_FFN_WARPS),
                              static_cast<unsigned int>(totalSlots));
            moeIndexedGateUpNvfp4GenericKernel<<<upGrid, MOE_FFN_THREADS, 0, stream>>>(
                xBuf, xTypeCode, wUpPtr, sUpPtr, gUpPtr, idxBuf, idxIsInt64,
                interF32, numExperts, dIn, hExp, topK, actKind, clampScale);

            const dim3 dnGrid(static_cast<unsigned int>((dIn + MOE_FFN_WARPS - 1) / MOE_FFN_WARPS),
                              static_cast<unsigned int>(numTokens));
            moeIndexedDownNvfp4GenericKernel<<<dnGrid, MOE_FFN_THREADS, 0, stream>>>(
                interF32, wDownPtr, sDownPtr, gDownPtr, idxBuf, idxIsInt64,
                wgtBuf, wgtTypeCode, outBuf, outTypeCode, numExperts, dIn, hExp, topK);
        }
    } else {
        int32_t* expertCounts = reinterpret_cast<int32_t*>(cursor); cursor += countsBytes;
        int32_t* expertOffsets = reinterpret_cast<int32_t*>(cursor); cursor += offsetsBytes;
        int32_t* expertCursors = reinterpret_cast<int32_t*>(cursor); cursor += cursorsBytes;
        int32_t* sortedSlots = reinterpret_cast<int32_t*>(cursor); cursor += sortedBytes;
        int4* tiles = reinterpret_cast<int4*>(cursor); cursor += tilesBytes;
        int32_t* tileCount = reinterpret_cast<int32_t*>(cursor); cursor += tileCountBytes;
        float* outF32 = outNeedsF32Temp ? reinterpret_cast<float*>(cursor) : reinterpret_cast<float*>(outBuf);

        (void)cudaMemsetAsync(expertCounts, 0, static_cast<size_t>(numExperts) * sizeof(int32_t), stream);
        (void)cudaMemsetAsync(outF32, 0, static_cast<size_t>(numTokens) * static_cast<size_t>(dIn) * sizeof(float), stream);

        const unsigned int slotBlocks = static_cast<unsigned int>((totalSlots + 255) / 256);
        moeGroupCountKernel<<<slotBlocks, 256, 0, stream>>>(
            idxBuf, idxIsInt64, expertCounts, totalSlots, numExperts);
        moeGroupPrefixSumKernel<<<1, 256, 0, stream>>>(
            expertCounts, expertOffsets, expertCursors, static_cast<int>(numExperts),
            tiles, tileCount, tileM,
            nullptr, nullptr, 0);
        moeGroupScatterKernel<<<slotBlocks, 256, 0, stream>>>(
            idxBuf, idxIsInt64, expertCursors, sortedSlots, totalSlots, numExperts);

        if (useNvfp4Tc) {
            const unsigned int upNTiles = static_cast<unsigned int>((hExp + MOE_TC_BN - 1) / MOE_TC_BN);
            const dim3 upGrid(upNTiles, static_cast<unsigned int>(maxTiles));
            moeSetMaxSmemCarveoutOnce(moeGroupedGateUpNvfp4TcKernel);
            moeGroupedGateUpNvfp4TcKernel<<<upGrid, MOE_FFN_THREADS, 0, stream>>>(
                xBuf, xTypeCode, wUpPtr, sUpPtr, gUpPtr, tiles, tileCount, sortedSlots,
                interPtr, dIn, hExp, topK, actKind, clampScale);

            const unsigned int dnNTiles = static_cast<unsigned int>((dIn + MOE_TC_BN - 1) / MOE_TC_BN);
            const bool swapDownGrid = (dnNTiles >= 48u);
            const dim3 dnGrid = swapDownGrid
                ? dim3(static_cast<unsigned int>(maxTiles), dnNTiles)
                : dim3(dnNTiles, static_cast<unsigned int>(maxTiles));
            moeSetMaxSmemCarveoutOnce(moeGroupedDownNvfp4TcKernel);
            moeGroupedDownNvfp4TcKernel<<<dnGrid, MOE_FFN_THREADS, 0, stream>>>(
                interPtr, wDownPtr, sDownPtr, gDownPtr, wgtBuf, wgtTypeCode,
                tiles, tileCount, sortedSlots, outF32, dIn, hExp, topK, swapDownGrid);
        } else {
            float* interF32 = reinterpret_cast<float*>(interPtr);
            const dim3 upGrid(static_cast<unsigned int>((hExp + MOE_FFN_WARPS * 4 - 1) / (MOE_FFN_WARPS * 4)),
                              static_cast<unsigned int>(maxTiles));
            const dim3 dnGrid(static_cast<unsigned int>((dIn + MOE_FFN_WARPS * 16 - 1) / (MOE_FFN_WARPS * 16)),
                              static_cast<unsigned int>(maxTiles));
            if (verifyUseBf16Smem) {
                const size_t upSmem = static_cast<size_t>(8 * dIn) * sizeof(uint16_t);
                moeSetMaxSmemCarveoutOnce(moeGroupedGateUpNvfp4VerifyKernel<8, true>);
                moeGroupedGateUpNvfp4VerifyKernel<8, true><<<upGrid, MOE_FFN_THREADS, upSmem, stream>>>(
                    xBuf, xTypeCode, wUpPtr, sUpPtr, gUpPtr, tiles, tileCount, sortedSlots,
                    interF32, dIn, hExp, topK, actKind, clampScale);

                const size_t dnSmem = static_cast<size_t>(8 * hExp) * sizeof(uint16_t);
                moeSetMaxSmemCarveoutOnce(moeGroupedDownNvfp4VerifyKernel<8, true>);
                moeGroupedDownNvfp4VerifyKernel<8, true><<<dnGrid, MOE_FFN_THREADS, dnSmem, stream>>>(
                    interF32, wDownPtr, sDownPtr, gDownPtr, wgtBuf, wgtTypeCode,
                    tiles, tileCount, sortedSlots, outF32, dIn, hExp, topK);
            } else {
                const size_t upSmem = static_cast<size_t>(4 * dIn) * sizeof(float);
                moeSetMaxSmemCarveoutOnce(moeGroupedGateUpNvfp4VerifyKernel<4, false>);
                moeGroupedGateUpNvfp4VerifyKernel<4, false><<<upGrid, MOE_FFN_THREADS, upSmem, stream>>>(
                    xBuf, xTypeCode, wUpPtr, sUpPtr, gUpPtr, tiles, tileCount, sortedSlots,
                    interF32, dIn, hExp, topK, actKind, clampScale);

                const size_t dnSmem = static_cast<size_t>(4 * hExp) * sizeof(float);
                moeSetMaxSmemCarveoutOnce(moeGroupedDownNvfp4VerifyKernel<4, false>);
                moeGroupedDownNvfp4VerifyKernel<4, false><<<dnGrid, MOE_FFN_THREADS, dnSmem, stream>>>(
                    interF32, wDownPtr, sDownPtr, gDownPtr, wgtBuf, wgtTypeCode,
                    tiles, tileCount, sortedSlots, outF32, dIn, hExp, topK);
            }
        }

        if (outNeedsF32Temp) {
            const LongType nOut = numTokens * dIn;
            const unsigned int castBlocks = static_cast<unsigned int>((nOut + 255) / 256);
            moeCastF32ToOutKernel<<<castBlocks, 256, 0, stream>>>(outF32, outBuf, outTypeCode, nOut);
        }
    }

    DebugHelper::checkGlobalErrorCode("moeIndexedFfnNvfp4 failed");
    NDArray::registerSpecialUse({output}, {x, wUp, wDown, topkIdx, topkWeights, wUpScale, wDownScale, wUpGlobal, wDownGlobal});
}

void moeIndexedFfnExtended(LaunchContext* context,
                           NDArray* x,
                           NDArray* wGate,
                           NDArray* wUp,
                           NDArray* wDown,
                           NDArray* topkIdx,
                           NDArray* topkWeights,
                           NDArray* output,
                           int actKind,
                           float clampScale,
                           int gateQuantType,
                           int upQuantType,
                           int downQuantType,
                           LongType hExp) {
    const LongType dIn = x->sizeAt(-1);
    const LongType numTokens = dIn > 0 ? (x->lengthOf() / dIn) : 0;
    const LongType numExperts = wUp->sizeAt(0);
    const int topK = static_cast<int>(topkIdx->sizeAt(-1));
    if (numTokens <= 0 || dIn <= 0 || hExp <= 0 || topK <= 0) return;

    if (wGate != nullptr) {
        NDArray::prepareSpecialUse({output}, {x, wGate, wUp, wDown, topkIdx, topkWeights});
    } else {
        NDArray::prepareSpecialUse({output}, {x, wUp, wDown, topkIdx, topkWeights});
    }

    auto* streamPtr = context->getCudaStream();
    cudaStream_t stream = *streamPtr;
    const bool capturing = DebugHelper::streamIsBeingCaptured(streamPtr);
    const int deviceId = context->getDeviceID();

    const int xTypeCode = moeFloatTypeCode(x->dataType());
    const int wgtTypeCode = moeFloatTypeCode(topkWeights->dataType());
    const int outTypeCode = moeFloatTypeCode(output->dataType());
    const bool idxIsInt64 = (topkIdx->dataType() == DataType::INT64);
    const bool isSwiGlu = (actKind == 3);
    const bool fusedGateUp = (isSwiGlu && wGate == nullptr);

    auto weightTypeCodeAndRowBytes = [](NDArray* w, int q, int& typeCode, LongType& rowBytes) {
        if (w == nullptr) {
            typeCode = 0;
            rowBytes = 0;
            return;
        }
        if (q >= 0) {
            typeCode = 0;
            rowBytes = w->sizeAt(2);
        } else {
            typeCode = moeFloatTypeCode(w->dataType());
            rowBytes = w->sizeAt(2) * static_cast<LongType>(w->sizeOfT());
        }
    };

    int gateTypeCode = 0, upTypeCode = 0, downTypeCode = 0;
    LongType gateRowBytes = 0, upRowBytes = 0, downRowBytes = 0;
    weightTypeCodeAndRowBytes(wGate, gateQuantType, gateTypeCode, gateRowBytes);
    weightTypeCodeAndRowBytes(wUp, upQuantType, upTypeCode, upRowBytes);
    weightTypeCodeAndRowBytes(wDown, downQuantType, downTypeCode, downRowBytes);

    const int upDispatchKey = (isSwiGlu && !fusedGateUp && gateQuantType != upQuantType)
        ? -2 : moeExtDispatchKey(upQuantType);
    const int downDispatchKey = moeExtDispatchKey(downQuantType);

    const LongType totalSlots = numTokens * static_cast<LongType>(topK);
    const bool usePrefill = (numTokens > MOE_FFN_PREFILL_THRESHOLD);
    const bool outNeedsF32Temp = usePrefill && (outTypeCode != 0);
    const bool useTcPrefill = usePrefill
        && moeDeviceHasAmpereOrNewer(deviceId)
        && (xTypeCode == 1 || xTypeCode == 2)
        && (totalSlots >= numExperts * 4);
    const bool tcInterBf16 = useTcPrefill && (upDispatchKey != -2) && (downDispatchKey != -2);

    const int upTileM = isSwiGlu ? (MOE_TC_BM * 2) : (MOE_TC_BM * 4);
    const int dnTileM = MOE_TC_BM * 4;
    const LongType maxUpTiles = useTcPrefill ? ((totalSlots / upTileM) + numExperts + 1) : 0;
    const LongType maxDnTiles = useTcPrefill ? ((totalSlots / dnTileM) + numExperts + 1) : 0;
    const bool shareUpDnTiles = (upTileM == dnTileM);

    size_t interBytes = moeAlign256(static_cast<size_t>(totalSlots) * static_cast<size_t>(hExp)
                                    * (tcInterBf16 ? sizeof(uint16_t) : sizeof(float)));
    size_t countsBytes = usePrefill ? moeAlign256(static_cast<size_t>(numExperts) * sizeof(int32_t)) : 0;
    size_t offsetsBytes = usePrefill ? moeAlign256(static_cast<size_t>(numExperts + 1) * sizeof(int32_t)) : 0;
    size_t cursorsBytes = usePrefill ? moeAlign256(static_cast<size_t>(numExperts) * sizeof(int32_t)) : 0;
    size_t sortedBytes = usePrefill ? moeAlign256(static_cast<size_t>(totalSlots) * sizeof(int32_t)) : 0;
    size_t upTilesBytes = useTcPrefill ? moeAlign256(static_cast<size_t>(maxUpTiles) * sizeof(int4)) : 0;
    size_t dnTilesBytes = (useTcPrefill && !shareUpDnTiles)
        ? moeAlign256(static_cast<size_t>(maxDnTiles) * sizeof(int4)) : 0;
    size_t tileCountsBytes = useTcPrefill ? moeAlign256(2u * sizeof(int32_t)) : 0;
    size_t outF32Bytes = outNeedsF32Temp
        ? moeAlign256(static_cast<size_t>(numTokens) * static_cast<size_t>(dIn) * sizeof(float)) : 0;

    const size_t totalScratchBytes = interBytes + countsBytes + offsetsBytes + cursorsBytes + sortedBytes
        + upTilesBytes + dnTilesBytes + tileCountsBytes + outF32Bytes;
    void* slab = acquireMoeIndexedFfnScratch(deviceId, stream, totalScratchBytes, capturing);
    if (slab == nullptr) {
        THROW_EXCEPTION("moeIndexedFfnExtended CUDA: failed to allocate scratch slab");
    }

    char* cursor = static_cast<char*>(slab);
    float* inter = reinterpret_cast<float*>(cursor);
    cursor += interBytes;

    const void* xBuf = x->specialBuffer();
    const uint8_t* wGateBuf = wGate != nullptr ? reinterpret_cast<const uint8_t*>(wGate->specialBuffer()) : nullptr;
    const uint8_t* wUpBuf = reinterpret_cast<const uint8_t*>(wUp->specialBuffer());
    const uint8_t* wDownBuf = reinterpret_cast<const uint8_t*>(wDown->specialBuffer());
    const void* idxBuf = topkIdx->specialBuffer();
    const void* wgtBuf = topkWeights->specialBuffer();
    void* outBuf = output->specialBuffer();

    if (!usePrefill) {
        const bool upMxfp4Pack4 = (!isSwiGlu && !fusedGateUp && upDispatchKey == 23 &&
                                   dIn > 0 && dIn <= 768 && (dIn & 31) == 0 &&
                                   hExp >= 256 && upRowBytes == (dIn >> 5) * 17);
        if (upMxfp4Pack4) {
            constexpr int kPack4RowsPerCta = MOE_FFN_WARPS * 8;
            const dim3 upGrid(static_cast<unsigned int>((hExp + kPack4RowsPerCta - 1) / kPack4RowsPerCta),
                              static_cast<unsigned int>(totalSlots));
            moeIndexedUpMxfp4Pack4Kernel<<<upGrid, MOE_FFN_THREADS, 0, stream>>>(
                xBuf, xTypeCode, wUpBuf, upRowBytes, idxBuf, idxIsInt64, inter,
                numExperts, dIn, hExp, topK, actKind, clampScale);
        } else {
            const dim3 upGrid(static_cast<unsigned int>((hExp + MOE_FFN_WARPS - 1) / MOE_FFN_WARPS),
                              static_cast<unsigned int>(totalSlots));
            if (isSwiGlu) {
                launchMoeIndexedUpExtDecode_<true>(
                    upDispatchKey, upGrid, stream, xBuf, xTypeCode,
                    wGateBuf, gateTypeCode, gateQuantType, gateRowBytes,
                    wUpBuf, upTypeCode, upQuantType, upRowBytes,
                    idxBuf, idxIsInt64, inter, numExperts, dIn, hExp, topK, actKind, clampScale, fusedGateUp);
            } else {
                launchMoeIndexedUpExtDecode_<false>(
                    upDispatchKey, upGrid, stream, xBuf, xTypeCode,
                    wGateBuf, gateTypeCode, gateQuantType, gateRowBytes,
                    wUpBuf, upTypeCode, upQuantType, upRowBytes,
                    idxBuf, idxIsInt64, inter, numExperts, dIn, hExp, topK, actKind, clampScale, fusedGateUp);
            }
        }
        const bool splitDown2 = (dIn <= 1024 && hExp >= 2048 && numTokens <= 4 &&
                                 (downDispatchKey == 23 || downDispatchKey == 17 || downDispatchKey == 14));
        const int downRowsPerCta = splitDown2 ? (MOE_FFN_WARPS / 2) : MOE_FFN_WARPS;
        const dim3 dnGrid(static_cast<unsigned int>((dIn + downRowsPerCta - 1) / downRowsPerCta),
                          static_cast<unsigned int>(numTokens));
        launchMoeIndexedDownExtDecode_(
            downDispatchKey, dnGrid, stream, inter, wDownBuf, downTypeCode, downQuantType, downRowBytes,
            idxBuf, idxIsInt64, wgtBuf, wgtTypeCode, outBuf, outTypeCode, numExperts, dIn, hExp, topK,
            splitDown2);
    } else {
        int32_t* expertCounts = reinterpret_cast<int32_t*>(cursor); cursor += countsBytes;
        int32_t* expertOffsets = reinterpret_cast<int32_t*>(cursor); cursor += offsetsBytes;
        int32_t* expertCursors = reinterpret_cast<int32_t*>(cursor); cursor += cursorsBytes;
        int32_t* sortedSlots = reinterpret_cast<int32_t*>(cursor); cursor += sortedBytes;
        int4* upTiles = useTcPrefill ? reinterpret_cast<int4*>(cursor) : nullptr; cursor += upTilesBytes;
        int4* dnTiles = useTcPrefill ? (shareUpDnTiles ? upTiles : reinterpret_cast<int4*>(cursor)) : nullptr;
        cursor += dnTilesBytes;
        int32_t* upTileCount = useTcPrefill ? reinterpret_cast<int32_t*>(cursor) : nullptr;
        int32_t* dnTileCount = useTcPrefill ? (shareUpDnTiles ? upTileCount : (upTileCount + 1)) : nullptr;
        cursor += tileCountsBytes;
        float* outF32 = outNeedsF32Temp ? reinterpret_cast<float*>(cursor) : reinterpret_cast<float*>(outBuf);

        (void)cudaMemsetAsync(expertCounts, 0, static_cast<size_t>(numExperts) * sizeof(int32_t), stream);
        (void)cudaMemsetAsync(outF32, 0, static_cast<size_t>(numTokens) * static_cast<size_t>(dIn) * sizeof(float), stream);

        const unsigned int slotBlocks = static_cast<unsigned int>((totalSlots + 255) / 256);
        moeGroupCountKernel<<<slotBlocks, 256, 0, stream>>>(
            idxBuf, idxIsInt64, expertCounts, totalSlots, numExperts);
        moeGroupPrefixSumKernel<<<1, 256, 0, stream>>>(
            expertCounts, expertOffsets, expertCursors, static_cast<int>(numExperts),
            upTiles, upTileCount, useTcPrefill ? upTileM : 0,
            dnTiles, dnTileCount, (useTcPrefill && !shareUpDnTiles) ? dnTileM : 0);
        moeGroupScatterKernel<<<slotBlocks, 256, 0, stream>>>(
            idxBuf, idxIsInt64, expertCursors, sortedSlots, totalSlots, numExperts);

        if (useTcPrefill && upDispatchKey != -2) {
            const unsigned int upNTiles = static_cast<unsigned int>((hExp + MOE_TC_BN - 1) / MOE_TC_BN);
            const bool upMxfp4ContigRaw = (!isSwiGlu && !fusedGateUp && upDispatchKey == 23 && tcInterBf16
                && dIn > 0 && dIn <= 768 && (dIn & 127) == 0 && upRowBytes == (dIn >> 5) * 17);
            if (upMxfp4ContigRaw) {
                const dim3 upContigGrid(static_cast<unsigned int>(numExperts), upNTiles);
                moeSetMaxSmemCarveoutOnce(moeGroupedUpMxfp4ContigRawTcKernel);
                moeGroupedUpMxfp4ContigRawTcKernel<<<upContigGrid, MOE_FFN_THREADS, 0, stream>>>(
                    xBuf, xTypeCode, wUpBuf, upRowBytes,
                    expertOffsets, sortedSlots, inter, dIn, hExp, topK, actKind, clampScale);
            } else {
                // Round 173: Flat Split-M grid (maxUpTiles, upNTiles) + clean HalfSa (26KB -> 19.5KB L1 + 3 CTAs/SM).
                const dim3 upTcGrid(static_cast<unsigned int>(maxUpTiles), upNTiles);
                if (isSwiGlu) {
                    launchMoeGroupedUpExtPrefillTc_<true>(
                        upDispatchKey, upTcGrid, stream, xBuf, xTypeCode,
                        wGateBuf, gateTypeCode, gateRowBytes,
                        wUpBuf, upTypeCode, upRowBytes,
                        upTiles, upTileCount, sortedSlots, inter, dIn, hExp, topK, actKind, clampScale, fusedGateUp, tcInterBf16);
                } else {
                    launchMoeGroupedUpExtPrefillTc_<false>(
                        upDispatchKey, upTcGrid, stream, xBuf, xTypeCode,
                        wGateBuf, gateTypeCode, gateRowBytes,
                        wUpBuf, upTypeCode, upRowBytes,
                        upTiles, upTileCount, sortedSlots, inter, dIn, hExp, topK, actKind, clampScale, fusedGateUp, tcInterBf16);
                }
            }
        } else {
            const dim3 upGrid(static_cast<unsigned int>((hExp + MOE_FFN_WARPS - 1) / MOE_FFN_WARPS),
                              static_cast<unsigned int>(numExperts));
            if (isSwiGlu) {
                launchMoeGroupedUpExtPrefill_<true>(
                    upDispatchKey, upGrid, stream, xBuf, xTypeCode,
                    wGateBuf, gateTypeCode, gateQuantType, gateRowBytes,
                    wUpBuf, upTypeCode, upQuantType, upRowBytes,
                    expertOffsets, sortedSlots, inter, dIn, hExp, topK, actKind, clampScale, fusedGateUp);
            } else {
                launchMoeGroupedUpExtPrefill_<false>(
                    upDispatchKey, upGrid, stream, xBuf, xTypeCode,
                    wGateBuf, gateTypeCode, gateQuantType, gateRowBytes,
                    wUpBuf, upTypeCode, upQuantType, upRowBytes,
                    expertOffsets, sortedSlots, inter, dIn, hExp, topK, actKind, clampScale, fusedGateUp);
            }
        }
        if (useTcPrefill && downDispatchKey != -2) {
            // Round 172 + Round 173: Flat Split-M + atomic-safe grid axis:
            // (maxDnTiles, dnNTiles) for wide dIn (nTiles >= 48, Qwen4), (dnNTiles, maxDnTiles) for narrow dIn (NemoChonk).
            const unsigned int dnNTiles = static_cast<unsigned int>((dIn + MOE_TC_BN - 1) / MOE_TC_BN);
            const bool swapDownGrid = (dnNTiles >= 48u);
            const dim3 dnTcGrid = swapDownGrid
                ? dim3(static_cast<unsigned int>(maxDnTiles), dnNTiles)
                : dim3(dnNTiles, static_cast<unsigned int>(maxDnTiles));
            const bool downMxfp4Sraw512 = (downDispatchKey == 23 && tcInterBf16
                && hExp >= 512 && (hExp & 511) == 0 && downRowBytes == (hExp >> 5) * 17
                && (reinterpret_cast<uintptr_t>(inter) & 15u) == 0u);
            if (downMxfp4Sraw512) {
                const uint8_t* wDownEnd = wDownBuf
                    + static_cast<size_t>(numExperts) * static_cast<size_t>(dIn) * static_cast<size_t>(downRowBytes);
                moeSetMaxSmemCarveoutOnce(moeGroupedDownMxfp4Sraw512TcKernel);
                moeGroupedDownMxfp4Sraw512TcKernel<<<dnTcGrid, MOE_FFN_THREADS, 0, stream>>>(
                    inter, wDownBuf, wDownEnd, downRowBytes, wgtBuf, wgtTypeCode,
                    dnTiles, dnTileCount, sortedSlots, outF32, dIn, hExp, topK, swapDownGrid);
            } else {
                launchMoeGroupedDownExtPrefillTc_(
                    downDispatchKey, dnTcGrid, stream, inter, wDownBuf, downTypeCode, downRowBytes,
                    wgtBuf, wgtTypeCode, dnTiles, dnTileCount, sortedSlots, outF32, dIn, hExp, topK, tcInterBf16, swapDownGrid);
            }
        } else {
            const dim3 dnGrid(static_cast<unsigned int>((dIn + MOE_FFN_WARPS - 1) / MOE_FFN_WARPS),
                              static_cast<unsigned int>(numExperts));
            launchMoeGroupedDownExtPrefill_(
                downDispatchKey, dnGrid, stream, inter, wDownBuf, downTypeCode, downQuantType, downRowBytes,
                wgtBuf, wgtTypeCode, expertOffsets, sortedSlots, outF32, dIn, hExp, topK);
        }

        if (outNeedsF32Temp) {
            const LongType nOut = numTokens * dIn;
            const unsigned int castBlocks = static_cast<unsigned int>((nOut + 255) / 256);
            moeCastF32ToOutKernel<<<castBlocks, 256, 0, stream>>>(outF32, outBuf, outTypeCode, nOut);
        }
    }

    DebugHelper::checkGlobalErrorCode("moeIndexedFfnExtended failed");
    if (wGate != nullptr) {
        NDArray::registerSpecialUse({output}, {x, wGate, wUp, wDown, topkIdx, topkWeights});
    } else {
        NDArray::registerSpecialUse({output}, {x, wUp, wDown, topkIdx, topkWeights});
    }
}

//////////////////////////////////////////////////////////////////////////////
// NemoChonk Phase 2 CUDA Kernels:
// - clamped_squared_relu (with optional Round 116 NVFP4 precomputed amax!)
// - wide_stream_read_rms_norm (single-pass shared/register, NVFP4 amax!)
// - wide_stream_mix_write (coalesced in-register S=3 mix+write, zero permute)
// - dsa_lightning_indexer (fused QSA K-cache update + ReLU(Q@K^T)*w + exact
//   32-step floatToOrdered parallel binary-search top-K mask, zero 1GB buffer!)
//////////////////////////////////////////////////////////////////////////////
namespace {

SD_DEVICE SD_INLINE uint32_t moeFiniteAbs16(uint16_t raw, bool isBf16) {
    const uint32_t abs16 = static_cast<uint32_t>(raw) & 0x7FFFu;
    const uint32_t expMask = isBf16 ? 0x7F80u : 0x7C00u;
    return ((abs16 & expMask) != expMask) ? abs16 : 0u;
}

template <bool kEmitAmax>
SD_KERNEL __launch_bounds__(256, 4) void clampedSquaredReluContigKernel(
    const void* __restrict__ inBuf, int inTypeCode,
    void* __restrict__ outBuf, int outTypeCode,
    LongType n, float clampScale, uint32_t* __restrict__ amaxOut) {
    uint32_t localMax = 0u;
    const bool isBf16 = (outTypeCode == 2);
    const LongType start = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
    for (LongType i = start; i < n; i += step) {
        const float v = moeLoadFloat(inBuf, inTypeCode, i);
        const float y = moeApplyAct(v, 0, clampScale);
        if constexpr (kEmitAmax) {
            if (isBf16) {
                const bfloat16 b = static_cast<bfloat16>(y);
                reinterpret_cast<bfloat16*>(outBuf)[i] = b;
                uint16_t raw = 0;
                memcpy(&raw, &b, sizeof(uint16_t));
                const uint32_t m = moeFiniteAbs16(raw, true);
                if (m > localMax) localMax = m;
            } else {
                const float16 h = static_cast<float16>(y);
                reinterpret_cast<float16*>(outBuf)[i] = h;
                uint16_t raw = 0;
                memcpy(&raw, &h, sizeof(uint16_t));
                const uint32_t m = moeFiniteAbs16(raw, false);
                if (m > localMax) localMax = m;
            }
        } else {
            moeStoreFloat(outBuf, outTypeCode, i, y);
        }
    }
    if constexpr (kEmitAmax) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const uint32_t other = __shfl_xor_sync(0xffffffffu, localMax, offset);
            if (other > localMax) localMax = other;
        }
        __shared__ uint32_t sWarpMax[8];
        const int warpId = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        if (lane == 0) sWarpMax[warpId] = localMax;
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t bMax = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (sWarpMax[w] > bMax) bMax = sWarpMax[w];
            }
            if (bMax > 0u) atomicMax(amaxOut, bMax);
        }
    }
}

template <typename T>
SD_DEVICE SD_INLINE void moeUnpackVec128ToFloat(const uint4 raw, float* out) {
    if constexpr (std::is_same<T, float>::value) {
        out[0] = __uint_as_float(raw.x);
        out[1] = __uint_as_float(raw.y);
        out[2] = __uint_as_float(raw.z);
        out[3] = __uint_as_float(raw.w);
    } else if constexpr (std::is_same<T, float16>::value) {
        const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        const float2 a45 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
        const float2 a67 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
        out[0] = a01.x; out[1] = a01.y; out[2] = a23.x; out[3] = a23.y;
        out[4] = a45.x; out[5] = a45.y; out[6] = a67.x; out[7] = a67.y;
    } else {
        out[0] = __uint_as_float((raw.x & 0xFFFFu) << 16);
        out[1] = __uint_as_float(raw.x & 0xFFFF0000u);
        out[2] = __uint_as_float((raw.y & 0xFFFFu) << 16);
        out[3] = __uint_as_float(raw.y & 0xFFFF0000u);
        out[4] = __uint_as_float((raw.z & 0xFFFFu) << 16);
        out[5] = __uint_as_float(raw.z & 0xFFFF0000u);
        out[6] = __uint_as_float((raw.w & 0xFFFFu) << 16);
        out[7] = __uint_as_float(raw.w & 0xFFFF0000u);
    }
}

template <typename T>
SD_DEVICE SD_INLINE void moeUnpackVec64ToFloat4(const uint2 raw, float out[4]) {
    if constexpr (std::is_same<T, float16>::value) {
        const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        out[0] = a01.x; out[1] = a01.y; out[2] = a23.x; out[3] = a23.y;
    } else {
        out[0] = __uint_as_float((raw.x & 0xFFFFu) << 16);
        out[1] = __uint_as_float(raw.x & 0xFFFF0000u);
        out[2] = __uint_as_float((raw.y & 0xFFFFu) << 16);
        out[3] = __uint_as_float(raw.y & 0xFFFF0000u);
    }
}

template <typename T, bool kEmitAmax = false>
SD_DEVICE SD_INLINE uint4 moePackFloatToVec128(const float* in, uint32_t& localMax) {
    uint4 res;
    if constexpr (std::is_same<T, float>::value) {
        res.x = __float_as_uint(in[0]);
        res.y = __float_as_uint(in[1]);
        res.z = __float_as_uint(in[2]);
        res.w = __float_as_uint(in[3]);
    } else if constexpr (std::is_same<T, float16>::value) {
        const __half2 h01 = __floats2half2_rn(in[0], in[1]);
        const __half2 h23 = __floats2half2_rn(in[2], in[3]);
        const __half2 h45 = __floats2half2_rn(in[4], in[5]);
        const __half2 h67 = __floats2half2_rn(in[6], in[7]);
        res.x = *reinterpret_cast<const uint32_t*>(&h01);
        res.y = *reinterpret_cast<const uint32_t*>(&h23);
        res.z = *reinterpret_cast<const uint32_t*>(&h45);
        res.w = *reinterpret_cast<const uint32_t*>(&h67);
        if constexpr (kEmitAmax) {
            const uint32_t words[4] = {res.x, res.y, res.z, res.w};
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t m0 = moeFiniteAbs16(static_cast<uint16_t>(words[w] & 0xFFFFu), false);
                const uint32_t m1 = moeFiniteAbs16(static_cast<uint16_t>(words[w] >> 16), false);
                if (m0 > localMax) localMax = m0;
                if (m1 > localMax) localMax = m1;
            }
        }
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(in[0], in[1]);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(in[2], in[3]);
        const __nv_bfloat162 b45 = __floats2bfloat162_rn(in[4], in[5]);
        const __nv_bfloat162 b67 = __floats2bfloat162_rn(in[6], in[7]);
        res.x = *reinterpret_cast<const uint32_t*>(&b01);
        res.y = *reinterpret_cast<const uint32_t*>(&b23);
        res.z = *reinterpret_cast<const uint32_t*>(&b45);
        res.w = *reinterpret_cast<const uint32_t*>(&b67);
#else
        uint16_t b[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const bfloat16 bv = static_cast<bfloat16>(in[j]);
            memcpy(&b[j], &bv, sizeof(uint16_t));
        }
        res.x = static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 16);
        res.y = static_cast<uint32_t>(b[2]) | (static_cast<uint32_t>(b[3]) << 16);
        res.z = static_cast<uint32_t>(b[4]) | (static_cast<uint32_t>(b[5]) << 16);
        res.w = static_cast<uint32_t>(b[6]) | (static_cast<uint32_t>(b[7]) << 16);
#endif
        if constexpr (kEmitAmax) {
            const uint32_t words[4] = {res.x, res.y, res.z, res.w};
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t m0 = moeFiniteAbs16(static_cast<uint16_t>(words[w] & 0xFFFFu), true);
                const uint32_t m1 = moeFiniteAbs16(static_cast<uint16_t>(words[w] >> 16), true);
                if (m0 > localMax) localMax = m0;
                if (m1 > localMax) localMax = m1;
            }
        }
    }
    return res;
}

template <typename Out16T, bool kEmitAmax = false>
SD_DEVICE SD_INLINE uint2 moePackFloat4ToVec64(const float* in, uint32_t& localMax) {
    uint2 res;
    if constexpr (std::is_same<Out16T, float16>::value) {
        const __half2 h01 = __floats2half2_rn(in[0], in[1]);
        const __half2 h23 = __floats2half2_rn(in[2], in[3]);
        res.x = *reinterpret_cast<const uint32_t*>(&h01);
        res.y = *reinterpret_cast<const uint32_t*>(&h23);
        if constexpr (kEmitAmax) {
            const uint32_t m0 = moeFiniteAbs16(static_cast<uint16_t>(res.x & 0xFFFFu), false);
            const uint32_t m1 = moeFiniteAbs16(static_cast<uint16_t>(res.x >> 16), false);
            const uint32_t m2 = moeFiniteAbs16(static_cast<uint16_t>(res.y & 0xFFFFu), false);
            const uint32_t m3 = moeFiniteAbs16(static_cast<uint16_t>(res.y >> 16), false);
            if (m0 > localMax) localMax = m0;
            if (m1 > localMax) localMax = m1;
            if (m2 > localMax) localMax = m2;
            if (m3 > localMax) localMax = m3;
        }
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(in[0], in[1]);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(in[2], in[3]);
        res.x = *reinterpret_cast<const uint32_t*>(&b01);
        res.y = *reinterpret_cast<const uint32_t*>(&b23);
#else
        uint16_t b[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const bfloat16 bv = static_cast<bfloat16>(in[j]);
            memcpy(&b[j], &bv, sizeof(uint16_t));
        }
        res.x = static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 16);
        res.y = static_cast<uint32_t>(b[2]) | (static_cast<uint32_t>(b[3]) << 16);
#endif
        if constexpr (kEmitAmax) {
            const uint32_t m0 = moeFiniteAbs16(static_cast<uint16_t>(res.x & 0xFFFFu), true);
            const uint32_t m1 = moeFiniteAbs16(static_cast<uint16_t>(res.x >> 16), true);
            const uint32_t m2 = moeFiniteAbs16(static_cast<uint16_t>(res.y & 0xFFFFu), true);
            const uint32_t m3 = moeFiniteAbs16(static_cast<uint16_t>(res.y >> 16), true);
            if (m0 > localMax) localMax = m0;
            if (m1 > localMax) localMax = m1;
            if (m2 > localMax) localMax = m2;
            if (m3 > localMax) localMax = m3;
        }
    }
    return res;
}

template <typename Out16T, bool kEmitAmax>
SD_KERNEL __launch_bounds__(256, 4) void wideStreamReadRmsNormF32To16VecKernel(
    const float4* __restrict__ sVec,
    const void* __restrict__ rwBuf, int rwTypeCode,
    const void* __restrict__ nwBuf, int nwTypeCode,
    uint2* __restrict__ outVec,
    LongType numTokens, int S, LongType vecH, float eps,
    uint32_t* __restrict__ amaxOut) {
    constexpr int kMaxChunks = 4;  // 4 * 256 * 4 = 4096 FP32 elements per token in registers (0 B dynamic SMEM)
    __shared__ float sReadW[16];
    __shared__ float sWarpSum[8];
    __shared__ float sInvRms;

    const LongType tok = static_cast<LongType>(blockIdx.x);
    if (tok >= numTokens) return;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < S && tid < 16) {
        sReadW[tid] = moeLoadFloat(rwBuf, rwTypeCode, tid);
    }
    __syncthreads();

    const LongType baseVec = tok * static_cast<LongType>(S) * vecH;
    float vReg[kMaxChunks][4];
    float localSumSq = 0.0f;

    if (S == 3) {
        const float w0 = sReadW[0], w1 = sReadW[1], w2 = sReadW[2];
        #pragma unroll
        for (int c = 0; c < kMaxChunks; ++c) {
            const LongType hv = static_cast<LongType>(tid) + static_cast<LongType>(c) * 256;
            if (hv < vecH) {
                const float4 x0 = __ldg(sVec + baseVec + hv);
                const float4 x1 = __ldg(sVec + baseVec + vecH + hv);
                const float4 x2 = __ldg(sVec + baseVec + 2 * vecH + hv);
                const float v0 = fmaf(x2.x, w2, fmaf(x1.x, w1, x0.x * w0));
                const float v1 = fmaf(x2.y, w2, fmaf(x1.y, w1, x0.y * w0));
                const float v2 = fmaf(x2.z, w2, fmaf(x1.z, w1, x0.z * w0));
                const float v3 = fmaf(x2.w, w2, fmaf(x1.w, w1, x0.w * w0));
                vReg[c][0] = v0; vReg[c][1] = v1; vReg[c][2] = v2; vReg[c][3] = v3;
                localSumSq = fmaf(v0, v0, localSumSq);
                localSumSq = fmaf(v1, v1, localSumSq);
                localSumSq = fmaf(v2, v2, localSumSq);
                localSumSq = fmaf(v3, v3, localSumSq);
            }
        }
    } else if (S == 4) {
        const float w0 = sReadW[0], w1 = sReadW[1], w2 = sReadW[2], w3 = sReadW[3];
        #pragma unroll
        for (int c = 0; c < kMaxChunks; ++c) {
            const LongType hv = static_cast<LongType>(tid) + static_cast<LongType>(c) * 256;
            if (hv < vecH) {
                const float4 x0 = __ldg(sVec + baseVec + hv);
                const float4 x1 = __ldg(sVec + baseVec + vecH + hv);
                const float4 x2 = __ldg(sVec + baseVec + 2 * vecH + hv);
                const float4 x3 = __ldg(sVec + baseVec + 3 * vecH + hv);
                const float v0 = fmaf(x3.x, w3, fmaf(x2.x, w2, fmaf(x1.x, w1, x0.x * w0)));
                const float v1 = fmaf(x3.y, w3, fmaf(x2.y, w2, fmaf(x1.y, w1, x0.y * w0)));
                const float v2 = fmaf(x3.z, w3, fmaf(x2.z, w2, fmaf(x1.z, w1, x0.z * w0)));
                const float v3 = fmaf(x3.w, w3, fmaf(x2.w, w2, fmaf(x1.w, w1, x0.w * w0)));
                vReg[c][0] = v0; vReg[c][1] = v1; vReg[c][2] = v2; vReg[c][3] = v3;
                localSumSq = fmaf(v0, v0, localSumSq);
                localSumSq = fmaf(v1, v1, localSumSq);
                localSumSq = fmaf(v2, v2, localSumSq);
                localSumSq = fmaf(v3, v3, localSumSq);
            }
        }
    } else {
        #pragma unroll
        for (int c = 0; c < kMaxChunks; ++c) {
            const LongType hv = static_cast<LongType>(tid) + static_cast<LongType>(c) * 256;
            if (hv < vecH) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int s = 0; s < S; ++s) {
                    const float ws = (s < 16) ? sReadW[s] : moeLoadFloat(rwBuf, rwTypeCode, s);
                    const float4 xs = __ldg(sVec + baseVec + static_cast<LongType>(s) * vecH + hv);
                    a0 = fmaf(xs.x, ws, a0);
                    a1 = fmaf(xs.y, ws, a1);
                    a2 = fmaf(xs.z, ws, a2);
                    a3 = fmaf(xs.w, ws, a3);
                }
                vReg[c][0] = a0; vReg[c][1] = a1; vReg[c][2] = a2; vReg[c][3] = a3;
                localSumSq = fmaf(a0, a0, localSumSq);
                localSumSq = fmaf(a1, a1, localSumSq);
                localSumSq = fmaf(a2, a2, localSumSq);
                localSumSq = fmaf(a3, a3, localSumSq);
            }
        }
    }

    localSumSq = moeWarpReduceSum(localSumSq);
    const int warpId = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) sWarpSum[warpId] = localSumSq;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total += sWarpSum[w];
        sInvRms = rsqrtf(total / static_cast<float>(vecH * 4) + eps);
    }
    __syncthreads();

    const float invRms = sInvRms;
    const bool nwFloatAligned = (nwTypeCode == 0) && ((reinterpret_cast<uintptr_t>(nwBuf) & 15u) == 0u);
    const bool nw16Aligned = ((std::is_same<Out16T, float16>::value && nwTypeCode == 1) ||
                              (std::is_same<Out16T, bfloat16>::value && nwTypeCode == 2)) &&
                             ((reinterpret_cast<uintptr_t>(nwBuf) & 7u) == 0u);
    uint32_t localMax = 0u;
    const LongType outBase = tok * vecH;

    #pragma unroll
    for (int c = 0; c < kMaxChunks; ++c) {
        const LongType hv = static_cast<LongType>(tid) + static_cast<LongType>(c) * 256;
        if (hv < vecH) {
            float nw[4];
            if (nwFloatAligned) {
                const float4 n0 = __ldg(reinterpret_cast<const float4*>(nwBuf) + hv);
                nw[0] = n0.x; nw[1] = n0.y; nw[2] = n0.z; nw[3] = n0.w;
            } else if (nw16Aligned) {
                moeUnpackVec64ToFloat4<Out16T>(__ldg(reinterpret_cast<const uint2*>(nwBuf) + hv), nw);
            } else {
                const LongType hBase = hv * 4;
                #pragma unroll
                for (int j = 0; j < 4; ++j) nw[j] = moeLoadFloat(nwBuf, nwTypeCode, hBase + j);
            }
            float y[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) y[j] = vReg[c][j] * invRms * nw[j];
            outVec[outBase + hv] = moePackFloat4ToVec64<Out16T, kEmitAmax>(y, localMax);
        }
    }

    if constexpr (kEmitAmax) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const uint32_t other = __shfl_xor_sync(0xffffffffu, localMax, offset);
            if (other > localMax) localMax = other;
        }
        __shared__ uint32_t sWarpMax[8];
        if (lane == 0) sWarpMax[warpId] = localMax;
        __syncthreads();
        if (tid == 0) {
            uint32_t bMax = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (sWarpMax[w] > bMax) bMax = sWarpMax[w];
            }
            if (bMax > 0u) atomicMax(amaxOut, bMax);
        }
    }
}

template <typename T, bool kEmitAmax>
SD_KERNEL __launch_bounds__(256, 4) void wideStreamReadRmsNormVecKernel(
    const uint4* __restrict__ sVec,
    const void* __restrict__ rwBuf, int rwTypeCode,
    const void* __restrict__ nwBuf, int nwTypeCode,
    uint4* __restrict__ outVec,
    LongType numTokens, int S, LongType vecH, float eps,
    uint32_t* __restrict__ amaxOut) {
    constexpr int kVec = static_cast<int>(16 / sizeof(T));
    constexpr int kMaxChunks = (sizeof(T) == 2) ? 2 : 4;  // up to 4096 elements per token in registers (0 B dynamic SMEM)
    __shared__ float sReadW[16];
    __shared__ float sWarpSum[8];
    __shared__ float sInvRms;

    const LongType tok = static_cast<LongType>(blockIdx.x);
    if (tok >= numTokens) return;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < S && tid < 16) {
        sReadW[tid] = moeLoadFloat(rwBuf, rwTypeCode, tid);
    }
    __syncthreads();

    const LongType baseVec = tok * static_cast<LongType>(S) * vecH;
    float vReg[kMaxChunks][kVec];
    float localSumSq = 0.0f;

    if (S == 3) {
        const float w0 = sReadW[0], w1 = sReadW[1], w2 = sReadW[2];
        #pragma unroll
        for (int c = 0; c < kMaxChunks; ++c) {
            const LongType hv = static_cast<LongType>(tid) + static_cast<LongType>(c) * 256;
            if (hv < vecH) {
                float x0[kVec], x1[kVec], x2[kVec];
                moeUnpackVec128ToFloat<T>(__ldg(sVec + baseVec + hv), x0);
                moeUnpackVec128ToFloat<T>(__ldg(sVec + baseVec + vecH + hv), x1);
                moeUnpackVec128ToFloat<T>(__ldg(sVec + baseVec + 2 * vecH + hv), x2);
                #pragma unroll
                for (int j = 0; j < kVec; ++j) {
                    const float v = x0[j] * w0 + x1[j] * w1 + x2[j] * w2;
                    vReg[c][j] = v;
                    localSumSq = fmaf(v, v, localSumSq);
                }
            }
        }
    } else if (S == 4) {
        const float w0 = sReadW[0], w1 = sReadW[1], w2 = sReadW[2], w3 = sReadW[3];
        #pragma unroll
        for (int c = 0; c < kMaxChunks; ++c) {
            const LongType hv = static_cast<LongType>(tid) + static_cast<LongType>(c) * 256;
            if (hv < vecH) {
                float x0[kVec], x1[kVec], x2[kVec], x3[kVec];
                moeUnpackVec128ToFloat<T>(__ldg(sVec + baseVec + hv), x0);
                moeUnpackVec128ToFloat<T>(__ldg(sVec + baseVec + vecH + hv), x1);
                moeUnpackVec128ToFloat<T>(__ldg(sVec + baseVec + 2 * vecH + hv), x2);
                moeUnpackVec128ToFloat<T>(__ldg(sVec + baseVec + 3 * vecH + hv), x3);
                #pragma unroll
                for (int j = 0; j < kVec; ++j) {
                    const float v = fmaf(x3[j], w3, fmaf(x2[j], w2, fmaf(x1[j], w1, x0[j] * w0)));
                    vReg[c][j] = v;
                    localSumSq = fmaf(v, v, localSumSq);
                }
            }
        }
    } else {
        #pragma unroll
        for (int c = 0; c < kMaxChunks; ++c) {
            const LongType hv = static_cast<LongType>(tid) + static_cast<LongType>(c) * 256;
            if (hv < vecH) {
                #pragma unroll
                for (int j = 0; j < kVec; ++j) vReg[c][j] = 0.0f;
                for (int s = 0; s < S; ++s) {
                    const float ws = (s < 16) ? sReadW[s] : moeLoadFloat(rwBuf, rwTypeCode, s);
                    float xs[kVec];
                    moeUnpackVec128ToFloat<T>(__ldg(sVec + baseVec + static_cast<LongType>(s) * vecH + hv), xs);
                    #pragma unroll
                    for (int j = 0; j < kVec; ++j) vReg[c][j] = fmaf(xs[j], ws, vReg[c][j]);
                }
                #pragma unroll
                for (int j = 0; j < kVec; ++j) localSumSq = fmaf(vReg[c][j], vReg[c][j], localSumSq);
            }
        }
    }

    localSumSq = moeWarpReduceSum(localSumSq);
    const int warpId = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) sWarpSum[warpId] = localSumSq;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total += sWarpSum[w];
        sInvRms = rsqrtf(total / static_cast<float>(vecH * kVec) + eps);
    }
    __syncthreads();

    const float invRms = sInvRms;
    const bool nwSameTypeAligned =
        ((std::is_same<T, float>::value && nwTypeCode == 0) ||
         (std::is_same<T, float16>::value && nwTypeCode == 1) ||
         (std::is_same<T, bfloat16>::value && nwTypeCode == 2)) &&
        ((reinterpret_cast<uintptr_t>(nwBuf) & 15u) == 0u);
    const bool nwFloatAligned = (!std::is_same<T, float>::value) && (nwTypeCode == 0) &&
                                ((reinterpret_cast<uintptr_t>(nwBuf) & 15u) == 0u);
    const uint4* nwVec = reinterpret_cast<const uint4*>(nwBuf);
    uint32_t localMax = 0u;
    const LongType outBase = tok * vecH;

    #pragma unroll
    for (int c = 0; c < kMaxChunks; ++c) {
        const LongType hv = static_cast<LongType>(tid) + static_cast<LongType>(c) * 256;
        if (hv < vecH) {
            float nw[kVec];
            if (nwSameTypeAligned) {
                moeUnpackVec128ToFloat<T>(__ldg(nwVec + hv), nw);
            } else if (nwFloatAligned) {
                if constexpr (kVec == 8) {
                    const float4 n0 = __ldg(reinterpret_cast<const float4*>(nwBuf) + (hv << 1));
                    const float4 n1 = __ldg(reinterpret_cast<const float4*>(nwBuf) + (hv << 1) + 1);
                    nw[0] = n0.x; nw[1] = n0.y; nw[2] = n0.z; nw[3] = n0.w;
                    nw[4] = n1.x; nw[5] = n1.y; nw[6] = n1.z; nw[7] = n1.w;
                } else {
                    const float4 n0 = __ldg(reinterpret_cast<const float4*>(nwBuf) + hv);
                    nw[0] = n0.x; nw[1] = n0.y; nw[2] = n0.z; nw[3] = n0.w;
                }
            } else {
                const LongType hBase = hv * kVec;
                #pragma unroll
                for (int j = 0; j < kVec; ++j) nw[j] = moeLoadFloat(nwBuf, nwTypeCode, hBase + j);
            }
            float y[kVec];
            #pragma unroll
            for (int j = 0; j < kVec; ++j) y[j] = vReg[c][j] * invRms * nw[j];
            outVec[outBase + hv] = moePackFloatToVec128<T, kEmitAmax>(y, localMax);
        }
    }

    if constexpr (kEmitAmax) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const uint32_t other = __shfl_xor_sync(0xffffffffu, localMax, offset);
            if (other > localMax) localMax = other;
        }
        __shared__ uint32_t sWarpMax[8];
        if (lane == 0) sWarpMax[warpId] = localMax;
        __syncthreads();
        if (tid == 0) {
            uint32_t bMax = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (sWarpMax[w] > bMax) bMax = sWarpMax[w];
            }
            if (bMax > 0u) atomicMax(amaxOut, bMax);
        }
    }
}

template <bool kEmitAmax>
SD_KERNEL __launch_bounds__(256, 2) void wideStreamReadRmsNormKernel(
    const void* __restrict__ sBuf, int sTypeCode,
    const void* __restrict__ rwBuf, int rwTypeCode,
    const void* __restrict__ nwBuf, int nwTypeCode,
    void* __restrict__ outBuf, int outTypeCode,
    LongType numTokens, int S, LongType H, float eps,
    bool useSmemCache, uint32_t* __restrict__ amaxOut) {
    extern __shared__ float sDyn[];
    __shared__ float sReadW[16];
    __shared__ float sWarpSum[8];
    __shared__ float sInvRms;

    const LongType tok = static_cast<LongType>(blockIdx.x);
    if (tok >= numTokens) return;

    if (threadIdx.x < S && threadIdx.x < 16) {
        sReadW[threadIdx.x] = moeLoadFloat(rwBuf, rwTypeCode, threadIdx.x);
    }
    __syncthreads();

    const LongType base = tok * static_cast<LongType>(S) * H;
    float localSumSq = 0.0f;

    if (S == 3) {
        const float w0 = sReadW[0];
        const float w1 = sReadW[1];
        const float w2 = sReadW[2];
        for (LongType h = threadIdx.x; h < H; h += blockDim.x) {
            const float v = moeLoadFloat(sBuf, sTypeCode, base + h) * w0
                          + moeLoadFloat(sBuf, sTypeCode, base + H + h) * w1
                          + moeLoadFloat(sBuf, sTypeCode, base + 2 * H + h) * w2;
            if (useSmemCache) sDyn[h] = v;
            localSumSq = fmaf(v, v, localSumSq);
        }
    } else {
        for (LongType h = threadIdx.x; h < H; h += blockDim.x) {
            float v = 0.0f;
            for (int s = 0; s < S; ++s) {
                const float ws = (s < 16) ? sReadW[s] : moeLoadFloat(rwBuf, rwTypeCode, s);
                v = fmaf(moeLoadFloat(sBuf, sTypeCode, base + static_cast<LongType>(s) * H + h), ws, v);
            }
            if (useSmemCache) sDyn[h] = v;
            localSumSq = fmaf(v, v, localSumSq);
        }
    }

    localSumSq = moeWarpReduceSum(localSumSq);
    const int warpId = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) sWarpSum[warpId] = localSumSq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total += sWarpSum[w];
        sInvRms = rsqrtf(total / static_cast<float>(H) + eps);
    }
    __syncthreads();

    const float invRms = sInvRms;
    const bool isBf16 = (outTypeCode == 2);
    uint32_t localMax = 0u;

    for (LongType h = threadIdx.x; h < H; h += blockDim.x) {
        float v;
        if (useSmemCache) {
            v = sDyn[h];
        } else if (S == 3) {
            v = moeLoadFloat(sBuf, sTypeCode, base + h) * sReadW[0]
              + moeLoadFloat(sBuf, sTypeCode, base + H + h) * sReadW[1]
              + moeLoadFloat(sBuf, sTypeCode, base + 2 * H + h) * sReadW[2];
        } else {
            v = 0.0f;
            for (int s = 0; s < S; ++s) {
                const float ws = (s < 16) ? sReadW[s] : moeLoadFloat(rwBuf, rwTypeCode, s);
                v = fmaf(moeLoadFloat(sBuf, sTypeCode, base + static_cast<LongType>(s) * H + h), ws, v);
            }
        }
        const float y = v * invRms * moeLoadFloat(nwBuf, nwTypeCode, h);
        const LongType outIdx = tok * H + h;
        if constexpr (kEmitAmax) {
            if (isBf16) {
                const bfloat16 b = static_cast<bfloat16>(y);
                reinterpret_cast<bfloat16*>(outBuf)[outIdx] = b;
                uint16_t raw = 0;
                memcpy(&raw, &b, sizeof(uint16_t));
                const uint32_t m = moeFiniteAbs16(raw, true);
                if (m > localMax) localMax = m;
            } else {
                const float16 hf = static_cast<float16>(y);
                reinterpret_cast<float16*>(outBuf)[outIdx] = hf;
                uint16_t raw = 0;
                memcpy(&raw, &hf, sizeof(uint16_t));
                const uint32_t m = moeFiniteAbs16(raw, false);
                if (m > localMax) localMax = m;
            }
        } else {
            moeStoreFloat(outBuf, outTypeCode, outIdx, y);
        }
    }

    if constexpr (kEmitAmax) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const uint32_t other = __shfl_xor_sync(0xffffffffu, localMax, offset);
            if (other > localMax) localMax = other;
        }
        __shared__ uint32_t sWarpMax[8];
        if (lane == 0) sWarpMax[warpId] = localMax;
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t bMax = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (sWarpMax[w] > bMax) bMax = sWarpMax[w];
            }
            if (bMax > 0u) atomicMax(amaxOut, bMax);
        }
    }
}

template <typename Upd16T>
SD_KERNEL __launch_bounds__(256, 4) void wideStreamMixWriteF32With16UpdateVecKernel(
    const float4* __restrict__ sVec,
    const void* __restrict__ mBuf, int mTypeCode,
    const void* __restrict__ wBuf, int wTypeCode,
    const uint2* __restrict__ uVec,
    float4* __restrict__ outVec,
    LongType numTokens, int S, LongType vecH, bool aliased) {
    __shared__ float sMix[64];
    __shared__ float sWrite[8];
    if (threadIdx.x < static_cast<unsigned int>(S * S)) {
        sMix[threadIdx.x] = moeLoadFloat(mBuf, mTypeCode, threadIdx.x);
    }
    if (threadIdx.x < static_cast<unsigned int>(S)) {
        sWrite[threadIdx.x] = moeLoadFloat(wBuf, wTypeCode, threadIdx.x);
    }
    __syncthreads();

    const LongType hv = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (hv >= vecH) return;

    if (S == 3) {
        const float m00 = sMix[0], m01 = sMix[1], m02 = sMix[2];
        const float m10 = sMix[3], m11 = sMix[4], m12 = sMix[5];
        const float m20 = sMix[6], m21 = sMix[7], m22 = sMix[8];
        const float w0 = sWrite[0], w1 = sWrite[1], w2 = sWrite[2];
        for (LongType tok = blockIdx.y; tok < numTokens; tok += gridDim.y) {
            const LongType base = tok * 3 * vecH + hv;
            const float4 x0 = aliased ? sVec[base] : __ldg(sVec + base);
            const float4 x1 = aliased ? sVec[base + vecH] : __ldg(sVec + base + vecH);
            const float4 x2 = aliased ? sVec[base + 2 * vecH] : __ldg(sVec + base + 2 * vecH);
            float u[4];
            moeUnpackVec64ToFloat4<Upd16T>(__ldg(uVec + tok * vecH + hv), u);
            float4 y0, y1, y2;
            y0.x = fmaf(m00, x0.x, fmaf(m01, x1.x, fmaf(m02, x2.x, w0 * u[0])));
            y0.y = fmaf(m00, x0.y, fmaf(m01, x1.y, fmaf(m02, x2.y, w0 * u[1])));
            y0.z = fmaf(m00, x0.z, fmaf(m01, x1.z, fmaf(m02, x2.z, w0 * u[2])));
            y0.w = fmaf(m00, x0.w, fmaf(m01, x1.w, fmaf(m02, x2.w, w0 * u[3])));
            outVec[base] = y0;
            y1.x = fmaf(m10, x0.x, fmaf(m11, x1.x, fmaf(m12, x2.x, w1 * u[0])));
            y1.y = fmaf(m10, x0.y, fmaf(m11, x1.y, fmaf(m12, x2.y, w1 * u[1])));
            y1.z = fmaf(m10, x0.z, fmaf(m11, x1.z, fmaf(m12, x2.z, w1 * u[2])));
            y1.w = fmaf(m10, x0.w, fmaf(m11, x1.w, fmaf(m12, x2.w, w1 * u[3])));
            outVec[base + vecH] = y1;
            y2.x = fmaf(m20, x0.x, fmaf(m21, x1.x, fmaf(m22, x2.x, w2 * u[0])));
            y2.y = fmaf(m20, x0.y, fmaf(m21, x1.y, fmaf(m22, x2.y, w2 * u[1])));
            y2.z = fmaf(m20, x0.z, fmaf(m21, x1.z, fmaf(m22, x2.z, w2 * u[2])));
            y2.w = fmaf(m20, x0.w, fmaf(m21, x1.w, fmaf(m22, x2.w, w2 * u[3])));
            outVec[base + 2 * vecH] = y2;
        }
    } else {
        const float w0 = sWrite[0], w1 = sWrite[1], w2 = sWrite[2], w3 = sWrite[3];
        for (LongType tok = blockIdx.y; tok < numTokens; tok += gridDim.y) {
            const LongType base = tok * 4 * vecH + hv;
            const float4 x0 = aliased ? sVec[base] : __ldg(sVec + base);
            const float4 x1 = aliased ? sVec[base + vecH] : __ldg(sVec + base + vecH);
            const float4 x2 = aliased ? sVec[base + 2 * vecH] : __ldg(sVec + base + 2 * vecH);
            const float4 x3 = aliased ? sVec[base + 3 * vecH] : __ldg(sVec + base + 3 * vecH);
            float u[4];
            moeUnpackVec64ToFloat4<Upd16T>(__ldg(uVec + tok * vecH + hv), u);
            const float ws[4] = {w0, w1, w2, w3};
            #pragma unroll
            for (int so = 0; so < 4; ++so) {
                const float m0 = sMix[so * 4 + 0];
                const float m1 = sMix[so * 4 + 1];
                const float m2 = sMix[so * 4 + 2];
                const float m3 = sMix[so * 4 + 3];
                const float wso = ws[so];
                float4 y;
                y.x = fmaf(m3, x3.x, fmaf(m2, x2.x, fmaf(m1, x1.x, fmaf(m0, x0.x, wso * u[0]))));
                y.y = fmaf(m3, x3.y, fmaf(m2, x2.y, fmaf(m1, x1.y, fmaf(m0, x0.y, wso * u[1]))));
                y.z = fmaf(m3, x3.z, fmaf(m2, x2.z, fmaf(m1, x1.z, fmaf(m0, x0.z, wso * u[2]))));
                y.w = fmaf(m3, x3.w, fmaf(m2, x2.w, fmaf(m1, x1.w, fmaf(m0, x0.w, wso * u[3]))));
                outVec[base + static_cast<LongType>(so) * vecH] = y;
            }
        }
    }
}

template <typename T>
SD_KERNEL __launch_bounds__(256, 4) void wideStreamMixWriteVecKernel(
    const uint4* __restrict__ sVec,
    const void* __restrict__ mBuf, int mTypeCode,
    const void* __restrict__ wBuf, int wTypeCode,
    const uint4* __restrict__ uVec,
    uint4* __restrict__ outVec,
    LongType numTokens, int S, LongType vecH, bool aliased) {
    constexpr int kVec = static_cast<int>(16 / sizeof(T));
    __shared__ float sMix[64];
    __shared__ float sWrite[8];
    if (threadIdx.x < static_cast<unsigned int>(S * S)) {
        sMix[threadIdx.x] = moeLoadFloat(mBuf, mTypeCode, threadIdx.x);
    }
    if (threadIdx.x < static_cast<unsigned int>(S)) {
        sWrite[threadIdx.x] = moeLoadFloat(wBuf, wTypeCode, threadIdx.x);
    }
    __syncthreads();

    const LongType hv = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (hv >= vecH) return;
    uint32_t dummyMax = 0u;

    if (S == 3) {
        const float m00 = sMix[0], m01 = sMix[1], m02 = sMix[2];
        const float m10 = sMix[3], m11 = sMix[4], m12 = sMix[5];
        const float m20 = sMix[6], m21 = sMix[7], m22 = sMix[8];
        const float w0 = sWrite[0], w1 = sWrite[1], w2 = sWrite[2];
        for (LongType tok = blockIdx.y; tok < numTokens; tok += gridDim.y) {
            const LongType base = tok * 3 * vecH + hv;
            float x0[kVec], x1[kVec], x2[kVec], u[kVec], y[kVec];
            moeUnpackVec128ToFloat<T>(aliased ? sVec[base] : __ldg(sVec + base), x0);
            moeUnpackVec128ToFloat<T>(aliased ? sVec[base + vecH] : __ldg(sVec + base + vecH), x1);
            moeUnpackVec128ToFloat<T>(aliased ? sVec[base + 2 * vecH] : __ldg(sVec + base + 2 * vecH), x2);
            moeUnpackVec128ToFloat<T>(__ldg(uVec + tok * vecH + hv), u);
            #pragma unroll
            for (int j = 0; j < kVec; ++j) y[j] = fmaf(m00, x0[j], fmaf(m01, x1[j], fmaf(m02, x2[j], w0 * u[j])));
            outVec[base] = moePackFloatToVec128<T, false>(y, dummyMax);
            #pragma unroll
            for (int j = 0; j < kVec; ++j) y[j] = fmaf(m10, x0[j], fmaf(m11, x1[j], fmaf(m12, x2[j], w1 * u[j])));
            outVec[base + vecH] = moePackFloatToVec128<T, false>(y, dummyMax);
            #pragma unroll
            for (int j = 0; j < kVec; ++j) y[j] = fmaf(m20, x0[j], fmaf(m21, x1[j], fmaf(m22, x2[j], w2 * u[j])));
            outVec[base + 2 * vecH] = moePackFloatToVec128<T, false>(y, dummyMax);
        }
    } else {
        // S == 4 (NemoChonk / Hyper-Connections 4-stream): keep all 4 uint4 streams in registers (0 stack!)
        const float w0 = sWrite[0], w1 = sWrite[1], w2 = sWrite[2], w3 = sWrite[3];
        for (LongType tok = blockIdx.y; tok < numTokens; tok += gridDim.y) {
            const LongType base = tok * 4 * vecH + hv;
            const uint4 r0 = aliased ? sVec[base] : __ldg(sVec + base);
            const uint4 r1 = aliased ? sVec[base + vecH] : __ldg(sVec + base + vecH);
            const uint4 r2 = aliased ? sVec[base + 2 * vecH] : __ldg(sVec + base + 2 * vecH);
            const uint4 r3 = aliased ? sVec[base + 3 * vecH] : __ldg(sVec + base + 3 * vecH);
            float u[kVec];
            moeUnpackVec128ToFloat<T>(__ldg(uVec + tok * vecH + hv), u);
            float x0[kVec], x1[kVec], x2[kVec], x3[kVec], y[kVec];
            moeUnpackVec128ToFloat<T>(r0, x0);
            moeUnpackVec128ToFloat<T>(r1, x1);
            moeUnpackVec128ToFloat<T>(r2, x2);
            moeUnpackVec128ToFloat<T>(r3, x3);
            const float ws[4] = {w0, w1, w2, w3};
            #pragma unroll
            for (int so = 0; so < 4; ++so) {
                const float m0 = sMix[so * 4 + 0];
                const float m1 = sMix[so * 4 + 1];
                const float m2 = sMix[so * 4 + 2];
                const float m3 = sMix[so * 4 + 3];
                const float wso = ws[so];
                #pragma unroll
                for (int j = 0; j < kVec; ++j) {
                    float acc = wso * u[j];
                    acc = fmaf(m0, x0[j], acc);
                    acc = fmaf(m1, x1[j], acc);
                    acc = fmaf(m2, x2[j], acc);
                    acc = fmaf(m3, x3[j], acc);
                    y[j] = acc;
                }
                outVec[base + static_cast<LongType>(so) * vecH] = moePackFloatToVec128<T, false>(y, dummyMax);
            }
        }
    }
}

SD_KERNEL __launch_bounds__(256, 4) void wideStreamMixWriteKernel(
    const void* __restrict__ sBuf, int sTypeCode,
    const void* __restrict__ mBuf, int mTypeCode,
    const void* __restrict__ wBuf, int wTypeCode,
    const void* __restrict__ uBuf, int uTypeCode,
    void* __restrict__ outBuf, int outTypeCode,
    LongType numTokens, int S, LongType H) {
    __shared__ float sMix[256];
    __shared__ float sWrite[16];
    if (S <= 16) {
        if (threadIdx.x < S * S) sMix[threadIdx.x] = moeLoadFloat(mBuf, mTypeCode, threadIdx.x);
        if (threadIdx.x < S) sWrite[threadIdx.x] = moeLoadFloat(wBuf, wTypeCode, threadIdx.x);
    }
    __syncthreads();

    const LongType total = numTokens * H;
    const LongType start = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;

    if (S == 3) {
        const float m00 = sMix[0], m01 = sMix[1], m02 = sMix[2];
        const float m10 = sMix[3], m11 = sMix[4], m12 = sMix[5];
        const float m20 = sMix[6], m21 = sMix[7], m22 = sMix[8];
        const float w0 = sWrite[0], w1 = sWrite[1], w2 = sWrite[2];
        for (LongType idx = start; idx < total; idx += step) {
            const LongType tok = idx / H;
            const LongType h = idx - tok * H;
            const LongType base = tok * 3 * H + h;
            const float x0 = moeLoadFloat(sBuf, sTypeCode, base);
            const float x1 = moeLoadFloat(sBuf, sTypeCode, base + H);
            const float x2 = moeLoadFloat(sBuf, sTypeCode, base + 2 * H);
            const float u = moeLoadFloat(uBuf, uTypeCode, idx);
            moeStoreFloat(outBuf, outTypeCode, base,         fmaf(m00, x0, fmaf(m01, x1, fmaf(m02, x2, w0 * u))));
            moeStoreFloat(outBuf, outTypeCode, base + H,     fmaf(m10, x0, fmaf(m11, x1, fmaf(m12, x2, w1 * u))));
            moeStoreFloat(outBuf, outTypeCode, base + 2 * H, fmaf(m20, x0, fmaf(m21, x1, fmaf(m22, x2, w2 * u))));
        }
    } else {
        for (LongType idx = start; idx < total; idx += step) {
            const LongType tok = idx / H;
            const LongType h = idx - tok * H;
            const LongType base = tok * static_cast<LongType>(S) * H + h;
            const float u = moeLoadFloat(uBuf, uTypeCode, idx);
            for (int so = 0; so < S; ++so) {
                const float ws = (S <= 16) ? sWrite[so] : moeLoadFloat(wBuf, wTypeCode, so);
                float acc = ws * u;
                for (int si = 0; si < S; ++si) {
                    const float ms = (S <= 16) ? sMix[so * S + si] : moeLoadFloat(mBuf, mTypeCode, so * S + si);
                    acc = fmaf(ms, moeLoadFloat(sBuf, sTypeCode, base + static_cast<LongType>(si) * H), acc);
                }
                moeStoreFloat(outBuf, outTypeCode, base + static_cast<LongType>(so) * H, acc);
            }
        }
    }
}

SD_DEVICE SD_INLINE uint32_t dsaFloatToOrdered(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

SD_DEVICE SD_INLINE float dsaOrderedToFloat(uint32_t u) {
    const uint32_t bits = (u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u;
    return __uint_as_float(bits);
}

struct MoeIndexArg {
    const void* buf;
    bool isInt64;
    LongType batchStride;

    SD_DEVICE SD_INLINE LongType load(LongType b) const {
        return moeLoadIndex(buf, isInt64, b * batchStride);
    }
};

static inline MoeIndexArg makeMoeIndexArg(NDArray* arr, LongType B) {
    const bool isInt64 = (arr->dataType() == DataType::INT64);
    const LongType batchStride = (arr->lengthOf() > 1 && arr->lengthOf() >= B) ? arr->strideAt(0) : 0LL;
    return MoeIndexArg{arr->specialBuffer(), isInt64, batchStride};
}

SD_KERNEL __launch_bounds__(256, 4) void dsaUpdateQsaKCacheKernel(
    const void* __restrict__ pastBuf, int pastTypeCode,
    const void* __restrict__ idxKBuf, int kTypeCode,
    MoeIndexArg cachePosArg,
    void* __restrict__ outBuf, int outTypeCode,
    LongType B, LongType Tq, LongType Tk, LongType Didx) {
    const LongType total = B * Tk * Didx;
    const LongType start = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
    for (LongType i = start; i < total; i += step) {
        const LongType d = i % Didx;
        const LongType bk = i / Didx;
        const LongType k = bk % Tk;
        const LongType b = bk / Tk;
        const LongType cachePos = cachePosArg.load(b);
        float val;
        if (k >= cachePos && k < cachePos + Tq) {
            val = moeLoadFloat(idxKBuf, kTypeCode, ((b * Tq + (k - cachePos)) * Didx) + d);
        } else {
            val = moeLoadFloat(pastBuf, pastTypeCode, i);
        }
        moeStoreFloat(outBuf, outTypeCode, i, val);
    }
}

// Round 151: In-place QSA K-cache scatter when pastBuf == outBuf (same dtype):
// updates ONLY the B * Tq * Didx newly written rows at [cachePos .. cachePos + Tq).
SD_KERNEL __launch_bounds__(256, 4) void dsaUpdateQsaKCacheInPlaceKernel(
    const void* __restrict__ idxKBuf, int kTypeCode,
    MoeIndexArg cachePosArg,
    void* __restrict__ outBuf, int outTypeCode,
    LongType B, LongType Tq, LongType Tk, LongType Didx) {
    const LongType totalNew = B * Tq * Didx;
    const LongType start = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
    if (B == 1 && Tq == 1) {
        const LongType cachePos = cachePosArg.load(0);
        if (cachePos < 0 || cachePos >= Tk) return;
        const LongType baseOut = cachePos * Didx;
        for (LongType d = start; d < Didx; d += step) {
            moeStoreFloat(outBuf, outTypeCode, baseOut + d, moeLoadFloat(idxKBuf, kTypeCode, d));
        }
        return;
    }
    for (LongType i = start; i < totalNew; i += step) {
        const LongType d = i % Didx;
        const LongType bt = i / Didx;
        const LongType t = bt % Tq;
        const LongType b = bt / Tq;
        const LongType k = cachePosArg.load(b) + t;
        if (k >= 0 && k < Tk) {
            moeStoreFloat(outBuf, outTypeCode, ((b * Tk + k) * Didx) + d, moeLoadFloat(idxKBuf, kTypeCode, i));
        }
    }
}

// Round 151: 128-bit vectorized (uint4) out-of-place QSA K-cache update for same-dtype 16B-aligned rows.
// Eliminates scalar 16-bit traffic and 64-bit integer div/mod on power-of-2 dVec (e.g. Didx=128 BF16 -> dVec=16).
SD_KERNEL __launch_bounds__(256, 4) void dsaUpdateQsaKCacheVec128Kernel(
    const uint4* __restrict__ pastVec,
    const uint4* __restrict__ idxKVec,
    MoeIndexArg cachePosArg,
    uint4* __restrict__ outVec,
    LongType B, LongType Tq, LongType Tk, LongType dVec, int dShift) {
    const LongType totalVec = B * Tk * dVec;
    const LongType start = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
    if (B == 1 && dShift >= 0) {
        const LongType cachePos = cachePosArg.load(0);
        const LongType dMask = (1LL << dShift) - 1LL;
        for (LongType i = start; i < totalVec; i += step) {
            const LongType k = i >> dShift;
            if (k >= cachePos && k < cachePos + Tq) {
                const LongType d = i & dMask;
                outVec[i] = __ldg(idxKVec + ((k - cachePos) << dShift) + d);
            } else {
                outVec[i] = __ldg(pastVec + i);
            }
        }
        return;
    }
    const LongType dMask = (dShift >= 0) ? ((1LL << dShift) - 1LL) : 0LL;
    for (LongType i = start; i < totalVec; i += step) {
        const LongType d = (dShift >= 0) ? (i & dMask) : (i % dVec);
        const LongType bk = (dShift >= 0) ? (i >> dShift) : (i / dVec);
        const LongType k = (B == 1) ? bk : (bk % Tk);
        const LongType b = (B == 1) ? 0LL : (bk / Tk);
        const LongType cachePos = cachePosArg.load(b);
        if (k >= cachePos && k < cachePos + Tq) {
            outVec[i] = __ldg(idxKVec + (((b * Tq + (k - cachePos)) * dVec) + d));
        } else {
            outVec[i] = __ldg(pastVec + i);
        }
    }
}

// Round 151: Fast float4 (LDG.128) causal mask validity pre-scan (128 threads, ZERO barriers inside loop).
// Computes totalValid and exact [minValidK, maxValidK] across [0, Tk) so short contexts (<= topK)
// short-circuit completely and long contexts restrict Q@K^T + radix-select strictly to active keys.
SD_DEVICE SD_INLINE void dsaScanMaskValidRange(
    const float* __restrict__ maskRow, LongType Tk, int tid,
    int* __restrict__ sWarpCount, LongType* __restrict__ sWarpMin, LongType* __restrict__ sWarpMax,
    int& sBlockCount, LongType& sMinValidK, LongType& sMaxValidK) {
    int localValid = 0;
    LongType localMin = Tk;
    LongType localMax = -1LL;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(maskRow) & 15u) == 0u);
    if (aligned4) {
        const LongType n4 = Tk >> 2;
        const float4* m4 = reinterpret_cast<const float4*>(maskRow);
        for (LongType v = tid; v < n4; v += 128) {
            const float4 vals = __ldg(m4 + v);
            const LongType base = v << 2;
            if (vals.x > -1.0e4f) { ++localValid; if (base < localMin) localMin = base; if (base > localMax) localMax = base; }
            if (vals.y > -1.0e4f) { ++localValid; if (base + 1 < localMin) localMin = base + 1; if (base + 1 > localMax) localMax = base + 1; }
            if (vals.z > -1.0e4f) { ++localValid; if (base + 2 < localMin) localMin = base + 2; if (base + 2 > localMax) localMax = base + 2; }
            if (vals.w > -1.0e4f) { ++localValid; if (base + 3 < localMin) localMin = base + 3; if (base + 3 > localMax) localMax = base + 3; }
        }
        for (LongType k = (n4 << 2) + tid; k < Tk; k += 128) {
            if (__ldg(maskRow + k) > -1.0e4f) {
                ++localValid;
                if (k < localMin) localMin = k;
                if (k > localMax) localMax = k;
            }
        }
    } else {
        for (LongType k = tid; k < Tk; k += 128) {
            if (__ldg(maskRow + k) > -1.0e4f) {
                ++localValid;
                if (k < localMin) localMin = k;
                if (k > localMax) localMax = k;
            }
        }
    }

    const int warpId = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        localValid += __shfl_down_sync(0xffffffffu, localValid, offset);
        const LongType oMin = __shfl_down_sync(0xffffffffu, localMin, offset);
        const LongType oMax = __shfl_down_sync(0xffffffffu, localMax, offset);
        if (oMin < localMin) localMin = oMin;
        if (oMax > localMax) localMax = oMax;
    }
    if (lane == 0) {
        sWarpCount[warpId] = localValid;
        sWarpMin[warpId] = localMin;
        sWarpMax[warpId] = localMax;
    }
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
        LongType bMin = Tk;
        LongType bMax = -1LL;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            tot += sWarpCount[w];
            if (sWarpMin[w] < bMin) bMin = sWarpMin[w];
            if (sWarpMax[w] > bMax) bMax = sWarpMax[w];
        }
        sBlockCount = tot;
        sMinValidK = bMin;
        sMaxValidK = bMax;
    }
    __syncthreads();
}

SD_DEVICE SD_INLINE void dsaCopyMaskRowRaw(
    const float* __restrict__ maskRow, float* __restrict__ outRow, LongType Tk, int tid) {
    const bool aligned4 = (((reinterpret_cast<uintptr_t>(maskRow) | reinterpret_cast<uintptr_t>(outRow)) & 15u) == 0u);
    if (aligned4) {
        const LongType n4 = Tk >> 2;
        const float4* m4 = reinterpret_cast<const float4*>(maskRow);
        float4* o4 = reinterpret_cast<float4*>(outRow);
        for (LongType v = tid; v < n4; v += 128) o4[v] = __ldg(m4 + v);
        for (LongType k = (n4 << 2) + tid; k < Tk; k += 128) outRow[k] = __ldg(maskRow + k);
    } else {
        for (LongType k = tid; k < Tk; k += 128) outRow[k] = __ldg(maskRow + k);
    }
}

SD_DEVICE SD_INLINE void dsaCopyMaskRowClampedRange(
    const float* __restrict__ maskRow, float* __restrict__ outRow, LongType beginK, LongType endK, float maskFill, int tid) {
    if (beginK >= endK) return;
    LongType k0 = beginK;
    const bool aligned4 = (((reinterpret_cast<uintptr_t>(maskRow) | reinterpret_cast<uintptr_t>(outRow)) & 15u) == 0u);
    if (aligned4) {
        const LongType alignedStart = (beginK + 3LL) & ~3LL;
        const LongType alignedEnd = endK & ~3LL;
        if (alignedStart < alignedEnd) {
            for (LongType k = beginK + tid; k < alignedStart; k += 128) {
                const float cm = __ldg(maskRow + k);
                outRow[k] = (cm > -1.0e4f) ? cm : maskFill;
            }
            const float4* m4 = reinterpret_cast<const float4*>(maskRow);
            float4* o4 = reinterpret_cast<float4*>(outRow);
            const LongType vStart = alignedStart >> 2;
            const LongType vEnd = alignedEnd >> 2;
            for (LongType v = vStart + tid; v < vEnd; v += 128) {
                float4 vals = __ldg(m4 + v);
                vals.x = (vals.x > -1.0e4f) ? vals.x : maskFill;
                vals.y = (vals.y > -1.0e4f) ? vals.y : maskFill;
                vals.z = (vals.z > -1.0e4f) ? vals.z : maskFill;
                vals.w = (vals.w > -1.0e4f) ? vals.w : maskFill;
                o4[v] = vals;
            }
            k0 = alignedEnd;
        }
    }
    for (LongType k = k0 + tid; k < endK; k += 128) {
        const float cm = __ldg(maskRow + k);
        outRow[k] = (cm > -1.0e4f) ? cm : maskFill;
    }
}

SD_DEVICE SD_INLINE void dsaCopyMaskRowClamped(
    const float* __restrict__ maskRow, float* __restrict__ outRow, LongType Tk, float maskFill, int tid) {
    dsaCopyMaskRowClampedRange(maskRow, outRow, 0LL, Tk, maskFill, tid);
}

SD_DEVICE SD_INLINE void dsaApplyTopkMaskRange(
    const uint32_t* __restrict__ ordRow, const float* __restrict__ maskRow,
    float* __restrict__ outRow, LongType beginK, LongType endK,
    uint32_t kthOrd, float maskFill, int tid) {
    if (beginK >= endK) return;
    LongType k0 = beginK;
    const bool aligned4 = (((reinterpret_cast<uintptr_t>(ordRow) |
                             reinterpret_cast<uintptr_t>(maskRow) |
                             reinterpret_cast<uintptr_t>(outRow)) & 15u) == 0u);
    if (aligned4) {
        const LongType alignedStart = (beginK + 3LL) & ~3LL;
        const LongType alignedEnd = endK & ~3LL;
        if (alignedStart < alignedEnd) {
            for (LongType k = beginK + tid; k < alignedStart; k += 128) {
                const uint32_t ord = __ldg(ordRow + k);
                outRow[k] = (ord != 0u && ord >= kthOrd) ? __ldg(maskRow + k) : maskFill;
            }
            const uint4* oIn4 = reinterpret_cast<const uint4*>(ordRow);
            const float4* m4 = reinterpret_cast<const float4*>(maskRow);
            float4* out4 = reinterpret_cast<float4*>(outRow);
            const LongType vStart = alignedStart >> 2;
            const LongType vEnd = alignedEnd >> 2;
            for (LongType v = vStart + tid; v < vEnd; v += 128) {
                const uint4 ov = __ldg(oIn4 + v);
                const float4 mv = __ldg(m4 + v);
                float4 rv;
                rv.x = (ov.x != 0u && ov.x >= kthOrd) ? mv.x : maskFill;
                rv.y = (ov.y != 0u && ov.y >= kthOrd) ? mv.y : maskFill;
                rv.z = (ov.z != 0u && ov.z >= kthOrd) ? mv.z : maskFill;
                rv.w = (ov.w != 0u && ov.w >= kthOrd) ? mv.w : maskFill;
                out4[v] = rv;
            }
            k0 = alignedEnd;
        }
    }
    for (LongType k = k0 + tid; k < endK; k += 128) {
        const uint32_t ord = __ldg(ordRow + k);
        outRow[k] = (ord != 0u && ord >= kthOrd) ? __ldg(maskRow + k) : maskFill;
    }
}

SD_DEVICE SD_INLINE void dsaFillMaskRange(
    float* __restrict__ outRow, LongType beginK, LongType endK, float maskFill, int tid) {
    if (beginK >= endK) return;
    LongType k0 = beginK;
    if (((reinterpret_cast<uintptr_t>(outRow) & 15u) == 0u)) {
        const LongType alignedStart = (beginK + 3LL) & ~3LL;
        const LongType alignedEnd = endK & ~3LL;
        if (alignedStart < alignedEnd) {
            for (LongType k = beginK + tid; k < alignedStart; k += 128) outRow[k] = maskFill;
            float4* o4 = reinterpret_cast<float4*>(outRow);
            const float4 fv = make_float4(maskFill, maskFill, maskFill, maskFill);
            const LongType vStart = alignedStart >> 2;
            const LongType vEnd = alignedEnd >> 2;
            for (LongType v = vStart + tid; v < vEnd; v += 128) o4[v] = fv;
            k0 = alignedEnd;
        }
    }
    for (LongType k = k0 + tid; k < endK; k += 128) outRow[k] = maskFill;
}

// 4-pass 256-bin radix topK threshold finder in shared memory (replaces 32-pass global binary search:
// 8x fewer passes, zero maskRow reads during selection, 100% bit-identical to 32-step binary search).
// Round 167: vectorized uint4 (LDG.128) ordRow loads when 16B-aligned.
SD_DEVICE SD_INLINE uint32_t dsaRadixTopKThreshold(
    const uint32_t* __restrict__ ordRow, LongType kStart, LongType kEnd, int topK,
    uint32_t* __restrict__ sHist, uint32_t& sPrefix, int& sRemK) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        sPrefix = 0u;
        sRemK = topK;
    }
    __syncthreads();
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(ordRow) & 15u) == 0u);
    const LongType alignedStart = (kStart + 3LL) & ~3LL;
    const LongType alignedEnd = kEnd & ~3LL;
    const bool useVec4 = aligned4 && (alignedStart < alignedEnd);
    const uint4* ord4 = reinterpret_cast<const uint4*>(ordRow);
    const LongType vStart = alignedStart >> 2;
    const LongType vEnd = alignedEnd >> 2;

    uint32_t prefixMask = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        sHist[tid] = 0u;
        sHist[tid + 128] = 0u;
        __syncthreads();
        const uint32_t curPrefix = sPrefix;
        if (useVec4) {
            for (LongType k = kStart + tid; k < alignedStart; k += 128) {
                const uint32_t ord = __ldg(ordRow + k);
                if (ord != 0u && (ord & prefixMask) == curPrefix) {
                    atomicAdd(&sHist[(ord >> shift) & 255u], 1u);
                }
            }
            for (LongType v = vStart + tid; v < vEnd; v += 128) {
                const uint4 ov = __ldg(ord4 + v);
                if (ov.x != 0u && (ov.x & prefixMask) == curPrefix) atomicAdd(&sHist[(ov.x >> shift) & 255u], 1u);
                if (ov.y != 0u && (ov.y & prefixMask) == curPrefix) atomicAdd(&sHist[(ov.y >> shift) & 255u], 1u);
                if (ov.z != 0u && (ov.z & prefixMask) == curPrefix) atomicAdd(&sHist[(ov.z >> shift) & 255u], 1u);
                if (ov.w != 0u && (ov.w & prefixMask) == curPrefix) atomicAdd(&sHist[(ov.w >> shift) & 255u], 1u);
            }
            for (LongType k = alignedEnd + tid; k < kEnd; k += 128) {
                const uint32_t ord = __ldg(ordRow + k);
                if (ord != 0u && (ord & prefixMask) == curPrefix) {
                    atomicAdd(&sHist[(ord >> shift) & 255u], 1u);
                }
            }
        } else {
            for (LongType k = kStart + tid; k < kEnd; k += 128) {
                const uint32_t ord = __ldg(ordRow + k);
                if (ord != 0u && (ord & prefixMask) == curPrefix) {
                    atomicAdd(&sHist[(ord >> shift) & 255u], 1u);
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            int running = 0;
            const int rem = sRemK;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const int c = static_cast<int>(sHist[b]);
                if (running + c >= rem) {
                    chosen = static_cast<uint32_t>(b);
                    sRemK = rem - running;
                    break;
                }
                running += c;
            }
            sPrefix = curPrefix | (chosen << shift);
        }
        __syncthreads();
        prefixMask |= (0xFFu << shift);
    }
    return sPrefix;
}

// Round 167: Vectorized uint4 (LDG.128 + STS.128) Q and 32-key K-tile SMEM loaders shared by both
// single-CTA prefill (dsaScoreAndTopkMaskTcKernel) and multi-CTA split-KV decode (dsaSplitScoreTcKernel).
SD_DEVICE SD_INLINE void dsaLoadSmemQ16(
    const uint16_t* __restrict__ qPtr, uint16_t* __restrict__ sQ,
    int Hidx, int Didx, int hPad, int dPad, int dStride, int tid) {
    const bool vec16Ok = (Didx == dPad) && ((Didx & 7) == 0) &&
                         ((reinterpret_cast<uintptr_t>(qPtr) & 15u) == 0u);
    if (vec16Ok) {
        const int dVec = Didx >> 3;
        const int dstVecStride = dStride >> 3;
        const uint4* q4 = reinterpret_cast<const uint4*>(qPtr);
        uint4* sQ4 = reinterpret_cast<uint4*>(sQ);
        const int totalVec = hPad * dVec;
        if (dVec == 16) {
            for (int idx = tid; idx < totalVec; idx += 128) {
                const int h = idx >> 4;
                const int dv = idx & 15;
                sQ4[h * dstVecStride + dv] = (h < Hidx) ? __ldg(q4 + idx) : make_uint4(0u, 0u, 0u, 0u);
            }
        } else if (dVec == 8) {
            for (int idx = tid; idx < totalVec; idx += 128) {
                const int h = idx >> 3;
                const int dv = idx & 7;
                sQ4[h * dstVecStride + dv] = (h < Hidx) ? __ldg(q4 + idx) : make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            for (int idx = tid; idx < totalVec; idx += 128) {
                const int h = idx / dVec;
                const int dv = idx - h * dVec;
                sQ4[h * dstVecStride + dv] = (h < Hidx) ? __ldg(q4 + idx) : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    } else {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        for (int h = warp; h < hPad; h += 4) {
            uint16_t* dst = sQ + h * dStride;
            if (h < Hidx) {
                const uint16_t* src = qPtr + static_cast<LongType>(h) * Didx;
                for (int d = lane; d < dPad; d += 32) {
                    dst[d] = (d < Didx) ? __ldg(src + d) : 0u;
                }
            } else {
                for (int d = lane; d < dPad; d += 32) dst[d] = 0u;
            }
        }
    }
}

SD_DEVICE SD_INLINE void dsaLoadSmemKTile16(
    const uint16_t* __restrict__ kCacheBatch, const float* __restrict__ maskRow,
    float* __restrict__ sMask, uint16_t* __restrict__ sK,
    LongType kBase, LongType Tk, int Didx, int dPad, int dStride, float maskFill, int tid) {
    if (tid < 32) {
        const LongType k = kBase + tid;
        sMask[tid] = (k < Tk) ? __ldg(maskRow + k) : maskFill;
    }
    const bool vec16Ok = (Didx == dPad) && ((Didx & 7) == 0) &&
                         ((reinterpret_cast<uintptr_t>(kCacheBatch) & 15u) == 0u);
    if (vec16Ok) {
        const int dVec = Didx >> 3;
        const int dstVecStride = dStride >> 3;
        uint4* sK4 = reinterpret_cast<uint4*>(sK);
        if (dVec == 16) {
            const int rowInIter = tid >> 4;
            const int dv = tid & 15;
            #pragma unroll
            for (int baseR = 0; baseR < 32; baseR += 8) {
                const int kr = baseR + rowInIter;
                const LongType k = kBase + kr;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (k < Tk && __ldg(maskRow + k) > -1.0e4f) {
                    v = __ldg(reinterpret_cast<const uint4*>(kCacheBatch + k * 128LL) + dv);
                }
                sK4[kr * dstVecStride + dv] = v;
            }
        } else if (dVec == 8) {
            const int rowInIter = tid >> 3;
            const int dv = tid & 7;
            #pragma unroll
            for (int baseR = 0; baseR < 32; baseR += 16) {
                const int kr = baseR + rowInIter;
                const LongType k = kBase + kr;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (k < Tk && __ldg(maskRow + k) > -1.0e4f) {
                    v = __ldg(reinterpret_cast<const uint4*>(kCacheBatch + k * 64LL) + dv);
                }
                sK4[kr * dstVecStride + dv] = v;
            }
        } else {
            const int totalVec = 32 * dVec;
            for (int idx = tid; idx < totalVec; idx += 128) {
                const int kr = idx / dVec;
                const int dv = idx - kr * dVec;
                const LongType k = kBase + kr;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (k < Tk && __ldg(maskRow + k) > -1.0e4f) {
                    v = __ldg(reinterpret_cast<const uint4*>(kCacheBatch + k * Didx) + dv);
                }
                sK4[kr * dstVecStride + dv] = v;
            }
        }
    } else {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        for (int kr = warp; kr < 32; kr += 4) {
            uint16_t* dst = sK + kr * dStride;
            const LongType k = kBase + kr;
            if (k < Tk && __ldg(maskRow + k) > -1.0e4f) {
                const uint16_t* src = kCacheBatch + k * Didx;
                for (int d = lane; d < dPad; d += 32) {
                    dst[d] = (d < Didx) ? __ldg(src + d) : 0u;
                }
            } else {
                for (int d = lane; d < dPad; d += 32) dst[d] = 0u;
            }
        }
    }
}

// Round 167: Multi-CTA Split-KV DSA Tensor Core pipeline for small B*Tq (decode & speculative verify).
// Eliminates single-CTA grid=(1,1,1) bottleneck (819us at 5K / 21ms at 131K) by splitting mask scan,
// BF16 Tensor Core scoring, and final mask write across up to 96 CTAs (full SM saturation at BOTH
// short 5K contexts inside 131K KV buffers and full 131K contexts), with 100% CUDA Graph replay safety.
struct alignas(16) DsaSplitScanEntry {
    int32_t validCount;
    int32_t minValidK;
    int32_t maxValidK;
    int32_t pad;
};

struct alignas(16) DsaRowMeta {
    int32_t totalValid;
    int32_t kStart;
    int32_t kEnd;
    uint32_t kthOrd;
};

SD_DEVICE SD_INLINE void dsaReduceSplitScan(
    const DsaSplitScanEntry* __restrict__ rowScan, int numSplits, int32_t Tk32, int tid,
    int32_t* __restrict__ sWarpCount, int32_t* __restrict__ sWarpMin, int32_t* __restrict__ sWarpMax,
    int32_t& sTotalValid, int32_t& sMinK, int32_t& sMaxK) {
    if (tid < 128) {
        int32_t c = 0;
        int32_t mn = Tk32;
        int32_t mx = -1;
        if (tid < numSplits) {
            const int4 e = __ldg(reinterpret_cast<const int4*>(rowScan + tid));
            c = e.x;
            mn = e.y;
            mx = e.z;
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            c += __shfl_down_sync(0xffffffffu, c, offset);
            const int32_t oMin = __shfl_down_sync(0xffffffffu, mn, offset);
            const int32_t oMax = __shfl_down_sync(0xffffffffu, mx, offset);
            if (oMin < mn) mn = oMin;
            if (oMax > mx) mx = oMax;
        }
        if ((tid & 31) == 0) {
            const int w = tid >> 5;
            sWarpCount[w] = c;
            sWarpMin[w] = mn;
            sWarpMax[w] = mx;
        }
    }
    __syncthreads();
    if (tid == 0) {
        int32_t tot = 0;
        int32_t bMin = Tk32;
        int32_t bMax = -1;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            tot += sWarpCount[w];
            if (sWarpMin[w] < bMin) bMin = sWarpMin[w];
            if (sWarpMax[w] > bMax) bMax = sWarpMax[w];
        }
        sTotalValid = tot;
        sMinK = bMin;
        sMaxK = bMax;
    }
    __syncthreads();
}

// Round 172: Under inPlaceCache (pastPtr == outPtr, enabled by GenerationPipeline.enableInPlaceDsaQsaKeyCache),
// every downstream dotProductAttentionV2 kernel bounds attentionBias strictly by AttentionCacheWindow::writtenKV
// = cachePosition + Tq. Bounding DSA mask scan/score/copy/fill to activeTk = cachePosition + Tq eliminates
// ~37.5 GB of dead [writtenKV, 131072) mask traffic per 5K prefill on 131K NemoChonk (100% CUDA Graph safe).
__device__ __forceinline__ LongType dsaResolveActiveTk(
    MoeIndexArg posArg, LongType b, LongType Tq, LongType Tk, bool bounded) {
    if (!bounded || posArg.buf == nullptr) return Tk;
    const LongType rawPos = posArg.load(b);
    if (rawPos >= 0 && rawPos + Tq <= Tk) {
        return rawPos + Tq;
    }
    return Tk;
}

SD_KERNEL __launch_bounds__(128, 4) void dsaSplitScanMaskKernel(
    const float* __restrict__ causalMask, bool maskHasBatch,
    DsaSplitScanEntry* __restrict__ scanOut,
    LongType B, LongType Tq, LongType Tk, int numSplits,
    MoeIndexArg posArg, bool bounded) {
    __shared__ int32_t sWarpCount[4];
    __shared__ int32_t sWarpMin[4];
    __shared__ int32_t sWarpMax[4];

    const int splitIdx = static_cast<int>(blockIdx.x);
    const LongType bq = static_cast<LongType>(blockIdx.y);
    if (splitIdx >= numSplits || bq >= B * Tq) return;

    const LongType b = bq / Tq;
    const LongType q = bq % Tq;
    const LongType activeTk = dsaResolveActiveTk(posArg, b, Tq, Tk, bounded);
    const LongType mBase = ((maskHasBatch ? b : 0) * Tq + q) * Tk;
    const float* maskRow = causalMask + mBase;

    const LongType n4Total = (activeTk + 3LL) >> 2;
    const LongType vBegin = (n4Total * splitIdx) / numSplits;
    const LongType vEnd = (n4Total * (splitIdx + 1)) / numSplits;
    const LongType kBegin = vBegin << 2;
    const LongType kEndRaw = vEnd << 2;
    const LongType kEndSlice = (kEndRaw < activeTk) ? kEndRaw : activeTk;

    const int tid = static_cast<int>(threadIdx.x);
    int32_t localValid = 0;
    int32_t localMin = static_cast<int32_t>(activeTk);
    int32_t localMax = -1;

    if (kBegin < kEndSlice) {
        if ((reinterpret_cast<uintptr_t>(maskRow) & 15u) == 0u) {
            const LongType vFullEnd = kEndSlice >> 2;
            const float4* m4 = reinterpret_cast<const float4*>(maskRow);
            for (LongType v = vBegin + tid; v < vFullEnd; v += 128) {
                const float4 vals = __ldg(m4 + v);
                const int32_t base = static_cast<int32_t>(v << 2);
                if (vals.x > -1.0e4f) { ++localValid; if (base < localMin) localMin = base; if (base > localMax) localMax = base; }
                if (vals.y > -1.0e4f) { ++localValid; if (base + 1 < localMin) localMin = base + 1; if (base + 1 > localMax) localMax = base + 1; }
                if (vals.z > -1.0e4f) { ++localValid; if (base + 2 < localMin) localMin = base + 2; if (base + 2 > localMax) localMax = base + 2; }
                if (vals.w > -1.0e4f) { ++localValid; if (base + 3 < localMin) localMin = base + 3; if (base + 3 > localMax) localMax = base + 3; }
            }
            for (LongType k = (vFullEnd << 2) + tid; k < kEndSlice; k += 128) {
                if (__ldg(maskRow + k) > -1.0e4f) {
                    const int32_t ki = static_cast<int32_t>(k);
                    ++localValid;
                    if (ki < localMin) localMin = ki;
                    if (ki > localMax) localMax = ki;
                }
            }
        } else {
            for (LongType k = kBegin + tid; k < kEndSlice; k += 128) {
                if (__ldg(maskRow + k) > -1.0e4f) {
                    const int32_t ki = static_cast<int32_t>(k);
                    ++localValid;
                    if (ki < localMin) localMin = ki;
                    if (ki > localMax) localMax = ki;
                }
            }
        }
    }

    const int warpId = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        localValid += __shfl_down_sync(0xffffffffu, localValid, offset);
        const int32_t oMin = __shfl_down_sync(0xffffffffu, localMin, offset);
        const int32_t oMax = __shfl_down_sync(0xffffffffu, localMax, offset);
        if (oMin < localMin) localMin = oMin;
        if (oMax > localMax) localMax = oMax;
    }
    if (lane == 0) {
        sWarpCount[warpId] = localValid;
        sWarpMin[warpId] = localMin;
        sWarpMax[warpId] = localMax;
    }
    __syncthreads();
    if (tid == 0) {
        int32_t tot = 0;
        int32_t bMin = static_cast<int32_t>(activeTk);
        int32_t bMax = -1;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            tot += sWarpCount[w];
            if (sWarpMin[w] < bMin) bMin = sWarpMin[w];
            if (sWarpMax[w] > bMax) bMax = sWarpMax[w];
        }
        *reinterpret_cast<int4*>(scanOut + bq * numSplits + splitIdx) = make_int4(tot, bMin, bMax, 0);
    }
}

SD_KERNEL __launch_bounds__(128, 3) void dsaSplitScoreTcKernel(
    const void* __restrict__ qBuf,
    const void* __restrict__ kCacheBuf,
    const void* __restrict__ wBuf, int wTypeCode,
    const float* __restrict__ causalMask, bool maskHasBatch,
    const DsaSplitScanEntry* __restrict__ scanIn,
    float* __restrict__ scoresScratch,
    LongType B, LongType Tq, LongType Hidx, LongType Didx, LongType Tk,
    int topK, float wScale, float maskFill, int numSplits,
    MoeIndexArg posArg, bool bounded) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ uint32_t sRaw[];
    __shared__ int32_t sWarpCount[4];
    __shared__ int32_t sWarpMin[4];
    __shared__ int32_t sWarpMax[4];
    __shared__ int32_t sTotalValid;
    __shared__ int32_t sMinK;
    __shared__ int32_t sMaxK;

    const int splitIdx = static_cast<int>(blockIdx.x);
    const LongType bq = static_cast<LongType>(blockIdx.y);
    if (splitIdx >= numSplits || bq >= B * Tq) return;

    const LongType b = bq / Tq;
    const LongType q = bq % Tq;
    const LongType activeTk = dsaResolveActiveTk(posArg, b, Tq, Tk, bounded);
    const int tid = static_cast<int>(threadIdx.x);
    dsaReduceSplitScan(scanIn + bq * numSplits, numSplits, static_cast<int32_t>(activeTk), tid,
                       sWarpCount, sWarpMin, sWarpMax, sTotalValid, sMinK, sMaxK);
    if (sTotalValid <= topK) return;

    const LongType kStart = static_cast<LongType>(sMinK & ~31);
    const LongType kEndRaw = static_cast<LongType>((sMaxK + 32) & ~31);
    const LongType kEnd = (kEndRaw < activeTk) ? kEndRaw : activeTk;

    const LongType numTiles = (kEnd - kStart + 31LL) >> 5;
    const LongType tileBegin = (numTiles * splitIdx) / numSplits;
    const LongType tileEnd = (numTiles * (splitIdx + 1)) / numSplits;
    if (tileBegin >= tileEnd) return;

    const LongType mBase = ((maskHasBatch ? b : 0) * Tq + q) * Tk;
    const float* maskRow = causalMask + mBase;
    uint32_t* ordRow = reinterpret_cast<uint32_t*>(scoresScratch + bq * Tk);

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int member = lane & 3;
    const int hPad = static_cast<int>(((Hidx + 15) / 16) * 16);
    const int dPad = static_cast<int>(((Didx + 15) / 16) * 16);
    const int dStride = dPad + 8;

    float* sW = reinterpret_cast<float*>(sRaw);
    float* sMask = sW + 64;
    uint16_t* sQ = reinterpret_cast<uint16_t*>(sMask + 32);
    uint16_t* sK = sQ + hPad * dStride;

    if (tid < 64) {
        sW[tid] = (tid < Hidx) ? (moeLoadFloat(wBuf, wTypeCode, bq * Hidx + tid) * wScale) : 0.0f;
    }
    const uint16_t* qPtr = reinterpret_cast<const uint16_t*>(qBuf) + bq * Hidx * Didx;
    dsaLoadSmemQ16(qPtr, sQ, static_cast<int>(Hidx), static_cast<int>(Didx), hPad, dPad, dStride, tid);
    __syncthreads();

    const int kLocalBase = warp * 8;
    const uint16_t* kCacheBatch = reinterpret_cast<const uint16_t*>(kCacheBuf) + b * Tk * Didx;

    for (LongType t = tileBegin; t < tileEnd; ++t) {
        const LongType kBase = kStart + (t << 5);
        dsaLoadSmemKTile16(kCacheBatch, maskRow, sMask, sK, kBase, activeTk,
                           static_cast<int>(Didx), dPad, dStride, maskFill, tid);
        __syncthreads();

        float s0 = 0.0f;
        float s1 = 0.0f;
        for (int hBase = 0; hBase < hPad; hBase += 16) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int d16 = 0; d16 < dPad; d16 += 16) {
                const int kOff0 = d16 + member * 2;
                const int kOff1 = kOff0 + 8;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sQ + (hBase + group) * dStride + kOff0);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sQ + (hBase + group + 8) * dStride + kOff0);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sQ + (hBase + group) * dStride + kOff1);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sQ + (hBase + group + 8) * dStride + kOff1);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sK + (kLocalBase + group) * dStride + kOff0);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sK + (kLocalBase + group) * dStride + kOff1);
                moeMmaM16N8K16Bf16(acc, a0, a1, a2, a3, b0, b1);
            }
            const float w0 = sW[hBase + group];
            const float w1 = sW[hBase + group + 8];
            if (acc[0] > 0.0f) s0 = fmaf(w0, acc[0], s0);
            if (acc[2] > 0.0f) s0 = fmaf(w1, acc[2], s0);
            if (acc[1] > 0.0f) s1 = fmaf(w0, acc[1], s1);
            if (acc[3] > 0.0f) s1 = fmaf(w1, acc[3], s1);
        }

        s0 += __shfl_down_sync(0xffffffffu, s0, 16);
        s1 += __shfl_down_sync(0xffffffffu, s1, 16);
        s0 += __shfl_down_sync(0xffffffffu, s0, 8);
        s1 += __shfl_down_sync(0xffffffffu, s1, 8);
        s0 += __shfl_down_sync(0xffffffffu, s0, 4);
        s1 += __shfl_down_sync(0xffffffffu, s1, 4);

        if (group == 0) {
            const int kl0 = kLocalBase + member * 2;
            const int kl1 = kl0 + 1;
            if (kBase + kl0 < activeTk) {
                const float cm0 = sMask[kl0];
                if (cm0 > -1.0e4f) {
                    const uint32_t o0 = dsaFloatToOrdered(cm0 + s0);
                    ordRow[kBase + kl0] = o0 ? o0 : 1u;
                } else {
                    ordRow[kBase + kl0] = 0u;
                }
            }
            if (kBase + kl1 < activeTk) {
                const float cm1 = sMask[kl1];
                if (cm1 > -1.0e4f) {
                    const uint32_t o1 = dsaFloatToOrdered(cm1 + s1);
                    ordRow[kBase + kl1] = o1 ? o1 : 1u;
                } else {
                    ordRow[kBase + kl1] = 0u;
                }
            }
        }
        if (t + 1 < tileEnd) {
            __syncthreads();
        }
    }
#endif
}

SD_KERNEL __launch_bounds__(512, 2) void dsaSplitRadixThresholdKernel(
    const DsaSplitScanEntry* __restrict__ scanIn,
    const float* __restrict__ scoresScratch,
    DsaRowMeta* __restrict__ metaOut,
    LongType totalQ, LongType Tq, LongType Tk, int topK, int numSplits,
    MoeIndexArg posArg, bool bounded) {
    __shared__ int32_t sWarpCount[4];
    __shared__ int32_t sWarpMin[4];
    __shared__ int32_t sWarpMax[4];
    __shared__ int32_t sTotalValid;
    __shared__ int32_t sMinK;
    __shared__ int32_t sMaxK;
    __shared__ uint32_t sHist[8][256];
    __shared__ uint32_t sPrefix;
    __shared__ int32_t sRemK;

    const LongType bq = static_cast<LongType>(blockIdx.x);
    if (bq >= totalQ) return;

    const LongType activeTk = dsaResolveActiveTk(posArg, bq / Tq, Tq, Tk, bounded);
    const int tid = static_cast<int>(threadIdx.x);
    dsaReduceSplitScan(scanIn + bq * numSplits, numSplits, static_cast<int32_t>(activeTk), tid,
                       sWarpCount, sWarpMin, sWarpMax, sTotalValid, sMinK, sMaxK);
    if (sTotalValid <= topK) {
        if (tid == 0) {
            DsaRowMeta m{sTotalValid, 0, 0, 0u};
            *reinterpret_cast<uint4*>(metaOut + bq) = *reinterpret_cast<const uint4*>(&m);
        }
        return;
    }

    const int32_t kStart32 = sMinK & ~31;
    const int32_t kEndRaw32 = (sMaxK + 32) & ~31;
    const int32_t Tk32 = static_cast<int32_t>(activeTk);
    const int32_t kEnd32 = (kEndRaw32 < Tk32) ? kEndRaw32 : Tk32;
    const LongType kStart = static_cast<LongType>(kStart32);
    const LongType kEnd = static_cast<LongType>(kEnd32);
    const uint32_t* ordRow = reinterpret_cast<const uint32_t*>(scoresScratch + bq * Tk);

    if (tid == 0) {
        sPrefix = 0u;
        sRemK = topK;
    }
    __syncthreads();

    const int bank = (tid >> 5) & 7;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(ordRow) & 15u) == 0u);
    const LongType alignedStart = (kStart + 3LL) & ~3LL;
    const LongType alignedEnd = kEnd & ~3LL;
    const bool useVec4 = aligned4 && (alignedStart < alignedEnd);
    const uint4* ord4 = reinterpret_cast<const uint4*>(ordRow);
    const LongType vStart = alignedStart >> 2;
    const LongType vEnd = alignedEnd >> 2;

    uint32_t prefixMask = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        #pragma unroll
        for (int i = tid; i < 8 * 256; i += 512) {
            sHist[i >> 8][i & 255] = 0u;
        }
        __syncthreads();
        const uint32_t curPrefix = sPrefix;
        if (useVec4) {
            for (LongType k = kStart + tid; k < alignedStart; k += 512) {
                const uint32_t ord = __ldg(ordRow + k);
                if (ord != 0u && (ord & prefixMask) == curPrefix) {
                    atomicAdd(&sHist[bank][(ord >> shift) & 255u], 1u);
                }
            }
            for (LongType v = vStart + tid; v < vEnd; v += 512) {
                const uint4 ov = __ldg(ord4 + v);
                if (ov.x != 0u && (ov.x & prefixMask) == curPrefix) atomicAdd(&sHist[bank][(ov.x >> shift) & 255u], 1u);
                if (ov.y != 0u && (ov.y & prefixMask) == curPrefix) atomicAdd(&sHist[bank][(ov.y >> shift) & 255u], 1u);
                if (ov.z != 0u && (ov.z & prefixMask) == curPrefix) atomicAdd(&sHist[bank][(ov.z >> shift) & 255u], 1u);
                if (ov.w != 0u && (ov.w & prefixMask) == curPrefix) atomicAdd(&sHist[bank][(ov.w >> shift) & 255u], 1u);
            }
            for (LongType k = alignedEnd + tid; k < kEnd; k += 512) {
                const uint32_t ord = __ldg(ordRow + k);
                if (ord != 0u && (ord & prefixMask) == curPrefix) {
                    atomicAdd(&sHist[bank][(ord >> shift) & 255u], 1u);
                }
            }
        } else {
            for (LongType k = kStart + tid; k < kEnd; k += 512) {
                const uint32_t ord = __ldg(ordRow + k);
                if (ord != 0u && (ord & prefixMask) == curPrefix) {
                    atomicAdd(&sHist[bank][(ord >> shift) & 255u], 1u);
                }
            }
        }
        __syncthreads();
        if (tid < 256) {
            uint32_t sum = 0u;
            #pragma unroll
            for (int b = 0; b < 8; ++b) sum += sHist[b][tid];
            sHist[0][tid] = sum;
        }
        __syncthreads();
        if (tid == 0) {
            int32_t running = 0;
            const int32_t rem = sRemK;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const int32_t c = static_cast<int32_t>(sHist[0][b]);
                if (running + c >= rem) {
                    chosen = static_cast<uint32_t>(b);
                    sRemK = rem - running;
                    break;
                }
                running += c;
            }
            sPrefix = curPrefix | (chosen << shift);
        }
        __syncthreads();
        prefixMask |= (0xFFu << shift);
    }

    if (tid == 0) {
        DsaRowMeta m{sTotalValid, kStart32, kEnd32, sPrefix};
        *reinterpret_cast<uint4*>(metaOut + bq) = *reinterpret_cast<const uint4*>(&m);
    }
}

SD_KERNEL __launch_bounds__(128, 4) void dsaSplitApplyMaskKernel(
    const float* __restrict__ causalMask, bool maskHasBatch,
    const float* __restrict__ scoresScratch,
    const DsaRowMeta* __restrict__ metaIn,
    float* __restrict__ effOutBuf,
    LongType B, LongType Tq, LongType Tk, int topK, float maskFill, int numSplits,
    MoeIndexArg posArg, bool bounded) {
    const int splitIdx = static_cast<int>(blockIdx.x);
    const LongType bq = static_cast<LongType>(blockIdx.y);
    if (splitIdx >= numSplits || bq >= B * Tq) return;

    const LongType b = bq / Tq;
    const LongType q = bq % Tq;
    const LongType activeTk = dsaResolveActiveTk(posArg, b, Tq, Tk, bounded);
    const LongType n4Total = (activeTk + 3LL) >> 2;
    const LongType vBegin = (n4Total * splitIdx) / numSplits;
    const LongType vEnd = (n4Total * (splitIdx + 1)) / numSplits;
    const LongType kBegin = vBegin << 2;
    const LongType kEndRaw = vEnd << 2;
    const LongType kEndSlice = (kEndRaw < activeTk) ? kEndRaw : activeTk;
    if (kBegin >= kEndSlice) return;

    const LongType mBase = ((maskHasBatch ? b : 0) * Tq + q) * Tk;
    const float* maskRow = causalMask + mBase;
    float* outRow = effOutBuf + bq * Tk;
    const int tid = static_cast<int>(threadIdx.x);

    const uint4 mRaw = __ldg(reinterpret_cast<const uint4*>(metaIn + bq));
    const int32_t totalValid = static_cast<int32_t>(mRaw.x);
    if (totalValid <= topK) {
        dsaCopyMaskRowClampedRange(maskRow, outRow, kBegin, kEndSlice, maskFill, tid);
        return;
    }

    const LongType kStart = static_cast<LongType>(static_cast<int32_t>(mRaw.y));
    const LongType kEnd = static_cast<LongType>(static_cast<int32_t>(mRaw.z));
    const uint32_t kthOrd = mRaw.w;
    const uint32_t* ordRow = reinterpret_cast<const uint32_t*>(scoresScratch + bq * Tk);

    const LongType preEnd = (kEndSlice < kStart) ? kEndSlice : kStart;
    if (kBegin < preEnd) {
        dsaFillMaskRange(outRow, kBegin, preEnd, maskFill, tid);
    }

    const LongType actBegin = (kBegin > kStart) ? kBegin : kStart;
    const LongType actEnd = (kEndSlice < kEnd) ? kEndSlice : kEnd;
    if (actBegin < actEnd) {
        dsaApplyTopkMaskRange(ordRow, maskRow, outRow, actBegin, actEnd, kthOrd, maskFill, tid);
    }

    const LongType postBegin = (kBegin > kEnd) ? kBegin : kEnd;
    if (postBegin < kEndSlice) {
        dsaFillMaskRange(outRow, postBegin, kEndSlice, maskFill, tid);
    }
}

// Round 131 + Round 151 + Round 167 + Round 172: sm_80+ BF16 Tensor Core (mma.sync.aligned.m16n8k16) + 4-pass 256-bin Radix Select
// + float4 validity pre-scan with <=topK early exit, active [kStart, kEnd) clamping, LDG.128 Q/K/mask staging,
// and in-place activeTk = cachePosition + Tq bounding (eliminates dead [writtenKV, 131K) mask scan/copy/fill traffic).
SD_KERNEL __launch_bounds__(128, 3) void dsaScoreAndTopkMaskTcKernel(
    const void* __restrict__ qBuf,
    const void* __restrict__ kCacheBuf,
    const void* __restrict__ wBuf, int wTypeCode,
    const float* __restrict__ causalMask, bool maskHasBatch,
    float* __restrict__ scoresScratch,
    float* __restrict__ effOutBuf,
    LongType B, LongType Tq, LongType Hidx, LongType Didx, LongType Tk,
    int topK, float wScale, float maskFill,
    MoeIndexArg posArg, bool bounded) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ uint32_t sRaw[];
    __shared__ int sWarpCount[4];
    __shared__ LongType sWarpMin[4];
    __shared__ LongType sWarpMax[4];
    __shared__ int sBlockCount;
    __shared__ LongType sMinValidK;
    __shared__ LongType sMaxValidK;
    __shared__ uint32_t sPrefix;
    __shared__ int sRemK;

    const LongType bq = static_cast<LongType>(blockIdx.x);
    if (bq >= B * Tq) return;
    const LongType b = bq / Tq;
    const LongType q = bq % Tq;
    const LongType activeTk = dsaResolveActiveTk(posArg, b, Tq, Tk, bounded);
    const LongType mBase = ((maskHasBatch ? b : 0) * Tq + q) * Tk;
    const float* maskRow = causalMask + mBase;
    uint32_t* ordRow = reinterpret_cast<uint32_t*>(scoresScratch + bq * Tk);
    float* outRow = effOutBuf + bq * Tk;

    const int tid = static_cast<int>(threadIdx.x);
    if (topK <= 0) {
        dsaCopyMaskRowRaw(maskRow, outRow, activeTk, tid);
        return;
    }

    // Fast float4 pre-scan (ZERO barriers inside loop): short-circuit <= topK without touching Q, K, or ordRow.
    dsaScanMaskValidRange(maskRow, activeTk, tid, sWarpCount, sWarpMin, sWarpMax, sBlockCount, sMinValidK, sMaxValidK);
    if (sBlockCount <= topK) {
        dsaCopyMaskRowClamped(maskRow, outRow, activeTk, maskFill, tid);
        return;
    }

    const LongType kStart = sMinValidK & ~static_cast<LongType>(31);
    const LongType kEndRaw = (sMaxValidK + static_cast<LongType>(32)) & ~static_cast<LongType>(31);
    const LongType kEnd = (kEndRaw < activeTk) ? kEndRaw : activeTk;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int member = lane & 3;
    const int hPad = static_cast<int>(((Hidx + 15) / 16) * 16);
    const int dPad = static_cast<int>(((Didx + 15) / 16) * 16);
    const int dStride = dPad + 8;

    float* sW = reinterpret_cast<float*>(sRaw);
    float* sMask = sW + 64;
    uint16_t* sQ = reinterpret_cast<uint16_t*>(sMask + 32);
    uint16_t* sK = sQ + hPad * dStride;

    if (tid < 64) {
        sW[tid] = (tid < Hidx) ? (moeLoadFloat(wBuf, wTypeCode, bq * Hidx + tid) * wScale) : 0.0f;
    }
    const uint16_t* qPtr = reinterpret_cast<const uint16_t*>(qBuf) + bq * Hidx * Didx;
    dsaLoadSmemQ16(qPtr, sQ, static_cast<int>(Hidx), static_cast<int>(Didx), hPad, dPad, dStride, tid);
    __syncthreads();

    const int kLocalBase = warp * 8;
    const uint16_t* kCacheBatch = reinterpret_cast<const uint16_t*>(kCacheBuf) + b * Tk * Didx;

    for (LongType kBase = kStart; kBase < kEnd; kBase += 32) {
        dsaLoadSmemKTile16(kCacheBatch, maskRow, sMask, sK, kBase, activeTk,
                           static_cast<int>(Didx), dPad, dStride, maskFill, tid);
        __syncthreads();

        float s0 = 0.0f;
        float s1 = 0.0f;
        for (int hBase = 0; hBase < hPad; hBase += 16) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int d16 = 0; d16 < dPad; d16 += 16) {
                const int kOff0 = d16 + member * 2;
                const int kOff1 = kOff0 + 8;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sQ + (hBase + group) * dStride + kOff0);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sQ + (hBase + group + 8) * dStride + kOff0);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sQ + (hBase + group) * dStride + kOff1);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sQ + (hBase + group + 8) * dStride + kOff1);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sK + (kLocalBase + group) * dStride + kOff0);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sK + (kLocalBase + group) * dStride + kOff1);
                moeMmaM16N8K16Bf16(acc, a0, a1, a2, a3, b0, b1);
            }
            const float w0 = sW[hBase + group];
            const float w1 = sW[hBase + group + 8];
            if (acc[0] > 0.0f) s0 = fmaf(w0, acc[0], s0);
            if (acc[2] > 0.0f) s0 = fmaf(w1, acc[2], s0);
            if (acc[1] > 0.0f) s1 = fmaf(w0, acc[1], s1);
            if (acc[3] > 0.0f) s1 = fmaf(w1, acc[3], s1);
        }

        s0 += __shfl_down_sync(0xffffffffu, s0, 16);
        s1 += __shfl_down_sync(0xffffffffu, s1, 16);
        s0 += __shfl_down_sync(0xffffffffu, s0, 8);
        s1 += __shfl_down_sync(0xffffffffu, s1, 8);
        s0 += __shfl_down_sync(0xffffffffu, s0, 4);
        s1 += __shfl_down_sync(0xffffffffu, s1, 4);

        if (group == 0) {
            const int kl0 = kLocalBase + member * 2;
            const int kl1 = kl0 + 1;
            if (kBase + kl0 < activeTk) {
                const float cm0 = sMask[kl0];
                if (cm0 > -1.0e4f) {
                    const uint32_t o0 = dsaFloatToOrdered(cm0 + s0);
                    ordRow[kBase + kl0] = o0 ? o0 : 1u;
                } else {
                    ordRow[kBase + kl0] = 0u;
                }
            }
            if (kBase + kl1 < activeTk) {
                const float cm1 = sMask[kl1];
                if (cm1 > -1.0e4f) {
                    const uint32_t o1 = dsaFloatToOrdered(cm1 + s1);
                    ordRow[kBase + kl1] = o1 ? o1 : 1u;
                } else {
                    ordRow[kBase + kl1] = 0u;
                }
            }
        }
        __syncthreads();
    }

    const uint32_t kthOrd = dsaRadixTopKThreshold(ordRow, kStart, kEnd, topK, sRaw, sPrefix, sRemK);
    dsaFillMaskRange(outRow, 0LL, kStart, maskFill, tid);
    dsaApplyTopkMaskRange(ordRow, maskRow, outRow, kStart, kEnd, kthOrd, maskFill, tid);
    dsaFillMaskRange(outRow, kEnd, activeTk, maskFill, tid);
#endif
}

// One 128-thread block per (b, q): computes score[k] = causalMask[k] + sum_h w[h]*ReLU(Q[h].K[k])
// into ordRow[k] (ordered uint32, 0u for masked), then finds exact kthOrd via 4-pass 256-bin radix select.
SD_KERNEL __launch_bounds__(128, 2) void dsaScoreAndTopkMaskKernel(
    const void* __restrict__ qBuf, int qTypeCode,
    const void* __restrict__ kCacheBuf, int kTypeCode,
    const void* __restrict__ wBuf, int wTypeCode,
    const float* __restrict__ causalMask, bool maskHasBatch,
    float* __restrict__ scoresScratch,
    float* __restrict__ effOutBuf,
    LongType B, LongType Tq, LongType Hidx, LongType Didx, LongType Tk,
    int topK, float wScale, float maskFill, bool useSmemQ) {
    extern __shared__ float sDyn[];
    __shared__ int sWarpCount[4];
    __shared__ LongType sWarpMin[4];
    __shared__ LongType sWarpMax[4];
    __shared__ int sBlockCount;
    __shared__ LongType sMinValidK;
    __shared__ LongType sMaxValidK;
    __shared__ uint32_t sHist[256];
    __shared__ uint32_t sPrefix;
    __shared__ int sRemK;

    const LongType bq = static_cast<LongType>(blockIdx.x);
    if (bq >= B * Tq) return;
    const LongType b = bq / Tq;
    const LongType q = bq % Tq;
    const LongType mBase = ((maskHasBatch ? b : 0) * Tq + q) * Tk;
    const float* maskRow = causalMask + mBase;
    uint32_t* ordRow = reinterpret_cast<uint32_t*>(scoresScratch + bq * Tk);
    float* outRow = effOutBuf + bq * Tk;
    const int tid = static_cast<int>(threadIdx.x);

    if (topK <= 0) {
        dsaCopyMaskRowRaw(maskRow, outRow, Tk, tid);
        return;
    }

    dsaScanMaskValidRange(maskRow, Tk, tid, sWarpCount, sWarpMin, sWarpMax, sBlockCount, sMinValidK, sMaxValidK);
    if (sBlockCount <= topK) {
        dsaCopyMaskRowClamped(maskRow, outRow, Tk, maskFill, tid);
        return;
    }

    const LongType kStart = sMinValidK;
    const LongType kEnd = sMaxValidK + 1LL;

    float* sW = sDyn;
    float* sQ = sDyn + Hidx;
    for (LongType h = tid; h < Hidx; h += 128) {
        sW[h] = moeLoadFloat(wBuf, wTypeCode, bq * Hidx + h) * wScale;
    }
    if (useSmemQ) {
        const LongType qBase = bq * Hidx * Didx;
        const LongType qLen = Hidx * Didx;
        for (LongType i = tid; i < qLen; i += 128) {
            sQ[i] = moeLoadFloat(qBuf, qTypeCode, qBase + i);
        }
    }
    __syncthreads();

    // Pass 1: compute scores only across active [kStart, kEnd) keys
    const LongType qGlobalBase = bq * Hidx * Didx;
    for (LongType k = kStart + tid; k < kEnd; k += 128) {
        const float cm = maskRow[k];
        if (cm <= -1.0e4f) {
            ordRow[k] = 0u;
            continue;
        }
        float s = cm;
        const LongType kOff = (b * Tk + k) * Didx;
        for (LongType h = 0; h < Hidx; ++h) {
            float dot = 0.0f;
            if (useSmemQ) {
                const float* qh = sQ + h * Didx;
                for (LongType d = 0; d < Didx; ++d) {
                    dot = fmaf(qh[d], moeLoadFloat(kCacheBuf, kTypeCode, kOff + d), dot);
                }
            } else {
                const LongType qOff = qGlobalBase + h * Didx;
                for (LongType d = 0; d < Didx; ++d) {
                    dot = fmaf(moeLoadFloat(qBuf, qTypeCode, qOff + d),
                               moeLoadFloat(kCacheBuf, kTypeCode, kOff + d), dot);
                }
            }
            if (dot > 0.0f) s = fmaf(sW[h], dot, s);
        }
        const uint32_t o = dsaFloatToOrdered(s);
        ordRow[k] = o ? o : 1u;
    }
    __syncthreads();

    const uint32_t kthOrd = dsaRadixTopKThreshold(ordRow, kStart, kEnd, topK, sHist, sPrefix, sRemK);
    dsaFillMaskRange(outRow, 0LL, kStart, maskFill, tid);
    for (LongType k = kStart + tid; k < kEnd; k += 128) {
        const uint32_t ord = ordRow[k];
        outRow[k] = (ord != 0u && ord >= kthOrd) ? maskRow[k] : maskFill;
    }
    dsaFillMaskRange(outRow, kEnd, Tk, maskFill, tid);
}

// Strata v0.2.47 (8bf4f2ffb1): Certified per-row INT8 DSA indexer pool (Didx int8 + 4B float32 scale,
// 132 B/row for Didx=128 -> 3.88x smaller VRAM vs FP32, 1.94x vs BF16, 100% exact top-K parity).
SD_DEVICE SD_INLINE void dsaStoreScaleF32(uint8_t* dst, float val) {
    const uint32_t bits = __float_as_uint(val);
    dst[0] = static_cast<uint8_t>(bits & 0xFFu);
    dst[1] = static_cast<uint8_t>((bits >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((bits >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((bits >> 24) & 0xFFu);
}

SD_DEVICE SD_INLINE float dsaLoadScaleF32(const uint8_t* src) {
    const uint32_t bits = static_cast<uint32_t>(src[0])
                        | (static_cast<uint32_t>(src[1]) << 8)
                        | (static_cast<uint32_t>(src[2]) << 16)
                        | (static_cast<uint32_t>(src[3]) << 24);
    return __uint_as_float(bits);
}

SD_KERNEL __launch_bounds__(128, 4) void dsaUpdateQsaKCacheInt8Kernel(
    const uint8_t* __restrict__ pastBytes,
    const void* __restrict__ idxKBuf, int kTypeCode,
    MoeIndexArg cachePosArg,
    uint8_t* __restrict__ outBytes,
    LongType B, LongType Tq, LongType Tk, LongType Didx, bool inPlace) {
    const int warpInBlock = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const LongType rowIdx = static_cast<LongType>(blockIdx.x) * 4LL + static_cast<LongType>(warpInBlock);
    const LongType packedRowBytes = Didx + 4LL;

    LongType b = 0;
    LongType k = 0;
    bool isNew = false;
    LongType t = 0;
    if (inPlace) {
        if (rowIdx >= B * Tq) return;
        b = rowIdx / Tq;
        t = rowIdx % Tq;
        const LongType cachePos = cachePosArg.load(b);
        k = cachePos + t;
        if (k < 0 || k >= Tk) return;
        isNew = true;
    } else {
        if (rowIdx >= B * Tk) return;
        b = rowIdx / Tk;
        k = rowIdx % Tk;
        const LongType cachePos = cachePosArg.load(b);
        isNew = (k >= cachePos && k < cachePos + Tq);
        t = k - cachePos;
    }

    uint8_t* dstRow = outBytes + (b * Tk + k) * packedRowBytes;
    if (!isNew) {
        const uint8_t* srcRow = pastBytes + (b * Tk + k) * packedRowBytes;
        for (LongType i = lane; i < packedRowBytes; i += 32) {
            dstRow[i] = srcRow[i];
        }
        return;
    }

    const LongType srcBase = (b * Tq + t) * Didx;
    float localMax = 0.0f;
    for (LongType d = lane; d < Didx; d += 32) {
        const float av = fabsf(moeLoadFloat(idxKBuf, kTypeCode, srcBase + d));
        if (av > localMax) localMax = av;
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFu, localMax, offset);
        if (other > localMax) localMax = other;
    }
    const float scale = (localMax > 0.0f) ? (localMax / 127.0f) : 0.0f;
    const float invScale = (localMax > 0.0f) ? (127.0f / localMax) : 0.0f;
    int8_t* dstQ = reinterpret_cast<int8_t*>(dstRow);
    for (LongType d = lane; d < Didx; d += 32) {
        const float v = moeLoadFloat(idxKBuf, kTypeCode, srcBase + d) * invScale;
        int qv = __float2int_rn(v);
        if (qv < -127) qv = -127;
        if (qv > 127) qv = 127;
        dstQ[d] = static_cast<int8_t>(qv);
    }
    if (lane == 0) {
        dsaStoreScaleF32(dstRow + Didx, scale);
    }
}

// Per-query exact pigeonhole BlockAmax-Skip metadata (arXiv:2612.50314) shared between
// dsaSplitSeedInt8Kernel and dsaSplitScoreInt8Kernel.
struct alignas(16) DsaInt8QueryBound {
    float cQuery;       // 128.0 * 1.0001 * sum_{h: w_h > 0} w_h * ||Q_h||_1 (exact upper-bound multiplier)
    float tauLower;     // exact topK-th largest score from the tail seed window
    int32_t seedStart;  // [seedStart, kEnd) already scored in the seed kernel
    int32_t canPrune;   // 1 iff exact BlockAmax-Skip pruning is provably valid for this query
};

// Computes C_q = 128.0 * 1.0001 * sum_{h: sW[h] > 0} sW[h] * ||Q_h||_1 in double precision
// so the exact upper bound cm_k + kScale_k * C_q never under-estimates due to FP32 rounding
// (uses 128.0 rather than 127.0 to remain sound even if an external INT8 row contains -128).
SD_DEVICE SD_INLINE float dsaComputeInt8QueryBound(
    const float* __restrict__ sW,
    const float* __restrict__ sQ,
    const void* __restrict__ qBuf, int qTypeCode, LongType qGlobalBase,
    LongType Hidx, LongType Didx, bool useSmemQ, int tid,
    double* __restrict__ sWarpDouble, float& sCqOut) {
    const LongType totalElems = Hidx * Didx;
    double localSum = 0.0;
    for (LongType i = tid; i < totalElems; i += 128) {
        const LongType h = i / Didx;
        const float wh = sW[h];
        if (wh > 0.0f) {
            const float qv = useSmemQ ? sQ[i] : moeLoadFloat(qBuf, qTypeCode, qGlobalBase + i);
            localSum += static_cast<double>(wh) * static_cast<double>(fabsf(qv));
        }
    }
    const int warpId = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        localSum += __shfl_down_sync(0xffffffffu, localSum, offset);
    }
    if (lane == 0) sWarpDouble[warpId] = localSum;
    __syncthreads();
    if (tid == 0) {
        const double total = (sWarpDouble[0] + sWarpDouble[1]) + (sWarpDouble[2] + sWarpDouble[3]);
        sCqOut = static_cast<float>(total * 128.0 * 1.0001);
    }
    __syncthreads();
    return sCqOut;
}

// Exact packed-INT8 key-row scorer using 32-bit char4 loads and 4-head unrolling when Didx % 4 == 0
// and Q is resident in shared memory (bit-identical FMA and head accumulation order).
SD_DEVICE SD_INLINE float dsaScoreInt8KeyRow(
    const float* __restrict__ sW,
    const float* __restrict__ sQ,
    const void* __restrict__ qBuf, int qTypeCode, LongType qGlobalBase,
    const uint8_t* __restrict__ kRowBytes,
    float kScale, float cm,
    LongType Hidx, LongType Didx, bool useSmemQ) {
    const int8_t* kRowQ = reinterpret_cast<const int8_t*>(kRowBytes);
    float s = cm;
    if (useSmemQ && (Didx & 3LL) == 0LL && ((reinterpret_cast<uintptr_t>(kRowBytes) & 3u) == 0u)) {
        const char4* kVec = reinterpret_cast<const char4*>(kRowQ);
        const LongType dVec = Didx >> 2;
        LongType h = 0;
        for (; h + 3LL < Hidx; h += 4LL) {
            const float* q0 = sQ + (h + 0LL) * Didx;
            const float* q1 = sQ + (h + 1LL) * Didx;
            const float* q2 = sQ + (h + 2LL) * Didx;
            const float* q3 = sQ + (h + 3LL) * Didx;
            float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
            for (LongType v = 0; v < dVec; ++v) {
                const char4 kv = __ldg(kVec + v);
                const float k0 = static_cast<float>(kv.x);
                const float k1 = static_cast<float>(kv.y);
                const float k2 = static_cast<float>(kv.z);
                const float k3 = static_cast<float>(kv.w);
                const LongType d = v << 2;
                dot0 = fmaf(q0[d + 0], k0, dot0);
                dot0 = fmaf(q0[d + 1], k1, dot0);
                dot0 = fmaf(q0[d + 2], k2, dot0);
                dot0 = fmaf(q0[d + 3], k3, dot0);
                dot1 = fmaf(q1[d + 0], k0, dot1);
                dot1 = fmaf(q1[d + 1], k1, dot1);
                dot1 = fmaf(q1[d + 2], k2, dot1);
                dot1 = fmaf(q1[d + 3], k3, dot1);
                dot2 = fmaf(q2[d + 0], k0, dot2);
                dot2 = fmaf(q2[d + 1], k1, dot2);
                dot2 = fmaf(q2[d + 2], k2, dot2);
                dot2 = fmaf(q2[d + 3], k3, dot2);
                dot3 = fmaf(q3[d + 0], k0, dot3);
                dot3 = fmaf(q3[d + 1], k1, dot3);
                dot3 = fmaf(q3[d + 2], k2, dot3);
                dot3 = fmaf(q3[d + 3], k3, dot3);
            }
            dot0 *= kScale;
            dot1 *= kScale;
            dot2 *= kScale;
            dot3 *= kScale;
            if (dot0 > 0.0f) s = fmaf(sW[h + 0LL], dot0, s);
            if (dot1 > 0.0f) s = fmaf(sW[h + 1LL], dot1, s);
            if (dot2 > 0.0f) s = fmaf(sW[h + 2LL], dot2, s);
            if (dot3 > 0.0f) s = fmaf(sW[h + 3LL], dot3, s);
        }
        for (; h < Hidx; ++h) {
            const float* qh = sQ + h * Didx;
            float dot = 0.0f;
            for (LongType v = 0; v < dVec; ++v) {
                const char4 kv = __ldg(kVec + v);
                const LongType d = v << 2;
                dot = fmaf(qh[d + 0], static_cast<float>(kv.x), dot);
                dot = fmaf(qh[d + 1], static_cast<float>(kv.y), dot);
                dot = fmaf(qh[d + 2], static_cast<float>(kv.z), dot);
                dot = fmaf(qh[d + 3], static_cast<float>(kv.w), dot);
            }
            dot *= kScale;
            if (dot > 0.0f) s = fmaf(sW[h], dot, s);
        }
        return s;
    }

    for (LongType h = 0; h < Hidx; ++h) {
        float dot = 0.0f;
        if (useSmemQ) {
            const float* qh = sQ + h * Didx;
            LongType d = 0;
            for (; d + 3LL < Didx; d += 4LL) {
                dot = fmaf(qh[d + 0], static_cast<float>(kRowQ[d + 0]), dot);
                dot = fmaf(qh[d + 1], static_cast<float>(kRowQ[d + 1]), dot);
                dot = fmaf(qh[d + 2], static_cast<float>(kRowQ[d + 2]), dot);
                dot = fmaf(qh[d + 3], static_cast<float>(kRowQ[d + 3]), dot);
            }
            for (; d < Didx; ++d) {
                dot = fmaf(qh[d], static_cast<float>(kRowQ[d]), dot);
            }
        } else {
            const LongType qOff = qGlobalBase + h * Didx;
            for (LongType d = 0; d < Didx; ++d) {
                dot = fmaf(moeLoadFloat(qBuf, qTypeCode, qOff + d),
                           static_cast<float>(kRowQ[d]), dot);
            }
        }
        dot *= kScale;
        if (dot > 0.0f) s = fmaf(sW[h], dot, s);
    }
    return s;
}

// Multi-CTA INT8 Split-KV Phase 2: scores the recent tail seed window [seedStart, kEnd) once per query
// to derive an exact pigeonhole lower bound tau_lower (topK-th largest seed score) and C_q.
SD_KERNEL __launch_bounds__(128, 2) void dsaSplitSeedInt8Kernel(
    const void* __restrict__ qBuf, int qTypeCode,
    const uint8_t* __restrict__ kCacheBytes,
    const void* __restrict__ wBuf, int wTypeCode,
    const float* __restrict__ causalMask, bool maskHasBatch,
    const DsaSplitScanEntry* __restrict__ scanIn,
    float* __restrict__ scoresScratch,
    DsaInt8QueryBound* __restrict__ boundOut,
    LongType B, LongType Tq, LongType Hidx, LongType Didx, LongType Tk,
    int topK, float wScale, int numSplits, bool useSmemQ,
    MoeIndexArg posArg, bool bounded) {
    extern __shared__ float sDyn[];
    __shared__ int32_t sWarpCount[4];
    __shared__ int32_t sWarpMin[4];
    __shared__ int32_t sWarpMax[4];
    __shared__ int32_t sTotalValid;
    __shared__ int32_t sMinK;
    __shared__ int32_t sMaxK;
    __shared__ double sWarpDouble[4];
    __shared__ float sCq;
    __shared__ int sSeedValidWarp[4];
    __shared__ int sSeedValidTotal;
    __shared__ uint32_t sHist[256];
    __shared__ uint32_t sPrefix;
    __shared__ int sRemK;

    const LongType bq = static_cast<LongType>(blockIdx.x);
    if (bq >= B * Tq) return;
    const LongType b = bq / Tq;
    const LongType q = bq % Tq;
    const LongType activeTk = dsaResolveActiveTk(posArg, b, Tq, Tk, bounded);
    const int tid = static_cast<int>(threadIdx.x);

    dsaReduceSplitScan(scanIn + bq * numSplits, numSplits, static_cast<int32_t>(activeTk), tid,
                       sWarpCount, sWarpMin, sWarpMax, sTotalValid, sMinK, sMaxK);
    if (sTotalValid <= topK) {
        if (tid == 0) {
            boundOut[bq] = DsaInt8QueryBound{0.0f, -1.0e38f, 0, 0};
        }
        return;
    }

    const LongType kStart = static_cast<LongType>(sMinK & ~31);
    const LongType kEndRaw = static_cast<LongType>((sMaxK + 32) & ~31);
    const LongType kEnd = (kEndRaw < activeTk) ? kEndRaw : activeTk;
    const LongType seedLen = (2LL * static_cast<LongType>(topK) > 256LL)
                                 ? (2LL * static_cast<LongType>(topK))
                                 : 256LL;
    const LongType seedStart = (kEnd - kStart > seedLen) ? (kEnd - seedLen) : kStart;

    const LongType packedRowBytes = Didx + 4LL;
    const LongType mBase = ((maskHasBatch ? b : 0) * Tq + q) * Tk;
    const float* maskRow = causalMask + mBase;
    uint32_t* ordRow = reinterpret_cast<uint32_t*>(scoresScratch + bq * Tk);
    const LongType qGlobalBase = bq * Hidx * Didx;

    float* sW = sDyn;
    float* sQ = sDyn + Hidx;
    for (LongType h = tid; h < Hidx; h += 128) {
        sW[h] = moeLoadFloat(wBuf, wTypeCode, bq * Hidx + h) * wScale;
    }
    if (useSmemQ) {
        const LongType qLen = Hidx * Didx;
        for (LongType i = tid; i < qLen; i += 128) {
            sQ[i] = moeLoadFloat(qBuf, qTypeCode, qGlobalBase + i);
        }
    }
    __syncthreads();

    const float cQuery = dsaComputeInt8QueryBound(
        sW, sQ, qBuf, qTypeCode, qGlobalBase, Hidx, Didx, useSmemQ, tid, sWarpDouble, sCq);

    // Score the tail seed window [seedStart, kEnd) once; Split-KV workers only process [kStart, seedStart).
    int localValid = 0;
    for (LongType k = seedStart + tid; k < kEnd; k += 128) {
        const float cm = __ldg(maskRow + k);
        if (cm <= -1.0e4f) {
            ordRow[k] = 0u;
            continue;
        }
        const uint8_t* kRowBytes = kCacheBytes + (b * Tk + k) * packedRowBytes;
        const float kScale = dsaLoadScaleF32(kRowBytes + Didx);
        const float s = dsaScoreInt8KeyRow(
            sW, sQ, qBuf, qTypeCode, qGlobalBase, kRowBytes, kScale, cm, Hidx, Didx, useSmemQ);
        const uint32_t o = dsaFloatToOrdered(s);
        ordRow[k] = o ? o : 1u;
        ++localValid;
    }

    const int warpId = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        localValid += __shfl_down_sync(0xffffffffu, localValid, offset);
    }
    if (lane == 0) sSeedValidWarp[warpId] = localValid;
    __syncthreads();
    if (tid == 0) {
        sSeedValidTotal = (sSeedValidWarp[0] + sSeedValidWarp[1]) + (sSeedValidWarp[2] + sSeedValidWarp[3]);
    }
    __syncthreads();

    uint32_t seedKthOrd = 0u;
    if (sSeedValidTotal >= topK && seedStart > kStart) {
        seedKthOrd = dsaRadixTopKThreshold(ordRow, seedStart, kEnd, topK, sHist, sPrefix, sRemK);
    }
    if (tid == 0) {
        float tauLower = -1.0e38f;
        int32_t canPrune = 0;
        if (seedKthOrd > 1u) {
            tauLower = dsaOrderedToFloat(seedKthOrd);
            if (isfinite(tauLower) && tauLower > -1.0e30f && isfinite(cQuery) && cQuery >= 0.0f) {
                canPrune = 1;
            }
        }
        boundOut[bq] = DsaInt8QueryBound{cQuery, tauLower, static_cast<int32_t>(seedStart), canPrune};
    }
}

// Multi-CTA INT8 Split-KV Phase 3: distributes [kStart, seedStart) across numSplits CTAs per query
// with exact pigeonhole BlockAmax-Skip pruning (reading only 4-byte kScale for pruned rows).
SD_KERNEL __launch_bounds__(128, 2) void dsaSplitScoreInt8Kernel(
    const void* __restrict__ qBuf, int qTypeCode,
    const uint8_t* __restrict__ kCacheBytes,
    const void* __restrict__ wBuf, int wTypeCode,
    const float* __restrict__ causalMask, bool maskHasBatch,
    const DsaSplitScanEntry* __restrict__ scanIn,
    const DsaInt8QueryBound* __restrict__ boundIn,
    float* __restrict__ scoresScratch,
    LongType B, LongType Tq, LongType Hidx, LongType Didx, LongType Tk,
    int topK, float wScale, int numSplits, bool useSmemQ,
    MoeIndexArg posArg, bool bounded) {
    extern __shared__ float sDyn[];
    __shared__ int32_t sWarpCount[4];
    __shared__ int32_t sWarpMin[4];
    __shared__ int32_t sWarpMax[4];
    __shared__ int32_t sTotalValid;
    __shared__ int32_t sMinK;
    __shared__ int32_t sMaxK;

    const int splitIdx = static_cast<int>(blockIdx.x);
    const LongType bq = static_cast<LongType>(blockIdx.y);
    if (splitIdx >= numSplits || bq >= B * Tq) return;

    const LongType b = bq / Tq;
    const LongType q = bq % Tq;
    const LongType activeTk = dsaResolveActiveTk(posArg, b, Tq, Tk, bounded);
    const int tid = static_cast<int>(threadIdx.x);

    dsaReduceSplitScan(scanIn + bq * numSplits, numSplits, static_cast<int32_t>(activeTk), tid,
                       sWarpCount, sWarpMin, sWarpMax, sTotalValid, sMinK, sMaxK);
    if (sTotalValid <= topK) return;

    const DsaInt8QueryBound bound = boundIn[bq];
    const LongType kStart = static_cast<LongType>(sMinK & ~31);
    const LongType seedStart = static_cast<LongType>(bound.seedStart);
    if (seedStart <= kStart) return;

    const LongType span = seedStart - kStart;
    const LongType n4 = (span + 3LL) >> 2;
    const LongType vBegin = (n4 * splitIdx) / numSplits;
    const LongType vEnd = (n4 * (splitIdx + 1)) / numSplits;
    const LongType kBegin = kStart + (vBegin << 2);
    const LongType kEndRaw = kStart + (vEnd << 2);
    const LongType kEndSlice = (kEndRaw < seedStart) ? kEndRaw : seedStart;
    if (kBegin >= kEndSlice) return;

    const LongType packedRowBytes = Didx + 4LL;
    const LongType mBase = ((maskHasBatch ? b : 0) * Tq + q) * Tk;
    const float* maskRow = causalMask + mBase;
    uint32_t* ordRow = reinterpret_cast<uint32_t*>(scoresScratch + bq * Tk);
    const LongType qGlobalBase = bq * Hidx * Didx;

    float* sW = sDyn;
    float* sQ = sDyn + Hidx;
    for (LongType h = tid; h < Hidx; h += 128) {
        sW[h] = moeLoadFloat(wBuf, wTypeCode, bq * Hidx + h) * wScale;
    }
    if (useSmemQ) {
        const LongType qLen = Hidx * Didx;
        for (LongType i = tid; i < qLen; i += 128) {
            sQ[i] = moeLoadFloat(qBuf, qTypeCode, qGlobalBase + i);
        }
    }
    __syncthreads();

    const bool canPrune = (bound.canPrune != 0);
    const float cQuery = bound.cQuery;
    const float tauLower = bound.tauLower;

    for (LongType k = kBegin + tid; k < kEndSlice; k += 128) {
        const float cm = __ldg(maskRow + k);
        if (cm <= -1.0e4f) {
            ordRow[k] = 0u;
            continue;
        }
        const uint8_t* kRowBytes = kCacheBytes + (b * Tk + k) * packedRowBytes;
        const float kScale = dsaLoadScaleF32(kRowBytes + Didx);
        // Exact pigeonhole BlockAmax-Skip: strict upper bound < tau_lower guarantees k cannot enter topK (even on ties).
        if (canPrune && kScale >= 0.0f && isfinite(kScale) && isfinite(cm) &&
            (cm + kScale * cQuery) < tauLower) {
            ordRow[k] = 1u;
            continue;
        }
        const float s = dsaScoreInt8KeyRow(
            sW, sQ, qBuf, qTypeCode, qGlobalBase, kRowBytes, kScale, cm, Hidx, Didx, useSmemQ);
        const uint32_t o = dsaFloatToOrdered(s);
        ordRow[k] = o ? o : 1u;
    }
}

SD_KERNEL __launch_bounds__(128, 2) void dsaScoreAndTopkMaskInt8Kernel(
    const void* __restrict__ qBuf, int qTypeCode,
    const uint8_t* __restrict__ kCacheBytes,
    const void* __restrict__ wBuf, int wTypeCode,
    const float* __restrict__ causalMask, bool maskHasBatch,
    float* __restrict__ scoresScratch,
    float* __restrict__ effOutBuf,
    LongType B, LongType Tq, LongType Hidx, LongType Didx, LongType Tk,
    int topK, float wScale, float maskFill, bool useSmemQ) {
    extern __shared__ float sDyn[];
    __shared__ int sWarpCount[4];
    __shared__ LongType sWarpMin[4];
    __shared__ LongType sWarpMax[4];
    __shared__ int sBlockCount;
    __shared__ LongType sMinValidK;
    __shared__ LongType sMaxValidK;
    __shared__ double sWarpDouble[4];
    __shared__ float sCq;
    __shared__ int sSeedValidWarp[4];
    __shared__ int sSeedValidTotal;
    __shared__ uint32_t sHist[256];
    __shared__ uint32_t sPrefix;
    __shared__ int sRemK;

    const LongType bq = static_cast<LongType>(blockIdx.x);
    if (bq >= B * Tq) return;
    const LongType b = bq / Tq;
    const LongType q = bq % Tq;
    const LongType mBase = ((maskHasBatch ? b : 0) * Tq + q) * Tk;
    const float* maskRow = causalMask + mBase;
    uint32_t* ordRow = reinterpret_cast<uint32_t*>(scoresScratch + bq * Tk);
    float* outRow = effOutBuf + bq * Tk;
    const int tid = static_cast<int>(threadIdx.x);

    if (topK <= 0) {
        dsaCopyMaskRowRaw(maskRow, outRow, Tk, tid);
        return;
    }

    dsaScanMaskValidRange(maskRow, Tk, tid, sWarpCount, sWarpMin, sWarpMax, sBlockCount, sMinValidK, sMaxValidK);
    if (sBlockCount <= topK) {
        dsaCopyMaskRowClamped(maskRow, outRow, Tk, maskFill, tid);
        return;
    }

    const LongType kStart = sMinValidK;
    const LongType kEnd = sMaxValidK + 1LL;
    const LongType packedRowBytes = Didx + 4LL;
    const LongType qGlobalBase = bq * Hidx * Didx;

    float* sW = sDyn;
    float* sQ = sDyn + Hidx;
    for (LongType h = tid; h < Hidx; h += 128) {
        sW[h] = moeLoadFloat(wBuf, wTypeCode, bq * Hidx + h) * wScale;
    }
    if (useSmemQ) {
        const LongType qLen = Hidx * Didx;
        for (LongType i = tid; i < qLen; i += 128) {
            sQ[i] = moeLoadFloat(qBuf, qTypeCode, qGlobalBase + i);
        }
    }
    __syncthreads();

    const LongType seedLen = (2LL * static_cast<LongType>(topK) > 256LL)
                                 ? (2LL * static_cast<LongType>(topK))
                                 : 256LL;
    const bool tryBlockAmaxSkip = ((kEnd - kStart) > (seedLen + 128LL));
    if (tryBlockAmaxSkip) {
        const float cQuery = dsaComputeInt8QueryBound(
            sW, sQ, qBuf, qTypeCode, qGlobalBase, Hidx, Didx, useSmemQ, tid, sWarpDouble, sCq);
        const LongType seedStart = kEnd - seedLen;

        int localValid = 0;
        for (LongType k = seedStart + tid; k < kEnd; k += 128) {
            const float cm = __ldg(maskRow + k);
            if (cm <= -1.0e4f) {
                ordRow[k] = 0u;
                continue;
            }
            const uint8_t* kRowBytes = kCacheBytes + (b * Tk + k) * packedRowBytes;
            const float kScale = dsaLoadScaleF32(kRowBytes + Didx);
            const float s = dsaScoreInt8KeyRow(
                sW, sQ, qBuf, qTypeCode, qGlobalBase, kRowBytes, kScale, cm, Hidx, Didx, useSmemQ);
            const uint32_t o = dsaFloatToOrdered(s);
            ordRow[k] = o ? o : 1u;
            ++localValid;
        }

        const int warpId = tid >> 5;
        const int lane = tid & 31;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            localValid += __shfl_down_sync(0xffffffffu, localValid, offset);
        }
        if (lane == 0) sSeedValidWarp[warpId] = localValid;
        __syncthreads();
        if (tid == 0) {
            sSeedValidTotal = (sSeedValidWarp[0] + sSeedValidWarp[1]) + (sSeedValidWarp[2] + sSeedValidWarp[3]);
        }
        __syncthreads();

        float tauLower = -1.0e38f;
        bool canPrune = false;
        if (sSeedValidTotal >= topK) {
            const uint32_t seedKthOrd = dsaRadixTopKThreshold(ordRow, seedStart, kEnd, topK, sHist, sPrefix, sRemK);
            if (seedKthOrd > 1u) {
                tauLower = dsaOrderedToFloat(seedKthOrd);
                canPrune = isfinite(tauLower) && tauLower > -1.0e30f && isfinite(cQuery) && cQuery >= 0.0f;
            }
        }

        for (LongType k = kStart + tid; k < seedStart; k += 128) {
            const float cm = __ldg(maskRow + k);
            if (cm <= -1.0e4f) {
                ordRow[k] = 0u;
                continue;
            }
            const uint8_t* kRowBytes = kCacheBytes + (b * Tk + k) * packedRowBytes;
            const float kScale = dsaLoadScaleF32(kRowBytes + Didx);
            if (canPrune && kScale >= 0.0f && isfinite(kScale) && isfinite(cm) &&
                (cm + kScale * cQuery) < tauLower) {
                ordRow[k] = 1u;
                continue;
            }
            const float s = dsaScoreInt8KeyRow(
                sW, sQ, qBuf, qTypeCode, qGlobalBase, kRowBytes, kScale, cm, Hidx, Didx, useSmemQ);
            const uint32_t o = dsaFloatToOrdered(s);
            ordRow[k] = o ? o : 1u;
        }
    } else {
        for (LongType k = kStart + tid; k < kEnd; k += 128) {
            const float cm = __ldg(maskRow + k);
            if (cm <= -1.0e4f) {
                ordRow[k] = 0u;
                continue;
            }
            const uint8_t* kRowBytes = kCacheBytes + (b * Tk + k) * packedRowBytes;
            const float kScale = dsaLoadScaleF32(kRowBytes + Didx);
            const float s = dsaScoreInt8KeyRow(
                sW, sQ, qBuf, qTypeCode, qGlobalBase, kRowBytes, kScale, cm, Hidx, Didx, useSmemQ);
            const uint32_t o = dsaFloatToOrdered(s);
            ordRow[k] = o ? o : 1u;
        }
    }
    __syncthreads();

    const uint32_t kthOrd = dsaRadixTopKThreshold(ordRow, kStart, kEnd, topK, sHist, sPrefix, sRemK);
    dsaFillMaskRange(outRow, 0LL, kStart, maskFill, tid);
    for (LongType k = kStart + tid; k < kEnd; k += 128) {
        const uint32_t ord = ordRow[k];
        outRow[k] = (ord != 0u && ord >= kthOrd) ? maskRow[k] : maskFill;
    }
    dsaFillMaskRange(outRow, kEnd, Tk, maskFill, tid);
}

// ── Round 174: Fused Qwen4 QSA Compressed-Key Block Indexer (qsa_block_indexer) ──
// Replaces ~35 unfused SameDiff ops (gather/where/concat/slice/mean/rmsNorm/fusedRoPE/mmul/
// relu/sum/TopK/tile/gt/where) + full-cache stateCommitCopy with 3 CUDA-Graph-safe kernels:
//   1. dsaUpdateQsaKCacheInPlaceKernel (or Vec128 out-of-place)
//   2. qsaPoolNormRopeKernel (active visible blocks [0 .. maxVis) only; instant exit when maxVis <= kEff)
//   3. qsaBlockScoreTopkMaskKernel (4-warp register-Q dot + 4-pass radix TopK + direct float4 mask expand)

SD_DEVICE SD_INLINE float4 qsaLoadFloat4(const void* buf, int typeCode, LongType elemIdx) {
    if (typeCode == 0) {
        const float* p = static_cast<const float*>(buf) + elemIdx;
        if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
            return __ldg(reinterpret_cast<const float4*>(p));
        }
        return make_float4(__ldg(p), __ldg(p + 1), __ldg(p + 2), __ldg(p + 3));
    }
    if (typeCode == 2) {
        const uint16_t* p = static_cast<const uint16_t*>(buf) + elemIdx;
        if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) {
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(p));
            return make_float4(
                __uint_as_float((raw.x & 0xFFFFu) << 16),
                __uint_as_float(raw.x & 0xFFFF0000u),
                __uint_as_float((raw.y & 0xFFFFu) << 16),
                __uint_as_float(raw.y & 0xFFFF0000u));
        }
    } else if (typeCode == 1) {
        const uint16_t* p = static_cast<const uint16_t*>(buf) + elemIdx;
        if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) {
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(p));
            const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
            const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
            return make_float4(lo.x, lo.y, hi.x, hi.y);
        }
    }
    return make_float4(
        moeLoadFloat(buf, typeCode, elemIdx + 0),
        moeLoadFloat(buf, typeCode, elemIdx + 1),
        moeLoadFloat(buf, typeCode, elemIdx + 2),
        moeLoadFloat(buf, typeCode, elemIdx + 3));
}

template <int kThreads>
SD_DEVICE SD_INLINE void qsaCopyMaskRangeT(
    const float* __restrict__ maskRow, float* __restrict__ outRow,
    LongType beginK, LongType endK, int tid) {
    if (beginK >= endK) return;
    LongType k0 = beginK;
    const bool aligned4 = (((reinterpret_cast<uintptr_t>(maskRow) |
                             reinterpret_cast<uintptr_t>(outRow)) & 15u) == 0u);
    if (aligned4) {
        const LongType alignedStart = (beginK + 3LL) & ~3LL;
        const LongType alignedEnd = endK & ~3LL;
        if (alignedStart < alignedEnd) {
            for (LongType k = beginK + tid; k < alignedStart; k += kThreads) {
                outRow[k] = __ldg(maskRow + k);
            }
            const float4* m4 = reinterpret_cast<const float4*>(maskRow);
            float4* o4 = reinterpret_cast<float4*>(outRow);
            const LongType vStart = alignedStart >> 2;
            const LongType vEnd = alignedEnd >> 2;
            for (LongType v = vStart + tid; v < vEnd; v += kThreads) {
                o4[v] = __ldg(m4 + v);
            }
            k0 = alignedEnd;
        }
    }
    for (LongType k = k0 + tid; k < endK; k += kThreads) {
        outRow[k] = __ldg(maskRow + k);
    }
}

template <int kThreads>
SD_DEVICE SD_INLINE void qsaFillMaskRangeT(
    float* __restrict__ outRow, LongType beginK, LongType endK, float fillVal, int tid) {
    if (beginK >= endK) return;
    LongType k0 = beginK;
    if ((reinterpret_cast<uintptr_t>(outRow) & 15u) == 0u) {
        const LongType alignedStart = (beginK + 3LL) & ~3LL;
        const LongType alignedEnd = endK & ~3LL;
        if (alignedStart < alignedEnd) {
            for (LongType k = beginK + tid; k < alignedStart; k += kThreads) {
                outRow[k] = fillVal;
            }
            float4* o4 = reinterpret_cast<float4*>(outRow);
            const float4 fv = make_float4(fillVal, fillVal, fillVal, fillVal);
            const LongType vStart = alignedStart >> 2;
            const LongType vEnd = alignedEnd >> 2;
            for (LongType v = vStart + tid; v < vEnd; v += kThreads) {
                o4[v] = fv;
            }
            k0 = alignedEnd;
        }
    }
    for (LongType k = k0 + tid; k < endK; k += kThreads) {
        outRow[k] = fillVal;
    }
}

SD_DEVICE SD_INLINE void qsaCopyMaskRange(
    const float* __restrict__ maskRow, float* __restrict__ outRow,
    LongType beginK, LongType endK, int tid) {
    qsaCopyMaskRangeT<128>(maskRow, outRow, beginK, endK, tid);
}

SD_KERNEL __launch_bounds__(128, 4) void qsaPoolNormRopeKernel(
    const void* __restrict__ kCacheBuf, int kTypeCode,
    const void* __restrict__ kNormBuf, int kNormTypeCode,
    MoeIndexArg posOffArg,
    float* __restrict__ kPooledOut,
    LongType B, LongType Tq, LongType Tk, LongType Didx, LongType nBlocks,
    int topKBlocks, int C, int ropeType, int rotaryDim, bool hasKNorm,
    float ropeFreqBase, float normEps) {
    const LongType bi = static_cast<LongType>(blockIdx.y);
    if (bi >= B) return;
    const LongType posOff = posOffArg.load(bi);
    const LongType maxQPos = posOff + Tq - static_cast<LongType>(1);
    const LongType rawMaxVis = (maxQPos >= 0) ? ((maxQPos + static_cast<LongType>(1)) / static_cast<LongType>(C)) : static_cast<LongType>(0);
    const LongType maxVis = (rawMaxVis < nBlocks) ? rawMaxVis : nBlocks;
    const LongType kEff = (nBlocks < static_cast<LongType>(topKBlocks)) ? nBlocks : static_cast<LongType>(topKBlocks);
    if (topKBlocks <= 0 || maxVis <= kEff) return;

    const LongType blk = static_cast<LongType>(blockIdx.x);
    if (blk >= maxVis) return;
    const int tid = static_cast<int>(threadIdx.x);

    extern __shared__ float sPoolMean[];
    __shared__ float sWarpSq[4];
    __shared__ float sInvRms;

    const float invC = 1.0f / static_cast<float>(C);
    const LongType baseK = blk * static_cast<LongType>(C);
    float localSq = 0.0f;
    for (LongType d = tid; d < Didx; d += 128) {
        float acc = 0.0f;
        for (int c = 0; c < C; ++c) {
            const LongType kIdx = baseK + c;
            if (kIdx < Tk) {
                acc += moeLoadFloat(kCacheBuf, kTypeCode, (bi * Tk + kIdx) * Didx + d);
            }
        }
        const float m = acc * invC;
        sPoolMean[d] = m;
        localSq = fmaf(m, m, localSq);
    }
    if (hasKNorm) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            localSq += __shfl_xor_sync(0xffffffffu, localSq, off);
        }
        const int warpId = tid >> 5;
        const int lane = tid & 31;
        if (lane == 0) sWarpSq[warpId] = localSq;
        __syncthreads();
        if (tid == 0) {
            const float tot = (sWarpSq[0] + sWarpSq[1]) + (sWarpSq[2] + sWarpSq[3]);
            sInvRms = 1.0f / sqrtf(tot / static_cast<float>(Didx) + normEps);
        }
        __syncthreads();
        const float invRms = sInvRms;
        for (LongType d = tid; d < Didx; d += 128) {
            sPoolMean[d] = sPoolMean[d] * invRms * moeLoadFloat(kNormBuf, kNormTypeCode, d);
        }
    }
    __syncthreads();

    float* outRow = kPooledOut + (bi * nBlocks + blk) * Didx;
    const LongType rotLim = static_cast<LongType>(rotaryDim);
    const LongType effRot = (ropeType >= 0 && rotaryDim > 0)
        ? ((rotLim < Didx) ? rotLim : Didx)
        : static_cast<LongType>(0);
    const LongType halfRot = effRot >> 1;
    if (halfRot > 0) {
        const float pos = static_cast<float>(blk);
        const float scaleF = static_cast<float>(C);
        const float widthF = static_cast<float>(rotaryDim);
        for (LongType p = tid; p < halfRot; p += 128) {
            const LongType first = (ropeType == 1) ? (2LL * p) : p;
            const LongType second = (ropeType == 1) ? (2LL * p + 1LL) : (p + halfRot);
            const float invFreq = ropeInverseFrequency<float>(
                ropeFreqBase, scaleF, static_cast<float>(p), widthF);
            float sinVal = 0.0f, cosVal = 1.0f;
            sincosf(pos * invFreq, &sinVal, &cosVal);
            float outFirst = 0.0f, outSecond = 0.0f;
            ropeRotatePair<float>(sPoolMean[first], sPoolMean[second], cosVal, sinVal, outFirst, outSecond);
            outRow[first] = outFirst;
            outRow[second] = outSecond;
        }
    }
    for (LongType d = (halfRot << 1) + tid; d < Didx; d += 128) {
        outRow[d] = sPoolMean[d];
    }
}

SD_KERNEL __launch_bounds__(128, 4) void qsaBlockScoreTopkMaskKernel(
    const void* __restrict__ qBuf, int qTypeCode,
    const float* __restrict__ kPooled,
    const float* __restrict__ causalMask, bool maskHasBatch,
    MoeIndexArg cachePosArg,
    MoeIndexArg posOffArg,
    uint32_t* __restrict__ ordScratch,
    float* __restrict__ effMask,
    LongType B, LongType Tq, LongType Hidx, LongType Didx, LongType Tk,
    LongType nBlocks, LongType ordStride,
    int topKBlocks, int C, float scale, float maskFill,
    bool inPlaceBounded, bool useSmemQ) {
    const LongType bq = static_cast<LongType>(blockIdx.x);
    if (bq >= B * Tq) return;
    const LongType bi = bq / Tq;
    const LongType q = bq % Tq;
    const int tid = static_cast<int>(threadIdx.x);

    const LongType posOff = posOffArg.load(bi);
    const LongType cachePos = cachePosArg.load(bi);
    const LongType boundEnd = ((cachePos + Tq) > (posOff + Tq)) ? (cachePos + Tq) : (posOff + Tq);
    const LongType writeEnd = inPlaceBounded
        ? ((cachePos >= 0) ? ((boundEnd < Tk) ? boundEnd : Tk) : Tk)
        : Tk;

    const float* maskRow = causalMask + ((maskHasBatch ? bi : static_cast<LongType>(0)) * Tq + q) * Tk;
    float* outRow = effMask + bq * Tk;

    if (topKBlocks <= 0) {
        qsaCopyMaskRange(maskRow, outRow, 0, writeEnd, tid);
        return;
    }

    const LongType qPos = posOff + q;
    const LongType rawVis = (qPos >= 0) ? ((qPos + static_cast<LongType>(1)) / static_cast<LongType>(C)) : static_cast<LongType>(0);
    const LongType nVis = (rawVis < nBlocks) ? rawVis : nBlocks;
    const int kEff = static_cast<int>((nBlocks < static_cast<LongType>(topKBlocks)) ? nBlocks : static_cast<LongType>(topKBlocks));

    // Exact short-circuit when every causally visible block fits inside the top-K budget
    // (100% of short prompts <= topKBlocks*C and chunk 0 of long prefill):
    // since blockScores = sum_h(relu(...)) >= 0 > maskFill, every visible block is selected,
    // so keepToken(q, kv) == (kv <= qPos) bit-identically.
    if (nVis <= static_cast<LongType>(kEff)) {
        const LongType qPlus1 = qPos + static_cast<LongType>(1);
        const LongType keepEnd = (qPos >= 0) ? ((qPlus1 < writeEnd) ? qPlus1 : writeEnd) : static_cast<LongType>(0);
        qsaCopyMaskRange(maskRow, outRow, 0, keepEnd, tid);
        dsaFillMaskRange(outRow, keepEnd, writeEnd, maskFill, tid);
        return;
    }

    extern __shared__ float sQsaQ[];
    __shared__ uint32_t sHist[256];
    __shared__ uint32_t sPrefix;
    __shared__ int sRemK;

    const int warpId = tid >> 5;
    const int lane = tid & 31;
    uint32_t* ordRow = ordScratch + bq * ordStride;
    const float* kPoolBatch = kPooled + (bi * nBlocks) * Didx;

    if (Hidx == 4 && Didx == 128) {
        // Fast register-Q path for Qwen4 (Hidx=4, Didx=128):
        // vectorized Q load + 2x ILP float4 LDG.128 block scoring per warp.
        const LongType qBase = bq * 512LL + static_cast<LongType>(lane) * 4LL;
        const float4 q0 = qsaLoadFloat4(qBuf, qTypeCode, qBase + 0);
        const float4 q1 = qsaLoadFloat4(qBuf, qTypeCode, qBase + 128);
        const float4 q2 = qsaLoadFloat4(qBuf, qTypeCode, qBase + 256);
        const float4 q3 = qsaLoadFloat4(qBuf, qTypeCode, qBase + 384);

        const float4* kPool4 = reinterpret_cast<const float4*>(kPoolBatch);
        LongType blk = warpId;
        for (; blk + 4 < nVis; blk += 8) {
            const float4 kvA = __ldg(kPool4 + blk * 32LL + lane);
            const float4 kvB = __ldg(kPool4 + (blk + 4LL) * 32LL + lane);
            float d0A = fmaf(q0.x, kvA.x, fmaf(q0.y, kvA.y, fmaf(q0.z, kvA.z, q0.w * kvA.w)));
            float d1A = fmaf(q1.x, kvA.x, fmaf(q1.y, kvA.y, fmaf(q1.z, kvA.z, q1.w * kvA.w)));
            float d2A = fmaf(q2.x, kvA.x, fmaf(q2.y, kvA.y, fmaf(q2.z, kvA.z, q2.w * kvA.w)));
            float d3A = fmaf(q3.x, kvA.x, fmaf(q3.y, kvA.y, fmaf(q3.z, kvA.z, q3.w * kvA.w)));
            float d0B = fmaf(q0.x, kvB.x, fmaf(q0.y, kvB.y, fmaf(q0.z, kvB.z, q0.w * kvB.w)));
            float d1B = fmaf(q1.x, kvB.x, fmaf(q1.y, kvB.y, fmaf(q1.z, kvB.z, q1.w * kvB.w)));
            float d2B = fmaf(q2.x, kvB.x, fmaf(q2.y, kvB.y, fmaf(q2.z, kvB.z, q2.w * kvB.w)));
            float d3B = fmaf(q3.x, kvB.x, fmaf(q3.y, kvB.y, fmaf(q3.z, kvB.z, q3.w * kvB.w)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                d0A += __shfl_xor_sync(0xffffffffu, d0A, off);
                d1A += __shfl_xor_sync(0xffffffffu, d1A, off);
                d2A += __shfl_xor_sync(0xffffffffu, d2A, off);
                d3A += __shfl_xor_sync(0xffffffffu, d3A, off);
                d0B += __shfl_xor_sync(0xffffffffu, d0B, off);
                d1B += __shfl_xor_sync(0xffffffffu, d1B, off);
                d2B += __shfl_xor_sync(0xffffffffu, d2B, off);
                d3B += __shfl_xor_sync(0xffffffffu, d3B, off);
            }
            if (lane == 0) {
                const float sA = ((fmaxf(0.0f, d0A) + fmaxf(0.0f, d1A))
                                + (fmaxf(0.0f, d2A) + fmaxf(0.0f, d3A))) * scale;
                const uint32_t oA = dsaFloatToOrdered(sA);
                ordRow[blk] = oA ? oA : 1u;
                const float sB = ((fmaxf(0.0f, d0B) + fmaxf(0.0f, d1B))
                                + (fmaxf(0.0f, d2B) + fmaxf(0.0f, d3B))) * scale;
                const uint32_t oB = dsaFloatToOrdered(sB);
                ordRow[blk + 4LL] = oB ? oB : 1u;
            }
        }
        if (blk < nVis) {
            const float4 kv = __ldg(kPool4 + blk * 32LL + lane);
            float d0 = fmaf(q0.x, kv.x, fmaf(q0.y, kv.y, fmaf(q0.z, kv.z, q0.w * kv.w)));
            float d1 = fmaf(q1.x, kv.x, fmaf(q1.y, kv.y, fmaf(q1.z, kv.z, q1.w * kv.w)));
            float d2 = fmaf(q2.x, kv.x, fmaf(q2.y, kv.y, fmaf(q2.z, kv.z, q2.w * kv.w)));
            float d3 = fmaf(q3.x, kv.x, fmaf(q3.y, kv.y, fmaf(q3.z, kv.z, q3.w * kv.w)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                d0 += __shfl_xor_sync(0xffffffffu, d0, off);
                d1 += __shfl_xor_sync(0xffffffffu, d1, off);
                d2 += __shfl_xor_sync(0xffffffffu, d2, off);
                d3 += __shfl_xor_sync(0xffffffffu, d3, off);
            }
            if (lane == 0) {
                const float s = ((fmaxf(0.0f, d0) + fmaxf(0.0f, d1))
                               + (fmaxf(0.0f, d2) + fmaxf(0.0f, d3))) * scale;
                const uint32_t o = dsaFloatToOrdered(s);
                ordRow[blk] = o ? o : 1u;
            }
        }
    } else {
        const LongType qLen = Hidx * Didx;
        const LongType qGlobalBase = bq * qLen;
        if (useSmemQ) {
            for (LongType i = tid; i < qLen; i += 128) {
                sQsaQ[i] = moeLoadFloat(qBuf, qTypeCode, qGlobalBase + i);
            }
            __syncthreads();
        }
        for (LongType blk = warpId; blk < nVis; blk += 4) {
            const float* kPtr = kPoolBatch + blk * Didx;
            float s = 0.0f;
            for (LongType h = 0; h < Hidx; ++h) {
                float dot = 0.0f;
                if (useSmemQ) {
                    const float* qh = sQsaQ + h * Didx;
                    for (LongType d = lane; d < Didx; d += 32) {
                        dot = fmaf(qh[d], __ldg(kPtr + d), dot);
                    }
                } else {
                    const LongType qOff = qGlobalBase + h * Didx;
                    for (LongType d = lane; d < Didx; d += 32) {
                        dot = fmaf(moeLoadFloat(qBuf, qTypeCode, qOff + d), __ldg(kPtr + d), dot);
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xffffffffu, dot, off);
                }
                if (lane == 0 && dot > 0.0f) s += dot;
            }
            if (lane == 0) {
                const uint32_t o = dsaFloatToOrdered(s * scale);
                ordRow[blk] = o ? o : 1u;
            }
        }
    }
    __syncthreads();

    const uint32_t kthOrd = dsaRadixTopKThreshold(ordRow, 0LL, nVis, kEff, sHist, sPrefix, sRemK);

    // Direct token-level mask expansion + unfinished tail [nVis*C .. qPos] + masked future
    const LongType visToks = nVis * static_cast<LongType>(C);
    const LongType fullTokEnd = (visToks < writeEnd) ? visToks : writeEnd;
    const LongType qPlus1 = qPos + static_cast<LongType>(1);
    const LongType keepTailEnd = (qPos >= 0) ? ((qPlus1 < writeEnd) ? qPlus1 : writeEnd) : static_cast<LongType>(0);

    if (C == 4 && (((reinterpret_cast<uintptr_t>(maskRow) |
                     reinterpret_cast<uintptr_t>(outRow)) & 15u) == 0u)) {
        const LongType fullBlocks = fullTokEnd >> 2;
        const float4* m4 = reinterpret_cast<const float4*>(maskRow);
        float4* o4 = reinterpret_cast<float4*>(outRow);
        const float4 fv = make_float4(maskFill, maskFill, maskFill, maskFill);
        for (LongType blk = tid; blk < fullBlocks; blk += 128) {
            o4[blk] = (__ldg(ordRow + blk) >= kthOrd) ? __ldg(m4 + blk) : fv;
        }
        for (LongType kv = (fullBlocks << 2) + tid; kv < fullTokEnd; kv += 128) {
            outRow[kv] = (__ldg(ordRow + (kv >> 2)) >= kthOrd) ? __ldg(maskRow + kv) : maskFill;
        }
    } else {
        for (LongType kv = tid; kv < fullTokEnd; kv += 128) {
            const LongType blk = kv / static_cast<LongType>(C);
            outRow[kv] = (__ldg(ordRow + blk) >= kthOrd) ? __ldg(maskRow + kv) : maskFill;
        }
    }
    for (LongType kv = fullTokEnd + tid; kv < keepTailEnd; kv += 128) {
        outRow[kv] = __ldg(maskRow + kv);
    }
    dsaFillMaskRange(outRow, keepTailEnd, writeEnd, maskFill, tid);
}

// Split-KV QSA decode/verify fast path (totalQ <= 16, nBlocks >= 64):
//   Stage 1 (qsaSplitScoreKernel): grid=(numSplits, totalQ, 1), 128 threads — saturates all SMs
//     for low-Q decode/MTP-verify (e.g. totalQ=4 -> grid=(24,4)=96 CTAs instead of 4 CTAs).
//     Instant zero-work exit when nVis <= kEff (short prompts <= topKBlocks*C).
//   Stage 2 (qsaSplitTopkExpandKernel): grid=(totalQ, 1, 1), 256 threads — 4-banked uint4 radix
//     TopK over ordRow[0..nVis) + direct float4 token-level mask expansion (or exact short-circuit).
SD_KERNEL __launch_bounds__(128, 4) void qsaSplitScoreKernel(
    const void* __restrict__ qBuf, int qTypeCode,
    const float* __restrict__ kPooled,
    MoeIndexArg posOffArg,
    uint32_t* __restrict__ ordScratch,
    LongType B, LongType Tq, LongType Hidx, LongType Didx,
    LongType nBlocks, LongType ordStride,
    int topKBlocks, int C, float scale, int numSplits, bool useSmemQ) {
    const int splitIdx = static_cast<int>(blockIdx.x);
    const LongType bq = static_cast<LongType>(blockIdx.y);
    if (splitIdx >= numSplits || bq >= B * Tq || topKBlocks <= 0) return;

    const LongType bi = bq / Tq;
    const LongType q = bq % Tq;
    const LongType posOff = posOffArg.load(bi);
    const LongType qPos = posOff + q;
    const LongType rawVis = (qPos >= 0)
        ? ((qPos + static_cast<LongType>(1)) / static_cast<LongType>(C))
        : static_cast<LongType>(0);
    const LongType nVis = (rawVis < nBlocks) ? rawVis : nBlocks;
    const LongType kEff = (nBlocks < static_cast<LongType>(topKBlocks))
        ? nBlocks
        : static_cast<LongType>(topKBlocks);
    if (nVis <= kEff) return;

    const LongType bBegin = (nVis * static_cast<LongType>(splitIdx)) / static_cast<LongType>(numSplits);
    const LongType bEnd = (nVis * static_cast<LongType>(splitIdx + 1)) / static_cast<LongType>(numSplits);
    if (bBegin >= bEnd) return;

    extern __shared__ float sQsaQ[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warpId = tid >> 5;
    const int lane = tid & 31;
    uint32_t* ordRow = ordScratch + bq * ordStride;
    const float* kPoolBatch = kPooled + (bi * nBlocks) * Didx;

    if (Hidx == 4 && Didx == 128) {
        const LongType qBase = bq * 512LL + static_cast<LongType>(lane) * 4LL;
        const float4 q0 = qsaLoadFloat4(qBuf, qTypeCode, qBase + 0);
        const float4 q1 = qsaLoadFloat4(qBuf, qTypeCode, qBase + 128);
        const float4 q2 = qsaLoadFloat4(qBuf, qTypeCode, qBase + 256);
        const float4 q3 = qsaLoadFloat4(qBuf, qTypeCode, qBase + 384);

        const float4* kPool4 = reinterpret_cast<const float4*>(kPoolBatch);
        LongType blk = bBegin + warpId;
        for (; blk + 4 < bEnd; blk += 8) {
            const float4 kvA = __ldg(kPool4 + blk * 32LL + lane);
            const float4 kvB = __ldg(kPool4 + (blk + 4LL) * 32LL + lane);
            float d0A = fmaf(q0.x, kvA.x, fmaf(q0.y, kvA.y, fmaf(q0.z, kvA.z, q0.w * kvA.w)));
            float d1A = fmaf(q1.x, kvA.x, fmaf(q1.y, kvA.y, fmaf(q1.z, kvA.z, q1.w * kvA.w)));
            float d2A = fmaf(q2.x, kvA.x, fmaf(q2.y, kvA.y, fmaf(q2.z, kvA.z, q2.w * kvA.w)));
            float d3A = fmaf(q3.x, kvA.x, fmaf(q3.y, kvA.y, fmaf(q3.z, kvA.z, q3.w * kvA.w)));
            float d0B = fmaf(q0.x, kvB.x, fmaf(q0.y, kvB.y, fmaf(q0.z, kvB.z, q0.w * kvB.w)));
            float d1B = fmaf(q1.x, kvB.x, fmaf(q1.y, kvB.y, fmaf(q1.z, kvB.z, q1.w * kvB.w)));
            float d2B = fmaf(q2.x, kvB.x, fmaf(q2.y, kvB.y, fmaf(q2.z, kvB.z, q2.w * kvB.w)));
            float d3B = fmaf(q3.x, kvB.x, fmaf(q3.y, kvB.y, fmaf(q3.z, kvB.z, q3.w * kvB.w)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                d0A += __shfl_xor_sync(0xffffffffu, d0A, off);
                d1A += __shfl_xor_sync(0xffffffffu, d1A, off);
                d2A += __shfl_xor_sync(0xffffffffu, d2A, off);
                d3A += __shfl_xor_sync(0xffffffffu, d3A, off);
                d0B += __shfl_xor_sync(0xffffffffu, d0B, off);
                d1B += __shfl_xor_sync(0xffffffffu, d1B, off);
                d2B += __shfl_xor_sync(0xffffffffu, d2B, off);
                d3B += __shfl_xor_sync(0xffffffffu, d3B, off);
            }
            if (lane == 0) {
                const float sA = ((fmaxf(0.0f, d0A) + fmaxf(0.0f, d1A))
                                + (fmaxf(0.0f, d2A) + fmaxf(0.0f, d3A))) * scale;
                const uint32_t oA = dsaFloatToOrdered(sA);
                ordRow[blk] = oA ? oA : 1u;
                const float sB = ((fmaxf(0.0f, d0B) + fmaxf(0.0f, d1B))
                                + (fmaxf(0.0f, d2B) + fmaxf(0.0f, d3B))) * scale;
                const uint32_t oB = dsaFloatToOrdered(sB);
                ordRow[blk + 4LL] = oB ? oB : 1u;
            }
        }
        if (blk < bEnd) {
            const float4 kv = __ldg(kPool4 + blk * 32LL + lane);
            float d0 = fmaf(q0.x, kv.x, fmaf(q0.y, kv.y, fmaf(q0.z, kv.z, q0.w * kv.w)));
            float d1 = fmaf(q1.x, kv.x, fmaf(q1.y, kv.y, fmaf(q1.z, kv.z, q1.w * kv.w)));
            float d2 = fmaf(q2.x, kv.x, fmaf(q2.y, kv.y, fmaf(q2.z, kv.z, q2.w * kv.w)));
            float d3 = fmaf(q3.x, kv.x, fmaf(q3.y, kv.y, fmaf(q3.z, kv.z, q3.w * kv.w)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                d0 += __shfl_xor_sync(0xffffffffu, d0, off);
                d1 += __shfl_xor_sync(0xffffffffu, d1, off);
                d2 += __shfl_xor_sync(0xffffffffu, d2, off);
                d3 += __shfl_xor_sync(0xffffffffu, d3, off);
            }
            if (lane == 0) {
                const float s = ((fmaxf(0.0f, d0) + fmaxf(0.0f, d1))
                               + (fmaxf(0.0f, d2) + fmaxf(0.0f, d3))) * scale;
                const uint32_t o = dsaFloatToOrdered(s);
                ordRow[blk] = o ? o : 1u;
            }
        }
    } else {
        const LongType qLen = Hidx * Didx;
        const LongType qGlobalBase = bq * qLen;
        if (useSmemQ) {
            for (LongType i = tid; i < qLen; i += 128) {
                sQsaQ[i] = moeLoadFloat(qBuf, qTypeCode, qGlobalBase + i);
            }
            __syncthreads();
        }
        for (LongType blk = bBegin + warpId; blk < bEnd; blk += 4) {
            const float* kPtr = kPoolBatch + blk * Didx;
            float s = 0.0f;
            for (LongType h = 0; h < Hidx; ++h) {
                float dot = 0.0f;
                if (useSmemQ) {
                    const float* qh = sQsaQ + h * Didx;
                    for (LongType d = lane; d < Didx; d += 32) {
                        dot = fmaf(qh[d], __ldg(kPtr + d), dot);
                    }
                } else {
                    const LongType qOff = qGlobalBase + h * Didx;
                    for (LongType d = lane; d < Didx; d += 32) {
                        dot = fmaf(moeLoadFloat(qBuf, qTypeCode, qOff + d), __ldg(kPtr + d), dot);
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xffffffffu, dot, off);
                }
                if (lane == 0 && dot > 0.0f) s += dot;
            }
            if (lane == 0) {
                const uint32_t o = dsaFloatToOrdered(s * scale);
                ordRow[blk] = o ? o : 1u;
            }
        }
    }
}

SD_KERNEL __launch_bounds__(256, 2) void qsaSplitTopkExpandKernel(
    const float* __restrict__ causalMask, bool maskHasBatch,
    MoeIndexArg cachePosArg,
    MoeIndexArg posOffArg,
    const uint32_t* __restrict__ ordScratch,
    float* __restrict__ effMask,
    LongType B, LongType Tq, LongType Tk,
    LongType nBlocks, LongType ordStride,
    int topKBlocks, int C, float maskFill, bool inPlaceBounded) {
    const LongType bq = static_cast<LongType>(blockIdx.x);
    if (bq >= B * Tq) return;
    const LongType bi = bq / Tq;
    const LongType q = bq % Tq;
    const int tid = static_cast<int>(threadIdx.x);

    const LongType posOff = posOffArg.load(bi);
    const LongType cachePos = cachePosArg.load(bi);
    const LongType boundEnd = ((cachePos + Tq) > (posOff + Tq)) ? (cachePos + Tq) : (posOff + Tq);
    const LongType writeEnd = inPlaceBounded
        ? ((cachePos >= 0) ? ((boundEnd < Tk) ? boundEnd : Tk) : Tk)
        : Tk;

    const float* maskRow = causalMask + ((maskHasBatch ? bi : static_cast<LongType>(0)) * Tq + q) * Tk;
    float* outRow = effMask + bq * Tk;

    if (topKBlocks <= 0) {
        qsaCopyMaskRangeT<256>(maskRow, outRow, 0, writeEnd, tid);
        return;
    }

    const LongType qPos = posOff + q;
    const LongType rawVis = (qPos >= 0)
        ? ((qPos + static_cast<LongType>(1)) / static_cast<LongType>(C))
        : static_cast<LongType>(0);
    const LongType nVis = (rawVis < nBlocks) ? rawVis : nBlocks;
    const int kEff = static_cast<int>((nBlocks < static_cast<LongType>(topKBlocks))
        ? nBlocks
        : static_cast<LongType>(topKBlocks));

    if (nVis <= static_cast<LongType>(kEff)) {
        const LongType qPlus1 = qPos + static_cast<LongType>(1);
        const LongType keepEnd = (qPos >= 0) ? ((qPlus1 < writeEnd) ? qPlus1 : writeEnd) : static_cast<LongType>(0);
        qsaCopyMaskRangeT<256>(maskRow, outRow, 0, keepEnd, tid);
        qsaFillMaskRangeT<256>(outRow, keepEnd, writeEnd, maskFill, tid);
        return;
    }

    __shared__ uint32_t sHist[4][256];
    __shared__ uint32_t sPrefix;
    __shared__ int32_t sRemK;

    const uint32_t* ordRow = ordScratch + bq * ordStride;
    if (tid == 0) {
        sPrefix = 0u;
        sRemK = kEff;
    }
    __syncthreads();

    const int bank = (tid >> 5) & 3;
    const LongType n4 = nVis >> 2;
    const uint4* ord4 = reinterpret_cast<const uint4*>(ordRow);
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(ordRow) & 15u) == 0u);
    uint32_t prefixMask = 0u;

    for (int shift = 24; shift >= 0; shift -= 8) {
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            sHist[b][tid] = 0u;
        }
        __syncthreads();
        const uint32_t curPrefix = sPrefix;
        if (aligned4 && n4 > 0) {
            for (LongType v = tid; v < n4; v += 256) {
                const uint4 ov = __ldg(ord4 + v);
                if (ov.x != 0u && (ov.x & prefixMask) == curPrefix) atomicAdd(&sHist[bank][(ov.x >> shift) & 255u], 1u);
                if (ov.y != 0u && (ov.y & prefixMask) == curPrefix) atomicAdd(&sHist[bank][(ov.y >> shift) & 255u], 1u);
                if (ov.z != 0u && (ov.z & prefixMask) == curPrefix) atomicAdd(&sHist[bank][(ov.z >> shift) & 255u], 1u);
                if (ov.w != 0u && (ov.w & prefixMask) == curPrefix) atomicAdd(&sHist[bank][(ov.w >> shift) & 255u], 1u);
            }
            for (LongType blk = (n4 << 2) + tid; blk < nVis; blk += 256) {
                const uint32_t ord = __ldg(ordRow + blk);
                if (ord != 0u && (ord & prefixMask) == curPrefix) {
                    atomicAdd(&sHist[bank][(ord >> shift) & 255u], 1u);
                }
            }
        } else {
            for (LongType blk = tid; blk < nVis; blk += 256) {
                const uint32_t ord = __ldg(ordRow + blk);
                if (ord != 0u && (ord & prefixMask) == curPrefix) {
                    atomicAdd(&sHist[bank][(ord >> shift) & 255u], 1u);
                }
            }
        }
        __syncthreads();
        sHist[0][tid] = (sHist[0][tid] + sHist[1][tid]) + (sHist[2][tid] + sHist[3][tid]);
        __syncthreads();
        if (tid == 0) {
            int32_t running = 0;
            const int32_t rem = sRemK;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const int32_t c = static_cast<int32_t>(sHist[0][b]);
                if (running + c >= rem) {
                    chosen = static_cast<uint32_t>(b);
                    sRemK = rem - running;
                    break;
                }
                running += c;
            }
            sPrefix = curPrefix | (chosen << shift);
        }
        __syncthreads();
        prefixMask |= (0xFFu << shift);
    }

    const uint32_t kthOrd = sPrefix;
    const LongType visToks = nVis * static_cast<LongType>(C);
    const LongType fullTokEnd = (visToks < writeEnd) ? visToks : writeEnd;
    const LongType qPlus1 = qPos + static_cast<LongType>(1);
    const LongType keepTailEnd = (qPos >= 0) ? ((qPlus1 < writeEnd) ? qPlus1 : writeEnd) : static_cast<LongType>(0);

    if (C == 4 && (((reinterpret_cast<uintptr_t>(maskRow) |
                     reinterpret_cast<uintptr_t>(outRow)) & 15u) == 0u)) {
        const LongType fullBlocks = fullTokEnd >> 2;
        const float4* m4 = reinterpret_cast<const float4*>(maskRow);
        float4* o4 = reinterpret_cast<float4*>(outRow);
        const float4 fv = make_float4(maskFill, maskFill, maskFill, maskFill);
        for (LongType blk = tid; blk < fullBlocks; blk += 256) {
            o4[blk] = (__ldg(ordRow + blk) >= kthOrd) ? __ldg(m4 + blk) : fv;
        }
        for (LongType kv = (fullBlocks << 2) + tid; kv < fullTokEnd; kv += 256) {
            outRow[kv] = (__ldg(ordRow + (kv >> 2)) >= kthOrd) ? __ldg(maskRow + kv) : maskFill;
        }
    } else {
        for (LongType kv = tid; kv < fullTokEnd; kv += 256) {
            const LongType blk = kv / static_cast<LongType>(C);
            outRow[kv] = (__ldg(ordRow + blk) >= kthOrd) ? __ldg(maskRow + kv) : maskFill;
        }
    }
    for (LongType kv = fullTokEnd + tid; kv < keepTailEnd; kv += 256) {
        outRow[kv] = __ldg(maskRow + kv);
    }
    qsaFillMaskRangeT<256>(outRow, keepTailEnd, writeEnd, maskFill, tid);
}

// ── Round 185: Compact QSA Block Index List + BF16 Tensor Core Block Scorer ──
// Eliminates the 6.64 GB dense [B, 1, Tq, Tk] effectiveMask allocation AND cuts kPooled DRAM
// traffic by 64x (BQ=64 query rows share BK=32 pooled K blocks via mma.m16n8k16.f32.bf16.bf16.f32).

SD_KERNEL __launch_bounds__(128, 3) void qsaTiledScoreMmaKernel(
    const void* __restrict__ qBuf,
    const float* __restrict__ kPooled,
    MoeIndexArg posOffArg,
    uint32_t* __restrict__ ordScratch,
    LongType B, LongType Tq, LongType qStart, LongType qChunk,
    LongType nBlocks, LongType ordStride,
    int topKBlocks, int C, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(HAVE_ZLUDA)
    const LongType blkBase = static_cast<LongType>(blockIdx.x) * 32LL;
    const LongType qTileLocal = static_cast<LongType>(blockIdx.y) * 64LL;
    const LongType bi = static_cast<LongType>(blockIdx.z);
    if (bi >= B || qTileLocal >= qChunk || blkBase >= nBlocks || topKBlocks <= 0) return;

    const LongType posOff = posOffArg.load(bi);
    const LongType qTileEnd = ((qTileLocal + 64LL) < qChunk) ? (qTileLocal + 64LL) : qChunk;
    const LongType maxQPosInTile = posOff + qStart + qTileEnd - 1LL;
    const LongType rawMaxVis = (maxQPosInTile >= 0)
        ? ((maxQPosInTile + 1LL) / static_cast<LongType>(C))
        : 0LL;
    const LongType maxVis = (rawMaxVis < nBlocks) ? rawMaxVis : nBlocks;
    const LongType kEff = (nBlocks < static_cast<LongType>(topKBlocks))
        ? nBlocks
        : static_cast<LongType>(topKBlocks);
    if (maxVis <= kEff || blkBase >= maxVis) return;

    // 136-element stride avoids SMEM bank conflicts on uint32_t (2x BF16) reads.
    // Total SMEM = (32 + 64) * 136 * 2 B = 26,112 B (25.5 KB, fits in default 48 KB SMEM).
    __shared__ __align__(16) uint16_t sK[32][136];
    __shared__ __align__(16) uint16_t sQ[64][136];

    const int tid = static_cast<int>(threadIdx.x);
    const int warpId = tid >> 5;
    const int lane = tid & 31;
    const int groupID = lane >> 2;  // 0..7
    const int subTid = lane & 3;    // 0..3

    // Load 32 pooled K blocks [blkBase .. blkBase + 32) x 128 FP32 -> BF16 SMEM ONCE for all 4 heads!
    const float* kPoolBatch = kPooled + (bi * nBlocks) * 128LL;
    const float4* kPool4 = reinterpret_cast<const float4*>(kPoolBatch);
    for (int idx = tid; idx < 32 * 32; idx += 128) {
        const int r = idx >> 5;
        const int c4 = idx & 31;
        const LongType blk = blkBase + r;
        if (blk < maxVis) {
            const float4 v = __ldg(kPool4 + blk * 32LL + c4);
            sK[r][c4 * 4 + 0] = __bfloat16_as_ushort(__float2bfloat16_rn(v.x));
            sK[r][c4 * 4 + 1] = __bfloat16_as_ushort(__float2bfloat16_rn(v.y));
            sK[r][c4 * 4 + 2] = __bfloat16_as_ushort(__float2bfloat16_rn(v.z));
            sK[r][c4 * 4 + 3] = __bfloat16_as_ushort(__float2bfloat16_rn(v.w));
        } else {
            sK[r][c4 * 4 + 0] = 0u;
            sK[r][c4 * 4 + 1] = 0u;
            sK[r][c4 * 4 + 2] = 0u;
            sK[r][c4 * 4 + 3] = 0u;
        }
    }

    using AccT = MoeAccT<bfloat16>;
    static_assert(std::is_same<AccT, float>::value, "qsaTiledScoreMmaKernel requires 32-bit float AccT for BF16 MMA");
    const AccT zeroAcc = static_cast<AccT>(0);
    const AccT scaleAcc = static_cast<AccT>(scale);

    AccT sumAcc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        sumAcc[nt][0] = zeroAcc;
        sumAcc[nt][1] = zeroAcc;
        sumAcc[nt][2] = zeroAcc;
        sumAcc[nt][3] = zeroAcc;
    }

    const uint16_t* qBf16 = static_cast<const uint16_t*>(qBuf);
    const int qRow0 = warpId * 16 + groupID;
    const int qRow1 = qRow0 + 8;

    for (int h = 0; h < 4; ++h) {
        // Load 64 queries x 128 BF16 for head h into sQ (64 * 16 uint4 = 1024 uint4 / 128 = 8 LDG.128/thread)
        for (int idx = tid; idx < 64 * 16; idx += 128) {
            const int r = idx >> 4;
            const int c8 = idx & 15;
            const LongType ql = qTileLocal + r;
            if (ql < qChunk) {
                const LongType bq = bi * Tq + (qStart + ql);
                const uint16_t* src = qBf16 + (bq * 4LL + h) * 128LL + c8 * 8;
                *reinterpret_cast<uint4*>(&sQ[r][c8 * 8]) = __ldg(reinterpret_cast<const uint4*>(src));
            } else {
                *reinterpret_cast<uint4*>(&sQ[r][c8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        AccT dAcc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            dAcc[nt][0] = zeroAcc;
            dAcc[nt][1] = zeroAcc;
            dAcc[nt][2] = zeroAcc;
            dAcc[nt][3] = zeroAcc;
        }

#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int cLo = kt * 16 + subTid * 2;
            const int cHi = cLo + 8;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[qRow0][cLo]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[qRow1][cLo]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[qRow0][cHi]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[qRow1][cHi]);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int kRow = nt * 8 + groupID;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[kRow][cLo]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[kRow][cHi]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(dAcc[nt][0]), "=f"(dAcc[nt][1]), "=f"(dAcc[nt][2]), "=f"(dAcc[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                      "r"(b0), "r"(b1),
                      "f"(dAcc[nt][0]), "f"(dAcc[nt][1]), "f"(dAcc[nt][2]), "f"(dAcc[nt][3]));
            }
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            sumAcc[nt][0] += sd::math::sd_max<AccT>(zeroAcc, dAcc[nt][0]);
            sumAcc[nt][1] += sd::math::sd_max<AccT>(zeroAcc, dAcc[nt][1]);
            sumAcc[nt][2] += sd::math::sd_max<AccT>(zeroAcc, dAcc[nt][2]);
            sumAcc[nt][3] += sd::math::sd_max<AccT>(zeroAcc, dAcc[nt][3]);
        }
        __syncthreads();
    }

    const LongType ql0 = qTileLocal + qRow0;
    const LongType ql1 = qTileLocal + qRow1;
    const LongType qPos0 = posOff + qStart + ql0;
    const LongType qPos1 = posOff + qStart + ql1;
    const LongType nVis0 = (ql0 < qChunk && qPos0 >= 0)
        ? (((qPos0 + 1LL) / static_cast<LongType>(C)) < nBlocks ? ((qPos0 + 1LL) / static_cast<LongType>(C)) : nBlocks)
        : 0LL;
    const LongType nVis1 = (ql1 < qChunk && qPos1 >= 0)
        ? (((qPos1 + 1LL) / static_cast<LongType>(C)) < nBlocks ? ((qPos1 + 1LL) / static_cast<LongType>(C)) : nBlocks)
        : 0LL;
    uint32_t* ordRow0 = (nVis0 > kEff) ? (ordScratch + (bi * qChunk + ql0) * ordStride) : nullptr;
    uint32_t* ordRow1 = (nVis1 > kEff) ? (ordScratch + (bi * qChunk + ql1) * ordStride) : nullptr;

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const LongType blk0 = blkBase + nt * 8 + subTid * 2;
        const LongType blk1 = blk0 + 1LL;
        if (ordRow0 != nullptr) {
            if (blk0 < nVis0) {
                const uint32_t o = dsaFloatToOrdered(static_cast<float>(sumAcc[nt][0] * scaleAcc));
                ordRow0[blk0] = o ? o : 1u;
            }
            if (blk1 < nVis0) {
                const uint32_t o = dsaFloatToOrdered(static_cast<float>(sumAcc[nt][1] * scaleAcc));
                ordRow0[blk1] = o ? o : 1u;
            }
        }
        if (ordRow1 != nullptr) {
            if (blk0 < nVis1) {
                const uint32_t o = dsaFloatToOrdered(static_cast<float>(sumAcc[nt][2] * scaleAcc));
                ordRow1[blk0] = o ? o : 1u;
            }
            if (blk1 < nVis1) {
                const uint32_t o = dsaFloatToOrdered(static_cast<float>(sumAcc[nt][3] * scaleAcc));
                ordRow1[blk1] = o ? o : 1u;
            }
        }
    }
#else
    (void)qBuf; (void)kPooled; (void)posOffArg; (void)ordScratch;
    (void)B; (void)Tq; (void)qStart; (void)qChunk; (void)nBlocks; (void)ordStride;
    (void)topKBlocks; (void)C; (void)scale;
#endif
}

// Generic chunked QSA block scorer for compact mode with proper AccT (MoeAccT<Q>: double for FP64, float for FP32/FP16/BF16).
template <typename Q>
SD_KERNEL __launch_bounds__(128, 4) void qsaChunkScoreScalarKernel(
    const Q* __restrict__ qTyped,
    const float* __restrict__ kPooled,
    MoeIndexArg posOffArg,
    uint32_t* __restrict__ ordScratch,
    LongType B, LongType Tq, LongType qStart, LongType qChunk,
    LongType Hidx, LongType Didx, LongType nBlocks, LongType ordStride,
    int topKBlocks, int C, double scale, bool useSmemQ) {
    using AccT = MoeAccT<Q>;
    const AccT zeroAcc = static_cast<AccT>(0);
    const AccT scaleAcc = static_cast<AccT>(scale);

    const LongType bql = static_cast<LongType>(blockIdx.x);
    if (bql >= B * qChunk || topKBlocks <= 0) return;
    const LongType bi = bql / qChunk;
    const LongType ql = bql % qChunk;
    const LongType q = qStart + ql;
    const LongType bq = bi * Tq + q;

    const LongType posOff = posOffArg.load(bi);
    const LongType qPos = posOff + q;
    const LongType rawVis = (qPos >= 0) ? ((qPos + 1LL) / static_cast<LongType>(C)) : 0LL;
    const LongType nVis = (rawVis < nBlocks) ? rawVis : nBlocks;
    const LongType kEff = (nBlocks < static_cast<LongType>(topKBlocks))
        ? nBlocks
        : static_cast<LongType>(topKBlocks);
    if (nVis <= kEff) return;

    extern __shared__ unsigned char sQsaQRaw[];
    AccT* sQsaQ = reinterpret_cast<AccT*>(sQsaQRaw);
    const int tid = static_cast<int>(threadIdx.x);
    const int warpId = tid >> 5;
    const int lane = tid & 31;
    uint32_t* ordRow = ordScratch + bql * ordStride;
    const float* kPoolBatch = kPooled + (bi * nBlocks) * Didx;

    if (Hidx == 4 && Didx == 128) {
        const LongType qBase = bq * 512LL + static_cast<LongType>(lane) * 4LL;
        AccT q0[4], q1[4], q2[4], q3[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            q0[j] = static_cast<AccT>(qTyped[qBase + 0 + j]);
            q1[j] = static_cast<AccT>(qTyped[qBase + 128 + j]);
            q2[j] = static_cast<AccT>(qTyped[qBase + 256 + j]);
            q3[j] = static_cast<AccT>(qTyped[qBase + 384 + j]);
        }
        const float4* kPool4 = reinterpret_cast<const float4*>(kPoolBatch);
        for (LongType blk = warpId; blk < nVis; blk += 4) {
            const float4 kv = __ldg(kPool4 + blk * 32LL + lane);
            const AccT kx = static_cast<AccT>(kv.x);
            const AccT ky = static_cast<AccT>(kv.y);
            const AccT kz = static_cast<AccT>(kv.z);
            const AccT kw = static_cast<AccT>(kv.w);
            AccT d0 = q0[0] * kx + q0[1] * ky + q0[2] * kz + q0[3] * kw;
            AccT d1 = q1[0] * kx + q1[1] * ky + q1[2] * kz + q1[3] * kw;
            AccT d2 = q2[0] * kx + q2[1] * ky + q2[2] * kz + q2[3] * kw;
            AccT d3 = q3[0] * kx + q3[1] * ky + q3[2] * kz + q3[3] * kw;
            d0 = sd::device::warpReduceSum<AccT>(d0);
            d1 = sd::device::warpReduceSum<AccT>(d1);
            d2 = sd::device::warpReduceSum<AccT>(d2);
            d3 = sd::device::warpReduceSum<AccT>(d3);
            if (lane == 0) {
                const AccT s = ((sd::math::sd_max<AccT>(zeroAcc, d0) + sd::math::sd_max<AccT>(zeroAcc, d1))
                              + (sd::math::sd_max<AccT>(zeroAcc, d2) + sd::math::sd_max<AccT>(zeroAcc, d3))) * scaleAcc;
                const uint32_t o = dsaFloatToOrdered(static_cast<float>(s));
                ordRow[blk] = o ? o : 1u;
            }
        }
        return;
    }

    const LongType qLen = Hidx * Didx;
    const LongType qGlobalBase = bq * qLen;
    if (useSmemQ) {
        for (LongType i = tid; i < qLen; i += 128) {
            sQsaQ[i] = static_cast<AccT>(qTyped[qGlobalBase + i]);
        }
        __syncthreads();
    }
    for (LongType blk = warpId; blk < nVis; blk += 4) {
        const float* kPtr = kPoolBatch + blk * Didx;
        AccT s = zeroAcc;
        for (LongType h = 0; h < Hidx; ++h) {
            AccT dot = zeroAcc;
            if (useSmemQ) {
                const AccT* qh = sQsaQ + h * Didx;
                for (LongType d = lane; d < Didx; d += 32) {
                    dot += qh[d] * static_cast<AccT>(__ldg(kPtr + d));
                }
            } else {
                const LongType qOff = qGlobalBase + h * Didx;
                for (LongType d = lane; d < Didx; d += 32) {
                    dot += static_cast<AccT>(qTyped[qOff + d]) * static_cast<AccT>(__ldg(kPtr + d));
                }
            }
            dot = sd::device::warpReduceSum<AccT>(dot);
            if (lane == 0 && dot > zeroAcc) s += dot;
        }
        if (lane == 0) {
            const uint32_t o = dsaFloatToOrdered(static_cast<float>(s * scaleAcc));
            ordRow[blk] = o ? o : 1u;
        }
    }
}

// Adapted from mavizao/napkin selecao_QSA_ladrilhos.h: 1-thread-per-block, 8-row L2-banded QSA
// prefill scorer (verified 5.92x speedup vs 1-CTA-per-query scalar baseline on AMD RDNA 3 gfx1103).
// - Grid: (ctasPerBand, ceil(qChunk / kRows), B * nBands), 256 threads/CTA = 256 blocks/CTA.
// - Each thread owns 1 compressed key block (blk), streams kPooled[blk] ONCE in float4 chunks
//   across all 8 query rows x 4 heads (32 FMAs per float4 load), while the 8 query rows are
//   wave-uniform and routed via SD_SCALAR_CONST_PTR (AMD scalar K$ / NVIDIA L1 broadcast).
// - ZERO shared memory (LDS), ZERO CTA barriers, ZERO warp-reduce shuffles!
template <typename Q, int kRows = 8>
SD_KERNEL __launch_bounds__(256, 2) void qsaChunkScoreBandedKernel(
    const Q* __restrict__ qTyped,
    const float* __restrict__ kPooled,
    MoeIndexArg posOffArg,
    uint32_t* __restrict__ ordScratch,
    LongType B, LongType Tq, LongType qStart, LongType qChunk,
    LongType nBlocks, LongType ordStride,
    int topKBlocks, int C, double scale,
    LongType nBands) {
    using AccT = MoeAccT<Q>;
    constexpr LongType kBandBlocks = 2048LL;

    const LongType bz = static_cast<LongType>(blockIdx.z);
    const LongType bi = bz / nBands;
    const LongType bandIdx = bz % nBands;
    if (bi >= B || topKBlocks <= 0) return;

    const LongType qlBase = static_cast<LongType>(blockIdx.y) * kRows;
    if (qlBase >= qChunk) return;
    const int nRows = static_cast<int>(min(static_cast<LongType>(kRows), qChunk - qlBase));

    const LongType posOff = posOffArg.load(bi);
    const LongType kEff = (nBlocks < static_cast<LongType>(topKBlocks))
        ? nBlocks
        : static_cast<LongType>(topKBlocks);
    const LongType lastQPos = posOff + qStart + qlBase + (nRows - 1);
    const LongType maxRawVis = (lastQPos >= 0) ? ((lastQPos + 1LL) / static_cast<LongType>(C)) : 0LL;
    const LongType maxNVis = (maxRawVis < nBlocks) ? maxRawVis : nBlocks;
    if (maxNVis <= kEff) return;

    const LongType blk = bandIdx * kBandBlocks + static_cast<LongType>(blockIdx.x) * 256LL + threadIdx.x;
    if (blk >= maxNVis) return;

    auto qScalar = sd::gpu::asScalarPtr(qTyped + (bi * Tq + qStart + qlBase) * 512LL);
    const float4* kPtr4 = reinterpret_cast<const float4*>(kPooled + (bi * nBlocks + blk) * 128LL);

    AccT dot0[kRows], dot1[kRows], dot2[kRows], dot3[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        dot0[r] = static_cast<AccT>(0);
        dot1[r] = static_cast<AccT>(0);
        dot2[r] = static_cast<AccT>(0);
        dot3[r] = static_cast<AccT>(0);
    }

    for (int d4 = 0; d4 < 32; ++d4) {
        const float4 kv = __ldg(kPtr4 + d4);
        const AccT kx = static_cast<AccT>(kv.x);
        const AccT ky = static_cast<AccT>(kv.y);
        const AccT kz = static_cast<AccT>(kv.z);
        const AccT kw = static_cast<AccT>(kv.w);
        const int d = d4 * 4;
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            if (r < nRows) {
                const int rOff = r * 512 + d;
                dot0[r] += static_cast<AccT>(qScalar[rOff + 0]) * kx
                         + static_cast<AccT>(qScalar[rOff + 1]) * ky
                         + static_cast<AccT>(qScalar[rOff + 2]) * kz
                         + static_cast<AccT>(qScalar[rOff + 3]) * kw;
                dot1[r] += static_cast<AccT>(qScalar[rOff + 128]) * kx
                         + static_cast<AccT>(qScalar[rOff + 129]) * ky
                         + static_cast<AccT>(qScalar[rOff + 130]) * kz
                         + static_cast<AccT>(qScalar[rOff + 131]) * kw;
                dot2[r] += static_cast<AccT>(qScalar[rOff + 256]) * kx
                         + static_cast<AccT>(qScalar[rOff + 257]) * ky
                         + static_cast<AccT>(qScalar[rOff + 258]) * kz
                         + static_cast<AccT>(qScalar[rOff + 259]) * kw;
                dot3[r] += static_cast<AccT>(qScalar[rOff + 384]) * kx
                         + static_cast<AccT>(qScalar[rOff + 385]) * ky
                         + static_cast<AccT>(qScalar[rOff + 386]) * kz
                         + static_cast<AccT>(qScalar[rOff + 387]) * kw;
            }
        }
    }

    const AccT zeroAcc = static_cast<AccT>(0);
    const AccT scaleAcc = static_cast<AccT>(scale);
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        if (r < nRows) {
            const LongType qPos = posOff + qStart + qlBase + r;
            const LongType rv = (qPos >= 0) ? ((qPos + 1LL) / static_cast<LongType>(C)) : 0LL;
            const LongType nv = (rv < nBlocks) ? rv : nBlocks;
            if (nv > kEff && blk < nv) {
                const AccT s = ((sd::math::sd_max<AccT>(zeroAcc, dot0[r]) + sd::math::sd_max<AccT>(zeroAcc, dot1[r]))
                              + (sd::math::sd_max<AccT>(zeroAcc, dot2[r]) + sd::math::sd_max<AccT>(zeroAcc, dot3[r]))) * scaleAcc;
                const uint32_t o = dsaFloatToOrdered(static_cast<float>(s));
                const LongType bql = bi * qChunk + qlBase + r;
                ordScratch[bql * ordStride + blk] = o ? o : 1u;
            }
        }
    }
}

template <typename Q>
static void launchQsaChunkScoreScalar_(
    cudaStream_t stream,
    const void* qBuf,
    const float* kPooled,
    MoeIndexArg posOffArg,
    uint32_t* ordScratch,
    LongType B, LongType Tq, LongType qStart, LongType qChunk,
    LongType Hidx, LongType Didx, LongType nBlocks, LongType ordStride,
    int topKBlocks, int C, double scale) {
    static const bool disableBanded = [] {
        const char* e = std::getenv("ND4J_QSA_DISABLE_BANDED16");
        return e != nullptr && e[0] == '1';
    }();
    if (!disableBanded && Hidx == 4 && Didx == 128 && qChunk >= 8 && nBlocks >= 64 && topKBlocks > 0) {
        constexpr int kRows = 8;
        constexpr LongType kBandBlocks = 2048LL;
        const LongType nBands = (nBlocks + kBandBlocks - 1LL) / kBandBlocks;
        const LongType ctasPerBand = (std::min<LongType>(nBlocks, kBandBlocks) + 255LL) / 256LL;
        const dim3 grid(
            static_cast<unsigned int>(ctasPerBand),
            static_cast<unsigned int>((qChunk + kRows - 1) / kRows),
            static_cast<unsigned int>(B * nBands));
        qsaChunkScoreBandedKernel<Q, kRows><<<grid, 256, 0, stream>>>(
            static_cast<const Q*>(qBuf),
            kPooled,
            posOffArg,
            ordScratch,
            B, Tq, qStart, qChunk,
            nBlocks, ordStride,
            topKBlocks, C, scale, nBands);
        return;
    }
    using AccT = MoeAccT<Q>;
    const size_t qSmemBytes = static_cast<size_t>(Hidx * Didx) * sizeof(AccT);
    const bool useSmemQ = (Hidx != 4 || Didx != 128) && (qSmemBytes <= 32768u);
    const size_t smem = useSmemQ ? qSmemBytes : 0u;
    qsaChunkScoreScalarKernel<Q><<<static_cast<unsigned int>(B * qChunk), 128, smem, stream>>>(
        static_cast<const Q*>(qBuf),
        kPooled,
        posOffArg,
        ordScratch,
        B, Tq, qStart, qChunk,
        Hidx, Didx, nBlocks, ordStride,
        topKBlocks, C, scale, useSmemQ);
}

// Round 185: 4-pass 256-thread radix TopK + single-pass strictly-ascending INT32 block-index emitter.
// Emits outRow[0] = -2 (dense causal sentinel) when nVis <= kEff or topKBlocks <= 0.
// Otherwise emits exact kEff selected block indices in strictly ascending order, deterministic on ties.
SD_KERNEL __launch_bounds__(256, 2) void qsaTopkCompactEmitKernel(
    MoeIndexArg posOffArg,
    const uint32_t* __restrict__ ordScratch,
    int32_t* __restrict__ compactOut,
    LongType B, LongType Tq, LongType qStart, LongType qChunk,
    LongType nBlocks, LongType ordStride,
    int topKBlocks, LongType compactTopK, int C) {
    const LongType bql = static_cast<LongType>(blockIdx.x);
    if (bql >= B * qChunk) return;
    const LongType bi = bql / qChunk;
    const LongType ql = bql % qChunk;
    const LongType q = qStart + ql;
    const LongType bq = bi * Tq + q;
    const int tid = static_cast<int>(threadIdx.x);
    const int warpId = tid >> 5;
    const int lane = tid & 31;

    int32_t* outRow = compactOut + bq * compactTopK;
    if (topKBlocks <= 0) {
        if (tid == 0 && compactTopK > 0) outRow[0] = -2;
        for (LongType j = 1 + tid; j < compactTopK; j += 256) outRow[j] = -1;
        return;
    }

    const LongType posOff = posOffArg.load(bi);
    const LongType qPos = posOff + q;
    const LongType rawVis = (qPos >= 0) ? ((qPos + 1LL) / static_cast<LongType>(C)) : 0LL;
    const LongType nVis = (rawVis < nBlocks) ? rawVis : nBlocks;
    const LongType kEff = (nBlocks < static_cast<LongType>(topKBlocks))
        ? nBlocks
        : static_cast<LongType>(topKBlocks);
    if (nVis <= kEff) {
        if (tid == 0 && compactTopK > 0) outRow[0] = -2;
        for (LongType j = 1 + tid; j < compactTopK; j += 256) outRow[j] = -1;
        return;
    }

    const uint32_t* ordRow = ordScratch + bql * ordStride;
    __shared__ uint32_t sHist[4][256];
    __shared__ uint32_t sPrefix;
    __shared__ int32_t sRemK;
    __shared__ int32_t sWarpTotals[8];
    __shared__ int32_t sEqUsed;
    __shared__ int32_t sOutUsed;
    __shared__ int32_t sEqQuota;

    if (tid == 0) {
        sPrefix = 0u;
        sRemK = static_cast<int32_t>(kEff);
    }
    __syncthreads();

    uint32_t prefixMask = 0u;
    const int bank = tid & 3;
    const LongType nVis4 = nVis >> 2;
    const uint4* ord4 = reinterpret_cast<const uint4*>(ordRow);

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        sHist[0][tid] = 0u;
        sHist[1][tid] = 0u;
        sHist[2][tid] = 0u;
        sHist[3][tid] = 0u;
        __syncthreads();

        const uint32_t curPrefix = sPrefix;
        for (LongType i4 = tid; i4 < nVis4; i4 += 256) {
            const uint4 v = __ldg(ord4 + i4);
            if ((v.x & prefixMask) == curPrefix) atomicAdd(&sHist[bank][(v.x >> shift) & 0xFFu], 1u);
            if ((v.y & prefixMask) == curPrefix) atomicAdd(&sHist[bank][(v.y >> shift) & 0xFFu], 1u);
            if ((v.z & prefixMask) == curPrefix) atomicAdd(&sHist[bank][(v.z >> shift) & 0xFFu], 1u);
            if ((v.w & prefixMask) == curPrefix) atomicAdd(&sHist[bank][(v.w >> shift) & 0xFFu], 1u);
        }
        for (LongType idx = (nVis4 << 2) + tid; idx < nVis; idx += 256) {
            const uint32_t v = __ldg(ordRow + idx);
            if ((v & prefixMask) == curPrefix) {
                atomicAdd(&sHist[bank][(v >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        sHist[0][tid] = (sHist[0][tid] + sHist[1][tid]) + (sHist[2][tid] + sHist[3][tid]);
        __syncthreads();

        if (tid == 0) {
            int32_t running = 0;
            const int32_t rem = sRemK;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const int32_t c = static_cast<int32_t>(sHist[0][b]);
                if (running + c >= rem) {
                    chosen = static_cast<uint32_t>(b);
                    sRemK = rem - running;
                    break;
                }
                running += c;
            }
            sPrefix = curPrefix | (chosen << shift);
        }
        __syncthreads();
        prefixMask |= (0xFFu << shift);
    }

    const uint32_t kthOrd = sPrefix;

    // Count strictly-greater elements so exact tie-breaking emits exactly kEff blocks in ascending order.
    int32_t localGt = 0;
    for (LongType i4 = tid; i4 < nVis4; i4 += 256) {
        const uint4 v = __ldg(ord4 + i4);
        localGt += (v.x > kthOrd) + (v.y > kthOrd) + (v.z > kthOrd) + (v.w > kthOrd);
    }
    for (LongType idx = (nVis4 << 2) + tid; idx < nVis; idx += 256) {
        localGt += (__ldg(ordRow + idx) > kthOrd);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        localGt += __shfl_xor_sync(0xffffffffu, localGt, off);
    }
    if (lane == 0) sWarpTotals[warpId] = localGt;
    __syncthreads();
    if (tid == 0) {
        int32_t totGt = 0;
        for (int w = 0; w < 8; ++w) totGt += sWarpTotals[w];
        int32_t eqQ = static_cast<int32_t>(kEff) - totGt;
        sEqQuota = (eqQ > 0) ? eqQ : 0;
        sEqUsed = 0;
        sOutUsed = 0;
    }
    __syncthreads();

    const int32_t eqQuota = sEqQuota;
    const int32_t maxEmit = static_cast<int32_t>(kEff < compactTopK ? kEff : compactTopK);

    // Single ascending scan in 256-block stripes -> strictly ascending block indices, zero sorting!
    for (LongType base = 0; base < nVis; base += 256) {
        if (sOutUsed >= maxEmit) break;
        const LongType blk = base + tid;
        const uint32_t v = (blk < nVis) ? __ldg(ordRow + blk) : 0u;
        const bool isGt = (blk < nVis) && (v > kthOrd);
        const bool isEq = (blk < nVis) && (v == kthOrd);

        // 1. Warp + block exclusive prefix sum of isEq to honor eqQuota deterministically
        const uint32_t eqBallot = __ballot_sync(0xffffffffu, isEq);
        const int32_t eqLaneRank = __popc(eqBallot & ((1u << lane) - 1u));
        const int32_t eqWarpTot = __popc(eqBallot);
        if (lane == 0) sWarpTotals[warpId] = eqWarpTot;
        __syncthreads();
        int32_t eqWarpOff = 0;
        for (int w = 0; w < warpId; ++w) eqWarpOff += sWarpTotals[w];
        const int32_t eqRank = sEqUsed + eqWarpOff + eqLaneRank;
        const bool keep = isGt || (isEq && eqRank < eqQuota);
        const int32_t stripeEqTot = eqWarpOff + eqWarpTot;  // valid for warpId==7
        __syncthreads();
        if (warpId == 7 && lane == 0) sEqUsed += stripeEqTot;

        // 2. Warp + block exclusive prefix sum of keep to write compact ascending output
        const uint32_t keepBallot = __ballot_sync(0xffffffffu, keep);
        const int32_t keepLaneRank = __popc(keepBallot & ((1u << lane) - 1u));
        const int32_t keepWarpTot = __popc(keepBallot);
        if (lane == 0) sWarpTotals[warpId] = keepWarpTot;
        __syncthreads();
        int32_t keepWarpOff = 0;
        for (int w = 0; w < warpId; ++w) keepWarpOff += sWarpTotals[w];
        const int32_t outPos = sOutUsed + keepWarpOff + keepLaneRank;
        if (keep && outPos < maxEmit) {
            outRow[outPos] = static_cast<int32_t>(blk);
        }
        const int32_t stripeKeepTot = keepWarpOff + keepWarpTot;
        __syncthreads();
        if (warpId == 7 && lane == 0) sOutUsed += stripeKeepTot;
        __syncthreads();
    }

    const int32_t finalOut = sOutUsed;
    for (LongType j = static_cast<LongType>(finalOut) + tid; j < compactTopK; j += 256) {
        outRow[j] = -1;
    }
}

// ── Phase 3: Fused GDP Prepare Inputs + Gated RMSNorm (norm_before_gate=false) ──

template <typename ConvT>
SD_KERNEL __launch_bounds__(128, 4) void gdpPrepareInputsVecWarpKernel(
    const ConvT* __restrict__ convBuf,
    const void* __restrict__ betaBuf, int betaTypeCode,
    const void* __restrict__ alphaBuf, int alphaTypeCode,
    const void* __restrict__ dtBuf, int dtTypeCode,
    const void* __restrict__ aBuf, int aTypeCode,
    float* __restrict__ qOut,
    float* __restrict__ kOut,
    float* __restrict__ vOut,
    float* __restrict__ bOut,
    float* __restrict__ gOut,
    LongType B, LongType L, int H, int Dk, int Dv, int r,
    float l2Eps, float ssmDecayMin) {
    const LongType warpIdGlobal = (static_cast<LongType>(blockIdx.x) * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const LongType totalBLH = B * L * H;
    if (warpIdGlobal >= totalBLH) return;

    LongType b, l, h;
    if (totalBLH <= 0x7FFFFFFFLL) {
        const uint32_t w32 = static_cast<uint32_t>(warpIdGlobal);
        const uint32_t LH32 = static_cast<uint32_t>(L) * static_cast<uint32_t>(H);
        const uint32_t H32 = static_cast<uint32_t>(H);
        b = static_cast<LongType>(w32 / LH32);
        const uint32_t rem = w32 - static_cast<uint32_t>(b) * LH32;
        l = static_cast<LongType>(rem / H32);
        h = static_cast<LongType>(rem - static_cast<uint32_t>(l) * H32);
    } else {
        b = warpIdGlobal / (L * H);
        const LongType rem = warpIdGlobal % (L * H);
        l = rem / H;
        h = rem % H;
    }

    const LongType qDim = static_cast<LongType>(H) * Dk;
    const LongType kDim = static_cast<LongType>(r) * H * Dk;
    const LongType C = qDim + kDim + static_cast<LongType>(r) * H * Dv;
    const LongType LR = L * r;
    const LongType convBase = (b * L + l) * C;

    auto load4Conv = [](const ConvT* ptr, float out[4]) {
        if constexpr (std::is_same<ConvT, float>::value) {
            if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
                const float4 fv = __ldg(reinterpret_cast<const float4*>(ptr));
                out[0] = fv.x; out[1] = fv.y; out[2] = fv.z; out[3] = fv.w;
                return;
            }
        } else {
            if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
                const uint2 raw = __ldg(reinterpret_cast<const uint2*>(ptr));
                moeUnpackVec64ToFloat4<ConvT>(raw, out);
                return;
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = moeLoadDenseW<ConvT>(ptr + j);
    };

    // 1. Q: single-pass register-cached L2-norm * (1 / sqrt(Dk)) into step (r - 1), zero steps 0..r-2
    const ConvT* qSrc = convBuf + convBase + h * Dk;
    if (Dk == 128) {
        float qv[4];
        load4Conv(qSrc + lane * 4, qv);
        float qSumSq = fmaf(qv[3], qv[3], fmaf(qv[2], qv[2], fmaf(qv[1], qv[1], qv[0] * qv[0])));
        qSumSq = moeWarpAllReduceSum(qSumSq);
        const float qInv = rsqrtf(qSumSq + l2Eps) * rsqrtf(128.0f);
        const float4 qScaled = make_float4(qv[0] * qInv, qv[1] * qInv, qv[2] * qInv, qv[3] * qInv);
        const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int s = 0; s < r; ++s) {
            const LongType t = l * r + s;
            float4* qDst4 = reinterpret_cast<float4*>(qOut + ((b * LR + t) * H + h) * 128);
            qDst4[lane] = (s == r - 1) ? qScaled : zero4;
        }
    } else {
        float qReg[8];
        float qSumSq = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int d = lane + c * 32;
            if (d < Dk) {
                const float qv = moeLoadDenseW<ConvT>(qSrc + d);
                qReg[c] = qv;
                qSumSq = fmaf(qv, qv, qSumSq);
            }
        }
        qSumSq = moeWarpAllReduceSum(qSumSq);
        const float qInv = rsqrtf(qSumSq + l2Eps) * rsqrtf(static_cast<float>(Dk));
        for (int s = 0; s < r; ++s) {
            const LongType t = l * r + s;
            float* qDst = qOut + ((b * LR + t) * H + h) * Dk;
            if (s == r - 1) {
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int d = lane + c * 32;
                    if (d < Dk) qDst[d] = qReg[c] * qInv;
                }
            } else {
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int d = lane + c * 32;
                    if (d < Dk) qDst[d] = 0.0f;
                }
            }
        }
    }

    // 2. Compute g0 once on lane 0
    float g0 = 0.0f;
    if (lane == 0) {
        const float aVal = moeLoadFloat(alphaBuf, alphaTypeCode, (b * L + l) * H + h)
                         + moeLoadFloat(dtBuf, dtTypeCode, h);
        const float sp = (aVal > 20.0f) ? aVal : log1pf(expf(aVal));
        g0 = sp * moeLoadFloat(aBuf, aTypeCode, h);
        if (ssmDecayMin < 0.0f) {
            g0 = fminf(0.0f, fmaxf(ssmDecayMin, g0));
        }
    }

    // 3. Per-step K (single-pass L2-norm), V (vectorized copy), beta (sigmoid), g (step 0 only)
    for (int s = 0; s < r; ++s) {
        const LongType t = l * r + s;
        const ConvT* kSrc = convBuf + convBase + qDim + (static_cast<LongType>(s) * H + h) * Dk;
        float* kDst = kOut + ((b * LR + t) * H + h) * Dk;
        if (Dk == 128) {
            float kv[4];
            load4Conv(kSrc + lane * 4, kv);
            float kSumSq = fmaf(kv[3], kv[3], fmaf(kv[2], kv[2], fmaf(kv[1], kv[1], kv[0] * kv[0])));
            kSumSq = moeWarpAllReduceSum(kSumSq);
            const float kInv = rsqrtf(kSumSq + l2Eps);
            reinterpret_cast<float4*>(kDst)[lane] = make_float4(kv[0] * kInv, kv[1] * kInv, kv[2] * kInv, kv[3] * kInv);
        } else {
            float kReg[8];
            float kSumSq = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int d = lane + c * 32;
                if (d < Dk) {
                    const float kv = moeLoadDenseW<ConvT>(kSrc + d);
                    kReg[c] = kv;
                    kSumSq = fmaf(kv, kv, kSumSq);
                }
            }
            kSumSq = moeWarpAllReduceSum(kSumSq);
            const float kInv = rsqrtf(kSumSq + l2Eps);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int d = lane + c * 32;
                if (d < Dk) kDst[d] = kReg[c] * kInv;
            }
        }

        const ConvT* vSrc = convBuf + convBase + qDim + kDim + (static_cast<LongType>(s) * H + h) * Dv;
        float* vDst = vOut + ((b * LR + t) * H + h) * Dv;
        if (Dv == 128) {
            float vv[4];
            load4Conv(vSrc + lane * 4, vv);
            reinterpret_cast<float4*>(vDst)[lane] = make_float4(vv[0], vv[1], vv[2], vv[3]);
        } else {
            for (int d = lane; d < Dv; d += 32) {
                vDst[d] = moeLoadDenseW<ConvT>(vSrc + d);
            }
        }

        if (lane == 0) {
            const float bv = moeLoadFloat(betaBuf, betaTypeCode,
                (b * L + l) * (static_cast<LongType>(r) * H) + static_cast<LongType>(s) * H + h);
            bOut[(b * LR + t) * H + h] = 1.0f / (1.0f + expf(-bv));
            gOut[(b * LR + t) * H + h] = (s == 0) ? g0 : 0.0f;
        }
    }
}

SD_KERNEL __launch_bounds__(128, 4) void gdpPrepareInputsWarpKernel(
    const void* __restrict__ convBuf, int convTypeCode,
    const void* __restrict__ betaBuf, int betaTypeCode,
    const void* __restrict__ alphaBuf, int alphaTypeCode,
    const void* __restrict__ dtBuf, int dtTypeCode,
    const void* __restrict__ aBuf, int aTypeCode,
    float* __restrict__ qOut,
    float* __restrict__ kOut,
    float* __restrict__ vOut,
    float* __restrict__ bOut,
    float* __restrict__ gOut,
    LongType B, LongType L, int H, int Dk, int Dv, int r,
    float l2Eps, float ssmDecayMin) {
    const LongType warpIdGlobal = (static_cast<LongType>(blockIdx.x) * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const LongType totalBLH = B * L * H;
    if (warpIdGlobal >= totalBLH) return;

    const LongType b = warpIdGlobal / (L * H);
    const LongType rem = warpIdGlobal % (L * H);
    const LongType l = rem / H;
    const LongType h = rem % H;
    const LongType qDim = static_cast<LongType>(H) * Dk;
    const LongType kDim = static_cast<LongType>(r) * H * Dk;
    const LongType C = qDim + kDim + static_cast<LongType>(r) * H * Dv;
    const LongType LR = L * r;
    const LongType convBase = (b * L + l) * C;

    // 1. Q: L2-norm * (1 / sqrt(Dk)) into step (r - 1), zero steps 0..r-2
    // Upstream llama.cpp ggml_gated_delta_net multiplies output by 1/sqrt(Dk); DL4J gatedDeltaRule
    // expects that factor folded into Q (matching LLaMAArchitecture Qwen3.5/Qwen4 GDN).
    const LongType qSrcBase = convBase + h * Dk;
    float qSumSq = 0.0f;
    for (int d = lane; d < Dk; d += 32) {
        const float qv = moeLoadFloat(convBuf, convTypeCode, qSrcBase + d);
        qSumSq = fmaf(qv, qv, qSumSq);
    }
    qSumSq = moeWarpAllReduceSum(qSumSq);
    const float qInv = rsqrtf(qSumSq + l2Eps) * rsqrtf(static_cast<float>(Dk));
    for (int s = 0; s < r; ++s) {
        const LongType t = l * r + s;
        float* qDst = qOut + ((b * LR + t) * H + h) * Dk;
        if (s == r - 1) {
            for (int d = lane; d < Dk; d += 32) {
                qDst[d] = moeLoadFloat(convBuf, convTypeCode, qSrcBase + d) * qInv;
            }
        } else {
            for (int d = lane; d < Dk; d += 32) {
                qDst[d] = 0.0f;
            }
        }
    }

    // 2. Compute g0 once on lane 0
    float g0 = 0.0f;
    if (lane == 0) {
        const float aVal = moeLoadFloat(alphaBuf, alphaTypeCode, (b * L + l) * H + h)
                         + moeLoadFloat(dtBuf, dtTypeCode, h);
        const float sp = (aVal > 20.0f) ? aVal : log1pf(expf(aVal));
        g0 = sp * moeLoadFloat(aBuf, aTypeCode, h);
        if (ssmDecayMin < 0.0f) {
            g0 = fminf(0.0f, fmaxf(ssmDecayMin, g0));
        }
    }

    // 3. Per-step K (L2-norm), V (copy), beta (sigmoid), g (step 0 only)
    for (int s = 0; s < r; ++s) {
        const LongType t = l * r + s;
        const LongType kSrcBase = convBase + qDim + (static_cast<LongType>(s) * H + h) * Dk;
        float kSumSq = 0.0f;
        for (int d = lane; d < Dk; d += 32) {
            const float kv = moeLoadFloat(convBuf, convTypeCode, kSrcBase + d);
            kSumSq = fmaf(kv, kv, kSumSq);
        }
        kSumSq = moeWarpAllReduceSum(kSumSq);
        const float kInv = rsqrtf(kSumSq + l2Eps);
        float* kDst = kOut + ((b * LR + t) * H + h) * Dk;
        for (int d = lane; d < Dk; d += 32) {
            kDst[d] = moeLoadFloat(convBuf, convTypeCode, kSrcBase + d) * kInv;
        }

        const LongType vSrcBase = convBase + qDim + kDim + (static_cast<LongType>(s) * H + h) * Dv;
        float* vDst = vOut + ((b * LR + t) * H + h) * Dv;
        for (int d = lane; d < Dv; d += 32) {
            vDst[d] = moeLoadFloat(convBuf, convTypeCode, vSrcBase + d);
        }

        if (lane == 0) {
            const float bv = moeLoadFloat(betaBuf, betaTypeCode,
                (b * L + l) * (static_cast<LongType>(r) * H) + static_cast<LongType>(s) * H + h);
            bOut[(b * LR + t) * H + h] = 1.0f / (1.0f + expf(-bv));
            gOut[(b * LR + t) * H + h] = (s == 0) ? g0 : 0.0f;
        }
    }
}

template <bool kEmitAmax>
SD_KERNEL __launch_bounds__(128, 4) void gdpGatedRmsNormWarpKernel(
    const void* __restrict__ gdrBuf, int gdrTypeCode,
    const void* __restrict__ gateBuf, int gateTypeCode,
    const void* __restrict__ normBuf, int normTypeCode,
    void* __restrict__ outBuf, int outTypeCode,
    LongType B, LongType L, LongType H, LongType Dv, int r,
    float eps, uint32_t* __restrict__ amaxOut) {
    const LongType warpIdGlobal = (static_cast<LongType>(blockIdx.x) * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int warpId = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const LongType totalBLH = B * L * H;

    float localMax = 0.0f;
    if (warpIdGlobal < totalBLH) {
        const LongType b = warpIdGlobal / (L * H);
        const LongType rem = warpIdGlobal % (L * H);
        const LongType l = rem / H;
        const LongType h = rem % H;
        const LongType LR = L * r;
        const LongType HDv = H * Dv;
        const LongType t = l * r + (r - 1);
        const LongType gdrBase = ((b * LR + t) * H + h) * Dv;
        const LongType flatBase = (b * L + l) * HDv + h * Dv;

        if (Dv <= 128) {
            // Single-pass register-cached path for standard Dv <= 128 (4 regs/lane, STACK:0!)
            float uReg[4];
            float sumSq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const LongType d = lane + static_cast<LongType>(i) * 32;
                if (d < Dv) {
                    const float x = moeLoadFloat(gdrBuf, gdrTypeCode, gdrBase + d);
                    const float g = moeLoadFloat(gateBuf, gateTypeCode, flatBase + d);
                    const float uv = x * (g / (1.0f + expf(-g)));
                    uReg[i] = uv;
                    sumSq = fmaf(uv, uv, sumSq);
                } else {
                    uReg[i] = 0.0f;
                }
            }
            sumSq = moeWarpAllReduceSum(sumSq);
            const float invRms = rsqrtf(sumSq / static_cast<float>(Dv) + eps);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const LongType d = lane + static_cast<LongType>(i) * 32;
                if (d < Dv) {
                    const float w = moeLoadFloat(normBuf, normTypeCode, h * Dv + d);
                    const float y = uReg[i] * invRms * w;
                    moeStoreFloat(outBuf, outTypeCode, flatBase + d, y);
                    if constexpr (kEmitAmax) localMax = fmaxf(localMax, fabsf(y));
                }
            }
        } else {
            // Two-pass fallback for Dv > 128
            float sumSq = 0.0f;
            for (LongType d = lane; d < Dv; d += 32) {
                const float x = moeLoadFloat(gdrBuf, gdrTypeCode, gdrBase + d);
                const float g = moeLoadFloat(gateBuf, gateTypeCode, flatBase + d);
                const float uv = x * (g / (1.0f + expf(-g)));
                sumSq = fmaf(uv, uv, sumSq);
            }
            sumSq = moeWarpAllReduceSum(sumSq);
            const float invRms = rsqrtf(sumSq / static_cast<float>(Dv) + eps);
            for (LongType d = lane; d < Dv; d += 32) {
                const float x = moeLoadFloat(gdrBuf, gdrTypeCode, gdrBase + d);
                const float g = moeLoadFloat(gateBuf, gateTypeCode, flatBase + d);
                const float w = moeLoadFloat(normBuf, normTypeCode, h * Dv + d);
                const float y = (x * (g / (1.0f + expf(-g)))) * invRms * w;
                moeStoreFloat(outBuf, outTypeCode, flatBase + d, y);
                if constexpr (kEmitAmax) localMax = fmaxf(localMax, fabsf(y));
            }
        }
    }

    if constexpr (kEmitAmax) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            localMax = fmaxf(localMax, __shfl_down_sync(0xffffffffu, localMax, offset));
        }
        __shared__ float sWarpMax[4];
        if (lane == 0) sWarpMax[warpId] = localMax;
        __syncthreads();
        if (threadIdx.x == 0) {
            float bMax = fmaxf(fmaxf(sWarpMax[0], sWarpMax[1]), fmaxf(sWarpMax[2], sWarpMax[3]));
            if (bMax > 0.0f) atomicMax(amaxOut, __float_as_uint(bMax));
        }
    }
}

}  // namespace

void clampedSquaredRelu(LaunchContext* context, NDArray* input, NDArray* output, float clampScale) {
    const LongType n = input->lengthOf();
    if (n <= 0) return;
    NDArray::prepareSpecialUse({output}, {input});

    auto* streamPtr = context->getCudaStream();
    cudaStream_t stream = *streamPtr;
    const int inTypeCode = moeFloatTypeCode(input->dataType());
    const int outTypeCode = moeFloatTypeCode(output->dataType());
    const unsigned int blocks = static_cast<unsigned int>(std::min<LongType>((n + 255) / 256, 4096));

    uint32_t* amaxOut = nullptr;
    if ((outTypeCode == 1 || outTypeCode == 2) && modelOptArmPrecomputedAmax(context, output)) {
        amaxOut = modelOptClaimPrecomputedAmaxWriter(output, static_cast<void*>(streamPtr));
    }

    if (amaxOut != nullptr) {
        clampedSquaredReluContigKernel<true><<<blocks, 256, 0, stream>>>(
            input->specialBuffer(), inTypeCode, output->specialBuffer(), outTypeCode, n, clampScale, amaxOut);
    } else {
        clampedSquaredReluContigKernel<false><<<blocks, 256, 0, stream>>>(
            input->specialBuffer(), inTypeCode, output->specialBuffer(), outTypeCode, n, clampScale, nullptr);
    }

    DebugHelper::checkGlobalErrorCode("clampedSquaredRelu failed");
    NDArray::registerSpecialUse({output}, {input});
    if (amaxOut != nullptr) {
        modelOptFinalizePrecomputedAmax(context, output);
    }
}

void wideStreamReadRmsNorm(LaunchContext* context, NDArray* streams, NDArray* readW,
                           NDArray* normW, NDArray* output, float eps) {
    const LongType H = streams->sizeAt(-1);
    const int S = static_cast<int>(streams->sizeAt(-2));
    const LongType numTokens = (S > 0 && H > 0) ? (streams->lengthOf() / (static_cast<LongType>(S) * H)) : 0;
    if (numTokens <= 0) return;

    NDArray::prepareSpecialUse({output}, {streams, readW, normW});
    auto* streamPtr = context->getCudaStream();
    cudaStream_t stream = *streamPtr;

    const int sTypeCode = moeFloatTypeCode(streams->dataType());
    const int rwTypeCode = moeFloatTypeCode(readW->dataType());
    const int nwTypeCode = moeFloatTypeCode(normW->dataType());
    const int outTypeCode = moeFloatTypeCode(output->dataType());

    const bool useSmemCache = (H <= 8192);
    const size_t smemBytes = useSmemCache ? (static_cast<size_t>(H) * sizeof(float)) : 0;

    uint32_t* amaxOut = nullptr;
    if ((outTypeCode == 1 || outTypeCode == 2) && modelOptArmPrecomputedAmax(context, output)) {
        amaxOut = modelOptClaimPrecomputedAmaxWriter(output, static_cast<void*>(streamPtr));
    }

    const bool vecEligible =
        (sTypeCode == outTypeCode) && (sTypeCode >= 0 && sTypeCode <= 2) && (H <= 4096) &&
        ((reinterpret_cast<uintptr_t>(streams->specialBuffer()) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(output->specialBuffer()) & 15u) == 0u) &&
        ((sTypeCode == 0) ? ((H & 3) == 0) : ((H & 7) == 0));

    const bool mixedF32To16Eligible =
        !vecEligible &&
        (sTypeCode == 0) && (outTypeCode == 1 || outTypeCode == 2) && (H <= 4096) && ((H & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(streams->specialBuffer()) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(output->specialBuffer()) & 7u) == 0u);

    if (vecEligible) {
        const LongType vecH = (sTypeCode == 0) ? (H >> 2) : (H >> 3);
        const auto* sVec = reinterpret_cast<const uint4*>(streams->specialBuffer());
        auto* outVec = reinterpret_cast<uint4*>(output->specialBuffer());
        if (amaxOut != nullptr) {
            if (sTypeCode == 1) {
                wideStreamReadRmsNormVecKernel<float16, true><<<static_cast<unsigned int>(numTokens), 256, 0, stream>>>(
                    sVec, readW->specialBuffer(), rwTypeCode, normW->specialBuffer(), nwTypeCode,
                    outVec, numTokens, S, vecH, eps, amaxOut);
            } else {
                wideStreamReadRmsNormVecKernel<bfloat16, true><<<static_cast<unsigned int>(numTokens), 256, 0, stream>>>(
                    sVec, readW->specialBuffer(), rwTypeCode, normW->specialBuffer(), nwTypeCode,
                    outVec, numTokens, S, vecH, eps, amaxOut);
            }
        } else {
            if (sTypeCode == 0) {
                wideStreamReadRmsNormVecKernel<float, false><<<static_cast<unsigned int>(numTokens), 256, 0, stream>>>(
                    sVec, readW->specialBuffer(), rwTypeCode, normW->specialBuffer(), nwTypeCode,
                    outVec, numTokens, S, vecH, eps, nullptr);
            } else if (sTypeCode == 1) {
                wideStreamReadRmsNormVecKernel<float16, false><<<static_cast<unsigned int>(numTokens), 256, 0, stream>>>(
                    sVec, readW->specialBuffer(), rwTypeCode, normW->specialBuffer(), nwTypeCode,
                    outVec, numTokens, S, vecH, eps, nullptr);
            } else {
                wideStreamReadRmsNormVecKernel<bfloat16, false><<<static_cast<unsigned int>(numTokens), 256, 0, stream>>>(
                    sVec, readW->specialBuffer(), rwTypeCode, normW->specialBuffer(), nwTypeCode,
                    outVec, numTokens, S, vecH, eps, nullptr);
            }
        }
    } else if (mixedF32To16Eligible) {
        const LongType vecH = H >> 2;
        const auto* sVec = reinterpret_cast<const float4*>(streams->specialBuffer());
        auto* outVec = reinterpret_cast<uint2*>(output->specialBuffer());
        if (amaxOut != nullptr) {
            if (outTypeCode == 1) {
                wideStreamReadRmsNormF32To16VecKernel<float16, true><<<static_cast<unsigned int>(numTokens), 256, 0, stream>>>(
                    sVec, readW->specialBuffer(), rwTypeCode, normW->specialBuffer(), nwTypeCode,
                    outVec, numTokens, S, vecH, eps, amaxOut);
            } else {
                wideStreamReadRmsNormF32To16VecKernel<bfloat16, true><<<static_cast<unsigned int>(numTokens), 256, 0, stream>>>(
                    sVec, readW->specialBuffer(), rwTypeCode, normW->specialBuffer(), nwTypeCode,
                    outVec, numTokens, S, vecH, eps, amaxOut);
            }
        } else {
            if (outTypeCode == 1) {
                wideStreamReadRmsNormF32To16VecKernel<float16, false><<<static_cast<unsigned int>(numTokens), 256, 0, stream>>>(
                    sVec, readW->specialBuffer(), rwTypeCode, normW->specialBuffer(), nwTypeCode,
                    outVec, numTokens, S, vecH, eps, nullptr);
            } else {
                wideStreamReadRmsNormF32To16VecKernel<bfloat16, false><<<static_cast<unsigned int>(numTokens), 256, 0, stream>>>(
                    sVec, readW->specialBuffer(), rwTypeCode, normW->specialBuffer(), nwTypeCode,
                    outVec, numTokens, S, vecH, eps, nullptr);
            }
        }
    } else if (amaxOut != nullptr) {
        wideStreamReadRmsNormKernel<true><<<static_cast<unsigned int>(numTokens), 256, smemBytes, stream>>>(
            streams->specialBuffer(), sTypeCode, readW->specialBuffer(), rwTypeCode,
            normW->specialBuffer(), nwTypeCode, output->specialBuffer(), outTypeCode,
            numTokens, S, H, eps, useSmemCache, amaxOut);
    } else {
        wideStreamReadRmsNormKernel<false><<<static_cast<unsigned int>(numTokens), 256, smemBytes, stream>>>(
            streams->specialBuffer(), sTypeCode, readW->specialBuffer(), rwTypeCode,
            normW->specialBuffer(), nwTypeCode, output->specialBuffer(), outTypeCode,
            numTokens, S, H, eps, useSmemCache, nullptr);
    }

    DebugHelper::checkGlobalErrorCode("wideStreamReadRmsNorm failed");
    NDArray::registerSpecialUse({output}, {streams, readW, normW});
    if (amaxOut != nullptr) {
        modelOptFinalizePrecomputedAmax(context, output);
    }
}

void wideStreamMixWrite(LaunchContext* context, NDArray* streams, NDArray* mixW,
                        NDArray* writeW, NDArray* update, NDArray* output) {
    const LongType H = streams->sizeAt(-1);
    const int S = static_cast<int>(streams->sizeAt(-2));
    const LongType numTokens = (S > 0 && H > 0) ? (streams->lengthOf() / (static_cast<LongType>(S) * H)) : 0;
    if (numTokens <= 0) return;

    NDArray::prepareSpecialUse({output}, {streams, mixW, writeW, update});
    auto* streamPtr = context->getCudaStream();
    cudaStream_t stream = *streamPtr;

    const int sTypeCode = moeFloatTypeCode(streams->dataType());
    const int mTypeCode = moeFloatTypeCode(mixW->dataType());
    const int wTypeCode = moeFloatTypeCode(writeW->dataType());
    const int uTypeCode = moeFloatTypeCode(update->dataType());
    const int outTypeCode = moeFloatTypeCode(output->dataType());
    const bool vecEligible =
        (S == 3 || S == 4) &&
        (sTypeCode == uTypeCode) && (sTypeCode == outTypeCode) &&
        (sTypeCode >= 0 && sTypeCode <= 2) &&
        ((reinterpret_cast<uintptr_t>(streams->specialBuffer()) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(update->specialBuffer()) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(output->specialBuffer()) & 15u) == 0u) &&
        ((sTypeCode == 0) ? ((H & 3) == 0) : ((H & 7) == 0));

    const bool mixedF32Upd16Eligible =
        !vecEligible &&
        (S == 3 || S == 4) &&
        (sTypeCode == 0) && (outTypeCode == 0) && (uTypeCode == 1 || uTypeCode == 2) &&
        ((H & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(streams->specialBuffer()) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(output->specialBuffer()) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(update->specialBuffer()) & 7u) == 0u);

    if (vecEligible) {
        const LongType vecH = (sTypeCode == 0) ? (H >> 2) : (H >> 3);
        const unsigned int gridX = static_cast<unsigned int>((vecH + 255) / 256);
        const unsigned int gridY = static_cast<unsigned int>(std::min<LongType>(numTokens, 65535));
        const dim3 grid(gridX, gridY, 1);
        const bool aliased = (streams->specialBuffer() == output->specialBuffer());
        const auto* sVec = reinterpret_cast<const uint4*>(streams->specialBuffer());
        const auto* uVec = reinterpret_cast<const uint4*>(update->specialBuffer());
        auto* outVec = reinterpret_cast<uint4*>(output->specialBuffer());
        if (sTypeCode == 0) {
            wideStreamMixWriteVecKernel<float><<<grid, 256, 0, stream>>>(
                sVec, mixW->specialBuffer(), mTypeCode, writeW->specialBuffer(), wTypeCode,
                uVec, outVec, numTokens, S, vecH, aliased);
        } else if (sTypeCode == 1) {
            wideStreamMixWriteVecKernel<float16><<<grid, 256, 0, stream>>>(
                sVec, mixW->specialBuffer(), mTypeCode, writeW->specialBuffer(), wTypeCode,
                uVec, outVec, numTokens, S, vecH, aliased);
        } else {
            wideStreamMixWriteVecKernel<bfloat16><<<grid, 256, 0, stream>>>(
                sVec, mixW->specialBuffer(), mTypeCode, writeW->specialBuffer(), wTypeCode,
                uVec, outVec, numTokens, S, vecH, aliased);
        }
    } else if (mixedF32Upd16Eligible) {
        const LongType vecH = H >> 2;
        const unsigned int gridX = static_cast<unsigned int>((vecH + 255) / 256);
        const unsigned int gridY = static_cast<unsigned int>(std::min<LongType>(numTokens, 65535));
        const dim3 grid(gridX, gridY, 1);
        const bool aliased = (streams->specialBuffer() == output->specialBuffer());
        const auto* sVec = reinterpret_cast<const float4*>(streams->specialBuffer());
        const auto* uVec = reinterpret_cast<const uint2*>(update->specialBuffer());
        auto* outVec = reinterpret_cast<float4*>(output->specialBuffer());
        if (uTypeCode == 1) {
            wideStreamMixWriteF32With16UpdateVecKernel<float16><<<grid, 256, 0, stream>>>(
                sVec, mixW->specialBuffer(), mTypeCode, writeW->specialBuffer(), wTypeCode,
                uVec, outVec, numTokens, S, vecH, aliased);
        } else {
            wideStreamMixWriteF32With16UpdateVecKernel<bfloat16><<<grid, 256, 0, stream>>>(
                sVec, mixW->specialBuffer(), mTypeCode, writeW->specialBuffer(), wTypeCode,
                uVec, outVec, numTokens, S, vecH, aliased);
        }
    } else {
        const LongType total = numTokens * H;
        const unsigned int blocks = static_cast<unsigned int>(std::min<LongType>((total + 255) / 256, 4096));
        wideStreamMixWriteKernel<<<blocks, 256, 0, stream>>>(
            streams->specialBuffer(), sTypeCode,
            mixW->specialBuffer(), mTypeCode,
            writeW->specialBuffer(), wTypeCode,
            update->specialBuffer(), uTypeCode,
            output->specialBuffer(), outTypeCode,
            numTokens, S, H);
    }

    DebugHelper::checkGlobalErrorCode("wideStreamMixWrite failed");
    NDArray::registerSpecialUse({output}, {streams, mixW, writeW, update});
}

void dsaLightningIndexer(LaunchContext* context, NDArray* idxQ, NDArray* idxK, NDArray* idxW,
                         NDArray* pastQsaKCache, NDArray* causalMask, NDArray* cachePosition,
                         NDArray* qsaKCacheOut, NDArray* effectiveMask,
                         int topK, float wScale, float maskFill) {
    const LongType B = idxQ->sizeAt(0);
    const LongType Tq = idxQ->sizeAt(1);
    const LongType Hidx = idxQ->sizeAt(2);
    const LongType Didx = idxQ->sizeAt(3);
    const LongType Tk = pastQsaKCache->sizeAt(1);
    if (B <= 0 || Tq <= 0 || Tk <= 0) return;

    NDArray::prepareSpecialUse({qsaKCacheOut, effectiveMask},
                               {idxQ, idxK, idxW, pastQsaKCache, causalMask, cachePosition});
    auto* streamPtr = context->getCudaStream();
    cudaStream_t stream = *streamPtr;
    const bool capturing = DebugHelper::streamIsBeingCaptured(streamPtr);
    const int deviceId = context->getDeviceID();

    const MoeIndexArg cachePosArg = makeMoeIndexArg(cachePosition, B);
    const bool packedInt8Cache = (pastQsaKCache->dataType() == DataType::INT8 ||
                                  pastQsaKCache->dataType() == DataType::UINT8);
    if (packedInt8Cache) {
        const int idxKTypeCode = moeFloatTypeCode(idxK->dataType());
        const int qTypeCode = moeFloatTypeCode(idxQ->dataType());
        const int wTypeCode = moeFloatTypeCode(idxW->dataType());
        const bool maskHasBatch = (causalMask->sizeAt(0) == B);
        const LongType totalQ = B * Tq;
        const bool inPlace = (pastQsaKCache->specialBuffer() == qsaKCacheOut->specialBuffer() &&
                              pastQsaKCache->dataType() == qsaKCacheOut->dataType());
        const LongType totalRows = inPlace ? (B * Tq) : (B * Tk);
        const unsigned int updateBlocks = static_cast<unsigned int>((totalRows + 3LL) / 4LL);
        dsaUpdateQsaKCacheInt8Kernel<<<updateBlocks, 128, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(pastQsaKCache->specialBuffer()),
            idxK->specialBuffer(), idxKTypeCode,
            cachePosArg,
            reinterpret_cast<uint8_t*>(qsaKCacheOut->specialBuffer()),
            B, Tq, Tk, Didx, inPlace);

        const bool useSmemQ = (static_cast<size_t>(Hidx) * static_cast<size_t>(Didx) <= 8192);
        const size_t smemBytes = (static_cast<size_t>(Hidx) +
            (useSmemQ ? static_cast<size_t>(Hidx) * static_cast<size_t>(Didx) : 0)) * sizeof(float);
        const bool useSplitKvInt8 = (topK > 0) && (totalQ <= 16) && (Tk >= 2048) && (Tk <= 2000000000LL);
        int numSplits = 1;
        if (useSplitKvInt8) {
            const int targetSplits = static_cast<int>(96LL / totalQ);
            const int maxByTk = static_cast<int>(Tk / 128LL);
            numSplits = std::min(std::min(targetSplits, maxByTk), 96);
            if (numSplits < 2) numSplits = 2;
        }

        const size_t scoresBytes = moeAlign256(static_cast<size_t>(totalQ) * static_cast<size_t>(Tk) * sizeof(float));
        const size_t splitScanBytes = useSplitKvInt8
            ? moeAlign256(static_cast<size_t>(totalQ) * static_cast<size_t>(numSplits) * sizeof(DsaSplitScanEntry))
            : 0;
        const size_t rowMetaBytes = useSplitKvInt8
            ? moeAlign256(static_cast<size_t>(totalQ) * sizeof(DsaRowMeta))
            : 0;
        const size_t boundBytes = useSplitKvInt8
            ? moeAlign256(static_cast<size_t>(totalQ) * sizeof(DsaInt8QueryBound))
            : 0;
        void* slab = acquireMoeIndexedFfnScratch(
            deviceId, stream, scoresBytes + splitScanBytes + rowMetaBytes + boundBytes, capturing);
        if (slab == nullptr) {
            THROW_EXCEPTION("dsaLightningIndexer CUDA (INT8): failed to allocate scores scratch slab");
        }
        char* slabPtr = static_cast<char*>(slab);
        float* scoresScratch = reinterpret_cast<float*>(slabPtr);

        if (useSplitKvInt8) {
            auto* splitScanBuf = reinterpret_cast<DsaSplitScanEntry*>(slabPtr + scoresBytes);
            auto* rowMetaBuf = reinterpret_cast<DsaRowMeta*>(slabPtr + scoresBytes + splitScanBytes);
            auto* boundBuf = reinterpret_cast<DsaInt8QueryBound*>(slabPtr + scoresBytes + splitScanBytes + rowMetaBytes);
            const dim3 splitGrid(static_cast<unsigned int>(numSplits), static_cast<unsigned int>(totalQ), 1u);
            const auto* causalMaskPtr = reinterpret_cast<const float*>(causalMask->specialBuffer());
            auto* effMaskPtr = reinterpret_cast<float*>(effectiveMask->specialBuffer());
            const auto* kCachePtr = reinterpret_cast<const uint8_t*>(qsaKCacheOut->specialBuffer());

            dsaSplitScanMaskKernel<<<splitGrid, 128, 0, stream>>>(
                causalMaskPtr, maskHasBatch, splitScanBuf, B, Tq, Tk, numSplits,
                cachePosArg, false);
            dsaSplitSeedInt8Kernel<<<static_cast<unsigned int>(totalQ), 128, smemBytes, stream>>>(
                idxQ->specialBuffer(), qTypeCode,
                kCachePtr,
                idxW->specialBuffer(), wTypeCode,
                causalMaskPtr, maskHasBatch,
                splitScanBuf, scoresScratch, boundBuf,
                B, Tq, Hidx, Didx, Tk, topK, wScale, numSplits, useSmemQ,
                cachePosArg, false);
            dsaSplitScoreInt8Kernel<<<splitGrid, 128, smemBytes, stream>>>(
                idxQ->specialBuffer(), qTypeCode,
                kCachePtr,
                idxW->specialBuffer(), wTypeCode,
                causalMaskPtr, maskHasBatch,
                splitScanBuf, boundBuf, scoresScratch,
                B, Tq, Hidx, Didx, Tk, topK, wScale, numSplits, useSmemQ,
                cachePosArg, false);
            dsaSplitRadixThresholdKernel<<<static_cast<unsigned int>(totalQ), 512, 0, stream>>>(
                splitScanBuf, scoresScratch, rowMetaBuf, totalQ, Tq, Tk, topK, numSplits,
                cachePosArg, false);
            dsaSplitApplyMaskKernel<<<splitGrid, 128, 0, stream>>>(
                causalMaskPtr, maskHasBatch, scoresScratch, rowMetaBuf, effMaskPtr,
                B, Tq, Tk, topK, maskFill, numSplits,
                cachePosArg, false);
        } else {
            dsaScoreAndTopkMaskInt8Kernel<<<static_cast<unsigned int>(totalQ), 128, smemBytes, stream>>>(
                idxQ->specialBuffer(), qTypeCode,
                reinterpret_cast<const uint8_t*>(qsaKCacheOut->specialBuffer()),
                idxW->specialBuffer(), wTypeCode,
                reinterpret_cast<const float*>(causalMask->specialBuffer()), maskHasBatch,
                scoresScratch,
                reinterpret_cast<float*>(effectiveMask->specialBuffer()),
                B, Tq, Hidx, Didx, Tk, topK, wScale, maskFill, useSmemQ);
        }

        if (!capturing) {
            DebugHelper::checkGlobalErrorCode("dsaLightningIndexer INT8 failed");
        }
        NDArray::registerSpecialUse({qsaKCacheOut, effectiveMask},
                                    {idxQ, idxK, idxW, pastQsaKCache, causalMask, cachePosition});
        return;
    }

    const int pastTypeCode = moeFloatTypeCode(pastQsaKCache->dataType());
    const int idxKTypeCode = moeFloatTypeCode(idxK->dataType());
    const int outTypeCode = moeFloatTypeCode(qsaKCacheOut->dataType());
    const void* pastPtr = pastQsaKCache->specialBuffer();
    const void* idxKPtr = idxK->specialBuffer();
    void* outPtr = qsaKCacheOut->specialBuffer();
    const size_t elemBytes = pastQsaKCache->sizeOfT();
    const LongType rowBytes = Didx * static_cast<LongType>(elemBytes);
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(pastPtr) |
                              reinterpret_cast<uintptr_t>(idxKPtr) |
                              reinterpret_cast<uintptr_t>(outPtr)) & 15u) == 0u);
    if (pastPtr == outPtr && pastTypeCode == outTypeCode) {
        const LongType newElems = B * Tq * Didx;
        const unsigned int newBlocks = static_cast<unsigned int>(std::min<LongType>((newElems + 255) / 256, 4096));
        dsaUpdateQsaKCacheInPlaceKernel<<<newBlocks, 256, 0, stream>>>(
            idxKPtr, idxKTypeCode,
            cachePosArg,
            outPtr, outTypeCode,
            B, Tq, Tk, Didx);
    } else if (pastTypeCode == outTypeCode && idxKTypeCode == outTypeCode &&
               aligned16 && rowBytes > 0 && (rowBytes & 15LL) == 0LL) {
        const LongType dVec = rowBytes >> 4;
        int dShift = -1;
        if (dVec > 0 && (dVec & (dVec - 1)) == 0) {
            dShift = 0;
            LongType tmp = dVec;
            while (tmp > 1) { tmp >>= 1; ++dShift; }
        }
        const LongType totalVec = B * Tk * dVec;
        const unsigned int vecBlocks = static_cast<unsigned int>(std::min<LongType>((totalVec + 255) / 256, 4096));
        dsaUpdateQsaKCacheVec128Kernel<<<vecBlocks, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(pastPtr),
            reinterpret_cast<const uint4*>(idxKPtr),
            cachePosArg,
            reinterpret_cast<uint4*>(outPtr),
            B, Tq, Tk, dVec, dShift);
    } else {
        const LongType cacheElems = B * Tk * Didx;
        const unsigned int cacheBlocks = static_cast<unsigned int>(std::min<LongType>((cacheElems + 255) / 256, 4096));
        dsaUpdateQsaKCacheKernel<<<cacheBlocks, 256, 0, stream>>>(
            pastPtr, pastTypeCode,
            idxKPtr, idxKTypeCode,
            cachePosArg,
            outPtr, outTypeCode,
            B, Tq, Tk, Didx);
    }

    const int qTypeCode = moeFloatTypeCode(idxQ->dataType());
    const int kTypeCode = moeFloatTypeCode(qsaKCacheOut->dataType());
    const int wTypeCode = moeFloatTypeCode(idxW->dataType());
    const bool maskHasBatch = (causalMask->sizeAt(0) == B);
    const LongType totalQ = B * Tq;
    const bool useTc = moeDeviceHasAmpereOrNewer(deviceId) && qTypeCode == 2 && kTypeCode == 2 &&
                       Hidx > 0 && Hidx <= 64 && Didx > 0 && Didx <= 128;
    const bool useSplitKv = useTc && (topK > 0) && (totalQ <= 16) && (Tk >= 2048) && (Tk <= 2000000000LL);
    int numSplits = 1;
    if (useSplitKv) {
        const int targetSplits = static_cast<int>(96LL / totalQ);
        const int maxByTk = static_cast<int>(Tk / 128LL);
        numSplits = std::min(std::min(targetSplits, maxByTk), 96);
        if (numSplits < 2) numSplits = 2;
    }

    const size_t scoresBytes = moeAlign256(static_cast<size_t>(totalQ) * static_cast<size_t>(Tk) * sizeof(float));
    const size_t splitScanBytes = useSplitKv
        ? moeAlign256(static_cast<size_t>(totalQ) * static_cast<size_t>(numSplits) * sizeof(DsaSplitScanEntry))
        : 0;
    const size_t rowMetaBytes = useSplitKv
        ? moeAlign256(static_cast<size_t>(totalQ) * sizeof(DsaRowMeta))
        : 0;
    void* slab = acquireMoeIndexedFfnScratch(deviceId, stream, scoresBytes + splitScanBytes + rowMetaBytes, capturing);
    if (slab == nullptr) {
        THROW_EXCEPTION("dsaLightningIndexer CUDA: failed to allocate scores scratch slab");
    }
    char* slabPtr = static_cast<char*>(slab);
    float* scoresScratch = reinterpret_cast<float*>(slabPtr);

    const bool inPlaceBounded = (pastPtr == outPtr && pastTypeCode == outTypeCode);
    if (useSplitKv) {
        auto* splitScanBuf = reinterpret_cast<DsaSplitScanEntry*>(slabPtr + scoresBytes);
        auto* rowMetaBuf = reinterpret_cast<DsaRowMeta*>(slabPtr + scoresBytes + splitScanBytes);
        const size_t hPad = static_cast<size_t>(((Hidx + 15) / 16) * 16);
        const size_t dPad = static_cast<size_t>(((Didx + 15) / 16) * 16);
        const size_t dStride = dPad + 8;
        const size_t tcSmemBytes = std::max<size_t>(
            1024u, (64u + 32u) * sizeof(float) + (hPad + 32u) * dStride * sizeof(uint16_t));
        const dim3 splitGrid(static_cast<unsigned int>(numSplits), static_cast<unsigned int>(totalQ), 1u);
        const auto* causalMaskPtr = reinterpret_cast<const float*>(causalMask->specialBuffer());
        auto* effMaskPtr = reinterpret_cast<float*>(effectiveMask->specialBuffer());

        dsaSplitScanMaskKernel<<<splitGrid, 128, 0, stream>>>(
            causalMaskPtr, maskHasBatch, splitScanBuf, B, Tq, Tk, numSplits,
            cachePosArg, inPlaceBounded);
        dsaSplitScoreTcKernel<<<splitGrid, 128, tcSmemBytes, stream>>>(
            idxQ->specialBuffer(),
            qsaKCacheOut->specialBuffer(),
            idxW->specialBuffer(), wTypeCode,
            causalMaskPtr, maskHasBatch,
            splitScanBuf, scoresScratch,
            B, Tq, Hidx, Didx, Tk, topK, wScale, maskFill, numSplits,
            cachePosArg, inPlaceBounded);
        dsaSplitRadixThresholdKernel<<<static_cast<unsigned int>(totalQ), 512, 0, stream>>>(
            splitScanBuf, scoresScratch, rowMetaBuf, totalQ, Tq, Tk, topK, numSplits,
            cachePosArg, inPlaceBounded);
        dsaSplitApplyMaskKernel<<<splitGrid, 128, 0, stream>>>(
            causalMaskPtr, maskHasBatch, scoresScratch, rowMetaBuf, effMaskPtr,
            B, Tq, Tk, topK, maskFill, numSplits,
            cachePosArg, inPlaceBounded);
    } else if (useTc) {
        const size_t hPad = static_cast<size_t>(((Hidx + 15) / 16) * 16);
        const size_t dPad = static_cast<size_t>(((Didx + 15) / 16) * 16);
        const size_t dStride = dPad + 8;
        const size_t tcSmemBytes = std::max<size_t>(
            1024u, (64u + 32u) * sizeof(float) + (hPad + 32u) * dStride * sizeof(uint16_t));
        dsaScoreAndTopkMaskTcKernel<<<static_cast<unsigned int>(totalQ), 128, tcSmemBytes, stream>>>(
            idxQ->specialBuffer(),
            qsaKCacheOut->specialBuffer(),
            idxW->specialBuffer(), wTypeCode,
            reinterpret_cast<const float*>(causalMask->specialBuffer()), maskHasBatch,
            scoresScratch,
            reinterpret_cast<float*>(effectiveMask->specialBuffer()),
            B, Tq, Hidx, Didx, Tk, topK, wScale, maskFill,
            cachePosArg, inPlaceBounded);
    } else {
        const bool useSmemQ = (static_cast<size_t>(Hidx) * static_cast<size_t>(Didx) <= 8192);
        const size_t smemBytes = (static_cast<size_t>(Hidx) + (useSmemQ ? static_cast<size_t>(Hidx) * static_cast<size_t>(Didx) : 0)) * sizeof(float);
        dsaScoreAndTopkMaskKernel<<<static_cast<unsigned int>(totalQ), 128, smemBytes, stream>>>(
            idxQ->specialBuffer(), qTypeCode,
            qsaKCacheOut->specialBuffer(), kTypeCode,
            idxW->specialBuffer(), wTypeCode,
            reinterpret_cast<const float*>(causalMask->specialBuffer()), maskHasBatch,
            scoresScratch,
            reinterpret_cast<float*>(effectiveMask->specialBuffer()),
            B, Tq, Hidx, Didx, Tk, topK, wScale, maskFill, useSmemQ);
    }

    DebugHelper::checkGlobalErrorCode("dsaLightningIndexer failed");
    NDArray::registerSpecialUse({qsaKCacheOut, effectiveMask},
                                {idxQ, idxK, idxW, pastQsaKCache, causalMask, cachePosition});
}

void qsaBlockIndexer(LaunchContext* context, NDArray* idxQ, NDArray* kRaw, NDArray* kNormWeight,
                     NDArray* pastQsaKCache, NDArray* causalMask, NDArray* cachePosition,
                     NDArray* positionOffset, NDArray* qsaKCacheOut, NDArray* effectiveMask,
                     int topKBlocks, int compressRatio, int ropeType, int rotaryDim,
                     bool hasKNorm, float scale, float maskFill, float ropeFreqBase, float normEps) {
    const LongType B = idxQ->sizeAt(0);
    const LongType Tq = idxQ->sizeAt(1);
    const LongType Hidx = idxQ->sizeAt(2);
    const LongType Didx = idxQ->sizeAt(3);
    const LongType Tk = pastQsaKCache->sizeAt(1);
    if (B <= 0 || Tq <= 0 || Tk <= 0) return;

    const int C = compressRatio > 0 ? compressRatio : 1;
    const LongType nBlocks = (Tk + C - 1) / C;
    const bool compactBlocks = (effectiveMask->dataType() == DataType::INT32);
    const LongType compactTopK = compactBlocks ? effectiveMask->sizeAt(2) : 0;

    std::vector<NDArray*> readInputs = {idxQ, kRaw, kNormWeight, pastQsaKCache, cachePosition, positionOffset};
    if (!compactBlocks) readInputs.push_back(causalMask);
    NDArray::prepareSpecialUse({qsaKCacheOut, effectiveMask}, readInputs);
    auto* streamPtr = context->getCudaStream();
    cudaStream_t stream = *streamPtr;
    const bool capturing = DebugHelper::streamIsBeingCaptured(streamPtr);
    const int deviceId = context->getDeviceID();

    const MoeIndexArg cachePosArg = makeMoeIndexArg(cachePosition, B);
    const MoeIndexArg posOffArg = makeMoeIndexArg(positionOffset, B);
    const int pastTypeCode = moeFloatTypeCode(pastQsaKCache->dataType());
    const int kRawTypeCode = moeFloatTypeCode(kRaw->dataType());
    const int outTypeCode = moeFloatTypeCode(qsaKCacheOut->dataType());
    const void* pastPtr = pastQsaKCache->specialBuffer();
    const void* kRawPtr = kRaw->specialBuffer();
    void* outPtr = qsaKCacheOut->specialBuffer();
    const size_t elemBytes = pastQsaKCache->sizeOfT();
    const LongType rowBytes = Didx * static_cast<LongType>(elemBytes);
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(pastPtr) |
                              reinterpret_cast<uintptr_t>(kRawPtr) |
                              reinterpret_cast<uintptr_t>(outPtr)) & 15u) == 0u);
    const bool inPlaceBounded = (pastPtr == outPtr && pastTypeCode == outTypeCode);

    // 1. Update raw QSA K-cache
    if (inPlaceBounded) {
        const LongType newElems = B * Tq * Didx;
        const unsigned int newBlocks = static_cast<unsigned int>(std::min<LongType>((newElems + 255) / 256, 4096));
        dsaUpdateQsaKCacheInPlaceKernel<<<newBlocks, 256, 0, stream>>>(
            kRawPtr, kRawTypeCode,
            cachePosArg,
            outPtr, outTypeCode,
            B, Tq, Tk, Didx);
    } else if (pastTypeCode == outTypeCode && kRawTypeCode == outTypeCode &&
               aligned16 && rowBytes > 0 && (rowBytes & 15LL) == 0LL) {
        const LongType dVec = rowBytes >> 4;
        int dShift = -1;
        if (dVec > 0 && (dVec & (dVec - 1)) == 0) {
            dShift = 0;
            LongType tmp = dVec;
            while (tmp > 1) { tmp >>= 1; ++dShift; }
        }
        const LongType totalVec = B * Tk * dVec;
        const unsigned int vecBlocks = static_cast<unsigned int>(std::min<LongType>((totalVec + 255) / 256, 4096));
        dsaUpdateQsaKCacheVec128Kernel<<<vecBlocks, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(pastPtr),
            reinterpret_cast<const uint4*>(kRawPtr),
            cachePosArg,
            reinterpret_cast<uint4*>(outPtr),
            B, Tq, Tk, dVec, dShift);
    } else {
        const LongType cacheElems = B * Tk * Didx;
        const unsigned int cacheBlocks = static_cast<unsigned int>(std::min<LongType>((cacheElems + 255) / 256, 4096));
        dsaUpdateQsaKCacheKernel<<<cacheBlocks, 256, 0, stream>>>(
            pastPtr, pastTypeCode,
            kRawPtr, kRawTypeCode,
            cachePosArg,
            outPtr, outTypeCode,
            B, Tq, Tk, Didx);
    }

    // 2. Acquire scratch slab for kPooled [B, nBlocks, Didx] (FP32) + ordScratch
    // In Round 185 compact mode, sub-batch Tq in chunks of <= 512 queries so ordScratch stays
    // <= 512 MB even at 1M context (instead of 4 GB at Tq=4096).
    const LongType totalQ = B * Tq;
    const LongType qChunkMax = compactBlocks ? std::min<LongType>(Tq, 512LL) : Tq;
    const LongType ordRows = compactBlocks ? (B * qChunkMax) : totalQ;
    const LongType ordStride = (nBlocks + 3LL) & ~3LL;
    const size_t kPoolBytes = moeAlign256(static_cast<size_t>(B) * static_cast<size_t>(nBlocks) * static_cast<size_t>(Didx) * sizeof(float));
    const size_t ordBytes = moeAlign256(static_cast<size_t>(ordRows) * static_cast<size_t>(ordStride) * sizeof(uint32_t));
    void* slab = acquireMoeIndexedFfnScratch(deviceId, stream, kPoolBytes + ordBytes, capturing);
    if (slab == nullptr) {
        THROW_EXCEPTION("qsaBlockIndexer CUDA: failed to allocate scratch slab");
    }
    char* slabPtr = static_cast<char*>(slab);
    float* kPooledScratch = reinterpret_cast<float*>(slabPtr);
    uint32_t* ordScratch = reinterpret_cast<uint32_t*>(slabPtr + kPoolBytes);

    // 3. Fused active-prefix mean-pool + optional k_norm + optional group-start RoPE
    const int kNormTypeCode = moeFloatTypeCode(kNormWeight->dataType());
    const size_t poolSmemBytes = static_cast<size_t>(Didx) * sizeof(float);
    const dim3 poolGrid(static_cast<unsigned int>(nBlocks), static_cast<unsigned int>(B), 1u);
    qsaPoolNormRopeKernel<<<poolGrid, 128, poolSmemBytes, stream>>>(
        outPtr, outTypeCode,
        kNormWeight->specialBuffer(), kNormTypeCode,
        posOffArg,
        kPooledScratch,
        B, Tq, Tk, Didx, nBlocks,
        topKBlocks, C, ropeType, rotaryDim, hasKNorm,
        ropeFreqBase, normEps);

    // 4. Score + Radix TopK + Compact ascending INT32 emit (Round 185) OR dense float mask expand
    const int qTypeCode = moeFloatTypeCode(idxQ->dataType());
    const bool fastQwen4 = (Hidx == 4 && Didx == 128);
    const bool useSmemQ = (!fastQwen4) && (static_cast<size_t>(Hidx) * static_cast<size_t>(Didx) <= 4096u);
    const size_t scoreSmemBytes = useSmemQ
        ? (static_cast<size_t>(Hidx) * static_cast<size_t>(Didx) * sizeof(float))
        : 0u;

    if (compactBlocks) {
        int smMajor = 0;
        cudaDeviceGetAttribute(&smMajor, cudaDevAttrComputeCapabilityMajor, deviceId);
        const bool canUseMma = (smMajor >= 8) && (qTypeCode == 2) && (Hidx == 4) && (Didx == 128) &&
                               ((reinterpret_cast<uintptr_t>(idxQ->specialBuffer()) & 15u) == 0u);
        int32_t* compactOutPtr = reinterpret_cast<int32_t*>(effectiveMask->specialBuffer());

        if (totalQ <= 16 && nBlocks >= 64 && topKBlocks > 0) {
            const int targetSplits = (totalQ <= 2) ? 48 : ((totalQ <= 4) ? 24 : ((totalQ <= 8) ? 12 : 6));
            const int maxUsefulSplits = std::max<int>(1, static_cast<int>((nBlocks + 31LL) / 32LL));
            const int numSplits = std::min<int>(targetSplits, maxUsefulSplits);
            const dim3 splitGrid(static_cast<unsigned int>(numSplits), static_cast<unsigned int>(totalQ), 1u);
            qsaSplitScoreKernel<<<splitGrid, 128, scoreSmemBytes, stream>>>(
                idxQ->specialBuffer(), qTypeCode,
                kPooledScratch,
                posOffArg,
                ordScratch,
                B, Tq, Hidx, Didx,
                nBlocks, ordStride,
                topKBlocks, C, scale, numSplits, useSmemQ);
            qsaTopkCompactEmitKernel<<<static_cast<unsigned int>(totalQ), 256, 0, stream>>>(
                posOffArg,
                ordScratch, compactOutPtr,
                B, Tq, 0LL, Tq,
                nBlocks, ordStride,
                topKBlocks, compactTopK, C);
        } else {
            for (LongType qStart = 0; qStart < Tq; qStart += qChunkMax) {
                const LongType qChunk = std::min<LongType>(qChunkMax, Tq - qStart);
                if (canUseMma && qChunk >= 16 && topKBlocks > 0) {
                    const dim3 mmaGrid(
                        static_cast<unsigned int>((nBlocks + 31LL) / 32LL),
                        static_cast<unsigned int>((qChunk + 63LL) / 64LL),
                        static_cast<unsigned int>(B));
                    qsaTiledScoreMmaKernel<<<mmaGrid, 128, 0, stream>>>(
                        idxQ->specialBuffer(),
                        kPooledScratch,
                        posOffArg,
                        ordScratch,
                        B, Tq, qStart, qChunk,
                        nBlocks, ordStride,
                        topKBlocks, C, scale);
                } else {
                    BUILD_SINGLE_SELECTOR(
                        idxQ->dataType(),
                        launchQsaChunkScoreScalar_,
                        (stream, idxQ->specialBuffer(), kPooledScratch,
                         posOffArg,
                         ordScratch, B, Tq, qStart, qChunk,
                         Hidx, Didx, nBlocks, ordStride,
                         topKBlocks, C, static_cast<double>(scale)),
                        SD_FLOAT_TYPES);
                }
                qsaTopkCompactEmitKernel<<<static_cast<unsigned int>(B * qChunk), 256, 0, stream>>>(
                    posOffArg,
                    ordScratch, compactOutPtr,
                    B, Tq, qStart, qChunk,
                    nBlocks, ordStride,
                    topKBlocks, compactTopK, C);
            }
        }
    } else {
        const bool maskHasBatch = (causalMask->sizeAt(0) == B);
        if (totalQ <= 16 && nBlocks >= 64 && topKBlocks > 0) {
            const int targetSplits = (totalQ <= 2) ? 48 : ((totalQ <= 4) ? 24 : ((totalQ <= 8) ? 12 : 6));
            const int maxUsefulSplits = std::max<int>(1, static_cast<int>((nBlocks + 31LL) / 32LL));
            const int numSplits = std::min<int>(targetSplits, maxUsefulSplits);
            const dim3 splitGrid(static_cast<unsigned int>(numSplits), static_cast<unsigned int>(totalQ), 1u);
            qsaSplitScoreKernel<<<splitGrid, 128, scoreSmemBytes, stream>>>(
                idxQ->specialBuffer(), qTypeCode,
                kPooledScratch,
                posOffArg,
                ordScratch,
                B, Tq, Hidx, Didx,
                nBlocks, ordStride,
                topKBlocks, C, scale, numSplits, useSmemQ);
            qsaSplitTopkExpandKernel<<<static_cast<unsigned int>(totalQ), 256, 0, stream>>>(
                reinterpret_cast<const float*>(causalMask->specialBuffer()), maskHasBatch,
                cachePosArg,
                posOffArg,
                ordScratch,
                reinterpret_cast<float*>(effectiveMask->specialBuffer()),
                B, Tq, Tk,
                nBlocks, ordStride,
                topKBlocks, C, maskFill, inPlaceBounded);
        } else {
            qsaBlockScoreTopkMaskKernel<<<static_cast<unsigned int>(totalQ), 128, scoreSmemBytes, stream>>>(
                idxQ->specialBuffer(), qTypeCode,
                kPooledScratch,
                reinterpret_cast<const float*>(causalMask->specialBuffer()), maskHasBatch,
                cachePosArg,
                posOffArg,
                ordScratch,
                reinterpret_cast<float*>(effectiveMask->specialBuffer()),
                B, Tq, Hidx, Didx, Tk,
                nBlocks, ordStride,
                topKBlocks, C, scale, maskFill,
                inPlaceBounded, useSmemQ);
        }
    }

    DebugHelper::checkGlobalErrorCode("qsaBlockIndexer failed");
    NDArray::registerSpecialUse({qsaKCacheOut, effectiveMask}, readInputs);
}

void gdpPrepareInputs(LaunchContext* context, NDArray* convOut, NDArray* betaLin,
                      NDArray* alphaLin, NDArray* dtBias, NDArray* ssmA,
                      NDArray* qFlat, NDArray* kFlat, NDArray* vFlat,
                      NDArray* betaFlat, NDArray* gFlat,
                      int H, int Dk, int Dv, int r, float l2Eps, float ssmDecayMin) {
    const LongType B = convOut->sizeAt(0);
    const LongType L = convOut->sizeAt(1);
    if (B <= 0 || L <= 0 || H <= 0) return;

    NDArray::prepareSpecialUse({qFlat, kFlat, vFlat, betaFlat, gFlat},
                               {convOut, betaLin, alphaLin, dtBias, ssmA});
    cudaStream_t stream = *context->getCudaStream();

    const LongType totalBLH = B * L * H;
    const unsigned int blocks = static_cast<unsigned int>((totalBLH + 3) / 4);
    const int convTypeCode = moeFloatTypeCode(convOut->dataType());
    const int betaTypeCode = moeFloatTypeCode(betaLin->dataType());
    const int alphaTypeCode = moeFloatTypeCode(alphaLin->dataType());
    const int dtTypeCode = moeFloatTypeCode(dtBias->dataType());
    const int aTypeCode = moeFloatTypeCode(ssmA->dataType());
    auto* qOutPtr = reinterpret_cast<float*>(qFlat->specialBuffer());
    auto* kOutPtr = reinterpret_cast<float*>(kFlat->specialBuffer());
    auto* vOutPtr = reinterpret_cast<float*>(vFlat->specialBuffer());
    auto* bOutPtr = reinterpret_cast<float*>(betaFlat->specialBuffer());
    auto* gOutPtr = reinterpret_cast<float*>(gFlat->specialBuffer());

    const bool fastVecOk =
        (convTypeCode >= 0 && convTypeCode <= 2) &&
        (Dk <= 256) && (Dv <= 256) &&
        (Dk != 128 || (((reinterpret_cast<uintptr_t>(qOutPtr) | reinterpret_cast<uintptr_t>(kOutPtr)) & 15u) == 0u)) &&
        (Dv != 128 || ((reinterpret_cast<uintptr_t>(vOutPtr) & 15u) == 0u));

    if (fastVecOk && convTypeCode == 0) {
        gdpPrepareInputsVecWarpKernel<float><<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const float*>(convOut->specialBuffer()),
            betaLin->specialBuffer(), betaTypeCode, alphaLin->specialBuffer(), alphaTypeCode,
            dtBias->specialBuffer(), dtTypeCode, ssmA->specialBuffer(), aTypeCode,
            qOutPtr, kOutPtr, vOutPtr, bOutPtr, gOutPtr, B, L, H, Dk, Dv, r, l2Eps, ssmDecayMin);
    } else if (fastVecOk && convTypeCode == 1) {
        gdpPrepareInputsVecWarpKernel<float16><<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const float16*>(convOut->specialBuffer()),
            betaLin->specialBuffer(), betaTypeCode, alphaLin->specialBuffer(), alphaTypeCode,
            dtBias->specialBuffer(), dtTypeCode, ssmA->specialBuffer(), aTypeCode,
            qOutPtr, kOutPtr, vOutPtr, bOutPtr, gOutPtr, B, L, H, Dk, Dv, r, l2Eps, ssmDecayMin);
    } else if (fastVecOk && convTypeCode == 2) {
        gdpPrepareInputsVecWarpKernel<bfloat16><<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const bfloat16*>(convOut->specialBuffer()),
            betaLin->specialBuffer(), betaTypeCode, alphaLin->specialBuffer(), alphaTypeCode,
            dtBias->specialBuffer(), dtTypeCode, ssmA->specialBuffer(), aTypeCode,
            qOutPtr, kOutPtr, vOutPtr, bOutPtr, gOutPtr, B, L, H, Dk, Dv, r, l2Eps, ssmDecayMin);
    } else {
        gdpPrepareInputsWarpKernel<<<blocks, 128, 0, stream>>>(
            convOut->specialBuffer(), convTypeCode,
            betaLin->specialBuffer(), betaTypeCode,
            alphaLin->specialBuffer(), alphaTypeCode,
            dtBias->specialBuffer(), dtTypeCode,
            ssmA->specialBuffer(), aTypeCode,
            qOutPtr, kOutPtr, vOutPtr, bOutPtr, gOutPtr,
            B, L, H, Dk, Dv, r, l2Eps, ssmDecayMin);
    }

    DebugHelper::checkGlobalErrorCode("gdpPrepareInputs failed");
    NDArray::registerSpecialUse({qFlat, kFlat, vFlat, betaFlat, gFlat},
                                {convOut, betaLin, alphaLin, dtBias, ssmA});
}

void gdpGatedRmsNorm(LaunchContext* context, NDArray* gdrOut, NDArray* gateLin,
                     NDArray* ssmNormW, NDArray* output, int r, float eps) {
    const LongType B = gateLin->sizeAt(0);
    const LongType L = gateLin->sizeAt(1);
    const LongType H = gdrOut->sizeAt(2);
    const LongType Dv = gdrOut->sizeAt(3);
    if (B <= 0 || L <= 0 || H <= 0 || Dv <= 0) return;

    NDArray::prepareSpecialUse({output}, {gdrOut, gateLin, ssmNormW});
    auto* streamPtr = context->getCudaStream();
    cudaStream_t stream = *streamPtr;
    const LongType totalBLH = B * L * H;
    const unsigned int blocks = static_cast<unsigned int>((totalBLH + 3) / 4);
    const int outTypeCode = moeFloatTypeCode(output->dataType());

    uint32_t* amaxOut = nullptr;
    if ((outTypeCode == 1 || outTypeCode == 2) && modelOptArmPrecomputedAmax(context, output)) {
        amaxOut = modelOptClaimPrecomputedAmaxWriter(output, static_cast<void*>(streamPtr));
    }
    if (amaxOut != nullptr) {
        gdpGatedRmsNormWarpKernel<true><<<blocks, 128, 0, stream>>>(
            gdrOut->specialBuffer(), moeFloatTypeCode(gdrOut->dataType()),
            gateLin->specialBuffer(), moeFloatTypeCode(gateLin->dataType()),
            ssmNormW->specialBuffer(), moeFloatTypeCode(ssmNormW->dataType()),
            output->specialBuffer(), outTypeCode,
            B, L, H, Dv, r, eps, amaxOut);
    } else {
        gdpGatedRmsNormWarpKernel<false><<<blocks, 128, 0, stream>>>(
            gdrOut->specialBuffer(), moeFloatTypeCode(gdrOut->dataType()),
            gateLin->specialBuffer(), moeFloatTypeCode(gateLin->dataType()),
            ssmNormW->specialBuffer(), moeFloatTypeCode(ssmNormW->dataType()),
            output->specialBuffer(), outTypeCode,
            B, L, H, Dv, r, eps, nullptr);
    }

    DebugHelper::checkGlobalErrorCode("gdpGatedRmsNorm failed");
    NDArray::registerSpecialUse({output}, {gdrOut, gateLin, ssmNormW});
    if (amaxOut != nullptr) {
        modelOptFinalizePrecomputedAmax(context, output);
    }
}

//////////////////////////////////////////////////////////////////////////////
// Round 170: Fused Qwen4 Gated Hyper-Connections
//   - groupedRmsNorm: [..., hc*D] -> [..., hc*D]
//   - hcGatedMean:    [..., hc*D], [..., hc*D] -> [..., D]
//   - hcCombine:      [..., hc*D], [..., D], optional [..., hc] -> [..., hc*D]
//////////////////////////////////////////////////////////////////////////////

template <typename T>
SD_DEVICE SD_INLINE void hcLoadVec8(const void* __restrict__ buf, LongType baseElem, float out[8]) {
    if constexpr (std::is_same<T, float>::value) {
        const auto* f4 = reinterpret_cast<const float4*>(buf) + (baseElem >> 2);
        const float4 a = __ldg(f4);
        const float4 b = __ldg(f4 + 1);
        out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
        out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
    } else {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(buf) + (baseElem >> 3));
        moeUnpackVec128ToFloat<T>(raw, out);
    }
}

template <typename T, bool kEmitAmax = false>
SD_DEVICE SD_INLINE void hcStoreVec8(void* __restrict__ buf, LongType baseElem, const float in[8], uint32_t& localMax) {
    if constexpr (std::is_same<T, float>::value) {
        auto* f4 = reinterpret_cast<float4*>(buf) + (baseElem >> 2);
        f4[0] = make_float4(in[0], in[1], in[2], in[3]);
        f4[1] = make_float4(in[4], in[5], in[6], in[7]);
    } else {
        reinterpret_cast<uint4*>(buf)[baseElem >> 3] = moePackFloatToVec128<T, kEmitAmax>(in, localMax);
    }
}

template <typename InT, typename OutT, bool kEmitAmax>
SD_KERNEL __launch_bounds__(256, 4) void groupedRmsNormVec8Kernel(
    const void* __restrict__ xBuf,
    const void* __restrict__ wBuf, int wTypeCode,
    void* __restrict__ outBuf,
    LongType totalRows, int hc, LongType D, float eps,
    uint32_t* __restrict__ amaxOut) {
    __shared__ float sWarpSum[8];
    __shared__ float sInvRms;

    const LongType row = static_cast<LongType>(blockIdx.x);
    if (row >= totalRows) return;

    const int tid = static_cast<int>(threadIdx.x);
    const LongType vec8D = D >> 3;  // <= 256 (D <= 2048)
    const LongType rowBase = row * D;
    const LongType s = row % hc;
    const LongType wRowBase = s * D;

    float v[8];
    float localSumSq = 0.0f;
    if (tid < vec8D) {
        hcLoadVec8<InT>(xBuf, rowBase + static_cast<LongType>(tid) * 8, v);
        #pragma unroll
        for (int j = 0; j < 8; ++j) localSumSq = fmaf(v[j], v[j], localSumSq);
    }

    localSumSq = moeWarpReduceSum(localSumSq);
    const int warpId = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) sWarpSum[warpId] = localSumSq;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total += sWarpSum[w];
        sInvRms = rsqrtf(total / static_cast<float>(D) + eps);
    }
    __syncthreads();

    const float invRms = sInvRms;
    const bool wAligned16 = ((reinterpret_cast<uintptr_t>(wBuf) & 15u) == 0u);
    uint32_t localMax = 0u;

    if (tid < vec8D) {
        const LongType dOff = static_cast<LongType>(tid) * 8;
        float wv[8];
        if (wAligned16 && wTypeCode == 0) {
            hcLoadVec8<float>(wBuf, wRowBase + dOff, wv);
        } else if (wAligned16 && wTypeCode == 2) {
            hcLoadVec8<bfloat16>(wBuf, wRowBase + dOff, wv);
        } else if (wAligned16 && wTypeCode == 1) {
            hcLoadVec8<float16>(wBuf, wRowBase + dOff, wv);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) wv[j] = moeLoadFloat(wBuf, wTypeCode, wRowBase + dOff + j);
        }
        float y[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) y[j] = v[j] * invRms * wv[j];
        hcStoreVec8<OutT, kEmitAmax>(outBuf, rowBase + dOff, y, localMax);
    }

    if constexpr (kEmitAmax) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const uint32_t other = __shfl_xor_sync(0xffffffffu, localMax, offset);
            if (other > localMax) localMax = other;
        }
        __shared__ uint32_t sWarpMax[8];
        if (lane == 0) sWarpMax[warpId] = localMax;
        __syncthreads();
        if (tid == 0) {
            uint32_t bMax = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (sWarpMax[w] > bMax) bMax = sWarpMax[w];
            }
            if (bMax > 0u) atomicMax(amaxOut, bMax);
        }
    }
}

template <bool kEmitAmax>
SD_DEVICE SD_INLINE void hcStoreFloatAndAmax(void* __restrict__ outBuf, int outTypeCode, LongType idx, float y, uint32_t& localMax) {
    if constexpr (kEmitAmax) {
        if (outTypeCode == 2) {
            const bfloat16 b = static_cast<bfloat16>(y);
            reinterpret_cast<bfloat16*>(outBuf)[idx] = b;
            uint16_t raw = 0;
            memcpy(&raw, &b, sizeof(uint16_t));
            const uint32_t m = moeFiniteAbs16(raw, true);
            if (m > localMax) localMax = m;
        } else if (outTypeCode == 1) {
            const float16 hf = static_cast<float16>(y);
            reinterpret_cast<float16*>(outBuf)[idx] = hf;
            uint16_t raw = 0;
            memcpy(&raw, &hf, sizeof(uint16_t));
            const uint32_t m = moeFiniteAbs16(raw, false);
            if (m > localMax) localMax = m;
        } else {
            moeStoreFloat(outBuf, outTypeCode, idx, y);
        }
    } else {
        moeStoreFloat(outBuf, outTypeCode, idx, y);
    }
}

template <bool kEmitAmax>
SD_KERNEL __launch_bounds__(256, 4) void groupedRmsNormGenericKernel(
    const void* __restrict__ xBuf, int xTypeCode,
    const void* __restrict__ wBuf, int wTypeCode,
    void* __restrict__ outBuf, int outTypeCode,
    LongType totalRows, int hc, LongType D, float eps, bool useSmemCache,
    uint32_t* __restrict__ amaxOut) {
    extern __shared__ float sRow[];
    __shared__ float sWarpSum[8];
    __shared__ float sInvRms;

    const LongType row = static_cast<LongType>(blockIdx.x);
    if (row >= totalRows) return;

    const int tid = static_cast<int>(threadIdx.x);
    const LongType rowBase = row * D;
    const LongType s = row % hc;
    const LongType wRowBase = s * D;

    float localSumSq = 0.0f;
    for (LongType d = tid; d < D; d += blockDim.x) {
        const float v = moeLoadFloat(xBuf, xTypeCode, rowBase + d);
        if (useSmemCache) sRow[d] = v;
        localSumSq = fmaf(v, v, localSumSq);
    }

    localSumSq = moeWarpReduceSum(localSumSq);
    const int warpId = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) sWarpSum[warpId] = localSumSq;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total += sWarpSum[w];
        sInvRms = rsqrtf(total / static_cast<float>(D) + eps);
    }
    __syncthreads();

    const float invRms = sInvRms;
    uint32_t localMax = 0u;
    for (LongType d = tid; d < D; d += blockDim.x) {
        const float v = useSmemCache ? sRow[d] : moeLoadFloat(xBuf, xTypeCode, rowBase + d);
        const float wv = moeLoadFloat(wBuf, wTypeCode, wRowBase + d);
        const float y = v * invRms * wv;
        hcStoreFloatAndAmax<kEmitAmax>(outBuf, outTypeCode, rowBase + d, y, localMax);
    }

    if constexpr (kEmitAmax) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const uint32_t other = __shfl_xor_sync(0xffffffffu, localMax, offset);
            if (other > localMax) localMax = other;
        }
        __shared__ uint32_t sWarpMax[8];
        if (lane == 0) sWarpMax[warpId] = localMax;
        __syncthreads();
        if (tid == 0) {
            uint32_t bMax = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (sWarpMax[w] > bMax) bMax = sWarpMax[w];
            }
            if (bMax > 0u) atomicMax(amaxOut, bMax);
        }
    }
}

template <typename XnT, typename GateT, typename OutT, bool kEmitAmax>
SD_KERNEL __launch_bounds__(128, 4) void hcGatedMeanVec8Kernel(
    const void* __restrict__ xnBuf,
    const void* __restrict__ gateBuf,
    void* __restrict__ outBuf,
    LongType numTokens, int hc, LongType D,
    uint32_t* __restrict__ amaxOut) {
    const LongType vec8D = D >> 3;
    const LongType vecIdx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool active = (vecIdx < vec8D);
    const LongType dOff = vecIdx * 8;
    const LongType hcD = static_cast<LongType>(hc) * D;
    const float invHc = 1.0f / static_cast<float>(hc);
    uint32_t localMax = 0u;

    for (LongType tok = static_cast<LongType>(blockIdx.y); tok < numTokens; tok += static_cast<LongType>(gridDim.y)) {
        if (active) {
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            const LongType tokInBase = tok * hcD + dOff;
            #pragma unroll 1
            for (int s = 0; s < hc; ++s) {
                float xv[8], gv[8];
                const LongType off = tokInBase + static_cast<LongType>(s) * D;
                hcLoadVec8<XnT>(xnBuf, off, xv);
                hcLoadVec8<GateT>(gateBuf, off, gv);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float sig = 1.0f / (1.0f + expf(-gv[j]));
                    acc[j] = fmaf(xv[j], sig, acc[j]);
                }
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] *= invHc;
            hcStoreVec8<OutT, kEmitAmax>(outBuf, tok * D + dOff, acc, localMax);
        }
    }

    if constexpr (kEmitAmax) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const uint32_t other = __shfl_xor_sync(0xffffffffu, localMax, offset);
            if (other > localMax) localMax = other;
        }
        __shared__ uint32_t sWarpMax[4];
        const int warpId = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        if (lane == 0) sWarpMax[warpId] = localMax;
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t bMax = 0u;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (sWarpMax[w] > bMax) bMax = sWarpMax[w];
            }
            if (bMax > 0u) atomicMax(amaxOut, bMax);
        }
    }
}

template <bool kEmitAmax>
SD_KERNEL __launch_bounds__(256, 4) void hcGatedMeanGenericKernel(
    const void* __restrict__ xnBuf, int xnTypeCode,
    const void* __restrict__ gateBuf, int gateTypeCode,
    void* __restrict__ outBuf, int outTypeCode,
    LongType numTokens, int hc, LongType D,
    uint32_t* __restrict__ amaxOut) {
    const LongType total = numTokens * D;
    const LongType start = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
    const LongType hcD = static_cast<LongType>(hc) * D;
    const float invHc = 1.0f / static_cast<float>(hc);
    uint32_t localMax = 0u;

    for (LongType idx = start; idx < total; idx += step) {
        const LongType tok = idx / D;
        const LongType d = idx - tok * D;
        const LongType inBase = tok * hcD + d;
        float acc = 0.0f;
        for (int s = 0; s < hc; ++s) {
            const LongType off = inBase + static_cast<LongType>(s) * D;
            const float xv = moeLoadFloat(xnBuf, xnTypeCode, off);
            const float gv = moeLoadFloat(gateBuf, gateTypeCode, off);
            acc = fmaf(xv, 1.0f / (1.0f + expf(-gv)), acc);
        }
        const float y = acc * invHc;
        hcStoreFloatAndAmax<kEmitAmax>(outBuf, outTypeCode, idx, y, localMax);
    }

    if constexpr (kEmitAmax) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const uint32_t other = __shfl_xor_sync(0xffffffffu, localMax, offset);
            if (other > localMax) localMax = other;
        }
        __shared__ uint32_t sWarpMax[8];
        const int warpId = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        if (lane == 0) sWarpMax[warpId] = localMax;
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t bMax = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (sWarpMax[w] > bMax) bMax = sWarpMax[w];
            }
            if (bMax > 0u) atomicMax(amaxOut, bMax);
        }
    }
}

template <typename ResT, typename BlkT, typename OutT>
SD_KERNEL __launch_bounds__(128, 4) void hcCombineVec8Kernel(
    const void* __restrict__ resBuf,
    const void* __restrict__ blkBuf,
    const void* __restrict__ injBuf, int injTypeCode,
    void* __restrict__ outBuf,
    LongType numTokens, int hc, LongType D) {
    __shared__ float sInjW[32];
    const LongType vec8D = D >> 3;
    const LongType vecIdx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool active = (vecIdx < vec8D);
    const LongType dOff = vecIdx * 8;
    const LongType hcD = static_cast<LongType>(hc) * D;
    uint32_t dummyMax = 0u;

    for (LongType tok = static_cast<LongType>(blockIdx.y); tok < numTokens; tok += static_cast<LongType>(gridDim.y)) {
        if (hc <= 32) {
            if (static_cast<int>(threadIdx.x) < hc) {
                if (injBuf != nullptr) {
                    const float iv = moeLoadFloat(injBuf, injTypeCode, tok * hc + threadIdx.x);
                    sInjW[threadIdx.x] = 2.0f / (1.0f + expf(-iv));
                } else {
                    sInjW[threadIdx.x] = 1.0f;
                }
            }
            __syncthreads();
        }

        if (active) {
            float bv[8];
            hcLoadVec8<BlkT>(blkBuf, tok * D + dOff, bv);
            const LongType tokResBase = tok * hcD + dOff;
            #pragma unroll 1
            for (int s = 0; s < hc; ++s) {
                float w;
                if (hc <= 32) {
                    w = sInjW[s];
                } else if (injBuf != nullptr) {
                    w = 2.0f / (1.0f + expf(-moeLoadFloat(injBuf, injTypeCode, tok * hc + s)));
                } else {
                    w = 1.0f;
                }
                float rv[8], y[8];
                const LongType off = tokResBase + static_cast<LongType>(s) * D;
                hcLoadVec8<ResT>(resBuf, off, rv);
                #pragma unroll
                for (int j = 0; j < 8; ++j) y[j] = fmaf(w, bv[j], rv[j]);
                hcStoreVec8<OutT, false>(outBuf, off, y, dummyMax);
            }
        }

        if (hc <= 32 && (tok + static_cast<LongType>(gridDim.y) < numTokens)) {
            __syncthreads();
        }
    }
}

SD_KERNEL __launch_bounds__(256, 4) void hcCombineGenericKernel(
    const void* __restrict__ resBuf, int resTypeCode,
    const void* __restrict__ blkBuf, int blkTypeCode,
    const void* __restrict__ injBuf, int injTypeCode,
    void* __restrict__ outBuf, int outTypeCode,
    LongType numTokens, int hc, LongType D) {
    const LongType total = numTokens * D;
    const LongType start = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
    const LongType hcD = static_cast<LongType>(hc) * D;

    for (LongType idx = start; idx < total; idx += step) {
        const LongType tok = idx / D;
        const LongType d = idx - tok * D;
        const float bv = moeLoadFloat(blkBuf, blkTypeCode, idx);
        const LongType resBase = tok * hcD + d;
        for (int s = 0; s < hc; ++s) {
            const float w = (injBuf != nullptr)
                ? (2.0f / (1.0f + expf(-moeLoadFloat(injBuf, injTypeCode, tok * hc + s))))
                : 1.0f;
            const LongType off = resBase + static_cast<LongType>(s) * D;
            const float rv = moeLoadFloat(resBuf, resTypeCode, off);
            moeStoreFloat(outBuf, outTypeCode, off, fmaf(w, bv, rv));
        }
    }
}

void groupedRmsNorm(LaunchContext* context, NDArray* x, NDArray* weight,
                    NDArray* output, int hc, float eps) {
    const LongType hcD = x->sizeAt(-1);
    if (hc <= 0 || hcD <= 0 || (hcD % hc) != 0) return;
    const LongType D = hcD / hc;
    const LongType numTokens = x->lengthOf() / hcD;
    const LongType totalRows = numTokens * hc;
    if (totalRows <= 0) return;

    NDArray::prepareSpecialUse({output}, {x, weight});
    auto* streamPtr = context->getCudaStream();
    cudaStream_t stream = *streamPtr;

    const int xTypeCode = moeFloatTypeCode(x->dataType());
    const int wTypeCode = moeFloatTypeCode(weight->dataType());
    const int outTypeCode = moeFloatTypeCode(output->dataType());

    uint32_t* amaxOut = nullptr;
    if ((outTypeCode == 1 || outTypeCode == 2) && modelOptArmPrecomputedAmax(context, output)) {
        amaxOut = modelOptClaimPrecomputedAmaxWriter(output, static_cast<void*>(streamPtr));
    }

    const bool vec8Eligible =
        (D <= 2048) && ((D & 7) == 0) &&
        (xTypeCode >= 0 && xTypeCode <= 2) && (outTypeCode >= 0 && outTypeCode <= 2) &&
        ((reinterpret_cast<uintptr_t>(x->specialBuffer()) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(output->specialBuffer()) & 15u) == 0u);

    const unsigned int gridRows = static_cast<unsigned int>(totalRows);
    bool launched = false;
    if (vec8Eligible) {
        if (xTypeCode == 2 && outTypeCode == 2) {
            if (amaxOut != nullptr) {
                groupedRmsNormVec8Kernel<bfloat16, bfloat16, true><<<gridRows, 256, 0, stream>>>(
                    x->specialBuffer(), weight->specialBuffer(), wTypeCode, output->specialBuffer(),
                    totalRows, hc, D, eps, amaxOut);
            } else {
                groupedRmsNormVec8Kernel<bfloat16, bfloat16, false><<<gridRows, 256, 0, stream>>>(
                    x->specialBuffer(), weight->specialBuffer(), wTypeCode, output->specialBuffer(),
                    totalRows, hc, D, eps, nullptr);
            }
            launched = true;
        } else if (xTypeCode == 2 && outTypeCode == 0) {
            groupedRmsNormVec8Kernel<bfloat16, float, false><<<gridRows, 256, 0, stream>>>(
                x->specialBuffer(), weight->specialBuffer(), wTypeCode, output->specialBuffer(),
                totalRows, hc, D, eps, nullptr);
            launched = true;
        } else if (xTypeCode == 0 && outTypeCode == 0) {
            groupedRmsNormVec8Kernel<float, float, false><<<gridRows, 256, 0, stream>>>(
                x->specialBuffer(), weight->specialBuffer(), wTypeCode, output->specialBuffer(),
                totalRows, hc, D, eps, nullptr);
            launched = true;
        } else if (xTypeCode == 1 && outTypeCode == 1) {
            if (amaxOut != nullptr) {
                groupedRmsNormVec8Kernel<float16, float16, true><<<gridRows, 256, 0, stream>>>(
                    x->specialBuffer(), weight->specialBuffer(), wTypeCode, output->specialBuffer(),
                    totalRows, hc, D, eps, amaxOut);
            } else {
                groupedRmsNormVec8Kernel<float16, float16, false><<<gridRows, 256, 0, stream>>>(
                    x->specialBuffer(), weight->specialBuffer(), wTypeCode, output->specialBuffer(),
                    totalRows, hc, D, eps, nullptr);
            }
            launched = true;
        } else if (xTypeCode == 1 && outTypeCode == 0) {
            groupedRmsNormVec8Kernel<float16, float, false><<<gridRows, 256, 0, stream>>>(
                x->specialBuffer(), weight->specialBuffer(), wTypeCode, output->specialBuffer(),
                totalRows, hc, D, eps, nullptr);
            launched = true;
        } else if (xTypeCode == 0 && outTypeCode == 2) {
            if (amaxOut != nullptr) {
                groupedRmsNormVec8Kernel<float, bfloat16, true><<<gridRows, 256, 0, stream>>>(
                    x->specialBuffer(), weight->specialBuffer(), wTypeCode, output->specialBuffer(),
                    totalRows, hc, D, eps, amaxOut);
            } else {
                groupedRmsNormVec8Kernel<float, bfloat16, false><<<gridRows, 256, 0, stream>>>(
                    x->specialBuffer(), weight->specialBuffer(), wTypeCode, output->specialBuffer(),
                    totalRows, hc, D, eps, nullptr);
            }
            launched = true;
        }
    }

    if (!launched) {
        const bool useSmemCache = (D <= 8192);
        const size_t smemBytes = useSmemCache ? (static_cast<size_t>(D) * sizeof(float)) : 0;
        if (amaxOut != nullptr) {
            groupedRmsNormGenericKernel<true><<<gridRows, 256, smemBytes, stream>>>(
                x->specialBuffer(), xTypeCode, weight->specialBuffer(), wTypeCode,
                output->specialBuffer(), outTypeCode, totalRows, hc, D, eps, useSmemCache, amaxOut);
        } else {
            groupedRmsNormGenericKernel<false><<<gridRows, 256, smemBytes, stream>>>(
                x->specialBuffer(), xTypeCode, weight->specialBuffer(), wTypeCode,
                output->specialBuffer(), outTypeCode, totalRows, hc, D, eps, useSmemCache, nullptr);
        }
    }

    DebugHelper::checkGlobalErrorCode("groupedRmsNorm failed");
    NDArray::registerSpecialUse({output}, {x, weight});
    if (amaxOut != nullptr) {
        modelOptFinalizePrecomputedAmax(context, output);
    }
}

void hcGatedMean(LaunchContext* context, NDArray* xn, NDArray* gate,
                 NDArray* output, int hc) {
    const LongType hcD = xn->sizeAt(-1);
    if (hc <= 0 || hcD <= 0 || (hcD % hc) != 0) return;
    const LongType D = hcD / hc;
    const LongType numTokens = xn->lengthOf() / hcD;
    if (numTokens <= 0) return;

    NDArray::prepareSpecialUse({output}, {xn, gate});
    auto* streamPtr = context->getCudaStream();
    cudaStream_t stream = *streamPtr;

    const int xnTypeCode = moeFloatTypeCode(xn->dataType());
    const int gateTypeCode = moeFloatTypeCode(gate->dataType());
    const int outTypeCode = moeFloatTypeCode(output->dataType());

    uint32_t* amaxOut = nullptr;
    if ((outTypeCode == 1 || outTypeCode == 2) && modelOptArmPrecomputedAmax(context, output)) {
        amaxOut = modelOptClaimPrecomputedAmaxWriter(output, static_cast<void*>(streamPtr));
    }

    const bool vec8Eligible =
        ((D & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(xn->specialBuffer()) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(gate->specialBuffer()) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(output->specialBuffer()) & 15u) == 0u);

    bool launched = false;
    if (vec8Eligible) {
        const LongType vec8D = D >> 3;
        const dim3 grid(static_cast<unsigned int>((vec8D + 127) / 128),
                        static_cast<unsigned int>(std::min<LongType>(numTokens, 65535)), 1);
        if (xnTypeCode == 2 && gateTypeCode == 0 && outTypeCode == 2) {
            if (amaxOut != nullptr) {
                hcGatedMeanVec8Kernel<bfloat16, float, bfloat16, true><<<grid, 128, 0, stream>>>(
                    xn->specialBuffer(), gate->specialBuffer(), output->specialBuffer(),
                    numTokens, hc, D, amaxOut);
            } else {
                hcGatedMeanVec8Kernel<bfloat16, float, bfloat16, false><<<grid, 128, 0, stream>>>(
                    xn->specialBuffer(), gate->specialBuffer(), output->specialBuffer(),
                    numTokens, hc, D, nullptr);
            }
            launched = true;
        } else if (xnTypeCode == 2 && gateTypeCode == 2 && outTypeCode == 2) {
            if (amaxOut != nullptr) {
                hcGatedMeanVec8Kernel<bfloat16, bfloat16, bfloat16, true><<<grid, 128, 0, stream>>>(
                    xn->specialBuffer(), gate->specialBuffer(), output->specialBuffer(),
                    numTokens, hc, D, amaxOut);
            } else {
                hcGatedMeanVec8Kernel<bfloat16, bfloat16, bfloat16, false><<<grid, 128, 0, stream>>>(
                    xn->specialBuffer(), gate->specialBuffer(), output->specialBuffer(),
                    numTokens, hc, D, nullptr);
            }
            launched = true;
        } else if (xnTypeCode == 0 && gateTypeCode == 0 && outTypeCode == 0) {
            hcGatedMeanVec8Kernel<float, float, float, false><<<grid, 128, 0, stream>>>(
                xn->specialBuffer(), gate->specialBuffer(), output->specialBuffer(),
                numTokens, hc, D, nullptr);
            launched = true;
        } else if (xnTypeCode == 1 && gateTypeCode == 0 && outTypeCode == 1) {
            if (amaxOut != nullptr) {
                hcGatedMeanVec8Kernel<float16, float, float16, true><<<grid, 128, 0, stream>>>(
                    xn->specialBuffer(), gate->specialBuffer(), output->specialBuffer(),
                    numTokens, hc, D, amaxOut);
            } else {
                hcGatedMeanVec8Kernel<float16, float, float16, false><<<grid, 128, 0, stream>>>(
                    xn->specialBuffer(), gate->specialBuffer(), output->specialBuffer(),
                    numTokens, hc, D, nullptr);
            }
            launched = true;
        }
    }

    if (!launched) {
        const LongType total = numTokens * D;
        const unsigned int blocks = static_cast<unsigned int>(std::min<LongType>((total + 255) / 256, 4096));
        if (amaxOut != nullptr) {
            hcGatedMeanGenericKernel<true><<<blocks, 256, 0, stream>>>(
                xn->specialBuffer(), xnTypeCode, gate->specialBuffer(), gateTypeCode,
                output->specialBuffer(), outTypeCode, numTokens, hc, D, amaxOut);
        } else {
            hcGatedMeanGenericKernel<false><<<blocks, 256, 0, stream>>>(
                xn->specialBuffer(), xnTypeCode, gate->specialBuffer(), gateTypeCode,
                output->specialBuffer(), outTypeCode, numTokens, hc, D, nullptr);
        }
    }

    DebugHelper::checkGlobalErrorCode("hcGatedMean failed");
    NDArray::registerSpecialUse({output}, {xn, gate});
    if (amaxOut != nullptr) {
        modelOptFinalizePrecomputedAmax(context, output);
    }
}

void hcCombine(LaunchContext* context, NDArray* residual, NDArray* blockOut,
               NDArray* inject, NDArray* output, int hc) {
    const LongType hcD = residual->sizeAt(-1);
    if (hc <= 0 || hcD <= 0 || (hcD % hc) != 0) return;
    const LongType D = hcD / hc;
    const LongType numTokens = residual->lengthOf() / hcD;
    if (numTokens <= 0) return;

    if (inject != nullptr) {
        NDArray::prepareSpecialUse({output}, {residual, blockOut, inject});
    } else {
        NDArray::prepareSpecialUse({output}, {residual, blockOut});
    }
    auto* streamPtr = context->getCudaStream();
    cudaStream_t stream = *streamPtr;

    const int resTypeCode = moeFloatTypeCode(residual->dataType());
    const int blkTypeCode = moeFloatTypeCode(blockOut->dataType());
    const int injTypeCode = (inject != nullptr) ? moeFloatTypeCode(inject->dataType()) : 0;
    const int outTypeCode = moeFloatTypeCode(output->dataType());
    const void* injPtr = (inject != nullptr) ? inject->specialBuffer() : nullptr;

    const bool vec8Eligible =
        ((D & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(residual->specialBuffer()) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(blockOut->specialBuffer()) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(output->specialBuffer()) & 15u) == 0u);

    bool launched = false;
    if (vec8Eligible) {
        const LongType vec8D = D >> 3;
        const dim3 grid(static_cast<unsigned int>((vec8D + 127) / 128),
                        static_cast<unsigned int>(std::min<LongType>(numTokens, 65535)), 1);
        if (resTypeCode == 2 && blkTypeCode == 2 && outTypeCode == 2) {
            hcCombineVec8Kernel<bfloat16, bfloat16, bfloat16><<<grid, 128, 0, stream>>>(
                residual->specialBuffer(), blockOut->specialBuffer(), injPtr, injTypeCode,
                output->specialBuffer(), numTokens, hc, D);
            launched = true;
        } else if (resTypeCode == 0 && blkTypeCode == 0 && outTypeCode == 0) {
            hcCombineVec8Kernel<float, float, float><<<grid, 128, 0, stream>>>(
                residual->specialBuffer(), blockOut->specialBuffer(), injPtr, injTypeCode,
                output->specialBuffer(), numTokens, hc, D);
            launched = true;
        } else if (resTypeCode == 1 && blkTypeCode == 1 && outTypeCode == 1) {
            hcCombineVec8Kernel<float16, float16, float16><<<grid, 128, 0, stream>>>(
                residual->specialBuffer(), blockOut->specialBuffer(), injPtr, injTypeCode,
                output->specialBuffer(), numTokens, hc, D);
            launched = true;
        } else if (resTypeCode == 2 && blkTypeCode == 0 && outTypeCode == 2) {
            hcCombineVec8Kernel<bfloat16, float, bfloat16><<<grid, 128, 0, stream>>>(
                residual->specialBuffer(), blockOut->specialBuffer(), injPtr, injTypeCode,
                output->specialBuffer(), numTokens, hc, D);
            launched = true;
        }
    }

    if (!launched) {
        const LongType total = numTokens * D;
        const unsigned int blocks = static_cast<unsigned int>(std::min<LongType>((total + 255) / 256, 4096));
        hcCombineGenericKernel<<<blocks, 256, 0, stream>>>(
            residual->specialBuffer(), resTypeCode, blockOut->specialBuffer(), blkTypeCode,
            injPtr, injTypeCode, output->specialBuffer(), outTypeCode, numTokens, hc, D);
    }

    DebugHelper::checkGlobalErrorCode("hcCombine failed");
    if (inject != nullptr) {
        NDArray::registerSpecialUse({output}, {residual, blockOut, inject});
    } else {
        NDArray::registerSpecialUse({output}, {residual, blockOut});
    }
}

// ============================================================================
// Round 181: DFlash2 Block-Diffusion Drafter Kernels
//   - dflashGroupedConv:    [B, S, D], [B, S, taps, G], [taps, D] -> [B, S, D]
//   - dflashCandidateSelect: [B, E, V], [B, E, R], [V, R], [V, R], [B] -> [B, E]
// ============================================================================

SD_KERNEL __launch_bounds__(256, 4) void dflashGroupedConvKernel(
    const void* __restrict__ xBuf, int xTypeCode,
    const void* __restrict__ deltaBuf, int deltaTypeCode,
    const void* __restrict__ baseBuf, int baseTypeCode,
    void* __restrict__ outBuf, int outTypeCode,
    LongType B, LongType S, LongType D,
    int blockSize, int groupSize, int taps) {
    const LongType total = B * S * D;
    const LongType numGroups = D / groupSize;
    for (LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<LongType>(gridDim.x) * blockDim.x) {
        const LongType d = idx % D;
        const LongType bs = idx / D;
        const LongType s = bs % S;
        const LongType b = bs / S;
        const int posInBlock = static_cast<int>(s % blockSize);
        const LongType g = d / groupSize;
        const LongType deltaRow = bs * taps * numGroups;

        float acc = 0.0f;
        const int maxTap = (taps - 1 < posInBlock) ? (taps - 1) : posInBlock;
        for (int t = 0; t <= maxTap; ++t) {
            const float bv = moeLoadFloat(baseBuf, baseTypeCode, static_cast<LongType>(t) * D + d);
            const float dv = moeLoadFloat(deltaBuf, deltaTypeCode, deltaRow + static_cast<LongType>(t) * numGroups + g);
            const float xv = moeLoadFloat(xBuf, xTypeCode, (b * S + (s - t)) * D + d);
            acc += (bv + dv) * xv;
        }
        moeStoreFloat(outBuf, outTypeCode, idx, acc);
    }
}

void dflashGroupedConv(LaunchContext* context,
                       NDArray* x,
                       NDArray* delta,
                       NDArray* base,
                       NDArray* output,
                       int blockSize,
                       int groupSize,
                       int taps) {
    const LongType B = x->sizeAt(0);
    const LongType S = x->sizeAt(1);
    const LongType D = x->sizeAt(2);
    if (B <= 0 || S <= 0 || D <= 0 || blockSize <= 0 || groupSize <= 0 || taps <= 0) return;

    NDArray::prepareSpecialUse({output}, {x, delta, base});
    cudaStream_t stream = *(context->getCudaStream());
    const LongType total = B * S * D;
    const unsigned int blocks = static_cast<unsigned int>(std::min<LongType>((total + 255) / 256, 4096));
    dflashGroupedConvKernel<<<blocks, 256, 0, stream>>>(
        x->specialBuffer(), moeFloatTypeCode(x->dataType()),
        delta->specialBuffer(), moeFloatTypeCode(delta->dataType()),
        base->specialBuffer(), moeFloatTypeCode(base->dataType()),
        output->specialBuffer(), moeFloatTypeCode(output->dataType()),
        B, S, D, blockSize, groupSize, taps);
    DebugHelper::checkGlobalErrorCode("dflashGroupedConv failed");
    NDArray::registerSpecialUse({output}, {x, delta, base});
}

// Stage 1: Exact warp-ballot top-K extraction across vocabulary splits.
// Grid: (numSplits, B * E, 1), Block: 256 (8 warps).
// SMEM: 8 warps * 64 * (4 + 8) = 6144 bytes -> high occupancy, STACK:0 LOCAL:0.
static constexpr int DFLASH_TOPK_MAX_K = 64;
static constexpr int DFLASH_TOPK_WARPS = 8;

SD_KERNEL __launch_bounds__(256, 4) void dflashTopKSplitKernel(
    const void* __restrict__ logitsBuf, int logitsTypeCode,
    float* __restrict__ partialVals,
    LongType* __restrict__ partialIds,
    LongType V, int K, int numSplits) {
    __shared__ float sVal[DFLASH_TOPK_WARPS][DFLASH_TOPK_MAX_K];
    __shared__ LongType sId[DFLASH_TOPK_WARPS][DFLASH_TOPK_MAX_K];

    const int tid = static_cast<int>(threadIdx.x);
    const int warpId = tid >> 5;
    const int lane = tid & 31;
    const int sp = static_cast<int>(blockIdx.x);
    const LongType row = static_cast<LongType>(blockIdx.y);

    for (int k = lane; k < K; k += 32) {
        sVal[warpId][k] = -1e38f;
        sId[warpId][k] = 0;
    }
    __syncwarp();

    const LongType splitSize = (V + numSplits - 1) / numSplits;
    const LongType spStart = static_cast<LongType>(sp) * splitSize;
    const LongType spEnd = (spStart + splitSize < V) ? (spStart + splitSize) : V;
    const LongType spLen = (spEnd > spStart) ? (spEnd - spStart) : 0;
    const LongType warpChunk = (spLen + DFLASH_TOPK_WARPS - 1) / DFLASH_TOPK_WARPS;
    const LongType wStart = spStart + static_cast<LongType>(warpId) * warpChunk;
    const LongType wEnd = (wStart + warpChunk < spEnd) ? (wStart + warpChunk) : spEnd;

    const LongType rowBase = row * V;
    float warpMin = -1e38f;

    for (LongType base = wStart; base < wEnd; base += 32) {
        const LongType v = base + lane;
        const float val = (v < wEnd) ? moeLoadFloat(logitsBuf, logitsTypeCode, rowBase + v) : -1e38f;
        unsigned int mask = __ballot_sync(0xFFFFFFFFu, (v < wEnd) && (val > warpMin));
        while (mask != 0u) {
            const int srcLane = __ffs(mask) - 1;
            mask &= ~(1u << srcLane);
            const float candVal = __shfl_sync(0xFFFFFFFFu, val, srcLane);
            const LongType candId = base + srcLane;
            if (lane == 0 && candVal > sVal[warpId][K - 1]) {
                int pos = K - 1;
                while (pos > 0 && (candVal > sVal[warpId][pos - 1]
                                   || (candVal == sVal[warpId][pos - 1] && candId < sId[warpId][pos - 1]))) {
                    sVal[warpId][pos] = sVal[warpId][pos - 1];
                    sId[warpId][pos] = sId[warpId][pos - 1];
                    --pos;
                }
                sVal[warpId][pos] = candVal;
                sId[warpId][pos] = candId;
            }
            warpMin = __shfl_sync(0xFFFFFFFFu, sVal[warpId][K - 1], 0);
        }
    }
    __syncthreads();

    // Merge 8 warps' sorted top-K lists in SMEM into K winners using 1 warp per output?
    // Total candidates = 8 * K <= 512. Use parallel CTA argmax K times (K <= 64, tiny & exact).
    const LongType outBase = (row * numSplits + sp) * K;
    const int totalCand = DFLASH_TOPK_WARPS * K;
    __shared__ float sBestVal[DFLASH_TOPK_WARPS];
    __shared__ int sBestPos[DFLASH_TOPK_WARPS];

    for (int outK = 0; outK < K; ++outK) {
        float bestV = -1e38f;
        int bestP = -1;
        for (int i = tid; i < totalCand; i += 256) {
            const int w = i / K;
            const int j = i - w * K;
            const float v = sVal[w][j];
            if (v > bestV || (v == bestV && bestP >= 0 && sId[w][j] < sId[bestP / K][bestP % K])) {
                bestV = v;
                bestP = i;
            }
        }
        // Warp reduce
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, bestV, off);
            const int op = __shfl_down_sync(0xFFFFFFFFu, bestP, off);
            if (ov > bestV || (ov == bestV && op >= 0 && (bestP < 0 || sId[op / K][op % K] < sId[bestP / K][bestP % K]))) {
                bestV = ov;
                bestP = op;
            }
        }
        if (lane == 0) {
            sBestVal[warpId] = bestV;
            sBestPos[warpId] = bestP;
        }
        __syncthreads();
        if (tid == 0) {
            float gV = -1e38f;
            int gP = -1;
            for (int w = 0; w < DFLASH_TOPK_WARPS; ++w) {
                const float ov = sBestVal[w];
                const int op = sBestPos[w];
                if (ov > gV || (ov == gV && op >= 0 && (gP < 0 || sId[op / K][op % K] < sId[gP / K][gP % K]))) {
                    gV = ov;
                    gP = op;
                }
            }
            if (gP >= 0) {
                const int gw = gP / K;
                const int gj = gP - gw * K;
                partialVals[outBase + outK] = gV;
                partialIds[outBase + outK] = sId[gw][gj];
                sVal[gw][gj] = -1e38f;
            } else {
                partialVals[outBase + outK] = -1e38f;
                partialIds[outBase + outK] = 0;
            }
        }
        __syncthreads();
    }
}

// Stage 2: Merge numSplits * K partial candidates per row into final K candidates + unary transform
// (+ optional draft vocabulary shortlist remapping).
// Grid: (B * E, 1, 1), Block: 256 (8 warps).
SD_KERNEL __launch_bounds__(256, 4) void dflashTopKMergeKernel(
    float* __restrict__ partialVals,
    const LongType* __restrict__ partialIds,
    float* __restrict__ candVals,
    LongType* __restrict__ candIds,
    const void* __restrict__ shortlistBuf,
    bool shortlistIsInt64,
    LongType VFull,
    int K, int KStride, int numSplits,
    float outputMultiplier, float softcap) {
    const LongType row = static_cast<LongType>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warpId = tid >> 5;
    const int lane = tid & 31;
    const int totalCand = numSplits * K;
    const LongType inBase = row * totalCand;
    const LongType outBase = row * KStride;

    __shared__ float sBestVal[DFLASH_TOPK_WARPS];
    __shared__ int sBestPos[DFLASH_TOPK_WARPS];

    for (int outK = 0; outK < K; ++outK) {
        float bestV = -1e38f;
        int bestP = -1;
        for (int i = tid; i < totalCand; i += 256) {
            const float v = partialVals[inBase + i];
            if (v > bestV || (v == bestV && bestP >= 0 && partialIds[inBase + i] < partialIds[inBase + bestP])) {
                bestV = v;
                bestP = i;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, bestV, off);
            const int op = __shfl_down_sync(0xFFFFFFFFu, bestP, off);
            if (ov > bestV || (ov == bestV && op >= 0 && (bestP < 0 || partialIds[inBase + op] < partialIds[inBase + bestP]))) {
                bestV = ov;
                bestP = op;
            }
        }
        if (lane == 0) {
            sBestVal[warpId] = bestV;
            sBestPos[warpId] = bestP;
        }
        __syncthreads();
        if (tid == 0) {
            float gV = -1e38f;
            int gP = -1;
            for (int w = 0; w < DFLASH_TOPK_WARPS; ++w) {
                const float ov = sBestVal[w];
                const int op = sBestPos[w];
                if (ov > gV || (ov == gV && op >= 0 && (gP < 0 || partialIds[inBase + op] < partialIds[inBase + gP]))) {
                    gV = ov;
                    gP = op;
                }
            }
            if (gP >= 0) {
                float u = gV;
                if (outputMultiplier != 1.0f) u *= outputMultiplier;
                if (softcap > 0.0f) u = tanhf(u / softcap) * softcap;
                LongType tok = partialIds[inBase + gP];
                if (shortlistBuf != nullptr) {
                    tok = moeLoadIndex(shortlistBuf, shortlistIsInt64, tok);
                    if (tok < 0 || tok >= VFull) tok = 0;
                }
                candVals[outBase + outK] = u;
                candIds[outBase + outK] = tok;
                partialVals[inBase + gP] = -1e38f;
            } else {
                candVals[outBase + outK] = -1e38f;
                candIds[outBase + outK] = 0;
            }
        }
        __syncthreads();
    }
}

// Stage 2b (MoHP): Fuse MTP top-K candidates with DFlash2 top-K candidates on position 0 (token #1).
// Grid: (B, 1, 1), Block: 256.
SD_KERNEL __launch_bounds__(256, 4) void dflashMohpFusePos0Kernel(
    float* __restrict__ candVals,
    LongType* __restrict__ candIds,
    const float* __restrict__ mtpCandVals,
    const LongType* __restrict__ mtpCandIds,
    const void* __restrict__ logitsBuf, int logitsTypeCode,
    const void* __restrict__ mtpLogitsBuf, int mtpLogitsTypeCode,
    const void* __restrict__ shortlistBuf, bool shortlistIsInt64,
    int* __restrict__ pos0Counts,
    LongType E, LongType VLogits, LongType VFull, LongType VMtp,
    int K, int KStride, int KMtp, int extraMax,
    float outputMultiplier, float softcap,
    float mtpWeight, float mohpSharpness) {
    const LongType b = static_cast<LongType>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ LongType sPoolIds[DFLASH_TOPK_MAX_K];
    __shared__ float sPoolD[DFLASH_TOPK_MAX_K];
    __shared__ float sPoolM[DFLASH_TOPK_MAX_K];
    __shared__ int sEffK;
    __shared__ LongType sSearchTok;
    __shared__ int sFoundCol;

    const LongType candBase = (b * E) * KStride;
    const LongType mtpCandBase = b * KMtp;
    const LongType logBase = (b * E) * VLogits;
    const LongType mtpBase = b * VMtp;

    if (tid == 0) {
        for (int c = 0; c < K; ++c) {
            sPoolIds[c] = candIds[candBase + c];
            sPoolD[c] = candVals[candBase + c];
        }
        sEffK = K;
    }
    __syncthreads();

    // Promote up to extraMax MTP-only candidates into the position-0 candidate pool.
    const float minDVal = candVals[candBase + K - 1];
    const float minMVal = mtpCandVals[mtpCandBase + KMtp - 1];
    int added = 0;
    for (int m = 0; m < KMtp && added < extraMax; ++m) {
        if (tid == 0) {
            sSearchTok = -1;
            const LongType cand = mtpCandIds[mtpCandBase + m];
            if (cand >= 0 && cand < VFull) {
                bool dup = false;
                for (int c = 0; c < sEffK; ++c) {
                    if (sPoolIds[c] == cand) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    sSearchTok = cand;
                    sFoundCol = 0x7FFFFFFF;
                }
            }
        }
        __syncthreads();
        const LongType targetTok = sSearchTok;
        if (targetTok < 0) continue;

        if (shortlistBuf != nullptr) {
            for (LongType col = tid; col < VLogits; col += 256) {
                if (moeLoadIndex(shortlistBuf, shortlistIsInt64, col) == targetTok) {
                    atomicMin(&sFoundCol, static_cast<int>(col));
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            float dVal = minDVal - 2.0f;
            LongType dCol = -1;
            if (shortlistBuf == nullptr) {
                if (targetTok < VLogits) dCol = targetTok;
            } else if (sFoundCol < static_cast<int>(VLogits)) {
                dCol = sFoundCol;
            }
            if (dCol >= 0) {
                float u = moeLoadFloat(logitsBuf, logitsTypeCode, logBase + dCol);
                if (outputMultiplier != 1.0f) u *= outputMultiplier;
                if (softcap > 0.0f) u = tanhf(u / softcap) * softcap;
                dVal = u;
            }
            const int idx = sEffK;
            sPoolIds[idx] = targetTok;
            sPoolD[idx] = dVal;
            sEffK = idx + 1;
        }
        ++added;
        __syncthreads();
    }

    if (tid == 0) {
        const int effK = sEffK;
        float maxD = -1e38f;
        float maxM = -1e38f;
        for (int c = 0; c < effK; ++c) {
            const LongType tok = sPoolIds[c];
            const float mv = (tok >= 0 && tok < VMtp)
                ? moeLoadFloat(mtpLogitsBuf, mtpLogitsTypeCode, mtpBase + tok)
                : (minMVal - 2.0f);
            sPoolM[c] = mv;
            if (sPoolD[c] > maxD) maxD = sPoolD[c];
            if (mv > maxM) maxM = mv;
        }
        float sumD = 0.0f;
        float sumM = 0.0f;
        for (int c = 0; c < effK; ++c) {
            sumD += expf(sPoolD[c] - maxD);
            sumM += expf(sPoolM[c] - maxM);
        }
        const float lseD = maxD + logf(sumD > 0.0f ? sumD : 1.0f);
        const float lseM = maxM + logf(sumM > 0.0f ? sumM : 1.0f);
        const float dWeight = 1.0f - mtpWeight;
        for (int c = 0; c < effK; ++c) {
            const float logPd = sPoolD[c] - lseD;
            const float logPm = sPoolM[c] - lseM;
            candIds[candBase + c] = sPoolIds[c];
            candVals[candBase + c] = mohpSharpness * (dWeight * logPd + mtpWeight * logPm);
        }
        pos0Counts[b] = effK;
    }
}

// Stage 3: Greedy lattice walk across E proposal slots for each batch element b.
// score[e, c] = unary[b, e, c] + sum_{r=0..R-1} (A[pred, r] * projH[b, e, r] * B[candIds[b, e, c], r]).
// Grid: (B, 1, 1), Block: 256 (8 warps).
SD_KERNEL __launch_bounds__(256, 4) void dflashLatticeWalkKernel(
    const float* __restrict__ candVals,
    const LongType* __restrict__ candIds,
    const int* __restrict__ pos0Counts,
    const void* __restrict__ projBuf, int projTypeCode,
    const void* __restrict__ predBuf, int predTypeCode,
    const void* __restrict__ succBuf, int succTypeCode,
    const void* __restrict__ anchorBuf, bool anchorIsInt64,
    LongType* __restrict__ outIds,
    LongType E, LongType VFull, LongType R, int K, int KStride) {
    __shared__ float sScores[DFLASH_TOPK_MAX_K];
    __shared__ LongType sPredTok;

    const LongType b = static_cast<LongType>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warpId = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        LongType anc = moeLoadIndex(anchorBuf, anchorIsInt64, b);
        if (anc < 0 || anc >= VFull) anc = 0;
        sPredTok = anc;
    }
    __syncthreads();

    for (LongType e = 0; e < E; ++e) {
        const LongType row = b * E + e;
        const LongType predTok = sPredTok;
        const LongType predBase = predTok * R;
        const LongType projBase = row * R;
        const LongType candBase = row * KStride;
        const int rowK = (e == 0 && pos0Counts != nullptr) ? pos0Counts[b] : K;

        // 8 warps loop over rowK candidates in stride 8; each warp computes 1 full rank-R dot product!
        for (int c = warpId; c < rowK; c += DFLASH_TOPK_WARPS) {
            const LongType candTok = candIds[candBase + c];
            const LongType succBase = candTok * R;
            float acc = 0.0f;
            for (LongType r = lane; r < R; r += 32) {
                const float a = moeLoadFloat(predBuf, predTypeCode, predBase + r);
                const float h = moeLoadFloat(projBuf, projTypeCode, projBase + r);
                const float s = moeLoadFloat(succBuf, succTypeCode, succBase + r);
                acc += (a * h) * s;
            }
            for (int off = 16; off > 0; off >>= 1) {
                acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
            }
            if (lane == 0) {
                sScores[c] = candVals[candBase + c] + acc;
            }
        }
        __syncthreads();

        if (tid == 0) {
            float bestScore = -1e38f;
            LongType bestTok = candIds[candBase];
            for (int c = 0; c < rowK; ++c) {
                if (sScores[c] > bestScore) {
                    bestScore = sScores[c];
                    bestTok = candIds[candBase + c];
                }
            }
            outIds[row] = bestTok;
            sPredTok = bestTok;
        }
        __syncthreads();
    }
}

void dflashCandidateSelect(LaunchContext* context,
                           NDArray* logits,
                           NDArray* projHidden,
                           NDArray* predCodebook,
                           NDArray* succCodebook,
                           NDArray* anchorIds,
                           NDArray* selectedIds,
                           int topK,
                           float outputMultiplier,
                           float softcap,
                           NDArray* mtpLogits,
                           NDArray* vocabShortlist,
                           float mtpWeight,
                           float mohpSharpness,
                           int mtpExtraCandidates) {
    const LongType B = logits->sizeAt(0);
    const LongType E = logits->sizeAt(1);
    const LongType VLogits = logits->sizeAt(2);
    const LongType VFull = predCodebook->sizeAt(0);
    const LongType R = projHidden->sizeAt(2);
    if (B <= 0 || E <= 0 || VLogits <= 0 || VFull <= 0 || R <= 0 || topK <= 0) return;
    const int K = static_cast<int>(std::min<LongType>(topK, std::min<LongType>(VLogits, DFLASH_TOPK_MAX_K)));
    const bool useMohp = (mtpLogits != nullptr && mtpWeight > 0.0f);
    const LongType VMtp = useMohp ? mtpLogits->sizeAt(mtpLogits->rankOf() - 1) : 0;
    const int extraMax = (useMohp && VMtp > 0) ? std::max(0, std::min(mtpExtraCandidates, DFLASH_TOPK_MAX_K - K)) : 0;
    const int KStride = K + extraMax;
    const int KMtp = (useMohp && VMtp > 0) ? static_cast<int>(std::min<LongType>(K, VMtp)) : 0;

    std::vector<NDArray*> inputs = {logits, projHidden, predCodebook, succCodebook, anchorIds};
    if (mtpLogits != nullptr) inputs.push_back(mtpLogits);
    if (vocabShortlist != nullptr) inputs.push_back(vocabShortlist);
    NDArray::prepareSpecialUse({selectedIds}, inputs);

    cudaStream_t stream = *(context->getCudaStream());
    int deviceId = 0;
    cudaGetDevice(&deviceId);
    cudaStreamCaptureStatus capStatus = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &capStatus) == cudaSuccess
                            && capStatus != cudaStreamCaptureStatusNone);

    const LongType numRows = B * E;
    const int numSplits = (VLogits >= 65536) ? 32 : ((VLogits >= 8192) ? 8 : 1);
    const int mtpSplits = (useMohp && VMtp >= 65536) ? 32 : ((useMohp && VMtp >= 8192) ? 8 : 1);

    auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };
    const size_t partCount = static_cast<size_t>(numRows) * static_cast<size_t>(numSplits) * static_cast<size_t>(K);
    const size_t finalCount = static_cast<size_t>(numRows) * static_cast<size_t>(KStride);
    const size_t partValBytes = align256(partCount * sizeof(float));
    const size_t partIdBytes = align256(partCount * sizeof(LongType));
    const size_t finalValBytes = align256(finalCount * sizeof(float));
    const size_t finalIdBytes = align256(finalCount * sizeof(LongType));

    size_t mtpPartValBytes = 0, mtpPartIdBytes = 0, mtpCandValBytes = 0, mtpCandIdBytes = 0, pos0CountBytes = 0;
    if (useMohp && KMtp > 0) {
        const size_t mpCount = static_cast<size_t>(B) * static_cast<size_t>(mtpSplits) * static_cast<size_t>(KMtp);
        const size_t mcCount = static_cast<size_t>(B) * static_cast<size_t>(KMtp);
        mtpPartValBytes = align256(mpCount * sizeof(float));
        mtpPartIdBytes = align256(mpCount * sizeof(LongType));
        mtpCandValBytes = align256(mcCount * sizeof(float));
        mtpCandIdBytes = align256(mcCount * sizeof(LongType));
        pos0CountBytes = align256(static_cast<size_t>(B) * sizeof(int));
    }
    const size_t totalBytes = partValBytes + partIdBytes + finalValBytes + finalIdBytes
        + mtpPartValBytes + mtpPartIdBytes + mtpCandValBytes + mtpCandIdBytes + pos0CountBytes;

    void* slab = acquireMoeIndexedFfnScratch(deviceId, stream, totalBytes, capturing);
    auto* basePtr = reinterpret_cast<char*>(slab);
    size_t off = 0;
    auto* partialVals = reinterpret_cast<float*>(basePtr + off); off += partValBytes;
    auto* partialIds = reinterpret_cast<LongType*>(basePtr + off); off += partIdBytes;
    auto* candVals = reinterpret_cast<float*>(basePtr + off); off += finalValBytes;
    auto* candIds = reinterpret_cast<LongType*>(basePtr + off); off += finalIdBytes;

    const void* shortlistBuf = vocabShortlist != nullptr ? vocabShortlist->specialBuffer() : nullptr;
    const bool shortlistIsInt64 = vocabShortlist != nullptr && vocabShortlist->dataType() == DataType::INT64;

    dim3 splitGrid(static_cast<unsigned int>(numSplits), static_cast<unsigned int>(numRows), 1);
    dflashTopKSplitKernel<<<splitGrid, 256, 0, stream>>>(
        logits->specialBuffer(), moeFloatTypeCode(logits->dataType()),
        partialVals, partialIds, VLogits, K, numSplits);

    dflashTopKMergeKernel<<<static_cast<unsigned int>(numRows), 256, 0, stream>>>(
        partialVals, partialIds, candVals, candIds,
        shortlistBuf, shortlistIsInt64, VFull,
        K, KStride, numSplits, outputMultiplier, softcap);

    int* pos0Counts = nullptr;
    if (useMohp && KMtp > 0) {
        auto* mtpPartVals = reinterpret_cast<float*>(basePtr + off); off += mtpPartValBytes;
        auto* mtpPartIds = reinterpret_cast<LongType*>(basePtr + off); off += mtpPartIdBytes;
        auto* mtpCandVals = reinterpret_cast<float*>(basePtr + off); off += mtpCandValBytes;
        auto* mtpCandIds = reinterpret_cast<LongType*>(basePtr + off); off += mtpCandIdBytes;
        pos0Counts = reinterpret_cast<int*>(basePtr + off); off += pos0CountBytes;

        dim3 mtpGrid(static_cast<unsigned int>(mtpSplits), static_cast<unsigned int>(B), 1);
        dflashTopKSplitKernel<<<mtpGrid, 256, 0, stream>>>(
            mtpLogits->specialBuffer(), moeFloatTypeCode(mtpLogits->dataType()),
            mtpPartVals, mtpPartIds, VMtp, KMtp, mtpSplits);

        dflashTopKMergeKernel<<<static_cast<unsigned int>(B), 256, 0, stream>>>(
            mtpPartVals, mtpPartIds, mtpCandVals, mtpCandIds,
            nullptr, true, VFull,
            KMtp, KMtp, mtpSplits, 1.0f, 0.0f);

        dflashMohpFusePos0Kernel<<<static_cast<unsigned int>(B), 256, 0, stream>>>(
            candVals, candIds, mtpCandVals, mtpCandIds,
            logits->specialBuffer(), moeFloatTypeCode(logits->dataType()),
            mtpLogits->specialBuffer(), moeFloatTypeCode(mtpLogits->dataType()),
            shortlistBuf, shortlistIsInt64,
            pos0Counts,
            E, VLogits, VFull, VMtp,
            K, KStride, KMtp, extraMax,
            outputMultiplier, softcap,
            mtpWeight, mohpSharpness);
    }

    dflashLatticeWalkKernel<<<static_cast<unsigned int>(B), 256, 0, stream>>>(
        candVals, candIds, pos0Counts,
        projHidden->specialBuffer(), moeFloatTypeCode(projHidden->dataType()),
        predCodebook->specialBuffer(), moeFloatTypeCode(predCodebook->dataType()),
        succCodebook->specialBuffer(), moeFloatTypeCode(succCodebook->dataType()),
        anchorIds->specialBuffer(), anchorIds->dataType() == DataType::INT64,
        reinterpret_cast<LongType*>(selectedIds->specialBuffer()),
        E, VFull, R, K, KStride);

    DebugHelper::checkGlobalErrorCode("dflashCandidateSelect failed");
    NDArray::registerSpecialUse({selectedIds}, inputs);
}

// ============================================================================
// CASPEeR: Calibrated 2-bit LM-head pre-screening + exact sparse rescoring
// ============================================================================
static constexpr int CASPER_HIST_BINS = 1024;
static constexpr int CASPER_SCREEN_WARPS = 8;    // 256 threads/block, 1 vocab row/warp, zero inner barriers
static constexpr int CASPER_TILE_M = 8;

SD_DEVICE SD_INLINE int casperFloatToOrderedInt(float f) {
    const int bits = __float_as_int(f);
    return (bits >= 0) ? bits : (bits ^ 0x7FFFFFFF);
}

SD_DEVICE SD_INLINE float casperOrderedIntToFloat(int ord) {
    const int bits = (ord >= 0) ? ord : (ord ^ 0x7FFFFFFF);
    return __int_as_float(bits);
}

SD_DEVICE SD_INLINE int casperScoreToBin(float val, float rMax, float invWidth) {
    const float delta = rMax - val;
    int bin = (delta <= 0.0f) ? 0 : static_cast<int>(delta * invWidth);
    if (bin >= CASPER_HIST_BINS) bin = CASPER_HIST_BINS - 1;
    return bin;
}

SD_DEVICE SD_INLINE float casperInvBinWidth(float rMax, float rMin) {
    const float span = rMax - rMin;
    return (span > 1e-6f) ? (static_cast<float>(CASPER_HIST_BINS) / span) : 1e6f;
}

// Convert non-FP32 activations [M, K] into contiguous FP32 scratch once (only ~64 KB for M=8, K=2048).
SD_KERNEL void casperCastActToFloatKernel(
    const void* __restrict__ actBuf, int actTypeCode,
    float* __restrict__ actF32, LongType totalElems) {
    const LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
    for (LongType i = idx; i < totalElems; i += stride) {
        actF32[i] = moeLoadFloat(actBuf, actTypeCode, i);
    }
}

// Warp-cooperative exact dot product between FP32 activation row m and weight row v.
// Supports dense [V, K] (exactQuantType < 0) and all GGML block formats (exactQuantType >= 0).
SD_DEVICE SD_INLINE float casperExactDotWarp(
    const float* __restrict__ actF32, LongType m,
    const void* __restrict__ exactBuf, int exactQuantType, int exactTypeCode,
    LongType v, LongType K, int epb, int bpb, int lane) {
    const float* actRow = actF32 + m * K;
    float acc = 0.0f;
    if (exactQuantType < 0) {
        const LongType wBase = v * K;
        if (exactTypeCode == 0) {
            const float* wF = reinterpret_cast<const float*>(exactBuf) + wBase;
            for (LongType k = lane; k < K; k += 32) {
                acc = fmaf(__ldg(&actRow[k]), __ldg(&wF[k]), acc);
            }
        } else {
            for (LongType k = lane; k < K; k += 32) {
                const float w = moeLoadFloat(exactBuf, exactTypeCode, wBase + k);
                acc = fmaf(__ldg(&actRow[k]), w, acc);
            }
        }
    } else if (exactQuantType == 4) {
        // Fast inline Q8_0 decode (32 elements / 34 bytes per block: 2B fp16 scale + 32 int8 quants).
        const LongType blocksPerRow = K >> 5;
        const auto* rowBytes = reinterpret_cast<const uint8_t*>(exactBuf) + v * blocksPerRow * 34;
        for (LongType blk = 0; blk < blocksPerRow; ++blk) {
            const uint8_t* blkPtr = rowBytes + blk * 34;
            const uint16_t dBits = static_cast<uint16_t>(__ldg(&blkPtr[0]))
                                 | (static_cast<uint16_t>(__ldg(&blkPtr[1])) << 8);
            const float scale = __half2float(__ushort_as_half(dBits));
            const int8_t q = static_cast<int8_t>(__ldg(&blkPtr[2 + lane]));
            acc = fmaf(__ldg(&actRow[(blk << 5) + lane]), scale * static_cast<float>(q), acc);
        }
    } else {
        const LongType blocksPerRow = K / epb;
        const auto* rowBytes = reinterpret_cast<const uint8_t*>(exactBuf) + v * blocksPerRow * bpb;
        for (LongType blk = 0; blk < blocksPerRow; ++blk) {
            const uint8_t* blkPtr = rowBytes + blk * bpb;
            const LongType kBase = blk * epb;
            for (int j = lane; j < epb; j += 32) {
                const float w = moeDecodeGgmlElem(blkPtr, exactQuantType, j);
                acc = fmaf(__ldg(&actRow[kBase + j]), w, acc);
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    return acc;
}

// Stage 1: Barrier-free persistent-grid coarse 2-bit projection.
// - Templated on TILE_M (1 for single-token decode, 8 for speculative/batched decode)
// - Fast path (groupSize == 128 && K % 512 == 0): 128-byte coalesced uint32_t packed weight loads
//   (4 groups = 512 weights per warp instruction) + coalesced 32-group metadata preload
// - Zero __syncthreads() inside vocab/group loops; block-reduced per-row max/min at epilogue
// Grid: (min(ceil(V / 8), 2048), ceil(M / TILE_M), 1), Block: 256 (8 warps).
template <int TILE_M>
SD_KERNEL __launch_bounds__(256, 4) void casper2BitScreenKernel(
    const float* __restrict__ actF32,
    const uint8_t* __restrict__ packed2Buf,
    const void* __restrict__ metaBuf, int metaTypeCode,
    const void* __restrict__ boundsBuf, int boundsTypeCode,
    float* __restrict__ coarseOut,
    int* __restrict__ rowMaxInt,
    int* __restrict__ rowMinInt,
    LongType M, LongType V, LongType K, int groupSize, float margin) {
    __shared__ float sBlockMax[CASPER_SCREEN_WARPS][TILE_M];
    __shared__ float sBlockMin[CASPER_SCREEN_WARPS][TILE_M];

    const int tid = static_cast<int>(threadIdx.x);
    const int warpId = tid >> 5;
    const int lane = tid & 31;

    const LongType mBase = static_cast<LongType>(blockIdx.y) * TILE_M;
    const int tileM = (TILE_M == 1)
        ? 1
        : static_cast<int>((M - mBase) < TILE_M ? (M - mBase) : TILE_M);
    if (mBase >= M || tileM <= 0) return;

    const LongType numGroups = K / groupSize;
    const LongType rowPackedBytes = K >> 2;
    const LongType vStride = static_cast<LongType>(gridDim.x) * CASPER_SCREEN_WARPS;
    const float4* actF4 = reinterpret_cast<const float4*>(actF32);
    const float2* actF2 = reinterpret_cast<const float2*>(actF32);
    const LongType k4 = K >> 2;
    const LongType k2 = K >> 1;
    const bool fastVec512 = (groupSize == 128) && ((K & 511) == 0);

    float localMax[TILE_M];
    float localMin[TILE_M];
    #pragma unroll
    for (int tm = 0; tm < TILE_M; ++tm) {
        localMax[tm] = -1e38f;
        localMin[tm] = 1e38f;
    }

    for (LongType v = static_cast<LongType>(blockIdx.x) * CASPER_SCREEN_WARPS + warpId; v < V; v += vStride) {
        const uint8_t* pRow = packed2Buf + v * rowPackedBytes;
        const LongType metaRowBase = v * numGroups * 2;

        float acc[TILE_M];
        #pragma unroll
        for (int tm = 0; tm < TILE_M; ++tm) acc[tm] = 0.0f;

        if (TILE_M == 1 && fastVec512) {
            // Single-token fast path: 128-byte coalesced uint32_t loads (4 groups = 512 weights/iter).
            // Lanes 0..7 -> group c*4+0, 8..15 -> c*4+1, 16..23 -> c*4+2, 24..31 -> c*4+3.
            const uint32_t* pRowU32 = reinterpret_cast<const uint32_t*>(pRow);
            const LongType numChunks = K >> 9;
            float myS = 0.0f, myZ = 0.0f;
            for (LongType chunk = 0; chunk < numChunks; ++chunk) {
                if ((chunk & 7) == 0) {
                    const LongType gIdx = (chunk << 2) + lane;
                    if (gIdx < numGroups) {
                        if (metaTypeCode == 1) {
                            const __half2 h2 = __ldg(reinterpret_cast<const __half2*>(metaBuf) + v * numGroups + gIdx);
                            const float2 f2 = __half22float2(h2);
                            myS = f2.x;
                            myZ = f2.y;
                        } else if (metaTypeCode == 0) {
                            const float2 f2 = __ldg(reinterpret_cast<const float2*>(metaBuf) + v * numGroups + gIdx);
                            myS = f2.x;
                            myZ = f2.y;
                        } else {
                            myS = moeLoadFloat(metaBuf, metaTypeCode, metaRowBase + gIdx * 2);
                            myZ = moeLoadFloat(metaBuf, metaTypeCode, metaRowBase + gIdx * 2 + 1);
                        }
                    }
                }
                const int metaLane = (static_cast<int>(chunk & 7) << 2) + (lane >> 3);
                const float s = __shfl_sync(0xFFFFFFFFu, myS, metaLane);
                const float z = __shfl_sync(0xFFFFFFFFu, myZ, metaLane);

                const uint32_t p4 = __ldg(&pRowU32[chunk * 32 + lane]);
                const LongType base4 = chunk * 128 + static_cast<LongType>(lane) * 4;

                #pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const uint32_t pb = (p4 >> (bi * 8)) & 0xFFu;
                    const float w0 = fmaf(s, static_cast<float>(pb & 3u), z);
                    const float w1 = fmaf(s, static_cast<float>((pb >> 2) & 3u), z);
                    const float w2 = fmaf(s, static_cast<float>((pb >> 4) & 3u), z);
                    const float w3 = fmaf(s, static_cast<float>((pb >> 6) & 3u), z);
                    const float4 a = __ldg(&actF4[mBase * k4 + base4 + bi]);
                    acc[0] = fmaf(a.x, w0, acc[0]);
                    acc[0] = fmaf(a.y, w1, acc[0]);
                    acc[0] = fmaf(a.z, w2, acc[0]);
                    acc[0] = fmaf(a.w, w3, acc[0]);
                }
            }
        } else if (groupSize == 128) {
            // Multi-row path: coalesced 32-group metadata preload + 100% coalesced float4 activation loads.
            float myS = 0.0f, myZ = 0.0f;
            #pragma unroll 4
            for (LongType g = 0; g < numGroups; ++g) {
                if ((g & 31) == 0) {
                    const LongType gIdx = g + lane;
                    if (gIdx < numGroups) {
                        if (metaTypeCode == 1) {
                            const __half2 h2 = __ldg(reinterpret_cast<const __half2*>(metaBuf) + v * numGroups + gIdx);
                            const float2 f2 = __half22float2(h2);
                            myS = f2.x;
                            myZ = f2.y;
                        } else if (metaTypeCode == 0) {
                            const float2 f2 = __ldg(reinterpret_cast<const float2*>(metaBuf) + v * numGroups + gIdx);
                            myS = f2.x;
                            myZ = f2.y;
                        } else {
                            myS = moeLoadFloat(metaBuf, metaTypeCode, metaRowBase + gIdx * 2);
                            myZ = moeLoadFloat(metaBuf, metaTypeCode, metaRowBase + gIdx * 2 + 1);
                        }
                    }
                }
                const float s = __shfl_sync(0xFFFFFFFFu, myS, static_cast<int>(g & 31));
                const float z = __shfl_sync(0xFFFFFFFFu, myZ, static_cast<int>(g & 31));

                const uint8_t p = __ldg(&pRow[g * 32 + lane]);
                const float w0 = fmaf(s, static_cast<float>(p & 3u), z);
                const float w1 = fmaf(s, static_cast<float>((p >> 2) & 3u), z);
                const float w2 = fmaf(s, static_cast<float>((p >> 4) & 3u), z);
                const float w3 = fmaf(s, static_cast<float>((p >> 6) & 3u), z);

                const LongType g4 = g * 32 + lane;
                #pragma unroll
                for (int tm = 0; tm < TILE_M; ++tm) {
                    if (TILE_M == 1 || tm < tileM) {
                        const float4 a = __ldg(&actF4[(mBase + tm) * k4 + g4]);
                        acc[tm] = fmaf(a.x, w0, acc[tm]);
                        acc[tm] = fmaf(a.y, w1, acc[tm]);
                        acc[tm] = fmaf(a.z, w2, acc[tm]);
                        acc[tm] = fmaf(a.w, w3, acc[tm]);
                    }
                }
            }
        } else {
            // groupSize == 64: 32 lanes * 2 elements = 64 elements
            const int shift = (lane & 1) << 2;
            for (LongType g = 0; g < numGroups; ++g) {
                float s = 0.0f, z = 0.0f;
                if (lane == 0) {
                    if (metaTypeCode == 1) {
                        const __half2 h2 = __ldg(reinterpret_cast<const __half2*>(metaBuf) + v * numGroups + g);
                        const float2 f2 = __half22float2(h2);
                        s = f2.x;
                        z = f2.y;
                    } else if (metaTypeCode == 0) {
                        const float2 f2 = __ldg(reinterpret_cast<const float2*>(metaBuf) + v * numGroups + g);
                        s = f2.x;
                        z = f2.y;
                    } else {
                        s = moeLoadFloat(metaBuf, metaTypeCode, metaRowBase + g * 2);
                        z = moeLoadFloat(metaBuf, metaTypeCode, metaRowBase + g * 2 + 1);
                    }
                }
                s = __shfl_sync(0xFFFFFFFFu, s, 0);
                z = __shfl_sync(0xFFFFFFFFu, z, 0);

                const uint8_t p = __ldg(&pRow[g * 16 + (lane >> 1)]);
                const float w0 = fmaf(s, static_cast<float>((p >> shift) & 3u), z);
                const float w1 = fmaf(s, static_cast<float>((p >> (shift + 2)) & 3u), z);

                const LongType g2 = g * 32 + lane;
                #pragma unroll
                for (int tm = 0; tm < TILE_M; ++tm) {
                    if (TILE_M == 1 || tm < tileM) {
                        const float2 a = __ldg(&actF2[(mBase + tm) * k2 + g2]);
                        acc[tm] = fmaf(a.x, w0, acc[tm]);
                        acc[tm] = fmaf(a.y, w1, acc[tm]);
                    }
                }
            }
        }

        const float bShift = (boundsBuf != nullptr) ? moeLoadFloat(boundsBuf, boundsTypeCode, v) : margin;
        #pragma unroll
        for (int tm = 0; tm < TILE_M; ++tm) {
            if (TILE_M == 1 || tm < tileM) {
                float val = acc[tm];
                for (int off = 16; off > 0; off >>= 1) {
                    val += __shfl_down_sync(0xFFFFFFFFu, val, off);
                }
                if (lane == 0) {
                    val += bShift;
                    coarseOut[(mBase + tm) * V + v] = val;
                    localMax[tm] = fmaxf(localMax[tm], val);
                    localMin[tm] = fminf(localMin[tm], val);
                }
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int tm = 0; tm < TILE_M; ++tm) {
            sBlockMax[warpId][tm] = localMax[tm];
            sBlockMin[warpId][tm] = localMin[tm];
        }
    }
    __syncthreads();

    if (tid < tileM) {
        float bMax = -1e38f;
        float bMin = 1e38f;
        #pragma unroll
        for (int w = 0; w < CASPER_SCREEN_WARPS; ++w) {
            bMax = fmaxf(bMax, sBlockMax[w][tid]);
            bMin = fminf(bMin, sBlockMin[w][tid]);
        }
        if (bMax >= bMin) {
            sd::gpu::atomicMaxAgent(&rowMaxInt[mBase + tid], casperFloatToOrderedInt(bMax));
            sd::gpu::atomicMinAgent(&rowMinInt[mBase + tid], casperFloatToOrderedInt(bMin));
        }
    }
}

// Stage 2: 1024-bin dynamic-range shared-memory histogram over [rowMin[m], rowMax[m]].
// Grid: (min(ceil(V / 256), 256), M, 1), Block: 256.
SD_KERNEL __launch_bounds__(256, 4) void casperHistogramKernel(
    const float* __restrict__ coarse,
    const int* __restrict__ rowMaxInt,
    const int* __restrict__ rowMinInt,
    uint32_t* __restrict__ globalBins,
    LongType V) {
    __shared__ uint32_t sBins[CASPER_HIST_BINS];
    const int tid = static_cast<int>(threadIdx.x);
    for (int b = tid; b < CASPER_HIST_BINS; b += 256) sBins[b] = 0u;
    __syncthreads();

    const LongType m = static_cast<LongType>(blockIdx.y);
    const float rMax = casperOrderedIntToFloat(rowMaxInt[m]);
    const float rMin = casperOrderedIntToFloat(rowMinInt[m]);
    const float invWidth = casperInvBinWidth(rMax, rMin);
    const LongType base = m * V;
    const LongType stride = static_cast<LongType>(gridDim.x) * 256;

    for (LongType v = static_cast<LongType>(blockIdx.x) * 256 + tid; v < V; v += stride) {
        const int bin = casperScoreToBin(__ldg(&coarse[base + v]), rMax, invWidth);
        atomicAdd(&sBins[bin], 1u);
    }
    __syncthreads();

    uint32_t* dst = globalBins + m * CASPER_HIST_BINS;
    for (int b = tid; b < CASPER_HIST_BINS; b += 256) {
        const uint32_t c = sBins[b];
        if (c > 0u) sd::gpu::atomicAddAgent(&dst[b], c);
    }
}

// Stage 3: Choose per-row inclusive max bin so exact candidate count <= capacity (else mark overflow).
// Grid: (ceil(M / 256), 1, 1), Block: 256.
SD_KERNEL void casperThresholdKernel(
    const uint32_t* __restrict__ globalBins,
    int* __restrict__ maxBinOut,
    uint32_t* __restrict__ overflow,
    LongType M, int capacity) {
    const LongType m = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (m >= M) return;

    const uint32_t* bins = globalBins + m * CASPER_HIST_BINS;
    if (bins[0] > static_cast<uint32_t>(capacity)) {
        overflow[m] = 1u;
        maxBinOut[m] = -1;
        return;
    }
    uint32_t cum = 0u;
    int lastBin = 0;
    for (int b = 0; b < CASPER_HIST_BINS; ++b) {
        if (cum + bins[b] <= static_cast<uint32_t>(capacity)) {
            cum += bins[b];
            lastBin = b;
        } else {
            break;
        }
    }
    overflow[m] = 0u;
    maxBinOut[m] = lastBin;
}

// Stage 4: Fill output with negFloor and gather candidate IDs passing bin <= maxBin[m] via warp ballot.
// Grid: (min(ceil(V / 256), 256), M, 1), Block: 256.
SD_KERNEL __launch_bounds__(256, 4) void casperGatherAndMaskKernel(
    const float* __restrict__ coarse,
    const int* __restrict__ rowMaxInt,
    const int* __restrict__ rowMinInt,
    const int* __restrict__ maxBinIn,
    uint32_t* __restrict__ overflow,
    uint32_t* __restrict__ counts,
    int* __restrict__ candIds,
    void* __restrict__ outBuf, int outTypeCode,
    LongType V, int capacity, float negFloor) {
    const LongType m = static_cast<LongType>(blockIdx.y);
    const bool ovf = (overflow[m] != 0u);
    const int maxBin = maxBinIn[m];
    const float rMax = casperOrderedIntToFloat(rowMaxInt[m]);
    const float rMin = casperOrderedIntToFloat(rowMinInt[m]);
    const float invWidth = casperInvBinWidth(rMax, rMin);
    const LongType base = m * V;
    const LongType stride = static_cast<LongType>(gridDim.x) * 256;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    int* rowCands = candIds + m * capacity;
    float* outF = (outTypeCode == 0) ? (reinterpret_cast<float*>(outBuf) + base) : nullptr;

    for (LongType vBase = static_cast<LongType>(blockIdx.x) * 256; vBase < V; vBase += stride) {
        const LongType v = vBase + threadIdx.x;
        bool keep = false;
        if (v < V) {
            if (outF != nullptr) {
                outF[v] = negFloor;
            } else {
                moeStoreFloat(outBuf, outTypeCode, base + v, negFloor);
            }
            if (!ovf && maxBin >= 0) {
                const int bin = casperScoreToBin(__ldg(&coarse[base + v]), rMax, invWidth);
                keep = (bin <= maxBin);
            }
        }
        const unsigned int mask = __ballot_sync(0xFFFFFFFFu, keep);
        if (mask != 0u) {
            const int leader = __ffs(mask) - 1;
            uint32_t baseIdx = 0u;
            if (lane == leader) {
                baseIdx = sd::gpu::atomicAddAgent(&counts[m], static_cast<uint32_t>(__popc(mask)));
            }
            baseIdx = __shfl_sync(0xFFFFFFFFu, baseIdx, leader);
            if (keep) {
                const uint32_t laneOff = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
                const uint32_t idx = baseIdx + laneOff;
                if (idx < static_cast<uint32_t>(capacity)) {
                    rowCands[idx] = static_cast<int>(v);
                } else {
                    sd::gpu::atomicExchAgent(&overflow[m], 1u);
                }
            }
        }
    }
}

// Stage 5: Sparse exact rescore — 4 warps/block (128 threads), 1 warp per surviving candidate c < counts[m].
// Grid: (ceil(capacity / 4), M, 1), Block: 128.
SD_KERNEL __launch_bounds__(128, 4) void casperExactRescoreKernel(
    const float* __restrict__ actF32,
    const void* __restrict__ exactBuf, int exactQuantType, int exactTypeCode,
    const uint32_t* __restrict__ overflow,
    const uint32_t* __restrict__ counts,
    const int* __restrict__ candIds,
    void* __restrict__ outBuf, int outTypeCode,
    LongType V, LongType K, int capacity, int epb, int bpb) {
    const LongType m = static_cast<LongType>(blockIdx.y);
    if (overflow[m] != 0u) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warpId = tid >> 5;
    const int lane = tid & 31;
    const uint32_t c = static_cast<uint32_t>(blockIdx.x) * 4u + static_cast<uint32_t>(warpId);
    if (c >= counts[m]) return;

    const LongType v = static_cast<LongType>(candIds[m * capacity + c]);
    const float exactVal = casperExactDotWarp(
        actF32, m, exactBuf, exactQuantType, exactTypeCode, v, K, epb, bpb, lane);
    if (lane == 0) {
        moeStoreFloat(outBuf, outTypeCode, m * V + v, exactVal);
    }
}

// Stage 6 (zero-host-sync safety fallback): Persistent grid; no-op in ~4us when overflow[m] == 0.
// Grid: (min(ceil(V / 4), 512), M, 1), Block: 128 (4 warps).
SD_KERNEL __launch_bounds__(128, 4) void casperExactFullRowKernel(
    const float* __restrict__ actF32,
    const void* __restrict__ exactBuf, int exactQuantType, int exactTypeCode,
    const uint32_t* __restrict__ overflow,
    void* __restrict__ outBuf, int outTypeCode,
    LongType V, LongType K, int epb, int bpb) {
    const LongType m = static_cast<LongType>(blockIdx.y);
    if (overflow != nullptr && overflow[m] == 0u) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warpId = tid >> 5;
    const int lane = tid & 31;
    const LongType stride = static_cast<LongType>(gridDim.x) * 4;
    for (LongType v = static_cast<LongType>(blockIdx.x) * 4 + warpId; v < V; v += stride) {
        const float exactVal = casperExactDotWarp(
            actF32, m, exactBuf, exactQuantType, exactTypeCode, v, K, epb, bpb, lane);
        if (lane == 0) {
            moeStoreFloat(outBuf, outTypeCode, m * V + v, exactVal);
        }
    }
}

SD_KERNEL void casperInitScratchKernel(
    int* __restrict__ rowMaxInt,
    int* __restrict__ rowMinInt,
    int* __restrict__ maxBinOut,
    uint32_t* __restrict__ globalBins,
    uint32_t* __restrict__ counts,
    uint32_t* __restrict__ overflow,
    LongType M) {
    const LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < M) {
        rowMaxInt[idx] = casperFloatToOrderedInt(-1e38f);
        rowMinInt[idx] = casperFloatToOrderedInt(1e38f);
        maxBinOut[idx] = -1;
        counts[idx] = 0u;
        overflow[idx] = 0u;
    }
    const LongType totalBins = M * CASPER_HIST_BINS;
    for (LongType i = idx; i < totalBins; i += static_cast<LongType>(gridDim.x) * blockDim.x) {
        globalBins[i] = 0u;
    }
}

void casperLmHead(LaunchContext* context,
                  NDArray* activations,
                  NDArray* exactWeights,
                  NDArray* packed2Bit,
                  NDArray* groupMeta,
                  NDArray* rowBounds,
                  NDArray* output,
                  int exactQuantType,
                  LongType V,
                  LongType K,
                  int groupSize,
                  int capacity,
                  int maxScreenRows,
                  float margin) {
    const LongType M = (activations->rankOf() == 2)
        ? activations->sizeAt(0)
        : (activations->sizeAt(0) * activations->sizeAt(1));
    if (M <= 0 || V <= 0 || K <= 0) return;

    cudaStream_t stream = *(context->getCudaStream());
    int deviceId = 0;
    cudaGetDevice(&deviceId);
    cudaStreamCaptureStatus capStatus = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &capStatus) == cudaSuccess
                            && capStatus != cudaStreamCaptureStatusNone);
    auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };

    // Exact full fallback when M exceeds screening row budget or capacity covers full vocab.
    if (M > maxScreenRows || capacity >= V) {
        if (exactQuantType >= 0) {
            ggmlQMatMul(context, activations, exactWeights, output, exactQuantType, V, K);
            return;
        }
        NDArray::prepareSpecialUse({output}, {activations, exactWeights});
        const int actCode = moeFloatTypeCode(activations->dataType());
        const float* actF32 = nullptr;
        if (actCode == 0) {
            actF32 = reinterpret_cast<const float*>(activations->specialBuffer());
        } else {
            const size_t actBytes = align256(static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(float));
            auto* actTmp = reinterpret_cast<float*>(acquireMoeIndexedFfnScratch(deviceId, stream, actBytes, capturing));
            const LongType totalElems = M * K;
            const unsigned int castBlocks = static_cast<unsigned int>(std::min<LongType>((totalElems + 255) / 256, 256));
            casperCastActToFloatKernel<<<castBlocks, 256, 0, stream>>>(
                activations->specialBuffer(), actCode, actTmp, totalElems);
            actF32 = actTmp;
        }
        const unsigned int fbBlocksX = static_cast<unsigned int>(std::min<LongType>((V + 3) / 4, 512));
        dim3 grid(fbBlocksX, static_cast<unsigned int>(M), 1);
        casperExactFullRowKernel<<<grid, 128, 0, stream>>>(
            actF32,
            exactWeights->specialBuffer(), -1, moeFloatTypeCode(exactWeights->dataType()),
            nullptr,
            output->specialBuffer(), moeFloatTypeCode(output->dataType()),
            V, K, 1, 1);
        DebugHelper::checkGlobalErrorCode("casperLmHead full fallback failed");
        NDArray::registerSpecialUse({output}, {activations, exactWeights});
        return;
    }

    std::vector<NDArray*> inputs = {activations, exactWeights, packed2Bit, groupMeta};
    if (rowBounds != nullptr) inputs.push_back(rowBounds);
    NDArray::prepareSpecialUse({output}, inputs);

    const int actCode = moeFloatTypeCode(activations->dataType());
    const size_t actTmpBytes = (actCode == 0) ? 0u : align256(static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(float));
    const size_t coarseBytes = align256(static_cast<size_t>(M) * static_cast<size_t>(V) * sizeof(float));
    const size_t maxBytes = align256(static_cast<size_t>(M) * sizeof(int));
    const size_t minBytes = align256(static_cast<size_t>(M) * sizeof(int));
    const size_t maxBinBytes = align256(static_cast<size_t>(M) * sizeof(int));
    const size_t binsBytes = align256(static_cast<size_t>(M) * CASPER_HIST_BINS * sizeof(uint32_t));
    const size_t countBytes = align256(static_cast<size_t>(M) * sizeof(uint32_t));
    const size_t ovfBytes = align256(static_cast<size_t>(M) * sizeof(uint32_t));
    const size_t candBytes = align256(static_cast<size_t>(M) * static_cast<size_t>(capacity) * sizeof(int));
    const size_t totalBytes = actTmpBytes + coarseBytes + maxBytes + minBytes + maxBinBytes + binsBytes + countBytes + ovfBytes + candBytes;

    void* slab = acquireMoeIndexedFfnScratch(deviceId, stream, totalBytes, capturing);
    auto* basePtr = reinterpret_cast<char*>(slab);
    size_t off = 0;
    const float* actF32 = nullptr;
    if (actCode == 0) {
        actF32 = reinterpret_cast<const float*>(activations->specialBuffer());
    } else {
        auto* actTmp = reinterpret_cast<float*>(basePtr + off); off += actTmpBytes;
        const LongType totalElems = M * K;
        const unsigned int castBlocks = static_cast<unsigned int>(std::min<LongType>((totalElems + 255) / 256, 256));
        casperCastActToFloatKernel<<<castBlocks, 256, 0, stream>>>(
            activations->specialBuffer(), actCode, actTmp, totalElems);
        actF32 = actTmp;
    }
    auto* coarse = reinterpret_cast<float*>(basePtr + off); off += coarseBytes;
    auto* rowMaxInt = reinterpret_cast<int*>(basePtr + off); off += maxBytes;
    auto* rowMinInt = reinterpret_cast<int*>(basePtr + off); off += minBytes;
    auto* maxBinArr = reinterpret_cast<int*>(basePtr + off); off += maxBinBytes;
    auto* globalBins = reinterpret_cast<uint32_t*>(basePtr + off); off += binsBytes;
    auto* counts = reinterpret_cast<uint32_t*>(basePtr + off); off += countBytes;
    auto* overflow = reinterpret_cast<uint32_t*>(basePtr + off); off += ovfBytes;
    auto* candIds = reinterpret_cast<int*>(basePtr + off); off += candBytes;

    const int exactCode = (exactQuantType < 0) ? moeFloatTypeCode(exactWeights->dataType()) : 0;
    const int metaCode = moeFloatTypeCode(groupMeta->dataType());
    const int boundsCode = rowBounds != nullptr ? moeFloatTypeCode(rowBounds->dataType()) : 0;
    const int outCode = moeFloatTypeCode(output->dataType());
    const float negFloor = (output->dataType() == DataType::HALF) ? -60000.0f : -1e30f;
    const int epb = (exactQuantType >= 0) ? kernelspec::ggml::blockElements(exactQuantType) : 1;
    const int bpb = (exactQuantType >= 0) ? kernelspec::ggml::blockBytes(exactQuantType) : 1;

    // Init scratch
    const unsigned int initBlocks = static_cast<unsigned int>(std::min<LongType>((M * CASPER_HIST_BINS + 255) / 256, 64));
    casperInitScratchKernel<<<initBlocks, 256, 0, stream>>>(
        rowMaxInt, rowMinInt, maxBinArr, globalBins, counts, overflow, M);

    // Stage 1: Barrier-free persistent-grid coarse 2-bit screen + block-reduced row max/min
    const unsigned int screenBlocksX = static_cast<unsigned int>(
        std::min<LongType>((V + CASPER_SCREEN_WARPS - 1) / CASPER_SCREEN_WARPS, 2048));
    if (M == 1) {
        dim3 screenGrid(screenBlocksX, 1, 1);
        casper2BitScreenKernel<1><<<screenGrid, 256, 0, stream>>>(
            actF32,
            reinterpret_cast<const uint8_t*>(packed2Bit->specialBuffer()),
            groupMeta->specialBuffer(), metaCode,
            rowBounds != nullptr ? rowBounds->specialBuffer() : nullptr, boundsCode,
            coarse, rowMaxInt, rowMinInt, M, V, K, groupSize, margin);
    } else {
        dim3 screenGrid(screenBlocksX,
                        static_cast<unsigned int>((M + CASPER_TILE_M - 1) / CASPER_TILE_M), 1);
        casper2BitScreenKernel<CASPER_TILE_M><<<screenGrid, 256, 0, stream>>>(
            actF32,
            reinterpret_cast<const uint8_t*>(packed2Bit->specialBuffer()),
            groupMeta->specialBuffer(), metaCode,
            rowBounds != nullptr ? rowBounds->specialBuffer() : nullptr, boundsCode,
            coarse, rowMaxInt, rowMinInt, M, V, K, groupSize, margin);
    }

    // Stage 2: Per-row 1024-bin dynamic-range histogram over [rowMin, rowMax]
    const unsigned int histBlocksX = static_cast<unsigned int>(std::min<LongType>((V + 255) / 256, 256));
    dim3 histGrid(histBlocksX, static_cast<unsigned int>(M), 1);
    casperHistogramKernel<<<histGrid, 256, 0, stream>>>(coarse, rowMaxInt, rowMinInt, globalBins, V);

    // Stage 3: Per-row exact bin cutoff
    casperThresholdKernel<<<static_cast<unsigned int>((M + 255) / 256), 256, 0, stream>>>(
        globalBins, maxBinArr, overflow, M, capacity);

    // Stage 4: Fill output floor + warp-ballot gather candidate IDs
    const unsigned int gatherBlocksX = static_cast<unsigned int>(std::min<LongType>((V + 255) / 256, 256));
    dim3 gatherGrid(gatherBlocksX, static_cast<unsigned int>(M), 1);
    casperGatherAndMaskKernel<<<gatherGrid, 256, 0, stream>>>(
        coarse, rowMaxInt, rowMinInt, maxBinArr, overflow, counts, candIds,
        output->specialBuffer(), outCode, V, capacity, negFloor);

    // Stage 5: Sparse exact rescore for surviving <= capacity candidates (4 warps/block)
    dim3 rescoreGrid(static_cast<unsigned int>((capacity + 3) / 4), static_cast<unsigned int>(M), 1);
    casperExactRescoreKernel<<<rescoreGrid, 128, 0, stream>>>(
        actF32,
        exactWeights->specialBuffer(), exactQuantType, exactCode,
        overflow, counts, candIds,
        output->specialBuffer(), outCode, V, K, capacity, epb, bpb);

    // Stage 6: Zero-sync on-device fallback for any overflow row (persistent grid)
    const unsigned int ovfBlocksX = static_cast<unsigned int>(std::min<LongType>((V + 3) / 4, 512));
    dim3 ovfGrid(ovfBlocksX, static_cast<unsigned int>(M), 1);
    casperExactFullRowKernel<<<ovfGrid, 128, 0, stream>>>(
        actF32,
        exactWeights->specialBuffer(), exactQuantType, exactCode,
        overflow,
        output->specialBuffer(), outCode, V, K, epb, bpb);

    DebugHelper::checkGlobalErrorCode("casperLmHead failed");
    NDArray::registerSpecialUse({output}, inputs);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
