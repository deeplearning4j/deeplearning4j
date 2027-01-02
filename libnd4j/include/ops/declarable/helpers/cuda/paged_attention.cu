/* ******************************************************************************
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
// @author Adam Gibson
//
// CUDA kernels for paged attention with block-based KV cache.
//

#include <ops/declarable/helpers/paged_attention.h>
#include <helpers/PointersManager.h>
#include <helpers/DebugHelper.h>
#include <graph/gpu/CapturedDeviceScratch.h>
#include <helpers/MmulHelper.h>
#include <execution/cuda/LaunchDims.h>
#include <array/NDArrayFactory.h>
#include <system/type_boilerplate.h>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cfloat>
#include <string>
#include <type_traits>

namespace sd {
namespace ops {
namespace helpers {

// ──────────────────────────────────────────────────────────────────────────────
// Kernel: Paged attention decode (single new token per sequence)
//
// Each thread block handles one (batch, head) pair.
// Iterates over blocks in the page table, loads K/V from the block pool,
// computes attention scores, and produces the output.
//
// This is optimized for the decode case: query seqLen = 1.
// For prefill (seqLen > 1), use standard FlashAttention with dense KV.
// ──────────────────────────────────────────────────────────────────────────────

// Compile-time block-size contract shared by __launch_bounds__ and the reduction scratch. The
// host picks the actual block size from the occupancy API, which honours this bound.
static constexpr int kPagedAttentionMaxThreads = 256;

// Accumulator type: double when T=double for precision, float otherwise.
template <typename T>
struct AccType { using type = float; };
template <>
struct AccType<double> { using type = double; };

// NaN-propagating max at AccT's own precision (fmaxf for float, fmax for double) —
// matches the existing float contract exactly while staying correct for double.
template <typename AccT>
SD_DEVICE SD_INLINE AccT pagedMax(AccT a, AccT b);
template <>
SD_DEVICE SD_INLINE float pagedMax<float>(float a, float b) { return fmaxf(a, b); }
template <>
SD_DEVICE SD_INLINE double pagedMax<double>(double a, double b) { return fmax(a, b); }

// Softmax exponent on a max-subtracted (<=0) score: __expf matches the existing
// float/half contract (bounded argument keeps the normalized weights within a
// few ulp of eager); double uses the unclamped device exp at full precision so
// the double accumulation path is not silently narrowed back to float just to
// exponentiate.
template <typename AccT>
SD_DEVICE SD_INLINE AccT pagedSoftmaxExp(AccT x);
template <>
SD_DEVICE SD_INLINE float pagedSoftmaxExp<float>(float x) { return __expf(x); }
template <>
SD_DEVICE SD_INLINE double pagedSoftmaxExp<double>(double x) { return exp(x); }

// Block-wide reduction of one partial per thread, for ANY blockDim.x <= kPagedAttentionMaxThreads
// (not only powers of two). Every thread returns the reduced value.
template <bool IsMax, typename AccT>
static SD_DEVICE AccT pagedBlockReduce(AccT* reduction, AccT value) {
    const int tid = threadIdx.x;
    reduction[tid] = value;
    __syncthreads();
    for (int active = blockDim.x; active > 1;) {
        const int half = (active + 1) / 2;
        if (tid < active - half) {
            const AccT other = reduction[tid + half];
            reduction[tid] = IsMax ? pagedMax<AccT>(reduction[tid], other) : reduction[tid] + other;
        }
        __syncthreads();
        active = half;
    }
    const AccT result = reduction[0];
    __syncthreads();  // reduction[] is reused by the next call
    return result;
}

template <typename AccT>
static SD_DEVICE SD_INLINE AccT pagedWarpAllReduceSum(AccT val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

// ──────────────────────────────────────────────────────────────────────────────
// Fast-path Kernel: Warp-coalesced Online-Softmax (FlashDecoding) Paged Decode
//
// Each warp processes one KV position at a time with 32-lane coalesced loads
// across headDim, keeping running (max, sum, acc[]) in registers with ZERO
// scores[maxCtxLen] materialization and ZERO global scratch allocation.
// Supports any headDim <= 32 * MaxDPerLane (256) and any warp-multiple blockDim.x.
// ──────────────────────────────────────────────────────────────────────────────
static constexpr int kPagedOnlineMaxDPerLane = 8;  // up to headDim = 256
static constexpr int kPagedOnlineMaxHeadDim = 32 * kPagedOnlineMaxDPerLane;

template <typename T>
static SD_KERNEL __launch_bounds__(kPagedAttentionMaxThreads, 2) void pagedAttentionDecodeOnlineKernel(
    const T* __restrict__ query,          // [batch, 1, numHeads, headDim]
    const T* __restrict__ keyPool,        // [numBlocks, blockSize, numKvHeads, headDim]
    const T* __restrict__ valuePool,      // [numBlocks, blockSize, numKvHeads, headDim]
    const int* __restrict__ pageTables,   // [batch, maxBlocksPerSeq]
    const int* __restrict__ contextLens,  // [batch]
    T* __restrict__ output,               // [batch, 1, numHeads, headDim]
    int numHeads,
    int numKvHeads,
    int headDim,
    int blockSize,
    int maxBlocksPerSeq,
    int numBlocks,
    typename AccType<T>::type scale) {

    const int batchIdx = blockIdx.x;
    const int headIdx = blockIdx.y;
    const int tid = threadIdx.x;
    const int warpId = tid >> 5;
    const int lane = tid & 31;
    const int numWarps = blockDim.x >> 5;

    const int kvHeadIdx = (numKvHeads > 0 && numKvHeads < numHeads)
        ? (headIdx * numKvHeads / numHeads)
        : headIdx;

    const LongType outOffset = (static_cast<LongType>(batchIdx) * numHeads + headIdx) * headDim;
    const int maxCtxLen = maxBlocksPerSeq * blockSize;
    int ctxLen = contextLens[batchIdx];
    if (ctxLen > maxCtxLen) ctxLen = maxCtxLen;
    if (ctxLen <= 0) {
        for (int d = tid; d < headDim; d += blockDim.x) output[outOffset + d] = static_cast<T>(0.0f);
        return;
    }

    using AccT = typename AccType<T>::type;

    // Shared memory layout (size independent of ctxLen):
    //   qAcc[headDim]
    //   warpOut[numWarps * headDim]
    //   warpMaxArr[numWarps]
    //   warpSumArr[numWarps]
    extern __shared__ char smem[];
    AccT* qAcc = reinterpret_cast<AccT*>(smem);
    AccT* warpOut = qAcc + headDim;
    AccT* warpMaxArr = warpOut + static_cast<LongType>(numWarps) * headDim;
    AccT* warpSumArr = warpMaxArr + numWarps;

    for (int d = tid; d < headDim; d += blockDim.x) {
        qAcc[d] = static_cast<AccT>(query[outOffset + d]);
    }
    __syncthreads();

    AccT m = static_cast<AccT>(-FLT_MAX);
    AccT l = static_cast<AccT>(0);
    AccT acc[kPagedOnlineMaxDPerLane];
#pragma unroll
    for (int k = 0; k < kPagedOnlineMaxDPerLane; ++k) {
        acc[k] = static_cast<AccT>(0);
    }

    const int* bPageTable = pageTables + static_cast<LongType>(batchIdx) * maxBlocksPerSeq;
    const LongType kvHeadStride = static_cast<LongType>(headDim);
    const LongType slotStride = static_cast<LongType>(numKvHeads) * kvHeadStride;
    const LongType blockStride = static_cast<LongType>(blockSize) * slotStride;
    const LongType kvHeadOffset = static_cast<LongType>(kvHeadIdx) * kvHeadStride;

    for (int pos = warpId; pos < ctxLen; pos += numWarps) {
        const int logicalBlock = pos / blockSize;
        const int offsetInBlock = pos - logicalBlock * blockSize;
        const int physicalBlock = bPageTable[logicalBlock];
        if (physicalBlock < 0 || physicalBlock >= numBlocks) {
            continue;
        }

        const LongType kvOffset =
            static_cast<LongType>(physicalBlock) * blockStride +
            static_cast<LongType>(offsetInBlock) * slotStride +
            kvHeadOffset;
        const T* kPtr = keyPool + kvOffset;
        AccT dot = static_cast<AccT>(0);
#pragma unroll
        for (int k = 0; k < kPagedOnlineMaxDPerLane; ++k) {
            const int d = lane + (k << 5);
            if (d < headDim) {
                dot += qAcc[d] * static_cast<AccT>(kPtr[d]);
            }
        }
        dot = pagedWarpAllReduceSum<AccT>(dot);
        const AccT score = dot * scale;

        const bool first = (l == static_cast<AccT>(0));
        const AccT newMax = first ? score : pagedMax<AccT>(m, score);
        const AccT rescale = first
            ? static_cast<AccT>(0)
            : (m == newMax ? static_cast<AccT>(1) : pagedSoftmaxExp<AccT>(m - newMax));
        const AccT weight = (score == newMax && score == score)
            ? static_cast<AccT>(1)
            : pagedSoftmaxExp<AccT>(score - newMax);
        l = l * rescale + weight;
        m = newMax;

        const T* vPtr = valuePool + kvOffset;
#pragma unroll
        for (int k = 0; k < kPagedOnlineMaxDPerLane; ++k) {
            const int d = lane + (k << 5);
            if (d < headDim) {
                acc[k] = acc[k] * rescale + weight * static_cast<AccT>(vPtr[d]);
            }
        }
    }

    if (lane == 0) {
        warpMaxArr[warpId] = m;
        warpSumArr[warpId] = l;
    }
    AccT* myOut = warpOut + static_cast<LongType>(warpId) * headDim;
#pragma unroll
    for (int k = 0; k < kPagedOnlineMaxDPerLane; ++k) {
        const int d = lane + (k << 5);
        if (d < headDim) {
            myOut[d] = acc[k];
        }
    }
    __syncthreads();

    AccT globalMax = static_cast<AccT>(-FLT_MAX);
    bool anyValid = false;
    for (int w = 0; w < numWarps; ++w) {
        const AccT lw = warpSumArr[w];
        if (lw > static_cast<AccT>(0) || lw != lw) {
            globalMax = anyValid ? pagedMax<AccT>(globalMax, warpMaxArr[w]) : warpMaxArr[w];
            anyValid = true;
        }
    }
    if (!anyValid) {
        for (int d = tid; d < headDim; d += blockDim.x) {
            output[outOffset + d] = static_cast<T>(0.0f);
        }
        return;
    }

    AccT totalSum = static_cast<AccT>(0);
    for (int w = 0; w < numWarps; ++w) {
        const AccT lw = warpSumArr[w];
        if (lw > static_cast<AccT>(0) || lw != lw) {
            const AccT mw = warpMaxArr[w];
            const AccT scaleW = (mw == globalMax && mw == mw)
                ? static_cast<AccT>(1)
                : pagedSoftmaxExp<AccT>(mw - globalMax);
            totalSum += lw * scaleW;
        }
    }
    const AccT invTotal = static_cast<AccT>(1) / (totalSum + static_cast<AccT>(1e-8));
    for (int d = tid; d < headDim; d += blockDim.x) {
        AccT merged = static_cast<AccT>(0);
        for (int w = 0; w < numWarps; ++w) {
            const AccT lw = warpSumArr[w];
            if (lw > static_cast<AccT>(0) || lw != lw) {
                const AccT mw = warpMaxArr[w];
                const AccT scaleW = (mw == globalMax && mw == mw)
                    ? static_cast<AccT>(1)
                    : pagedSoftmaxExp<AccT>(mw - globalMax);
                merged += warpOut[static_cast<LongType>(w) * headDim + d] * scaleW;
            }
        }
        output[outOffset + d] = static_cast<T>(merged * invTotal);
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// Split-KV FlashDecoding Paged Attention (2-stage: saturates all SMs on long
// contexts with small batch sizes, e.g. B=1, numHeads=32 on 128-SM GPUs)
// ──────────────────────────────────────────────────────────────────────────────
template <typename T>
static SD_KERNEL __launch_bounds__(kPagedAttentionMaxThreads, 2) void pagedAttentionDecodeSplitKernel(
    const T* __restrict__ query,
    const T* __restrict__ keyPool,
    const T* __restrict__ valuePool,
    const int* __restrict__ pageTables,
    const int* __restrict__ contextLens,
    typename AccType<T>::type* __restrict__ partialOut,   // [batch, numHeads, numSplits, headDim]
    typename AccType<T>::type* __restrict__ partialMax,   // [batch, numHeads, numSplits]
    typename AccType<T>::type* __restrict__ partialSum,   // [batch, numHeads, numSplits]
    int numHeads,
    int numKvHeads,
    int headDim,
    int blockSize,
    int maxBlocksPerSeq,
    int numBlocks,
    int numSplits,
    typename AccType<T>::type scale) {

    using AccT = typename AccType<T>::type;

    const int batchIdx = blockIdx.x;
    const int headIdx = blockIdx.y;
    const int splitIdx = blockIdx.z;
    const int tid = threadIdx.x;
    const int warpId = tid >> 5;
    const int lane = tid & 31;
    const int numWarps = blockDim.x >> 5;

    const LongType splitSlot = (static_cast<LongType>(batchIdx) * numHeads + headIdx) * numSplits + splitIdx;
    const LongType partialOutOffset = splitSlot * headDim;

    const int maxCtxLen = maxBlocksPerSeq * blockSize;
    int ctxLen = contextLens[batchIdx];
    if (ctxLen > maxCtxLen) ctxLen = maxCtxLen;

    const int splitSize = ctxLen > 0 ? ((ctxLen + numSplits - 1) / numSplits) : 0;
    const int splitStart = splitIdx * splitSize;
    const int splitEnd = (splitStart + splitSize < ctxLen) ? (splitStart + splitSize) : ctxLen;

    if (ctxLen <= 0 || splitStart >= splitEnd) {
        if (tid == 0) {
            partialMax[splitSlot] = static_cast<AccT>(-FLT_MAX);
            partialSum[splitSlot] = static_cast<AccT>(0);
        }
        return;
    }

    const int kvHeadIdx = (numKvHeads > 0 && numKvHeads < numHeads)
        ? (headIdx * numKvHeads / numHeads)
        : headIdx;
    const LongType qOffset = (static_cast<LongType>(batchIdx) * numHeads + headIdx) * headDim;

    extern __shared__ char smem[];
    AccT* qAcc = reinterpret_cast<AccT*>(smem);
    AccT* warpOut = qAcc + headDim;
    AccT* warpMaxArr = warpOut + static_cast<LongType>(numWarps) * headDim;
    AccT* warpSumArr = warpMaxArr + numWarps;

    for (int d = tid; d < headDim; d += blockDim.x) {
        qAcc[d] = static_cast<AccT>(query[qOffset + d]);
    }
    __syncthreads();

    AccT m = static_cast<AccT>(-FLT_MAX);
    AccT l = static_cast<AccT>(0);
    AccT acc[kPagedOnlineMaxDPerLane];
#pragma unroll
    for (int k = 0; k < kPagedOnlineMaxDPerLane; ++k) {
        acc[k] = static_cast<AccT>(0);
    }

    const int* bPageTable = pageTables + static_cast<LongType>(batchIdx) * maxBlocksPerSeq;
    const LongType kvHeadStride = static_cast<LongType>(headDim);
    const LongType slotStride = static_cast<LongType>(numKvHeads) * kvHeadStride;
    const LongType blockStride = static_cast<LongType>(blockSize) * slotStride;
    const LongType kvHeadOffset = static_cast<LongType>(kvHeadIdx) * kvHeadStride;

    for (int pos = splitStart + warpId; pos < splitEnd; pos += numWarps) {
        const int logicalBlock = pos / blockSize;
        const int offsetInBlock = pos - logicalBlock * blockSize;
        const int physicalBlock = bPageTable[logicalBlock];
        if (physicalBlock < 0 || physicalBlock >= numBlocks) {
            continue;
        }

        const LongType kvOffset =
            static_cast<LongType>(physicalBlock) * blockStride +
            static_cast<LongType>(offsetInBlock) * slotStride +
            kvHeadOffset;
        const T* kPtr = keyPool + kvOffset;
        AccT dot = static_cast<AccT>(0);
#pragma unroll
        for (int k = 0; k < kPagedOnlineMaxDPerLane; ++k) {
            const int d = lane + (k << 5);
            if (d < headDim) {
                dot += qAcc[d] * static_cast<AccT>(kPtr[d]);
            }
        }
        dot = pagedWarpAllReduceSum<AccT>(dot);
        const AccT score = dot * scale;

        const bool first = (l == static_cast<AccT>(0));
        const AccT newMax = first ? score : pagedMax<AccT>(m, score);
        const AccT rescale = first
            ? static_cast<AccT>(0)
            : (m == newMax ? static_cast<AccT>(1) : pagedSoftmaxExp<AccT>(m - newMax));
        const AccT weight = (score == newMax && score == score)
            ? static_cast<AccT>(1)
            : pagedSoftmaxExp<AccT>(score - newMax);
        l = l * rescale + weight;
        m = newMax;

        const T* vPtr = valuePool + kvOffset;
#pragma unroll
        for (int k = 0; k < kPagedOnlineMaxDPerLane; ++k) {
            const int d = lane + (k << 5);
            if (d < headDim) {
                acc[k] = acc[k] * rescale + weight * static_cast<AccT>(vPtr[d]);
            }
        }
    }

    if (lane == 0) {
        warpMaxArr[warpId] = m;
        warpSumArr[warpId] = l;
    }
    AccT* myOut = warpOut + static_cast<LongType>(warpId) * headDim;
#pragma unroll
    for (int k = 0; k < kPagedOnlineMaxDPerLane; ++k) {
        const int d = lane + (k << 5);
        if (d < headDim) {
            myOut[d] = acc[k];
        }
    }
    __syncthreads();

    AccT splitMax = static_cast<AccT>(-FLT_MAX);
    bool anyValid = false;
    for (int w = 0; w < numWarps; ++w) {
        const AccT lw = warpSumArr[w];
        if (lw > static_cast<AccT>(0) || lw != lw) {
            splitMax = anyValid ? pagedMax<AccT>(splitMax, warpMaxArr[w]) : warpMaxArr[w];
            anyValid = true;
        }
    }
    if (!anyValid) {
        if (tid == 0) {
            partialMax[splitSlot] = static_cast<AccT>(-FLT_MAX);
            partialSum[splitSlot] = static_cast<AccT>(0);
        }
        return;
    }

    AccT splitSum = static_cast<AccT>(0);
    for (int w = 0; w < numWarps; ++w) {
        const AccT lw = warpSumArr[w];
        if (lw > static_cast<AccT>(0) || lw != lw) {
            const AccT mw = warpMaxArr[w];
            const AccT scaleW = (mw == splitMax && mw == mw)
                ? static_cast<AccT>(1)
                : pagedSoftmaxExp<AccT>(mw - splitMax);
            splitSum += lw * scaleW;
        }
    }
    if (tid == 0) {
        partialMax[splitSlot] = splitMax;
        partialSum[splitSlot] = splitSum;
    }
    for (int d = tid; d < headDim; d += blockDim.x) {
        AccT merged = static_cast<AccT>(0);
        for (int w = 0; w < numWarps; ++w) {
            const AccT lw = warpSumArr[w];
            if (lw > static_cast<AccT>(0) || lw != lw) {
                const AccT mw = warpMaxArr[w];
                const AccT scaleW = (mw == splitMax && mw == mw)
                    ? static_cast<AccT>(1)
                    : pagedSoftmaxExp<AccT>(mw - splitMax);
                merged += warpOut[static_cast<LongType>(w) * headDim + d] * scaleW;
            }
        }
        partialOut[partialOutOffset + d] = merged;
    }
}

template <typename T>
static SD_KERNEL __launch_bounds__(kPagedAttentionMaxThreads, 2) void pagedAttentionSplitCombineKernel(
    const typename AccType<T>::type* __restrict__ partialOut,
    const typename AccType<T>::type* __restrict__ partialMax,
    const typename AccType<T>::type* __restrict__ partialSum,
    T* __restrict__ output,
    int numHeads,
    int headDim,
    int numSplits) {

    using AccT = typename AccType<T>::type;

    const int batchIdx = blockIdx.x;
    const int headIdx = blockIdx.y;
    const int tid = threadIdx.x;
    const LongType bh = static_cast<LongType>(batchIdx) * numHeads + headIdx;
    const LongType baseSplit = bh * numSplits;
    const LongType outOffset = bh * headDim;

    AccT globalMax = static_cast<AccT>(-FLT_MAX);
    bool anyValid = false;
    for (int s = 0; s < numSplits; ++s) {
        const AccT ls = partialSum[baseSplit + s];
        if (ls > static_cast<AccT>(0) || ls != ls) {
            globalMax = anyValid ? pagedMax<AccT>(globalMax, partialMax[baseSplit + s]) : partialMax[baseSplit + s];
            anyValid = true;
        }
    }
    if (!anyValid) {
        for (int d = tid; d < headDim; d += blockDim.x) {
            output[outOffset + d] = static_cast<T>(0.0f);
        }
        return;
    }

    AccT totalSum = static_cast<AccT>(0);
    for (int s = 0; s < numSplits; ++s) {
        const AccT ls = partialSum[baseSplit + s];
        if (ls > static_cast<AccT>(0) || ls != ls) {
            const AccT ms = partialMax[baseSplit + s];
            const AccT scaleS = (ms == globalMax && ms == ms)
                ? static_cast<AccT>(1)
                : pagedSoftmaxExp<AccT>(ms - globalMax);
            totalSum += ls * scaleS;
        }
    }
    const AccT invTotal = static_cast<AccT>(1) / (totalSum + static_cast<AccT>(1e-8));
    for (int d = tid; d < headDim; d += blockDim.x) {
        AccT merged = static_cast<AccT>(0);
        for (int s = 0; s < numSplits; ++s) {
            const AccT ls = partialSum[baseSplit + s];
            if (ls > static_cast<AccT>(0) || ls != ls) {
                const AccT ms = partialMax[baseSplit + s];
                const AccT scaleS = (ms == globalMax && ms == ms)
                    ? static_cast<AccT>(1)
                    : pagedSoftmaxExp<AccT>(ms - globalMax);
                merged += partialOut[(baseSplit + s) * headDim + d] * scaleS;
            }
        }
        output[outOffset + d] = static_cast<T>(merged * invTotal);
    }
}

template <typename T>
static SD_KERNEL __launch_bounds__(kPagedAttentionMaxThreads, 2) void pagedAttentionDecodeKernel(
    const T* __restrict__ query,          // [batch, 1, numHeads, headDim]
    const T* __restrict__ keyPool,        // [numBlocks, blockSize, numKvHeads, headDim]
    const T* __restrict__ valuePool,      // [numBlocks, blockSize, numKvHeads, headDim]
    const int* __restrict__ pageTables,   // [batch, maxBlocksPerSeq]
    const int* __restrict__ contextLens,  // [batch]
    T* __restrict__ output,               // [batch, 1, numHeads, headDim]
    int numHeads,
    int numKvHeads,
    int headDim,
    int blockSize,
    int maxBlocksPerSeq,
    int numBlocks,                        // physical blocks in keyPool / valuePool: a page-table entry at or past it addresses no block
    typename AccType<T>::type scale,
    typename AccType<T>::type* __restrict__ scoresGlobal) {   // [batch, numHeads, maxBlocksPerSeq*blockSize] or null = shared

    // Block assignment: one CUDA block per (batch, queryHead)
    int batchIdx = blockIdx.x;
    int headIdx = blockIdx.y;
    int tid = threadIdx.x;

    // GQA: map query head to KV head
    int kvHeadIdx = (numKvHeads > 0 && numKvHeads < numHeads)
        ? (headIdx * numKvHeads / numHeads)
        : headIdx;

    const int outOffset = ((batchIdx * 1 * numHeads) + headIdx) * headDim;

    // The page table addresses at most maxBlocksPerSeq * blockSize positions; a longer context
    // length would index past the table (and past the scores region).
    const int maxCtxLen = maxBlocksPerSeq * blockSize;
    int ctxLen = contextLens[batchIdx];
    if (ctxLen > maxCtxLen) ctxLen = maxCtxLen;
    if (ctxLen <= 0) {
        // Empty context: the attention output is defined as zero, never left stale.
        for (int d = tid; d < headDim; d += blockDim.x) output[outOffset + d] = static_cast<T>(0.0f);
        return;
    }

    using AccT = typename AccType<T>::type;

    // Load query vector into shared memory
    extern __shared__ char smem[];
    T* qVec = reinterpret_cast<T*>(smem);                        // [headDim]
    // scores live in shared memory right after qVec (first AccT-aligned byte - must match the
    // host-side sizing in launchPagedAttentionDecode), or in the per-(batch, head) global scratch
    // row when the full context does not fit the device's shared memory.
    AccT* scores = scoresGlobal != nullptr
        ? scoresGlobal + (static_cast<LongType>(batchIdx) * numHeads + headIdx) * maxCtxLen
        : reinterpret_cast<AccT*>(smem + ((headDim * sizeof(T) + sizeof(AccT) - 1) & ~(sizeof(AccT) - 1)));

    // Cooperatively load query: query[batchIdx, 0, headIdx, :]
    int qOffset = ((batchIdx * 1 * numHeads) + headIdx) * headDim;
    for (int d = tid; d < headDim; d += blockDim.x) {
        qVec[d] = query[qOffset + d];
    }
    __syncthreads();

    // Phase 1: Compute attention scores for all context positions
    // Iterate through page table blocks
    for (int pos = tid; pos < ctxLen; pos += blockDim.x) {
        int logicalBlock = pos / blockSize;
        int offsetInBlock = pos % blockSize;

        // Look up physical block from page table. An entry that addresses no pool block (negative padding,
        // or an index at/after numBlocks) is an unmapped position: masked out of the softmax, skipped in
        // P.V -- dereferencing it would read past the key/value pools.
        int physicalBlock = pageTables[batchIdx * maxBlocksPerSeq + logicalBlock];
        if (physicalBlock < 0 || physicalBlock >= numBlocks) {
            scores[pos] = static_cast<AccT>(-FLT_MAX);
            continue;
        }

        // Key address: keyPool[physicalBlock, offsetInBlock, kvHeadIdx, :]
        const LongType keyOffset =
            ((static_cast<LongType>(physicalBlock) * blockSize + offsetInBlock) * numKvHeads + kvHeadIdx) * headDim;

        // Dot product: q · k
        AccT score = static_cast<AccT>(0);
        for (int d = 0; d < headDim; d++) {
            score += static_cast<AccT>(qVec[d]) * static_cast<AccT>(keyPool[keyOffset + d]);
        }
        scores[pos] = score * scale;
    }
    __syncthreads();

    // Phase 2: Softmax over scores - block-parallel max and sum (deterministic order for a
    // given block size), each thread normalising the positions it owns.
    __shared__ AccT reduction[kPagedAttentionMaxThreads];

    AccT localMax = static_cast<AccT>(-FLT_MAX);
    for (int i = tid; i < ctxLen; i += blockDim.x) localMax = pagedMax<AccT>(localMax, scores[i]);
    const AccT maxScore = pagedBlockReduce<true>(reduction, localMax);

    AccT localSum = static_cast<AccT>(0);
    for (int i = tid; i < ctxLen; i += blockDim.x) {
        const AccT e = pagedSoftmaxExp<AccT>(scores[i] - maxScore);
        scores[i] = e;
        localSum += e;
    }
    const AccT sumExp = pagedBlockReduce<false>(reduction, localSum);
    const AccT invSum = static_cast<AccT>(1) / (sumExp + static_cast<AccT>(1e-8));
    for (int i = tid; i < ctxLen; i += blockDim.x) scores[i] *= invSum;
    __syncthreads();

    // Phase 3: Weighted sum of values
    // output[batchIdx, 0, headIdx, d] = sum_pos( scores[pos] * V[pos, kvHeadIdx, d] )

    for (int d = tid; d < headDim; d += blockDim.x) {
        AccT acc = static_cast<AccT>(0);
        for (int pos = 0; pos < ctxLen; pos++) {
            int logicalBlock = pos / blockSize;
            int offsetInBlock = pos % blockSize;
            int physicalBlock = pageTables[batchIdx * maxBlocksPerSeq + logicalBlock];
            if (physicalBlock < 0 || physicalBlock >= numBlocks) continue;

            const LongType valOffset =
                ((static_cast<LongType>(physicalBlock) * blockSize + offsetInBlock) * numKvHeads + kvHeadIdx) * headDim + d;
            acc += scores[pos] * static_cast<AccT>(valuePool[valOffset]);
        }
        output[outOffset + d] = static_cast<T>(acc);
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// Kernel: Append new KV entries to block pool via page table
// ──────────────────────────────────────────────────────────────────────────────

template <typename PoolT, typename EntryT>
static SD_KERNEL __launch_bounds__(kPagedAttentionMaxThreads, 2) void pagedKvAppendKernel(
    PoolT* __restrict__ pool,
    const EntryT* __restrict__ entries,
    const int* __restrict__ pageTables,
    const int* __restrict__ contextLens,
    int numKvHeads,
    int headDim,
    int blockSize,
    int maxBlocksPerSeq,
    int numBlocks,
    int newLen,
    int batch,
    LongType poolOffset,
    LongType poolStride0,
    LongType poolStride1,
    LongType poolStride2,
    LongType poolStride3,
    LongType entriesOffset,
    LongType entriesStride0,
    LongType entriesStride1,
    LongType entriesStride2,
    LongType entriesStride3,
    LongType pageTablesOffset,
    LongType pageTableStride0,
    LongType pageTableStride1,
    LongType contextLensOffset,
    LongType contextLensStride0) {

    // Grid-stride over every element (batchIdx, tokenIdx, headIdx, dimIdx), 64-bit indexed.
    const LongType totalElements = static_cast<LongType>(batch) * newLen * numKvHeads * headDim;
    const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
    for (LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; idx < totalElements;
         idx += stride) {
        // Decompose flat index
        const int dimIdx = static_cast<int>(idx % headDim);
        LongType remainder = idx / headDim;
        const int headIdx = static_cast<int>(remainder % numKvHeads);
        remainder = remainder / numKvHeads;
        const int tokenIdx = static_cast<int>(remainder % newLen);
        const int batchIdx = static_cast<int>(remainder / newLen);

        // Where in the sequence does this token go?
        const LongType pos = static_cast<LongType>(contextLens[contextLensOffset + batchIdx * contextLensStride0]) + tokenIdx;
        if (pos < 0) continue;
        const LongType logicalBlock = pos / blockSize;
        const LongType offsetInBlock = pos % blockSize;

        if (logicalBlock >= maxBlocksPerSeq) continue;

        const int physicalBlock = pageTables[pageTablesOffset + batchIdx * pageTableStride0 + logicalBlock * pageTableStride1];
        if (physicalBlock < 0 || physicalBlock >= numBlocks) continue;

        const LongType srcIdx = entriesOffset + static_cast<LongType>(batchIdx) * entriesStride0 +
                                static_cast<LongType>(tokenIdx) * entriesStride1 +
                                static_cast<LongType>(headIdx) * entriesStride2 +
                                static_cast<LongType>(dimIdx) * entriesStride3;

        const LongType dstIdx = poolOffset + static_cast<LongType>(physicalBlock) * poolStride0 +
                                offsetInBlock * poolStride1 + static_cast<LongType>(headIdx) * poolStride2 +
                                static_cast<LongType>(dimIdx) * poolStride3;

        pool[dstIdx] = static_cast<PoolT>(entries[srcIdx]);
    }
}

// Fused K+V append kernel: halves page-table/context-len reads and kernel launches when K and V
// pools share the same dtype and K and V entries share the same dtype.
template <typename PoolT, typename EntryT>
static SD_KERNEL __launch_bounds__(kPagedAttentionMaxThreads, 2) void pagedKvAppendFusedKernel(
    PoolT* __restrict__ keyPool,
    PoolT* __restrict__ valPool,
    const EntryT* __restrict__ newKeys,
    const EntryT* __restrict__ newVals,
    const int* __restrict__ pageTables,
    const int* __restrict__ contextLens,
    int numKvHeads,
    int headDim,
    int blockSize,
    int maxBlocksPerSeq,
    int numBlocks,
    int newLen,
    int batch,
    LongType kPoolOffset, LongType kPoolS0, LongType kPoolS1, LongType kPoolS2, LongType kPoolS3,
    LongType vPoolOffset, LongType vPoolS0, LongType vPoolS1, LongType vPoolS2, LongType vPoolS3,
    LongType kEntOffset,  LongType kEntS0,  LongType kEntS1,  LongType kEntS2,  LongType kEntS3,
    LongType vEntOffset,  LongType vEntS0,  LongType vEntS1,  LongType vEntS2,  LongType vEntS3,
    LongType pageTablesOffset, LongType pageTableStride0, LongType pageTableStride1,
    LongType contextLensOffset, LongType contextLensStride0) {

    const LongType totalElements = static_cast<LongType>(batch) * newLen * numKvHeads * headDim;
    const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
    for (LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; idx < totalElements;
         idx += stride) {
        const int dimIdx = static_cast<int>(idx % headDim);
        LongType remainder = idx / headDim;
        const int headIdx = static_cast<int>(remainder % numKvHeads);
        remainder = remainder / numKvHeads;
        const int tokenIdx = static_cast<int>(remainder % newLen);
        const int batchIdx = static_cast<int>(remainder / newLen);

        const LongType pos = static_cast<LongType>(contextLens[contextLensOffset + batchIdx * contextLensStride0]) + tokenIdx;
        if (pos < 0) continue;
        const LongType logicalBlock = pos / blockSize;
        const LongType offsetInBlock = pos - logicalBlock * blockSize;
        if (logicalBlock >= maxBlocksPerSeq) continue;

        const int physicalBlock = pageTables[pageTablesOffset + batchIdx * pageTableStride0 + logicalBlock * pageTableStride1];
        if (physicalBlock < 0 || physicalBlock >= numBlocks) continue;

        const LongType kSrc = kEntOffset + static_cast<LongType>(batchIdx) * kEntS0 +
                              static_cast<LongType>(tokenIdx) * kEntS1 +
                              static_cast<LongType>(headIdx) * kEntS2 +
                              static_cast<LongType>(dimIdx) * kEntS3;
        const LongType vSrc = vEntOffset + static_cast<LongType>(batchIdx) * vEntS0 +
                              static_cast<LongType>(tokenIdx) * vEntS1 +
                              static_cast<LongType>(headIdx) * vEntS2 +
                              static_cast<LongType>(dimIdx) * vEntS3;

        const LongType kDst = kPoolOffset + static_cast<LongType>(physicalBlock) * kPoolS0 +
                              offsetInBlock * kPoolS1 + static_cast<LongType>(headIdx) * kPoolS2 +
                              static_cast<LongType>(dimIdx) * kPoolS3;
        const LongType vDst = vPoolOffset + static_cast<LongType>(physicalBlock) * vPoolS0 +
                              offsetInBlock * vPoolS1 + static_cast<LongType>(headIdx) * vPoolS2 +
                              static_cast<LongType>(dimIdx) * vPoolS3;

        keyPool[kDst] = static_cast<PoolT>(newKeys[kSrc]);
        valPool[vDst] = static_cast<PoolT>(newVals[vSrc]);
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// Host-side dispatch
// ──────────────────────────────────────────────────────────────────────────────

// Throws with the CUDA error text when a launch-configuration query fails.
static void pagedCheckCuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        const std::string msg = std::string(what) + ": " + cudaGetErrorString(status);
        THROW_EXCEPTION(msg.c_str());
    }
}

// Named geometry for the occupancy-derived launches ("paged_attention_append", "paged_attention"): x = grid cap,
// y = block-size LIMIT handed to the occupancy API, z = shared-memory floor (LaunchDims.h). Validated by the public entries
// before any prepareSpecialUse bracket opens (fail closed, never clamped).
static dim3 pagedNamedDims(const char* key) {
    const dim3 named = getLaunchDims(key);
    const int block = static_cast<int>(named.y);
    if (block < 1 || block > kPagedAttentionMaxThreads)
        THROW_EXCEPTION((std::string(key) + ": block limit " + std::to_string(block) + " must be in [1, " +
                         std::to_string(kPagedAttentionMaxThreads) + "] (__launch_bounds__ / fixed reduction scratch)")
                            .c_str());
    if (static_cast<int>(named.z) < 0 || named.z > 48u * 1024u)
        THROW_EXCEPTION((std::string(key) + ": shared-memory floor " + std::to_string(static_cast<int>(named.z)) +
                         " must be in [0, 49152]").c_str());
    if (static_cast<int>(named.x) < 1)
        THROW_EXCEPTION((std::string(key) + ": grid cap " + std::to_string(static_cast<int>(named.x)) +
                         " must be >= 1").c_str());
    return named;
}

struct PagedDeviceLimits {
    int maxGridX = 0;
    int optInShared = 0;
    int smCount = 0;
    bool initialized = false;
};

static const PagedDeviceLimits& pagedGetDeviceLimits(int device) {
    static PagedDeviceLimits cache[16];
    if (device >= 0 && device < 16 && cache[device].initialized) {
        return cache[device];
    }
    PagedDeviceLimits tmp;
    pagedCheckCuda(cudaDeviceGetAttribute(&tmp.maxGridX, cudaDevAttrMaxGridDimX, device),
                   "pagedAttention: grid limit query failed");
    pagedCheckCuda(cudaDeviceGetAttribute(&tmp.optInShared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device),
                   "pagedAttention: shared memory limit query failed");
    pagedCheckCuda(cudaDeviceGetAttribute(&tmp.smCount, cudaDevAttrMultiProcessorCount, device),
                   "pagedAttention: smCount query failed");
    tmp.initialized = true;
    if (device >= 0 && device < 16) {
        cache[device] = tmp;
        return cache[device];
    }
    static thread_local PagedDeviceLimits overflow;
    overflow = tmp;
    return overflow;
}

static constexpr size_t kPagedSplitMaxScratchBytes = 64ULL * 1024ULL * 1024ULL;
static constexpr size_t kPagedSplitMinAllocBytes = 1024ULL * 1024ULL;

static void* ensurePagedSplitScratch(int device, size_t neededBytes, cudaStream_t* stream, bool capturing) {
    struct SplitScratchSlot {
        void* ptr = nullptr;
        size_t bytes = 0;
    };
    static thread_local SplitScratchSlot tl_splitScratch[16] = {};
    if (device < 0 || device >= 16 || neededBytes == 0 || neededBytes > kPagedSplitMaxScratchBytes) {
        return nullptr;
    }
    if (tl_splitScratch[device].ptr != nullptr && tl_splitScratch[device].bytes >= neededBytes) {
        sd::cuda::retainCapturedDeviceScratch(tl_splitScratch[device].ptr, capturing);
        return tl_splitScratch[device].ptr;
    }
    if (capturing) {
        return nullptr;
    }
    if (tl_splitScratch[device].ptr != nullptr) {
        sd::cuda::retireCapturedDeviceScratch(tl_splitScratch[device].ptr, stream);
        tl_splitScratch[device].ptr = nullptr;
        tl_splitScratch[device].bytes = 0;
    }
    const size_t allocBytes = neededBytes > kPagedSplitMinAllocBytes ? neededBytes : kPagedSplitMinAllocBytes;
    void* p = nullptr;
    if (cudaMalloc(&p, allocBytes) != cudaSuccess || p == nullptr) {
        DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "ensurePagedSplitScratch");
        return nullptr;
    }
    tl_splitScratch[device].ptr = p;
    tl_splitScratch[device].bytes = allocBytes;
    return p;
}

// Grid-stride launch for the append kernel: block size from the occupancy API (cached per device
// and named config, eliminating repeated driver queries per layer), grid capped at grid.x limit.
template <typename Kernel>
static dim3 pagedAppendLaunchDims(Kernel kernel, LongType totalElements, dim3 named, int device) {
    struct CachedOcc {
        int threads = 0;
        unsigned int limitY = 0;
        unsigned int floorZ = 0;
        bool valid = false;
    };
    static CachedOcc occCache[16];
    int threads = 0;
    if (device >= 0 && device < 16 && occCache[device].valid &&
        occCache[device].limitY == named.y && occCache[device].floorZ == named.z) {
        threads = occCache[device].threads;
    } else {
        int minGridSize = 0;
        pagedCheckCuda(cudaOccupancyMaxPotentialBlockSize(&minGridSize, &threads, kernel, named.z,
                                                          static_cast<int>(named.y)),
                       "pagedKvCacheAppend: occupancy query failed");
        if (device >= 0 && device < 16) {
            occCache[device] = CachedOcc{threads, named.y, named.z, true};
        }
    }
    const int maxGridX = pagedGetDeviceLimits(device).maxGridX;
    const LongType wanted = (totalElements + threads - 1) / threads;
    const LongType deviceCap = wanted < maxGridX ? wanted : static_cast<LongType>(maxGridX);
    const LongType blocks = deviceCap < static_cast<LongType>(named.x) ? deviceCap : static_cast<LongType>(named.x);
    return dim3(static_cast<unsigned int>(blocks), static_cast<unsigned int>(threads), named.z);
}

template <typename PoolT, typename EntryT>
static void launchPagedKvAppendPair(NDArray* pool, NDArray* entries, NDArray* pageTables, NDArray* contextLens,
                                    int numKvHeads, int headDim, int blockSize, int maxBlocksPerSeq,
                                    int newLen, int batch, const cudaStream_t* stream, dim3 named, int device) {
    const LongType totalElements = static_cast<LongType>(batch) * newLen * numKvHeads * headDim;
    if (totalElements <= 0) return;
    const auto kernel = pagedKvAppendKernel<PoolT, EntryT>;
    const dim3 launch = pagedAppendLaunchDims(kernel, totalElements, named, device);
    kernel<<<launch.x, launch.y, launch.z, *stream>>>(
        reinterpret_cast<PoolT*>(pool->specialBuffer()), reinterpret_cast<const EntryT*>(entries->specialBuffer()),
        reinterpret_cast<const int*>(pageTables->specialBuffer()),
        reinterpret_cast<const int*>(contextLens->specialBuffer()), numKvHeads, headDim, blockSize, maxBlocksPerSeq,
        static_cast<int>(pool->sizeAt(0)), newLen, batch, pool->offset(), pool->strideAt(0), pool->strideAt(1),
        pool->strideAt(2), pool->strideAt(3), entries->offset(), entries->strideAt(0), entries->strideAt(1),
        entries->strideAt(2), entries->strideAt(3), pageTables->offset(), pageTables->strideAt(0),
        pageTables->strideAt(1), contextLens->offset(), contextLens->strideAt(0));
}

template <typename PoolT, typename EntryT>
static void launchPagedKvAppendFused(NDArray* keyPool, NDArray* valPool, NDArray* newKeys, NDArray* newVals,
                                     NDArray* pageTables, NDArray* contextLens,
                                     int numKvHeads, int headDim, int blockSize, int maxBlocksPerSeq,
                                     int newLen, int batch, const cudaStream_t* stream, dim3 named, int device) {
    const LongType totalElements = static_cast<LongType>(batch) * newLen * numKvHeads * headDim;
    if (totalElements <= 0) return;
    const auto kernel = pagedKvAppendFusedKernel<PoolT, EntryT>;
    const dim3 launch = pagedAppendLaunchDims(kernel, totalElements, named, device);
    kernel<<<launch.x, launch.y, launch.z, *stream>>>(
        reinterpret_cast<PoolT*>(keyPool->specialBuffer()),
        reinterpret_cast<PoolT*>(valPool->specialBuffer()),
        reinterpret_cast<const EntryT*>(newKeys->specialBuffer()),
        reinterpret_cast<const EntryT*>(newVals->specialBuffer()),
        reinterpret_cast<const int*>(pageTables->specialBuffer()),
        reinterpret_cast<const int*>(contextLens->specialBuffer()),
        numKvHeads, headDim, blockSize, maxBlocksPerSeq,
        static_cast<int>(keyPool->sizeAt(0)), newLen, batch,
        keyPool->offset(), keyPool->strideAt(0), keyPool->strideAt(1), keyPool->strideAt(2), keyPool->strideAt(3),
        valPool->offset(), valPool->strideAt(0), valPool->strideAt(1), valPool->strideAt(2), valPool->strideAt(3),
        newKeys->offset(), newKeys->strideAt(0), newKeys->strideAt(1), newKeys->strideAt(2), newKeys->strideAt(3),
        newVals->offset(), newVals->strideAt(0), newVals->strideAt(1), newVals->strideAt(2), newVals->strideAt(3),
        pageTables->offset(), pageTables->strideAt(0), pageTables->strideAt(1),
        contextLens->offset(), contextLens->strideAt(0));
}

// Decode launch: prefers the warp-coalesced FlashDecoding online-softmax kernel for all
// headDim <= kPagedOnlineMaxHeadDim (256), avoiding scores[maxCtxLen] materialization and global
// scratch allocation at any context length. Falls back to the general kernel for larger headDim.
template <typename T>
static void launchPagedAttentionDecode(NDArray* query, NDArray* keyBlockPool, NDArray* valueBlockPool,
                                       NDArray* pageTables, NDArray* contextLens, NDArray* output,
                                       int batch, int numHeads, int numKvHeads, int headDim, int blockSize,
                                       int maxBlocksPerSeq, double scaleValue, LaunchContext* context,
                                       PointersManager& pm, dim3 named) {
    using AccT = typename AccType<T>::type;
    const AccT scale = static_cast<AccT>(scaleValue);
    const int device = context->getDeviceID();
    const PagedDeviceLimits& devLimits = pagedGetDeviceLimits(device);

    if (headDim <= kPagedOnlineMaxHeadDim && static_cast<int>(named.y) >= 32) {
        const auto onlineKernel = pagedAttentionDecodeOnlineKernel<T>;
        const int maxWarpThreads = (static_cast<int>(named.y) / 32) * 32;
        const int numWarps = maxWarpThreads >> 5;
        const size_t onlineSmem = std::max<size_t>(
            (static_cast<size_t>(headDim) + static_cast<size_t>(numWarps) * static_cast<size_t>(headDim) +
             static_cast<size_t>(numWarps) * 2u) * sizeof(AccT),
            static_cast<size_t>(named.z));

        struct CachedOnlineAttrs {
            size_t staticShared = 0;
            size_t maxDynShared = 0;
            bool valid = false;
        };
        static CachedOnlineAttrs onlineAttrs[16];
        size_t staticShared = 0;
        size_t maxDynShared = 0;
        if (device >= 0 && device < 16 && onlineAttrs[device].valid) {
            staticShared = onlineAttrs[device].staticShared;
            maxDynShared = onlineAttrs[device].maxDynShared;
        } else {
            cudaFuncAttributes attrs;
            pagedCheckCuda(cudaFuncGetAttributes(&attrs, onlineKernel),
                           "pagedAttentionForward: online kernel attribute query failed");
            staticShared = attrs.sharedSizeBytes;
            maxDynShared = attrs.maxDynamicSharedSizeBytes;
            if (device >= 0 && device < 16) {
                onlineAttrs[device] = CachedOnlineAttrs{staticShared, maxDynShared, true};
            }
        }
        if (staticShared + onlineSmem <= static_cast<size_t>(devLimits.optInShared)) {
            const size_t maxCtxLen = static_cast<size_t>(maxBlocksPerSeq) * static_cast<size_t>(blockSize);
            const int totalHeads = batch * numHeads;
            if (maxCtxLen >= 512 && totalHeads > 0 && devLimits.smCount > 0 && totalHeads < devLimits.smCount) {
                const int smSplits = std::min(16, std::max(1, devLimits.smCount / totalHeads));
                const int ctxSplits = static_cast<int>(maxCtxLen / 256u);
                const int numSplits = std::min(smSplits, ctxSplits);
                if (numSplits >= 2) {
                    const size_t totalSplits = static_cast<size_t>(totalHeads) * static_cast<size_t>(numSplits);
                    const size_t partialOutElems = totalSplits * static_cast<size_t>(headDim);
                    const size_t totalAccElems = partialOutElems + totalSplits * 2u;
                    const size_t neededBytes = totalAccElems * sizeof(AccT);
                    cudaStream_t* stream = context->getCudaStream();
                    cudaStreamCaptureStatus capStatus = cudaStreamCaptureStatusNone;
                    const bool capturing = (cudaStreamIsCapturing(*stream, &capStatus) == cudaSuccess) &&
                                           (capStatus != cudaStreamCaptureStatusNone);
                    void* splitBuf = ensurePagedSplitScratch(device, neededBytes, stream, capturing);
                    if (splitBuf != nullptr) {
                        const auto splitKernel = pagedAttentionDecodeSplitKernel<T>;
                        struct CachedSplitAttrs {
                            size_t staticShared = 0;
                            size_t maxDynShared = 0;
                            bool valid = false;
                        };
                        static CachedSplitAttrs splitAttrs[16];
                        size_t sStatic = 0;
                        size_t sMaxDyn = 0;
                        if (device >= 0 && device < 16 && splitAttrs[device].valid) {
                            sStatic = splitAttrs[device].staticShared;
                            sMaxDyn = splitAttrs[device].maxDynShared;
                        } else {
                            cudaFuncAttributes attrs;
                            pagedCheckCuda(cudaFuncGetAttributes(&attrs, splitKernel),
                                           "pagedAttentionForward: split kernel attribute query failed");
                            sStatic = attrs.sharedSizeBytes;
                            sMaxDyn = attrs.maxDynamicSharedSizeBytes;
                            if (device >= 0 && device < 16) {
                                splitAttrs[device] = CachedSplitAttrs{sStatic, sMaxDyn, true};
                            }
                        }
                        if (sStatic + onlineSmem <= static_cast<size_t>(devLimits.optInShared)) {
                            if (onlineSmem > sMaxDyn) {
                                pagedCheckCuda(cudaFuncSetAttribute(splitKernel,
                                                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                                    static_cast<int>(onlineSmem)),
                                               "pagedAttentionForward: split dynamic shared memory opt-in failed");
                                if (device >= 0 && device < 16) {
                                    splitAttrs[device].maxDynShared = onlineSmem;
                                }
                            }
                            AccT* partialOut = reinterpret_cast<AccT*>(splitBuf);
                            AccT* partialMax = partialOut + partialOutElems;
                            AccT* partialSum = partialMax + totalSplits;

                            const dim3 splitGrid(static_cast<unsigned int>(batch),
                                                 static_cast<unsigned int>(numHeads),
                                                 static_cast<unsigned int>(numSplits));
                            splitKernel<<<splitGrid, maxWarpThreads, onlineSmem, *stream>>>(
                                reinterpret_cast<const T*>(query->specialBuffer()),
                                reinterpret_cast<const T*>(keyBlockPool->specialBuffer()),
                                reinterpret_cast<const T*>(valueBlockPool->specialBuffer()),
                                reinterpret_cast<const int*>(pageTables->specialBuffer()),
                                reinterpret_cast<const int*>(contextLens->specialBuffer()),
                                partialOut, partialMax, partialSum,
                                numHeads, numKvHeads, headDim, blockSize, maxBlocksPerSeq,
                                static_cast<int>(keyBlockPool->sizeAt(0)), numSplits, scale);

                            const int combineThreads = std::min(maxWarpThreads,
                                                                std::max(32, ((headDim + 31) / 32) * 32));
                            const dim3 combineGrid(static_cast<unsigned int>(batch),
                                                   static_cast<unsigned int>(numHeads));
                            pagedAttentionSplitCombineKernel<T><<<combineGrid, combineThreads, 0, *stream>>>(
                                partialOut, partialMax, partialSum,
                                reinterpret_cast<T*>(output->specialBuffer()),
                                numHeads, headDim, numSplits);
                            return;
                        }
                    }
                }
            }

            if (onlineSmem > maxDynShared) {
                pagedCheckCuda(cudaFuncSetAttribute(onlineKernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                    static_cast<int>(onlineSmem)),
                               "pagedAttentionForward: online dynamic shared memory opt-in failed");
                if (device >= 0 && device < 16) {
                    onlineAttrs[device].maxDynShared = onlineSmem;
                }
            }
            const dim3 grid(static_cast<unsigned int>(batch), static_cast<unsigned int>(numHeads));
            onlineKernel<<<grid, maxWarpThreads, onlineSmem, *context->getCudaStream()>>>(
                reinterpret_cast<const T*>(query->specialBuffer()),
                reinterpret_cast<const T*>(keyBlockPool->specialBuffer()),
                reinterpret_cast<const T*>(valueBlockPool->specialBuffer()),
                reinterpret_cast<const int*>(pageTables->specialBuffer()),
                reinterpret_cast<const int*>(contextLens->specialBuffer()),
                reinterpret_cast<T*>(output->specialBuffer()),
                numHeads, numKvHeads, headDim, blockSize, maxBlocksPerSeq,
                static_cast<int>(keyBlockPool->sizeAt(0)), scale);
            return;
        }
    }

    auto kernel = pagedAttentionDecodeKernel<T>;

    // Shared layout (must match the kernel): qVec[headDim] of T padded to AccT's alignment, then scores.
    const size_t maxCtxLen = static_cast<size_t>(maxBlocksPerSeq) * static_cast<size_t>(blockSize);
    const size_t qVecPadded = (static_cast<size_t>(headDim) * sizeof(T) + sizeof(AccT) - 1) & ~(sizeof(AccT) - 1);
    const size_t scoresBytes = maxCtxLen * sizeof(AccT);

    cudaFuncAttributes attributes;
    pagedCheckCuda(cudaFuncGetAttributes(&attributes, kernel), "pagedAttentionForward: kernel attribute query failed");

    // The named z is a floor on the dynamic shared bytes.
    size_t dynamicShared = std::max<size_t>(qVecPadded + scoresBytes, static_cast<size_t>(named.z));
    AccT* scoresGlobal = nullptr;
    if (attributes.sharedSizeBytes + dynamicShared > static_cast<size_t>(devLimits.optInShared)) {
        dynamicShared = std::max<size_t>(qVecPadded, static_cast<size_t>(named.z));
        scoresGlobal = reinterpret_cast<AccT*>(
            pm.allocateDevMem(static_cast<size_t>(batch) * static_cast<size_t>(numHeads) * scoresBytes));
    }
    if (dynamicShared > static_cast<size_t>(attributes.maxDynamicSharedSizeBytes)) {
        pagedCheckCuda(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(dynamicShared)),
                       "pagedAttentionForward: dynamic shared memory opt-in failed");
    }

    int minGridSize = 0;
    int threads = 0;
    pagedCheckCuda(cudaOccupancyMaxPotentialBlockSize(&minGridSize, &threads, kernel, dynamicShared,
                                                      static_cast<int>(named.y)),
                   "pagedAttentionForward: occupancy query failed");

    const dim3 grid(static_cast<unsigned int>(batch), static_cast<unsigned int>(numHeads));
    kernel<<<grid, threads, dynamicShared, *context->getCudaStream()>>>(
        reinterpret_cast<const T*>(query->specialBuffer()),
        reinterpret_cast<const T*>(keyBlockPool->specialBuffer()),
        reinterpret_cast<const T*>(valueBlockPool->specialBuffer()),
        reinterpret_cast<const int*>(pageTables->specialBuffer()),
        reinterpret_cast<const int*>(contextLens->specialBuffer()),
        reinterpret_cast<T*>(output->specialBuffer()),
        numHeads, numKvHeads, headDim, blockSize, maxBlocksPerSeq,
        static_cast<int>(keyBlockPool->sizeAt(0)), scale, scoresGlobal);
}

static bool isContiguousC(NDArray* a) {
    if (a == nullptr || a->lengthOf() == 0) return true;
    if (a->offset() != 0) return false;
    const int r = a->rankOf();
    if (r == 0) return true;
    LongType expected = 1;
    for (int d = r - 1; d >= 0; --d) {
        const LongType s = a->sizeAt(d);
        if (s > 1 && a->strideAt(d) != expected) return false;
        expected *= s;
    }
    return true;
}

static NDArray* allocDenseC(NDArray* out, LaunchContext* context) {
    std::vector<LongType> dims(static_cast<size_t>(out->rankOf()));
    for (int d = 0; d < out->rankOf(); ++d) dims[static_cast<size_t>(d)] = out->sizeAt(d);
    return NDArrayFactory::create('c', dims, out->dataType(), context);
}

void pagedAttentionForward(
    NDArray* query,
    NDArray* keyBlockPool,
    NDArray* valueBlockPool,
    NDArray* pageTables,
    NDArray* contextLens,
    NDArray* output,
    const PagedAttentionConfig& config,
    LaunchContext* context) {

    // The header defaults the context to nullptr: resolve it, never dereference a null stream.
    if (context == nullptr) context = LaunchContext::defaultContext();

    int batch = static_cast<int>(query->sizeAt(0));
    int numHeads = config.numHeads > 0 ? config.numHeads : static_cast<int>(query->sizeAt(2));
    int headDim = config.headDim > 0 ? config.headDim : static_cast<int>(query->sizeAt(3));
    int numKvHeads = config.numKvHeads > 0 ? config.numKvHeads : numHeads;
    int blockSize = config.blockSize;
    int maxBlocksPerSeq = static_cast<int>(pageTables->sizeAt(1));

    double scale = config.scale;
    if (scale <= 0.0) {
        scale = 1.0 / sqrt(static_cast<double>(headDim));
    }

    if (batch <= 0 || numHeads <= 0 || headDim <= 0) return;

    auto dt = query->dataType();

    // No dispatch = no output write = a silently wrong result. Fail loudly -- BEFORE the bracket opens, so nothing is left
    // prepared-but-unregistered.
    if (!DataTypeUtils::isR(dt)) {
        THROW_EXCEPTION("pagedAttentionForward: unsupported data type (need a floating-point type)");
    }
    const dim3 decodeNamed = pagedNamedDims("paged_attention");

    NDArray* qC = isContiguousC(query) ? query : query->dup('c');
    NDArray* kC = isContiguousC(keyBlockPool) ? keyBlockPool : keyBlockPool->dup('c');
    NDArray* vC = isContiguousC(valueBlockPool) ? valueBlockPool : valueBlockPool->dup('c');
    NDArray* ptC = isContiguousC(pageTables) ? pageTables : pageTables->dup('c');
    NDArray* clC = isContiguousC(contextLens) ? contextLens : contextLens->dup('c');
    const bool outNeedsCopy = !isContiguousC(output);
    NDArray* outC = outNeedsCopy ? allocDenseC(output, context) : output;

    // Owns the (stream-ordered) global scores scratch, if one is needed; freed on the stream.
    PointersManager pm(context, "pagedAttentionForward");
    // Host-written inputs (page tables / context lengths come from the host scheduler) must be
    // made device-actual before the kernel reads specialBuffer().
    NDArray::prepareSpecialUse({outC}, {qC, kC, vC, ptC, clC});

    BUILD_SINGLE_SELECTOR(dt, launchPagedAttentionDecode,
                          (qC, kC, vC, ptC, clC, outC,
                           batch, numHeads, numKvHeads, headDim, blockSize, maxBlocksPerSeq,
                           scale, context, pm, decodeNamed),
                          SD_FLOAT_TYPES);
    // Launch-error check only: the result is consumed in stream order, no host sync.
    DebugHelper::checkGlobalErrorCode("pagedAttentionForward: kernel launch failed");
    NDArray::registerSpecialUse({outC}, {qC, kC, vC, ptC, clC});

    if (outNeedsCopy) {
        output->assign(outC);
        MmulHelper::deleteTemporary(outC);
    }
    if (qC != query) MmulHelper::deleteTemporary(qC);
    if (kC != keyBlockPool) MmulHelper::deleteTemporary(kC);
    if (vC != valueBlockPool) MmulHelper::deleteTemporary(vC);
    if (ptC != pageTables) MmulHelper::deleteTemporary(ptC);
    if (clC != contextLens) MmulHelper::deleteTemporary(clC);
}

void pagedKvCacheAppend(
    NDArray* keyBlockPool,
    NDArray* valueBlockPool,
    NDArray* newKeys,
    NDArray* newValues,
    NDArray* pageTables,
    NDArray* contextLens,
    int blockSize,
    LaunchContext* context) {

    // The header defaults the context to nullptr: resolve it, never dereference a null stream.
    if (context == nullptr) context = LaunchContext::defaultContext();
    cudaStream_t* stream = context->getCudaStream();

    int batch = static_cast<int>(newKeys->sizeAt(0));
    int newLen = static_cast<int>(newKeys->sizeAt(1));
    int numKvHeads = static_cast<int>(newKeys->sizeAt(2));
    int headDim = static_cast<int>(newKeys->sizeAt(3));
    int maxBlocksPerSeq = static_cast<int>(pageTables->sizeAt(1));

    const LongType totalElements = static_cast<LongType>(batch) * newLen * numKvHeads * headDim;
    if (totalElements <= 0) return;

    const dim3 appendNamed = pagedNamedDims("paged_attention_append");

    // The pools are read-modify-write: the append scatters into some slots and every other slot must survive. A write-only
    // listing never uploads a host-written pool, so both pools are in BOTH lists (precedent lightning_attention.cu:465).
    NDArray::prepareSpecialUse({keyBlockPool, valueBlockPool},
                               {newKeys, newValues, pageTables, contextLens, keyBlockPool, valueBlockPool});

    const int device = context->getDeviceID();
    if (keyBlockPool->dataType() == valueBlockPool->dataType() &&
        newKeys->dataType() == newValues->dataType()) {
        BUILD_DOUBLE_SELECTOR(keyBlockPool->dataType(), newKeys->dataType(), launchPagedKvAppendFused,
                              (keyBlockPool, valueBlockPool, newKeys, newValues, pageTables, contextLens,
                               numKvHeads, headDim, blockSize, maxBlocksPerSeq, newLen, batch, stream, appendNamed, device),
                              SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    } else {
        BUILD_DOUBLE_SELECTOR(keyBlockPool->dataType(), newKeys->dataType(), launchPagedKvAppendPair,
                              (keyBlockPool, newKeys, pageTables, contextLens, numKvHeads, headDim, blockSize,
                               maxBlocksPerSeq, newLen, batch, stream, appendNamed, device),
                              SD_FLOAT_TYPES, SD_FLOAT_TYPES);
        BUILD_DOUBLE_SELECTOR(valueBlockPool->dataType(), newValues->dataType(), launchPagedKvAppendPair,
                              (valueBlockPool, newValues, pageTables, contextLens, numKvHeads, headDim, blockSize,
                               maxBlocksPerSeq, newLen, batch, stream, appendNamed, device),
                              SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    }
    // Launch-error check only: the pools are consumed in stream order, no host sync.
    DebugHelper::checkGlobalErrorCode("pagedKvCacheAppend: kernel launch failed");
    NDArray::registerSpecialUse({keyBlockPool, valueBlockPool},
                                {newKeys, newValues, pageTables, contextLens, keyBlockPool, valueBlockPool});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
