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
#include <execution/cuda/LaunchDims.h>
#include <array/NDArrayFactory.h>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cfloat>
#include <string>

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

// Block-wide reduction of one partial per thread, for ANY blockDim.x <= kPagedAttentionMaxThreads
// (not only powers of two). Every thread returns the reduced value.
template <bool IsMax>
static SD_DEVICE float pagedBlockReduce(float* reduction, float value) {
    const int tid = threadIdx.x;
    reduction[tid] = value;
    __syncthreads();
    for (int active = blockDim.x; active > 1;) {
        const int half = (active + 1) / 2;
        if (tid < active - half) {
            const float other = reduction[tid + half];
            reduction[tid] = IsMax ? fmaxf(reduction[tid], other) : reduction[tid] + other;
        }
        __syncthreads();
        active = half;
    }
    const float result = reduction[0];
    __syncthreads();  // reduction[] is reused by the next call
    return result;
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
    float scale,
    float* __restrict__ scoresGlobal) {   // [batch, numHeads, maxBlocksPerSeq*blockSize] or null = shared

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

    // Load query vector into shared memory
    extern __shared__ char smem[];
    T* qVec = reinterpret_cast<T*>(smem);                        // [headDim]
    // scores live in shared memory right after qVec (first 4-byte-aligned byte - must match the
    // host-side sizing in launchPagedAttentionDecode), or in the per-(batch, head) global scratch
    // row when the full context does not fit the device's shared memory.
    float* scores = scoresGlobal != nullptr
        ? scoresGlobal + (static_cast<LongType>(batchIdx) * numHeads + headIdx) * maxCtxLen
        : reinterpret_cast<float*>(smem + ((headDim * sizeof(T) + 3) & ~3));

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

        // Look up physical block from page table
        int physicalBlock = pageTables[batchIdx * maxBlocksPerSeq + logicalBlock];
        if (physicalBlock < 0) {
            scores[pos] = -FLT_MAX;
            continue;
        }

        // Key address: keyPool[physicalBlock, offsetInBlock, kvHeadIdx, :]
        const LongType keyOffset =
            ((static_cast<LongType>(physicalBlock) * blockSize + offsetInBlock) * numKvHeads + kvHeadIdx) * headDim;

        // Dot product: q · k
        float score = 0.0f;
        for (int d = 0; d < headDim; d++) {
            score += static_cast<float>(qVec[d]) * static_cast<float>(keyPool[keyOffset + d]);
        }
        scores[pos] = score * scale;
    }
    __syncthreads();

    // Phase 2: Softmax over scores - block-parallel max and sum (deterministic order for a
    // given block size), each thread normalising the positions it owns.
    __shared__ float reduction[kPagedAttentionMaxThreads];

    float localMax = -FLT_MAX;
    for (int i = tid; i < ctxLen; i += blockDim.x) localMax = fmaxf(localMax, scores[i]);
    const float maxScore = pagedBlockReduce<true>(reduction, localMax);

    float localSum = 0.0f;
    for (int i = tid; i < ctxLen; i += blockDim.x) {
        const float e = __expf(scores[i] - maxScore);
        scores[i] = e;
        localSum += e;
    }
    const float sumExp = pagedBlockReduce<false>(reduction, localSum);
    const float invSum = 1.0f / (sumExp + 1e-8f);
    for (int i = tid; i < ctxLen; i += blockDim.x) scores[i] *= invSum;
    __syncthreads();

    // Phase 3: Weighted sum of values
    // output[batchIdx, 0, headIdx, d] = sum_pos( scores[pos] * V[pos, kvHeadIdx, d] )

    for (int d = tid; d < headDim; d += blockDim.x) {
        float acc = 0.0f;
        for (int pos = 0; pos < ctxLen; pos++) {
            int logicalBlock = pos / blockSize;
            int offsetInBlock = pos % blockSize;
            int physicalBlock = pageTables[batchIdx * maxBlocksPerSeq + logicalBlock];
            if (physicalBlock < 0) continue;

            const LongType valOffset =
                ((static_cast<LongType>(physicalBlock) * blockSize + offsetInBlock) * numKvHeads + kvHeadIdx) * headDim + d;
            acc += scores[pos] * static_cast<float>(valuePool[valOffset]);
        }
        output[outOffset + d] = static_cast<T>(acc);
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// Kernel: Append new KV entries to block pool via page table
// ──────────────────────────────────────────────────────────────────────────────

template <typename T>
static SD_KERNEL __launch_bounds__(kPagedAttentionMaxThreads, 2) void pagedKvAppendKernel(
    T* __restrict__ keyPool,              // [numBlocks, blockSize, numKvHeads, headDim]
    T* __restrict__ valuePool,            // [numBlocks, blockSize, numKvHeads, headDim]
    const T* __restrict__ newKeys,        // [batch, newLen, numKvHeads, headDim]
    const T* __restrict__ newValues,      // [batch, newLen, numKvHeads, headDim]
    const int* __restrict__ pageTables,   // [batch, maxBlocksPerSeq]
    const int* __restrict__ contextLens,  // [batch] - lengths BEFORE append
    int numKvHeads,
    int headDim,
    int blockSize,
    int maxBlocksPerSeq,
    int newLen,
    int batch) {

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
        const int pos = contextLens[batchIdx] + tokenIdx;
        if (pos < 0) continue;
        const int logicalBlock = pos / blockSize;
        const int offsetInBlock = pos % blockSize;

        if (logicalBlock >= maxBlocksPerSeq) continue;

        const int physicalBlock = pageTables[batchIdx * maxBlocksPerSeq + logicalBlock];
        if (physicalBlock < 0) continue;

        // Source index in newKeys/newValues: [batchIdx, tokenIdx, headIdx, dimIdx]
        const LongType srcIdx = ((static_cast<LongType>(batchIdx) * newLen + tokenIdx) * numKvHeads + headIdx) * headDim + dimIdx;

        // Dest index in pool: [physicalBlock, offsetInBlock, headIdx, dimIdx]
        const LongType dstIdx =
            ((static_cast<LongType>(physicalBlock) * blockSize + offsetInBlock) * numKvHeads + headIdx) * headDim + dimIdx;

        keyPool[dstIdx] = newKeys[srcIdx];
        valuePool[dstIdx] = newValues[srcIdx];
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

// Grid-stride launch for the append kernel: block size from the occupancy API (bounded by
// kPagedAttentionMaxThreads through __launch_bounds__), grid capped at the device's grid.x limit.
template <typename Kernel>
static dim3 pagedAppendLaunchDims(Kernel kernel, LongType totalElements) {
    int minGridSize = 0;
    int threads = 0;
    pagedCheckCuda(cudaOccupancyMaxPotentialBlockSize(&minGridSize, &threads, kernel, 0, 0),
                   "pagedKvCacheAppend: occupancy query failed");
    int device = 0;
    pagedCheckCuda(cudaGetDevice(&device), "pagedKvCacheAppend: cudaGetDevice failed");
    int maxGridX = 0;
    pagedCheckCuda(cudaDeviceGetAttribute(&maxGridX, cudaDevAttrMaxGridDimX, device),
                   "pagedKvCacheAppend: grid limit query failed");
    const LongType wanted = (totalElements + threads - 1) / threads;
    const LongType blocks = wanted < maxGridX ? wanted : static_cast<LongType>(maxGridX);
    return dim3(static_cast<unsigned int>(blocks), static_cast<unsigned int>(threads), 0);
}

// Decode launch sized from the device: the fp32 scores for the whole addressable context
// (maxBlocksPerSeq * blockSize) go in shared memory up to the device's opt-in per-block limit;
// beyond it they go in a stream-ordered global scratch row per (batch, head). Never truncated.
template <typename T>
static void launchPagedAttentionDecode(NDArray* query, NDArray* keyBlockPool, NDArray* valueBlockPool,
                                       NDArray* pageTables, NDArray* contextLens, NDArray* output,
                                       int batch, int numHeads, int numKvHeads, int headDim, int blockSize,
                                       int maxBlocksPerSeq, float scale, LaunchContext* context,
                                       PointersManager& pm) {
    auto kernel = pagedAttentionDecodeKernel<T>;

    // Shared layout (must match the kernel): qVec[headDim] of T padded to 4 bytes, then scores.
    const size_t maxCtxLen = static_cast<size_t>(maxBlocksPerSeq) * static_cast<size_t>(blockSize);
    const size_t qVecPadded = (static_cast<size_t>(headDim) * sizeof(T) + 3) & ~static_cast<size_t>(3);
    const size_t scoresBytes = maxCtxLen * sizeof(float);

    int device = 0;
    pagedCheckCuda(cudaGetDevice(&device), "pagedAttentionForward: cudaGetDevice failed");
    int optInSharedPerBlock = 0;
    pagedCheckCuda(cudaDeviceGetAttribute(&optInSharedPerBlock, cudaDevAttrMaxSharedMemoryPerBlockOptin, device),
                   "pagedAttentionForward: shared memory limit query failed");
    cudaFuncAttributes attributes;
    pagedCheckCuda(cudaFuncGetAttributes(&attributes, kernel), "pagedAttentionForward: kernel attribute query failed");

    size_t dynamicShared = qVecPadded + scoresBytes;
    float* scoresGlobal = nullptr;
    if (attributes.sharedSizeBytes + dynamicShared > static_cast<size_t>(optInSharedPerBlock)) {
        dynamicShared = qVecPadded;
        scoresGlobal = reinterpret_cast<float*>(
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
                                                      kPagedAttentionMaxThreads),
                   "pagedAttentionForward: occupancy query failed");

    const dim3 grid(static_cast<unsigned int>(batch), static_cast<unsigned int>(numHeads));
    kernel<<<grid, threads, dynamicShared, *context->getCudaStream()>>>(
        reinterpret_cast<const T*>(query->specialBuffer()),
        reinterpret_cast<const T*>(keyBlockPool->specialBuffer()),
        reinterpret_cast<const T*>(valueBlockPool->specialBuffer()),
        reinterpret_cast<const int*>(pageTables->specialBuffer()),
        reinterpret_cast<const int*>(contextLens->specialBuffer()),
        reinterpret_cast<T*>(output->specialBuffer()),
        numHeads, numKvHeads, headDim, blockSize, maxBlocksPerSeq, scale, scoresGlobal);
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

    float scale = config.scale;
    if (scale <= 0.0f) {
        scale = 1.0f / sqrtf(static_cast<float>(headDim));
    }

    if (batch <= 0 || numHeads <= 0 || headDim <= 0) return;

    auto dt = query->dataType();
    // Owns the (stream-ordered) global scores scratch, if one is needed; freed on the stream.
    PointersManager pm(context, "pagedAttentionForward");
    // Host-written inputs (page tables / context lengths come from the host scheduler) must be
    // made device-actual before the kernel reads specialBuffer().
    NDArray::prepareSpecialUse({output}, {query, keyBlockPool, valueBlockPool, pageTables, contextLens});

    if (dt == DataType::FLOAT32) {
        launchPagedAttentionDecode<float>(query, keyBlockPool, valueBlockPool, pageTables, contextLens, output,
                                          batch, numHeads, numKvHeads, headDim, blockSize, maxBlocksPerSeq, scale,
                                          context, pm);
    } else if (dt == DataType::HALF) {
        launchPagedAttentionDecode<half>(query, keyBlockPool, valueBlockPool, pageTables, contextLens, output,
                                         batch, numHeads, numKvHeads, headDim, blockSize, maxBlocksPerSeq, scale,
                                         context, pm);
    } else {
        // No dispatch = no output write = a silently wrong result. Fail loudly.
        // The op's DECLARE_TYPES restricts inputs to FLOAT32/HALF; reaching this
        // line means the descriptor contract was violated.
        THROW_EXCEPTION("pagedAttentionForward: unsupported data type (need FLOAT32 or HALF)");
    }
    // Launch-error check only: the result is consumed in stream order, no host sync.
    DebugHelper::checkGlobalErrorCode("pagedAttentionForward: kernel launch failed");
    NDArray::registerSpecialUse({output}, {query, keyBlockPool, valueBlockPool, pageTables, contextLens});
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

    auto dt = newKeys->dataType();
    NDArray::prepareSpecialUse({keyBlockPool, valueBlockPool}, {newKeys, newValues, pageTables, contextLens});

    if (dt == DataType::FLOAT32) {
        const dim3 launch = pagedAppendLaunchDims(pagedKvAppendKernel<float>, totalElements);
        pagedKvAppendKernel<float><<<launch.x, launch.y, 0, *stream>>>(
            reinterpret_cast<float*>(keyBlockPool->specialBuffer()),
            reinterpret_cast<float*>(valueBlockPool->specialBuffer()),
            reinterpret_cast<const float*>(newKeys->specialBuffer()),
            reinterpret_cast<const float*>(newValues->specialBuffer()),
            reinterpret_cast<const int*>(pageTables->specialBuffer()),
            reinterpret_cast<const int*>(contextLens->specialBuffer()),
            numKvHeads, headDim, blockSize, maxBlocksPerSeq, newLen, batch);
    } else if (dt == DataType::HALF) {
        const dim3 launch = pagedAppendLaunchDims(pagedKvAppendKernel<half>, totalElements);
        pagedKvAppendKernel<half><<<launch.x, launch.y, 0, *stream>>>(
            reinterpret_cast<half*>(keyBlockPool->specialBuffer()),
            reinterpret_cast<half*>(valueBlockPool->specialBuffer()),
            reinterpret_cast<const half*>(newKeys->specialBuffer()),
            reinterpret_cast<const half*>(newValues->specialBuffer()),
            reinterpret_cast<const int*>(pageTables->specialBuffer()),
            reinterpret_cast<const int*>(contextLens->specialBuffer()),
            numKvHeads, headDim, blockSize, maxBlocksPerSeq, newLen, batch);
    } else {
        // No dispatch = the pools are never written = silent corruption on later
        // reads of the appended positions. Fail loudly instead.
        THROW_EXCEPTION("pagedKvCacheAppend: unsupported data type (need FLOAT32 or HALF)");
    }
    // Launch-error check only: the pools are consumed in stream order, no host sync.
    DebugHelper::checkGlobalErrorCode("pagedKvCacheAppend: kernel launch failed");
    NDArray::registerSpecialUse({keyBlockPool, valueBlockPool}, {newKeys, newValues, pageTables, contextLens});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
