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
#include <helpers/MmulHelper.h>
#include <execution/cuda/LaunchDims.h>
#include <array/NDArrayFactory.h>
#include <system/type_boilerplate.h>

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

// Grid-stride launch for the append kernel: block size from the occupancy API (bounded by
// kPagedAttentionMaxThreads through __launch_bounds__), grid capped at the device's grid.x limit.
template <typename Kernel>
static dim3 pagedAppendLaunchDims(Kernel kernel, LongType totalElements, dim3 named) {
    int minGridSize = 0;
    int threads = 0;
    pagedCheckCuda(cudaOccupancyMaxPotentialBlockSize(&minGridSize, &threads, kernel, named.z,
                                                      static_cast<int>(named.y)),
                   "pagedKvCacheAppend: occupancy query failed");
    int device = 0;
    pagedCheckCuda(cudaGetDevice(&device), "pagedKvCacheAppend: cudaGetDevice failed");
    int maxGridX = 0;
    pagedCheckCuda(cudaDeviceGetAttribute(&maxGridX, cudaDevAttrMaxGridDimX, device),
                   "pagedKvCacheAppend: grid limit query failed");
    const LongType wanted = (totalElements + threads - 1) / threads;
    const LongType deviceCap = wanted < maxGridX ? wanted : static_cast<LongType>(maxGridX);
    const LongType blocks = deviceCap < static_cast<LongType>(named.x) ? deviceCap : static_cast<LongType>(named.x);
    return dim3(static_cast<unsigned int>(blocks), static_cast<unsigned int>(threads), named.z);
}

template <typename PoolT, typename EntryT>
static void launchPagedKvAppendPair(NDArray* pool, NDArray* entries, NDArray* pageTables, NDArray* contextLens,
                                    int numKvHeads, int headDim, int blockSize, int maxBlocksPerSeq,
                                    int newLen, int batch, const cudaStream_t* stream, dim3 named) {
    const LongType totalElements = static_cast<LongType>(batch) * newLen * numKvHeads * headDim;
    if (totalElements <= 0) return;
    const auto kernel = pagedKvAppendKernel<PoolT, EntryT>;
    const dim3 launch = pagedAppendLaunchDims(kernel, totalElements, named);
    kernel<<<launch.x, launch.y, launch.z, *stream>>>(
        reinterpret_cast<PoolT*>(pool->specialBuffer()), reinterpret_cast<const EntryT*>(entries->specialBuffer()),
        reinterpret_cast<const int*>(pageTables->specialBuffer()),
        reinterpret_cast<const int*>(contextLens->specialBuffer()), numKvHeads, headDim, blockSize, maxBlocksPerSeq,
        static_cast<int>(pool->sizeAt(0)), newLen, batch, pool->offset(), pool->strideAt(0), pool->strideAt(1),
        pool->strideAt(2), pool->strideAt(3), entries->offset(), entries->strideAt(0), entries->strideAt(1),
        entries->strideAt(2), entries->strideAt(3), pageTables->offset(), pageTables->strideAt(0),
        pageTables->strideAt(1), contextLens->offset(), contextLens->strideAt(0));
}

// Decode launch sized from the device: the AccT scores (double when T=double, float
// otherwise) for the whole addressable context (maxBlocksPerSeq * blockSize) go in shared
// memory up to the device's opt-in per-block limit; beyond it they go in a stream-ordered
// global scratch row per (batch, head). Never truncated.
template <typename T>
static void launchPagedAttentionDecode(NDArray* query, NDArray* keyBlockPool, NDArray* valueBlockPool,
                                       NDArray* pageTables, NDArray* contextLens, NDArray* output,
                                       int batch, int numHeads, int numKvHeads, int headDim, int blockSize,
                                       int maxBlocksPerSeq, double scaleValue, LaunchContext* context,
                                       PointersManager& pm, dim3 named) {
    using AccT = typename AccType<T>::type;
    const AccT scale = static_cast<AccT>(scaleValue);
    auto kernel = pagedAttentionDecodeKernel<T>;

    // Shared layout (must match the kernel): qVec[headDim] of T padded to AccT's alignment, then scores.
    const size_t maxCtxLen = static_cast<size_t>(maxBlocksPerSeq) * static_cast<size_t>(blockSize);
    const size_t qVecPadded = (static_cast<size_t>(headDim) * sizeof(T) + sizeof(AccT) - 1) & ~(sizeof(AccT) - 1);
    const size_t scoresBytes = maxCtxLen * sizeof(AccT);

    int device = 0;
    pagedCheckCuda(cudaGetDevice(&device), "pagedAttentionForward: cudaGetDevice failed");
    int optInSharedPerBlock = 0;
    pagedCheckCuda(cudaDeviceGetAttribute(&optInSharedPerBlock, cudaDevAttrMaxSharedMemoryPerBlockOptin, device),
                   "pagedAttentionForward: shared memory limit query failed");
    cudaFuncAttributes attributes;
    pagedCheckCuda(cudaFuncGetAttributes(&attributes, kernel), "pagedAttentionForward: kernel attribute query failed");

    // The named z is a floor on the dynamic shared bytes.
    size_t dynamicShared = std::max<size_t>(qVecPadded + scoresBytes, named.z);
    AccT* scoresGlobal = nullptr;
    if (attributes.sharedSizeBytes + dynamicShared > static_cast<size_t>(optInSharedPerBlock)) {
        dynamicShared = std::max<size_t>(qVecPadded, named.z);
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

    BUILD_DOUBLE_SELECTOR(keyBlockPool->dataType(), newKeys->dataType(), launchPagedKvAppendPair,
                          (keyBlockPool, newKeys, pageTables, contextLens, numKvHeads, headDim, blockSize,
                           maxBlocksPerSeq, newLen, batch, stream, appendNamed),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    BUILD_DOUBLE_SELECTOR(valueBlockPool->dataType(), newValues->dataType(), launchPagedKvAppendPair,
                          (valueBlockPool, newValues, pageTables, contextLens, numKvHeads, headDim, blockSize,
                           maxBlocksPerSeq, newLen, batch, stream, appendNamed),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    // Launch-error check only: the pools are consumed in stream order, no host sync.
    DebugHelper::checkGlobalErrorCode("pagedKvCacheAppend: kernel launch failed");
    NDArray::registerSpecialUse({keyBlockPool, valueBlockPool},
                                {newKeys, newValues, pageTables, contextLens, keyBlockPool, valueBlockPool});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
