/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

#include <ops/declarable/helpers/cascade_attention.h>
#include <ops/declarable/helpers/reproducible_math.h>
#include <array/DataTypeUtils.h>
#include <array/NDArray.h>
#include <helpers/DebugHelper.h>
#include <math/templatemath.h>
#include <cuda_runtime.h>
#include <cfloat>

#include "execution/cuda/LaunchDims.h"

namespace sd {
namespace ops {
namespace helpers {

// Named geometry for a one-block-per-item kernel: x = grid cap, y = block, z = shared-memory floor (LaunchDims.h).
// The kernel does not stride over blocks and block-reduces, so an environment-overridden axis it cannot honour is
// rejected here (fail closed, never clamped) -- before any prepareSpecialUse bracket opens.
static dim3 namedBlockDims(const char* key, LongType blocks, int minBlock, int maxBlock, int quantum) {
  const dim3 named = getLaunchDims(key);
  const int block = static_cast<int>(named.y);
  if (block < minBlock || block > maxBlock || block % quantum != 0)
    THROW_EXCEPTION((std::string(key) + ": block " + std::to_string(block) + " must be a multiple of " +
                     std::to_string(quantum) + " in [" + std::to_string(minBlock) + ", " + std::to_string(maxBlock) +
                     "]").c_str());
  if (static_cast<int>(named.z) < 0 || named.z > 48u * 1024u)
    THROW_EXCEPTION((std::string(key) + ": shared-memory floor " + std::to_string(static_cast<int>(named.z)) +
                     " must be in [0, 49152]").c_str());
  if (blocks > static_cast<LongType>(named.x))
    THROW_EXCEPTION((std::string(key) + ": grid cap " + std::to_string(named.x) + " does not cover " +
                     std::to_string(blocks) + " blocks; the kernel maps one block per item and does not stride")
                        .c_str());
  return dim3(static_cast<unsigned int>(blocks), named.y, named.z);
}

/**
 * Cascade Attention CUDA kernel.
 *
 * Each block handles one (batch, head, queryPos) triple.
 * The block iterates over KV chunks, computing per-chunk attention
 * and merging results via log-sum-exp.
 *
 * Threads cooperate on the dot product (Q @ K^T) and weighted sum (attn @ V)
 * using shared memory reductions.
 */

// Accumulator type: double when T=double for precision, float otherwise.
template <typename T>
struct AccType { using type = float; };
template <>
struct AccType<double> { using type = double; };

// NaN-propagating max at AccT's own precision (fmaxf for float, fmax for double).
template <typename AccT>
SD_DEVICE SD_INLINE AccT cascadeMax(AccT a, AccT b);
template <>
SD_DEVICE SD_INLINE float cascadeMax<float>(float a, float b) { return fmaxf(a, b); }
template <>
SD_DEVICE SD_INLINE double cascadeMax<double>(double a, double b) { return fmax(a, b); }

// Softmax exponent on a max-subtracted (<=0) score: matches CPU cascade_attention.cpp and RowGraph exp.
template <typename AccT>
SD_DEVICE SD_INLINE AccT cascadeSoftmaxExp(AccT x) {
    return sd::math::sd_exp<AccT, AccT>(x);
}

// Strict-greater warp/block max (matching original `if (score > chunkMax) chunkMax = score;`).
template <typename AccT>
SD_DEVICE SD_INLINE AccT cascadeBlockStrictMax(AccT val, AccT* sWarp) {
    const int tid = threadIdx.x;
    for (int offset = 16; offset > 0; offset >>= 1) {
        AccT other = __shfl_down_sync(0xffffffffu, val, offset);
        if (other > val) val = other;
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int numWarps = blockDim.x >> 5;
    if (lane == 0) sWarp[warp] = val;
    __syncthreads();
    if (warp == 0) {
        AccT w = (lane < numWarps) ? sWarp[lane] : -DataTypeUtils::infOrMax<AccT>();
        for (int offset = 16; offset > 0; offset >>= 1) {
            AccT other = __shfl_down_sync(0xffffffffu, w, offset);
            if (other > w) w = other;
        }
        if (lane == 0) sWarp[0] = w;
    }
    __syncthreads();
    return sWarp[0];
}

template <typename T>
static SD_KERNEL __launch_bounds__(128, 4) void cascadeAttentionKernel(const void* vQuery,
                                              const void* vKey,
                                              const void* vValue,
                                              void* vOutput,
                                              const LongType queryLen,
                                              const LongType kvLen,
                                              const LongType headDim,
                                              const LongType qBatchStride,
                                              const LongType qHeadStride,
                                              const LongType qSeqStride,
                                              const LongType qDimStride,
                                              const LongType kBatchStride,
                                              const LongType kHeadStride,
                                              const LongType kSeqStride,
                                              const LongType kDimStride,
                                              const LongType vBatchStride,
                                              const LongType vHeadStride,
                                              const LongType vSeqStride,
                                              const LongType vDimStride,
                                              const LongType oBatchStride,
                                              const LongType oHeadStride,
                                              const LongType oSeqStride,
                                              const LongType oDimStride,
                                              const int chunkSize,
                                              const typename AccType<T>::type scale,
                                              const bool useQCache,
                                              const bool useChunkScoreCache) {
    using AccT = typename AccType<T>::type;

    auto query = reinterpret_cast<const T*>(vQuery);
    auto key = reinterpret_cast<const T*>(vKey);
    auto value = reinterpret_cast<const T*>(vValue);
    auto output = reinterpret_cast<T*>(vOutput);

    const LongType b = blockIdx.x;
    const LongType h = blockIdx.y;
    const LongType q = blockIdx.z;
    const int tid = threadIdx.x;

    extern __shared__ char sharedMem[];
    AccT* sdata = reinterpret_cast<AccT*>(sharedMem);

    const LongType qBase = b * qBatchStride + h * qHeadStride + q * qSeqStride;
    const LongType oBase = b * oBatchStride + h * oHeadStride + q * oSeqStride;
    const LongType khBase = b * kBatchStride + h * kHeadStride;
    const LongType vhBase = b * vBatchStride + h * vHeadStride;

    // Shared memory layout:
    //   outAccum[headDim] | chunkOut[headDim] | tileBuf[blockDim.x]
    //   [| qCache[headDim]] [| chunkScores[chunkSize]]
    AccT* outAccum = sdata;
    AccT* chunkOut = outAccum + headDim;
    AccT* tileBuf = chunkOut + headDim;
    AccT* qCache = useQCache ? (tileBuf + blockDim.x) : nullptr;
    AccT* chunkScores = useChunkScoreCache ? (qCache + headDim) : nullptr;

    // Register-resident accumulator fast path when headDim <= blockDim.x (covers <= 128).
    const bool regAccumPath = (headDim <= static_cast<LongType>(blockDim.x));
    AccT outReg = static_cast<AccT>(0);

    if (!regAccumPath) {
        for (int d = tid; d < headDim; d += blockDim.x) {
            outAccum[d] = static_cast<AccT>(0);
        }
    }
    if (useQCache && kvLen > 0) {
        for (int d = tid; d < headDim; d += blockDim.x) {
            qCache[d] = static_cast<AccT>(query[qBase + d * qDimStride]);
        }
    }
    __syncthreads();

    auto computeScore = [&](LongType kPos) -> AccT {
        AccT dot = static_cast<AccT>(0);
        const LongType kBase = khBase + kPos * kSeqStride;
        if (useQCache) {
            for (LongType d = 0; d < headDim; d++) {
                const AccT prod = reproducible::multiply<AccT>(
                    qCache[d], static_cast<AccT>(key[kBase + d * kDimStride]));
                dot = reproducible::add<AccT>(dot, prod);
            }
        } else {
            for (LongType d = 0; d < headDim; d++) {
                const AccT prod = reproducible::multiply<AccT>(
                    static_cast<AccT>(query[qBase + d * qDimStride]),
                    static_cast<AccT>(key[kBase + d * kDimStride]));
                dot = reproducible::add<AccT>(dot, prod);
            }
        }
        return reproducible::multiply<AccT>(dot, scale);
    };

    AccT globalMax = -DataTypeUtils::infOrMax<AccT>();
    AccT globalSumExp = static_cast<AccT>(0);

    // Process KV in chunks
    for (LongType chunkStart = 0; chunkStart < kvLen; chunkStart += chunkSize) {
        const LongType chunkEnd = min(chunkStart + static_cast<LongType>(chunkSize), kvLen);
        const LongType chunkLen = chunkEnd - chunkStart;

        // Pass 1: all blockDim.x threads compute per-key sequential reproducible dot products
        // in parallel across chunkLen (0-ULP bit-exact with serial dot), cache scores when
        // chunkScores fits in shared memory, and warp-reduce chunkMax.
        AccT localMax = -DataTypeUtils::infOrMax<AccT>();
        for (LongType k2 = tid; k2 < chunkLen; k2 += blockDim.x) {
            const AccT score = computeScore(chunkStart + k2);
            if (useChunkScoreCache) chunkScores[k2] = score;
            if (score > localMax) localMax = score;
        }
        const AccT chunkMax = cascadeBlockStrictMax<AccT>(localMax, tileBuf);

        // Pass 2: compute chunk softmax weights and accumulate weighted values in exact
        // sequential k2 = 0..chunkLen-1 order (0-ULP bit-exact with serial accumulation).
        AccT chunkReg = static_cast<AccT>(0);
        if (!regAccumPath) {
            for (int d = tid; d < headDim; d += blockDim.x) {
                chunkOut[d] = static_cast<AccT>(0);
            }
        }

        AccT chunkSumExp2 = static_cast<AccT>(0);
        if (useChunkScoreCache) {
            for (LongType k2 = tid; k2 < chunkLen; k2 += blockDim.x) {
                chunkScores[k2] = cascadeSoftmaxExp<AccT>(
                    reproducible::subtract<AccT>(chunkScores[k2], chunkMax));
            }
            __syncthreads();

            if (regAccumPath) {
                const bool activeDim = (tid < headDim);
                const LongType vDimOff = static_cast<LongType>(tid) * vDimStride;
                for (LongType k2 = 0; k2 < chunkLen; k2++) {
                    const AccT w = chunkScores[k2];
                    chunkSumExp2 = reproducible::add<AccT>(chunkSumExp2, w);
                    if (activeDim) {
                        const LongType vIdx = vhBase + (chunkStart + k2) * vSeqStride + vDimOff;
                        chunkReg = reproducible::add<AccT>(
                            chunkReg, reproducible::multiply<AccT>(w, static_cast<AccT>(value[vIdx])));
                    }
                }
            } else {
                for (LongType k2 = 0; k2 < chunkLen; k2++) {
                    const AccT w = chunkScores[k2];
                    chunkSumExp2 = reproducible::add<AccT>(chunkSumExp2, w);
                    const LongType vBase = vhBase + (chunkStart + k2) * vSeqStride;
                    for (int d = tid; d < headDim; d += blockDim.x) {
                        const AccT wv = reproducible::multiply<AccT>(w, static_cast<AccT>(value[vBase + d * vDimStride]));
                        chunkOut[d] = reproducible::add<AccT>(chunkOut[d], wv);
                    }
                }
            }
            __syncthreads();
        } else {
            // Strip-mined fallback for very large chunkSize: still computes blockDim.x keys in parallel.
            if (!regAccumPath) __syncthreads();
            for (LongType tile = 0; tile < chunkLen; tile += blockDim.x) {
                const LongType tileLen = min(static_cast<LongType>(blockDim.x), chunkLen - tile);
                if (tid < tileLen) {
                    const AccT score = computeScore(chunkStart + tile + tid);
                    tileBuf[tid] = cascadeSoftmaxExp<AccT>(reproducible::subtract<AccT>(score, chunkMax));
                }
                __syncthreads();

                if (regAccumPath) {
                    const bool activeDim = (tid < headDim);
                    const LongType vDimOff = static_cast<LongType>(tid) * vDimStride;
                    for (LongType j = 0; j < tileLen; j++) {
                        const AccT w = tileBuf[j];
                        chunkSumExp2 = reproducible::add<AccT>(chunkSumExp2, w);
                        if (activeDim) {
                            const LongType vIdx = vhBase + (chunkStart + tile + j) * vSeqStride + vDimOff;
                            chunkReg = reproducible::add<AccT>(
                                chunkReg, reproducible::multiply<AccT>(w, static_cast<AccT>(value[vIdx])));
                        }
                    }
                } else {
                    for (LongType j = 0; j < tileLen; j++) {
                        const AccT w = tileBuf[j];
                        chunkSumExp2 = reproducible::add<AccT>(chunkSumExp2, w);
                        const LongType vBase = vhBase + (chunkStart + tile + j) * vSeqStride;
                        for (int d = tid; d < headDim; d += blockDim.x) {
                            const AccT wv = reproducible::multiply<AccT>(w, static_cast<AccT>(value[vBase + d * vDimStride]));
                            chunkOut[d] = reproducible::add<AccT>(chunkOut[d], wv);
                        }
                    }
                }
                __syncthreads();
            }
        }

        // Merge chunk result with global accumulator (log-sum-exp)
        if (chunkStart == 0) {
            globalMax = chunkMax;
            globalSumExp = chunkSumExp2;
            if (regAccumPath) {
                outReg = chunkReg;
            } else {
                for (int d = tid; d < headDim; d += blockDim.x) {
                    outAccum[d] = chunkOut[d];
                }
            }
        } else {
            const AccT newMax = cascadeMax<AccT>(globalMax, chunkMax);
            const AccT globalRescale = cascadeSoftmaxExp<AccT>(reproducible::subtract<AccT>(globalMax, newMax));
            const AccT chunkRescale = cascadeSoftmaxExp<AccT>(reproducible::subtract<AccT>(chunkMax, newMax));

            globalSumExp = reproducible::add<AccT>(
                reproducible::multiply<AccT>(globalSumExp, globalRescale),
                reproducible::multiply<AccT>(chunkSumExp2, chunkRescale));

            if (regAccumPath) {
                outReg = reproducible::add<AccT>(
                    reproducible::multiply<AccT>(outReg, globalRescale),
                    reproducible::multiply<AccT>(chunkReg, chunkRescale));
            } else {
                for (int d = tid; d < headDim; d += blockDim.x) {
                    outAccum[d] = reproducible::add<AccT>(
                        reproducible::multiply<AccT>(outAccum[d], globalRescale),
                        reproducible::multiply<AccT>(chunkOut[d], chunkRescale));
                }
            }
            globalMax = newMax;
        }
        if (!regAccumPath) __syncthreads();
    }

    // Write normalized output (FULLY_WRITING: kvLen == 0 writes zero rows).
    if (regAccumPath) {
        if (tid < headDim) {
            output[oBase + static_cast<LongType>(tid) * oDimStride] =
                kvLen > 0 ? static_cast<T>(reproducible::divide<AccT>(outReg, globalSumExp)) : static_cast<T>(0.0f);
        }
    } else {
        for (int d = tid; d < headDim; d += blockDim.x) {
            output[oBase + d * oDimStride] =
                kvLen > 0 ? static_cast<T>(reproducible::divide<AccT>(outAccum[d], globalSumExp)) : static_cast<T>(0.0f);
        }
    }
}

template <typename T>
static void cascadeAttentionLauncher(LaunchContext* context,
                                      NDArray* query, NDArray* key, NDArray* value,
                                      NDArray* output, int chunkSize, double scale, dim3 dims) {
    using AccT = typename AccType<T>::type;
    auto stream = context->getCudaStream();

    auto batch = query->sizeAt(0);
    auto heads = query->sizeAt(1);
    auto queryLen = query->sizeAt(2);
    auto headDim = query->sizeAt(3);
    auto kvLen = key->sizeAt(2);

    auto qStrides = query->stridesOf();
    auto kStrides = key->stridesOf();
    auto vStrides = value->stridesOf();
    auto oStrides = output->stridesOf();

    // Grid: (batch, heads, queryLen) -- structural; the named x is a cap validated by the public entry.
    dim3 grid(batch, heads, queryLen);
    int blockSize = static_cast<int>(dims.y);
    constexpr size_t kMaxStaticSmemBytes = 48u * 1024u;
    const size_t minShared = static_cast<size_t>(headDim * 2 + blockSize) * sizeof(AccT);
    const size_t withQCache = minShared + static_cast<size_t>(headDim) * sizeof(AccT);
    const bool useQCache = (withQCache <= kMaxStaticSmemBytes);
    const size_t withChunkScores =
        useQCache && chunkSize > 0 ? (withQCache + static_cast<size_t>(chunkSize) * sizeof(AccT)) : (kMaxStaticSmemBytes + 1u);
    const bool useChunkScoreCache = (withChunkScores <= kMaxStaticSmemBytes);
    const size_t neededShared = useChunkScoreCache ? withChunkScores : (useQCache ? withQCache : minShared);
    size_t sharedSize = std::max<size_t>(neededShared, dims.z);

    // An empty KV cache (kvLen == 0) owns no device buffer and the kernel never reads key/value then: it only
    // writes the zero rows the FULLY_WRITING contract promises. Pass null rather than ask an empty array for a buffer.
    const void* keyBuffer = kvLen > 0 ? key->specialBuffer() : nullptr;
    const void* valueBuffer = kvLen > 0 ? value->specialBuffer() : nullptr;

    cascadeAttentionKernel<T><<<grid, blockSize, sharedSize, *stream>>>(
        query->specialBuffer(),
        keyBuffer,
        valueBuffer,
        output->specialBuffer(),
        queryLen, kvLen, headDim,
        qStrides[0], qStrides[1], qStrides[2], qStrides[3],
        kStrides[0], kStrides[1], kStrides[2], kStrides[3],
        vStrides[0], vStrides[1], vStrides[2], vStrides[3],
        oStrides[0], oStrides[1], oStrides[2], oStrides[3],
        chunkSize,
        static_cast<AccT>(scale),
        useQCache,
        useChunkScoreCache);
    DebugHelper::checkGlobalErrorCode("cascadeAttentionKernel failed");
}

void cascadeAttention(LaunchContext* context,
                           NDArray* query, NDArray* key, NDArray* value,
                           NDArray* output, int chunkSize, double scale) {
    // Validated before the bracket opens: the kernel tree-reduces over blockDim.x, so a non-power-of-two block is wrong.
    const dim3 dims = namedBlockDims("cascade_attention", query->sizeAt(0) * query->sizeAt(1) * query->sizeAt(2), 32, 128, 32);
    if ((dims.y & (dims.y - 1)) != 0)
        THROW_EXCEPTION("cascade_attention: the named block must be a power of two (the kernel tree-reduces over blockDim.x)");

    // An empty KV cache has no data to bring to the device: it stays out of the use brackets (null entries are skipped).
    NDArray* keyUse = key->isEmpty() ? nullptr : key;
    NDArray* valueUse = value->isEmpty() ? nullptr : value;
    NDArray::prepareSpecialUse({output}, {query, keyUse, valueUse});
    BUILD_SINGLE_SELECTOR(query->dataType(), cascadeAttentionLauncher,
                          (context, query, key, value, output, chunkSize, scale, dims),
                          SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({output}, {query, keyUse, valueUse});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
