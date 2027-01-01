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
// Speculative decoding CUDA kernels.
// Tree-based rejection sampling and greedy verification for draft+target model inference.
//

#include <cuda_runtime.h>
#include <helpers/DebugHelper.h>
#include <helpers/MmulHelper.h>
#include <execution/cuda/LaunchDims.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <array/NDArray.h>
#include <array/NDArrayFactory.h>
#include <types/float16.h>
#include <ops/declarable/helpers/sampling_penalties.h>
#include <ops/declarable/helpers/speculative_decoding.h>
#include <ops/declarable/helpers/token_sample_semantics.h>

#include <limits>
#include <type_traits>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

//////////////////////////////////////////////////////////////////////////////
// Sampled speculative verification (see speculative_decoding.h for the contract).
//
// One block per batch element. The accept tests are sequential scalar lookups (thread 0); the residual /
// bonus draw then runs as a cooperative index-order inverse-CDF scan over the vocabulary: a contiguous chunk
// per thread, the chunk masses, one thread walking them to the chunk holding u * totalMass and then that
// chunk's tokens. Correct for ANY block size (the launch registry's BLOCK is free).
//////////////////////////////////////////////////////////////////////////////

static constexpr LongType kSpecSplitStagingBytes = 65536;
static constexpr LongType kSpecSplitMinColumnsPerThread = 8;

// Coalesced shared-memory index-order scan over one contiguous chunk [winStart, winEnd).
// All threads load tiles of blockDim.x weights coalesced into tileW[], and thread 0 walks
// tileW[] in exact ascending index order until cumulative >= target.
template <typename AccT, typename WeightFn>
static SD_DEVICE LongType indexOrderDrawChunkCoalesced(WeightFn weight, LongType winStart, LongType winEnd,
                                                       AccT startCumulative, AccT target, LongType fallbackToken,
                                                       AccT* tileW, LongType* drawn) {
    const AccT zero = static_cast<AccT>(0);
    if (threadIdx.x == 0) *drawn = -1;
    __syncthreads();
    AccT cumulative = startCumulative;
    for (LongType base = winStart; base < winEnd; base += static_cast<LongType>(blockDim.x)) {
        const LongType v = base + static_cast<LongType>(threadIdx.x);
        tileW[threadIdx.x] = v < winEnd ? weight(v) : zero;
        __syncthreads();
        if (threadIdx.x == 0) {
            const LongType rem = winEnd - base;
            const LongType tileLen = rem < static_cast<LongType>(blockDim.x) ? rem : static_cast<LongType>(blockDim.x);
            for (LongType i = 0; i < tileLen; ++i) {
                const AccT w = tileW[i];
                if (w > zero) {
                    cumulative += w;
                    if (cumulative >= target) {
                        *drawn = base + i;
                        break;
                    }
                }
            }
        }
        __syncthreads();
        if (*drawn >= 0) return *drawn;
    }
    return fallbackToken;
}

// Block-wide reduction of (mass, lastPositiveIdx) for any blockDim.x (power-of-two tree fold
// when blockDim.x is a power of two, linear thread-0 fold otherwise).
template <typename AccT>
static SD_DEVICE void specReduceMassAndLast(AccT localMass, LongType localLast, LongType* sLast, AccT* sMass,
                                            AccT& outMass, LongType& outLast) {
    sMass[threadIdx.x] = localMass;
    sLast[threadIdx.x] = localLast;
    __syncthreads();
    if ((blockDim.x & (blockDim.x - 1)) == 0) {
        for (unsigned int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) {
                sMass[threadIdx.x] += sMass[threadIdx.x + stride];
                const LongType otherLast = sLast[threadIdx.x + stride];
                if (otherLast > sLast[threadIdx.x]) sLast[threadIdx.x] = otherLast;
            }
            __syncthreads();
        }
        outMass = sMass[0];
        outLast = sLast[0];
    } else {
        if (threadIdx.x == 0) {
            AccT total = static_cast<AccT>(0);
            LongType bestLast = -1;
            for (unsigned int i = 0; i < blockDim.x; ++i) {
                total += sMass[i];
                if (sLast[i] > bestLast) bestLast = sLast[i];
            }
            sMass[0] = total;
            sLast[0] = bestLast;
        }
        __syncthreads();
        outMass = sMass[0];
        outLast = sLast[0];
    }
}

// Every thread of the block calls this. Draws the first index (index order) whose running positive weight
// reaches uniform * totalMass; the last positive index when rounding leaves none; -1 when no weight is
// positive. The result is returned to every thread (through *drawn).
template <typename AccT, typename WeightFn>
static SD_DEVICE LongType indexOrderDrawBlock(WeightFn weight, LongType vocabSize, AccT uniform,
                                              LongType* chunkLast, AccT* chunkMass, LongType* drawn) {
    const AccT zero = static_cast<AccT>(0);
    const LongType chunk = (vocabSize + blockDim.x - 1) / blockDim.x;
    const LongType origin = static_cast<LongType>(threadIdx.x) * chunk;
    const LongType chunkStart = origin < vocabSize ? origin : vocabSize;
    const LongType chunkEnd = chunkStart + chunk < vocabSize ? chunkStart + chunk : vocabSize;
    AccT mass = zero;
    LongType last = -1;
    for (LongType v = chunkStart; v < chunkEnd; v++) {
        const AccT w = weight(v);
        if (w > zero) {
            mass += w;
            last = v;
        }
    }
    chunkMass[threadIdx.x] = mass;
    chunkLast[threadIdx.x] = last;
    __syncthreads();

    if (threadIdx.x == 0) {
        AccT total = zero;
        LongType lastAll = -1;
        for (unsigned int c = 0; c < blockDim.x; c++) {
            if (chunkLast[c] < 0) continue;
            total += chunkMass[c];
            lastAll = chunkLast[c];
        }
        LongType token = -1;
        if (lastAll >= 0) {
            const AccT target = uniform * total;
            token = lastAll;
            AccT cumulative = zero;
            for (unsigned int c = 0; c < blockDim.x; c++) {
                if (chunkLast[c] < 0) continue;
                const AccT next = cumulative + chunkMass[c];
                if (next >= target) {
                    token = chunkLast[c];
                    for (LongType v = static_cast<LongType>(c) * chunk; v < chunkLast[c]; v++) {
                        const AccT w = weight(v);
                        if (w > zero) {
                            cumulative += w;
                            if (cumulative >= target) {
                                token = v;
                                break;
                            }
                        }
                    }
                    break;
                }
                cumulative = next;
            }
        }
        *drawn = token;
    }
    __syncthreads();
    return *drawn;
}

// Every operand is addressed through its OWN device shapeInfo (C or F order, offset, stepped or permuted views):
// the target / draft rows through their three strides, the ids, uniforms, tokens and counts through
// speculativeElementOffset over their logical C-order index. Each pointer is the view-shifted specialBuffer, so
// every offset is relative to it. The ids are read in their own storage type I (speculativeDraftIdValue).
template <typename T, typename I>
static SD_KERNEL void treeSpeculativeSamplingKernel(
    const T* __restrict__ targetProbs, const LongType* targetInfo,      // [B, K+1, V]
    const T* __restrict__ draftProbs, const LongType* draftInfo,        // [B, K, V] or nullptr (point-mass drafts)
    const I* __restrict__ draftTokenIds, const LongType* idsInfo,       // B * K ids, any rank
    const float* __restrict__ randVals, const LongType* randInfo,       // B * (K+1) uniforms
    LongType* __restrict__ outputTokenIds, const LongType* outInfo,     // B * (K+1) tokens
    LongType* __restrict__ numAccepted, const LongType* acceptedInfo,   // B counts
    const LongType rootSeed, const LongType rowBase,                    // the Philox stream when randVals is null
    const LongType batchSize,
    const LongType maxSpecLen,
    const LongType vocabSize) {
    using AccT = typename std::conditional<std::is_same<T, double>::value, double, float>::type;
    extern __shared__ unsigned char specSharedRaw[];
    LongType* chunkLast = reinterpret_cast<LongType*>(specSharedRaw);
    AccT* chunkMass = reinterpret_cast<AccT*>(chunkLast + blockDim.x);
    __shared__ LongType scalars[3];  // accepted, rejected draft token (-1 = none), drawn token

    const LongType b = blockIdx.x;
    if (b >= batchSize) return;
    const AccT zero = static_cast<AccT>(0);
    const AccT one = static_cast<AccT>(1);

    const LongType* tStrides = shape::stride(targetInfo);
    const LongType* dStrides = draftProbs != nullptr ? shape::stride(draftInfo) : nullptr;
    const T* batchTarget = targetProbs + b * tStrides[0];
    const T* batchDraft = draftProbs != nullptr ? draftProbs + b * dStrides[0] : nullptr;
    auto targetAt = [&](LongType r, LongType v) {
        return static_cast<AccT>(batchTarget[r * tStrides[1] + v * tStrides[2]]);
    };
    auto draftAt = [&](LongType r, LongType v) {
        return static_cast<AccT>(batchDraft[r * dStrides[1] + v * dStrides[2]]);
    };
    auto draftIdAt = [&](LongType r) {
        return speculativeDraftIdValue<I>(draftTokenIds[speculativeElementOffset(idsInfo, b * maxSpecLen + r)]);
    };
    // The caller's uniforms, or none: then uniform i of the flat [B, K+1] block is drawn here as
    // tokenSampleUniform(rootSeed, rowBase + i, draw target), the value tokenSampleUniformsKernel would have stored.
    auto uniformAt = [&](LongType r) {
        const LongType i = b * (maxSpecLen + 1) + r;
        return randVals != nullptr
                   ? static_cast<AccT>(randVals[speculativeElementOffset(randInfo, i)])
                   : static_cast<AccT>(tokenSampleUniform(rootSeed, rowBase + i, kTokenSampleDrawTarget));
    };
    auto storeToken = [&](LongType i, LongType value) {
        outputTokenIds[speculativeElementOffset(outInfo, b * (maxSpecLen + 1) + i)] = value;
    };

    for (LongType i = threadIdx.x; i <= maxSpecLen; i += blockDim.x) storeToken(i, -1);
    __syncthreads();

    if (threadIdx.x == 0) {
        LongType proposed = 0;
        while (proposed < maxSpecLen && draftIdAt(proposed) >= 0) ++proposed;
        LongType accepted = 0;
        LongType rejectedToken = -1;
        for (LongType r = 0; r < proposed; ++r) {
            const LongType draftToken = draftIdAt(r);
            const AccT p = draftToken < vocabSize ? targetAt(r, draftToken) : zero;
            const AccT q = batchDraft != nullptr ? (draftToken < vocabSize ? draftAt(r, draftToken) : zero) : one;
            // q(d) = 0 cannot happen for a token drawn from q; when it does the target's own mass decides.
            const AccT ratio = q > zero ? (p / q < one ? p / q : one) : (p > zero ? one : zero);
            if (uniformAt(r) < ratio) {
                storeToken(accepted, draftToken);
                ++accepted;
            } else {
                rejectedToken = draftToken;
                break;
            }
        }
        scalars[0] = accepted;
        scalars[1] = rejectedToken;
    }
    __syncthreads();
    const LongType accepted = scalars[0];
    const LongType rejectedToken = scalars[1];

    // The emitted token: the residual max(0, p - q) of the rejected row, else the bonus row. A residual
    // without mass is numerically impossible after a genuine rejection; the target row is then the
    // distribution to draw from.
    const AccT u = uniformAt(maxSpecLen);
    LongType token = -1;
    if (rejectedToken >= 0) {
        token = indexOrderDrawBlock<AccT>(
            [&](LongType v) {
                const AccT p = targetAt(accepted, v);
                const AccT q = batchDraft != nullptr ? draftAt(accepted, v) : (v == rejectedToken ? one : zero);
                const AccT residual = p - q;
                return residual > zero ? residual : zero;
            },
            vocabSize, u, chunkLast, chunkMass, &scalars[2]);
    }
    if (token < 0) {
        token = indexOrderDrawBlock<AccT>([&](LongType v) { return targetAt(accepted, v); }, vocabSize, u,
                                          chunkLast, chunkMass, &scalars[2]);
    }
    if (threadIdx.x == 0) {
        storeToken(accepted, token < 0 ? 0 : token);
        numAccepted[speculativeElementOffset(acceptedInfo, b)] = accepted;
    }
}

// One block per probability row: the same index-order draw for the drafts a draft distribution produces. Row r's
// element v is logical C-order element r * V + v of the probabilities, whatever their layout; the uniforms and
// tokens are read and written at their own logical index r (speculativeElementOffset over each device shapeInfo).
template <typename T>
static SD_KERNEL void probabilityRowSampleKernel(const T* __restrict__ probabilities, const LongType* probsInfo,
                                                 const float* __restrict__ uniforms, const LongType* uniformsInfo,
                                                 LongType* __restrict__ tokens, const LongType* tokensInfo,
                                                 const LongType rootSeed, const LongType firstRow,
                                                 const LongType vocabSize, const bool probsDenseC) {
    using AccT = typename std::conditional<std::is_same<T, double>::value, double, float>::type;
    extern __shared__ unsigned char specSharedRaw[];
    LongType* chunkLast = reinterpret_cast<LongType*>(specSharedRaw);
    AccT* chunkMass = reinterpret_cast<AccT*>(chunkLast + blockDim.x);
    __shared__ LongType drawn;
    const LongType r = blockIdx.x;
    const AccT u = uniforms != nullptr
                       ? static_cast<AccT>(uniforms[speculativeElementOffset(uniformsInfo, r)])
                       : static_cast<AccT>(tokenSampleUniform(rootSeed, firstRow + r, kTokenSampleDrawTarget));
    LongType token;
    if (probsDenseC) {
        const T* rowPtr = probabilities + r * vocabSize;
        token = indexOrderDrawBlock<AccT>(
            [&](LongType v) { return static_cast<AccT>(rowPtr[v]); }, vocabSize, u, chunkLast, chunkMass, &drawn);
    } else {
        token = indexOrderDrawBlock<AccT>(
            [&](LongType v) { return static_cast<AccT>(probabilities[speculativeElementOffset(probsInfo, r * vocabSize + v)]); },
            vocabSize, u, chunkLast, chunkMass, &drawn);
    }
    if (threadIdx.x == 0) tokens[speculativeElementOffset(tokensInfo, r)] = token < 0 ? 0 : token;
}

template <typename T>
static SD_KERNEL void probabilityRowSampleSplitKernel(const T* __restrict__ probabilities, const LongType* probsInfo,
                                                      LongType* __restrict__ partialLast,
                                                      typename std::conditional<std::is_same<T, double>::value, double, float>::type* __restrict__ partialMass,
                                                      const LongType vocabSize, const LongType chunkLen,
                                                      const LongType splits, const bool probsDenseC) {
    using AccT = typename std::conditional<std::is_same<T, double>::value, double, float>::type;
    extern __shared__ unsigned char specSharedRaw[];
    LongType* sLast = reinterpret_cast<LongType*>(specSharedRaw);
    AccT* sMass = reinterpret_cast<AccT*>(sLast + blockDim.x);

    const LongType chunk = blockIdx.x;
    const LongType r = blockIdx.y;
    const LongType begin = chunk * chunkLen;
    const LongType end = begin + chunkLen < vocabSize ? begin + chunkLen : vocabSize;
    const AccT zero = static_cast<AccT>(0);

    AccT localMass = zero;
    LongType localLast = -1;
    if (probsDenseC) {
        const T* rowPtr = probabilities + r * vocabSize;
        for (LongType v = begin + static_cast<LongType>(threadIdx.x); v < end; v += static_cast<LongType>(blockDim.x)) {
            const AccT w = static_cast<AccT>(rowPtr[v]);
            if (w > zero) {
                localMass += w;
                localLast = v;
            }
        }
    } else {
        for (LongType v = begin + static_cast<LongType>(threadIdx.x); v < end; v += static_cast<LongType>(blockDim.x)) {
            const AccT w = static_cast<AccT>(probabilities[speculativeElementOffset(probsInfo, r * vocabSize + v)]);
            if (w > zero) {
                localMass += w;
                localLast = v;
            }
        }
    }

    AccT chunkMass = zero;
    LongType chunkLast = -1;
    specReduceMassAndLast<AccT>(localMass, localLast, sLast, sMass, chunkMass, chunkLast);
    if (threadIdx.x == 0) {
        const LongType slot = r * splits + chunk;
        partialLast[slot] = chunkLast;
        partialMass[slot] = chunkMass;
    }
}

template <typename T>
static SD_KERNEL void probabilityRowSampleMergeKernel(
    const T* __restrict__ probabilities, const LongType* probsInfo, const float* __restrict__ uniforms,
    const LongType* uniformsInfo, const LongType* __restrict__ partialLast,
    const typename std::conditional<std::is_same<T, double>::value, double, float>::type* __restrict__ partialMass,
    LongType* __restrict__ tokens, const LongType* tokensInfo, const LongType rootSeed, const LongType firstRow,
    const LongType vocabSize, const LongType chunkLen, const LongType splits, const bool probsDenseC) {
    using AccT = typename std::conditional<std::is_same<T, double>::value, double, float>::type;
    extern __shared__ unsigned char specSharedRaw[];
    AccT* tileW = reinterpret_cast<AccT*>(specSharedRaw);
    __shared__ LongType winChunkShared;
    __shared__ LongType fallbackShared;
    __shared__ LongType drawnShared;
    __shared__ AccT startCumShared;
    __shared__ AccT targetShared;

    const LongType r = blockIdx.x;
    const AccT zero = static_cast<AccT>(0);
    if (threadIdx.x == 0) {
        const LongType* rowLast = partialLast + r * splits;
        const AccT* rowMass = partialMass + r * splits;
        AccT total = zero;
        LongType lastAll = -1;
        for (LongType c = 0; c < splits; ++c) {
            if (rowLast[c] < 0) continue;
            total += rowMass[c];
            lastAll = rowLast[c];
        }
        if (lastAll < 0) {
            winChunkShared = -1;
            fallbackShared = -1;
            startCumShared = zero;
            targetShared = zero;
        } else {
            const AccT u = uniforms != nullptr
                               ? static_cast<AccT>(uniforms[speculativeElementOffset(uniformsInfo, r)])
                               : static_cast<AccT>(tokenSampleUniform(rootSeed, firstRow + r, kTokenSampleDrawTarget));
            const AccT target = u * total;
            AccT cumulative = zero;
            LongType winC = -1;
            LongType winFallback = lastAll;
            for (LongType c = 0; c < splits; ++c) {
                if (rowLast[c] < 0) continue;
                const AccT next = cumulative + rowMass[c];
                if (next >= target) {
                    winC = c;
                    winFallback = rowLast[c];
                    break;
                }
                cumulative = next;
            }
            winChunkShared = winC;
            fallbackShared = winFallback;
            startCumShared = cumulative;
            targetShared = target;
        }
    }
    __syncthreads();

    LongType token = fallbackShared;
    const LongType winC = winChunkShared;
    if (winC >= 0) {
        const LongType winStart = winC * chunkLen;
        const LongType winEnd = winStart + chunkLen < vocabSize ? winStart + chunkLen : vocabSize;
        if (probsDenseC) {
            const T* rowPtr = probabilities + r * vocabSize;
            token = indexOrderDrawChunkCoalesced<AccT>(
                [&](LongType v) { return static_cast<AccT>(rowPtr[v]); }, winStart, winEnd, startCumShared,
                targetShared, fallbackShared, tileW, &drawnShared);
        } else {
            token = indexOrderDrawChunkCoalesced<AccT>(
                [&](LongType v) {
                    return static_cast<AccT>(probabilities[speculativeElementOffset(probsInfo, r * vocabSize + v)]);
                },
                winStart, winEnd, startCumShared, targetShared, fallbackShared, tileW, &drawnShared);
        }
    }
    if (threadIdx.x == 0) tokens[speculativeElementOffset(tokensInfo, r)] = token < 0 ? 0 : token;
}

template <typename T, typename I>
static SD_KERNEL void treeSpeculativeSamplingSplitKernel(
    const T* __restrict__ targetProbs, const LongType* targetInfo, const T* __restrict__ draftProbs,
    const LongType* draftInfo, const I* __restrict__ draftTokenIds, const LongType* idsInfo,
    const float* __restrict__ randVals, const LongType* randInfo, LongType* __restrict__ partialTgtLast,
    LongType* __restrict__ partialResLast,
    typename std::conditional<std::is_same<T, double>::value, double, float>::type* __restrict__ partialTgtMass,
    typename std::conditional<std::is_same<T, double>::value, double, float>::type* __restrict__ partialResMass,
    const LongType rootSeed, const LongType rowBase, const LongType batchSize, const LongType maxSpecLen,
    const LongType vocabSize, const LongType chunkLen, const LongType splits) {
    using AccT = typename std::conditional<std::is_same<T, double>::value, double, float>::type;
    extern __shared__ unsigned char specSharedRaw[];
    LongType* sLast = reinterpret_cast<LongType*>(specSharedRaw);
    AccT* sMass = reinterpret_cast<AccT*>(sLast + blockDim.x);
    __shared__ LongType scalars[2];  // accepted, rejectedToken

    const LongType chunk = blockIdx.x;
    const LongType b = blockIdx.y;
    if (b >= batchSize) return;
    const AccT zero = static_cast<AccT>(0);
    const AccT one = static_cast<AccT>(1);

    const LongType* tStrides = shape::stride(targetInfo);
    const LongType* dStrides = draftProbs != nullptr ? shape::stride(draftInfo) : nullptr;
    const T* batchTarget = targetProbs + b * tStrides[0];
    const T* batchDraft = draftProbs != nullptr ? draftProbs + b * dStrides[0] : nullptr;

    if (threadIdx.x == 0) {
        LongType proposed = 0;
        while (proposed < maxSpecLen &&
               speculativeDraftIdValue<I>(draftTokenIds[speculativeElementOffset(idsInfo, b * maxSpecLen + proposed)]) >= 0) {
            ++proposed;
        }
        LongType accepted = 0;
        LongType rejectedToken = -1;
        for (LongType r = 0; r < proposed; ++r) {
            const LongType draftToken =
                speculativeDraftIdValue<I>(draftTokenIds[speculativeElementOffset(idsInfo, b * maxSpecLen + r)]);
            const AccT p = draftToken < vocabSize ? static_cast<AccT>(batchTarget[r * tStrides[1] + draftToken * tStrides[2]]) : zero;
            const AccT q = batchDraft != nullptr
                               ? (draftToken < vocabSize ? static_cast<AccT>(batchDraft[r * dStrides[1] + draftToken * dStrides[2]]) : zero)
                               : one;
            const AccT ratio = q > zero ? (p / q < one ? p / q : one) : (p > zero ? one : zero);
            const LongType uIdx = b * (maxSpecLen + 1) + r;
            const AccT u = randVals != nullptr
                               ? static_cast<AccT>(randVals[speculativeElementOffset(randInfo, uIdx)])
                               : static_cast<AccT>(tokenSampleUniform(rootSeed, rowBase + uIdx, kTokenSampleDrawTarget));
            if (u < ratio) {
                ++accepted;
            } else {
                rejectedToken = draftToken;
                break;
            }
        }
        scalars[0] = accepted;
        scalars[1] = rejectedToken;
    }
    __syncthreads();
    const LongType accepted = scalars[0];
    const LongType rejectedToken = scalars[1];

    const LongType begin = chunk * chunkLen;
    const LongType end = begin + chunkLen < vocabSize ? begin + chunkLen : vocabSize;
    const T* tRow = batchTarget + accepted * tStrides[1];
    const LongType tElemStride = tStrides[2];
    const T* dRow = batchDraft != nullptr ? batchDraft + accepted * dStrides[1] : nullptr;
    const LongType dElemStride = dStrides != nullptr ? dStrides[2] : 0;

    AccT localTgtMass = zero;
    LongType localTgtLast = -1;
    AccT localResMass = zero;
    LongType localResLast = -1;
    if (rejectedToken >= 0) {
        if (dRow != nullptr) {
            for (LongType v = begin + static_cast<LongType>(threadIdx.x); v < end; v += static_cast<LongType>(blockDim.x)) {
                const AccT p = static_cast<AccT>(tRow[v * tElemStride]);
                if (p > zero) {
                    localTgtMass += p;
                    localTgtLast = v;
                }
                const AccT q = static_cast<AccT>(dRow[v * dElemStride]);
                const AccT res = p - q;
                if (res > zero) {
                    localResMass += res;
                    localResLast = v;
                }
            }
        } else {
            for (LongType v = begin + static_cast<LongType>(threadIdx.x); v < end; v += static_cast<LongType>(blockDim.x)) {
                const AccT p = static_cast<AccT>(tRow[v * tElemStride]);
                if (p > zero) {
                    localTgtMass += p;
                    localTgtLast = v;
                }
                const AccT q = v == rejectedToken ? one : zero;
                const AccT res = p - q;
                if (res > zero) {
                    localResMass += res;
                    localResLast = v;
                }
            }
        }
    } else {
        for (LongType v = begin + static_cast<LongType>(threadIdx.x); v < end; v += static_cast<LongType>(blockDim.x)) {
            const AccT p = static_cast<AccT>(tRow[v * tElemStride]);
            if (p > zero) {
                localTgtMass += p;
                localTgtLast = v;
            }
        }
    }

    AccT tgtMass = zero;
    LongType tgtLast = -1;
    specReduceMassAndLast<AccT>(localTgtMass, localTgtLast, sLast, sMass, tgtMass, tgtLast);
    AccT resMass = zero;
    LongType resLast = -1;
    if (rejectedToken >= 0) {
        specReduceMassAndLast<AccT>(localResMass, localResLast, sLast, sMass, resMass, resLast);
    }
    if (threadIdx.x == 0) {
        const LongType slot = b * splits + chunk;
        partialTgtLast[slot] = tgtLast;
        partialTgtMass[slot] = tgtMass;
        partialResLast[slot] = resLast;
        partialResMass[slot] = resMass;
    }
}

template <typename T, typename I>
static SD_KERNEL void treeSpeculativeSamplingMergeKernel(
    const T* __restrict__ targetProbs, const LongType* targetInfo, const T* __restrict__ draftProbs,
    const LongType* draftInfo, const I* __restrict__ draftTokenIds, const LongType* idsInfo,
    const float* __restrict__ randVals, const LongType* randInfo, const LongType* __restrict__ partialTgtLast,
    const LongType* __restrict__ partialResLast,
    const typename std::conditional<std::is_same<T, double>::value, double, float>::type* __restrict__ partialTgtMass,
    const typename std::conditional<std::is_same<T, double>::value, double, float>::type* __restrict__ partialResMass,
    LongType* __restrict__ outputTokenIds, const LongType* outInfo, LongType* __restrict__ numAccepted,
    const LongType* acceptedInfo, const LongType rootSeed, const LongType rowBase, const LongType batchSize,
    const LongType maxSpecLen, const LongType vocabSize, const LongType chunkLen, const LongType splits) {
    using AccT = typename std::conditional<std::is_same<T, double>::value, double, float>::type;
    extern __shared__ unsigned char specSharedRaw[];
    AccT* tileW = reinterpret_cast<AccT*>(specSharedRaw);
    __shared__ LongType scalars[6];  // accepted, rejectedToken, useResidual, winC, fallback, drawn
    __shared__ AccT startCumShared;
    __shared__ AccT targetShared;

    const LongType b = blockIdx.x;
    if (b >= batchSize) return;
    const AccT zero = static_cast<AccT>(0);
    const AccT one = static_cast<AccT>(1);

    const LongType* tStrides = shape::stride(targetInfo);
    const LongType* dStrides = draftProbs != nullptr ? shape::stride(draftInfo) : nullptr;
    const T* batchTarget = targetProbs + b * tStrides[0];
    const T* batchDraft = draftProbs != nullptr ? draftProbs + b * dStrides[0] : nullptr;

    auto storeToken = [&](LongType i, LongType value) {
        outputTokenIds[speculativeElementOffset(outInfo, b * (maxSpecLen + 1) + i)] = value;
    };
    auto uniformAt = [&](LongType r) {
        const LongType i = b * (maxSpecLen + 1) + r;
        return randVals != nullptr
                   ? static_cast<AccT>(randVals[speculativeElementOffset(randInfo, i)])
                   : static_cast<AccT>(tokenSampleUniform(rootSeed, rowBase + i, kTokenSampleDrawTarget));
    };

    for (LongType i = threadIdx.x; i <= maxSpecLen; i += blockDim.x) storeToken(i, -1);
    __syncthreads();

    if (threadIdx.x == 0) {
        LongType proposed = 0;
        while (proposed < maxSpecLen &&
               speculativeDraftIdValue<I>(draftTokenIds[speculativeElementOffset(idsInfo, b * maxSpecLen + proposed)]) >= 0) {
            ++proposed;
        }
        LongType accepted = 0;
        LongType rejectedToken = -1;
        for (LongType r = 0; r < proposed; ++r) {
            const LongType draftToken =
                speculativeDraftIdValue<I>(draftTokenIds[speculativeElementOffset(idsInfo, b * maxSpecLen + r)]);
            const AccT p = draftToken < vocabSize ? static_cast<AccT>(batchTarget[r * tStrides[1] + draftToken * tStrides[2]]) : zero;
            const AccT q = batchDraft != nullptr
                               ? (draftToken < vocabSize ? static_cast<AccT>(batchDraft[r * dStrides[1] + draftToken * dStrides[2]]) : zero)
                               : one;
            const AccT ratio = q > zero ? (p / q < one ? p / q : one) : (p > zero ? one : zero);
            if (uniformAt(r) < ratio) {
                storeToken(accepted, draftToken);
                ++accepted;
            } else {
                rejectedToken = draftToken;
                break;
            }
        }

        const LongType baseSlot = b * splits;
        LongType useResidual = 0;
        const LongType* selLast = partialTgtLast + baseSlot;
        const AccT* selMass = partialTgtMass + baseSlot;
        if (rejectedToken >= 0) {
            bool anyRes = false;
            for (LongType c = 0; c < splits; ++c) {
                if (partialResLast[baseSlot + c] >= 0) {
                    anyRes = true;
                    break;
                }
            }
            if (anyRes) {
                useResidual = 1;
                selLast = partialResLast + baseSlot;
                selMass = partialResMass + baseSlot;
            }
        }

        AccT total = zero;
        LongType lastAll = -1;
        for (LongType c = 0; c < splits; ++c) {
            if (selLast[c] < 0) continue;
            total += selMass[c];
            lastAll = selLast[c];
        }
        LongType winC = -1;
        LongType winFallback = lastAll;
        AccT cumulative = zero;
        AccT target = zero;
        if (lastAll >= 0) {
            const AccT u = uniformAt(maxSpecLen);
            target = u * total;
            for (LongType c = 0; c < splits; ++c) {
                if (selLast[c] < 0) continue;
                const AccT next = cumulative + selMass[c];
                if (next >= target) {
                    winC = c;
                    winFallback = selLast[c];
                    break;
                }
                cumulative = next;
            }
        }
        scalars[0] = accepted;
        scalars[1] = rejectedToken;
        scalars[2] = useResidual;
        scalars[3] = winC;
        scalars[4] = winFallback;
        startCumShared = cumulative;
        targetShared = target;
    }
    __syncthreads();

    const LongType accepted = scalars[0];
    const LongType rejectedToken = scalars[1];
    const LongType useResidual = scalars[2];
    const LongType winC = scalars[3];
    const LongType fallback = scalars[4];
    LongType token = fallback;
    if (winC >= 0) {
        const LongType winStart = winC * chunkLen;
        const LongType winEnd = winStart + chunkLen < vocabSize ? winStart + chunkLen : vocabSize;
        const T* tRow = batchTarget + accepted * tStrides[1];
        const LongType tElemStride = tStrides[2];
        if (useResidual) {
            const T* dRow = batchDraft != nullptr ? batchDraft + accepted * dStrides[1] : nullptr;
            const LongType dElemStride = dStrides != nullptr ? dStrides[2] : 0;
            token = indexOrderDrawChunkCoalesced<AccT>(
                [&](LongType v) {
                    const AccT p = static_cast<AccT>(tRow[v * tElemStride]);
                    const AccT q = dRow != nullptr ? static_cast<AccT>(dRow[v * dElemStride]) : (v == rejectedToken ? one : zero);
                    const AccT res = p - q;
                    return res > zero ? res : zero;
                },
                winStart, winEnd, startCumShared, targetShared, fallback, tileW, &scalars[5]);
        } else {
            token = indexOrderDrawChunkCoalesced<AccT>(
                [&](LongType v) { return static_cast<AccT>(tRow[v * tElemStride]); }, winStart, winEnd, startCumShared,
                targetShared, fallback, tileW, &scalars[5]);
        }
    }
    if (threadIdx.x == 0) {
        storeToken(accepted, token < 0 ? 0 : token);
        numAccepted[speculativeElementOffset(acceptedInfo, b)] = accepted;
    }
}

// uniforms[i] = tokenSampleUniform(rootSeed, firstRow + i, kTokenSampleDrawTarget): the decode sampler's Philox
// stream, enqueued on the stream (no host wait).
static SD_KERNEL void tokenSampleUniformsKernel(float* uniforms, const LongType rootSeed, const LongType firstRow,
                                                const LongType count) {
    for (LongType i = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<LongType>(gridDim.x) * blockDim.x) {
        uniforms[i] = tokenSampleUniform(rootSeed, firstRow + i, kTokenSampleDrawTarget);
    }
}

// Warp-shuffle block argmax preserving exact strict `>` lowest-index tie-breaking for any blockDim.x <= 1024.
template <typename AccT>
SD_DEVICE static int32_t specBlockArgMax(AccT threadVal, int32_t threadIdx_, AccT* sWarpVals, int32_t* sWarpIdxs) {
    const unsigned mask = __activemask();
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int numWarps = (static_cast<int>(blockDim.x) + 31) >> 5;
    const int warpEnd =
        ((warp + 1) << 5) < static_cast<int>(blockDim.x) ? 32 : (static_cast<int>(blockDim.x) - (warp << 5));

    AccT bestVal = threadVal;
    int32_t bestIdx = threadIdx_;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const AccT otherVal = __shfl_down_sync(mask, bestVal, offset);
        const int32_t otherIdx = __shfl_down_sync(mask, bestIdx, offset);
        if (lane + offset < warpEnd) {
            if (otherVal > bestVal || (otherVal == bestVal && otherIdx < bestIdx)) {
                bestVal = otherVal;
                bestIdx = otherIdx;
            }
        }
    }
    if (lane == 0) {
        sWarpVals[warp] = bestVal;
        sWarpIdxs[warp] = bestIdx;
    }
    __syncthreads();

    if (warp == 0) {
        bestVal = (lane < numWarps) ? sWarpVals[lane] : -static_cast<AccT>(INFINITY);
        bestIdx = (lane < numWarps) ? sWarpIdxs[lane] : INT32_MAX;
        const unsigned mask0 = __activemask();
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const AccT otherVal = __shfl_down_sync(mask0, bestVal, offset);
            const int32_t otherIdx = __shfl_down_sync(mask0, bestIdx, offset);
            if (lane + offset < numWarps) {
                if (otherVal > bestVal || (otherVal == bestVal && otherIdx < bestIdx)) {
                    bestVal = otherVal;
                    bestIdx = otherIdx;
                }
            }
        }
    }
    return bestIdx;
}

template <typename T, typename AccT>
SD_DEVICE static void specScanRowArgMax(const T* __restrict__ posLogits, LongType vocabSize,
                                        AccT& threadMax, int32_t& threadBestIdx) {
    threadMax = -static_cast<AccT>(INFINITY);
    threadBestIdx = INT32_MAX;
    if constexpr (std::is_same<T, float>::value && std::is_same<AccT, float>::value) {
        if (((reinterpret_cast<uintptr_t>(posLogits) & 15u) == 0u) && vocabSize >= 4) {
            const LongType vecV = vocabSize >> 2;
            const float4* ptr4 = reinterpret_cast<const float4*>(posLogits);
            for (LongType i = threadIdx.x; i < vecV; i += blockDim.x) {
                const float4 v4 = ptr4[i];
                const int32_t base = static_cast<int32_t>(i << 2);
                if (v4.x > threadMax || (v4.x == threadMax && base < threadBestIdx)) { threadMax = v4.x; threadBestIdx = base; }
                if (v4.y > threadMax || (v4.y == threadMax && (base + 1) < threadBestIdx)) { threadMax = v4.y; threadBestIdx = base + 1; }
                if (v4.z > threadMax || (v4.z == threadMax && (base + 2) < threadBestIdx)) { threadMax = v4.z; threadBestIdx = base + 2; }
                if (v4.w > threadMax || (v4.w == threadMax && (base + 3) < threadBestIdx)) { threadMax = v4.w; threadBestIdx = base + 3; }
            }
            const LongType tailStart = vecV << 2;
            for (LongType v = tailStart + threadIdx.x; v < vocabSize; v += blockDim.x) {
                const float val = posLogits[v];
                const int32_t vi = static_cast<int32_t>(v);
                if (val > threadMax || (val == threadMax && vi < threadBestIdx)) { threadMax = val; threadBestIdx = vi; }
            }
            return;
        }
    }
    for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
        const AccT val = static_cast<AccT>(posLogits[v]);
        const int32_t vi = static_cast<int32_t>(v);
        if (val > threadMax || (val == threadMax && vi < threadBestIdx)) {
            threadMax = val;
            threadBestIdx = vi;
        }
    }
}

//////////////////////////////////////////////////////////////////////////////
// Greedy tree verification kernel
// One block per batch. All threads in the block collaboratively compute argmax
// per draft position via float4 + warp-shuffle reduction.
//////////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL void treeVerifyGreedyKernel(
    const T* __restrict__ targetLogits,        // [B, maxSpecLen, V]
    const int32_t* __restrict__ draftTokenIds, // [B, maxSpecLen]
    int32_t* __restrict__ outputTokenIds,      // [B, maxSpecLen+1]
    int32_t* __restrict__ numAccepted,         // [B]
    const LongType batchSize,
    const LongType maxSpecLen,
    const LongType vocabSize) {

    using AccT = typename std::conditional<std::is_same<T, double>::value, double, float>::type;

    const LongType b = blockIdx.x;
    if (b >= batchSize) return;

    // Initialize output to -1
    for (LongType i = threadIdx.x; i <= maxSpecLen; i += blockDim.x) {
        outputTokenIds[b * (maxSpecLen + 1) + i] = -1;
    }
    __syncthreads();

    __shared__ AccT sWarpVals[32];
    __shared__ int32_t sWarpIdxs[32];
    __shared__ int32_t sStop;

    int32_t* batchOutput = outputTokenIds + b * (maxSpecLen + 1);
    const int32_t* batchDraft = draftTokenIds + b * maxSpecLen;
    const T* batchLogits = targetLogits + b * maxSpecLen * vocabSize;

    int accepted = 0;
    int32_t lastBestToken = 0;

    for (LongType pos = 0; pos < maxSpecLen; pos++) {
        const int32_t draftToken = batchDraft[pos];
        if (draftToken < 0) break;

        AccT threadMax;
        int32_t threadBestIdx;
        specScanRowArgMax<T, AccT>(batchLogits + pos * vocabSize, vocabSize, threadMax, threadBestIdx);
        const int32_t bestToken = specBlockArgMax<AccT>(threadMax, threadBestIdx, sWarpVals, sWarpIdxs);

        if (threadIdx.x == 0) {
            const int32_t resolved = (bestToken == INT32_MAX) ? 0 : bestToken;
            lastBestToken = resolved;
            if (resolved == draftToken) {
                batchOutput[accepted] = draftToken;
                accepted++;
                sStop = 0;
            } else {
                batchOutput[accepted] = resolved;
                accepted++;
                sStop = 1;
            }
        }
        __syncthreads();
        if (sStop != 0) break;
    }

    if (threadIdx.x == 0) {
        // If all draft tokens accepted, reuse the already-computed argmax for pos = maxSpecLen - 1.
        if (accepted == maxSpecLen && maxSpecLen > 0) {
            batchOutput[accepted] = lastBestToken;
        }
        numAccepted[b] = accepted;
    }
}

//////////////////////////////////////////////////////////////////////////////
// Parallel argmax helper for greedy verification (large vocab)
// Uses float4 coalesced loads + warp-shuffle block reduction.
//////////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL void treeVerifyGreedyParallelKernel(
    const T* __restrict__ targetLogits,        // [B, maxSpecLen, V]
    const int32_t* __restrict__ draftTokenIds, // [B, maxSpecLen]
    int32_t* __restrict__ argmaxTokens,        // [B, maxSpecLen] workspace
    const LongType batchSize,
    const LongType maxSpecLen,
    const LongType vocabSize) {

    using AccT = typename std::conditional<std::is_same<T, double>::value, double, float>::type;

    const LongType idx = blockIdx.x;
    if (idx >= batchSize * maxSpecLen) return;

    __shared__ AccT sWarpVals[32];
    __shared__ int32_t sWarpIdxs[32];

    AccT threadMax;
    int32_t threadBestIdx;
    specScanRowArgMax<T, AccT>(targetLogits + idx * vocabSize, vocabSize, threadMax, threadBestIdx);
    const int32_t bestToken = specBlockArgMax<AccT>(threadMax, threadBestIdx, sWarpVals, sWarpIdxs);

    if (threadIdx.x == 0) {
        argmaxTokens[idx] = (bestToken == INT32_MAX) ? 0 : bestToken;
    }
}

//////////////////////////////////////////////////////////////////////////////
// Sequential greedy verification consuming precomputed argmaxTokens [B, maxSpecLen]
// Eliminates redundant vocab scans when vocabSize > 32768.
//////////////////////////////////////////////////////////////////////////////
SD_KERNEL void treeVerifyGreedyFromArgmaxKernel(
    const int32_t* __restrict__ argmaxTokens,  // [B, maxSpecLen]
    const int32_t* __restrict__ draftTokenIds, // [B, maxSpecLen]
    int32_t* __restrict__ outputTokenIds,      // [B, maxSpecLen + 1]
    int32_t* __restrict__ numAccepted,         // [B]
    const LongType batchSize,
    const LongType maxSpecLen) {

    const LongType b = blockIdx.x;
    if (b >= batchSize) return;

    for (LongType i = threadIdx.x; i <= maxSpecLen; i += blockDim.x) {
        outputTokenIds[b * (maxSpecLen + 1) + i] = -1;
    }
    __syncthreads();

    if (threadIdx.x != 0) return;

    int32_t* batchOutput = outputTokenIds + b * (maxSpecLen + 1);
    const int32_t* batchDraft = draftTokenIds + b * maxSpecLen;
    const int32_t* batchArgmax = argmaxTokens + b * maxSpecLen;

    int accepted = 0;
    int32_t lastBestToken = 0;
    for (LongType pos = 0; pos < maxSpecLen; pos++) {
        const int32_t draftToken = batchDraft[pos];
        if (draftToken < 0) break;

        const int32_t bestToken = batchArgmax[pos];
        lastBestToken = bestToken;
        if (bestToken == draftToken) {
            batchOutput[accepted] = draftToken;
            accepted++;
        } else {
            batchOutput[accepted] = bestToken;
            accepted++;
            break;
        }
    }

    if (accepted == maxSpecLen && maxSpecLen > 0) {
        batchOutput[accepted] = lastBestToken;
    }
    numAccepted[b] = accepted;
}

// Type-erased launchers dispatched over the floating types with BUILD_SINGLE_SELECTOR.
// Dynamic shared memory of the index-order draw: one (last index, mass) entry per thread.
template <typename T>
static size_t indexOrderDrawSharedBytes(int threads, size_t floorBytes) {
    using AccT = typename std::conditional<std::is_same<T, double>::value, double, float>::type;
    const size_t bytes = static_cast<size_t>(threads) * (sizeof(LongType) + sizeof(AccT));
    return floorBytes > bytes ? floorBytes : bytes;
}

template <typename T, typename I>
static void treeSpeculativeSamplingLauncher_(const void* targetProbs, const LongType* targetInfo, const void* draftProbs,
                                             const LongType* draftInfo, const void* draftTokenIds,
                                             const LongType* idsInfo, const void* randVals, const LongType* randInfo,
                                             void* outputTokenIds, const LongType* outInfo, void* numAccepted,
                                             const LongType* acceptedInfo, LongType rootSeed, LongType rowBase,
                                             LongType batchSize, LongType maxSpecLen, LongType vocabSize, int threads,
                                             size_t smemFloor, void* staging, cudaStream_t stream) {
    using AccT = typename std::conditional<std::is_same<T, double>::value, double, float>::type;
    const size_t smem = indexOrderDrawSharedBytes<T>(threads, smemFloor);
    LongType splits = 1;
    if (staging != nullptr && vocabSize >= 4096 && batchSize > 0 && batchSize <= 65535 && threads > 0) {
        const LongType minColumnsPerBlock = static_cast<LongType>(threads) * kSpecSplitMinColumnsPerThread;
        const LongType byWork = vocabSize / minColumnsPerBlock;
        const LongType partialBytes = static_cast<LongType>(2 * (sizeof(LongType) + sizeof(AccT)));
        const LongType byStaging = kSpecSplitStagingBytes / (partialBytes * batchSize);
        splits = sd::math::sd_min<LongType>(static_cast<LongType>(64), sd::math::sd_min<LongType>(byWork, byStaging));
    }
    if (splits >= 2) {
        const LongType rawChunkLen = (vocabSize + splits - 1) / splits;
        const LongType chunkLen = (rawChunkLen + 7) & ~static_cast<LongType>(7);
        splits = (vocabSize + chunkLen - 1) / chunkLen;
        if (splits >= 2) {
            const LongType totalSlots = batchSize * splits;
            auto* partialTgtLast = reinterpret_cast<LongType*>(staging);
            auto* partialResLast = partialTgtLast + totalSlots;
            auto* partialTgtMass = reinterpret_cast<AccT*>(partialResLast + totalSlots);
            auto* partialResMass = partialTgtMass + totalSlots;
            const dim3 splitGrid(static_cast<unsigned int>(splits), static_cast<unsigned int>(batchSize), 1);
            treeSpeculativeSamplingSplitKernel<T, I><<<splitGrid, threads, smem, stream>>>(
                static_cast<const T*>(targetProbs), targetInfo, static_cast<const T*>(draftProbs), draftInfo,
                static_cast<const I*>(draftTokenIds), idsInfo, static_cast<const float*>(randVals), randInfo,
                partialTgtLast, partialResLast, partialTgtMass, partialResMass, rootSeed, rowBase, batchSize,
                maxSpecLen, vocabSize, chunkLen, splits);
            treeSpeculativeSamplingMergeKernel<T, I><<<batchSize, threads, smem, stream>>>(
                static_cast<const T*>(targetProbs), targetInfo, static_cast<const T*>(draftProbs), draftInfo,
                static_cast<const I*>(draftTokenIds), idsInfo, static_cast<const float*>(randVals), randInfo,
                partialTgtLast, partialResLast, partialTgtMass, partialResMass,
                static_cast<LongType*>(outputTokenIds), outInfo, static_cast<LongType*>(numAccepted), acceptedInfo,
                rootSeed, rowBase, batchSize, maxSpecLen, vocabSize, chunkLen, splits);
            return;
        }
    }
    treeSpeculativeSamplingKernel<T, I><<<batchSize, threads, smem, stream>>>(
        static_cast<const T*>(targetProbs), targetInfo, static_cast<const T*>(draftProbs), draftInfo,
        static_cast<const I*>(draftTokenIds), idsInfo, static_cast<const float*>(randVals), randInfo,
        static_cast<LongType*>(outputTokenIds), outInfo, static_cast<LongType*>(numAccepted), acceptedInfo, rootSeed,
        rowBase, batchSize, maxSpecLen, vocabSize);
}

template <typename T>
static void probabilityRowSampleLauncher_(const void* probabilities, const LongType* probsInfo, const void* uniforms,
                                          const LongType* uniformsInfo, void* tokens, const LongType* tokensInfo,
                                          LongType rows, LongType rootSeed, LongType firstRow, LongType vocabSize,
                                          bool probsDenseC, int threads, size_t smemFloor, void* staging,
                                          cudaStream_t stream) {
    using AccT = typename std::conditional<std::is_same<T, double>::value, double, float>::type;
    const size_t smem = indexOrderDrawSharedBytes<T>(threads, smemFloor);
    LongType splits = 1;
    if (staging != nullptr && vocabSize >= 4096 && rows > 0 && rows <= 65535 && threads > 0) {
        const LongType minColumnsPerBlock = static_cast<LongType>(threads) * kSpecSplitMinColumnsPerThread;
        const LongType byWork = vocabSize / minColumnsPerBlock;
        const LongType partialBytes = static_cast<LongType>(sizeof(LongType) + sizeof(AccT));
        const LongType byStaging = kSpecSplitStagingBytes / (partialBytes * rows);
        splits = sd::math::sd_min<LongType>(static_cast<LongType>(64), sd::math::sd_min<LongType>(byWork, byStaging));
    }
    if (splits >= 2) {
        const LongType rawChunkLen = (vocabSize + splits - 1) / splits;
        const LongType chunkLen = (rawChunkLen + 7) & ~static_cast<LongType>(7);
        splits = (vocabSize + chunkLen - 1) / chunkLen;
        if (splits >= 2) {
            const LongType totalSlots = rows * splits;
            auto* partialLast = reinterpret_cast<LongType*>(staging);
            auto* partialMass = reinterpret_cast<AccT*>(partialLast + totalSlots);
            const dim3 splitGrid(static_cast<unsigned int>(splits), static_cast<unsigned int>(rows), 1);
            probabilityRowSampleSplitKernel<T><<<splitGrid, threads, smem, stream>>>(
                static_cast<const T*>(probabilities), probsInfo, partialLast, partialMass, vocabSize, chunkLen, splits,
                probsDenseC);
            probabilityRowSampleMergeKernel<T><<<rows, threads, smem, stream>>>(
                static_cast<const T*>(probabilities), probsInfo, static_cast<const float*>(uniforms), uniformsInfo,
                partialLast, partialMass, static_cast<LongType*>(tokens), tokensInfo, rootSeed, firstRow, vocabSize,
                chunkLen, splits, probsDenseC);
            return;
        }
    }
    probabilityRowSampleKernel<T><<<rows, threads, smem, stream>>>(
        static_cast<const T*>(probabilities), probsInfo, static_cast<const float*>(uniforms), uniformsInfo,
        static_cast<LongType*>(tokens), tokensInfo, rootSeed, firstRow, vocabSize, probsDenseC);
}

template <typename T>
static void treeVerifyGreedyLauncher_(const void* targetLogits, const void* draftTokenIds, void* outputTokenIds,
                                      void* numAccepted, LongType batchSize, LongType maxSpecLen, LongType vocabSize,
                                      int threads, size_t smem, cudaStream_t stream) {
    treeVerifyGreedyKernel<T><<<batchSize, threads, smem, stream>>>(
        static_cast<const T*>(targetLogits), static_cast<const int32_t*>(draftTokenIds),
        static_cast<int32_t*>(outputTokenIds), static_cast<int32_t*>(numAccepted), batchSize, maxSpecLen, vocabSize);
}

template <typename T>
static void treeVerifyGreedyParallelLauncher_(const void* targetLogits, const void* draftTokenIds, void* argmaxTokens,
                                              LongType batchSize, LongType maxSpecLen, LongType vocabSize,
                                              int threads, size_t smem, cudaStream_t stream) {
    const LongType totalPositions = batchSize * maxSpecLen;
    treeVerifyGreedyParallelKernel<T><<<totalPositions, threads, smem, stream>>>(
        static_cast<const T*>(targetLogits), static_cast<const int32_t*>(draftTokenIds),
        static_cast<int32_t*>(argmaxTokens), batchSize, maxSpecLen, vocabSize);
}

//////////////////////////////////////////////////////////////////////////////
// Public: treeSpeculativeSampling
//////////////////////////////////////////////////////////////////////////////
// The verification over checked operands: randVals when the caller supplies them; with randVals == nullptr the
// kernel draws each uniform from (rootSeed, rowBase) itself, so the seeded entry point allocates nothing and
// enqueues no separate draw. Everything that can throw runs before the bracket opens.
static void treeSpeculativeSamplingRun(LaunchContext* context, NDArray* targetProbs, NDArray* draftProbs,
                                       NDArray* draftTokenIds, NDArray* randVals, LongType rootSeed,
                                       LongType rowBase, NDArray* outputTokenIds, NDArray* numAccepted) {
    const LongType batchSize = targetProbs->sizeAt(0);
    const LongType maxSpecLen = targetProbs->sizeAt(1) - 1;
    const LongType vocabSize = targetProbs->sizeAt(2);
    const auto dtype = targetProbs->dataType();
    // Registry key "tree_verify_serial": GRID unused (one block per batch element), BLOCK = threads per block
    // (free: thread 0 runs the sequential accept tests, the draw is cooperative over any block size),
    // SHARED = floor on the derived draw scratch.
    const dim3 dims = getGridStrideLaunchDims("tree_verify_serial", batchSize);

    // The kernel reads every operand in place through its own device shapeInfo and the ids in their own storage
    // type (speculativeDraftIdValue: exact widening, a 64-bit unsigned id >= 2^63 saturates): no layout copy, no
    // cast, no allocation. The shapeInfos are resolved before the bracket opens (specialShapeInfo can throw).
    const auto idsType = draftTokenIds->dataType();
    const LongType* targetInfo = targetProbs->specialShapeInfo();
    const LongType* draftInfo = draftProbs != nullptr ? draftProbs->specialShapeInfo() : nullptr;
    const LongType* idsInfo = draftTokenIds->specialShapeInfo();
    const LongType* randInfo = randVals != nullptr ? randVals->specialShapeInfo() : nullptr;
    const LongType* outInfo = outputTokenIds->specialShapeInfo();
    const LongType* acceptedInfo = numAccepted->specialShapeInfo();
    std::vector<NDArray*> reads = {targetProbs, draftTokenIds};
    if (randVals != nullptr) reads.push_back(randVals);
    if (draftProbs != nullptr) reads.push_back(draftProbs);
    NDArray::prepareSpecialUse({outputTokenIds, numAccepted}, reads);

    auto stream = context->getCudaStream();
    BUILD_DOUBLE_SELECTOR(dtype, idsType, treeSpeculativeSamplingLauncher_,
                          (targetProbs->specialBuffer(), targetInfo,
                           draftProbs != nullptr ? draftProbs->specialBuffer() : nullptr, draftInfo,
                           draftTokenIds->specialBuffer(), idsInfo,
                           randVals != nullptr ? randVals->specialBuffer() : nullptr, randInfo,
                           outputTokenIds->specialBuffer(), outInfo, numAccepted->specialBuffer(), acceptedInfo,
                           rootSeed, rowBase, batchSize, maxSpecLen, vocabSize, static_cast<int>(dims.y),
                           static_cast<size_t>(dims.z), context->getReductionPointer(), *stream),
                          SD_FLOAT_TYPES, SD_INTEGER_TYPES);

    DebugHelper::checkGlobalErrorCode("treeSpeculativeSampling failed");
    NDArray::registerSpecialUse({outputTokenIds, numAccepted}, reads);
}

void treeSpeculativeSampling(LaunchContext* context,
                              NDArray* targetProbs,
                              NDArray* draftProbs,
                              NDArray* draftTokenIds,
                              NDArray* randVals,
                              NDArray* outputTokenIds,
                              NDArray* numAccepted) {
    treeSpeculativeSamplingCheck(targetProbs, draftProbs, draftTokenIds, randVals, outputTokenIds, numAccepted);
    if (randVals == nullptr)
        THROW_EXCEPTION("treeSpeculativeSampling: randVals are required (treeSpeculativeSamplingFromSeed draws them)");
    treeSpeculativeSamplingRun(context, targetProbs, draftProbs, draftTokenIds, randVals, 0, 0, outputTokenIds,
                               numAccepted);
}

//////////////////////////////////////////////////////////////////////////////
// Public: tokenSampleUniforms / probabilityRowSample / speculativeRowProbabilities
//////////////////////////////////////////////////////////////////////////////
void tokenSampleUniforms(NDArray* uniforms, LongType rootSeed, LongType firstRow, LaunchContext* context) {
    if (uniforms == nullptr || uniforms->dataType() != DataType::FLOAT32) {
        THROW_EXCEPTION("tokenSampleUniforms: uniforms must be a FLOAT32 array");
    }
    const LongType count = uniforms->lengthOf();
    if (count == 0) return;
    const dim3 dims = getGridStrideLaunchDims("tree_verify_serial", 1);
    auto stream = context->getCudaStream();
    NDArray::prepareSpecialUse({uniforms}, {});
    tokenSampleUniformsKernel<<<1, dims.y, 0, *stream>>>(static_cast<float*>(uniforms->specialBuffer()), rootSeed,
                                                          firstRow, count);
    DebugHelper::checkGlobalErrorCode("tokenSampleUniforms failed");
    NDArray::registerSpecialUse({uniforms}, {});
}

// The rows * vocab geometry of probabilityRowSample's operands for `rows` tokens (both entry points).
static void probabilityRowSampleCheck(NDArray* probabilities, LongType rows, NDArray* tokens) {
    if (probabilities == nullptr || tokens == nullptr || !DataTypeUtils::isR(probabilities->dataType()) || rows < 1 ||
        probabilities->lengthOf() % rows != 0 || probabilities->lengthOf() < rows ||
        tokens->dataType() != DataType::INT64 || tokens->lengthOf() != rows) {
        THROW_EXCEPTION("probabilityRowSample: probabilities must be floating rows * vocab elements (any layout), "
                        "uniforms FLOAT32 [rows] and tokens INT64 [rows]");
    }
}

// The draw over checked operands: the caller's uniforms, or none (row r draws tokenSampleUniform(rootSeed,
// firstRow + r, draw target) in the kernel itself, so the seeded entry point allocates nothing).
static void probabilityRowSampleRun(NDArray* probabilities, NDArray* uniforms, LongType rows, LongType rootSeed,
                                    LongType firstRow, NDArray* tokens, LaunchContext* context) {
    const LongType vocabSize = probabilities->lengthOf() / rows;
    const dim3 dims = getGridStrideLaunchDims("tree_verify_serial", rows);
    auto stream = context->getCudaStream();
    // Each operand through its own device shapeInfo, resolved before the bracket opens (it can throw).
    const LongType* probsInfo = probabilities->specialShapeInfo();
    const LongType* uniformsInfo = uniforms != nullptr ? uniforms->specialShapeInfo() : nullptr;
    const LongType* tokensInfo = tokens->specialShapeInfo();
    std::vector<NDArray*> reads = {probabilities};
    if (uniforms != nullptr) reads.push_back(uniforms);
    const bool probsDenseC = kernelspec::VendorTensorLayout::fromShapeInfo(probabilities->shapeInfo()).isDenseC();
    NDArray::prepareSpecialUse({tokens}, reads);
    BUILD_SINGLE_SELECTOR(probabilities->dataType(), probabilityRowSampleLauncher_,
                          (probabilities->specialBuffer(), probsInfo,
                           uniforms != nullptr ? uniforms->specialBuffer() : nullptr, uniformsInfo,
                           tokens->specialBuffer(), tokensInfo, rows, rootSeed, firstRow, vocabSize, probsDenseC,
                           static_cast<int>(dims.y), static_cast<size_t>(dims.z), context->getReductionPointer(),
                           *stream),
                          SD_FLOAT_TYPES);
    DebugHelper::checkGlobalErrorCode("probabilityRowSample failed");
    NDArray::registerSpecialUse({tokens}, reads);
}

void probabilityRowSample(NDArray* probabilities, NDArray* uniforms, NDArray* tokens, LaunchContext* context) {
    if (uniforms == nullptr || uniforms->dataType() != DataType::FLOAT32)
        THROW_EXCEPTION("probabilityRowSample: uniforms must be FLOAT32 [rows]");
    probabilityRowSampleCheck(probabilities, uniforms->lengthOf(), tokens);
    probabilityRowSampleRun(probabilities, uniforms, uniforms->lengthOf(), 0, 0, tokens, context);
}

void probabilityRowSampleFromSeed(NDArray* probabilities, LongType rootSeed, LongType firstRow,
                                  NDArray* tokens, LaunchContext* context) {
    // One token per row, each row's uniform drawn in the kernel: no uniforms array, no separate draw launch.
    const LongType rows = tokens != nullptr ? tokens->lengthOf() : 0;
    probabilityRowSampleCheck(probabilities, rows, tokens);
    probabilityRowSampleRun(probabilities, nullptr, rows, rootSeed, firstRow, tokens, context);
}

void treeSpeculativeSamplingFromSeed(LaunchContext* context, NDArray* targetProbs, NDArray* draftProbs,
                                     NDArray* draftTokenIds, LongType rootSeed, LongType rowBase,
                                     NDArray* outputTokenIds, NDArray* numAccepted) {
    // The structural check (speculative_verify's body contract), then the verification drawing its Philox
    // uniforms in the kernel from (rootSeed, rowBase): nothing is allocated and no draw is enqueued separately.
    treeSpeculativeSamplingCheck(targetProbs, draftProbs, draftTokenIds, nullptr, outputTokenIds, numAccepted);
    treeSpeculativeSamplingRun(context, targetProbs, draftProbs, draftTokenIds, nullptr, rootSeed, rowBase,
                               outputTokenIds, numAccepted);
}

void speculativeRowProbabilities(NDArray* logits, LongType logitsRow, NDArray* scratch, NDArray* history,
                                 NDArray* probabilities, LongType probabilitiesRow,
                                 const TokenSampleConfig& config, LaunchContext* context) {
    if (config.xtcProbability > 0.0) {
        THROW_EXCEPTION("speculativeRowProbabilities: XTC sampling is not a deterministic transform of the "
                        "distribution, so a sampled speculative window cannot verify it; disable XTC "
                        "(xtcProbability = 0) or speculation");
    }
    const int logitsRank = logits->rankOf();
    if ((logitsRank != 2 && logitsRank != 3) || (logitsRank == 3 && logits->sizeAt(0) != 1)) {
        THROW_EXCEPTION("speculativeRowProbabilities: window logits must be [1, W, vocab] or [W, vocab]");
    }
    const LongType vocab = logits->sizeAt(logitsRank - 1);
    const int probabilityRank = probabilities->rankOf();
    if (logitsRow < 0 || logitsRow >= logits->sizeAt(logitsRank - 2) || scratch->rankOf() != logitsRank ||
        scratch->lengthOf() != vocab ||
        scratch->dataType() != logits->dataType() || (probabilityRank != 2 && probabilityRank != 3) ||
        (probabilityRank == 3 && probabilities->sizeAt(0) != 1) || probabilities->sizeAt(probabilityRank - 1) != vocab ||
        probabilitiesRow < 0 || probabilitiesRow >= probabilities->sizeAt(probabilityRank - 2)) {
        THROW_EXCEPTION("speculativeRowProbabilities: row or scratch / probabilities geometry is outside the "
                        "window logits");
    }

    const std::vector<LongType> rowIndices = logitsRank == 3
        ? std::vector<LongType>{0, 1, logitsRow, logitsRow + 1, 0, vocab}
        : std::vector<LongType>{logitsRow, logitsRow + 1, 0, vocab};
    const std::vector<LongType> probabilityIndices = probabilityRank == 3
        ? std::vector<LongType>{0, 1, probabilitiesRow, probabilitiesRow + 1, 0, vocab}
        : std::vector<LongType>{probabilitiesRow, probabilitiesRow + 1, 0, vocab};

    const bool hasStopSuppress = config.minNewTokens > 0 && config.generatedTokenOffset < config.minNewTokens &&
                                 config.stopTokenIds != nullptr && config.stopTokenCount > 0;
    const bool hasPenalties =
        history != nullptr && (config.repPenalty != 1.0 || config.freqPenalty != 0.0 || config.presPenalty != 0.0);
    const bool hasMinP = config.minP > 0.0;
    const bool hasTypicalP = config.typicalP > 0.0 && config.typicalP < 1.0;

    NDArray* rowView = (*logits)(rowIndices, true);
    NDArray* probabilitiesView = (*probabilities)(probabilityIndices, true);
    if (!hasStopSuppress && !hasPenalties && !hasMinP && !hasTypicalP) {
        // No in-place logit mutation stages are active: compute probabilities straight from rowView
        // without copying a full vocabulary row into scratch.
        tokenSampleProbabilities(rowView, probabilitiesView, config.temperature, config.topK, config.topP, context);
        delete probabilitiesView;
        delete rowView;
        return;
    }

    // The window row, copied: every stage below rewrites its input in place.
    scratch->assign(rowView);
    delete rowView;

    // The stages tokenSamplePolicy runs for a SAMPLE step, in its order.
    if (hasStopSuppress) suppressStopTokens(scratch, config, context);
    if (hasPenalties) {
        applyLogitPenalties(scratch, history, config.repPenalty, config.freqPenalty, config.presPenalty, context);
    }
    if (hasMinP) applyMinPFilter(scratch, config.minP, context);
    if (hasTypicalP) applyTypicalPFilter(scratch, config.typicalP, context);

    tokenSampleProbabilities(scratch, probabilitiesView, config.temperature, config.topK, config.topP, context);
    delete probabilitiesView;
}

void sampledSpeculationEnsure(SampledSpeculation& state, LongType vocab, int specK, bool stochasticDrafts,
                              LongType historyCapacity, LaunchContext* context) {
    if (specK < 1 || specK > 32 || vocab < 1 || historyCapacity < 1) {
        THROW_EXCEPTION("sampledSpeculationEnsure: specK must be in [1, 32] and vocab / historyCapacity positive");
    }
    if (state.targetProbs != nullptr) {
        if (state.capacityK != specK || state.vocab != vocab || (stochasticDrafts && state.draftProbs == nullptr)) {
            THROW_EXCEPTION("sampledSpeculationEnsure: the speculation geometry changed within one decode call");
        }
        return;
    }
    state.capacityK = specK;
    state.vocab = vocab;
    std::vector<LongType> targetShape{1, specK + 1, vocab};
    std::vector<LongType> draftShape{1, specK, vocab};
    std::vector<LongType> idsShape{specK};
    std::vector<LongType> uniformsShape{specK + 1};
    std::vector<LongType> oneShape{1};
    std::vector<LongType> tokensShape{1, specK + 1};
    std::vector<LongType> historyShape{historyCapacity};
    state.targetProbs = new NDArray('c', targetShape, DataType::FLOAT32, context);
    if (stochasticDrafts) state.draftProbs = new NDArray('c', draftShape, DataType::FLOAT32, context);
    state.draftIds = new NDArray('c', idsShape, DataType::INT64, context);
    state.uniforms = new NDArray('c', uniformsShape, DataType::FLOAT32, context);
    state.draftUniform = new NDArray('c', oneShape, DataType::FLOAT32, context);
    state.outTokens = new NDArray('c', tokensShape, DataType::INT64, context);
    state.numAccepted = new NDArray('c', oneShape, DataType::INT64, context);
    state.history = new NDArray('c', historyShape, DataType::INT64, context);
}

void enqueueSampledVerification(SampledSpeculation& state, NDArray* windowLogits, int proposed,
                                NDArray* generatedTokenIds, int tokensGenerated, NDArray* fallbackHistory,
                                const TokenSampleConfig& windowConfig, LongType stepRootSeed,
                                LaunchContext* context) {
    if (state.targetProbs == nullptr || proposed < 1 || proposed > state.capacityK || windowLogits == nullptr ||
        windowLogits->rankOf() != 3 || windowLogits->sizeAt(2) != state.vocab ||
        windowLogits->sizeAt(1) < proposed + 1 || tokensGenerated < 0) {
        THROW_EXCEPTION("enqueueSampledVerification: the window does not match the sampled speculation state");
    }

    // Penalty history of row r = the output ids so far ++ drafts [0, r): exactly what the scalar sampler
    // would read at the step that consumes the r accepted drafts (token_sample.h tokenSamplePolicyReadsHistory).
    const bool readsHistory = tokenSamplePolicyReadsHistory(windowConfig);
    if (readsHistory) {
        if (tokensGenerated + state.capacityK > state.history->lengthOf()) {
            THROW_EXCEPTION("enqueueSampledVerification: generated tokens + window exceed the history capacity");
        }
        if (tokensGenerated > 0) {
            NDArray* generated = (*generatedTokenIds)({0, tokensGenerated}, true);
            NDArray* generatedDst = (*state.history)({0, tokensGenerated}, true);
            generatedDst->assign(generated);
            delete generatedDst;
            delete generated;
        }
        NDArray* draftsSrc = (*state.draftIds)({0, static_cast<LongType>(proposed)}, true);
        NDArray* draftsDst = (*state.history)({static_cast<LongType>(tokensGenerated),
                                               static_cast<LongType>(tokensGenerated + proposed)}, true);
        draftsDst->assign(draftsSrc);
        delete draftsDst;
        delete draftsSrc;
    }

    const bool hasStopSuppress = windowConfig.minNewTokens > 0 &&
                                 windowConfig.generatedTokenOffset < windowConfig.minNewTokens &&
                                 windowConfig.stopTokenIds != nullptr && windowConfig.stopTokenCount > 0;
    const bool hasFilters = windowConfig.minP > 0.0 || (windowConfig.typicalP > 0.0 && windowConfig.typicalP < 1.0);
    bool batchedTargetProbs = false;
    if (!readsHistory && !hasStopSuppress && !hasFilters && windowConfig.xtcProbability <= 0.0 &&
        windowLogits->sizeAt(0) == 1 && windowLogits->ordering() == 'c' && windowLogits->ews() == 1 &&
        state.targetProbs->ordering() == 'c' && state.targetProbs->ews() == 1) {
        const LongType numRows = static_cast<LongType>(proposed + 1);
        NDArray* logitsSlice = (*windowLogits)({0, 1, 0, numRows, 0, state.vocab}, true);
        NDArray* probsSlice = (*state.targetProbs)({0, 1, 0, numRows, 0, state.vocab}, true);
        std::vector<LongType> shape2d{numRows, state.vocab};
        if (logitsSlice->ordering() == 'c' && logitsSlice->ews() == 1 &&
            probsSlice->ordering() == 'c' && probsSlice->ews() == 1 &&
            logitsSlice->reshapei('c', shape2d) && probsSlice->reshapei('c', shape2d)) {
            tokenSampleProbabilities(logitsSlice, probsSlice, windowConfig.temperature, windowConfig.topK,
                                     windowConfig.topP, context);
            batchedTargetProbs = true;
        }
        delete probsSlice;
        delete logitsSlice;
    }

    if (!batchedTargetProbs) {
        NDArray* scratch = speculativeScratchFor(state.targetScratch, windowLogits, context);
        for (int row = 0; row <= proposed; ++row) {
            TokenSampleConfig rowConfig = windowConfig;
            rowConfig.generatedTokenOffset = windowConfig.generatedTokenOffset + row;
            NDArray* history = nullptr;
            if (readsHistory) {
                const LongType length = static_cast<LongType>(tokensGenerated) + row;
                history = length > 0 ? (*state.history)({0, length}, true) : fallbackHistory;
            }
            speculativeRowProbabilities(windowLogits, row, scratch, history, state.targetProbs, row, rowConfig,
                                        context);
            if (history != nullptr && history != fallbackHistory) delete history;
        }
    }

    treeSpeculativeSamplingFromSeed(context, state.targetProbs, state.draftProbs, state.draftIds, stepRootSeed,
                                    kSpeculativeVerifyRowBase, state.outTokens, state.numAccepted);
}

void enqueueSampledDraft(SampledSpeculation& state, NDArray* draftLogits, int slot,
                         const TokenSampleConfig& stepConfig, LongType stepRootSeed, NDArray* tokenOut,
                         LaunchContext* context) {
    if (state.draftProbs == nullptr || slot < 0 || slot >= state.capacityK || draftLogits == nullptr ||
        (draftLogits->rankOf() != 2 && draftLogits->rankOf() != 3) || draftLogits->sizeAt(-1) != state.vocab ||
        tokenOut == nullptr || tokenOut->dataType() != DataType::INT64 || tokenOut->lengthOf() != 1) {
        THROW_EXCEPTION("enqueueSampledDraft: the draft logits / slot / token slot do not match the sampled "
                        "speculation state (a drafter must share the target vocabulary)");
    }
    // Any distribution is a valid draft distribution, so no history, stop floor or filter stage runs on it.
    TokenSampleConfig draftConfig = stepConfig;
    draftConfig.minNewTokens = 0;
    draftConfig.stopTokenIds = nullptr;
    draftConfig.stopTokenCount = 0;
    draftConfig.repPenalty = 1.0;
    draftConfig.freqPenalty = 0.0;
    draftConfig.presPenalty = 0.0;
    draftConfig.minP = 0.0;
    draftConfig.typicalP = 1.0;
    draftConfig.xtcProbability = 0.0;
    NDArray* scratch = speculativeScratchFor(state.draftScratch, draftLogits, context);
    speculativeRowProbabilities(draftLogits, 0, scratch, nullptr, state.draftProbs, slot, draftConfig, context);
    NDArray* row = (*state.draftProbs)({0, 1, static_cast<LongType>(slot), static_cast<LongType>(slot + 1), 0, state.vocab}, true);
    probabilityRowSampleFromSeed(row, stepRootSeed, kSpeculativeDraftRowBase + slot, tokenOut, context);
    delete row;
}

//////////////////////////////////////////////////////////////////////////////
// Public: treeVerifyGreedy
//////////////////////////////////////////////////////////////////////////////
void treeVerifyGreedy(LaunchContext* context,
                       NDArray* targetLogits,
                       NDArray* draftTokenIds,
                       NDArray* outputTokenIds,
                       NDArray* numAccepted) {
    const LongType batchSize = targetLogits->sizeAt(0);
    const LongType maxSpecLen = targetLogits->sizeAt(1);
    const LongType vocabSize = targetLogits->sizeAt(2);

    // Everything that can throw runs before the bracket opens (the small-vocab unsupported-dtype THROW used to sit between
    // prepareSpecialUse and registerSpecialUse; the large-vocab branch had no else and silently skipped the argmax launch for
    // any other dtype).
    const auto dtype = targetLogits->dataType();
    if (!DataTypeUtils::isR(dtype)) {
        THROW_EXCEPTION("treeVerifyGreedy: unsupported data type (floating types only)");
    }
    // Registry key "tree_verify_serial": GRID unused (one block per batch element), BLOCK = threads per block (thread 0 runs
    // the sequential verification), SHARED = unused dynamic bytes.
    const dim3 serialDims = getGridStrideLaunchDims("tree_verify_serial", batchSize);
    // Registry key "tree_verify_greedy_parallel" (large vocabularies only): GRID unused (one block per position), BLOCK = threads
    // per block, a power of two (the kernel's tree reduction halves blockDim.x down to 1), SHARED = floor on BLOCK * 8.
    dim3 parallelDims(0, 0, 0);
    if (vocabSize > 32768) {
        parallelDims = getGridStrideLaunchDims("tree_verify_greedy_parallel", batchSize * maxSpecLen);
        if ((parallelDims.y & (parallelDims.y - 1)) != 0) {
            THROW_EXCEPTION("treeVerifyGreedy: BLOCK_SIZE_TREE_VERIFY_GREEDY_PARALLEL must be a power of two");
        }
    }

    NDArray::prepareSpecialUse({outputTokenIds, numAccepted}, {targetLogits, draftTokenIds});

    auto stream = context->getCudaStream();

    if (vocabSize <= 32768) {
        // Small vocab: single-thread sequential verification
        BUILD_SINGLE_SELECTOR(dtype, treeVerifyGreedyLauncher_,
                              (targetLogits->specialBuffer(), draftTokenIds->specialBuffer(),
                               outputTokenIds->specialBuffer(), numAccepted->specialBuffer(), batchSize, maxSpecLen,
                               vocabSize, static_cast<int>(serialDims.y), static_cast<size_t>(serialDims.z), *stream),
                              SD_FLOAT_TYPES);
    } else {
        // Large vocab: parallel argmax across all (batch, pos) blocks, then O(maxSpecLen) sequential verify consuming
        // the precomputed argmaxTokens directly (eliminating the redundant full-vocab scan).
        std::vector<sd::LongType> argmaxShape = {batchSize, maxSpecLen};
        auto argmaxTokens = NDArrayFactory::create_<int32_t>('c', argmaxShape, context);
        NDArray::prepareSpecialUse({argmaxTokens}, {targetLogits});

        const int threads = static_cast<int>(parallelDims.y);
        const size_t smem = static_cast<size_t>(parallelDims.z);

        BUILD_SINGLE_SELECTOR(dtype, treeVerifyGreedyParallelLauncher_,
                              (targetLogits->specialBuffer(), draftTokenIds->specialBuffer(),
                               argmaxTokens->specialBuffer(), batchSize, maxSpecLen, vocabSize, threads, smem, *stream),
                              SD_FLOAT_TYPES);

        treeVerifyGreedyFromArgmaxKernel<<<batchSize, static_cast<int>(serialDims.y), static_cast<size_t>(serialDims.z), *stream>>>(
            static_cast<const int32_t*>(argmaxTokens->specialBuffer()),
            static_cast<const int32_t*>(draftTokenIds->specialBuffer()),
            static_cast<int32_t*>(outputTokenIds->specialBuffer()),
            static_cast<int32_t*>(numAccepted->specialBuffer()),
            batchSize, maxSpecLen);

        NDArray::registerSpecialUse({argmaxTokens}, {targetLogits});

        // Retire argmaxTokens on the stream after both kernels finish reading/writing it.
        MmulHelper::deleteTemporary(argmaxTokens);
    }

    DebugHelper::checkGlobalErrorCode("treeVerifyGreedy failed");
    NDArray::registerSpecialUse({outputTokenIds, numAccepted}, {targetLogits, draftTokenIds});
}

//////////////////////////////////////////////////////////////////////////////
// Spare-row 2-branch greedy verification CUDA kernel (Basalt PR #5325)
//////////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL void treeVerifyTwoBranchGreedyKernel(
    const T* __restrict__ targetLogits,
    const int32_t* __restrict__ primaryDraftIds,
    const int32_t* __restrict__ altForkPos,
    const int32_t* __restrict__ altTokenId,
    const int32_t* __restrict__ altRowIdx,
    int32_t* __restrict__ outputTokenIds,
    int32_t* __restrict__ numAccepted,
    int32_t* __restrict__ usedAltBranch,
    int32_t* __restrict__ acceptedRowIndices,
    const LongType batchSize,
    const LongType windowRows,
    const LongType primaryLen,
    const LongType vocabSize) {
    const LongType b = static_cast<LongType>(blockIdx.x);
    if (b >= batchSize || threadIdx.x != 0) return;

    const LongType outCols = primaryLen + 1;
    int32_t* bOut = outputTokenIds + b * outCols;
    int32_t* bRows = acceptedRowIndices + b * outCols;
    for (LongType i = 0; i < outCols; ++i) {
        bOut[i] = -1;
        bRows[i] = -1;
    }

    const int32_t* bDrafts = primaryDraftIds + b * primaryLen;
    const int32_t fPos = altForkPos[b];
    const int32_t aTok = altTokenId[b];
    const int32_t aRow = altRowIdx[b];
    const bool hasAlt = (fPos >= 0 && fPos < primaryLen && aRow > primaryLen && aRow < windowRows && aTok >= 0);

    auto argmaxRow = [&](LongType row) -> int32_t {
        const T* rowPtr = targetLogits + (b * windowRows + row) * vocabSize;
        int32_t bestIdx = 0;
        double bestVal = static_cast<double>(rowPtr[0]);
        for (LongType v = 1; v < vocabSize; ++v) {
            const double val = static_cast<double>(rowPtr[v]);
            if (val > bestVal) {
                bestVal = val;
                bestIdx = static_cast<int32_t>(v);
            }
        }
        return bestIdx;
    };

    int32_t accepted = 0;
    int32_t tookAlt = 0;
    bool mismatched = false;

    for (LongType pos = 0; pos < primaryLen; ++pos) {
        const int32_t bestTok = argmaxRow(pos);
        bRows[pos] = static_cast<int32_t>(pos);
        if (bestTok == bDrafts[pos]) {
            bOut[accepted++] = bestTok;
        } else if (hasAlt && pos == fPos && bestTok == aTok) {
            bOut[accepted++] = aTok;
            bRows[accepted] = aRow;
            bOut[accepted] = argmaxRow(aRow);
            tookAlt = 1;
            mismatched = true;
            break;
        } else {
            bOut[accepted] = bestTok;
            mismatched = true;
            break;
        }
    }
    if (!mismatched) {
        bRows[accepted] = static_cast<int32_t>(primaryLen);
        bOut[accepted] = argmaxRow(primaryLen);
    }
    numAccepted[b] = accepted;
    usedAltBranch[b] = tookAlt;
}

template <typename T>
static void treeVerifyTwoBranchGreedyLauncher_(const void* targetLogits, const void* primaryDraftIds,
                                               const void* altForkPos, const void* altTokenId,
                                               const void* altRowIdx, void* outputTokenIds,
                                               void* numAccepted, void* usedAltBranch,
                                               void* acceptedRowIndices, LongType batchSize,
                                               LongType windowRows, LongType primaryLen,
                                               LongType vocabSize, int threads, size_t smem,
                                               cudaStream_t stream) {
    treeVerifyTwoBranchGreedyKernel<T><<<batchSize, threads, smem, stream>>>(
        static_cast<const T*>(targetLogits),
        static_cast<const int32_t*>(primaryDraftIds),
        static_cast<const int32_t*>(altForkPos),
        static_cast<const int32_t*>(altTokenId),
        static_cast<const int32_t*>(altRowIdx),
        static_cast<int32_t*>(outputTokenIds),
        static_cast<int32_t*>(numAccepted),
        static_cast<int32_t*>(usedAltBranch),
        static_cast<int32_t*>(acceptedRowIndices),
        batchSize, windowRows, primaryLen, vocabSize);
}

void treeVerifyTwoBranchGreedy(LaunchContext* context,
                                NDArray* targetLogits,
                                NDArray* primaryDraftIds,
                                NDArray* altForkPos,
                                NDArray* altTokenId,
                                NDArray* altRowIdx,
                                NDArray* outputTokenIds,
                                NDArray* numAccepted,
                                NDArray* usedAltBranch,
                                NDArray* acceptedRowIndices) {
    const auto dtype = targetLogits->dataType();
    if (!DataTypeUtils::isR(dtype) || targetLogits->rankOf() != 3) {
        THROW_EXCEPTION("treeVerifyTwoBranchGreedy: targetLogits must be floating [B, W, V]");
    }
    const LongType batchSize = targetLogits->sizeAt(0);
    const LongType windowRows = targetLogits->sizeAt(1);
    const LongType vocabSize = targetLogits->sizeAt(2);
    const LongType primaryLen = primaryDraftIds->sizeAt(1);
    const dim3 serialDims = getGridStrideLaunchDims("tree_verify_serial", batchSize);

    NDArray::prepareSpecialUse(
        {outputTokenIds, numAccepted, usedAltBranch, acceptedRowIndices},
        {targetLogits, primaryDraftIds, altForkPos, altTokenId, altRowIdx});
    auto stream = context->getCudaStream();

    BUILD_SINGLE_SELECTOR(dtype, treeVerifyTwoBranchGreedyLauncher_,
                          (targetLogits->specialBuffer(), primaryDraftIds->specialBuffer(),
                           altForkPos->specialBuffer(), altTokenId->specialBuffer(), altRowIdx->specialBuffer(),
                           outputTokenIds->specialBuffer(), numAccepted->specialBuffer(),
                           usedAltBranch->specialBuffer(), acceptedRowIndices->specialBuffer(),
                           batchSize, windowRows, primaryLen, vocabSize,
                           static_cast<int>(serialDims.y), static_cast<size_t>(serialDims.z), *stream),
                          SD_FLOAT_TYPES);

    if (!DebugHelper::streamIsBeingCaptured(stream)) {
        DebugHelper::checkGlobalErrorCode("treeVerifyTwoBranchGreedy failed");
    }
    NDArray::registerSpecialUse(
        {outputTokenIds, numAccepted, usedAltBranch, acceptedRowIndices},
        {targetLogits, primaryDraftIds, altForkPos, altTokenId, altRowIdx});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
