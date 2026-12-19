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

#include <ops/declarable/helpers/token_sample.h>
#include <ops/declarable/helpers/cuda/argmax_row_scan.cuh>
#include <ops/declarable/helpers/reproducible_math.h>
#include <ops/declarable/helpers/sampling_penalties.h>
#include <ops/declarable/helpers/speculative_decoding.h>
#include <ops/declarable/helpers/token_sample_semantics.h>
#include <array/NDArray.h>
#include <array/NDArrayFactory.h>
#include <array/DataTypeUtils.h>
#include <graph/RandomGeneratorDeviceState.h>
#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>
#include <helpers/MmulHelper.h>
#include <math/templatemath.h>
#include <ops/op_types.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cfloat>
#include <string>
#include <type_traits>
#include <vector>

#include "execution/cuda/LaunchDims.h"

namespace sd {
namespace ops {
namespace helpers {

// Accumulator type: double when T=double for precision, float otherwise.
// Token indices and int counts are unaffected.
template <typename T>
struct AccType { using type = float; };
template <>
struct AccType<double> { using type = double; };

// The tie + absent-candidate contract (greedyTakeOther) is shared across CPU,
// CUDA and Vulkan — see token_sample_semantics.h. It is SD_HOST_DEVICE so it
// is directly callable from device code without a local redefinition here.

// Order-preserving unsigned key for an IEEE-754 value: larger value -> larger
// key, including across the negative/positive boundary. Used for an EXACT
// top-k threshold (bit-pattern radix select), which replaces the earlier
// float-weight bisection that only converged approximately after a fixed
// number of rounds. Ties in tv produce identical keys, so the "keep iff
// key(tv) >= thresholdKey" predicate keeps ties exactly as the contract
// requires.
static SD_DEVICE inline uint32_t orderedKeyOf(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
static SD_DEVICE inline uint64_t orderedKeyOf(double f) {
    uint64_t u = __double_as_longlong(f);
    return (u & 0x8000000000000000ULL) ? ~u : (u | 0x8000000000000000ULL);
}

// Warp-level reduction helpers (active mask 0xffffffffu; caller ensures blockDim.x >= 32).
template <typename AccT>
static SD_DEVICE SD_INLINE AccT tsWarpSumAcc(AccT value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

template <typename AccT>
static SD_DEVICE SD_INLINE AccT tsWarpMaxAcc(AccT value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = sd::math::sd_max<AccT>(value, __shfl_down_sync(0xffffffffu, value, offset));
    }
    return value;
}

static SD_DEVICE SD_INLINE int tsWarpSumInt(int value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

template <typename AccT>
static SD_DEVICE AccT tsBlockMaxAcc(AccT* sdata, AccT value) {
    if (blockDim.x >= 32) {
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int warpId = static_cast<int>(threadIdx.x) >> 5;
        const int numWarps = static_cast<int>(blockDim.x) >> 5;
        value = tsWarpMaxAcc<AccT>(value);
        if (lane == 0) sdata[warpId] = value;
        __syncthreads();
        if (threadIdx.x == 0) {
            AccT best = sdata[0];
            for (int w = 1; w < numWarps; ++w) best = sd::math::sd_max<AccT>(best, sdata[w]);
            sdata[0] = best;
        }
        __syncthreads();
        return sdata[0];
    }
    sdata[threadIdx.x] = value;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            sdata[threadIdx.x] = sd::math::sd_max<AccT>(sdata[threadIdx.x], sdata[threadIdx.x + stride]);
        __syncthreads();
    }
    const AccT res = sdata[0];
    __syncthreads();
    return res;
}

template <typename AccT>
static SD_DEVICE AccT tsBlockSumAcc(AccT* sdata, AccT value) {
    if (blockDim.x >= 32) {
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int warpId = static_cast<int>(threadIdx.x) >> 5;
        const int numWarps = static_cast<int>(blockDim.x) >> 5;
        value = tsWarpSumAcc<AccT>(value);
        if (lane == 0) sdata[warpId] = value;
        __syncthreads();
        if (threadIdx.x == 0) {
            AccT total = sdata[0];
            for (int w = 1; w < numWarps; ++w) total += sdata[w];
            sdata[0] = total;
        }
        __syncthreads();
        return sdata[0];
    }
    sdata[threadIdx.x] = value;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) sdata[threadIdx.x] += sdata[threadIdx.x + stride];
        __syncthreads();
    }
    const AccT res = sdata[0];
    __syncthreads();
    return res;
}

static SD_DEVICE int tsBlockSumInt(int* sidata, int value) {
    if (blockDim.x >= 32) {
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int warpId = static_cast<int>(threadIdx.x) >> 5;
        const int numWarps = static_cast<int>(blockDim.x) >> 5;
        value = tsWarpSumInt(value);
        if (lane == 0) sidata[warpId] = value;
        __syncthreads();
        if (threadIdx.x == 0) {
            int total = sidata[0];
            for (int w = 1; w < numWarps; ++w) total += sidata[w];
            sidata[0] = total;
        }
        __syncthreads();
        return sidata[0];
    }
    sidata[threadIdx.x] = value;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) sidata[threadIdx.x] += sidata[threadIdx.x + stride];
        __syncthreads();
    }
    const int res = sidata[0];
    __syncthreads();
    return res;
}

// Greedy block reduction: every thread offers its (value, index) candidate, the
// block folds them under greedyTakeOther (larger value, then LOWER index; an
// absent candidate - index >= vocabSize - never wins), and slot 0 holds the
// block winner. Uses warp shuffles (1 barrier instead of 9) whenever blockDim.x >= 32.
template <typename AccT>
static SD_DEVICE void greedyBlockReduce(AccT* sMaxVal, LongType* sMaxIdx, AccT localMax, LongType localIdx,
                                        const LongType vocabSize) {
    if (blockDim.x >= 32) {
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int warpId = static_cast<int>(threadIdx.x) >> 5;
        const int numWarps = static_cast<int>(blockDim.x) >> 5;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const AccT otherVal = __shfl_down_sync(0xffffffffu, localMax, offset);
            const LongType otherIdx = __shfl_down_sync(0xffffffffu, localIdx, offset);
            if (greedyTakeOther(localMax, localIdx, otherVal, otherIdx, vocabSize)) {
                localMax = otherVal;
                localIdx = otherIdx;
            }
        }
        if (lane == 0) {
            sMaxVal[warpId] = localMax;
            sMaxIdx[warpId] = localIdx;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            AccT bestVal = sMaxVal[0];
            LongType bestIdx = sMaxIdx[0];
            for (int w = 1; w < numWarps; ++w) {
                if (greedyTakeOther(bestVal, bestIdx, sMaxVal[w], sMaxIdx[w], vocabSize)) {
                    bestVal = sMaxVal[w];
                    bestIdx = sMaxIdx[w];
                }
            }
            sMaxVal[0] = bestVal;
            sMaxIdx[0] = bestIdx;
        }
        return;
    }

    sMaxVal[threadIdx.x] = localMax;
    sMaxIdx[threadIdx.x] = localIdx;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            if (greedyTakeOther(sMaxVal[threadIdx.x], sMaxIdx[threadIdx.x],
                                sMaxVal[threadIdx.x + stride], sMaxIdx[threadIdx.x + stride],
                                vocabSize)) {
                sMaxVal[threadIdx.x] = sMaxVal[threadIdx.x + stride];
                sMaxIdx[threadIdx.x] = sMaxIdx[threadIdx.x + stride];
            }
        }
        __syncthreads();
    }
}

// Greedy scan of columns [begin, end) of one row. ABSENT candidate identity:
// -inf + invalid index = vocabSize; it can never beat a real candidate. A masked
// column (tokenSampleIsMasked) is never a candidate, so a thread that saw only
// masked columns (or none) stays absent and an all-masked row returns vocabSize.
// The optional token mask (maskWords != nullptr) is read in the same pass: a
// cleared column reads as the dtype sentinel (tokenSampleMaskedRead), so it is
// skipped exactly like a stored sentinel -- no masked copy, no extra launch.
template <typename T, typename AccT>
static SD_DEVICE void greedyScanColumns(const T* logits, const LongType baseOffset, const LongType elemStride,
                                        const LongType begin, const LongType end, const LongType vocabSize,
                                        const int32_t* maskWords, const LongType maskBase,
                                        const LongType maskWordStride,
                                        AccT& localMax, LongType& localIdx) {
    if (maskWords == nullptr) {
        // Fast vectorized 16-byte load path (float4 for FP32, uint4 for FP16/BF16):
        // argmaxScanRange initializes localMax = -maskSentinelOrMax<T>(), localIdx = vocabSize,
        // visits ascending indices and updates strictly on (val > localMax), so NaNs and
        // masked sentinels (<= -maskSentinelOrMax<T>()) are rejected and lowest index wins ties —
        // identical to the masked scalar loop below.
        bool unusedNan = false;
        argmaxScanRange<T, AccT>(logits + baseOffset, begin, end, vocabSize, elemStride, localMax, localIdx, false,
                                 unusedNan);
        return;
    }
    localMax = -sd::DataTypeUtils::maskSentinelOrMax<AccT>();
    localIdx = vocabSize;
    for (LongType v = begin + threadIdx.x; v < end; v += blockDim.x) {
        AccT val = tokenSampleMaskedRead<T, AccT>(logits[baseOffset + v * elemStride],
                                                  tokenSampleMaskAllows(maskWords, maskBase, maskWordStride, v));
        // Ascending v: greedyTakeOther keeps the LOWEST index on ties (CPU parity).
        //
        // NaN guard (val == val is false for NaN): greedyTakeOther's absent-candidate
        // shortcut ("!currentValid -> return true") admits ANY otherVal once localIdx is
        // still the ABSENT sentinel, because it has no prior real value to compare
        // against. Without this guard a NaN column read before the first real candidate
        // (e.g. a leading NaN at v==0) would itself become "the" candidate, and every
        // later greedyTakeOther(NaN, ...) comparison against it is false (NaN compares
        // false to everything, including ==), so the true max could never dislodge it --
        // matching neither the CPU contract (helpers/cpu/token_sample.cpp: a direct `>`
        // comparison against the running max naturally rejects NaN) nor
        // argmax_row_scan.cuh's `if (val > localMax)` scan used by the sibling sampler
        // path. Masked columns are already excluded above; NaN must be excluded the same
        // way before it ever reaches greedyTakeOther.
        if (!tokenSampleIsMasked<T>(val) && val == val && greedyTakeOther(localMax, localIdx, val, v, vocabSize)) {
            localMax = val;
            localIdx = v;
        }
    }
}

// Kernel: greedy argmax — one block per batch element, threads cooperate via shared mem reduction.
// Used when the batch alone fills the grid (or the row is too short to split).
template <typename T>
static SD_KERNEL __launch_bounds__(256, 2) void greedyArgmaxKernel(const void* vlogits,
                                          void* voutput,
                                          const LongType vocabSize,
                                          const LongType rowStride,
                                          const LongType elemStride,
                                          const LongType rowOffset,
                                          const LongType outputStride,
                                          const int32_t* maskWords,
                                          const LongType maskRowStride,
                                          const LongType maskWordStride) {
    using AccT = typename AccType<T>::type;

    extern __shared__ char sharedMem[];
    auto sMaxVal = reinterpret_cast<AccT*>(sharedMem);
    auto sMaxIdx = reinterpret_cast<LongType*>(sMaxVal + blockDim.x);

    auto logits = reinterpret_cast<const T*>(vlogits);
    auto output = reinterpret_cast<LongType*>(voutput);

    LongType batchIdx = blockIdx.x;
    LongType baseOffset = batchIdx * rowStride + rowOffset;

    AccT localMax;
    LongType localIdx;
    greedyScanColumns<T, AccT>(logits, baseOffset, elemStride, 0, vocabSize, vocabSize,
                               maskWords, batchIdx * maskRowStride, maskWordStride, localMax, localIdx);
    greedyBlockReduce<AccT>(sMaxVal, sMaxIdx, localMax, localIdx, vocabSize);

    if (threadIdx.x == 0)
        output[batchIdx * outputStride] = sMaxIdx[0];
}

// Split-row greedy, stage 1: block (c, b) reduces the contiguous column chunk
// [c * chunkLen, min(V, (c + 1) * chunkLen)) of row b to one (value, index)
// partial in partialVal/partialIdx[b * gridDim.x + c]. Lets a small batch (decode
// batch 1 with a 50k-260k vocabulary) spread its row over many SMs instead of
// streaming it through one block.
template <typename T>
static SD_KERNEL __launch_bounds__(256, 2) void greedyArgmaxSplitKernel(const void* vlogits,
                                               typename AccType<T>::type* partialVal,
                                               LongType* partialIdx,
                                               const LongType vocabSize,
                                               const LongType rowStride,
                                               const LongType elemStride,
                                               const LongType rowOffset,
                                               const LongType chunkLen,
                                               const int32_t* maskWords,
                                               const LongType maskRowStride,
                                               const LongType maskWordStride) {
    using AccT = typename AccType<T>::type;

    extern __shared__ char sharedMem[];
    auto sMaxVal = reinterpret_cast<AccT*>(sharedMem);
    auto sMaxIdx = reinterpret_cast<LongType*>(sMaxVal + blockDim.x);

    auto logits = reinterpret_cast<const T*>(vlogits);
    const LongType chunk = blockIdx.x;
    const LongType batchIdx = blockIdx.y;
    const LongType baseOffset = batchIdx * rowStride + rowOffset;
    const LongType begin = chunk * chunkLen;
    const LongType end = sd::math::sd_min<LongType>(vocabSize, begin + chunkLen);

    AccT localMax;
    LongType localIdx;
    greedyScanColumns<T, AccT>(logits, baseOffset, elemStride, begin, end, vocabSize,
                               maskWords, batchIdx * maskRowStride, maskWordStride, localMax, localIdx);
    greedyBlockReduce<AccT>(sMaxVal, sMaxIdx, localMax, localIdx, vocabSize);

    if (threadIdx.x == 0) {
        const LongType slot = batchIdx * static_cast<LongType>(gridDim.x) + chunk;
        partialVal[slot] = sMaxVal[0];
        partialIdx[slot] = sMaxIdx[0];
    }
}

// Split-row greedy, stage 2: block b folds the `splits` partials of row b under
// the same greedyTakeOther rule and writes the token (vocabSize when every
// partial is absent, i.e. the whole row is masked).
template <typename AccT>
static SD_KERNEL __launch_bounds__(256, 2) void greedyArgmaxMergeKernel(const AccT* partialVal,
                                               const LongType* partialIdx,
                                               void* voutput,
                                               const LongType splits,
                                               const LongType vocabSize,
                                               const LongType outputStride) {
    extern __shared__ char sharedMem[];
    auto sMaxVal = reinterpret_cast<AccT*>(sharedMem);
    auto sMaxIdx = reinterpret_cast<LongType*>(sMaxVal + blockDim.x);

    auto output = reinterpret_cast<LongType*>(voutput);
    const LongType batchIdx = blockIdx.x;

    AccT localMax = -sd::DataTypeUtils::maskSentinelOrMax<AccT>();
    LongType localIdx = vocabSize;
    for (LongType c = threadIdx.x; c < splits; c += blockDim.x) {
        const AccT val = partialVal[batchIdx * splits + c];
        const LongType idx = partialIdx[batchIdx * splits + c];
        if (greedyTakeOther(localMax, localIdx, val, idx, vocabSize)) {
            localMax = val;
            localIdx = idx;
        }
    }
    greedyBlockReduce<AccT>(sMaxVal, sMaxIdx, localMax, localIdx, vocabSize);

    if (threadIdx.x == 0)
        output[batchIdx * outputStride] = sMaxIdx[0];
}

// Cross-block staging region of the context reduction buffer: bytes [0, 65536),
// below the legacy last-block ticket at tc[16384] (reduce_same.cu). Stream-ordered
// like every legacy multi-block reduction that stages partials there.
static constexpr LongType kGreedySplitStagingBytes = 65536;
// A split block must scan at least this many columns per thread; below that the
// merge launch costs more than the extra parallelism buys.
static constexpr LongType kGreedySplitMinColumnsPerThread = 8;

// Kernel: temperature + top-k + top-p (nucleus) filtered multinomial sampling.
// One block per batch element. Mirrors the CPU pipeline in cpu/token_sample.cpp exactly:
//   temp-scale -> top-k (keep k largest, EXACT, ties kept) -> softmax -> top-p (nucleus,
//   mass cutoff, ties kept) -> renormalize -> sample (shared uniform draw, index-order CDF scan).
// Weight space is w(v)=exp(tv-rowMax), tv=saturate(logit*invTemp) (so max w=1).
template <typename T>
static SD_KERNEL __launch_bounds__(256, 2) void tempTopKTopPSampleKernel(const void* vlogits,
                                               void* voutput,
                                               const LongType vocabSize,
                                               const LongType rowStride,
                                               const LongType elemStride,
                                               const LongType rowOffset,
                                               const typename AccType<T>::type invTemp,
                                               const int topK,
                                               const typename AccType<T>::type topP,
                                               const LongType rootSeed,
                                               const graph::RandomGenerator* contextRng,
                                               const int32_t* maskWords,
                                               const LongType maskRowStride,
                                               const LongType maskWordStride) {
    using AccT = typename AccType<T>::type;
    using KeyT = decltype(orderedKeyOf(AccT(0)));

    extern __shared__ char sharedMem[];
    AccT* sdata = reinterpret_cast<AccT*>(sharedMem);
    int* sidata = reinterpret_cast<int*>(sharedMem);  // phase-exclusive alias (int count phase)

    auto logits = reinterpret_cast<const T*>(vlogits);
    auto output = reinterpret_cast<LongType*>(voutput);

    LongType b = blockIdx.x;
    LongType baseOffset = b * rowStride + rowOffset;
    const LongType maskBase = b * maskRowStride;

    // Already AccT-typed at the kernel ABI (double for double logits, float
    // otherwise); no further widening needed here.
    AccT invTempAcc = invTemp;
    AccT topPAcc    = topP;

    // The raw logit of column v, or the dtype sentinel where the optional token
    // mask clears it (tokenSampleMaskedRead) -- bit-identical to sampling a copy
    // holding that sentinel, without materializing it.
    auto rawAt = [&](LongType v) {
        return tokenSampleMaskedRead<T, AccT>(logits[baseOffset + v * elemStride],
                                              tokenSampleMaskAllows(maskWords, maskBase, maskWordStride, v));
    };

    // tv = saturate((AccT)logit * invTemp) (tokenSampleTemperatureScale): the
    // finite AccT range, so an unmasked FLOAT -FLT_MAX at temperature < 1 stays
    // -FLT_MAX instead of -inf, rowMax stays finite and its weight is exp(0) = 1
    // (no -inf - -inf = NaN, no V). The mask test stays on the raw logit.
    auto tvAt = [&](LongType v) {
        return tokenSampleTemperatureScale<AccT>(rawAt(v), invTempAcc);
    };

    // Phase 1: rowMax of temperature-scaled logits (numerical stability)
    AccT localMax = -sd::DataTypeUtils::max<AccT>();
    for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
        AccT tv = tvAt(v);
        if (tv > localMax) localMax = tv;
    }
    const AccT rowMax = tsBlockMaxAcc<AccT>(sdata, localMax);

    // Phase 2: EXACT top-k key threshold. When blockDim.x >= 32 (up to 8 warps),
    // 4-bit (16-bin) zero-atomic radix select resolves 4 bits per pass over the
    // order-preserving IEEE-754 key (8 passes for float32 vs 32, 16 for float64 vs 64),
    // yielding the bit-exact same k-th largest key.
    const bool topKActive = (topK > 0 && topK < vocabSize);
    KeyT kThrKey = static_cast<KeyT>(0);
    if (topKActive) {
        constexpr int kKeyBits = static_cast<int>(sizeof(KeyT) * 8);
        if (blockDim.x >= 32) {
            constexpr int kTopShift = kKeyBits - 4;
            __shared__ int warpHist[8][16];
            __shared__ int radixHist[16];
            __shared__ KeyT sKey;
            __shared__ int sRemaining;

            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int warpId = static_cast<int>(threadIdx.x) >> 5;
            const int numWarps = static_cast<int>(blockDim.x) >> 5;

            KeyT prefixMask = 0;
            int remaining = topK;
            for (int shift = kTopShift; shift >= 0; shift -= 4) {
                int lHist[16];
#pragma unroll
                for (int bIdx = 0; bIdx < 16; ++bIdx) lHist[bIdx] = 0;

                if (shift == kTopShift) {
                    for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
                        const KeyT pk = orderedKeyOf(tvAt(v));
                        lHist[static_cast<int>((pk >> kTopShift) & 15)]++;
                    }
                } else {
                    for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
                        const KeyT pk = orderedKeyOf(tvAt(v));
                        if ((pk & prefixMask) == kThrKey) {
                            lHist[static_cast<int>((pk >> shift) & 15)]++;
                        }
                    }
                }

                for (int bIdx = 0; bIdx < 16; ++bIdx) {
                    const int wc = tsWarpSumInt(lHist[bIdx]);
                    if (lane == 0) warpHist[warpId][bIdx] = wc;
                }
                __syncthreads();

                if (threadIdx.x < 16) {
                    int sum = 0;
                    for (int w = 0; w < numWarps; ++w) sum += warpHist[w][threadIdx.x];
                    radixHist[threadIdx.x] = sum;
                }
                __syncthreads();

                if (threadIdx.x == 0) {
                    int chosen = 0;
                    for (int bIdx = 15; bIdx >= 0; --bIdx) {
                        if (radixHist[bIdx] >= remaining) {
                            chosen = bIdx;
                            break;
                        }
                        remaining -= radixHist[bIdx];
                    }
                    sKey = kThrKey | (static_cast<KeyT>(chosen) << shift);
                    sRemaining = remaining;
                }
                __syncthreads();
                kThrKey = sKey;
                remaining = sRemaining;
                prefixMask |= (static_cast<KeyT>(0xF) << shift);
            }
        } else {
            for (int bit = kKeyBits - 1; bit >= 0; bit--) {
                KeyT candidate = kThrKey | (static_cast<KeyT>(1) << bit);
                int localCount = 0;
                for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
                    AccT tv = tvAt(v);
                    if (orderedKeyOf(tv) >= candidate) localCount++;
                }
                if (tsBlockSumInt(sidata, localCount) >= topK) kThrKey = candidate;
            }
        }
    }

    // Masked columns (tokenSampleIsMasked on the raw logit) weigh EXACTLY 0 and
    // are never kept; sd_exp's [-88, 88] input clamp would otherwise give them
    // exp(-88). They cannot move rowMax or the top-k key threshold: a masked tv
    // is below every unmasked tv, so both are the unmasked-only values.
    auto maskedAt = [&](LongType v) {
        return tokenSampleIsMasked<T>(rawAt(v));
    };
    auto weightOf = [&](bool masked, AccT tv) {
        return masked ? static_cast<AccT>(0.0) : sd::math::sd_exp<AccT, AccT>(tv - rowMax);
    };

    constexpr int kSmemSurvCap = 256;
    __shared__ LongType survIdx[kSmemSurvCap];
    __shared__ AccT survW[kSmemSurvCap];
    __shared__ int survOff[256];

    // Fast shared-memory survivor path when topK <= 256: compact all unmasked top-k
    // survivors into shared memory in strictly ascending vocab index order (zero atomics),
    // then run Phase 3 (top-p) and Phase 4 (sumFinal + CDF draw) purely inside shared memory
    // with zero further global VRAM reads or exp() evaluations.
    const LongType chunk = (vocabSize + static_cast<LongType>(blockDim.x) - 1) / static_cast<LongType>(blockDim.x);
    const LongType origin = static_cast<LongType>(threadIdx.x) * chunk;
    const LongType chunkStart = origin < vocabSize ? origin : vocabSize;
    const LongType chunkEnd = (chunkStart + chunk < vocabSize) ? (chunkStart + chunk) : vocabSize;

    if (topKActive && topK <= kSmemSurvCap) {
        constexpr int kLocalCacheCap = 8;
        LongType lIdx[kLocalCacheCap];
        AccT lW[kLocalCacheCap];
        int localSurv = 0;
        for (LongType v = chunkStart; v < chunkEnd; ++v) {
            const AccT tv = tvAt(v);
            if (orderedKeyOf(tv) >= kThrKey) {
                const bool masked = maskedAt(v);
                if (!masked) {
                    const AccT w = weightOf(false, tv);
                    if (localSurv < kLocalCacheCap) {
                        lIdx[localSurv] = v;
                        lW[localSurv] = w;
                    }
                    localSurv++;
                }
            }
        }
        survOff[threadIdx.x] = localSurv;
        __syncthreads();

        __shared__ int sTotalSurv;
        if (threadIdx.x == 0) {
            int running = 0;
            for (unsigned int t = 0; t < blockDim.x; ++t) {
                const int cnt = survOff[t];
                survOff[t] = running;
                running += cnt;
            }
            sTotalSurv = running;
        }
        __syncthreads();

        const int totalSurv = sTotalSurv;
        if (totalSurv <= kSmemSurvCap) {
            if (localSurv > 0) {
                int dst = survOff[threadIdx.x];
                if (localSurv <= kLocalCacheCap) {
                    for (int i = 0; i < localSurv; ++i) {
                        survIdx[dst + i] = lIdx[i];
                        survW[dst + i] = lW[i];
                    }
                } else {
                    for (LongType v = chunkStart; v < chunkEnd; ++v) {
                        const AccT tv = tvAt(v);
                        if (orderedKeyOf(tv) >= kThrKey) {
                            const bool masked = maskedAt(v);
                            if (!masked) {
                                survIdx[dst] = v;
                                survW[dst] = weightOf(false, tv);
                                dst++;
                            }
                        }
                    }
                }
            }
            __syncthreads();

            if (threadIdx.x == 0) {
                AccT sumK = static_cast<AccT>(0.0);
                for (int i = 0; i < totalSurv; ++i) sumK += survW[i];

                AccT pThr = static_cast<AccT>(0.0);
                if (topPAcc > static_cast<AccT>(0.0) && topPAcc < static_cast<AccT>(1.0) && sumK > static_cast<AccT>(0.0)) {
                    AccT lo = static_cast<AccT>(0.0), hi = static_cast<AccT>(1.0);
                    for (int iter = 0; iter < 32; ++iter) {
                        const AccT mid = (lo + hi) * static_cast<AccT>(0.5);
                        AccT kept = static_cast<AccT>(0.0);
                        for (int i = 0; i < totalSurv; ++i) {
                            if (survW[i] >= mid) kept += survW[i];
                        }
                        if (kept >= topPAcc * sumK) { pThr = mid; lo = mid; } else { hi = mid; }
                    }
                }

                AccT sumFinal = static_cast<AccT>(0.0);
                for (int i = 0; i < totalSurv; ++i) {
                    if (survW[i] >= pThr) sumFinal += survW[i];
                }

                const LongType root = contextRng != nullptr ? tokenSampleContextRoot(*contextRng) : rootSeed;
                const AccT target = static_cast<AccT>(tokenSampleUniform(root, b, kTokenSampleDrawTarget)) * sumFinal;

                AccT cumSum = static_cast<AccT>(0.0);
                LongType sampled = vocabSize;
                for (int i = 0; i < totalSurv; ++i) {
                    const AccT w = survW[i];
                    if (w >= pThr) {
                        cumSum += w;
                        if (cumSum >= target) { sampled = survIdx[i]; break; }
                    }
                }
                if (sampled >= vocabSize) {
                    AccT bestW = -sd::DataTypeUtils::maskSentinelOrMax<AccT>();
                    LongType bestIdx = vocabSize;
                    for (int i = 0; i < totalSurv; ++i) {
                        const AccT w = survW[i];
                        if (w >= pThr && greedyTakeOther<AccT>(bestW, bestIdx, w, survIdx[i], vocabSize)) {
                            bestW = w;
                            bestIdx = survIdx[i];
                        }
                    }
                    sampled = bestIdx;
                }
                output[b] = sampled;
            }
            return;
        }
    }

    // General path (!topKActive, topK > 256, or > 256 ties at kThrKey):
    // sumK = total weight kept by top-k (renormalization base for top-p)
    AccT localSumK = static_cast<AccT>(0.0);
    for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
        AccT tv = tvAt(v);
        if (!topKActive || orderedKeyOf(tv) >= kThrKey) {
            localSumK += weightOf(maskedAt(v), tv);
        }
    }
    const AccT sumK = tsBlockSumAcc<AccT>(sdata, localSumK);

    // Phase 3: top-p (nucleus) weight threshold over the top-k survivors —
    // smallest descending-mass prefix reaching topP*sumK; boundary weight is
    // the cutoff (ties at that weight are kept via the >= test below).
    AccT pThr = static_cast<AccT>(0.0);
    if (topPAcc > static_cast<AccT>(0.0) && topPAcc < static_cast<AccT>(1.0) && sumK > static_cast<AccT>(0.0)) {
        AccT lo = static_cast<AccT>(0.0), hi = static_cast<AccT>(1.0);
        for (int iter = 0; iter < 32; iter++) {
            AccT mid = (lo + hi) * static_cast<AccT>(0.5);
            AccT localKept = static_cast<AccT>(0.0);
            for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
                AccT tv = tvAt(v);
                if (!topKActive || orderedKeyOf(tv) >= kThrKey) {
                    AccT w = weightOf(maskedAt(v), tv);
                    if (w >= mid) localKept += w;
                }
            }
            const AccT kept = tsBlockSumAcc<AccT>(sdata, localKept);
            if (kept >= topPAcc * sumK) { pThr = mid; lo = mid; } else { hi = mid; }
        }
    }

    // Combined "kept" predicate for sampling: unmasked AND top-k (exact key
    // test) AND top-p (weight >= pThr; pThr stays 0 when top-p is inactive).
    // The explicit !masked term matters: with pThr == 0 a 0-weight column
    // would otherwise pass, and a u == 0 target would pick it.
    auto isKept = [&](bool masked, AccT tv, AccT w) {
        return !masked && (!topKActive || orderedKeyOf(tv) >= kThrKey) && w >= pThr;
    };

    // Phase 4 (fused sumFinal + block-parallel contiguous chunk CDF scan + argmax fallback):
    // Every thread scans its contiguous vocab slice [chunkStart, chunkEnd) in parallel; thread 0
    // sums the <=256 chunk masses and re-scans only the single winning 1/blockDim.x chunk.
    AccT chunkMass = static_cast<AccT>(0.0);
    int chunkHasKept = 0;
    AccT chunkBestW = -sd::DataTypeUtils::maskSentinelOrMax<AccT>();
    LongType chunkBestIdx = vocabSize;
    for (LongType v = chunkStart; v < chunkEnd; ++v) {
        const AccT tv = tvAt(v);
        const bool masked = maskedAt(v);
        const AccT w = weightOf(masked, tv);
        if (isKept(masked, tv, w)) {
            chunkMass += w;
            chunkHasKept = 1;
            if (greedyTakeOther<AccT>(chunkBestW, chunkBestIdx, w, v, vocabSize)) {
                chunkBestW = w;
                chunkBestIdx = v;
            }
        }
    }
    sdata[threadIdx.x] = chunkMass;
    survOff[threadIdx.x] = chunkHasKept;
    survW[threadIdx.x] = chunkBestW;
    survIdx[threadIdx.x] = chunkBestIdx;
    __syncthreads();

    if (threadIdx.x == 0) {
        AccT sumFinal = static_cast<AccT>(0.0);
        for (unsigned int c = 0; c < blockDim.x; ++c) {
            if (survOff[c] != 0) sumFinal += sdata[c];
        }

        const LongType root = contextRng != nullptr ? tokenSampleContextRoot(*contextRng) : rootSeed;
        const AccT target = static_cast<AccT>(tokenSampleUniform(root, b, kTokenSampleDrawTarget)) * sumFinal;

        AccT cumSum = static_cast<AccT>(0.0);
        LongType sampled = vocabSize;
        for (unsigned int c = 0; c < blockDim.x; ++c) {
            if (survOff[c] == 0) continue;
            const AccT nextCum = cumSum + sdata[c];
            if (nextCum >= target) {
                const LongType cStart = static_cast<LongType>(c) * chunk;
                const LongType cEnd = (cStart + chunk < vocabSize) ? (cStart + chunk) : vocabSize;
                for (LongType v = cStart; v < cEnd; ++v) {
                    const AccT tv = tvAt(v);
                    const bool masked = maskedAt(v);
                    const AccT w = weightOf(masked, tv);
                    if (isKept(masked, tv, w)) {
                        cumSum += w;
                        if (cumSum >= target) { sampled = v; break; }
                    }
                }
                if (sampled < vocabSize) break;
            } else {
                cumSum = nextCum;
            }
        }
        if (sampled >= vocabSize) {
            // Numerical guard: fold the <=256 per-chunk kept argmax winners under greedyTakeOther.
            AccT bestW = -sd::DataTypeUtils::maskSentinelOrMax<AccT>();
            LongType bestIdx = vocabSize;
            for (unsigned int c = 0; c < blockDim.x; ++c) {
                if (survOff[c] != 0 &&
                    greedyTakeOther<AccT>(bestW, bestIdx, survW[c], survIdx[c], vocabSize)) {
                    bestW = survW[c];
                    bestIdx = survIdx[c];
                }
            }
            sampled = bestIdx;
        }
        output[b] = sampled;
    }
}

template <typename T>
static void tokenSampleLauncher(NDArray* logits, NDArray* output, NDArray* mask,
                                 double temperature, int topK, double topP,
                                 LongType seed, graph::RandomGenerator* rng, LaunchContext* context) {
    auto stream = context->getCudaStream();
    auto rank = logits->rankOf();

    LongType batch = 1;
    LongType vocabSize;
    LongType seqLen = 1;

    if (rank == 1) {
        vocabSize = logits->sizeAt(0);
    } else if (rank == 2) {
        batch = logits->sizeAt(0);
        vocabSize = logits->sizeAt(1);
    } else {
        batch = logits->sizeAt(0);
        seqLen = logits->sizeAt(1);
        vocabSize = logits->sizeAt(2);
    }

    auto strides = logits->stridesOf();
    LongType rowStride, elemStride, rowOffset;
    if (rank == 1) {
        rowStride = 0;
        elemStride = strides[0];
        rowOffset = 0;
    } else if (rank == 2) {
        rowStride = strides[0];
        elemStride = strides[1];
        rowOffset = 0;
    } else {
        rowStride = strides[0];
        elemStride = strides[2];
        rowOffset = (seqLen - 1) * strides[1];
    }

    bool greedy = (temperature <= 0.0 && topK <= 0 && topP <= 0.0);

    // Zero rows: nothing to select and a zero-block launch is invalid.
    if (batch <= 0) return;

    // Optional token mask (device words; the caller's prepareSpecialUse made
    // them current on this stream). nullptr allows every column.
    TokenSampleMaskLayout maskLayout;
    const char* maskError = "";
    if (!resolveTokenSampleMask(mask, batch, vocabSize, maskLayout, &maskError)) THROW_EXCEPTION(maskError);
    const int32_t* maskWords = mask == nullptr ? nullptr : reinterpret_cast<const int32_t*>(mask->specialBuffer());

    dim3 launchDims = getLaunchDims("token_sample");
    // Both kernels below run blockDim-halving tree reductions (token_sample_semantics.h).
    if (!tokenSampleBlockIsValid(static_cast<LongType>(launchDims.y))) {
        std::string msg = "tokenSample: token_sample block size " + std::to_string(launchDims.y) +
                          " must be a power of two in [1, 256]";
        THROW_EXCEPTION(msg.c_str());
    }
    using AccT = typename AccType<T>::type;
    size_t sharedSize = launchDims.y * (sizeof(AccT) + sizeof(LongType));
    // Rank-0 output (rank-1 logits) has one element; otherwise honor the output's own stride.
    const LongType outputStride = output->rankOf() > 0 ? output->stridesOf()[0] : 0;

    if (greedy) {
        // Split each row over several blocks when the batch alone cannot fill the
        // token_sample grid cap (launchDims.x): decode batch 1 would otherwise stream
        // its whole 50k-260k row through one block on one SM, which is slower than
        // the multi-block argmax index reduction it replaces. The split count is
        // bounded by the grid cap, by the minimum per-thread work, by the staging
        // region, and by the CUDA grid-y limit for the batch dimension.
        const LongType threads = static_cast<LongType>(launchDims.y);
        const LongType gridCap = static_cast<LongType>(launchDims.x);
        void* staging = context->getReductionPointer();
        LongType splits = 1;
        if (staging != nullptr && gridCap > 1 && batch <= 65535) {
            const LongType minColumnsPerBlock = threads * kGreedySplitMinColumnsPerThread;
            const LongType byWork = vocabSize / minColumnsPerBlock;
            const LongType byGrid = gridCap / batch;
            const LongType partialBytes = static_cast<LongType>(sizeof(AccT) + sizeof(LongType));
            const LongType byStaging = kGreedySplitStagingBytes / (partialBytes * batch);
            splits = sd::math::sd_max<LongType>(
                1, sd::math::sd_min<LongType>(byWork, sd::math::sd_min<LongType>(byGrid, byStaging)));
        }

        if (splits <= 1) {
            greedyArgmaxKernel<T><<<batch, launchDims.y, sharedSize, *stream>>>(
                logits->specialBuffer(), output->specialBuffer(),
                vocabSize, rowStride, elemStride, rowOffset, outputStride,
                maskWords, maskLayout.rowStride, maskLayout.wordStride);
            DebugHelper::checkGlobalErrorCode("greedyArgmax failed");
        } else {
            // Round chunkLen up to a multiple of 8 elements so every split chunk starts on a
            // 16-byte boundary for both 4-byte (float4) and 2-byte (uint4) vectorized loads.
            const LongType rawChunkLen = (vocabSize + splits - 1) / splits;
            const LongType chunkLen = (rawChunkLen + 7) & ~static_cast<LongType>(7);
            splits = (vocabSize + chunkLen - 1) / chunkLen;
            const LongType numPartials = batch * splits;
            // Values first, then the 8-byte aligned index array; both inside the staging region.
            auto partialVal = reinterpret_cast<AccT*>(staging);
            const LongType idxByteOffset = ((numPartials * static_cast<LongType>(sizeof(AccT)) + 7) / 8) * 8;
            auto partialIdx = reinterpret_cast<LongType*>(reinterpret_cast<int8_t*>(staging) + idxByteOffset);

            dim3 splitGrid(static_cast<unsigned int>(splits), static_cast<unsigned int>(batch), 1);
            greedyArgmaxSplitKernel<T><<<splitGrid, launchDims.y, sharedSize, *stream>>>(
                logits->specialBuffer(), partialVal, partialIdx,
                vocabSize, rowStride, elemStride, rowOffset, chunkLen,
                maskWords, maskLayout.rowStride, maskLayout.wordStride);
            DebugHelper::checkGlobalErrorCode("greedyArgmaxSplit failed");

            greedyArgmaxMergeKernel<AccT><<<batch, launchDims.y, sharedSize, *stream>>>(
                partialVal, partialIdx, output->specialBuffer(), splits, vocabSize, outputStride);
            DebugHelper::checkGlobalErrorCode("greedyArgmaxMerge failed");
        }
    } else {
        // invTemp by multiply (never divide), and the seed resolved ONCE per
        // call — no more clock()-based seeding. Both rules are shared with CPU
        // and Vulkan (token_sample_semantics.h). A seed <= 0 with the op's
        // generator reads the root from its device-resident state in stream
        // order and advances it after the launch (ADR 0126), so a captured
        // call draws a fresh root on every replay; without one it resolves on
        // the host.
        AccT invTemp = tokenSampleInverseTemperature<AccT>(temperature);
        const bool contextRoot = seed <= 0 && rng != nullptr;
        LongType rootSeed = contextRoot ? 0 : resolveTokenSampleSeed(seed);
        size_t smShared = launchDims.y * sizeof(AccT);
        graph::RandomStateLease lease;
        if (contextRoot) lease = graph::randomStateAcquire(rng, *stream);

        // Full pipeline: temperature + top-k + top-p (nucleus) filtered multinomial sampling,
        // matching CPU token_sample.
        tempTopKTopPSampleKernel<T><<<batch, launchDims.y, smShared, *stream>>>(
            logits->specialBuffer(), output->specialBuffer(),
            vocabSize, rowStride, elemStride, rowOffset,
            invTemp, topK, static_cast<AccT>(topP), rootSeed, contextRoot ? lease.device : nullptr,
            maskWords, maskLayout.rowStride, maskLayout.wordStride);
        // The advance releases a scratch lease, so nothing that throws sits between it and the acquire.
        if (contextRoot) graph::randomStateAdvance(rng, lease, *stream, kTokenSampleContextSteps);
        DebugHelper::checkGlobalErrorCode("tempTopKTopPSample failed");
    }
}

// Dynamic shared memory of the sampling kernels: an 8-byte entry per thread (an index or a
// measure), then two accumulator entries per thread.
template <typename AccT>
struct TokenSampleShared {
  LongType* index;
  AccT* first;
  AccT* second;

  SD_DEVICE explicit TokenSampleShared(unsigned char* base)
      : index(reinterpret_cast<LongType*>(base)),
        first(reinterpret_cast<AccT*>(index + blockDim.x)),
        second(first + blockDim.x) {}

  static size_t bytes(unsigned int threads) {
    return static_cast<size_t>(threads) * (sizeof(LongType) + 2 * sizeof(AccT));
  }
};

// Folds the per-thread entries of the block onto entry 0 for any block size (the launch
// dimensions can be overridden to any value): each step merges the upper part of the active
// entries onto the lower part. merge(into, from) combines entry from into entry into. Every
// thread of the block calls it once its entries are written; entry 0 is final on return.
template <typename Merge>
static SD_DEVICE void tokenSampleFold(Merge merge) {
  __syncthreads();
  for (unsigned int active = blockDim.x; active > 1;) {
    const unsigned int kept = (active + 1) / 2;
    if (threadIdx.x < active - kept) merge(threadIdx.x, threadIdx.x + kept);
    __syncthreads();
    active = kept;
  }
}

// Greedy selection, one block per row, for the standalone draw/weight path (see
// tokenSampleDrawKernel below) used by gpu_top_k_sample / gpu_top_p_sample -- distinct from
// greedyArgmaxKernel above, which is the mask-aware path tokenSample/tokenSampleMasked/
// tokenSamplePolicy use. Per-thread scan and candidate contract: cuda/argmax_row_scan.cuh (the
// CPU argmax: NaN is never selected, lowest index wins ties, a row with no value above -inf
// yields index 0 at probability 0); the block merge applies the shared greedyTakeOther rule
// (token_sample_semantics.h).
template <typename T>
static SD_KERNEL __launch_bounds__(256, 2) void tokenSampleGreedyKernel(
    const T* logits, LongType* output, LongType outputStride,
    typename simdOps::AggregateType<T>::type* probabilities, LongType probabilityStride, LongType vocabSize,
    LongType rowStride, LongType elemStride, LongType rowOffset) {
  using AccT = typename simdOps::AggregateType<T>::type;
  extern __shared__ unsigned char tokenSampleSharedMemory[];
  const TokenSampleShared<AccT> shared(tokenSampleSharedMemory);
  const LongType b = blockIdx.x;

  AccT localMax;
  LongType localIndex;
  bool unusedNan = false;
  argmaxScanRow<T, AccT>(logits + b * rowStride + rowOffset, vocabSize, elemStride, localMax, localIndex, false,
                         unusedNan);
  shared.first[threadIdx.x] = localMax;
  shared.index[threadIdx.x] = localIndex;
  tokenSampleFold([&](unsigned int into, unsigned int from) {
    if (greedyTakeOther(shared.first[into], shared.index[into], shared.first[from], shared.index[from], vocabSize)) {
      shared.first[into] = shared.first[from];
      shared.index[into] = shared.index[from];
    }
  });

  if (threadIdx.x == 0) {
    const bool found = shared.index[0] < vocabSize;
    output[b * outputStride] = found ? shared.index[0] : 0;
    if (probabilities != nullptr) probabilities[b * probabilityStride] = static_cast<AccT>(found ? 1 : 0);
  }
}

// A row of logits read as softmax weights (tokenSampleWeight): every pass recomputes a weight
// bit for bit, so the passes agree on which tokens a threshold keeps. A logit at the mask sentinel of the storage
// type T weighs exactly 0 (tokenSampleIsSentinel on the raw logit: -inf for FLOAT/DOUBLE, the finite -65504 for HALF,
// -max for BFLOAT16), whatever the temperature.
template <typename T, typename AccT>
struct TokenSampleRow {
  const T* logits;
  LongType vocabSize;
  LongType elemStride;
  AccT invTemp;
  AccT rowMax;

  SD_DEVICE AccT weight(LongType v) const {
    const AccT raw = static_cast<AccT>(logits[v * elemStride]);
    return tokenSampleWeight<AccT>(tokenSampleScaled<AccT>(raw, invTemp), rowMax, tokenSampleIsSentinel<T>(raw));
  }
};

// What a threshold keeps of a row: the measure of the kept tokens (their count when M is LongType,
// their weight when M is the accumulator type), the smallest kept weight and the largest positive
// weight below the threshold (-1 when there is none).
template <typename M, typename AccT>
struct TokenSampleKept {
  M measure;
  AccT up;
  AccT down;
};

// The measure a kept weight adds: the weight itself for a mass, one for a count.
template <typename M, typename AccT>
SD_DEVICE SD_INLINE M tokenSampleMeasureOf(AccT weight) {
  if constexpr (std::is_same<M, AccT>::value) {
    return weight;
  } else {
    return static_cast<M>(1);
  }
}

template <typename M, typename AccT>
SD_DEVICE SD_INLINE M tokenSampleMeasureAdd(M measure, M addend) {
  if constexpr (std::is_same<M, AccT>::value) {
    return reproducible::add<AccT>(measure, addend);
  } else {
    return measure + addend;
  }
}

// Every thread returns the same result: the measure sums per thread in stride order, then over
// the block in a fixed fold order, so it is the same function of the threshold in every pass and
// never grows with the threshold (rounded sums of nonnegative terms are monotone).
template <typename M, typename T, typename AccT>
static SD_DEVICE TokenSampleKept<M, AccT> tokenSampleKeep(const TokenSampleRow<T, AccT>& row, AccT threshold,
                                                         const TokenSampleShared<AccT>& shared) {
  const AccT zero = static_cast<AccT>(0);
  M measure = static_cast<M>(0);
  AccT up = DataTypeUtils::maskSentinelOrMax<AccT>();
  AccT down = static_cast<AccT>(-1);
  for (LongType v = threadIdx.x; v < row.vocabSize; v += blockDim.x) {
    const AccT w = row.weight(v);
    if (!(w > zero)) continue;
    if (w >= threshold) {
      measure = tokenSampleMeasureAdd<M, AccT>(measure, tokenSampleMeasureOf<M, AccT>(w));
      if (w < up) up = w;
    } else if (w > down) {
      down = w;
    }
  }

  M* measures = reinterpret_cast<M*>(shared.index);
  measures[threadIdx.x] = measure;
  shared.first[threadIdx.x] = up;
  shared.second[threadIdx.x] = down;
  tokenSampleFold([&](unsigned int into, unsigned int from) {
    measures[into] = tokenSampleMeasureAdd<M, AccT>(measures[into], measures[from]);
    if (shared.first[from] < shared.first[into]) shared.first[into] = shared.first[from];
    if (shared.second[from] > shared.second[into]) shared.second[into] = shared.second[from];
  });
  const TokenSampleKept<M, AccT> kept{measures[0], shared.first[0], shared.second[0]};
  __syncthreads();
  return kept;
}

// The largest threshold of at least floor whose kept set is not empty and measures at least need,
// or floor when there is none. The search keeps lo at a threshold that qualifies (floor aside)
// and top at or above the answer, both on weight values: a qualifying midpoint lifts lo to the
// smallest weight it keeps (which keeps the same tokens), any other lowers top to the largest
// weight below it. Each pass halves the interval or closes it, and the answer is exact.
template <typename M, typename T, typename AccT>
static SD_DEVICE AccT tokenSampleThreshold(const TokenSampleRow<T, AccT>& row, AccT floor, M need,
                                           const TokenSampleShared<AccT>& shared) {
  AccT lo = floor;
  AccT top = static_cast<AccT>(1);
  while (lo < top) {
    AccT mid = lo + (top - lo) * static_cast<AccT>(0.5);
    if (!(mid > lo)) mid = top;
    const TokenSampleKept<M, AccT> kept = tokenSampleKeep<M>(row, mid, shared);
    if (kept.measure > static_cast<M>(0) && kept.measure >= need) {
      lo = kept.up;
    } else {
      top = kept.down;
    }
  }
  return lo;
}

// Temperature, top-k and top-p truncated draw, one block per row (see tokenSampleDraw). The
// thresholds are the CPU's: top-k keeps the topK-th largest positive weight (a count search),
// top-p the largest threshold above it still holding topP of the top-k mass (a mass search).
// The draw sums the kept weights of contiguous chunks of the row, one chunk per thread, and one
// thread walks the chunk sums to the chunk holding u_b times the total, then that chunk's tokens.
// Standalone draw/weight path used by gpu_top_k_sample / gpu_top_p_sample (the context's
// graph::RandomGenerator, a seeded one, or caller-supplied uniforms, no token mask) -- distinct from
// tempTopKTopPSampleKernel above, which is the mask-aware, token_sample_semantics.h-Philox-seeded
// path tokenSample/tokenSampleMasked/tokenSamplePolicy use. The context's generator is read through
// its device-resident copy (contextRng, from graph::randomStateAcquire) when it runs, as random.cu's
// samplers do: by value its capture-time state would be baked into every CUDA graph replay. A fixed
// seed's generator (seeded, used when contextRng is null) is the same on every call, so by value.
template <typename T>
static SD_KERNEL __launch_bounds__(256, 2) void tokenSampleDrawKernel(
    const T* logits, LongType* output, LongType outputStride,
    typename simdOps::AggregateType<T>::type* probabilities, LongType probabilityStride,
    const typename simdOps::AggregateType<T>::type* uniforms, LongType uniformStride, graph::RandomGenerator seeded,
    const graph::RandomGenerator* contextRng,
    LongType vocabSize, LongType rowStride, LongType elemStride, LongType rowOffset,
    typename simdOps::AggregateType<T>::type invTemp, int topK, typename simdOps::AggregateType<T>::type topP) {
  using AccT = typename simdOps::AggregateType<T>::type;
  extern __shared__ unsigned char tokenSampleSharedMemory[];
  const TokenSampleShared<AccT> shared(tokenSampleSharedMemory);
  const LongType b = blockIdx.x;
  const AccT zero = static_cast<AccT>(0);
  TokenSampleRow<T, AccT> row{logits + b * rowStride + rowOffset, vocabSize, elemStride, invTemp, zero};

  // The maximum starts at the lowest finite value, so a row of -inf weighs 0 throughout.
  AccT localMax = -DataTypeUtils::max<AccT>();
  for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
    const AccT scaled = tokenSampleScaled<AccT>(static_cast<AccT>(row.logits[v * elemStride]), invTemp);
    if (scaled > localMax) localMax = scaled;
  }
  shared.first[threadIdx.x] = localMax;
  tokenSampleFold([&](unsigned int into, unsigned int from) {
    if (shared.first[from] > shared.first[into]) shared.first[into] = shared.first[from];
  });
  row.rowMax = shared.first[0];
  __syncthreads();

  AccT threshold = zero;
  if (topK > 0 && topK < vocabSize) {
    threshold = tokenSampleThreshold<LongType>(row, zero, static_cast<LongType>(topK), shared);
  }
  if (topP > zero && topP < static_cast<AccT>(1)) {
    const AccT massK = tokenSampleKeep<AccT>(row, threshold, shared).measure;
    if (massK > zero) {
      threshold = tokenSampleThreshold<AccT>(row, threshold, reproducible::multiply<AccT>(topP, massK), shared);
    }
  }

  const LongType chunk = (vocabSize + blockDim.x - 1) / blockDim.x;
  const LongType chunkOrigin = static_cast<LongType>(threadIdx.x) * chunk;
  const LongType chunkStart = chunkOrigin < vocabSize ? chunkOrigin : vocabSize;
  const LongType chunkEnd = chunkStart + chunk < vocabSize ? chunkStart + chunk : vocabSize;
  AccT mass = zero;
  LongType lastKept = -1;
  for (LongType v = chunkStart; v < chunkEnd; v++) {
    const AccT w = row.weight(v);
    if (w > zero && w >= threshold) {
      mass = reproducible::add<AccT>(mass, w);
      lastKept = v;
    }
  }
  shared.index[threadIdx.x] = lastKept;
  shared.first[threadIdx.x] = mass;
  __syncthreads();

  if (threadIdx.x != 0) return;
  AccT total = zero;
  LongType last = -1;
  for (unsigned int c = 0; c < blockDim.x; c++) {
    if (shared.index[c] < 0) continue;
    total = reproducible::add<AccT>(total, shared.first[c]);
    last = shared.index[c];
  }
  LongType token = 0;
  AccT probability = zero;
  if (last >= 0) {
    graph::RandomGenerator generator = contextRng != nullptr ? *contextRng : seeded;
    const AccT u = uniforms != nullptr ? uniforms[b * uniformStride] : generator.relativeT<AccT>(b);
    const AccT target = reproducible::multiply<AccT>(u, total);
    // The kept token whose cumulative weight first exceeds the target; the last kept token of the
    // chunk that crosses it, or of the row, when rounding leaves none.
    token = last;
    AccT cumulative = zero;
    for (unsigned int c = 0; c < blockDim.x; c++) {
      if (shared.index[c] < 0) continue;
      const AccT next = reproducible::add<AccT>(cumulative, shared.first[c]);
      if (next > target) {
        const LongType chunkLast = shared.index[c];
        token = chunkLast;
        for (LongType v = static_cast<LongType>(c) * chunk; v < chunkLast; v++) {
          const AccT w = row.weight(v);
          if (w > zero && w >= threshold) {
            cumulative = reproducible::add<AccT>(cumulative, w);
            if (cumulative > target) {
              token = v;
              break;
            }
          }
        }
        break;
      }
      cumulative = next;
    }
    probability = reproducible::divide<AccT>(row.weight(token), total);
  }
  output[b * outputStride] = token;
  if (probabilities != nullptr) probabilities[b * probabilityStride] = probability;
}

// Per-row operands the kernels address through a stride in the kernels' data types are used in
// place; others stage through arrays of those types, converted by the central assign (FP8
// included). Every staged array retires behind its last consumer on the stream.
template <typename T>
static void tokenSampleDraw_(NDArray* logits, NDArray* output, NDArray* probabilities, NDArray* uniforms,
                             graph::RandomGenerator& rng, LongType seed, double temperature, int topK, double topP,
                             LaunchContext* context) {
  using AccT = typename simdOps::AggregateType<T>::type;
  const DataType accType = DataTypeUtils::fromT<AccT>();
  const TokenSampleRows rows = tokenSampleRows(logits);
  const bool greedy = tokenSampleIsGreedy(temperature, topK, topP);
  const AccT invTemp = static_cast<AccT>(temperature > 0.0 ? 1.0 / temperature : 1.0);
  const AccT keepMass = static_cast<AccT>(topP);
  std::vector<LongType> batchShape = {rows.batch};

  LongType tokenStride = tokenSampleRowStride(output);
  NDArray* tokens = output;
  if (tokenStride < 0) {
    tokens = new NDArray('c', batchShape, output->dataType(), context);
    tokenStride = 1;
  }

  NDArray* chosen = nullptr;
  LongType chosenStride = 0;
  if (probabilities != nullptr) {
    chosenStride = tokenSampleRowStride(probabilities);
    chosen = probabilities;
    if (probabilities->dataType() != accType || chosenStride < 0) {
      chosen = new NDArray('c', batchShape, accType, context);
      chosenStride = 1;
    }
  }

  NDArray* draws = nullptr;
  LongType drawStride = 0;
  if (!greedy && uniforms != nullptr) {
    drawStride = tokenSampleRowStride(uniforms);
    draws = uniforms;
    if (uniforms->dataType() != accType || drawStride < 0) {
      draws = new NDArray('c', batchShape, accType, context);
      draws->assign(uniforms);
      drawStride = 1;
    }
  }

  auto* stream = context->getCudaStream();
  const dim3 dims = getLaunchDims("token_sample");
  const size_t sharedBytes = TokenSampleShared<AccT>::bytes(dims.y);
  auto* tokenBuffer = static_cast<LongType*>(tokens->specialBuffer());
  auto* chosenBuffer = chosen != nullptr ? static_cast<AccT*>(chosen->specialBuffer()) : nullptr;
  NDArray::prepareSpecialUse({tokens, chosen}, {logits, draws});
  if (greedy) {
    tokenSampleGreedyKernel<T><<<rows.batch, dims.y, sharedBytes, *stream>>>(
        static_cast<const T*>(logits->specialBuffer()), tokenBuffer, tokenStride, chosenBuffer, chosenStride,
        rows.vocabSize, rows.rowStride, rows.elemStride, rows.rowOffset);
  } else {
    const AccT* drawBuffer = draws != nullptr ? static_cast<const AccT*>(draws->specialBuffer()) : nullptr;
    // Without uniforms or a positive seed the rows draw from the context's generator: its
    // device-resident copy is read in stream order and advanced by one step per row after them.
    const bool contextDraws = drawBuffer == nullptr && seed <= 0;
    const graph::RandomGenerator seeded = seed > 0 ? tokenSampleSeededGenerator(seed) : graph::RandomGenerator(1, 1);
    graph::RandomStateLease lease;
    if (contextDraws) lease = graph::randomStateAcquire(&rng, *stream);
    tokenSampleDrawKernel<T><<<rows.batch, dims.y, sharedBytes, *stream>>>(
        static_cast<const T*>(logits->specialBuffer()), tokenBuffer, tokenStride, chosenBuffer, chosenStride,
        drawBuffer, drawStride, seeded, contextDraws ? lease.device : nullptr, rows.vocabSize, rows.rowStride,
        rows.elemStride, rows.rowOffset, invTemp, topK, keepMass);
    // The advance releases a scratch lease, so nothing that throws sits between it and the acquire.
    if (contextDraws) graph::randomStateAdvance(&rng, lease, *stream, static_cast<uint64_t>(rows.batch));
    DebugHelper::checkErrorCode(stream, "tokenSampleDrawKernel failed");
  }
  NDArray::registerSpecialUse({tokens, chosen}, {logits, draws});
  DebugHelper::checkGlobalErrorCode("tokenSampleDraw failed");

  if (tokens != output) {
    output->assign(tokens);
    MmulHelper::deleteTemporary(tokens);
  }
  if (chosen != probabilities) {
    probabilities->assign(chosen);
    MmulHelper::deleteTemporary(chosen);
  }
  if (draws != nullptr && draws != uniforms) MmulHelper::deleteTemporary(draws);
}

void tokenSampleDraw(NDArray* logits, NDArray* output, NDArray* probabilities, NDArray* uniforms,
                     graph::RandomGenerator& rng, LongType seed, double temperature, int topK, double topP,
                     LaunchContext* context) {
  tokenSampleDrawCheck(logits, output, probabilities, uniforms);
  if (logits->lengthOf() == 0) return;
  BUILD_SINGLE_SELECTOR(logits->dataType(), tokenSampleDraw_,
                        (logits, output, probabilities, uniforms, rng, seed, temperature, topK, topP, context),
                        SD_FLOAT_TYPES);
}

void tokenSample(NDArray* logits, NDArray* output,
                     double temperature, int topK, double topP,
                     LongType seed, LaunchContext* context) {
    NDArray::prepareSpecialUse({output}, {logits});
    BUILD_SINGLE_SELECTOR(logits->dataType(), tokenSampleLauncher,
                          (logits, output, nullptr, temperature, topK, topP, seed, nullptr, context),
                          SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({output}, {logits});
}

// The mask rides into the greedy / sampling kernels themselves: no masked copy
// of the logits and no extra launch. rng is the op's generator or nullptr.
static void tokenSampleMaskedLaunch(NDArray* logits, NDArray* output, NDArray* mask,
                                    double temperature, int topK, double topP,
                                    LongType seed, graph::RandomGenerator* rng, LaunchContext* context) {
    NDArray::prepareSpecialUse({output}, {logits, mask});
    BUILD_SINGLE_SELECTOR(logits->dataType(), tokenSampleLauncher,
                          (logits, output, mask, temperature, topK, topP, seed, rng, context),
                          SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({output}, {logits, mask});
}

void tokenSampleMasked(NDArray* logits, NDArray* output, NDArray* mask,
                       double temperature, int topK, double topP,
                       LongType seed, LaunchContext* context) {
    tokenSampleMaskedLaunch(logits, output, mask, temperature, topK, topP, seed, nullptr, context);
}

void tokenSampleMasked(NDArray* logits, NDArray* output, NDArray* mask,
                       double temperature, int topK, double topP,
                       LongType seed, graph::RandomGenerator& rng, LaunchContext* context) {
    tokenSampleMaskedLaunch(logits, output, mask, temperature, topK, topP, seed, &rng, context);
}

// Fused copy + token mask (token_sample.h applyTokenSampleMask), ONE grid-stride
// launch. Out of place: one thread per element of the [batch, seqLen, vocab]
// index space writes target = source, except the cleared columns of the last
// sequence position, which get the sentinel (this replaces the filter ops'
// assign, so the mask costs no extra launch). In place: one thread per
// last-position element writes only the cleared columns.
template <typename T>
static SD_KERNEL void applyTokenSampleMaskKernel(const void* vsource, void* vtarget,
                                                 const int32_t* maskWords,
                                                 const LongType maskRowStride,
                                                 const LongType maskWordStride,
                                                 const LongType batch,
                                                 const LongType seqLen,
                                                 const LongType vocabSize,
                                                 const LongType sBatch, const LongType sSeq, const LongType sElem,
                                                 const LongType tBatch, const LongType tSeq, const LongType tElem,
                                                 const bool inPlace) {
    auto source = reinterpret_cast<const T*>(vsource);
    auto target = reinterpret_cast<T*>(vtarget);
    const T sentinel = static_cast<T>(-sd::DataTypeUtils::maskSentinelOrMax<T>());
    const LongType positions = inPlace ? 1 : seqLen;
    const LongType work = batch * positions * vocabSize;
    const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
    for (LongType linear = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; linear < work;
         linear += step) {
        const LongType v = linear % vocabSize;
        const LongType rowIndex = linear / vocabSize;
        const LongType b = rowIndex / positions;
        const LongType s = inPlace ? seqLen - 1 : rowIndex % positions;
        const bool allowed = s != seqLen - 1 ||
                             tokenSampleMaskAllows(maskWords, b * maskRowStride, maskWordStride, v);
        const LongType dst = b * tBatch + s * tSeq + v * tElem;
        if (inPlace) {
            if (!allowed) target[dst] = sentinel;
        } else {
            target[dst] = allowed ? source[b * sBatch + s * sSeq + v * sElem] : sentinel;
        }
    }
}

template <typename T>
static void applyTokenSampleMaskLauncher(NDArray* source, NDArray* target, NDArray* mask,
                                         LaunchContext* context) {
    const int rank = source->rankOf();
    const bool inPlace = source == target;
    const LongType batch = rank == 1 ? 1 : source->sizeAt(0);
    const LongType seqLen = rank == 3 ? source->sizeAt(1) : 1;
    const LongType vocabSize = source->sizeAt(rank - 1);
    if (batch <= 0 || seqLen <= 0 || vocabSize <= 0) return;  // zero work: nothing to launch.

    TokenSampleMaskLayout layout;
    const char* error = "";
    if (!resolveTokenSampleMask(mask, batch, vocabSize, layout, &error)) THROW_EXCEPTION(error);

    const LongType* ss = source->stridesOf();
    const LongType* ts = target->stridesOf();
    const LongType work = batch * (inPlace ? 1 : seqLen) * vocabSize;

    auto stream = context->getCudaStream();
    // The token_sample grid-stride geometry suppressStopTokensKernel uses.
    dim3 launchDims = getLaunchDims("token_sample");
    const int threads = static_cast<int>(launchDims.y);
    const LongType maxBlocks = static_cast<LongType>(launchDims.x);
    if (threads <= 0 || maxBlocks <= 0) {
        THROW_EXCEPTION("applyTokenSampleMask: invalid token_sample launch dimensions");
    }
    const int blocks = static_cast<int>(std::min(maxBlocks, (work + threads - 1) / threads));
    applyTokenSampleMaskKernel<T><<<blocks, threads, 0, *stream>>>(
        source->specialBuffer(), target->specialBuffer(),
        reinterpret_cast<const int32_t*>(mask->specialBuffer()), layout.rowStride, layout.wordStride,
        batch, seqLen, vocabSize,
        rank == 1 ? 0 : ss[0], rank == 3 ? ss[1] : 0, ss[rank - 1],
        rank == 1 ? 0 : ts[0], rank == 3 ? ts[1] : 0, ts[rank - 1],
        inPlace);
    DebugHelper::checkGlobalErrorCode("applyTokenSampleMask failed");
}

void applyTokenSampleMask(NDArray* source, NDArray* target, NDArray* mask, LaunchContext* context) {
    if (mask == nullptr) {
        if (source != target) target->assign(source);
        return;
    }
    const int rank = source->rankOf();
    if (rank < 1 || rank > 3) THROW_EXCEPTION("applyTokenSampleMask: logits must be rank 1, 2 or 3");
    if (source != target) {
        bool sameShape = target->rankOf() == rank && target->dataType() == source->dataType();
        for (int d = 0; sameShape && d < rank; d++) sameShape = target->sizeAt(d) == source->sizeAt(d);
        if (!sameShape) {
            THROW_EXCEPTION("applyTokenSampleMask: source and target must have the same shape and dtype");
        }
        NDArray::prepareSpecialUse({target}, {source, mask});
    } else {
        // In place only cleared columns are written; the rest must stay current.
        NDArray::prepareSpecialUse({target}, {target, mask});
    }
    BUILD_SINGLE_SELECTOR(source->dataType(), applyTokenSampleMaskLauncher, (source, target, mask, context),
                          SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({target}, {source, mask});
}

void tokenSampleWithPenalties(NDArray* logits, NDArray* output,
                                   NDArray* inputIds,
                                   double temperature, int topK,
                                   double topP, double minP,
                                   double repPenalty, double freqPenalty,
                                   double presPenalty,
                                   double typicalP,
                                   double xtcProbability, double xtcThreshold,
                                   LongType seed, LaunchContext* context) {
    // Sampling pipeline order (see token_sample.h for canonical documentation):
    // 1. Penalties (repetition / frequency / presence)
    // 2. Min-p filter
    // 3. Typical-p filter
    // 4. XTC filter
    // 5. Temperature + top-k + top-p + sample (tokenSample_)

    // Step 1: Apply penalties (in-place on device)
    if (inputIds != nullptr && (repPenalty != 1.0 || freqPenalty != 0.0 || presPenalty != 0.0)) {
        applyLogitPenalties(logits, inputIds, repPenalty, freqPenalty, presPenalty, context);
    }

    // Step 2: Apply min-p filtering (in-place on device)
    if (minP > 0.0) {
        applyMinPFilter(logits, minP, context);
    }

    // Step 3: Apply typical-p filtering (in-place on device)
    if (typicalP > 0.0 && typicalP < 1.0) {
        applyTypicalPFilter(logits, typicalP, context);
    }

    // Step 4: Apply XTC filter (in-place on device, stochastic)
    if (xtcProbability > 0.0) {
        applyXtcFilter(logits, xtcProbability, xtcThreshold, seed, context);
    }

    // Step 5: Standard sampling (temperature, topK, topP)
    tokenSample(logits, output, temperature, topK, topP, seed, context);
}

static bool shouldSuppressStopTokens(const TokenSampleConfig& config) {
    return config.minNewTokens > 0
        && config.generatedTokenOffset < config.minNewTokens
        && config.stopTokenIds != nullptr
        && config.stopTokenCount > 0;
}

// ONE launch for any stop-id count: the ids live in a device-resident table
// uploaded by PointersManager::replicatePointer -- a stream-ordered
// CudaMemoryPool allocation on the context stream (capture workspace plus
// pinned host staging under CUDA graph capture, the LaunchContext workspace when
// one is attached), copied on that same stream and released stream-ordered by
// ~PointersManager. No per-call cudaMalloc, no synchronization, no chunking.
//
// One thread per (row, stop id) pair, grid-stride over batch x stopCount.
// Ids outside [0, vocabSize) are skipped (the CPU loop's rule; the launcher
// already drops them, the kernel keeps the guard). Several ids that name the
// same column store the same sentinel, so duplicates are benign.
template <typename T>
static SD_KERNEL void suppressStopTokensKernel(void* vlogits,
                                               const int* stopIds,
                                               const LongType stopCount,
                                               const LongType batch,
                                               const LongType vocabSize,
                                               const LongType rowStride,
                                               const LongType elemStride,
                                               const LongType rowOffset) {
    auto logits = reinterpret_cast<T*>(vlogits);
    const LongType work = batch * stopCount;
    const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
    for (LongType linearIndex = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
         linearIndex < work; linearIndex += step) {
        const LongType b = linearIndex / stopCount;
        const int stopId = stopIds[linearIndex % stopCount];
        if (stopId < 0 || stopId >= vocabSize) continue;
        // -inf sentinel (maskSentinelOrMax = +inf for float/double, +max for half/bf16) to match the
        // generation subsystem's -infinity masking convention.
        logits[b * rowStride + rowOffset + static_cast<LongType>(stopId) * elemStride] =
            static_cast<T>(-sd::DataTypeUtils::maskSentinelOrMax<T>());
    }
}

template <typename T>
static void suppressStopTokensLauncher(NDArray* logits, const TokenSampleConfig& config,
                                       LaunchContext* context) {
    if (!shouldSuppressStopTokens(config)) return;

    const int rank = logits->rankOf();
    LongType batch = 1;
    LongType vocabSize;
    LongType seqLen = 1;
    if (rank == 1) {
        vocabSize = logits->sizeAt(0);
    } else if (rank == 2) {
        batch = logits->sizeAt(0);
        vocabSize = logits->sizeAt(1);
    } else {
        batch = logits->sizeAt(0);
        seqLen = logits->sizeAt(1);
        vocabSize = logits->sizeAt(2);
    }

    auto strides = logits->stridesOf();
    LongType rowStride = 0;
    LongType elemStride;
    LongType rowOffset = 0;
    if (rank == 1) {
        elemStride = strides[0];
    } else if (rank == 2) {
        rowStride = strides[0];
        elemStride = strides[1];
    } else {
        rowStride = strides[0];
        elemStride = strides[2];
        rowOffset = (seqLen - 1) * strides[1];
    }

    if (batch <= 0 || vocabSize <= 0) return;  // zero work: nothing to launch.

    // The ids the step masks: in [0, vocabSize), configured order (the Vulkan
    // activeStopIds selection). Nothing in range: zero work, no upload, no launch.
    std::vector<int> activeIds;
    activeIds.reserve(static_cast<size_t>(config.stopTokenCount));
    for (int i = 0; i < config.stopTokenCount; i++) {
        const int id = config.stopTokenIds[i];
        if (id >= 0 && static_cast<LongType>(id) < vocabSize) activeIds.push_back(id);
    }
    if (activeIds.empty()) return;

    auto stream = context->getCudaStream();
    dim3 launchDims = getLaunchDims("token_sample");
    const int threads = static_cast<int>(launchDims.y);
    const LongType maxBlocks = static_cast<LongType>(launchDims.x);
    if (threads <= 0 || maxBlocks <= 0) {
        THROW_EXCEPTION("suppressStopTokens: invalid token_sample launch dimensions");
    }

    const LongType stopCount = static_cast<LongType>(activeIds.size());
    PointersManager manager(context, "suppressStopTokens");
    auto deviceIds = reinterpret_cast<const int*>(
        manager.replicatePointer(activeIds.data(), activeIds.size() * sizeof(int)));

    const LongType work = batch * stopCount;
    const int blocks = static_cast<int>(std::min(maxBlocks, (work + threads - 1) / threads));
    suppressStopTokensKernel<T><<<blocks, threads, 0, *stream>>>(
        logits->specialBuffer(), deviceIds, stopCount, batch, vocabSize, rowStride, elemStride, rowOffset);
    DebugHelper::checkGlobalErrorCode("suppressStopTokens failed");
}

void suppressStopTokens(NDArray* logits, const TokenSampleConfig& config,
                        LaunchContext* context) {
    if (!shouldSuppressStopTokens(config)) return;
    NDArray::prepareSpecialUse({logits}, {logits});
    BUILD_SINGLE_SELECTOR(logits->dataType(), suppressStopTokensLauncher,
                          (logits, config, context), SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({logits}, {logits});
}

void tokenSamplePolicy(NDArray* logits, NDArray* output,
                       NDArray* inputIds,
                       const TokenSampleConfig& config,
                       TokenSampleResult* result,
                       LaunchContext* context,
                       const graph::GraphCompilationPolicy& /*compilationPolicy: source-built kernels*/) {
    // CUDA runs source-built kernels and ignores compilationPolicy (see token_sample.h's
    // tokenSamplePolicy doc); Vulkan's equivalent honours it for MLIR lowering decisions.
    // tokenSampleScalarStrategy lives in token_sample.h so every backend shares one definition.
    const int strategy = tokenSampleScalarStrategy(config);
    const bool scalar = config.batchMax == 1 && config.windowMax == 1
                        && config.activeBatch == 1 && config.activeWindow == 1;
    if (!scalar || (strategy != TOKEN_SAMPLE_GREEDY && strategy != TOKEN_SAMPLE_SAMPLE)) {
        THROW_EXCEPTION("tokenSamplePolicy: only scalar GREEDY/SAMPLE is implemented until "
                        "autoregressive_decode exposes the ADR 0106 B/W substrate");
    }

    if (result != nullptr) {
        result->selectedToken = -1;
        result->selectedBatch = 0;
        result->selectedWindow = 0;
        result->acceptedCount = 1;
        result->parentBeam = 0;
        result->score = 0.0;
    }

    suppressStopTokens(logits, config, context);

    if (strategy == TOKEN_SAMPLE_GREEDY) {
        tokenSample(logits, output, 0.0, 0, 0.0, config.seed, context);
    } else {
        const bool hasPenalties = inputIds != nullptr && tokenSamplePolicyReadsHistory(config);
        const bool hasExtendedSamplers = config.minP > 0.0
            || (config.typicalP > 0.0 && config.typicalP < 1.0)
            || config.xtcProbability > 0.0;
        if (hasPenalties || hasExtendedSamplers) {
            tokenSampleWithPenalties(logits, output, inputIds,
                                     config.temperature, config.topK, config.topP, config.minP,
                                     config.repPenalty, config.freqPenalty, config.presPenalty,
                                     config.typicalP, config.xtcProbability, config.xtcThreshold,
                                     config.seed, context);
        } else {
            tokenSample(logits, output, config.temperature, config.topK, config.topP,
                        config.seed, context);
        }
    }
}

// Normalized probabilities of the temperature / top-k / top-p pipeline, one block per row (see
// tokenSampleProbabilities in speculative_decoding.h). The thresholds are tokenSampleDrawKernel's (top-k keeps
// the topK-th largest positive weight, top-p the largest threshold above it still holding topP of the top-k
// mass); then every token writes weight / keptMass, 0 when masked or below the threshold. Greedy parameters
// write the one-hot of the greedy argmax (the shared candidate / tie rule of tokenSampleGreedyKernel).
template <typename T>
static SD_KERNEL __launch_bounds__(256, 2) void tokenSampleProbabilitiesKernel(
    const T* logits, float* probabilities, LongType probabilityRowStride, LongType vocabSize, LongType rowStride,
    LongType elemStride, LongType rowOffset, typename simdOps::AggregateType<T>::type invTemp, int topK,
    typename simdOps::AggregateType<T>::type topP, bool greedy) {
  using AccT = typename simdOps::AggregateType<T>::type;
  extern __shared__ unsigned char tokenSampleSharedMemory[];
  const TokenSampleShared<AccT> shared(tokenSampleSharedMemory);
  const LongType b = blockIdx.x;
  const AccT zero = static_cast<AccT>(0);
  float* out = probabilities + b * probabilityRowStride;

  if (greedy) {
    AccT localMax;
    LongType localIndex;
    bool unusedNan = false;
    argmaxScanRow<T, AccT>(logits + b * rowStride + rowOffset, vocabSize, elemStride, localMax, localIndex, false,
                           unusedNan);
    shared.first[threadIdx.x] = localMax;
    shared.index[threadIdx.x] = localIndex;
    tokenSampleFold([&](unsigned int into, unsigned int from) {
      if (greedyTakeOther(shared.first[into], shared.index[into], shared.first[from], shared.index[from], vocabSize)) {
        shared.first[into] = shared.first[from];
        shared.index[into] = shared.index[from];
      }
    });
    const LongType winner = shared.index[0];
    __syncthreads();
    for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) out[v] = v == winner ? 1.0f : 0.0f;
    return;
  }

  TokenSampleRow<T, AccT> row{logits + b * rowStride + rowOffset, vocabSize, elemStride, invTemp, zero};

  // The maximum starts at the lowest finite value, so a row of -inf weighs 0 throughout.
  AccT localMax = -DataTypeUtils::max<AccT>();
  for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
    const AccT scaled = tokenSampleScaled<AccT>(static_cast<AccT>(row.logits[v * elemStride]), invTemp);
    if (scaled > localMax) localMax = scaled;
  }
  shared.first[threadIdx.x] = localMax;
  tokenSampleFold([&](unsigned int into, unsigned int from) {
    if (shared.first[from] > shared.first[into]) shared.first[into] = shared.first[from];
  });
  row.rowMax = shared.first[0];
  __syncthreads();

  AccT threshold = zero;
  if (topK > 0 && topK < vocabSize) {
    threshold = tokenSampleThreshold<LongType>(row, zero, static_cast<LongType>(topK), shared);
  }
  if (topP > zero && topP < static_cast<AccT>(1)) {
    const AccT massK = tokenSampleKeep<AccT>(row, threshold, shared).measure;
    if (massK > zero) {
      threshold = tokenSampleThreshold<AccT>(row, threshold, reproducible::multiply<AccT>(topP, massK), shared);
    }
  }

  AccT mass = zero;
  for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
    const AccT w = row.weight(v);
    if (w > zero && w >= threshold) mass = reproducible::add<AccT>(mass, w);
  }
  shared.first[threadIdx.x] = mass;
  tokenSampleFold([&](unsigned int into, unsigned int from) {
    shared.first[into] = reproducible::add<AccT>(shared.first[into], shared.first[from]);
  });
  const AccT total = shared.first[0];
  __syncthreads();

  for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
    const AccT w = row.weight(v);
    out[v] = total > zero && w > zero && w >= threshold ? static_cast<float>(reproducible::divide<AccT>(w, total))
                                                         : 0.0f;
  }
}

// Multi-block split-vocab temperature softmax for large-vocab, small-batch rows (e.g. decode
// batch 1..5 with 50k-260k vocab) when top-k and top-p filters are inactive. Spreads every row
// across SMs via context->getReductionPointer() (no cudaMalloc, CUDA-graph safe) and evaluates
// exp() once per element instead of twice (Stage 2 writes unnormalized weights into out[v],
// Stage 3 normalizes in place).
template <typename T>
static SD_KERNEL __launch_bounds__(256, 2) void tokenSampleProbMaxSplitKernel(
    const T* __restrict__ logits, float* __restrict__ partialMax, LongType vocabSize, LongType rowStride,
    LongType elemStride, LongType rowOffset, float invTemp, LongType chunkLen) {
  extern __shared__ unsigned char tokenSampleSharedMemory[];
  const TokenSampleShared<float> shared(tokenSampleSharedMemory);
  const LongType chunk = blockIdx.x;
  const LongType b = blockIdx.y;
  const LongType begin = chunk * chunkLen;
  const LongType end = sd::math::sd_min<LongType>(vocabSize, begin + chunkLen);
  const T* rowLogits = logits + b * rowStride + rowOffset;

  float localMax = -DataTypeUtils::max<float>();
  for (LongType v = begin + static_cast<LongType>(threadIdx.x); v < end; v += static_cast<LongType>(blockDim.x)) {
    const float scaled = tokenSampleScaled<float>(static_cast<float>(rowLogits[v * elemStride]), invTemp);
    if (scaled > localMax) localMax = scaled;
  }
  shared.first[threadIdx.x] = localMax;
  tokenSampleFold([&](unsigned int into, unsigned int from) {
    if (shared.first[from] > shared.first[into]) shared.first[into] = shared.first[from];
  });
  if (threadIdx.x == 0) {
    partialMax[b * static_cast<LongType>(gridDim.x) + chunk] = shared.first[0];
  }
}

template <typename T>
static SD_KERNEL __launch_bounds__(256, 2) void tokenSampleProbExpSplitKernel(
    const T* __restrict__ logits, const float* __restrict__ partialMax, float* __restrict__ probabilities,
    float* __restrict__ partialSum, LongType probabilityRowStride, LongType vocabSize, LongType rowStride,
    LongType elemStride, LongType rowOffset, float invTemp, LongType chunkLen, LongType splits) {
  extern __shared__ unsigned char tokenSampleSharedMemory[];
  const TokenSampleShared<float> shared(tokenSampleSharedMemory);
  const LongType chunk = blockIdx.x;
  const LongType b = blockIdx.y;
  const float* rowPartialMax = partialMax + b * splits;

  float m = -DataTypeUtils::max<float>();
  for (LongType c = static_cast<LongType>(threadIdx.x); c < splits; c += static_cast<LongType>(blockDim.x)) {
    const float v = rowPartialMax[c];
    if (v > m) m = v;
  }
  shared.first[threadIdx.x] = m;
  tokenSampleFold([&](unsigned int into, unsigned int from) {
    if (shared.first[from] > shared.first[into]) shared.first[into] = shared.first[from];
  });
  const float rowMax = shared.first[0];
  __syncthreads();

  const LongType begin = chunk * chunkLen;
  const LongType end = sd::math::sd_min<LongType>(vocabSize, begin + chunkLen);
  const T* rowLogits = logits + b * rowStride + rowOffset;
  float* out = probabilities + b * probabilityRowStride;

  float mass = 0.0f;
  for (LongType v = begin + static_cast<LongType>(threadIdx.x); v < end; v += static_cast<LongType>(blockDim.x)) {
    const float raw = static_cast<float>(rowLogits[v * elemStride]);
    const float w = tokenSampleWeight<float>(tokenSampleScaled<float>(raw, invTemp), rowMax,
                                             tokenSampleIsSentinel<T>(raw));
    out[v] = w;
    if (w > 0.0f) mass = reproducible::add<float>(mass, w);
  }
  shared.first[threadIdx.x] = mass;
  tokenSampleFold([&](unsigned int into, unsigned int from) {
    shared.first[into] = reproducible::add<float>(shared.first[into], shared.first[from]);
  });
  if (threadIdx.x == 0) {
    partialSum[b * splits + chunk] = shared.first[0];
  }
}

static SD_KERNEL __launch_bounds__(256, 2) void tokenSampleProbNormSplitKernel(
    float* __restrict__ probabilities, const float* __restrict__ partialSum, LongType probabilityRowStride,
    LongType vocabSize, LongType chunkLen, LongType splits) {
  __shared__ float sharedTotal;
  const LongType chunk = blockIdx.x;
  const LongType b = blockIdx.y;
  if (threadIdx.x == 0) {
    const float* rowPartialSum = partialSum + b * splits;
    float total = 0.0f;
    for (LongType c = 0; c < splits; ++c) {
      total = reproducible::add<float>(total, rowPartialSum[c]);
    }
    sharedTotal = total;
  }
  __syncthreads();
  const float total = sharedTotal;
  const LongType begin = chunk * chunkLen;
  const LongType end = sd::math::sd_min<LongType>(vocabSize, begin + chunkLen);
  float* out = probabilities + b * probabilityRowStride;

  if (total > 0.0f) {
    for (LongType v = begin + static_cast<LongType>(threadIdx.x); v < end; v += static_cast<LongType>(blockDim.x)) {
      const float w = out[v];
      out[v] = w > 0.0f ? reproducible::divide<float>(w, total) : 0.0f;
    }
  } else {
    for (LongType v = begin + static_cast<LongType>(threadIdx.x); v < end; v += static_cast<LongType>(blockDim.x)) {
      out[v] = 0.0f;
    }
  }
}

template <typename T>
static void tokenSampleProbabilities_(NDArray* logits, NDArray* probabilities, double temperature, int topK,
                                      double topP, LaunchContext* context) {
  using AccT = typename simdOps::AggregateType<T>::type;
  const TokenSampleRows rows = tokenSampleRows(logits);
  const bool greedy = tokenSampleIsGreedy(temperature, topK, topP);
  const AccT invTemp = static_cast<AccT>(temperature > 0.0 ? 1.0 / temperature : 1.0);
  const AccT keepMass = static_cast<AccT>(topP);
  auto* stream = context->getCudaStream();
  const dim3 dims = getLaunchDims("token_sample");
  const size_t sharedBytes = TokenSampleShared<AccT>::bytes(dims.y);
  NDArray::prepareSpecialUse({probabilities}, {logits});

  bool dispatchedSplit = false;
  if constexpr (std::is_same<AccT, float>::value) {
    const bool pureTemp = !greedy && (topK <= 0 || topK >= rows.vocabSize) && (topP <= 0.0 || topP >= 1.0);
    void* staging = context->getReductionPointer();
    if (pureTemp && staging != nullptr && rows.vocabSize >= 4096 && rows.batch > 0 && rows.batch <= 65535 &&
        dims.x > 1 && tokenSampleBlockIsValid(static_cast<LongType>(dims.y))) {
      const LongType threads = static_cast<LongType>(dims.y);
      const LongType minColumnsPerBlock = threads * kGreedySplitMinColumnsPerThread;
      const LongType byWork = rows.vocabSize / minColumnsPerBlock;
      const LongType byGrid = static_cast<LongType>(dims.x) / rows.batch;
      const LongType partialBytes = static_cast<LongType>(2 * sizeof(float));
      const LongType byStaging = kGreedySplitStagingBytes / (partialBytes * rows.batch);
      const LongType maxSplits = sd::math::sd_min<LongType>(static_cast<LongType>(64), threads);
      LongType splits = sd::math::sd_min<LongType>(
          maxSplits, sd::math::sd_min<LongType>(byWork, sd::math::sd_min<LongType>(byGrid, byStaging)));
      if (splits >= 2) {
        const LongType rawChunkLen = (rows.vocabSize + splits - 1) / splits;
        const LongType chunkLen = (rawChunkLen + 7) & ~static_cast<LongType>(7);
        splits = (rows.vocabSize + chunkLen - 1) / chunkLen;
        if (splits >= 2) {
          auto* partialMax = reinterpret_cast<float*>(staging);
          auto* partialSum = partialMax + rows.batch * splits;
          const dim3 splitGrid(static_cast<unsigned int>(splits), static_cast<unsigned int>(rows.batch), 1);
          const auto* logitsPtr = static_cast<const T*>(logits->specialBuffer());
          auto* probsPtr = static_cast<float*>(probabilities->specialBuffer());
          tokenSampleProbMaxSplitKernel<T><<<splitGrid, dims.y, sharedBytes, *stream>>>(
              logitsPtr, partialMax, rows.vocabSize, rows.rowStride, rows.elemStride, rows.rowOffset, invTemp,
              chunkLen);
          tokenSampleProbExpSplitKernel<T><<<splitGrid, dims.y, sharedBytes, *stream>>>(
              logitsPtr, partialMax, probsPtr, partialSum, rows.vocabSize, rows.vocabSize, rows.rowStride,
              rows.elemStride, rows.rowOffset, invTemp, chunkLen, splits);
          tokenSampleProbNormSplitKernel<<<splitGrid, dims.y, 0, *stream>>>(
              probsPtr, partialSum, rows.vocabSize, rows.vocabSize, chunkLen, splits);
          dispatchedSplit = true;
        }
      }
    }
  }

  if (!dispatchedSplit) {
    tokenSampleProbabilitiesKernel<T><<<rows.batch, dims.y, sharedBytes, *stream>>>(
        static_cast<const T*>(logits->specialBuffer()), static_cast<float*>(probabilities->specialBuffer()),
        rows.vocabSize, rows.vocabSize, rows.rowStride, rows.elemStride, rows.rowOffset, invTemp, topK, keepMass,
        greedy);
  }
  DebugHelper::checkErrorCode(stream, "tokenSampleProbabilitiesKernel failed");
  NDArray::registerSpecialUse({probabilities}, {logits});
  DebugHelper::checkGlobalErrorCode("tokenSampleProbabilities failed");
}

void tokenSampleProbabilities(NDArray* logits, NDArray* probabilities, double temperature, int topK, double topP,
                              LaunchContext* context) {
  if (logits == nullptr || probabilities == nullptr || !DataTypeUtils::isR(logits->dataType()) ||
      logits->rankOf() < 1 || logits->rankOf() > 3) {
    THROW_EXCEPTION("tokenSampleProbabilities: logits must be floating of rank 1 to 3");
  }
  const TokenSampleRows rows = tokenSampleRows(logits);
  if (probabilities->dataType() != DataType::FLOAT32 || probabilities->ordering() != 'c' ||
      probabilities->lengthOf() != rows.batch * rows.vocabSize) {
    THROW_EXCEPTION("tokenSampleProbabilities: probabilities must be C-ordered FLOAT32 with rows * vocab elements "
                    "matching the logits rows");
  }
  if (logits->lengthOf() == 0) return;
  BUILD_SINGLE_SELECTOR(logits->dataType(), tokenSampleProbabilities_,
                        (logits, probabilities, temperature, topK, topP, context), SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
