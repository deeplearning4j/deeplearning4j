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

#include <ops/declarable/helpers/sampling_penalties.h>
#include <ops/declarable/helpers/token_sample_semantics.h>
#include <graph/RandomGeneratorDeviceState.h>
#include <array/NDArray.h>
#include <array/DataTypeUtils.h>
#include <math/templatemath.h>
#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <string>

#include "execution/cuda/LaunchDims.h"

namespace sd {
namespace ops {
namespace helpers {

// Accumulator type: double when T=double for precision, float otherwise.
// Token-count reductions stay int (sdata is reinterpreted as int* — fits).
template <typename T>
struct AccType { using type = float; };
template <>
struct AccType<double> { using type = double; };

// "token_sample" launch geometry, validated: the block reductions in this file
// halve blockDim.x, so a non-power-of-two (or > 256) block from an override
// would silently drop partials.
static dim3 tokenSampleLaunchDims(const char* kernelName) {
    dim3 launchDims = getLaunchDims("token_sample");
    if (!tokenSampleBlockIsValid(static_cast<LongType>(launchDims.y))) {
        std::string msg = std::string(kernelName) + ": token_sample block size " +
                          std::to_string(launchDims.y) + " must be a power of two in [1, 256]";
        THROW_EXCEPTION(msg.c_str());
    }
    return launchDims;
}

// History token id at `offset`, widened from the ids buffer's own integer type
// (the op accepts INT32 and INT64 ids).
static SD_DEVICE inline LongType penaltyTokenAt(const void* ids, const bool idsAreInt64, const LongType offset) {
    return idsAreInt64 ? reinterpret_cast<const LongType*>(ids)[offset]
                       : static_cast<LongType>(reinterpret_cast<const int*>(ids)[offset]);
}

// ────────────────────────────────────────────────────────────────────────────
// Repetition / frequency / presence penalty kernel
//
// Exact per-row counts for ANY number of distinct history tokens — the same
// semantics as CPU (unordered_map per row) and Vulkan lowerPenalties (column-
// ownership histogram). The previous 4096-slot shared hash dropped every
// distinct token past its capacity without an error.
//
// Same ownership design as Vulkan: one block per row, and column c is OWNED by
// thread (c mod blockDim.x). Only the owner reads or writes counts[row, c] and
// logits[row, c]. Every thread walks the whole history in order (all threads
// load the same id, a broadcast) and acts only on the ids it owns:
//   pass 1: counts[tok] = 0
//   pass 2: counts[tok] += 1
//   pass 3: the first occurrence that still holds a count applies the penalty
//           once with the full count and clears it, so duplicates skip.
// A column has a single owner that runs the passes in program order, so there
// are no atomics, no barriers, and the result does not depend on the launch
// geometry. Unlike Vulkan's dense zero/apply over all vocab columns, the passes
// touch only history columns: O(seqLen) per thread instead of O(vocab/block),
// so a decode step never streams the whole vocab through the counts scratch.
// `counts` is a [rows, vocab] int scratch whose initial contents are irrelevant.
// ────────────────────────────────────────────────────────────────────────────

template <typename T>
static SD_KERNEL __launch_bounds__(256, 2) void applyPenaltiesKernel(void* vLogits,
                                            const LongType logitsRowStride,
                                            const LongType logitsElemStride,
                                            const LongType logitsRowOffset,
                                            const void* vInputIds,
                                            const bool idsAreInt64,
                                            const LongType idsRowStride,
                                            const LongType idsElemStride,
                                            const LongType seqLen,
                                            const LongType vocabSize,
                                            int* counts,
                                            const typename AccType<T>::type repPenalty,
                                            const typename AccType<T>::type freqPenalty,
                                            const typename AccType<T>::type presPenalty) {
    using AccT = typename AccType<T>::type;
    auto logits = reinterpret_cast<T*>(vLogits);
    const LongType b = blockIdx.x;
    const LongType owner = threadIdx.x;
    const LongType owners = blockDim.x;
    const LongType idsBase = b * idsRowStride;
    // logitsRowOffset selects the last sequence position for rank-3 logits.
    const LongType logitsBase = b * logitsRowStride + logitsRowOffset;
    int* rowCounts = counts + b * vocabSize;

    for (LongType s = 0; s < seqLen; s++) {
        const LongType tok = penaltyTokenAt(vInputIds, idsAreInt64, idsBase + s * idsElemStride);
        if (tok >= 0 && tok < vocabSize && tok % owners == owner) rowCounts[tok] = 0;
    }
    for (LongType s = 0; s < seqLen; s++) {
        const LongType tok = penaltyTokenAt(vInputIds, idsAreInt64, idsBase + s * idsElemStride);
        if (tok >= 0 && tok < vocabSize && tok % owners == owner) rowCounts[tok] += 1;
    }
    for (LongType s = 0; s < seqLen; s++) {
        const LongType tok = penaltyTokenAt(vInputIds, idsAreInt64, idsBase + s * idsElemStride);
        if (tok < 0 || tok >= vocabSize || tok % owners != owner) continue;
        const int count = rowCounts[tok];
        if (count == 0) continue;
        rowCounts[tok] = 0;
        const LongType offset = logitsBase + tok * logitsElemStride;
        // A masked column (stop-suppressed or filtered: tokenSampleIsMasked) is
        // left untouched so it stays masked; a rewarding penalty (rep < 1,
        // freq/pres < 0) would otherwise lift a half/bf16 sentinel off the mask.
        if (tokenSampleIsMasked<T>(static_cast<AccT>(logits[offset]))) continue;
        // Shared penalty formula (token_sample_semantics.h) — identical to
        // CPU and Vulkan for the same inputs: saturating AccT steps (double for
        // T=double, float otherwise), then a store clamped to T's finite
        // unmasked range (tokenSampleStorePenalized), so a finite unmasked
        // logit never becomes +-inf, NaN or the sentinel.
        logits[offset] = tokenSampleStorePenalized<T>(tokenSamplePenalize(static_cast<AccT>(logits[offset]), count,
                                                                          repPenalty, freqPenalty, presPenalty));
    }
}

template <typename T>
static void applyPenaltiesLauncher(NDArray* logits, NDArray* inputIds,
                                    double repPenalty, double freqPenalty,
                                    double presPenalty, LaunchContext* context) {
    auto stream = context->getCudaStream();
    auto logitsRank = logits->rankOf();
    auto idsRank = inputIds->rankOf();

    LongType batch = 1;
    LongType vocabSize;
    LongType seqLen;
    LongType logitsSeqLen = 1;

    if (logitsRank == 1) {
        vocabSize = logits->sizeAt(0);
    } else if (logitsRank == 2) {
        batch = logits->sizeAt(0);
        vocabSize = logits->sizeAt(1);
    } else {
        // Rank 3: [batch, seqLen, vocabSize] — typical plan output shape
        batch = logits->sizeAt(0);
        logitsSeqLen = logits->sizeAt(1);
        vocabSize = logits->sizeAt(2);
    }

    if (idsRank == 0) {
        seqLen = 1;
    } else if (idsRank == 1) {
        seqLen = inputIds->sizeAt(0);
    } else {
        seqLen = inputIds->sizeAt(1);
    }

    auto logitsStrides = logits->stridesOf();
    LongType logitsRowStride, logitsElemStride, logitsRowOffset;
    if (logitsRank == 1) {
        logitsRowStride = 0;
        logitsElemStride = logitsStrides[0];
        logitsRowOffset = 0;
    } else if (logitsRank == 2) {
        logitsRowStride = logitsStrides[0];
        logitsElemStride = logitsStrides[1];
        logitsRowOffset = 0;
    } else {
        // Rank 3: [batch, seqLen, vocabSize]. Row stride is batch stride,
        // element stride is vocab stride (strides[2]).
        // Offset to last sequence position so penalties apply to the last-position logits.
        logitsRowStride = logitsStrides[0];
        logitsElemStride = logitsStrides[2];
        logitsRowOffset = (logitsSeqLen - 1) * logitsStrides[1];
    }

    auto idsStrides = inputIds->stridesOf();
    LongType idsRowStride = 0;
    LongType idsElemStride = 0;
    if (idsRank == 1) {
        idsElemStride = idsStrides[0];
    } else if (idsRank == 2) {
        // A single history row [1, L] is shared by every logits row.
        idsRowStride = inputIds->sizeAt(0) == 1 ? 0 : idsStrides[0];
        idsElemStride = idsStrides[1];
    }

    if (batch <= 0 || vocabSize <= 0 || seqLen <= 0) return;

    const DataType idsType = inputIds->dataType();
    if (idsType != INT64 && idsType != INT32) {
        THROW_EXCEPTION("applyLogitPenalties: inputIds must be INT32 or INT64");
    }

    dim3 launchDims = tokenSampleLaunchDims("applyPenaltiesKernel");

    // [rows, vocab] count scratch: one stream-ordered pool allocation per call
    // (the capture workspace while a CUDA graph is recording), released by
    // ~PointersManager without a host sync. allocateDevMem declares the request
    // during the DSP warmup (tl_dspWarmupScratchBytes), and the capture sizing in
    // NativeDynamicShapePlan_cudagraph.cu reserves it up front, so the recording
    // call always finds these bytes in the capture workspace.
    PointersManager manager(context, "applyLogitPenalties");
    auto counts = reinterpret_cast<int*>(
        manager.allocateDevMem(static_cast<size_t>(batch) * static_cast<size_t>(vocabSize) * sizeof(int)));

    applyPenaltiesKernel<T><<<batch, launchDims.y, 0, *stream>>>(
        logits->specialBuffer(),
        logitsRowStride, logitsElemStride, logitsRowOffset,
        inputIds->specialBuffer(), idsType == INT64,
        idsRowStride, idsElemStride,
        seqLen, vocabSize,
        counts,
        static_cast<typename AccType<T>::type>(repPenalty),
        static_cast<typename AccType<T>::type>(freqPenalty),
        static_cast<typename AccType<T>::type>(presPenalty));
    DebugHelper::checkGlobalErrorCode("applyPenaltiesKernel failed");
}

void applyLogitPenalties(NDArray* logits, NDArray* inputIds,
                              double repPenalty, double freqPenalty,
                              double presPenalty, LaunchContext* context) {
    if (repPenalty == 1.0 && freqPenalty == 0.0 && presPenalty == 0.0) return;

    NDArray::prepareSpecialUse({logits}, {logits, inputIds});
    BUILD_SINGLE_SELECTOR(logits->dataType(), applyPenaltiesLauncher,
                          (logits, inputIds, repPenalty, freqPenalty, presPenalty, context),
                          SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({logits}, {logits, inputIds});
}


// ────────────────────────────────────────────────────────────────────────────
// Min-P filtering kernel
//
// Two-pass approach:
//   Pass 1: Find max logit and compute log-sum-exp (for softmax normalization)
//   Pass 2: Set logits to -inf where softmax(logit) < minP * max_prob
// ────────────────────────────────────────────────────────────────────────────

template <typename T>
static SD_KERNEL __launch_bounds__(256, 2) void minPFilterKernel(void* vLogits,
                                        const LongType vocabSize,
                                        const LongType rowStride,
                                        const LongType elemStride,
                                        const typename AccType<T>::type logMinP) {
    using AccT = typename AccType<T>::type;

    extern __shared__ char sharedMem[];
    AccT* sdata = reinterpret_cast<AccT*>(sharedMem);

    auto logits = reinterpret_cast<T*>(vLogits);
    LongType b = blockIdx.x;
    LongType base = b * rowStride;

    // Pass 1: find max logit (parallel reduction)
    AccT localMax = -sd::DataTypeUtils::max<AccT>();
    for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
        AccT val = static_cast<AccT>(logits[base + v * elemStride]);
        if (val > localMax) localMax = val;
    }
    sdata[threadIdx.x] = localMax;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            sdata[threadIdx.x] = sd::math::sd_max<AccT>(sdata[threadIdx.x], sdata[threadIdx.x + stride]);
        __syncthreads();
    }
    AccT rowMax = sdata[0];
    __syncthreads();

    // Pass 2 (log-space, exact on every backend — token_sample_semantics.h):
    // keep iff (logit - rowMax) >= log(minP). No exp()/sum needed: maxProb =
    // 1/sumExp makes the exp-space threshold minP*maxProb*sumExp collapse to
    // minP itself, so the log-space form skips the sum-of-exp pass entirely.
    for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
        LongType offset = base + v * elemStride;
        AccT val = static_cast<AccT>(logits[offset]);
        if (!tokenSampleMinPKeeps(val, rowMax, logMinP)) {
            logits[offset] = static_cast<T>(-sd::DataTypeUtils::maskSentinelOrMax<T>());
        }
    }
}

template <typename T>
static void minPFilterLauncher(NDArray* logits, double minP, LaunchContext* context) {
    auto stream = context->getCudaStream();
    auto rank = logits->rankOf();

    LongType batch = 1;
    LongType vocabSize;
    LongType logitsSeqLen = 1;

    if (rank == 1) {
        vocabSize = logits->sizeAt(0);
    } else if (rank == 2) {
        batch = logits->sizeAt(0);
        vocabSize = logits->sizeAt(1);
    } else {
        // Rank 3: [batch, seqLen, vocabSize]
        batch = logits->sizeAt(0);
        logitsSeqLen = logits->sizeAt(1);
        vocabSize = logits->sizeAt(2);
    }

    auto strides = logits->stridesOf();
    LongType rowStride, elemStride;
    if (rank == 1) {
        rowStride = 0;
        elemStride = strides[0];
    } else if (rank == 2) {
        rowStride = strides[0];
        elemStride = strides[1];
    } else {
        // Rank 3: batch stride for row, vocab stride for element.
        // Offset the buffer pointer to the last sequence position so
        // the kernel operates on the correct logits row.
        rowStride = strides[0];
        elemStride = strides[2];
    }

    // For rank 3, offset the buffer to the last sequence position
    void* bufferPtr = logits->specialBuffer();
    if (rank >= 3 && logitsSeqLen > 1) {
        bufferPtr = static_cast<char*>(bufferPtr) +
                    (logitsSeqLen - 1) * strides[1] * logits->sizeOfT();
    }

    dim3 launchDims = tokenSampleLaunchDims("minPFilterKernel");
    size_t sharedSize = launchDims.y * sizeof(typename AccType<T>::type);

    const typename AccType<T>::type logMinP = tokenSampleMinPLogThreshold<typename AccType<T>::type>(minP);
    minPFilterKernel<T><<<batch, launchDims.y, sharedSize, *stream>>>(
        bufferPtr,
        vocabSize, rowStride, elemStride,
        logMinP);
    DebugHelper::checkGlobalErrorCode("minPFilterKernel failed");
}

void applyMinPFilter(NDArray* logits, double minP, LaunchContext* context) {
    if (minP <= 0.0) return;

    NDArray::prepareSpecialUse({logits}, {logits});
    BUILD_SINGLE_SELECTOR(logits->dataType(), minPFilterLauncher,
                          (logits, minP, context),
                          SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({logits}, {logits});
}

// ────────────────────────────────────────────────────────────────────────────
// Typical-p (entropy-deviation) filtering kernel
//
// Meister et al. 2023 "Locally Typical Sampling":
//   H = -sum_i p_i log(p_i)
//   deviation_i = |(-log p_i) - H|
// Sort by deviation ascending; accumulate probability until >= typicalP;
// mask remaining tokens.
//
// CUDA implementation: No full sort — use binary search on the deviation
// threshold τ such that sum_{deviation_i <= τ} p_i >= typicalP.
// This mirrors the existing top-p binary-search style and avoids scratch
// allocations, keeping the kernel capture-safe.
//
// Binary search invariant: for threshold τ in [0, logV] (deviation range),
//   kept(τ) = sum_i {p_i : |(-log p_i) - H| <= τ}
// We want the smallest τ such that kept(τ) >= typicalP.
// 48 iterations of bisection on [0, log(vocabSize)+2] gives ~1e-14 resolution.
// ────────────────────────────────────────────────────────────────────────────

template <typename T>
static SD_KERNEL __launch_bounds__(256, 2) void typicalPFilterKernel(void* vLogits,
                                           const LongType vocabSize,
                                           const LongType rowStride,
                                           const LongType elemStride,
                                           const LongType rowOffset,
                                           const typename AccType<T>::type typicalP) {
    using AccT = typename AccType<T>::type;

    extern __shared__ char sharedMem[];
    AccT* sdata = reinterpret_cast<AccT*>(sharedMem);

    auto logits = reinterpret_cast<T*>(vLogits);
    LongType b = blockIdx.x;
    LongType base = b * rowStride + rowOffset;

    AccT typicalPAcc = static_cast<AccT>(typicalP);

    // Phase 1a: row max (numerical stability)
    AccT localMax = -sd::DataTypeUtils::max<AccT>();
    for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
        AccT val = static_cast<AccT>(logits[base + v * elemStride]);
        if (val > localMax) localMax = val;
    }
    sdata[threadIdx.x] = localMax;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            sdata[threadIdx.x] = sd::math::sd_max<AccT>(sdata[threadIdx.x], sdata[threadIdx.x + stride]);
        __syncthreads();
    }
    AccT rowMax = sdata[0];
    __syncthreads();

    // A masked column (tokenSampleIsMasked) weighs EXACTLY 0 -- not sd_exp's
    // clamped exp(-88) -- so it adds nothing to sumExp, the entropy or the kept
    // mass, and its p == 0 deviation (max<AccT>) always masks it again in phase 4.
    // An all-masked row has sumExp == 0 but never divides by it.
    auto weightAt = [&](LongType v) {
        const AccT val = static_cast<AccT>(logits[base + v * elemStride]);
        return tokenSampleIsMasked<T>(val) ? static_cast<AccT>(0.0)
                                           : sd::math::sd_exp<AccT, AccT>(val - rowMax);
    };

    // Phase 1b: sum-exp for softmax denominator
    AccT localSum = static_cast<AccT>(0.0);
    for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
        localSum += weightAt(v);
    }
    sdata[threadIdx.x] = localSum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            sdata[threadIdx.x] += sdata[threadIdx.x + stride];
        __syncthreads();
    }
    AccT sumExp = sdata[0];
    __syncthreads();

    auto probAt = [&](LongType v) {
        const AccT val = static_cast<AccT>(logits[base + v * elemStride]);
        return tokenSampleIsMasked<T>(val) ? static_cast<AccT>(0.0)
                                           : sd::math::sd_exp<AccT, AccT>(val - rowMax) / sumExp;
    };

    // Phase 2: compute entropy H = -sum p_i log(p_i)
    AccT localH = static_cast<AccT>(0.0);
    for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
        AccT p = probAt(v);
        if (p > static_cast<AccT>(0.0)) localH -= p * sd::math::sd_log<AccT, AccT>(p);
    }
    sdata[threadIdx.x] = localH;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            sdata[threadIdx.x] += sdata[threadIdx.x + stride];
        __syncthreads();
    }
    AccT entropy = sdata[0];
    __syncthreads();

    // Phase 3: binary search on deviation threshold τ
    // kept(τ) = sum_i { p_i : |(-log p_i) - H| <= τ }
    // We want the smallest τ such that kept(τ) >= typicalP.
    // Deviation range: [0, log(vocabSize) + 2] (generous upper bound).
    AccT lo = static_cast<AccT>(0.0);
    AccT hi = sd::math::sd_log<AccT, AccT>(static_cast<AccT>(vocabSize)) + static_cast<AccT>(2.0);
    AccT deviationThr = hi;

    for (int iter = 0; iter < 48; iter++) {
        AccT mid = (lo + hi) * static_cast<AccT>(0.5);
        AccT localKept = static_cast<AccT>(0.0);
        for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
            AccT p = probAt(v);
            AccT negLogP = (p > static_cast<AccT>(0.0)) ? -sd::math::sd_log<AccT, AccT>(p) : sd::DataTypeUtils::max<AccT>();
            AccT dev = sd::math::sd_abs<AccT, AccT>(negLogP - entropy);
            if (dev <= mid) localKept += p;
        }
        sdata[threadIdx.x] = localKept;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride)
                sdata[threadIdx.x] += sdata[threadIdx.x + stride];
            __syncthreads();
        }
        AccT kept = sdata[0];
        __syncthreads();

        if (kept >= typicalPAcc) {
            deviationThr = mid;
            hi = mid;
        } else {
            lo = mid;
        }
    }

    // Phase 4: mask tokens whose deviation > deviationThr (+ tie epsilon).
    // The 1e-6 epsilon keeps whole numeric tie classes together: tokens with
    // identical probability differ in deviation only by float noise, and the CPU
    // path (sort-based, same epsilon) must agree with this kernel on which
    // deviation class survives the cutoff.
    for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
        AccT p = probAt(v);
        AccT negLogP = (p > static_cast<AccT>(0.0)) ? -sd::math::sd_log<AccT, AccT>(p) : sd::DataTypeUtils::max<AccT>();
        AccT dev = sd::math::sd_abs<AccT, AccT>(negLogP - entropy);
        if (dev > deviationThr + static_cast<AccT>(1e-6)) {
            logits[base + v * elemStride] = static_cast<T>(-sd::DataTypeUtils::maskSentinelOrMax<T>());
        }
    }
}

template <typename T>
static void typicalPFilterLauncher(NDArray* logits, double typicalP, LaunchContext* context) {
    auto stream = context->getCudaStream();
    auto rank = logits->rankOf();

    LongType batch = 1;
    LongType vocabSize;
    LongType logitsSeqLen = 1;

    if (rank == 1) {
        vocabSize = logits->sizeAt(0);
    } else if (rank == 2) {
        batch = logits->sizeAt(0);
        vocabSize = logits->sizeAt(1);
    } else {
        batch = logits->sizeAt(0);
        logitsSeqLen = logits->sizeAt(1);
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
        rowOffset = (logitsSeqLen - 1) * strides[1];
    }

    dim3 launchDims = tokenSampleLaunchDims("typicalPFilterKernel");
    size_t sharedSize = launchDims.y * sizeof(typename AccType<T>::type);

    typicalPFilterKernel<T><<<batch, launchDims.y, sharedSize, *stream>>>(
        logits->specialBuffer(),
        vocabSize, rowStride, elemStride, rowOffset,
        static_cast<typename AccType<T>::type>(typicalP));
    DebugHelper::checkGlobalErrorCode("typicalPFilterKernel failed");
}

void applyTypicalPFilter(NDArray* logits, double typicalP, LaunchContext* context) {
    if (typicalP >= 1.0 || typicalP <= 0.0) return;

    NDArray::prepareSpecialUse({logits}, {logits});
    BUILD_SINGLE_SELECTOR(logits->dataType(), typicalPFilterLauncher,
                          (logits, typicalP, context),
                          SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({logits}, {logits});
}

// ────────────────────────────────────────────────────────────────────────────
// XTC (Exclude Top Choices) filtering kernel
//
// With probability xtcProbability: among tokens with p_i >= xtcThreshold,
// if there are >= 2 such tokens, mask all EXCEPT the lowest-probability one.
//
// CUDA: one block per batch element.
//   - Thread 0 makes the apply/skip decision via the shared uniform draw.
//   - All threads cooperate to find count and the (probability, index)
//     argmin above threshold; ties keep the LOWEST index.
//   - All threads write the mask for their columns.
// ────────────────────────────────────────────────────────────────────────────

template <typename T>
static SD_KERNEL __launch_bounds__(256, 2) void xtcFilterKernel(void* vLogits,
                                        const LongType vocabSize,
                                        const LongType rowStride,
                                        const LongType elemStride,
                                        const LongType rowOffset,
                                        const typename AccType<T>::type xtcProbability,
                                        const typename AccType<T>::type xtcThreshold,
                                        const LongType rootSeed,
                                        const graph::RandomGenerator* contextRng) {
    using AccT = typename AccType<T>::type;

    extern __shared__ char sharedMem[];
    AccT* sdata = reinterpret_cast<AccT*>(sharedMem);
    int*  sidata = reinterpret_cast<int*>(sharedMem);  // phase-exclusive alias (int count phase)

    auto logits = reinterpret_cast<T*>(vLogits);
    LongType b = blockIdx.x;
    LongType base = b * rowStride + rowOffset;

    AccT xtcThr = static_cast<AccT>(xtcThreshold);

    // Thread 0: the shared gate draw, bit-identical to CPU and Vulkan for the
    // same rootSeed/row (token_sample_semantics.h). With the context's
    // generator (contextRng, its device-resident state) the root is read here,
    // in stream order, so a replayed launch reads the state its predecessor
    // advanced.
    __shared__ bool doApply;
    __shared__ AccT sumExpShared;
    __shared__ AccT rowMaxShared;
    if (threadIdx.x == 0) {
        const LongType root = contextRng != nullptr ? tokenSampleContextRoot(*contextRng) : rootSeed;
        float u = tokenSampleUniform(root, b, kTokenSampleDrawXtcGate);
        doApply = tokenSampleXtcFires(static_cast<AccT>(u), xtcProbability);
    }
    __syncthreads();
    if (!doApply) return;

    // Phase 1a: row max
    AccT localMax = -sd::DataTypeUtils::max<AccT>();
    for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
        AccT val = static_cast<AccT>(logits[base + v * elemStride]);
        if (val > localMax) localMax = val;
    }
    sdata[threadIdx.x] = localMax;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            sdata[threadIdx.x] = sd::math::sd_max<AccT>(sdata[threadIdx.x], sdata[threadIdx.x + stride]);
        __syncthreads();
    }
    if (threadIdx.x == 0) rowMaxShared = sdata[0];
    __syncthreads();
    AccT rowMax = rowMaxShared;

    // A masked column (tokenSampleIsMasked) weighs EXACTLY 0: it adds nothing
    // to sumExp, has p == 0 and never qualifies, even for xtcThreshold <= 0, so
    // XTC can neither keep it as the survivor nor count it toward the two
    // qualifiers. An all-masked row has sumExp == 0 but never divides by it.
    auto maskedAt = [&](LongType v) {
        return tokenSampleIsMasked<T>(static_cast<AccT>(logits[base + v * elemStride]));
    };
    auto probAt = [&](LongType v, AccT sumExpRow) {
        const AccT val = static_cast<AccT>(logits[base + v * elemStride]);
        return tokenSampleIsMasked<T>(val) ? static_cast<AccT>(0.0)
                                           : sd::math::sd_exp<AccT, AccT>(val - rowMax) / sumExpRow;
    };

    // Phase 1b: sum-exp
    AccT localSum = static_cast<AccT>(0.0);
    for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
        if (!maskedAt(v)) {
            localSum += sd::math::sd_exp<AccT, AccT>(static_cast<AccT>(logits[base + v * elemStride]) - rowMax);
        }
    }
    sdata[threadIdx.x] = localSum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            sdata[threadIdx.x] += sdata[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) sumExpShared = sdata[0];
    __syncthreads();
    AccT sumExp = sumExpShared;

    // Phase 2: count above-threshold tokens (int count, sidata aliases sharedMem base)
    int localCount = 0;
    for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
        if (!maskedAt(v) && probAt(v, sumExp) >= xtcThr) localCount++;
    }
    sidata[threadIdx.x] = localCount;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            sidata[threadIdx.x] += sidata[threadIdx.x + stride];
        __syncthreads();
    }
    int totalAbove = sidata[0];
    __syncthreads();

    // Need >= 2 to apply XTC
    if (totalAbove < 2) return;

    // Phase 3: argmin probability over the qualifying tokens, carrying the
    // column index. tokenSampleXtcTakeOther orders by (probability, index), so
    // equal probabilities resolve to the LOWEST column for every block size and
    // tree shape — the CPU serial scan and Vulkan lowerXtc use the same rule.
    // (The old tree kept the lower SLOT on ties, so the survivor depended on
    // which thread owned which column.) LongType indices first keeps both arrays
    // aligned; the region was released by the __syncthreads() after phase 2.
    LongType* sMinI = reinterpret_cast<LongType*>(sharedMem);
    AccT* sMinP = reinterpret_cast<AccT*>(sharedMem + blockDim.x * sizeof(LongType));

    AccT localMinP = sd::DataTypeUtils::max<AccT>();
    LongType localMinI = vocabSize;  // absent: never wins
    for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
        if (maskedAt(v)) continue;
        AccT p = probAt(v, sumExp);
        if (p >= xtcThr && tokenSampleXtcTakeOther<AccT>(localMinP, localMinI, p, v, vocabSize)) {
            localMinP = p;
            localMinI = v;
        }
    }
    sMinI[threadIdx.x] = localMinI;
    sMinP[threadIdx.x] = localMinP;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride &&
            tokenSampleXtcTakeOther<AccT>(sMinP[threadIdx.x], sMinI[threadIdx.x],
                                          sMinP[threadIdx.x + stride], sMinI[threadIdx.x + stride], vocabSize)) {
            sMinP[threadIdx.x] = sMinP[threadIdx.x + stride];
            sMinI[threadIdx.x] = sMinI[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const LongType keepIdx = sMinI[0];
    __syncthreads();

    // Phase 4: mask all above-threshold tokens except keepIdx
    for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
        if (v == keepIdx || maskedAt(v)) continue;
        if (probAt(v, sumExp) >= xtcThr) {
            logits[base + v * elemStride] = static_cast<T>(-sd::DataTypeUtils::maskSentinelOrMax<T>());
        }
    }
}

// rng is the op's generator or nullptr. Resolved once per call (never per
// row/block): seed<=0 with the op's generator reads the root from its
// device-resident state in stream order and advances it after the launch
// (ADR 0126), so a captured call gates freshly on every replay; without one
// it asks for a nondeterministic stream via RandomGenerator's own time-based root.
template <typename T>
static void xtcFilterLauncher(NDArray* logits, double xtcProbability, double xtcThreshold,
                               LongType seed, graph::RandomGenerator* rng, LaunchContext* context) {
    auto stream = context->getCudaStream();
    auto rank = logits->rankOf();

    LongType batch = 1;
    LongType vocabSize;
    LongType logitsSeqLen = 1;

    if (rank == 1) {
        vocabSize = logits->sizeAt(0);
    } else if (rank == 2) {
        batch = logits->sizeAt(0);
        vocabSize = logits->sizeAt(1);
    } else {
        batch = logits->sizeAt(0);
        logitsSeqLen = logits->sizeAt(1);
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
        rowOffset = (logitsSeqLen - 1) * strides[1];
    }

    dim3 launchDims = tokenSampleLaunchDims("xtcFilterKernel");
    // Shared mem: blockDim.x * (sizeof(LongType) + sizeof(AccT)) for the
    // (index, probability) argmin reduction; covers the AccT/int phases too.
    size_t sharedSize = launchDims.y * (sizeof(LongType) + sizeof(typename AccType<T>::type));

    const bool contextRoot = seed <= 0 && rng != nullptr;
    const LongType rootSeed = contextRoot ? 0 : resolveTokenSampleSeed(seed);
    graph::RandomStateLease lease;
    if (contextRoot) lease = graph::randomStateAcquire(rng, *stream);
    xtcFilterKernel<T><<<batch, launchDims.y, sharedSize, *stream>>>(
        logits->specialBuffer(),
        vocabSize, rowStride, elemStride, rowOffset,
        static_cast<typename AccType<T>::type>(xtcProbability),
        static_cast<typename AccType<T>::type>(xtcThreshold),
        rootSeed, contextRoot ? lease.device : nullptr);
    // The advance releases a scratch lease, so nothing that throws sits between it and the acquire.
    if (contextRoot) graph::randomStateAdvance(rng, lease, *stream, kTokenSampleContextSteps);
    DebugHelper::checkGlobalErrorCode("xtcFilterKernel failed");
}

static void applyXtcFilterLaunch(NDArray* logits, double xtcProbability, double xtcThreshold,
                                 LongType seed, graph::RandomGenerator* rng, LaunchContext* context) {
    if (xtcProbability <= 0.0) return;

    NDArray::prepareSpecialUse({logits}, {logits});
    BUILD_SINGLE_SELECTOR(logits->dataType(), xtcFilterLauncher,
                          (logits, xtcProbability, xtcThreshold, seed, rng, context),
                          SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({logits}, {logits});
}

void applyXtcFilter(NDArray* logits, double xtcProbability, double xtcThreshold,
                    LongType seed, LaunchContext* context) {
    applyXtcFilterLaunch(logits, xtcProbability, xtcThreshold, seed, nullptr, context);
}

void applyXtcFilter(NDArray* logits, double xtcProbability, double xtcThreshold,
                    LongType seed, graph::RandomGenerator& rng, LaunchContext* context) {
    applyXtcFilterLaunch(logits, xtcProbability, xtcThreshold, seed, &rng, context);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
