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

#include <ops/declarable/helpers/top_k_renorm.h>
#include <ops/declarable/helpers/token_sample_semantics.h>
#include <array/NDArray.h>
#include <array/DataTypeUtils.h>
#include <math/templatemath.h>
#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <type_traits>

#include "execution/cuda/LaunchDims.h"

namespace sd {
namespace ops {
namespace helpers {

// Accumulator type: double when T=double for precision, float otherwise. The softmax /
// renorm scratch (sdata) and reductions follow this so double logits are not narrowed to
// float. Token-count reductions stay int (the int scratch sits after the AccT scratch).
template <typename T>
struct AccType { using type = float; };
template <>
struct AccType<double> { using type = double; };

// Named launch dims of topKRenormKernel / topPRenormKernel: registry key "top_k_renorm" (GRID unused: one block per batch row;
// BLOCK = threads per block; SHARED = floor on the derived BLOCK * (sizeof(AccType<T>) + sizeof(int)) reduction scratch). Both kernels halve
// blockDim.x down to 1 in their tree reductions (any other count drops lanes) and are compiled with __launch_bounds__(256, 2),
// so BLOCK must be a power of two <= 256. The public entries call it before their bracket opens; the launchers call it again.
static dim3 topKRenormDims() {
    const dim3 dims = getGridStrideLaunchDims("top_k_renorm", 1);
    if (dims.y > 256 || (dims.y & (dims.y - 1)) != 0) {
        THROW_EXCEPTION("top_k_renorm: BLOCK_SIZE_TOP_K_RENORM must be a power of two <= 256");
    }
    return dims;
}

// ────────────────────────────────────────────────────────────────────────────
// Shared device pieces of the top-k and top-p kernels
// ────────────────────────────────────────────────────────────────────────────

// A probability's bit pattern as an unsigned integer of the same width. Probabilities are non-negative, so the
// integer order is the value order: a threshold is found exactly, one bit at a time, instead of by bisecting
// values (whose resolution is a fixed fraction of the value range and cannot separate tiny tail probabilities).
SD_DEVICE SD_INLINE unsigned int probabilityKey(float value) { return __float_as_uint(value); }
SD_DEVICE SD_INLINE unsigned long long probabilityKey(double value) {
    return static_cast<unsigned long long>(__double_as_longlong(value));
}
SD_DEVICE SD_INLINE float keyProbability(unsigned int key, float) { return __uint_as_float(key); }
SD_DEVICE SD_INLINE double keyProbability(unsigned long long key, double) {
    return __longlong_as_double(static_cast<long long>(key));
}

// exp(val - rowMax), the softmax weight of a logit of storage type T (the CPU helper's renormWeight). A logit at the
// dtype's mask sentinel (-inf for float/double, the finite -65504 for half, -max for bfloat16: the value every sampler
// filter stage stores into a masked column, tokenSampleIsSentinel) under a maximum that is not itself masked weighs
// exactly 0: sd_exp clamps its argument to [-88, 88] and would give it exp(-88). A NaN is not at the sentinel and
// propagates through the softmax (ADR-0182).
template <typename T, typename AccT>
SD_DEVICE SD_INLINE AccT renormWeight(AccT val, AccT rowMax) {
    if (tokenSampleIsSentinel<T, AccT>(val) && !tokenSampleIsSentinel<T, AccT>(rowMax)) {
        return static_cast<AccT>(0);
    }
    return sd::math::sd_exp<AccT, AccT>(val - rowMax);
}

// Warp-level sum and NaN-propagating max helpers (active mask 0xffffffffu; caller ensures blockDim.x >= 32).
template <typename AccT>
SD_DEVICE SD_INLINE AccT warpSumAcc(AccT value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

template <typename AccT>
SD_DEVICE SD_INLINE AccT warpMaxAcc(AccT value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = sd::math::sd_max<AccT>(value, __shfl_down_sync(0xffffffffu, value, offset));
    }
    return value;
}

SD_DEVICE SD_INLINE int warpSumInt(int value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

// Block-wide reductions of one value per thread, delivered to every thread. `scratch` holds blockDim.x values and
// blockDim.x is a power of two <= 256. Uses warp shuffles (2 barriers instead of 10) whenever blockDim.x >= 32.
template <typename AccT>
SD_DEVICE static AccT blockMaxAcc(AccT* scratch, AccT value) {
    if (blockDim.x >= 32) {
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int warpId = static_cast<int>(threadIdx.x) >> 5;
        const int numWarps = static_cast<int>(blockDim.x) >> 5;
        value = warpMaxAcc<AccT>(value);
        if (lane == 0) scratch[warpId] = value;
        __syncthreads();
        if (threadIdx.x == 0) {
            AccT best = scratch[0];
            for (int w = 1; w < numWarps; ++w) {
                best = sd::math::sd_max<AccT>(best, scratch[w]);
            }
            scratch[0] = best;
        }
        __syncthreads();
        return scratch[0];
    }
    scratch[threadIdx.x] = value;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            scratch[threadIdx.x] = sd::math::sd_max<AccT>(scratch[threadIdx.x], scratch[threadIdx.x + stride]);
        __syncthreads();
    }
    const AccT result = scratch[0];
    __syncthreads();
    return result;
}

template <typename AccT>
SD_DEVICE static AccT blockSumAcc(AccT* scratch, AccT value) {
    if (blockDim.x >= 32) {
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int warpId = static_cast<int>(threadIdx.x) >> 5;
        const int numWarps = static_cast<int>(blockDim.x) >> 5;
        value = warpSumAcc<AccT>(value);
        if (lane == 0) scratch[warpId] = value;
        __syncthreads();
        if (threadIdx.x == 0) {
            AccT total = scratch[0];
            for (int w = 1; w < numWarps; ++w) {
                total += scratch[w];
            }
            scratch[0] = total;
        }
        __syncthreads();
        return scratch[0];
    }
    scratch[threadIdx.x] = value;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) scratch[threadIdx.x] += scratch[threadIdx.x + stride];
        __syncthreads();
    }
    const AccT result = scratch[0];
    __syncthreads();
    return result;
}

SD_DEVICE static int blockSumInt(int* scratch, int value) {
    if (blockDim.x >= 32) {
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int warpId = static_cast<int>(threadIdx.x) >> 5;
        const int numWarps = static_cast<int>(blockDim.x) >> 5;
        value = warpSumInt(value);
        if (lane == 0) scratch[warpId] = value;
        __syncthreads();
        if (threadIdx.x == 0) {
            int total = scratch[0];
            for (int w = 1; w < numWarps; ++w) {
                total += scratch[w];
            }
            scratch[0] = total;
        }
        __syncthreads();
        return scratch[0];
    }
    scratch[threadIdx.x] = value;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) scratch[threadIdx.x] += scratch[threadIdx.x + stride];
        __syncthreads();
    }
    const int result = scratch[0];
    __syncthreads();
    return result;
}

// A row without a candidate has no probabilities: every column of the output is NaN, in the output's own type (the CPU
// helper's renormWriteNoCandidateRow). The kernels take this branch for the whole block together.
template <typename T, typename AccT>
SD_DEVICE static void storeNoCandidateRow(T* output, const LongType vocabSize, const LongType outBase,
                                          const LongType outElemStride) {
    for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
        output[outBase + v * outElemStride] = static_cast<T>(sd::DataTypeUtils::nanOrZero<AccT>());
    }
}

// Pass 1: the softmax probabilities of one row, written to probs in AccT. They stay in AccT until the last store
// (the CPU helper does the same): rounding them to T between passes would move the kept set and the renormalizing
// sum for HALF / BFLOAT16 rows.
//
// Returns false, with nothing written to probs, for a row WITHOUT A CANDIDATE: no column above the dtype's mask sentinel
// (tokenSampleIsSentinel: -inf for float/double, the finite -65504 for half, -max for bfloat16), so every column is
// masked. Such a row has no maximum to subtract: float/double formed (-inf) - (-inf) = NaN, or a zero sum of weights,
// while half/bfloat16 formed exp(0) = 1 per column, a uniform row of probabilities for tokens that were all masked. One rule
// for every dtype (ADR-0182, "Renormalization of an all-masked row"): the row is NaN in every column, as on the CPU. A NaN
// column counts as a candidate: it is no sentinel and propagates through the softmax (ADR-0182). The answer is the same
// in every thread of the block (it is a block-wide sum), so the callers' early return is uniform.
template <typename T, typename AccT>
SD_DEVICE static bool rowProbabilities(const T* logits, AccT* probs, const LongType vocabSize,
                                       const LongType inBase, const LongType inElemStride,
                                       const LongType probBase, const LongType probElemStride, AccT* sdata) {
    // Pass 1a: find max logit and count the columns that are candidates (parallel reductions)
    AccT localMax = -sd::DataTypeUtils::max<AccT>();
    AccT localCandidates = static_cast<AccT>(0);
    for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
        AccT val = static_cast<AccT>(logits[inBase + v * inElemStride]);
        if (val > localMax) localMax = val;
        if (!tokenSampleIsSentinel<T, AccT>(val)) localCandidates += static_cast<AccT>(1);
    }
    const AccT rowMax = blockMaxAcc<AccT>(sdata, localMax);
    if (!(blockSumAcc<AccT>(sdata, localCandidates) > static_cast<AccT>(0))) return false;

    // Pass 1b: compute exp(val - rowMax) once and cache unnormalized weights directly in probs
    // whenever logits and probs either do not alias or share identical element indexing.
    const bool canCacheWeights =
        (reinterpret_cast<const void*>(logits) != reinterpret_cast<const void*>(probs)) ||
        (inBase == probBase && inElemStride == probElemStride);
    AccT localSum = static_cast<AccT>(0);
    if (canCacheWeights) {
        for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
            const AccT val = static_cast<AccT>(logits[inBase + v * inElemStride]);
            const AccT w = renormWeight<T, AccT>(val, rowMax);
            probs[probBase + v * probElemStride] = w;
            localSum += w;
        }
    } else {
        for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
            const AccT val = static_cast<AccT>(logits[inBase + v * inElemStride]);
            localSum += renormWeight<T, AccT>(val, rowMax);
        }
    }
    const AccT sumExp = blockSumAcc<AccT>(sdata, localSum);

    // Pass 1c: normalize probabilities (reuses cached exp weights without recomputing exp)
    if (canCacheWeights) {
        for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
            const LongType pIdx = probBase + v * probElemStride;
            probs[pIdx] = probs[pIdx] / sumExp;
        }
    } else {
        for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
            const AccT val = static_cast<AccT>(logits[inBase + v * inElemStride]);
            probs[probBase + v * probElemStride] = renormWeight<T, AccT>(val, rowMax) / sumExp;
        }
    }
    __syncthreads();
    return true;
}

// Passes 3 and 4: zero the probabilities below `threshold`, renormalize the rest by their sum, and store the row
// as T (the only rounding to T).
template <typename T, typename AccT>
SD_DEVICE static void zeroBelowAndStore(AccT* probs, T* output, const LongType vocabSize,
                                        const LongType probBase, const LongType probElemStride,
                                        const LongType outBase, const LongType outElemStride,
                                        const AccT threshold, AccT* sdata) {
    // Pass 3: zero probs below threshold and compute renorm sum
    AccT localRenormSum = static_cast<AccT>(0);
    for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
        AccT prob = probs[probBase + v * probElemStride];
        if (prob < threshold) {
            probs[probBase + v * probElemStride] = static_cast<AccT>(0);
        } else {
            localRenormSum += prob;
        }
    }
    const AccT renormSum = blockSumAcc<AccT>(sdata, localRenormSum);

    // Pass 4: renormalize and store
    for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
        AccT prob = probs[probBase + v * probElemStride];
        if (renormSum > static_cast<AccT>(0) && prob > static_cast<AccT>(0)) prob = prob / renormSum;
        output[outBase + v * outElemStride] = static_cast<T>(prob);
    }
}

// The probabilities and output of one launch: where the output already is an AccT array the probabilities live in
// it, otherwise (HALF / BFLOAT16 outputs) in an AccT scratch with one contiguous row per batch element.
template <typename Z, typename AccT>
struct RenormProbabilities {
    void* data;
    LongType rowStride;
    LongType elemStride;

    RenormProbabilities(PointersManager& pm, NDArray* output, LongType batch, LongType vocabSize,
                        LongType outRowStride, LongType outElemStride) {
        if (std::is_same<Z, AccT>::value) {
            data = output->specialBuffer();
            rowStride = outRowStride;
            elemStride = outElemStride;
        } else {
            data = pm.allocateDevMem(static_cast<size_t>(batch) * static_cast<size_t>(vocabSize) * sizeof(AccT));
            rowStride = vocabSize;
            elemStride = 1;
        }
    }
};

// ────────────────────────────────────────────────────────────────────────────
// Top-K Renormalization kernel
// ────────────────────────────────────────────────────────────────────────────
template <typename T, typename Z>
static SD_KERNEL __launch_bounds__(256, 2) void topKRenormKernel(const void* vLogits,
                                        void* vOutput,
                                        void* vProbs,
                                        const LongType vocabSize,
                                        const LongType inRowStride,
                                        const LongType inElemStride,
                                        const LongType outRowStride,
                                        const LongType outElemStride,
                                        const LongType probRowStride,
                                        const LongType probElemStride,
                                        const int k) {
    using AccT = typename std::conditional<std::is_same<T, double>::value || std::is_same<Z, double>::value,
                                           double, float>::type;
    using KeyT = typename std::conditional<sizeof(AccT) == 8, unsigned long long, unsigned int>::type;

    extern __shared__ char sharedMem[];
    AccT* sdata = reinterpret_cast<AccT*>(sharedMem);
    int* idata = reinterpret_cast<int*>(sharedMem + blockDim.x * sizeof(AccT));

    auto logits = reinterpret_cast<const T*>(vLogits);
    auto output = reinterpret_cast<Z*>(vOutput);
    auto probs = reinterpret_cast<AccT*>(vProbs);
    const LongType b = blockIdx.x;
    const LongType inBase = b * inRowStride;
    const LongType outBase = b * outRowStride;
    const LongType probBase = b * probRowStride;

    if (!rowProbabilities<T, AccT>(logits, probs, vocabSize, inBase, inElemStride, probBase, probElemStride, sdata)) {
        storeNoCandidateRow<Z, AccT>(output, vocabSize, outBase, outElemStride);
        return;
    }

    // A k outside (0, vocab) filters nothing: just the softmax, stored as it is (the CPU helper's no-filter branch).
    if (k <= 0 || k >= vocabSize) {
        for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
            output[outBase + v * outElemStride] = static_cast<Z>(probs[probBase + v * probElemStride]);
        }
        return;
    }

    // The K-th largest probability, exactly: the largest key (with sign bit 0) such that at least k probabilities
    // have a key >= it. When blockDim.x >= 32 (up to 8 warps), 4-bit (16-bin) radix selection resolves 4 bits per
    // pass without atomics (8 passes for float32 vs 31, 16 for float64 vs 63) for identical bit-exact results.
    KeyT key = 0;
    if (blockDim.x >= 32) {
        constexpr int kKeyBits = static_cast<int>(sizeof(KeyT) * 8);
        constexpr int kTopShift = kKeyBits - 4;
        constexpr KeyT kSignBit = static_cast<KeyT>(1) << (kKeyBits - 1);
        constexpr KeyT kMaxPositiveKey = kSignBit - static_cast<KeyT>(1);

        __shared__ int warpHist[8][16];
        __shared__ int radixHist[16];
        __shared__ KeyT sKey;
        __shared__ int sRemaining;

        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int warpId = static_cast<int>(threadIdx.x) >> 5;
        const int numWarps = static_cast<int>(blockDim.x) >> 5;

        KeyT prefixMask = 0;
        int remaining = k;
        for (int shift = kTopShift; shift >= 0; shift -= 4) {
            const int maxBin = (shift == kTopShift) ? 7 : 15;
            int lHist[16];
#pragma unroll
            for (int bIdx = 0; bIdx < 16; ++bIdx) lHist[bIdx] = 0;
            int lAbove = 0;

            if (shift == kTopShift) {
                for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
                    const KeyT pk = probabilityKey(probs[probBase + v * probElemStride]);
                    if ((pk & kSignBit) != 0) {
                        lAbove++;
                    } else {
                        lHist[static_cast<int>((pk >> kTopShift) & 7)]++;
                    }
                }
            } else {
                for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
                    const KeyT pk = probabilityKey(probs[probBase + v * probElemStride]);
                    if ((pk & prefixMask) == key) {
                        lHist[static_cast<int>((pk >> shift) & 15)]++;
                    }
                }
            }

            for (int bIdx = 0; bIdx <= maxBin; ++bIdx) {
                const int wCount = warpSumInt(lHist[bIdx]);
                if (lane == 0) warpHist[warpId][bIdx] = wCount;
            }
            const int aboveCount = (shift == kTopShift) ? blockSumInt(idata, lAbove) : 0;
            if (shift != kTopShift) __syncthreads();

            if (threadIdx.x <= static_cast<unsigned int>(maxBin)) {
                int sum = 0;
                for (int w = 0; w < numWarps; ++w) sum += warpHist[w][threadIdx.x];
                radixHist[threadIdx.x] = sum;
            }
            __syncthreads();

            if (threadIdx.x == 0) {
                if (shift == kTopShift) {
                    remaining -= aboveCount;
                }
                if (remaining <= 0) {
                    sKey = kMaxPositiveKey;
                    sRemaining = 0;
                } else {
                    int chosen = 0;
                    for (int bIdx = maxBin; bIdx >= 0; --bIdx) {
                        if (radixHist[bIdx] >= remaining) {
                            chosen = bIdx;
                            break;
                        }
                        remaining -= radixHist[bIdx];
                    }
                    sKey = key | (static_cast<KeyT>(chosen) << shift);
                    sRemaining = remaining;
                }
            }
            __syncthreads();
            key = sKey;
            remaining = sRemaining;
            if (remaining <= 0) break;
            prefixMask |= (static_cast<KeyT>(0xF) << shift);
        }
    } else {
        for (int bit = static_cast<int>(sizeof(KeyT) * 8) - 2; bit >= 0; bit--) {
            const KeyT candidate = key | (static_cast<KeyT>(1) << bit);
            int localCount = 0;
            for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
                if (probabilityKey(probs[probBase + v * probElemStride]) >= candidate) localCount++;
            }
            if (blockSumInt(idata, localCount) >= k) key = candidate;
        }
    }
    const AccT threshold = keyProbability(key, static_cast<AccT>(0));

    zeroBelowAndStore<Z, AccT>(probs, output, vocabSize, probBase, probElemStride, outBase, outElemStride,
                               threshold, sdata);
}

template <typename T, typename Z>
static void topKRenormLauncher(LaunchContext* context, NDArray* logits, NDArray* output, int k) {
    using AccT = typename std::conditional<std::is_same<T, double>::value || std::is_same<Z, double>::value,
                                           double, float>::type;
    auto stream = context->getCudaStream();
    auto rank = logits->rankOf();

    LongType batch = 1;
    LongType vocabSize;

    if (rank == 1) {
        vocabSize = logits->sizeAt(0);
    } else {
        batch = logits->sizeAt(0);
        vocabSize = logits->sizeAt(1);
    }

    // Nothing to write (a zero-block launch is an invalid configuration).
    if (batch <= 0 || vocabSize <= 0) return;

    auto inStrides = logits->stridesOf();
    LongType inRowStride = (rank == 1) ? 0 : inStrides[0];
    LongType inElemStride = (rank == 1) ? inStrides[0] : inStrides[1];

    auto outStrides = output->stridesOf();
    LongType outRowStride = (rank == 1) ? 0 : outStrides[0];
    LongType outElemStride = (rank == 1) ? outStrides[0] : outStrides[1];

    const dim3 dims = topKRenormDims();
    const int blockSize = static_cast<int>(dims.y);
    size_t sharedSize = blockSize * (sizeof(AccT) + sizeof(int));
    if (dims.z > sharedSize) sharedSize = dims.z;

    PointersManager pm(context, "topKRenorm");
    RenormProbabilities<Z, AccT> probs(pm, output, batch, vocabSize, outRowStride, outElemStride);

    topKRenormKernel<T, Z><<<batch, blockSize, sharedSize, *stream>>>(
        logits->specialBuffer(),
        output->specialBuffer(),
        probs.data,
        vocabSize,
        inRowStride, inElemStride,
        outRowStride, outElemStride,
        probs.rowStride, probs.elemStride,
        k);
    DebugHelper::checkGlobalErrorCode("topKRenormKernel failed");
}

void topKRenorm(LaunchContext* context, NDArray* logits, NDArray* output, int k) {
    // Launch geometry (registry key "top_k_renorm") is validated before the bracket opens; the launcher re-derives it.
    (void)topKRenormDims();
    NDArray::prepareSpecialUse({output}, {logits});
    BUILD_DOUBLE_SELECTOR(logits->dataType(), output->dataType(), topKRenormLauncher,
                          (context, logits, output, k),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({output}, {logits});
}

// ────────────────────────────────────────────────────────────────────────────
// Top-P (Nucleus) Renormalization kernel
// ────────────────────────────────────────────────────────────────────────────
template <typename T, typename Z>
static SD_KERNEL __launch_bounds__(256, 2) void topPRenormKernel(const void* vLogits,
                                        void* vOutput,
                                        void* vProbs,
                                        const LongType vocabSize,
                                        const LongType inRowStride,
                                        const LongType inElemStride,
                                        const LongType outRowStride,
                                        const LongType outElemStride,
                                        const LongType probRowStride,
                                        const LongType probElemStride,
                                        const double p) {
    using AccT = typename std::conditional<std::is_same<T, double>::value || std::is_same<Z, double>::value,
                                           double, float>::type;
    using KeyT = typename std::conditional<sizeof(AccT) == 8, unsigned long long, unsigned int>::type;

    extern __shared__ char sharedMem[];
    AccT* sdata = reinterpret_cast<AccT*>(sharedMem);
    int* idata = reinterpret_cast<int*>(sharedMem + blockDim.x * sizeof(AccT));

    auto logits = reinterpret_cast<const T*>(vLogits);
    auto output = reinterpret_cast<Z*>(vOutput);
    auto probs = reinterpret_cast<AccT*>(vProbs);
    const LongType b = blockIdx.x;
    const LongType inBase = b * inRowStride;
    const LongType outBase = b * outRowStride;
    const LongType probBase = b * probRowStride;

    if (!rowProbabilities<T, AccT>(logits, probs, vocabSize, inBase, inElemStride, probBase, probElemStride, sdata)) {
        storeNoCandidateRow<Z, AccT>(output, vocabSize, outBase, outElemStride);
        return;
    }

    AccT pAcc = static_cast<AccT>(p);
    if (!(pAcc > static_cast<AccT>(0))) pAcc = sd::DataTypeUtils::min<AccT>();

    KeyT key = 0;
    if (blockDim.x >= 32) {
        constexpr int kKeyBits = static_cast<int>(sizeof(KeyT) * 8);
        constexpr int kTopShift = kKeyBits - 4;
        constexpr KeyT kSignBit = static_cast<KeyT>(1) << (kKeyBits - 1);
        constexpr KeyT kMaxPositiveKey = kSignBit - static_cast<KeyT>(1);

        __shared__ int warpCount[8][16];
        __shared__ AccT warpMass[8][16];
        __shared__ int radixCount[16];
        __shared__ AccT radixMass[16];
        __shared__ KeyT sKey;
        __shared__ int sDone;

        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int warpId = static_cast<int>(threadIdx.x) >> 5;
        const int numWarps = static_cast<int>(blockDim.x) >> 5;

        KeyT prefixMask = 0;
        int aboveCount = 0;
        AccT aboveMass = static_cast<AccT>(0);
        for (int shift = kTopShift; shift >= 0; shift -= 4) {
            const int maxBin = (shift == kTopShift) ? 7 : 15;
            int lCount[16];
            AccT lMass[16];
#pragma unroll
            for (int bIdx = 0; bIdx < 16; ++bIdx) {
                lCount[bIdx] = 0;
                lMass[bIdx] = static_cast<AccT>(0);
            }
            int lAboveCount = 0;
            AccT lAboveMass = static_cast<AccT>(0);

            if (shift == kTopShift) {
                for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
                    const AccT prob = probs[probBase + v * probElemStride];
                    const KeyT pk = probabilityKey(prob);
                    if ((pk & kSignBit) != 0) {
                        lAboveCount++;
                        lAboveMass += prob;
                    } else {
                        const int bin = static_cast<int>((pk >> kTopShift) & 7);
                        lCount[bin]++;
                        lMass[bin] += prob;
                    }
                }
            } else {
                for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
                    const AccT prob = probs[probBase + v * probElemStride];
                    const KeyT pk = probabilityKey(prob);
                    if ((pk & prefixMask) == key) {
                        const int bin = static_cast<int>((pk >> shift) & 15);
                        lCount[bin]++;
                        lMass[bin] += prob;
                    }
                }
            }

            for (int bIdx = 0; bIdx <= maxBin; ++bIdx) {
                const int wc = warpSumInt(lCount[bIdx]);
                const AccT wm = warpSumAcc<AccT>(lMass[bIdx]);
                if (lane == 0) {
                    warpCount[warpId][bIdx] = wc;
                    warpMass[warpId][bIdx] = wm;
                }
            }
            const int signCount = (shift == kTopShift) ? blockSumInt(idata, lAboveCount) : 0;
            const AccT signMass = (shift == kTopShift) ? blockSumAcc<AccT>(sdata, lAboveMass) : static_cast<AccT>(0);
            if (shift != kTopShift) __syncthreads();

            if (threadIdx.x <= static_cast<unsigned int>(maxBin)) {
                int cSum = 0;
                AccT mSum = static_cast<AccT>(0);
                for (int w = 0; w < numWarps; ++w) {
                    cSum += warpCount[w][threadIdx.x];
                    mSum += warpMass[w][threadIdx.x];
                }
                radixCount[threadIdx.x] = cSum;
                radixMass[threadIdx.x] = mSum;
            }
            __syncthreads();

            if (threadIdx.x == 0) {
                if (shift == kTopShift) {
                    aboveCount += signCount;
                    aboveMass += signMass;
                }
                if (aboveCount >= 1 && aboveMass >= pAcc) {
                    sKey = kMaxPositiveKey;
                    sDone = 1;
                } else {
                    int chosen = 0;
                    for (int bIdx = maxBin; bIdx >= 0; --bIdx) {
                        const int candCount = aboveCount + radixCount[bIdx];
                        const AccT candMass = aboveMass + radixMass[bIdx];
                        if (candCount >= 1 && candMass >= pAcc) {
                            chosen = bIdx;
                            break;
                        }
                        aboveCount = candCount;
                        aboveMass = candMass;
                    }
                    sKey = key | (static_cast<KeyT>(chosen) << shift);
                    sDone = 0;
                }
            }
            __syncthreads();
            key = sKey;
            if (sDone != 0) break;
            prefixMask |= (static_cast<KeyT>(0xF) << shift);
        }
    } else {
        for (int bit = static_cast<int>(sizeof(KeyT) * 8) - 2; bit >= 0; bit--) {
            const KeyT candidate = key | (static_cast<KeyT>(1) << bit);
            AccT localMass = static_cast<AccT>(0);
            int localCount = 0;
            for (LongType v = threadIdx.x; v < vocabSize; v += blockDim.x) {
                const AccT prob = probs[probBase + v * probElemStride];
                if (probabilityKey(prob) >= candidate) {
                    localMass += prob;
                    localCount++;
                }
            }
            const AccT totalMass = blockSumAcc<AccT>(sdata, localMass);
            const int totalCount = blockSumInt(idata, localCount);
            if (totalCount >= 1 && totalMass >= pAcc) key = candidate;
        }
    }
    const AccT threshold = keyProbability(key, static_cast<AccT>(0));

    zeroBelowAndStore<Z, AccT>(probs, output, vocabSize, probBase, probElemStride, outBase, outElemStride,
                               threshold, sdata);
}

template <typename T, typename Z>
static void topPRenormLauncher(LaunchContext* context, NDArray* logits, NDArray* output, double p) {
    using AccT = typename std::conditional<std::is_same<T, double>::value || std::is_same<Z, double>::value,
                                           double, float>::type;
    auto stream = context->getCudaStream();
    auto rank = logits->rankOf();

    LongType batch = 1;
    LongType vocabSize;

    if (rank == 1) {
        vocabSize = logits->sizeAt(0);
    } else {
        batch = logits->sizeAt(0);
        vocabSize = logits->sizeAt(1);
    }

    if (batch <= 0 || vocabSize <= 0) return;

    auto inStrides = logits->stridesOf();
    LongType inRowStride = (rank == 1) ? 0 : inStrides[0];
    LongType inElemStride = (rank == 1) ? inStrides[0] : inStrides[1];

    auto outStrides = output->stridesOf();
    LongType outRowStride = (rank == 1) ? 0 : outStrides[0];
    LongType outElemStride = (rank == 1) ? outStrides[0] : outStrides[1];

    const dim3 dims = topKRenormDims();
    const int blockSize = static_cast<int>(dims.y);
    size_t sharedSize = blockSize * (sizeof(AccT) + sizeof(int));
    if (dims.z > sharedSize) sharedSize = dims.z;

    PointersManager pm(context, "topPRenorm");
    RenormProbabilities<Z, AccT> probs(pm, output, batch, vocabSize, outRowStride, outElemStride);

    topPRenormKernel<T, Z><<<batch, blockSize, sharedSize, *stream>>>(
        logits->specialBuffer(),
        output->specialBuffer(),
        probs.data,
        vocabSize,
        inRowStride, inElemStride,
        outRowStride, outElemStride,
        probs.rowStride, probs.elemStride,
        p);
    DebugHelper::checkGlobalErrorCode("topPRenormKernel failed");
}

void topPRenorm(LaunchContext* context, NDArray* logits, NDArray* output, double p) {
    // Launch geometry (registry key "top_k_renorm") is validated before the bracket opens; the launcher re-derives it.
    (void)topKRenormDims();
    NDArray::prepareSpecialUse({output}, {logits});
    BUILD_DOUBLE_SELECTOR(logits->dataType(), output->dataType(), topPRenormLauncher,
                          (context, logits, output, p),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({output}, {logits});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
