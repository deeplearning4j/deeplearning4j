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

#include <array/ArrayByteOverlap.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/DebugHelper.h>
#include <helpers/MmulHelper.h>
#include <helpers/PointersManager.h>
#include <helpers/cublasHelper.h>
#include <system/Environment.h>
#include <array/NDArray.h>
#include <math/templatemath.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <ops/op_types.h>
#include <types/float16.h>
#include <ops/declarable/helpers/gated_delta_rule.h>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>
#include <ops/declarable/helpers/reproducible_math.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

static constexpr int GDR_CUDA_MAX_HEAD_DIM = 512;
static constexpr int GDR_CUDA_PAIRWISE_LEVELS = 10;
// State rows a thread loads per batch in the sequence kernel.
static constexpr int kGdrRowBatch = 16;

// Named geometry for a one-block-per-item kernel: x = grid cap, y = block, z = shared-memory floor (LaunchDims.h).
// The kernel does not stride over blocks and block-reduces, so an environment-overridden axis it cannot honour is
// rejected here (fail closed, never clamped) -- before any prepareSpecialUse bracket opens.
static dim3 gatedDeltaNamedBlockDims(const char* key, LongType blocks, int minBlock, int maxBlock, int quantum) {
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

// One thread per state element (convertStateKernel does not stride; storeStateKernel does). getGridStrideLaunchDims validates every
// axis of "gdn_state_copy" (environment overrides included); the check below rejects a grid cap that would silently skip elements.
static dim3 gdnStateCopyDims(LongType stateElems) {
  const dim3 dims = getGridStrideLaunchDims("gdn_state_copy", stateElems);
  if (stateElems > 0 && static_cast<LongType>(dims.x) * static_cast<LongType>(dims.y) < stateElems)
    THROW_EXCEPTION((std::string("gdn_state_copy: grid cap ") + std::to_string(dims.x) + " x block " +
                     std::to_string(dims.y) + " does not cover " + std::to_string(stateElems) +
                     " elements; convertStateKernel maps one thread per element and does not stride").c_str());
  return dims;
}

template <typename AccT, typename V>
static SD_DEVICE SD_INLINE AccT gatedDeltaCudaReproducibleDot(
    const AccT* state, LongType stateStride,
    const V* vector, LongType vectorStride, LongType length) {
    AccT levels[GDR_CUDA_PAIRWISE_LEVELS];
    for (LongType index = 0; index < length; ++index) {
        AccT value = reproducible::multiply<AccT>(
            state[index * stateStride], static_cast<AccT>(vector[index * vectorStride]));
        LongType completed = index + 1;
        int level = 0;
        while ((completed & 1) == 0) {
            value = reproducible::add<AccT>(levels[level], value);
            completed >>= 1;
            ++level;
        }
        levels[level] = value;
    }

    AccT result = static_cast<AccT>(0);
    bool initialized = false;
    for (int level = 0; level < GDR_CUDA_PAIRWISE_LEVELS; ++level) {
        if ((length & (static_cast<LongType>(1) << level)) == 0) continue;
        result = initialized
            ? reproducible::add<AccT>(levels[level], result)
            : levels[level];
        initialized = true;
    }
    return result;
}

template <typename T, typename AccT>
static SD_DEVICE SD_INLINE AccT gatedDeltaLoadBeta(
    const T* __restrict__ betaArr, LongType offset, bool fuseRawGates) {
    const T raw = betaArr[offset];
    if (!fuseRawGates) {
        return static_cast<AccT>(raw);
    }
    return static_cast<AccT>(sd::math::sd_sigmoid<T, T>(raw));
}

template <typename T, typename AccT>
static SD_DEVICE SD_INLINE AccT gatedDeltaLoadGate(
    const T* __restrict__ gateArr, LongType offset,
    const T* __restrict__ dtBias, LongType dtBiasS0,
    const T* __restrict__ ssmA, LongType ssmAS0, LongType h) {
    const T raw = gateArr[offset];
    if (ssmA == nullptr) {
        return static_cast<AccT>(raw);
    }
    AccT x = static_cast<AccT>(raw);
    if (dtBias != nullptr) {
        x = reproducible::add<AccT>(x, static_cast<AccT>(dtBias[h * dtBiasS0]));
        x = static_cast<AccT>(static_cast<T>(x));
    }
    const AccT sp = static_cast<AccT>(static_cast<T>(sd::math::sd_softplus<AccT, AccT>(x)));
    const AccT decay = reproducible::multiply<AccT>(sp, static_cast<AccT>(ssmA[h * ssmAS0]));
    return static_cast<AccT>(static_cast<T>(decay));
}

// One timestep of the recurrence for one (batch, head) over the state columns
// [dvBegin, dvEnd): column dv of the head's [D_k, D_v] state lives at
// sPtr + (dv - dvBegin) with row stride stateStride, and each column is read
// and written only by the thread that owns it. expGateShared is the block's
// broadcast slot for the step's decay. AggregateType promotes HALF/BFLOAT16
// accumulation while preserving wider input types.
template <typename AccT>
static SD_DEVICE SD_INLINE AccT gatedDeltaReduceWarpSumsAndInv(
    const AccT* __restrict__ warpSums, unsigned int nWarps, LongType D_k,
    AccT eps, AccT scale) {
    AccT total = static_cast<AccT>(0);
    for (unsigned int w = 0; w < nWarps; ++w) {
        total = reproducible::add<AccT>(total, warpSums[w]);
    }
    const AccT meanSq = reproducible::divide<AccT>(total, static_cast<AccT>(D_k));
    const AccT rms = sd::math::sd_sqrt<AccT, AccT>(reproducible::add<AccT>(meanSq, eps));
    return reproducible::multiply<AccT>(scale, reproducible::divide<AccT>(static_cast<AccT>(1), rms));
}

template <typename T>
static SD_DEVICE void gatedDeltaRuleStep(
    const T* __restrict__ q, const T* __restrict__ k, const T* __restrict__ v,
    const T* __restrict__ betaArr, const T* __restrict__ gateArr,
    const T* __restrict__ dtBias, const LongType dtBiasS0,
    const T* __restrict__ ssmA, const LongType ssmAS0,
    typename simdOps::AggregateType<T>::type* sPtr, const LongType stateStride,
    const LongType dvBegin, const LongType dvEnd,
    typename simdOps::AggregateType<T>::type& expGateShared,
    typename simdOps::AggregateType<T>::type& betaShared,
    typename simdOps::AggregateType<T>::type* __restrict__ kShared,
    typename simdOps::AggregateType<T>::type* __restrict__ qShared,
    typename simdOps::AggregateType<T>::type* __restrict__ kWarpSum,
    typename simdOps::AggregateType<T>::type* __restrict__ qWarpSum,
    T* __restrict__ out, T* __restrict__ prefixOut, const LongType prefixW,
    const LongType b, const LongType h, const LongType B, const LongType H,
    const LongType D_k, const LongType D_v, const LongType t, const bool updateState,
    const LongType qkGroup, const LongType qS0, const LongType qS1, const LongType qS2, const LongType qS3,
    const LongType kS0, const LongType kS1, const LongType kS2, const LongType kS3,
    const LongType vS0, const LongType vS1, const LongType vS2, const LongType vS3,
    const LongType bS0, const LongType bS1, const LongType bS2,
    const LongType gS0, const LongType gS1, const LongType gS2,
    const LongType oS0, const LongType oS1, const LongType oS2, const LongType oS3,
    const double qkNormEps, const double qNormScale, const double kNormScale) {
    using AccT = typename simdOps::AggregateType<T>::type;
    const bool qkNormActive = qkNormEps >= 0.0;

    if (threadIdx.x == 0) {
        expGateShared = updateState
            ? reproducible::exp<AccT>(gatedDeltaLoadGate<T, AccT>(
                  gateArr, b * gS0 + t * gS1 + h * gS2, dtBias, dtBiasS0, ssmA, ssmAS0, h))
            : static_cast<AccT>(1);
        betaShared = updateState
            ? gatedDeltaLoadBeta<T, AccT>(betaArr, b * bS0 + t * bS1 + h * bS2, ssmA != nullptr)
            : static_cast<AccT>(0);
    }
    // The step's key and query are read by every column: stage them once, in the
    // accumulator type the arithmetic converts them to anyway.
    const LongType kBase = b * kS0 + t * kS1 + (h / qkGroup) * kS2;
    const LongType qBase = b * qS0 + t * qS1 + (h / qkGroup) * qS2;
    AccT kSq = static_cast<AccT>(0);
    AccT qSq = static_cast<AccT>(0);
    for (LongType dk = threadIdx.x; dk < D_k; dk += blockDim.x) {
        if (updateState) {
            const AccT kv = static_cast<AccT>(k[kBase + dk * kS3]);
            kShared[dk] = kv;
            if (qkNormActive) kSq = reproducible::add<AccT>(kSq, reproducible::multiply<AccT>(kv, kv));
        }
        const AccT qv = static_cast<AccT>(q[qBase + dk * qS3]);
        qShared[dk] = qv;
        if (qkNormActive) qSq = reproducible::add<AccT>(qSq, reproducible::multiply<AccT>(qv, qv));
    }
    if (qkNormActive) {
        for (int off = 16; off > 0; off >>= 1) {
            kSq = reproducible::add<AccT>(kSq, __shfl_down_sync(0xffffffffu, kSq, off));
            qSq = reproducible::add<AccT>(qSq, __shfl_down_sync(0xffffffffu, qSq, off));
        }
        if ((threadIdx.x & 31u) == 0u) {
            kWarpSum[threadIdx.x >> 5] = kSq;
            qWarpSum[threadIdx.x >> 5] = qSq;
        }
    }
    __syncthreads();
    const AccT expGate = expGateShared;
    const AccT betaValue = betaShared;
    const unsigned int nWarps = (blockDim.x + 31u) >> 5;
    const AccT kInv = (qkNormActive && updateState)
        ? gatedDeltaReduceWarpSumsAndInv<AccT>(kWarpSum, nWarps, D_k,
              static_cast<AccT>(qkNormEps), static_cast<AccT>(kNormScale))
        : static_cast<AccT>(1);
    const AccT qInv = qkNormActive
        ? gatedDeltaReduceWarpSumsAndInv<AccT>(qWarpSum, nWarps, D_k,
              static_cast<AccT>(qkNormEps), static_cast<AccT>(qNormScale))
        : static_cast<AccT>(1);

    for (LongType dv = dvBegin + threadIdx.x; dv < dvEnd; dv += blockDim.x) {
        AccT* column = sPtr + (dv - dvBegin);
        if (updateState) {
            const AccT rawPred = gatedDeltaCudaReproducibleDot<AccT, AccT>(
                column, stateStride, kShared, 1, D_k);
            const AccT prediction = qkNormActive ? reproducible::multiply<AccT>(rawPred, kInv) : rawPred;

            const AccT delta = reproducible::subtract<AccT>(
                static_cast<AccT>(v[b * vS0 + t * vS1 + h * vS2 + dv * vS3]),
                reproducible::multiply<AccT>(expGate, prediction));
            const AccT betaDelta = reproducible::multiply<AccT>(betaValue, delta);
            const AccT betaDeltaK = qkNormActive ? reproducible::multiply<AccT>(betaDelta, kInv) : betaDelta;

            // Prefix checkpoint: state AFTER consuming input t, written from the
            // unrounded working accumulator (never re-fed into later steps).
            T* prefixColumn = prefixOut != nullptr && t < prefixW
                ? prefixOut + ((t * B + b) * H + h) * D_k * D_v + dv
                : nullptr;
            for (LongType dk = 0; dk < D_k; ++dk) {
                const AccT updated = reproducible::add<AccT>(
                    reproducible::multiply<AccT>(expGate, column[dk * stateStride]),
                    reproducible::multiply<AccT>(betaDeltaK, kShared[dk]));
                column[dk * stateStride] = updated;
                if (prefixColumn != nullptr) prefixColumn[dk * D_v] = static_cast<T>(updated);
            }
        }

        const AccT rawOut = gatedDeltaCudaReproducibleDot<AccT, AccT>(
            column, stateStride, qShared, 1, D_k);
        const AccT outputValue = qkNormActive ? reproducible::multiply<AccT>(rawOut, qInv) : rawOut;
        out[b * oS0 + t * oS1 + h * oS2 + dv * oS3] = static_cast<T>(outputValue);
    }
    // The next step's thread 0 overwrites expGateShared.
    __syncthreads();
}

static SD_DEVICE SD_INLINE LongType gatedDeltaEffectiveLength(const LongType* actualLen, LongType L) {
    if (actualLen == nullptr) return L;
    LongType effectiveLen = actualLen[0];
    if (effectiveLen < 0) effectiveLen = 0;
    if (effectiveLen > L) effectiveLen = L;
    return effectiveLen;
}

// Sequential recurrence over all L timesteps in one launch. Block (b, h, tile)
// owns the state columns [tile * columnsPerBlock, ...) of head (b, h): columns
// are independent (each depends only on itself and the step's shared k, q,
// gate and beta), so the head's state is split into column tiles that fit in
// shared memory. The tile is loaded from stateIn (or zeroed) in the
// accumulator type, carried through every step, and stored to stateOut once —
// no global working state, so the op allocates nothing and is graph-capture
// safe. Per-column arithmetic is the reference recurrence, unchanged.
// Destination of the final recurrent state: stateIn itself when the in-place
// commit flag is set (see helpers/gated_delta_rule.h), stateOut otherwise. The
// flag is device data so one captured graph serves both modes; every kernel
// reads stateIn completely before it stores, lanes owning disjoint rows.
template <typename T>
static SD_DEVICE SD_INLINE T* gatedDeltaStateTarget(const T* stateIn, T* stateOut, const int32_t* commitFlag) {
    return commitFlag != nullptr && stateIn != nullptr && *commitFlag != 0 ? const_cast<T*>(stateIn) : stateOut;
}

template <typename T>
SD_KERNEL void gatedDeltaRuleSequenceKernel(
    const T* __restrict__ q,
    const T* __restrict__ k,
    const T* __restrict__ v,
    const T* __restrict__ betaArr,
    const T* __restrict__ gateArr,
    const T* __restrict__ dtBias,
    const LongType dtBiasS0,
    const T* __restrict__ ssmA,
    const LongType ssmAS0,
    const LongType* __restrict__ actualLen,
    const T* stateIn,
    T* stateOut,
    const int32_t* commitFlag,
    T* __restrict__ out,
    T* __restrict__ prefixOut,
    const LongType prefixW,
    const LongType B, const LongType L, const LongType H,
    const LongType D_k, const LongType D_v, const LongType columnsPerBlock,
    const LongType qkGroup, const LongType qS0, const LongType qS1, const LongType qS2, const LongType qS3,
    const LongType kS0, const LongType kS1, const LongType kS2, const LongType kS3,
    const LongType vS0, const LongType vS1, const LongType vS2, const LongType vS3,
    const LongType bS0, const LongType bS1, const LongType bS2,
    const LongType gS0, const LongType gS1, const LongType gS2,
    const LongType oS0, const LongType oS1, const LongType oS2, const LongType oS3,
    const double qkNormEps, const double qNormScale, const double kNormScale) {

    using AccT = typename simdOps::AggregateType<T>::type;

    const LongType tiles = (D_v + columnsPerBlock - 1) / columnsPerBlock;
    const LongType bh = blockIdx.x / tiles;
    if (bh >= B * H) return;
    const LongType dvBegin = (blockIdx.x % tiles) * columnsPerBlock;
    const LongType dvEnd = dvBegin + columnsPerBlock < D_v ? dvBegin + columnsPerBlock : D_v;
    const LongType width = dvEnd - dvBegin;

    const LongType b = bh / H;
    const LongType h = bh % H;
    extern __shared__ SD_ALIGN32 unsigned char gatedDeltaSharedStorage[];
    AccT* tileState = reinterpret_cast<AccT*>(gatedDeltaSharedStorage);  // [D_k][columnsPerBlock]
    AccT* kShared = tileState + D_k * columnsPerBlock;                     // [D_k]
    AccT* qShared = kShared + D_k;                                          // [D_k]
    const LongType headOffset = (b * H + h) * D_k * D_v;
    __shared__ AccT expGateShared;
    __shared__ AccT betaShared;
    __shared__ AccT kWarpSum[32];
    __shared__ AccT qWarpSum[32];

    // Thread c owns tile column c (blockDim == columnsPerBlock): row-major,
    // coalesced loads and stores. stateIn may be stateOut (in place): every
    // block reads its own region before writing it, and regions are disjoint.
    // Rows are moved in fixed-size batches: the batch's loads are independent, so
    // they are all in flight before the first is consumed (a block holds only
    // columnsPerBlock threads, too few to hide one-at-a-time memory latency).
    const LongType column = threadIdx.x;
    if (column < width) {
        for (LongType dkBase = 0; dkBase < D_k; dkBase += kGdrRowBatch) {
            AccT rows[kGdrRowBatch];
            for (int r = 0; r < kGdrRowBatch; ++r) {
                const LongType dk = dkBase + r;
                rows[r] = stateIn != nullptr && dk < D_k
                    ? static_cast<AccT>(stateIn[headOffset + dk * D_v + dvBegin + column])
                    : static_cast<AccT>(0);
            }
            for (int r = 0; r < kGdrRowBatch; ++r) {
                if (dkBase + r < D_k) tileState[(dkBase + r) * columnsPerBlock + column] = rows[r];
            }
        }
    }
    __syncthreads();

    const LongType effectiveLen = gatedDeltaEffectiveLength(actualLen, L);
    for (LongType t = 0; t < L; ++t) {
        // The state after the last consumed input is stateOut; its checkpoint slot
        // is not written (a commit of every consumed row never selects it).
        gatedDeltaRuleStep<T>(q, k, v, betaArr, gateArr, dtBias, dtBiasS0, ssmA, ssmAS0,
                              tileState, columnsPerBlock, dvBegin, dvEnd,
                              expGateShared, betaShared, kShared, qShared, kWarpSum, qWarpSum, out,
                              t + 1 < effectiveLen ? prefixOut : nullptr, prefixW, b, h, B, H, D_k, D_v, t,
                              t < effectiveLen,
                              qkGroup, qS0, qS1, qS2, qS3, kS0, kS1, kS2, kS3, vS0, vS1, vS2, vS3,
                              bS0, bS1, bS2, gS0, gS1, gS2, oS0, oS1, oS2, oS3,
                              qkNormEps, qNormScale, kNormScale);
    }

    // Each thread stores the column only it wrote; no barrier needed.
    T* stateTarget = gatedDeltaStateTarget(stateIn, stateOut, commitFlag);
    if (column < width) {
        for (LongType dk = 0; dk < D_k; ++dk) {
            stateTarget[headOffset + dk * D_v + dvBegin + column] =
                static_cast<T>(tileState[dk * columnsPerBlock + column]);
        }
    }
}

// ─── Split-row fast path ───────────────────────────────────────────────────
//
// kGdrParts lanes share one state column, each owning a contiguous quarter of
// its D_k rows. When D_k is a power of two every quarter is a complete subtree
// of the pairwise dot's balanced tree, so each lane computes its subtree root
// and a butterfly over the lane group (adjacent pairs, then pairs of pairs)
// adds them exactly as the tree does: the result is bit-identical to the
// single-thread gatedDeltaCudaReproducibleDot over all D_k rows, with four
// times the threads to hide shared-memory and FMA latency. The state update
// is row-wise, so it partitions without changing any arithmetic.
static constexpr int kGdrParts = 4;
// Padding between the parts' row blocks in shared memory: lanes of a group
// read the same column in different parts, and the skew puts them in
// distinct banks.
static constexpr int kGdrPartPad = 8;
// State words a thread moves per batch in the split kernel's tile copy.
static constexpr int kGdrWordBatch = 8;

// Cap on the threads of one split-kernel block: registry key "gated_delta_rule_split" (GRID unused: the grid is
// B * H * (D_v / columns); BLOCK = cap on the block's threads, a multiple of the warp size (the split block is
// columns * kGdrParts threads and columns steps by a warp's worth of columns); SHARED unused: the dynamic shared bytes are the
// tile size derived from the chosen columns). The shared validator bounds BLOCK to [1, 1024]. Called before the public entry's
// bracket opens; launchGatedDeltaRule calls it again.
static unsigned int gdrSplitBlockCap() {
    const dim3 dims = getGridStrideLaunchDims("gated_delta_rule_split", 1);
    if (dims.y % sd::device::WARP_SIZE != 0) {
        THROW_EXCEPTION("gatedDeltaRule: BLOCK_SIZE_GATED_DELTA_RULE_SPLIT must be a multiple of 32");
    }
    return dims.y;
}

// The split kernel copies its state tile between global and shared memory in
// 16-byte words. Tile rows are contiguous runs of columnsPerBlock elements, so
// consecutive threads taking consecutive words of a row move whole lines per
// warp, where per-lane column copies move one 32-byte sector per part. The
// shared side takes the word's elements in the accumulator type: a whole
// number of 16-byte words, as the part blocks' rows are (kGdrPartPad and the
// tile width are whole words of AccT). The conversions are the element copy's.
template <typename T>
static SD_DEVICE SD_INLINE void gatedDeltaStoreSharedWord(
    const uint4 word, typename simdOps::AggregateType<T>::type* __restrict__ shared) {
    using AccT = typename simdOps::AggregateType<T>::type;
#if defined(__CUDA_ARCH__)
    if constexpr (std::is_same<T, bfloat16>::value && std::is_same<AccT, float>::value) {
        float4 f0 = make_float4(
            __uint_as_float((word.x & 0xFFFFu) << 16), __uint_as_float(word.x & 0xFFFF0000u),
            __uint_as_float((word.y & 0xFFFFu) << 16), __uint_as_float(word.y & 0xFFFF0000u));
        float4 f1 = make_float4(
            __uint_as_float((word.z & 0xFFFFu) << 16), __uint_as_float(word.z & 0xFFFF0000u),
            __uint_as_float((word.w & 0xFFFFu) << 16), __uint_as_float(word.w & 0xFFFF0000u));
        reinterpret_cast<float4*>(shared)[0] = f0;
        reinterpret_cast<float4*>(shared)[1] = f1;
        return;
    } else if constexpr (std::is_same<T, float16>::value && std::is_same<AccT, float>::value) {
        __half2 h0, h1, h2, h3;
        *reinterpret_cast<uint32_t*>(&h0) = word.x;
        *reinterpret_cast<uint32_t*>(&h1) = word.y;
        *reinterpret_cast<uint32_t*>(&h2) = word.z;
        *reinterpret_cast<uint32_t*>(&h3) = word.w;
        const float2 a0 = __half22float2(h0);
        const float2 a1 = __half22float2(h1);
        const float2 a2 = __half22float2(h2);
        const float2 a3 = __half22float2(h3);
        reinterpret_cast<float4*>(shared)[0] = make_float4(a0.x, a0.y, a1.x, a1.y);
        reinterpret_cast<float4*>(shared)[1] = make_float4(a2.x, a2.y, a3.x, a3.y);
        return;
    }
#endif
    constexpr int kElements = static_cast<int>(sizeof(uint4) / sizeof(T));
    constexpr int kSharedWords = static_cast<int>(kElements * sizeof(AccT) / sizeof(uint4));
    const T* elements = reinterpret_cast<const T*>(&word);
    alignas(sizeof(uint4)) AccT widened[kElements];
    for (int e = 0; e < kElements; ++e) widened[e] = static_cast<AccT>(elements[e]);
    for (int w = 0; w < kSharedWords; ++w)
        reinterpret_cast<uint4*>(shared)[w] = reinterpret_cast<const uint4*>(widened)[w];
}

template <typename T>
static SD_DEVICE SD_INLINE uint4 gatedDeltaLoadSharedWord(
    const typename simdOps::AggregateType<T>::type* __restrict__ shared) {
    using AccT = typename simdOps::AggregateType<T>::type;
#if defined(__CUDA_ARCH__)
#if __CUDA_ARCH__ >= 800
    if constexpr (std::is_same<T, bfloat16>::value && std::is_same<AccT, float>::value) {
        const float4 f0 = reinterpret_cast<const float4*>(shared)[0];
        const float4 f1 = reinterpret_cast<const float4*>(shared)[1];
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(f0.z, f0.w);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(f1.x, f1.y);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(f1.z, f1.w);
        uint4 word;
        word.x = *reinterpret_cast<const uint32_t*>(&b0);
        word.y = *reinterpret_cast<const uint32_t*>(&b1);
        word.z = *reinterpret_cast<const uint32_t*>(&b2);
        word.w = *reinterpret_cast<const uint32_t*>(&b3);
        return word;
    }
#endif
    if constexpr (std::is_same<T, float16>::value && std::is_same<AccT, float>::value) {
        const float4 f0 = reinterpret_cast<const float4*>(shared)[0];
        const float4 f1 = reinterpret_cast<const float4*>(shared)[1];
        const __half2 h0 = __floats2half2_rn(f0.x, f0.y);
        const __half2 h1 = __floats2half2_rn(f0.z, f0.w);
        const __half2 h2 = __floats2half2_rn(f1.x, f1.y);
        const __half2 h3 = __floats2half2_rn(f1.z, f1.w);
        uint4 word;
        word.x = *reinterpret_cast<const uint32_t*>(&h0);
        word.y = *reinterpret_cast<const uint32_t*>(&h1);
        word.z = *reinterpret_cast<const uint32_t*>(&h2);
        word.w = *reinterpret_cast<const uint32_t*>(&h3);
        return word;
    }
#endif
    constexpr int kElements = static_cast<int>(sizeof(uint4) / sizeof(T));
    constexpr int kSharedWords = static_cast<int>(kElements * sizeof(AccT) / sizeof(uint4));
    alignas(sizeof(uint4)) AccT widened[kElements];
    for (int w = 0; w < kSharedWords; ++w)
        reinterpret_cast<uint4*>(widened)[w] = reinterpret_cast<const uint4*>(shared)[w];
    uint4 word;
    T* elements = reinterpret_cast<T*>(&word);
    for (int e = 0; e < kElements; ++e) elements[e] = static_cast<T>(widened[e]);
    return word;
}

template <typename AccT>
static SD_DEVICE SD_INLINE AccT gatedDeltaCombineParts(AccT partRoot) {
    for (int offset = 1; offset < kGdrParts; offset <<= 1) {
        partRoot = reproducible::add<AccT>(partRoot, __shfl_xor_sync(0xffffffff, partRoot, offset));
    }
    return partRoot;
}

// One timestep for the lane owning rows [part * partRows, +partRows) of tile
// column c; `column` addresses the lane's first row, rows are columnsPerBlock
// apart. Every lane of the block runs every step (full-warp shuffles).
template <typename T>
static SD_DEVICE void gatedDeltaRuleSplitStep(
    const T* __restrict__ v, const T* __restrict__ betaArr, const T* __restrict__ gateArr,
    const T* __restrict__ dtBias, const LongType dtBiasS0,
    const T* __restrict__ ssmA, const LongType ssmAS0,
    const T* __restrict__ q, const T* __restrict__ k,
    typename simdOps::AggregateType<T>::type* column, const LongType columnsPerBlock,
    const LongType partRows, const int part, const LongType dv,
    typename simdOps::AggregateType<T>::type& expGateShared,
    typename simdOps::AggregateType<T>::type& betaShared,
    typename simdOps::AggregateType<T>::type* __restrict__ kShared,
    typename simdOps::AggregateType<T>::type* __restrict__ qShared,
    typename simdOps::AggregateType<T>::type* __restrict__ kWarpSum,
    typename simdOps::AggregateType<T>::type* __restrict__ qWarpSum,
    T* __restrict__ out, T* __restrict__ prefixOut, const LongType prefixW,
    const LongType b, const LongType h, const LongType B, const LongType H,
    const LongType D_k, const LongType D_v, const LongType t, const bool updateState,
    const LongType qkGroup, const LongType qS0, const LongType qS1, const LongType qS2, const LongType qS3,
    const LongType kS0, const LongType kS1, const LongType kS2, const LongType kS3,
    const LongType vS0, const LongType vS1, const LongType vS2, const LongType vS3,
    const LongType bS0, const LongType bS1, const LongType bS2,
    const LongType gS0, const LongType gS1, const LongType gS2,
    const LongType oS0, const LongType oS1, const LongType oS2, const LongType oS3,
    const double qkNormEps, const double qNormScale, const double kNormScale) {
    using AccT = typename simdOps::AggregateType<T>::type;
    const bool qkNormActive = qkNormEps >= 0.0;

    if (threadIdx.x == 0) {
        expGateShared = updateState
            ? reproducible::exp<AccT>(gatedDeltaLoadGate<T, AccT>(
                  gateArr, b * gS0 + t * gS1 + h * gS2, dtBias, dtBiasS0, ssmA, ssmAS0, h))
            : static_cast<AccT>(1);
        betaShared = updateState
            ? gatedDeltaLoadBeta<T, AccT>(betaArr, b * bS0 + t * bS1 + h * bS2, ssmA != nullptr)
            : static_cast<AccT>(0);
    }
    const LongType kBase = b * kS0 + t * kS1 + (h / qkGroup) * kS2;
    const LongType qBase = b * qS0 + t * qS1 + (h / qkGroup) * qS2;
    AccT kSq = static_cast<AccT>(0);
    AccT qSq = static_cast<AccT>(0);
    for (LongType dk = threadIdx.x; dk < D_k; dk += blockDim.x) {
        if (updateState) {
            const AccT kv = static_cast<AccT>(k[kBase + dk * kS3]);
            kShared[dk] = kv;
            if (qkNormActive) kSq = reproducible::add<AccT>(kSq, reproducible::multiply<AccT>(kv, kv));
        }
        const AccT qv = static_cast<AccT>(q[qBase + dk * qS3]);
        qShared[dk] = qv;
        if (qkNormActive) qSq = reproducible::add<AccT>(qSq, reproducible::multiply<AccT>(qv, qv));
    }
    if (qkNormActive) {
        for (int off = 16; off > 0; off >>= 1) {
            kSq = reproducible::add<AccT>(kSq, __shfl_down_sync(0xffffffffu, kSq, off));
            qSq = reproducible::add<AccT>(qSq, __shfl_down_sync(0xffffffffu, qSq, off));
        }
        if ((threadIdx.x & 31u) == 0u) {
            kWarpSum[threadIdx.x >> 5] = kSq;
            qWarpSum[threadIdx.x >> 5] = qSq;
        }
    }
    __syncthreads();
    const AccT expGate = expGateShared;
    const LongType firstRow = part * partRows;
    const unsigned int nWarps = (blockDim.x + 31u) >> 5;
    const AccT kInv = (qkNormActive && updateState)
        ? gatedDeltaReduceWarpSumsAndInv<AccT>(kWarpSum, nWarps, D_k,
              static_cast<AccT>(qkNormEps), static_cast<AccT>(kNormScale))
        : static_cast<AccT>(1);
    const AccT qInv = qkNormActive
        ? gatedDeltaReduceWarpSumsAndInv<AccT>(qWarpSum, nWarps, D_k,
              static_cast<AccT>(qkNormEps), static_cast<AccT>(qNormScale))
        : static_cast<AccT>(1);

    if (updateState) {
        const AccT betaValue = betaShared;
        const AccT rawPred = gatedDeltaCombineParts<AccT>(gatedDeltaCudaReproducibleDot<AccT, AccT>(
            column, columnsPerBlock, kShared + firstRow, 1, partRows));
        const AccT prediction = qkNormActive ? reproducible::multiply<AccT>(rawPred, kInv) : rawPred;
        const AccT delta = reproducible::subtract<AccT>(
            static_cast<AccT>(v[b * vS0 + t * vS1 + h * vS2 + dv * vS3]),
            reproducible::multiply<AccT>(expGate, prediction));
        const AccT betaDelta = reproducible::multiply<AccT>(betaValue, delta);
        const AccT betaDeltaK = qkNormActive ? reproducible::multiply<AccT>(betaDelta, kInv) : betaDelta;
        // Prefix checkpoint: state AFTER consuming input t, written from the
        // unrounded working accumulator (never re-fed into later steps).
        T* prefixColumn = prefixOut != nullptr && t < prefixW
            ? prefixOut + ((t * B + b) * H + h) * D_k * D_v + firstRow * D_v + dv
            : nullptr;
        for (LongType r = 0; r < partRows; ++r) {
            const AccT updated = reproducible::add<AccT>(
                reproducible::multiply<AccT>(expGate, column[r * columnsPerBlock]),
                reproducible::multiply<AccT>(betaDeltaK, kShared[firstRow + r]));
            column[r * columnsPerBlock] = updated;
            if (prefixColumn != nullptr) prefixColumn[r * D_v] = static_cast<T>(updated);
        }
    }

    const AccT rawOut = gatedDeltaCombineParts<AccT>(gatedDeltaCudaReproducibleDot<AccT, AccT>(
        column, columnsPerBlock, qShared + firstRow, 1, partRows));
    const AccT outputValue = qkNormActive ? reproducible::multiply<AccT>(rawOut, qInv) : rawOut;
    if (part == 0) out[b * oS0 + t * oS1 + h * oS2 + dv * oS3] = static_cast<T>(outputValue);
    // The next step's staging overwrites expGateShared, kShared and qShared.
    __syncthreads();
}

// Same contract as gatedDeltaRuleSequenceKernel, with kGdrParts lanes per state
// column. Admission (launcher): D_k a power of two >= kGdrParts, D_v a multiple
// of columnsPerBlock, blockDim == columnsPerBlock * kGdrParts. Shared tile:
// part-major row blocks of [partRows][columnsPerBlock], kGdrPartPad apart.
template <typename T>
SD_KERNEL void gatedDeltaRuleSplitSequenceKernel(
    const T* __restrict__ q,
    const T* __restrict__ k,
    const T* __restrict__ v,
    const T* __restrict__ betaArr,
    const T* __restrict__ gateArr,
    const T* __restrict__ dtBias,
    const LongType dtBiasS0,
    const T* __restrict__ ssmA,
    const LongType ssmAS0,
    const LongType* __restrict__ actualLen,
    const T* stateIn,
    T* stateOut,
    const int32_t* commitFlag,
    T* __restrict__ out,
    T* __restrict__ prefixOut,
    const LongType prefixW,
    const LongType B, const LongType L, const LongType H,
    const LongType D_k, const LongType D_v, const LongType columnsPerBlock,
    const LongType qkGroup, const LongType qS0, const LongType qS1, const LongType qS2, const LongType qS3,
    const LongType kS0, const LongType kS1, const LongType kS2, const LongType kS3,
    const LongType vS0, const LongType vS1, const LongType vS2, const LongType vS3,
    const LongType bS0, const LongType bS1, const LongType bS2,
    const LongType gS0, const LongType gS1, const LongType gS2,
    const LongType oS0, const LongType oS1, const LongType oS2, const LongType oS3,
    const double qkNormEps, const double qNormScale, const double kNormScale) {

    using AccT = typename simdOps::AggregateType<T>::type;

    const LongType tiles = D_v / columnsPerBlock;
    const LongType bh = blockIdx.x / tiles;
    if (bh >= B * H) return;
    const LongType dvBegin = (blockIdx.x % tiles) * columnsPerBlock;
    const LongType b = bh / H;
    const LongType h = bh % H;
    const LongType partRows = D_k / kGdrParts;
    const LongType partStride = partRows * columnsPerBlock + kGdrPartPad;

    extern __shared__ SD_ALIGN32 unsigned char gatedDeltaSharedStorage[];
    AccT* tileState = reinterpret_cast<AccT*>(gatedDeltaSharedStorage);
    AccT* kShared = tileState + kGdrParts * partStride;  // [D_k]
    AccT* qShared = kShared + D_k;                       // [D_k]
    const LongType headOffset = (b * H + h) * D_k * D_v;
    __shared__ AccT expGateShared;
    __shared__ AccT betaShared;
    __shared__ AccT kWarpSum[32];
    __shared__ AccT qWarpSum[32];

    const int part = static_cast<int>(threadIdx.x % kGdrParts);
    const LongType c = threadIdx.x / kGdrParts;
    const LongType dv = dvBegin + c;
    const LongType firstRow = part * partRows;
    AccT* column = tileState + part * partStride + c;

    // Word copies need 16-byte aligned state rows (base pointers and the D_v
    // pitch) and a tile of whole words. Each thread then owns one word column
    // of the tile and every rowStep-th row (blockDim is a whole number of tile
    // rows' words). Tile coordinates fit in int (D_k <= GDR_CUDA_MAX_HEAD_DIM,
    // the tile fits in shared memory).
    constexpr int kWordElements = static_cast<int>(sizeof(uint4) / sizeof(T));
    const bool wordTile = columnsPerBlock % kWordElements == 0 &&
                          (D_v * static_cast<LongType>(sizeof(T))) % static_cast<LongType>(sizeof(uint4)) == 0 &&
                          ((reinterpret_cast<uintptr_t>(stateIn) | reinterpret_cast<uintptr_t>(stateOut)) %
                           sizeof(uint4)) == 0;
    const int tileRows = static_cast<int>(D_k);
    const int tilePartRows = static_cast<int>(partRows);
    const int tileColumns = static_cast<int>(columnsPerBlock);
    const int rowWords = tileColumns / kWordElements;
    const int wordColumn = wordTile ? static_cast<int>(threadIdx.x) % rowWords * kWordElements : 0;
    const int wordRow = wordTile ? static_cast<int>(threadIdx.x) / rowWords : 0;
    const int rowStep = wordTile ? static_cast<int>(blockDim.x) / rowWords : 0;
    // Tile row `row` in shared memory: part-major row blocks kGdrPartPad apart.
    auto sharedRow = [&](int row) -> AccT* {
        return tileState + row * tileColumns + row / tilePartRows * kGdrPartPad;
    };

    // stateIn may be stateOut (in place): the whole tile is read before any of
    // it is written (the steps' barriers, or the one before the store, order
    // the reads first), and blocks own disjoint tiles. Loads are batched so
    // each thread keeps several in flight.
    if (wordTile) {
        for (int rowBase = wordRow; rowBase < tileRows; rowBase += kGdrWordBatch * rowStep) {
            uint4 words[kGdrWordBatch];
            for (int i = 0; i < kGdrWordBatch; ++i) {
                const int row = rowBase + i * rowStep;
                if (row >= tileRows) continue;
                words[i] = stateIn != nullptr
                    ? *reinterpret_cast<const uint4*>(stateIn + headOffset + row * D_v + dvBegin + wordColumn)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            for (int i = 0; i < kGdrWordBatch; ++i) {
                const int row = rowBase + i * rowStep;
                if (row < tileRows) gatedDeltaStoreSharedWord<T>(words[i], sharedRow(row) + wordColumn);
            }
        }
    } else {
        for (LongType rBase = 0; rBase < partRows; rBase += kGdrRowBatch) {
            AccT rows[kGdrRowBatch];
            for (int r = 0; r < kGdrRowBatch; ++r) {
                const LongType row = rBase + r;
                rows[r] = stateIn != nullptr && row < partRows
                    ? static_cast<AccT>(stateIn[headOffset + (firstRow + row) * D_v + dv])
                    : static_cast<AccT>(0);
            }
            for (int r = 0; r < kGdrRowBatch; ++r) {
                if (rBase + r < partRows) column[(rBase + r) * columnsPerBlock] = rows[r];
            }
        }
    }

    const LongType effectiveLen = gatedDeltaEffectiveLength(actualLen, L);
    for (LongType t = 0; t < L; ++t) {
        gatedDeltaRuleSplitStep<T>(v, betaArr, gateArr, dtBias, dtBiasS0, ssmA, ssmAS0, q, k,
                                   column, columnsPerBlock, partRows, part, dv,
                                   expGateShared, betaShared, kShared, qShared, kWarpSum, qWarpSum, out,
                                   t + 1 < effectiveLen ? prefixOut : nullptr, prefixW,
                                   b, h, B, H, D_k, D_v, t, t < effectiveLen,
                                   qkGroup, qS0, qS1, qS2, qS3, kS0, kS1, kS2, kS3, vS0, vS1, vS2, vS3,
                                   bS0, bS1, bS2, gS0, gS1, gS2, oS0, oS1, oS2, oS3,
                                   qkNormEps, qNormScale, kNormScale);
    }

    T* stateTarget = gatedDeltaStateTarget(stateIn, stateOut, commitFlag);
    if (wordTile) {
        // Words gather rows that other lanes wrote.
        __syncthreads();
        for (int row = wordRow; row < tileRows; row += rowStep) {
            *reinterpret_cast<uint4*>(stateTarget + headOffset + row * D_v + dvBegin + wordColumn) =
                gatedDeltaLoadSharedWord<T>(sharedRow(row) + wordColumn);
        }
        return;
    }
    // Each lane stores only the rows it owns and wrote.
    for (LongType r = 0; r < partRows; ++r) {
        stateTarget[headOffset + (firstRow + r) * D_v + dv] = static_cast<T>(column[r * columnsPerBlock]);
    }
}

// Register-resident split-row fast path (Parts=16 for D_k in {128, 256}, Parts=8 for D_k=64):
// Keeps each lane's PartRows state elements in registers across all L timesteps
// (zero shared-memory state traffic during dot/update/dot), uses coalesced uint4
// staging through T-typed shared memory (halving smem vs AccT for BF16/FP16 and
// using direct LDS.128/STS.128) for stateIn, prefixOut (streaming __stcs to avoid
// evicting L2 weights), and stateTarget, double-buffers k/q/expGate across steps to
// cut barriers, and targets >= 2*smCount blocks for 8+ warps/SM occupancy.
// Arithmetic is a complete balanced pairwise binary subtree per lane + left-to-right
// butterfly combine, bit-identical to gatedDeltaCudaReproducibleDot.
static constexpr int kGdrRegParts = 8;
// 16B-aligned per-part padding in elements of T (8 for BF16/FP16, 4 for FP32, 2 for FP64).
template <typename T>
static constexpr LongType kGdrRegTilePadElems = static_cast<LongType>(sizeof(uint4) / sizeof(T));

template <typename T>
static SD_HOST_DEVICE SD_INLINE size_t gdrSplitRegTileBytes(int parts, int partRows, LongType columns) {
    const LongType partStride = static_cast<LongType>(partRows) * columns + kGdrRegTilePadElems<T>;
    const size_t raw = static_cast<size_t>(2 * parts) * static_cast<size_t>(partStride) * sizeof(T);
    return (raw + 31ULL) & ~31ULL;
}

template <typename AccT, int PartRows>
static SD_DEVICE SD_INLINE AccT gatedDeltaCudaReproducibleDotStatic(
    const AccT* __restrict__ state, const AccT* __restrict__ vec) {
    static_assert(PartRows > 0 && (PartRows & (PartRows - 1)) == 0, "PartRows must be a power of two");
    AccT tree[PartRows];
    #pragma unroll
    for (int i = 0; i < PartRows; ++i) {
        tree[i] = reproducible::multiply<AccT>(state[i], vec[i]);
    }
    #pragma unroll
    for (int stride = PartRows >> 1; stride >= 1; stride >>= 1) {
        #pragma unroll
        for (int i = 0; i < stride; ++i) {
            tree[i] = reproducible::add<AccT>(tree[2 * i], tree[2 * i + 1]);
        }
    }
    return tree[0];
}

template <typename AccT, int Parts>
static SD_DEVICE SD_INLINE AccT gatedDeltaCombinePartsExact(AccT partRoot, int part) {
    #pragma unroll
    for (int offset = 1; offset < Parts; offset <<= 1) {
        const AccT other = __shfl_xor_sync(0xffffffff, partRoot, offset);
        partRoot = (part & offset)
            ? reproducible::add<AccT>(other, partRoot)
            : reproducible::add<AccT>(partRoot, other);
    }
    return partRoot;
}

static SD_DEVICE SD_INLINE void gatedDeltaStreamStoreWord(void* dst, const uint4 w) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(dst), "r"(w.x), "r"(w.y), "r"(w.z), "r"(w.w)
                 : "memory");
#else
    *reinterpret_cast<uint4*>(dst) = w;
#endif
}

template <typename AccT, int kDepth>
static SD_DEVICE SD_INLINE AccT gatedDeltaReduceWarpSumsAndInvFast(
    const AccT* __restrict__ warpSums, unsigned int activeWarps,
    AccT eps, AccT scale) {
    constexpr unsigned int kMaxWarps = static_cast<unsigned int>((kDepth + 31) >> 5);
    AccT total = static_cast<AccT>(0);
    #pragma unroll
    for (unsigned int w = 0; w < kMaxWarps; ++w) {
        if (w < activeWarps) {
            total = reproducible::add<AccT>(total, warpSums[w]);
        }
    }
    constexpr AccT invDepth = static_cast<AccT>(1.0 / static_cast<double>(kDepth));
    const AccT meanSqPlusEps = reproducible::add<AccT>(reproducible::multiply<AccT>(total, invDepth), eps);
    if constexpr (sizeof(AccT) == sizeof(float)) {
        return reproducible::multiply<AccT>(scale, static_cast<AccT>(rsqrtf(static_cast<float>(meanSqPlusEps))));
    } else {
        const AccT rms = sd::math::sd_sqrt<AccT, AccT>(meanSqPlusEps);
        return reproducible::multiply<AccT>(scale, reproducible::divide<AccT>(static_cast<AccT>(1), rms));
    }
}

template <typename T, int Parts, int PartRows, bool FusedQkNorm>
SD_KERNEL __launch_bounds__(512, 2) void gatedDeltaRuleSplitRegKernel(
    const T* __restrict__ q,
    const T* __restrict__ k,
    const T* __restrict__ v,
    const T* __restrict__ betaArr,
    const T* __restrict__ gateArr,
    const T* __restrict__ dtBias,
    const LongType dtBiasS0,
    const T* __restrict__ ssmA,
    const LongType ssmAS0,
    const LongType* __restrict__ actualLen,
    const T* stateIn,
    T* stateOut,
    const int32_t* commitFlag,
    T* __restrict__ out,
    T* __restrict__ prefixOut,
    const LongType prefixW,
    const LongType B, const LongType L, const LongType H,
    const LongType D_v, const LongType columnsPerBlock,
    const LongType qkGroup, const LongType qS0, const LongType qS1, const LongType qS2, const LongType qS3,
    const LongType kS0, const LongType kS1, const LongType kS2, const LongType kS3,
    const LongType vS0, const LongType vS1, const LongType vS2, const LongType vS3,
    const LongType bS0, const LongType bS1, const LongType bS2,
    const LongType gS0, const LongType gS1, const LongType gS2,
    const LongType oS0, const LongType oS1, const LongType oS2, const LongType oS3,
    const typename simdOps::AggregateType<T>::type qkNormEps,
    const typename simdOps::AggregateType<T>::type qNormScale,
    const typename simdOps::AggregateType<T>::type kNormScale) {

    using AccT = typename simdOps::AggregateType<T>::type;
    constexpr int kDepth = Parts * PartRows;
    constexpr unsigned int kDepthWarps = static_cast<unsigned int>((kDepth + 31) >> 5);

    const int tiles = static_cast<int>(D_v / columnsPerBlock);
    const int bh = static_cast<int>(blockIdx.x) / tiles;
    if (bh >= static_cast<int>(B * H)) return;
    const int dvBegin = (static_cast<int>(blockIdx.x) % tiles) * static_cast<int>(columnsPerBlock);
    const int b = bh / static_cast<int>(H);
    const int h = bh % static_cast<int>(H);
    const int partStride = PartRows * static_cast<int>(columnsPerBlock) + static_cast<int>(kGdrRegTilePadElems<T>);

    extern __shared__ SD_ALIGN32 unsigned char gatedDeltaSharedStorage[];
    T* tileState = reinterpret_cast<T*>(gatedDeltaSharedStorage);
    const int tilePlaneElems = Parts * partStride;
    AccT* const sharedKVBase = reinterpret_cast<AccT*>(
        gatedDeltaSharedStorage + gdrSplitRegTileBytes<T>(Parts, PartRows, columnsPerBlock));
    const LongType headOffset = static_cast<LongType>(bh) * kDepth * D_v;
    constexpr int kMaxPrestageSteps = 16;
    __shared__ AccT expGateShared[kMaxPrestageSteps];
    __shared__ AccT betaShared[kMaxPrestageSteps];
    __shared__ AccT kInvShared[kMaxPrestageSteps];
    __shared__ AccT qInvShared[kMaxPrestageSteps];
    const unsigned int nWarps = (blockDim.x + 31u) >> 5;
    const unsigned int warpId = threadIdx.x >> 5;
    const unsigned int laneId = threadIdx.x & 31u;

    const int part = static_cast<int>(threadIdx.x % Parts);
    const int c = static_cast<int>(threadIdx.x / Parts);
    const int dv = dvBegin + c;
    const int firstRow = part * PartRows;
    auto tilePlane = [&](int slot) -> T* {
        return tileState + slot * tilePlaneElems;
    };
    auto columnSlot = [&](int slot) -> T* {
        return tilePlane(slot) + part * partStride + c;
    };

    constexpr int kWordElements = static_cast<int>(sizeof(uint4) / sizeof(T));
    const bool wordTile = columnsPerBlock % kWordElements == 0 &&
                          (D_v * static_cast<LongType>(sizeof(T))) % static_cast<LongType>(sizeof(uint4)) == 0 &&
                          ((reinterpret_cast<uintptr_t>(stateIn) | reinterpret_cast<uintptr_t>(stateOut)) %
                           sizeof(uint4)) == 0;
    const bool prefixWordAligned = wordTile && prefixOut != nullptr &&
                                   (reinterpret_cast<uintptr_t>(prefixOut) % sizeof(uint4)) == 0;
    const int tileColumns = static_cast<int>(columnsPerBlock);
    const int rowWords = tileColumns / kWordElements;
    const int wordColumn = wordTile ? (static_cast<int>(threadIdx.x) % rowWords) * kWordElements : 0;
    const int wordRow = wordTile ? static_cast<int>(threadIdx.x) / rowWords : 0;
    const int rowStep = wordTile ? static_cast<int>(blockDim.x) / rowWords : 0;
    auto sharedRowSlot = [&](int slot, int row) -> T* {
        return tilePlane(slot) + row * tileColumns + (row / PartRows) * static_cast<int>(kGdrRegTilePadElems<T>);
    };

    const LongType effectiveLen = gatedDeltaEffectiveLength(actualLen, L);
    // Compact rank-1 log mode (*commitFlag == 2, FLOAT, non-null prefixOut):
    // Speculative verification reads stateIn read-only and records only the tiny
    // per-step rank-1 update vectors (expGate, raw k[D_k], scaledBetaDelta[D_v])
    // into prefixOut (~250 KB/layer instead of 12.6 MB prefix checkpoints + 3.14 MB
    // stateOut write), then post-accept replays consumedCount rank-1 updates in-place
    // onto stateIn with bit-identical reproducible::add/multiply arithmetic.
    const bool rank1Mode = std::is_same<T, float>::value
        && commitFlag != nullptr && *commitFlag == 2 && prefixOut != nullptr;
    // Adapted from mavizao/napkin gdn_blocos.h multi-warp batched pre-staging:
    // Whenever tilePlane(1) is unused during the step loop (rank1Mode OR prefixOut == nullptr),
    // stage batches of up to kMaxPrestageSteps (16) steps in parallel across all warps into
    // tilePlane(1) — overlapping batch 0 with cp.async stateIn load and eliminating 85-100%
    // of CTA barriers across medium-length prefill / follow-up / spec-verify windows (L=2..63)
    // while preserving 0-ULP bit-identical arithmetic.
    const int maxStepsFitInPlane1 =
        (wordTile && (rank1Mode || prefixOut == nullptr))
            ? static_cast<int>((static_cast<size_t>(tilePlaneElems) * sizeof(T)) /
                               (static_cast<size_t>(2 * kDepth) * sizeof(AccT)))
            : 0;
    const int prestageBatchSize =
        (maxStepsFitInPlane1 >= 2 && L > 1)
            ? (maxStepsFitInPlane1 < kMaxPrestageSteps
                   ? (maxStepsFitInPlane1 < static_cast<int>(L) ? maxStepsFitInPlane1 : static_cast<int>(L))
                   : (kMaxPrestageSteps < static_cast<int>(L) ? kMaxPrestageSteps : static_cast<int>(L)))
            : 0;
    const bool batchedPrestage = (prestageBatchSize >= 2);
    AccT* const kvBase = batchedPrestage ? reinterpret_cast<AccT*>(tilePlane(1)) : sharedKVBase;
    auto kStepSlot = [&](int slot) -> AccT* {
        return kvBase + static_cast<LongType>(slot) * (2 * kDepth);
    };
    auto qStepSlot = [&](int slot) -> AccT* {
        return kvBase + static_cast<LongType>(slot) * (2 * kDepth) + kDepth;
    };
    const int qkHead = h / static_cast<int>(qkGroup);
    const T* const qHeadBase = q + static_cast<LongType>(b) * qS0 + static_cast<LongType>(qkHead) * qS2;
    const T* const kHeadBase = k + static_cast<LongType>(b) * kS0 + static_cast<LongType>(qkHead) * kS2;
    const T* const vHeadBase = v + static_cast<LongType>(b) * vS0 + static_cast<LongType>(h) * vS2 +
                               static_cast<LongType>(dv) * vS3;
    T* const oHeadBase = out + static_cast<LongType>(b) * oS0 + static_cast<LongType>(h) * oS2 +
                         static_cast<LongType>(dv) * oS3;

    // Stage one step with a single warp (32 lanes) in exact 32-lane-chunk order,
    // computing kInvShared/qInvShared once per step so the recurrence loop reads
    // precomputed scalars (0 rsqrtf, 0 stack spills).
    auto stageOneStepWarp = [&](LongType step, int slot) {
        const bool stepUpdates = step < effectiveLen;
        if (laneId == 0) {
            expGateShared[slot] = stepUpdates
                ? reproducible::exp<AccT>(gatedDeltaLoadGate<T, AccT>(
                      gateArr, b * gS0 + step * gS1 + h * gS2, dtBias, dtBiasS0, ssmA, ssmAS0, h))
                : static_cast<AccT>(1);
            betaShared[slot] = stepUpdates
                ? gatedDeltaLoadBeta<T, AccT>(
                      betaArr, b * bS0 + step * bS1 + h * bS2, ssmA != nullptr)
                : static_cast<AccT>(0);
        }
        const T* const kStepPtr = kHeadBase + step * kS1;
        const T* const qStepPtr = qHeadBase + step * qS1;
        AccT* kDst = kStepSlot(slot);
        AccT* qDst = qStepSlot(slot);
        AccT kTotal = static_cast<AccT>(0);
        AccT qTotal = static_cast<AccT>(0);
        #pragma unroll
        for (unsigned int w = 0; w < kDepthWarps; ++w) {
            const int dk = static_cast<int>((w << 5) | laneId);
            AccT kSq = static_cast<AccT>(0);
            AccT qSq = static_cast<AccT>(0);
            if (dk < kDepth) {
                if (stepUpdates) {
                    const AccT kv = static_cast<AccT>(kStepPtr[dk * kS3]);
                    kDst[dk] = kv;
                    if constexpr (FusedQkNorm) kSq = reproducible::multiply<AccT>(kv, kv);
                }
                const AccT qv = static_cast<AccT>(qStepPtr[dk * qS3]);
                qDst[dk] = qv;
                if constexpr (FusedQkNorm) qSq = reproducible::multiply<AccT>(qv, qv);
            }
            if constexpr (FusedQkNorm) {
                #pragma unroll
                for (unsigned int offset = 16; offset > 0; offset >>= 1) {
                    kSq = reproducible::add<AccT>(kSq, __shfl_down_sync(0xffffffffu, kSq, offset));
                    qSq = reproducible::add<AccT>(qSq, __shfl_down_sync(0xffffffffu, qSq, offset));
                }
                if (laneId == 0) {
                    kTotal = reproducible::add<AccT>(kTotal, kSq);
                    qTotal = reproducible::add<AccT>(qTotal, qSq);
                }
            }
        }
        if constexpr (FusedQkNorm) {
            if (laneId == 0) {
                constexpr AccT kInvDepth = static_cast<AccT>(1.0 / static_cast<double>(kDepth));
                const AccT kMean = reproducible::add<AccT>(reproducible::multiply<AccT>(kTotal, kInvDepth), qkNormEps);
                const AccT qMean = reproducible::add<AccT>(reproducible::multiply<AccT>(qTotal, kInvDepth), qkNormEps);
                if constexpr (sizeof(AccT) == sizeof(float)) {
                    kInvShared[slot] = reproducible::multiply<AccT>(
                        kNormScale, static_cast<AccT>(rsqrtf(static_cast<float>(kMean))));
                    qInvShared[slot] = reproducible::multiply<AccT>(
                        qNormScale, static_cast<AccT>(rsqrtf(static_cast<float>(qMean))));
                } else {
                    kInvShared[slot] = reproducible::multiply<AccT>(
                        kNormScale, reproducible::divide<AccT>(static_cast<AccT>(1), sd::math::sd_sqrt<AccT, AccT>(kMean)));
                    qInvShared[slot] = reproducible::multiply<AccT>(
                        qNormScale, reproducible::divide<AccT>(static_cast<AccT>(1), sd::math::sd_sqrt<AccT, AccT>(qMean)));
                }
            }
        }
    };
    auto stageStepInputs = [&](LongType step, int slot) {
        if (warpId == 0) {
            stageOneStepWarp(step, slot);
        }
    };

    const bool loadStateViaShared = wordTile && stateIn != nullptr;
    if (loadStateViaShared) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        // Stream stateIn directly from L2/DRAM into tilePlane(0) via cp.async.cg while all
        // warps simultaneously stage step inputs (q/k/gate/beta/norm sums) in parallel.
        for (int row = wordRow; row < kDepth; row += rowStep) {
            const uint32_t smemAddr = static_cast<uint32_t>(
                __cvta_generic_to_shared(sharedRowSlot(0, row) + wordColumn));
            const void* gmemPtr =
                stateIn + headOffset + static_cast<LongType>(row) * D_v + dvBegin + wordColumn;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smemAddr), "l"(gmemPtr));
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#else
        static constexpr int kGdrRegWordBatch = 2;
        for (int rowBase = wordRow; rowBase < kDepth; rowBase += kGdrRegWordBatch * rowStep) {
            uint4 words[kGdrRegWordBatch];
            #pragma unroll
            for (int i = 0; i < kGdrRegWordBatch; ++i) {
                const int row = rowBase + i * rowStep;
                if (row < kDepth) {
                    words[i] = *reinterpret_cast<const uint4*>(
                        stateIn + headOffset + static_cast<LongType>(row) * D_v + dvBegin + wordColumn);
                }
            }
            #pragma unroll
            for (int i = 0; i < kGdrRegWordBatch; ++i) {
                const int row = rowBase + i * rowStep;
                if (row < kDepth) {
                    *reinterpret_cast<uint4*>(sharedRowSlot(0, row) + wordColumn) = words[i];
                }
            }
        }
#endif
    }

    if (batchedPrestage) {
        // Stage batch 0 (prestageBatchSize steps) in parallel (1 warp per step) while cp.async streams stateIn.
        for (int step = static_cast<int>(warpId); step < prestageBatchSize;
             step += static_cast<int>(nWarps)) {
            stageOneStepWarp(static_cast<LongType>(step), step);
        }
    } else if (L > 0) {
        stageStepInputs(0, 0);
    }
    if (loadStateViaShared) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
    }
    if (loadStateViaShared || L > 0) {
        __syncthreads();
    }

    AccT regCol[PartRows];
    int tileSlot = 0;
    if (loadStateViaShared) {
        const T* const initCol = columnSlot(0);
        #pragma unroll
        for (int r = 0; r < PartRows; ++r) {
            regCol[r] = static_cast<AccT>(initCol[r * tileColumns]);
        }
    } else if (stateIn != nullptr) {
        #pragma unroll
        for (int r = 0; r < PartRows; ++r) {
            regCol[r] = static_cast<AccT>(
                stateIn[headOffset + static_cast<LongType>(firstRow + r) * D_v + dv]);
        }
    } else {
        #pragma unroll
        for (int r = 0; r < PartRows; ++r) {
            regCol[r] = static_cast<AccT>(0);
        }
    }

    #pragma unroll 1
    for (LongType t = 0; t < L; ++t) {
        const int curSlot = batchedPrestage ? static_cast<int>(t % prestageBatchSize) : static_cast<int>(t & 1);
        const bool updateState = t < effectiveLen;
        const AccT expGate = expGateShared[curSlot];
        const AccT* kPart = kStepSlot(curSlot) + firstRow;
        const AccT* qPart = qStepSlot(curSlot) + firstRow;

        if (updateState) {
            const AccT betaValue = betaShared[curSlot];
            const AccT rawPred = gatedDeltaCombinePartsExact<AccT, Parts>(
                gatedDeltaCudaReproducibleDotStatic<AccT, PartRows>(regCol, kPart), part);
            AccT prediction = rawPred;
            AccT kInv = static_cast<AccT>(1);
            if constexpr (FusedQkNorm) {
                kInv = kInvShared[curSlot];
                prediction = reproducible::multiply<AccT>(rawPred, kInv);
            }
            const AccT delta = reproducible::subtract<AccT>(
                static_cast<AccT>(vHeadBase[t * vS1]),
                reproducible::multiply<AccT>(expGate, prediction));
            const AccT betaDelta = reproducible::multiply<AccT>(betaValue, delta);
            const AccT scaledBetaDelta = FusedQkNorm ? reproducible::multiply<AccT>(betaDelta, kInv) : betaDelta;
            #pragma unroll
            for (int r = 0; r < PartRows; ++r) {
                regCol[r] = reproducible::add<AccT>(
                    reproducible::multiply<AccT>(expGate, regCol[r]),
                    reproducible::multiply<AccT>(scaledBetaDelta, kPart[r]));
            }
            if (rank1Mode) {
                const LongType recordFloats = (1 + kDepth + D_v + 3) & ~static_cast<LongType>(3);
                const LongType recBase = ((t * B + b) * H + h) * recordFloats;
                if (dvBegin == 0) {
                    if (threadIdx.x == 0) {
                        prefixOut[recBase] = static_cast<T>(expGate);
                    }
                    for (unsigned int dk = threadIdx.x; dk < static_cast<unsigned int>(kDepth); dk += blockDim.x) {
                        prefixOut[recBase + 1 + dk] = static_cast<T>(kStepSlot(curSlot)[dk]);
                    }
                }
                if (part == 0) {
                    prefixOut[recBase + 1 + kDepth + dv] = static_cast<T>(scaledBetaDelta);
                }
            }
        }

        const AccT rawOut = gatedDeltaCombinePartsExact<AccT, Parts>(
            gatedDeltaCudaReproducibleDotStatic<AccT, PartRows>(regCol, qPart), part);
        AccT outputValue = rawOut;
        if constexpr (FusedQkNorm) {
            outputValue = reproducible::multiply<AccT>(rawOut, qInvShared[curSlot]);
        }
        if (part == 0) {
            oHeadBase[t * oS1] = static_cast<T>(outputValue);
        }

        bool stagedNext = false;
        if (!rank1Mode && updateState && prefixOut != nullptr && t + 1 < effectiveLen && t < prefixW) {
            const LongType prefixHeadOffset = ((t * B + b) * H + h) * kDepth * D_v;
            if (prefixWordAligned) {
                tileSlot ^= 1;
                T* const dstCol = columnSlot(tileSlot);
                #pragma unroll
                for (int r = 0; r < PartRows; ++r) {
                    dstCol[r * tileColumns] = static_cast<T>(regCol[r]);
                }
                if (t + 1 < L) {
                    stageStepInputs(t + 1, curSlot ^ 1);
                    stagedNext = true;
                }
                __syncthreads();
                for (int row = wordRow; row < kDepth; row += rowStep) {
                    gatedDeltaStreamStoreWord(
                        prefixOut + prefixHeadOffset + static_cast<LongType>(row) * D_v + dvBegin + wordColumn,
                        *reinterpret_cast<const uint4*>(sharedRowSlot(tileSlot, row) + wordColumn));
                }
            } else {
                T* prefixColumn = prefixOut + prefixHeadOffset + static_cast<LongType>(firstRow) * D_v + dv;
                #pragma unroll
                for (int r = 0; r < PartRows; ++r) {
                    prefixColumn[static_cast<LongType>(r) * D_v] = static_cast<T>(regCol[r]);
                }
            }
        }

        if (batchedPrestage) {
            if (t + 1 < L && ((t + 1) % prestageBatchSize) == 0) {
                __syncthreads();
                const LongType batchStart = t + 1;
                const int batchLen = static_cast<int>(
                    (L - batchStart) < prestageBatchSize ? (L - batchStart) : prestageBatchSize);
                for (int s = static_cast<int>(warpId); s < batchLen; s += static_cast<int>(nWarps)) {
                    stageOneStepWarp(batchStart + s, s);
                }
                __syncthreads();
            }
        } else if (t + 1 < L && !stagedNext) {
            stageStepInputs(t + 1, curSlot ^ 1);
            __syncthreads();
        }
    }

    if (rank1Mode) {
        return;
    }

    T* stateTarget = gatedDeltaStateTarget(stateIn, stateOut, commitFlag);
    if (wordTile) {
        if (batchedPrestage) {
            // Ensure all warps finish reading kvBase (tilePlane(1)) before reusing it for final state writeback.
            __syncthreads();
        }
        tileSlot ^= 1;
        T* const dstCol = columnSlot(tileSlot);
        #pragma unroll
        for (int r = 0; r < PartRows; ++r) {
            dstCol[r * tileColumns] = static_cast<T>(regCol[r]);
        }
        __syncthreads();
        for (int row = wordRow; row < kDepth; row += rowStep) {
            gatedDeltaStreamStoreWord(
                stateTarget + headOffset + static_cast<LongType>(row) * D_v + dvBegin + wordColumn,
                *reinterpret_cast<const uint4*>(sharedRowSlot(tileSlot, row) + wordColumn));
        }
        return;
    }
    #pragma unroll
    for (int r = 0; r < PartRows; ++r) {
        stateTarget[headOffset + static_cast<LongType>(firstRow + r) * D_v + dv] = static_cast<T>(regCol[r]);
    }
}

static void gdrDeviceLimits(int deviceId, int& maxSharedMemory, int& smCount) {
    static constexpr int kMaxCachedDevices = 64;
    static std::atomic<int> cachedMaxSmem[kMaxCachedDevices]{};
    static std::atomic<int> cachedSmCount[kMaxCachedDevices]{};
    if (deviceId >= 0 && deviceId < kMaxCachedDevices) {
        const int smem = cachedMaxSmem[deviceId].load(std::memory_order_relaxed);
        const int sms = cachedSmCount[deviceId].load(std::memory_order_relaxed);
        if (smem > 0 && sms > 0) {
            maxSharedMemory = smem;
            smCount = sms;
            return;
        }
    }
    int smem = 0;
    int sms = 0;
    if (cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, deviceId) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, deviceId) != cudaSuccess) {
        THROW_EXCEPTION("gatedDeltaRule: unable to query device limits");
    }
    if (deviceId >= 0 && deviceId < kMaxCachedDevices) {
        cachedMaxSmem[deviceId].store(smem, std::memory_order_relaxed);
        cachedSmCount[deviceId].store(sms, std::memory_order_relaxed);
    }
    maxSharedMemory = smem;
    smCount = sms;
}

template <typename KernelFn>
static void gdrEnsureDynamicSharedMemory(KernelFn kernel, size_t bytes, const char* label) {
    if (bytes <= 48u * 1024u) return;
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(bytes)) != cudaSuccess) {
        THROW_EXCEPTION(label);
    }
}

template <typename KernelFn>
static void gdrKernelLaunchLimits(KernelFn kernel, int maxSharedMemory, unsigned int blockCap,
                                  size_t& maxDynamicShared, unsigned int& effectiveBlockCap) {
    effectiveBlockCap = blockCap;
    maxDynamicShared = maxSharedMemory > 0 ? static_cast<size_t>(maxSharedMemory) : 0u;
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, kernel) == cudaSuccess) {
        if (attr.maxThreadsPerBlock > 0) {
            const unsigned int alignedLimit =
                (static_cast<unsigned int>(attr.maxThreadsPerBlock) / sd::device::WARP_SIZE) * sd::device::WARP_SIZE;
            if (alignedLimit > 0 && alignedLimit < effectiveBlockCap) {
                effectiveBlockCap = alignedLimit;
            }
        }
        if (attr.sharedSizeBytes > 0 && maxDynamicShared > attr.sharedSizeBytes) {
            maxDynamicShared -= attr.sharedSizeBytes;
        } else if (attr.sharedSizeBytes > 0) {
            maxDynamicShared = 0u;
        }
    }
}

template <typename T, int Parts, int PartRows>
static bool tryLaunchGatedDeltaRuleSplitReg(
    const T* q, const T* k, const T* v,
    const T* betaArr, const T* gateArr,
    const T* dtBias, LongType dtBiasS0,
    const T* ssmA, LongType ssmAS0,
    const LongType* actualLen,
    const T* stateIn, T* stateOut, const int32_t* commitFlag, T* out,
    T* prefixOut, LongType prefixW,
    LongType B, LongType L, LongType H, LongType D_v,
    LongType qkGroup, LongType qS0, LongType qS1, LongType qS2, LongType qS3,
    LongType kS0, LongType kS1, LongType kS2, LongType kS3,
    LongType vS0, LongType vS1, LongType vS2, LongType vS3,
    LongType bS0, LongType bS1, LongType bS2,
    LongType gS0, LongType gS1, LongType gS2,
    LongType oS0, LongType oS1, LongType oS2, LongType oS3,
    double qkNormEps, double qNormScale, double kNormScale,
    int maxSharedMemory, int smCount, unsigned int blockCap, cudaStream_t stream) {
    using AccT = typename simdOps::AggregateType<T>::type;
    constexpr LongType kDepth = static_cast<LongType>(Parts) * PartRows;
    constexpr LongType kColumnsPerWarp = sd::device::WARP_SIZE / Parts;
    constexpr LongType kWordElements = static_cast<LongType>(sizeof(uint4) / sizeof(T));
    const bool fusedQkNorm = qkNormEps >= 0.0;
    size_t maxDynamicShared = 0;
    unsigned int effectiveBlockCap = blockCap;
    if (fusedQkNorm) {
        gdrKernelLaunchLimits(gatedDeltaRuleSplitRegKernel<T, Parts, PartRows, true>,
                              maxSharedMemory, blockCap, maxDynamicShared, effectiveBlockCap);
    } else {
        gdrKernelLaunchLimits(gatedDeltaRuleSplitRegKernel<T, Parts, PartRows, false>,
                              maxSharedMemory, blockCap, maxDynamicShared, effectiveBlockCap);
    }
    const LongType maxColumns = static_cast<LongType>(effectiveBlockCap / sd::device::WARP_SIZE) * kColumnsPerWarp;
    auto splitSharedBytes = [&](LongType columns) {
        return gdrSplitRegTileBytes<T>(Parts, PartRows, columns) + static_cast<size_t>(4 * kDepth) * sizeof(AccT);
    };

    // Choose the widest word-aligned column tile that launches >= 2*smCount blocks
    // (2+ concurrent blocks/SM to overlap __syncthreads() and HBM traffic), falling
    // back to >= smCount blocks, then smallest word-aligned or valid tile.
    LongType chosen2xSm = 0;
    LongType chosen1xSm = 0;
    LongType smallestWordAligned = 0;
    LongType smallestValid = 0;
    for (LongType columns = maxColumns; columns >= kColumnsPerWarp; columns -= kColumnsPerWarp) {
        if (D_v % columns != 0 || splitSharedBytes(columns) > maxDynamicShared) continue;
        const bool wordAligned = (columns % kWordElements == 0);
        const LongType blocks = B * H * (D_v / columns);
        if (wordAligned) {
            if (chosen2xSm == 0 && blocks >= static_cast<LongType>(smCount) * 2) {
                chosen2xSm = columns;
            }
            if (chosen1xSm == 0 && blocks >= static_cast<LongType>(smCount)) {
                chosen1xSm = columns;
            }
            smallestWordAligned = columns;
        }
        smallestValid = columns;
    }
    LongType chosenColumns = chosen2xSm != 0 ? chosen2xSm
                           : (chosen1xSm != 0 ? chosen1xSm
                           : (smallestWordAligned != 0 ? smallestWordAligned : smallestValid));
    if (chosenColumns == 0) return false;

    const size_t splitBytes = splitSharedBytes(chosenColumns);
    const unsigned int gridBlocks = static_cast<unsigned int>(B * H * (D_v / chosenColumns));
    const unsigned int blockThreads = static_cast<unsigned int>(chosenColumns * Parts);
    const AccT epsAcc = static_cast<AccT>(qkNormEps);
    const AccT qScaleAcc = static_cast<AccT>(qNormScale);
    const AccT kScaleAcc = static_cast<AccT>(kNormScale);
    if (fusedQkNorm) {
        gdrEnsureDynamicSharedMemory(gatedDeltaRuleSplitRegKernel<T, Parts, PartRows, true>,
                                     splitBytes, "gatedDeltaRuleSplitRegKernel shared-memory opt-in failed");
        gatedDeltaRuleSplitRegKernel<T, Parts, PartRows, true>
            <<<gridBlocks, blockThreads, splitBytes, stream>>>(
                q, k, v, betaArr, gateArr, dtBias, dtBiasS0, ssmA, ssmAS0,
                actualLen, stateIn, stateOut, commitFlag, out,
                prefixOut, prefixW,
                B, L, H, D_v, chosenColumns,
                qkGroup, qS0, qS1, qS2, qS3, kS0, kS1, kS2, kS3,
                vS0, vS1, vS2, vS3, bS0, bS1, bS2,
                gS0, gS1, gS2, oS0, oS1, oS2, oS3,
                epsAcc, qScaleAcc, kScaleAcc);
    } else {
        gdrEnsureDynamicSharedMemory(gatedDeltaRuleSplitRegKernel<T, Parts, PartRows, false>,
                                     splitBytes, "gatedDeltaRuleSplitRegKernel shared-memory opt-in failed");
        gatedDeltaRuleSplitRegKernel<T, Parts, PartRows, false>
            <<<gridBlocks, blockThreads, splitBytes, stream>>>(
                q, k, v, betaArr, gateArr, dtBias, dtBiasS0, ssmA, ssmAS0,
                actualLen, stateIn, stateOut, commitFlag, out,
                prefixOut, prefixW,
                B, L, H, D_v, chosenColumns,
                qkGroup, qS0, qS1, qS2, qS3, kS0, kS1, kS2, kS3,
                vS0, vS1, vS2, vS3, bS0, bS1, bS2,
                gS0, gS1, gS2, oS0, oS1, oS2, oS3,
                epsAcc, qScaleAcc, kScaleAcc);
    }
    DebugHelper::checkGlobalErrorCode("gatedDeltaRuleSplitRegKernel failed");
    return true;
}

template <typename Source, typename Target>
SD_KERNEL void convertStateKernel(
    const Source* __restrict__ src,
    Target* __restrict__ dst,
    const LongType total) {
    const LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        dst[idx] = static_cast<Target>(src[idx]);
    }
}

// Final-state store of the chunked path, with the same in-place commit rule.
template <typename Source, typename Target>
SD_KERNEL void storeStateKernel(
    const Source* __restrict__ src,
    const Target* stateIn,
    Target* stateOut,
    const int32_t* commitFlag,
    const LongType total) {
    Target* dst = gatedDeltaStateTarget(stateIn, stateOut, commitFlag);
    for (LongType idx = blockIdx.x * static_cast<LongType>(blockDim.x) + threadIdx.x; idx < total;
         idx += static_cast<LongType>(gridDim.x) * blockDim.x) {
        dst[idx] = static_cast<Target>(src[idx]);
    }
}

template <typename T>
static void launchGatedDeltaRule(
    const T* q, const T* k, const T* v,
    const T* betaArr, const T* gateArr,
    const T* dtBias, LongType dtBiasS0,
    const T* ssmA, LongType ssmAS0,
    const LongType* actualLen,
    const T* stateIn, T* stateOut, const int32_t* commitFlag, T* out,
    T* prefixOut, LongType prefixW,
    LongType B, LongType L, LongType H, LongType D_k, LongType D_v,
    LongType qkGroup, LongType qS0, LongType qS1, LongType qS2, LongType qS3,
    LongType kS0, LongType kS1, LongType kS2, LongType kS3,
    LongType vS0, LongType vS1, LongType vS2, LongType vS3,
    LongType bS0, LongType bS1, LongType bS2,
    LongType gS0, LongType gS1, LongType gS2,
    LongType oS0, LongType oS1, LongType oS2, LongType oS3,
    double qkNormEps, double qNormScale, double kNormScale,
    cudaStream_t stream) {
    using AccT = typename simdOps::AggregateType<T>::type;

    int maxSharedMemory = 0;
    int smCount = 1;
    gdrDeviceLimits(sd::AffinityManager::currentDeviceId(), maxSharedMemory, smCount);
    const unsigned int splitBlockCap = gdrSplitBlockCap();

    // Register-resident fast path for standard LLM head dimensions (64, 128, 256).
    // Parts=16 for D_k in {128, 256} doubles warps/SM (8 vs 4) and halves regCol[].
    if (D_k == 128 &&
        tryLaunchGatedDeltaRuleSplitReg<T, 16, 8>(
            q, k, v, betaArr, gateArr, dtBias, dtBiasS0, ssmA, ssmAS0,
            actualLen, stateIn, stateOut, commitFlag, out,
            prefixOut, prefixW, B, L, H, D_v,
            qkGroup, qS0, qS1, qS2, qS3, kS0, kS1, kS2, kS3,
            vS0, vS1, vS2, vS3, bS0, bS1, bS2, gS0, gS1, gS2, oS0, oS1, oS2, oS3,
            qkNormEps, qNormScale, kNormScale,
            maxSharedMemory, smCount, splitBlockCap, stream)) {
        return;
    }
    if (D_k == 64 &&
        tryLaunchGatedDeltaRuleSplitReg<T, 8, 8>(
            q, k, v, betaArr, gateArr, dtBias, dtBiasS0, ssmA, ssmAS0,
            actualLen, stateIn, stateOut, commitFlag, out,
            prefixOut, prefixW, B, L, H, D_v,
            qkGroup, qS0, qS1, qS2, qS3, kS0, kS1, kS2, kS3,
            vS0, vS1, vS2, vS3, bS0, bS1, bS2, gS0, gS1, gS2, oS0, oS1, oS2, oS3,
            qkNormEps, qNormScale, kNormScale,
            maxSharedMemory, smCount, splitBlockCap, stream)) {
        return;
    }
    if (D_k == 256 &&
        tryLaunchGatedDeltaRuleSplitReg<T, 16, 16>(
            q, k, v, betaArr, gateArr, dtBias, dtBiasS0, ssmA, ssmAS0,
            actualLen, stateIn, stateOut, commitFlag, out,
            prefixOut, prefixW, B, L, H, D_v,
            qkGroup, qS0, qS1, qS2, qS3, kS0, kS1, kS2, kS3,
            vS0, vS1, vS2, vS3, bS0, bS1, bS2, gS0, gS1, gS2, oS0, oS1, oS2, oS3,
            qkNormEps, qNormScale, kNormScale,
            maxSharedMemory, smCount, splitBlockCap, stream)) {
        return;
    }

    // Split-row fast path: D_k a power of two (each part is a whole pairwise
    // subtree), SM-saturating warp-multiple column tile (<= splitBlockCap threads)
    // that divides D_v and fits in shared memory.
    const bool powerOfTwoDepth = D_k >= kGdrParts && (D_k & (D_k - 1)) == 0;
    if (powerOfTwoDepth) {
        size_t splitMaxDynamicShared = 0;
        unsigned int effectiveSplitCap = splitBlockCap;
        gdrKernelLaunchLimits(gatedDeltaRuleSplitSequenceKernel<T>,
                              maxSharedMemory, splitBlockCap, splitMaxDynamicShared, effectiveSplitCap);
        auto splitSharedBytes = [&](LongType columns) {
            const LongType partStride = (D_k / kGdrParts) * columns + kGdrPartPad;
            return static_cast<size_t>(kGdrParts * partStride + 2 * D_k) * sizeof(AccT);
        };
        constexpr LongType kColumnsPerWarp = sd::device::WARP_SIZE / kGdrParts;
        const LongType maxColumns = static_cast<LongType>(effectiveSplitCap / sd::device::WARP_SIZE) * kColumnsPerWarp;
        LongType chosenColumns = 0;
        LongType fallbackColumns = 0;
        for (LongType columns = maxColumns; columns >= kColumnsPerWarp; columns -= kColumnsPerWarp) {
            if (D_v % columns != 0 || splitSharedBytes(columns) > splitMaxDynamicShared) continue;
            if (B * H * (D_v / columns) >= static_cast<LongType>(smCount)) {
                chosenColumns = columns;
                break;
            }
            fallbackColumns = columns;
        }
        if (chosenColumns == 0) chosenColumns = fallbackColumns;
        if (chosenColumns != 0) {
            const size_t splitBytes = splitSharedBytes(chosenColumns);
            gdrEnsureDynamicSharedMemory(gatedDeltaRuleSplitSequenceKernel<T>, splitBytes,
                                         "gatedDeltaRuleSplitSequenceKernel shared-memory opt-in failed");
            gatedDeltaRuleSplitSequenceKernel<T><<<static_cast<unsigned int>(B * H * (D_v / chosenColumns)),
                                                   static_cast<unsigned int>(chosenColumns * kGdrParts),
                                                   splitBytes, stream>>>(
                q, k, v, betaArr, gateArr, dtBias, dtBiasS0, ssmA, ssmAS0,
                actualLen, stateIn, stateOut, commitFlag, out,
                prefixOut, prefixW,
                B, L, H, D_k, D_v, chosenColumns,
                qkGroup, qS0, qS1, qS2, qS3, kS0, kS1, kS2, kS3,
                vS0, vS1, vS2, vS3, bS0, bS1, bS2,
                gS0, gS1, gS2, oS0, oS1, oS2, oS3,
                qkNormEps, qNormScale, kNormScale);
            DebugHelper::checkGlobalErrorCode("gatedDeltaRuleSplitSequenceKernel failed");
            return;
        }
    }

    // The block cap is the named y (validated by the public entry; this call re-derives the same dims).
    const dim3 sequenceDims =
        gatedDeltaNamedBlockDims("gated_delta_rule_sequence", B * H * ((D_v + 31) / 32), 32, 1024, 32);
    size_t seqMaxDynamicShared = 0;
    unsigned int effectiveSeqCap = sequenceDims.y;
    gdrKernelLaunchLimits(gatedDeltaRuleSequenceKernel<T>,
                          maxSharedMemory, sequenceDims.y, seqMaxDynamicShared, effectiveSeqCap);
    const LongType kGdrMaxThreads = static_cast<LongType>(effectiveSeqCap);
    LongType columnsPerBlock = std::min<LongType>(((D_v + 31) / 32) * 32, kGdrMaxThreads);
    // Shared memory: the [D_k, columns] state tile plus the staged step key and query.
    auto sharedBytes = [&](LongType columns) {
        return static_cast<size_t>(D_k * columns + 2 * D_k) * sizeof(AccT);
    };
    while (columnsPerBlock > 32 && sharedBytes(columnsPerBlock) > seqMaxDynamicShared) {
        columnsPerBlock -= 32;
    }
    const size_t tileBytes = std::max<size_t>(sharedBytes(columnsPerBlock), sequenceDims.z);
    if (tileBytes > seqMaxDynamicShared) {
        THROW_EXCEPTION("gatedDeltaRule: key head dimension exceeds the shared-memory state tile");
    }
    const LongType tiles = (D_v + columnsPerBlock - 1) / columnsPerBlock;
    if (cudaFuncSetAttribute(gatedDeltaRuleSequenceKernel<T>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(tileBytes)) != cudaSuccess) {
        THROW_EXCEPTION("gatedDeltaRuleSequenceKernel shared-memory opt-in failed");
    }
    gatedDeltaRuleSequenceKernel<T><<<static_cast<unsigned int>(B * H * tiles),
                                      static_cast<unsigned int>(columnsPerBlock), tileBytes, stream>>>(
        q, k, v, betaArr, gateArr, dtBias, dtBiasS0, ssmA, ssmAS0,
        actualLen, stateIn, stateOut, commitFlag, out,
        prefixOut, prefixW,
        B, L, H, D_k, D_v, columnsPerBlock,
        qkGroup, qS0, qS1, qS2, qS3, kS0, kS1, kS2, kS3,
        vS0, vS1, vS2, vS3, bS0, bS1, bS2,
        gS0, gS1, gS2, oS0, oS1, oS2, oS3,
        qkNormEps, qNormScale, kNormScale);
    DebugHelper::checkGlobalErrorCode("gatedDeltaRuleSequenceKernel failed");
}

// ============================================================================
// Chunked WY-representation prefill (arXiv:2412.06464 §4, faster for T >= 64)
// ============================================================================
//
// Two-kernel decomposition:
//   Kernel A: (b, h, chunk) -> compute intra-chunk quantities in shared memory
//             lcg = cumsum of log(gate) within chunk
//             A = beta*exp(lcg[i]-lcg[j])*k[i].k[j]  (strict lower tri)
//             X = (I+A)^-1 via forward substitution
//             Kt[i]  = X[i,:] . (beta*exp(lcg)*k)   -- effective key
//             U0[i]  = X[i,:] . (beta*v)             -- intra-chunk value contrib
//             M[i,j] = q[i].k[j]*exp(lcg[i]-lcg[j]) (lower incl.)
//             MU0[i] = M[i,:] . U0                   -- intra-chunk output
//             Qeff[i]= exp(lcg[i])*q[i] - M[i,:].Kt -- inter-chunk readout query
//
//   Kernel B: (b, h, dv_block), sequential over chunks
//             U[i,dv]  = U0[i,dv] - dot(Kt[i,:],  S[dv,:])
//             y[i,dv]  = MU0[i,dv] + dot(Qeff[i,:], S[dv,:])
//             S[dv,dk] = exp(lcg_last)*S[dv,dk] + sum_i r[i]*U[i,dv]*k[i,dk]
//               where r[i] = exp(lcg_last - lcg[i])
//
// Arithmetic uses AggregateType<T>. Gate input is already log-domain (g), so
// exp(g) == decay factor, matching the sequential kernel exactly.
//
// Constraint: C=64 (chunk size), DV_BLK=32 (Dv block in kernel B).
// Kernel A requires D_k <= 512 for staged tile loops (Dk=64/128 in practice).
// ============================================================================

static constexpr int GDN_CHUNK = 64;
static constexpr int GDN_DV_BLK = 32;

// ---------------------------------------------------------------------------
// Kernel A — intra-chunk (b, h, chunk) one-block-per-chunk
// Grid: (nC, B*H, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
template<typename T>
SD_KERNEL void gdnChunkIntraKernel(
    const T*     __restrict__ q,        // [B,L,H,Dk]  strides: qS0,qS1,qS2,qS3
    const T*     __restrict__ k,        // [B,L,H,Dk]
    const T*     __restrict__ v,        // [B,L,H,Dv]  strides: vS0,vS1,vS2,vS3
    const T*     __restrict__ betaArr,  // [B,L,H]
    const T*     __restrict__ gateArr,  // [B,L,H]
    const T*     __restrict__ dtBias,
    LongType dtBiasS0,
    const T*     __restrict__ ssmA,
    LongType ssmAS0,
    typename simdOps::AggregateType<T>::type* __restrict__ Kt,
    typename simdOps::AggregateType<T>::type* __restrict__ U0,
    typename simdOps::AggregateType<T>::type* __restrict__ MU0,
    typename simdOps::AggregateType<T>::type* __restrict__ Qeff,
    typename simdOps::AggregateType<T>::type* __restrict__ lcgOut,
    const LongType* __restrict__ actualLen,
    LongType B, LongType L, LongType H, LongType Dk, LongType Dv,
    LongType nC,
    LongType qkGroup, LongType qS0, LongType qS1, LongType qS2, LongType qS3,
    LongType kS0, LongType kS1, LongType kS2, LongType kS3,
    LongType vS0, LongType vS1, LongType vS2, LongType vS3,
    LongType bS0, LongType bS1, LongType bS2,
    LongType gS0, LongType gS1, LongType gS2)
{
    using AccT = typename simdOps::AggregateType<T>::type;
    // Each block handles one (chunk, bh) pair
    const int c   = blockIdx.x;   // chunk index
    const int bh  = blockIdx.y;   // b*H + h
    const int b   = bh / (int)H;
    const int h   = bh % (int)H;
    const int t0  = c * GDN_CHUNK;
    const LongType effL = (actualLen != nullptr)
        ? max(static_cast<LongType>(0), min(L, *actualLen))
        : L;
    if (static_cast<LongType>(t0) >= effL) return;
    const int tt  = (int)min((LongType)GDN_CHUNK, effL - (LongType)t0);  // active tokens in this chunk
    const int tid = threadIdx.x;  // 0..255

    extern __shared__ char smem_raw[];
    AccT* lcg_s = reinterpret_cast<AccT*>(smem_raw);                         // [C]
    AccT* bet_s = lcg_s + GDN_CHUNK;                                        // [C]
    AccT* eg_s  = bet_s + GDN_CHUNK;                                        // [C]
    AccT* bg_s  = eg_s  + GDN_CHUNK;                                        // [C]
    // As[i][j]: row-major [C][C+1]
    AccT* As    = bg_s  + GDN_CHUNK;                                        // [C*(C+1)]
    // kst/qst: [C][Dk_tile] — we stage 32-wide d-tiles
    AccT* kst   = As    + GDN_CHUNK * (GDN_CHUNK + 1);                     // [C*36] (32+4 pad)
    AccT* qst   = kst   + GDN_CHUNK * 36;                                  // [C*36]

    // ---- Compute lcg (cumulative log-gate) and beta — sequential in thread 0 ----
    if (tid == 0) {
        AccT acc = static_cast<AccT>(0);
        for (int i = 0; i < GDN_CHUNK; ++i) {
            AccT gi = (i < tt)
                ? gatedDeltaLoadGate<T, AccT>(
                      gateArr, b * gS0 + (LongType)(t0 + i) * gS1 + h * gS2,
                      dtBias, dtBiasS0, ssmA, ssmAS0, static_cast<LongType>(h))
                : static_cast<AccT>(0);
            acc = reproducible::add<AccT>(acc, gi);
            lcg_s[i] = acc;
        }
    }
    if (tid == 32) {
        for (int i = 0; i < GDN_CHUNK; ++i) {
            bet_s[i] = (i < tt)
                ? gatedDeltaLoadBeta<T, AccT>(
                      betaArr, b * bS0 + (LongType)(t0 + i) * bS1 + h * bS2, ssmA != nullptr)
                : static_cast<AccT>(0);
        }
    }
    __syncthreads();

    if (tid < GDN_CHUNK) {
        eg_s[tid] = reproducible::exp<AccT>(lcg_s[tid]);
        bg_s[tid] = reproducible::multiply<AccT>(bet_s[tid], eg_s[tid]);
    }
    __syncthreads();

    // ---- Compute A = KK^T and M = qK^T via staged 32-wide d-tiles ----
    // Thread tid owns 16 (i,j) pairs with flat index p = tid*16+r (same row i = tid/4).
    // Each pair (i,j): contributes to A if j<i, to M if j<=i.
    // After the d-tile loop, kst+qst (2*64*36 = 4608 AccT >= 64*64 = 4096) are dead, so we
    // spill accM into kst[p] before forward substitution/Kt/U0 to eliminate local-stack
    // spills (STACK:48 -> 0) and free 16+ registers across the second half of the kernel.
    static_assert(2 * GDN_CHUNK * 36 >= GDN_CHUNK * GDN_CHUNK,
                  "kst+qst shared scratch must hold C*C accM entries");
    AccT accA[16] = {};
    AccT accM[16] = {};

    // k/q base pointers for this (b, h)
    const T* k_bh = k + (LongType)b * kS0 + (LongType)(h / qkGroup) * kS2;
    const T* q_bh = q + (LongType)b * qS0 + (LongType)(h / qkGroup) * qS2;

    for (LongType dt = 0; dt < Dk; dt += 32) {
        const LongType tile_width = min((LongType)32, Dk - dt);
        // Cooperative load of k/q tiles: C rows x tile_width cols
        for (int p = tid; p < GDN_CHUNK * 32; p += 256) {
            const int r  = p / 32;
            const int cc = p % 32;
            AccT kv = static_cast<AccT>(0);
            AccT qv = static_cast<AccT>(0);
            if (r < tt && cc < (int)tile_width) {
                const LongType tidx = (LongType)(t0 + r) * kS1 + (dt + cc) * kS3;
                const LongType qidx = (LongType)(t0 + r) * qS1 + (dt + cc) * qS3;
                kv = static_cast<AccT>(k_bh[tidx]);
                qv = static_cast<AccT>(q_bh[qidx]);
            }
            kst[r * 36 + cc] = kv;
            qst[r * 36 + cc] = qv;
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int p = tid * 16 + r;
            const int i = p / GDN_CHUNK;
            const int j = p % GDN_CHUNK;
            if (j <= i && i < tt) {
                AccT da = static_cast<AccT>(0);
                AccT dm = static_cast<AccT>(0);
                for (int dd = 0; dd < 32; ++dd) {
                    const AccT kjd = kst[j * 36 + dd];
                    da = reproducible::add<AccT>(
                        da, reproducible::multiply<AccT>(kst[i * 36 + dd], kjd));
                    dm = reproducible::add<AccT>(
                        dm, reproducible::multiply<AccT>(qst[i * 36 + dd], kjd));
                }
                accA[r] = reproducible::add<AccT>(accA[r], da);
                accM[r] = reproducible::add<AccT>(accM[r], dm);
            }
        }
        __syncthreads();
    }

    // ---- Write A (strict lower triangular, scaled by beta*decay) into As,
    //      and park accM in the now-dead kst+qst shared buffer ----
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int p = tid * 16 + r;
        const int i = p / GDN_CHUNK;
        const int j = p % GDN_CHUNK;
        AccT a = static_cast<AccT>(0);
        if (j < i && i < tt)
            a = reproducible::multiply<AccT>(
                bet_s[i], reproducible::multiply<AccT>(
                    reproducible::exp<AccT>(
                        reproducible::subtract<AccT>(lcg_s[i], lcg_s[j])),
                    accA[r]));
        As[i * (GDN_CHUNK + 1) + j] = a;
        kst[p] = accM[r];
    }
    __syncthreads();

    // ---- X = (I + A)^{-1} via forward substitution (in-place, overwrites As) ----
    // Row i: X[i,j] = delta_{ij} - sum_{k<i} A[i,k]*X[k,j]
    // After this, As[i][0..C-1] = X[i,:]
    for (int i = 0; i < GDN_CHUNK; ++i) {
        AccT x = static_cast<AccT>(0);
        if (tid < GDN_CHUNK) {
            x = (tid == i) ? static_cast<AccT>(1) : static_cast<AccT>(0);
            for (int jj = 0; jj < i; ++jj) {
                x = reproducible::subtract<AccT>(
                    x, reproducible::multiply<AccT>(
                        As[i * (GDN_CHUNK + 1) + jj], As[jj * (GDN_CHUNK + 1) + tid]));
            }
        }
        __syncthreads();
        if (tid < GDN_CHUNK)
            As[i * (GDN_CHUNK + 1) + tid] = x;
        __syncthreads();
    }

    // ---- Write lcg to output ----
    {
        const LongType chunk_off = ((LongType)b * H + h) * nC * GDN_CHUNK + (LongType)c * GDN_CHUNK;
        if (tid < GDN_CHUNK)
            lcgOut[chunk_off + tid] = lcg_s[tid];
    }

    // ---- Kt[i] = X[i,:] . (bg*k) ;  U0[i] = X[i,:] . (beta*v) ----
    // Thread owns column d (mod Dk or Dv) and strides over rows.
    // Output layout: [B,H,nC,C,Dk] for Kt, [B,H,nC,C,Dv] for U0
    {
        const LongType base_off = ((LongType)b * H + h) * nC + c;
        const LongType kt_base  = base_off * (LongType)GDN_CHUNK * Dk;
        const LongType u0_base  = base_off * (LongType)GDN_CHUNK * Dv;

        // Kt: thread owns column d_col = tid % Dk, strides rows by (256/Dk)
        {
            const LongType d_col = tid % Dk;
            const LongType row_stride = 256 / Dk;  // e.g. Dk=64->stride=4, Dk=128->stride=2
            for (LongType i = tid / Dk; i < GDN_CHUNK; i += row_stride) {
                AccT aK = static_cast<AccT>(0);
                for (LongType j = 0; j < (LongType)tt; ++j) {
                    const AccT x_ij = As[(LongType)i * (GDN_CHUNK + 1) + j];
                    const LongType kidx = (LongType)b * kS0 + (LongType)(t0 + (int)j) * kS1
                                          + (LongType)(h / qkGroup) * kS2 + d_col * kS3;
                    aK = reproducible::add<AccT>(
                        aK, reproducible::multiply<AccT>(
                            x_ij, reproducible::multiply<AccT>(
                                bg_s[j], static_cast<AccT>(k[kidx]))));
                }
                Kt[kt_base + i * Dk + d_col] = aK;
            }
        }

        // U0: thread owns column d_col_v = tid % Dv
        {
            const LongType d_col_v = tid % Dv;
            const LongType row_stride_v = 256 / Dv;
            for (LongType i = tid / Dv; i < GDN_CHUNK; i += row_stride_v) {
                AccT aV = static_cast<AccT>(0);
                for (LongType j = 0; j < (LongType)tt; ++j) {
                    const AccT x_ij = As[(LongType)i * (GDN_CHUNK + 1) + j];
                    const LongType vidx = (LongType)b * vS0 + (LongType)(t0 + (int)j) * vS1
                                          + (LongType)h * vS2 + d_col_v * vS3;
                    aV = reproducible::add<AccT>(
                        aV, reproducible::multiply<AccT>(
                            x_ij, reproducible::multiply<AccT>(
                                bet_s[j], static_cast<AccT>(v[vidx]))));
                }
                U0[u0_base + i * Dv + d_col_v] = aV;
            }
        }
    }
    __syncthreads();

    // ---- Overwrite As with M (reuse As buffer; X no longer needed; accM was parked in kst) ----
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int p = tid * 16 + r;
        const int i = p / GDN_CHUNK;
        const int j = p % GDN_CHUNK;
        AccT m = static_cast<AccT>(0);
        if (j <= i && i < tt)
            m = reproducible::multiply<AccT>(
                kst[p], reproducible::exp<AccT>(
                    reproducible::subtract<AccT>(lcg_s[i], lcg_s[j])));
        As[i * (GDN_CHUNK + 1) + j] = m;
    }
    __syncthreads();

    // ---- MU0[i] = M[i,:] . U0 ;  Qeff[i] = exp(lcg[i])*q[i] - M[i,:].Kt ----
    {
        const LongType base_off2 = ((LongType)b * H + h) * nC + c;
        const LongType mu0_base  = base_off2 * (LongType)GDN_CHUNK * Dv;
        const LongType qe_base   = base_off2 * (LongType)GDN_CHUNK * Dk;
        const LongType kt_base2  = base_off2 * (LongType)GDN_CHUNK * Dk;
        const LongType u0_base2  = base_off2 * (LongType)GDN_CHUNK * Dv;

        // MU0: thread owns d_col_v = tid % Dv
        {
            const LongType d_col_v = tid % Dv;
            const LongType row_stride_v = 256 / Dv;
            for (LongType i = tid / Dv; i < GDN_CHUNK; i += row_stride_v) {
                AccT aU = static_cast<AccT>(0);
                for (LongType j = 0; j < (LongType)GDN_CHUNK; ++j) {
                    aU = reproducible::add<AccT>(
                        aU, reproducible::multiply<AccT>(
                            As[(LongType)i * (GDN_CHUNK + 1) + j], U0[u0_base2 + j * Dv + d_col_v]));
                }
                MU0[mu0_base + i * Dv + d_col_v] = aU;
            }
        }

        // Qeff: thread owns d_col_k = tid % Dk
        {
            const LongType d_col_k = tid % Dk;
            const LongType row_stride_k = 256 / Dk;
            for (LongType i = tid / Dk; i < GDN_CHUNK; i += row_stride_k) {
                AccT aQ = static_cast<AccT>(0);
                for (LongType j = 0; j < (LongType)GDN_CHUNK; ++j) {
                    aQ = reproducible::add<AccT>(
                        aQ, reproducible::multiply<AccT>(
                            As[(LongType)i * (GDN_CHUNK + 1) + j], Kt[kt_base2 + j * Dk + d_col_k]));
                }
                AccT qg = static_cast<AccT>(0);
                if (i < (LongType)tt) {
                    const LongType qidx = (LongType)b * qS0 + (LongType)(t0 + (int)i) * qS1
                                           + (LongType)(h / qkGroup) * qS2 + d_col_k * qS3;
                    qg = reproducible::multiply<AccT>(eg_s[i], static_cast<AccT>(q[qidx]));
                }
                Qeff[qe_base + i * Dk + d_col_k] =
                    reproducible::subtract<AccT>(qg, aQ);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel B — inter-chunk state scan (b, h, dv_block), sequential over chunks
// Grid: (Dv/DV_BLK, B*H, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
template<typename T>
SD_KERNEL void gdnChunkScanKernel(
    const T*     __restrict__ q,        // [B,L,H_qk,Dk] (for padded tail readout t >= effL)
    const T*     __restrict__ k,        // [B,L,H_qk,Dk]
    const typename simdOps::AggregateType<T>::type* __restrict__ Kt,
    const typename simdOps::AggregateType<T>::type* __restrict__ U0,
    const typename simdOps::AggregateType<T>::type* __restrict__ MU0,
    const typename simdOps::AggregateType<T>::type* __restrict__ Qeff,
    const typename simdOps::AggregateType<T>::type* __restrict__ lcgIn,
    const LongType* __restrict__ actualLen,
    const typename simdOps::AggregateType<T>::type* __restrict__ stateIn,
    typename simdOps::AggregateType<T>::type* __restrict__ stateOut,
    T*           __restrict__ y,        // [B,L,H,Dv]
    LongType B, LongType L, LongType H, LongType Dk, LongType Dv,
    LongType nC, LongType qkGroup,
    LongType qS0, LongType qS1, LongType qS2, LongType qS3,
    LongType kS0, LongType kS1, LongType kS2, LongType kS3,
    LongType yS0, LongType yS1, LongType yS2, LongType yS3)
{
    using AccT = typename simdOps::AggregateType<T>::type;
    const int blk = blockIdx.x;  // Dv/DV_BLK block
    const int bh  = blockIdx.y;
    const int b   = bh / (int)H;
    const int h   = bh % (int)H;
    const int dv0 = blk * GDN_DV_BLK;
    const int tid = threadIdx.x;  // 0..255
    const LongType effL = (actualLen != nullptr)
        ? max(static_cast<LongType>(0), min(L, *actualLen))
        : L;

    // State slice in shared memory: [DV_BLK][Dk+4] for this (b,h,dv_block)
    // +4 pad to avoid bank conflicts in Dk=64/128 accesses
    extern __shared__ char smem_raw2[];
    AccT* S_s   = reinterpret_cast<AccT*>(smem_raw2);       // [DV_BLK * (Dk+4)]
    AccT* U_s   = S_s + GDN_DV_BLK * (128 + 4);            // [C * (DV_BLK+4)]
    AccT* lcg_s = U_s + GDN_CHUNK * (GDN_DV_BLK + 4);      // [C]
    AccT* r_s   = lcg_s + GDN_CHUNK;                        // [C]
    AccT* kst_s = r_s + GDN_CHUNK;                          // [C * (Dk+4)]

    // Load initial state slice: [DV_BLK, Dk]
    // stateIn layout: [B,H,Dk,Dv] with canonical strides (C order)
    for (int p = tid; p < GDN_DV_BLK * (int)Dk; p += 256) {
        const int dv = p / (int)Dk;
        const int dk = p % (int)Dk;
        // stateIn[b, h, dk, dv0+dv]
        const LongType sidx = ((LongType)b * H + h) * Dk * Dv + (LongType)dk * Dv + (dv0 + dv);
        S_s[dv * (128 + 4) + dk] = (sidx < (LongType)B * H * Dk * Dv)
            ? stateIn[sidx] : static_cast<AccT>(0);
    }
    __syncthreads();

    for (int c = 0; c < (int)nC; ++c) {
        const int t0 = c * GDN_CHUNK;
        const int tv = (int)min((LongType)GDN_CHUNK, L - (LongType)t0);
        const int tt = (int)max((LongType)0, min((LongType)tv, effL - (LongType)t0));
        const LongType chunk_off = ((LongType)b * H + h) * nC * GDN_CHUNK + (LongType)c * GDN_CHUNK;
        const LongType io_off   = (((LongType)b * H + h) * nC + c) * (LongType)GDN_CHUNK;

        if (tt > 0) {
            // Load lcg and r for this chunk
            if (tid < GDN_CHUNK)
                lcg_s[tid] = lcgIn[chunk_off + tid];
            __syncthreads();

            const AccT lcgLast = lcg_s[GDN_CHUNK - 1];
            if (tid < GDN_CHUNK)
                r_s[tid] = reproducible::exp<AccT>(
                    reproducible::subtract<AccT>(lcgLast, lcg_s[tid]));
            __syncthreads();

            // ---- U[i,dv] = U0[i,dv] - Kt[i,:].S[dv,:] ;  y[i,dv] = MU0[i,dv] + Qeff[i,:].S[dv,:] ----
            // Thread coverage: C * DV_BLK outputs = 64*32 = 2048; 256 threads -> 8 each
            for (int p = tid; p < GDN_CHUNK * GDN_DV_BLK; p += 256) {
                const int i  = p / GDN_DV_BLK;
                const int dv = p % GDN_DV_BLK;

                // dot products with state row S_s[dv][:]
                AccT accU = static_cast<AccT>(0);
                AccT accY = static_cast<AccT>(0);
                for (LongType dk = 0; dk < Dk; ++dk) {
                    const AccT stateValue = S_s[dv * (128 + 4) + dk];
                    accU = reproducible::add<AccT>(
                        accU, reproducible::multiply<AccT>(
                            Kt[io_off * Dk + (LongType)i * Dk + dk], stateValue));
                    accY = reproducible::add<AccT>(
                        accY, reproducible::multiply<AccT>(
                            Qeff[io_off * Dk + (LongType)i * Dk + dk], stateValue));
                }
                const AccT u0v = U0[io_off * Dv + (LongType)i * Dv + (dv0 + dv)];
                const AccT mu0v = MU0[io_off * Dv + (LongType)i * Dv + (dv0 + dv)];

                U_s[i * (GDN_DV_BLK + 4) + dv] =
                    reproducible::subtract<AccT>(u0v, accU);

                if (i < tt) {
                    const AccT outputValue = reproducible::add<AccT>(mu0v, accY);
                    const LongType yidx = (LongType)b * yS0 + (LongType)(t0 + i) * yS1
                                         + (LongType)h * yS2 + (LongType)(dv0 + dv) * yS3;
                    y[yidx] = static_cast<T>(outputValue);
                }
            }
            __syncthreads();

            // ---- S[dv,dk] = exp(lcg_last)*S[dv,dk] + sum_i r[i]*U[i,dv]*k[i,dk] ----
            // Stage k tokens into kst_s [C][Dk+4] in 64-wide d-tiles
            const AccT gateScale = reproducible::exp<AccT>(lcgLast);

            for (LongType dt = 0; dt < Dk; dt += 64) {
                const LongType tile_w = min((LongType)64, Dk - dt);
                for (int p = tid; p < GDN_CHUNK * 64; p += 256) {
                    const int i  = p / 64;
                    const int dd = p % 64;
                    AccT keyValue = static_cast<AccT>(0);
                    if (i < tt && (LongType)dd < tile_w) {
                        const LongType kidx = (LongType)b * kS0 + (LongType)(t0 + i) * kS1
                                             + (LongType)(h / qkGroup) * kS2 + (dt + dd) * kS3;
                        keyValue = static_cast<AccT>(k[kidx]);
                    }
                    kst_s[i * (128 + 4) + dd] = keyValue;
                }
                __syncthreads();

                for (int p = tid; p < GDN_DV_BLK * 64; p += 256) {
                    const int dv = p / 64;
                    const int dd = p % 64;
                    AccT acc = reproducible::multiply<AccT>(
                        gateScale, S_s[dv * (128 + 4) + (dt + dd)]);
                    for (int i = 0; i < tt; ++i) {
                        acc = reproducible::add<AccT>(
                            acc, reproducible::multiply<AccT>(
                                r_s[i], reproducible::multiply<AccT>(
                                    U_s[i * (GDN_DV_BLK + 4) + dv], kst_s[i * (128 + 4) + dd])));
                    }
                    S_s[dv * (128 + 4) + (dt + dd)] = acc;
                }
                __syncthreads();
            }
        }

        // Frozen-state readout for padded rows [tt .. tv - 1] (when actualLen < L)
        if (tt < tv) {
            for (int p = tid; p < (tv - tt) * GDN_DV_BLK; p += 256) {
                const int i  = tt + p / GDN_DV_BLK;
                const int dv = p % GDN_DV_BLK;
                AccT accY = static_cast<AccT>(0);
                for (LongType dk = 0; dk < Dk; ++dk) {
                    const LongType qidx = (LongType)b * qS0 + (LongType)(t0 + i) * qS1
                                         + (LongType)(h / qkGroup) * qS2 + dk * qS3;
                    accY = reproducible::add<AccT>(
                        accY, reproducible::multiply<AccT>(
                            static_cast<AccT>(q[qidx]), S_s[dv * (128 + 4) + dk]));
                }
                const LongType yidx = (LongType)b * yS0 + (LongType)(t0 + i) * yS1
                                     + (LongType)h * yS2 + (LongType)(dv0 + dv) * yS3;
                y[yidx] = static_cast<T>(accY);
            }
            __syncthreads();
        }
    }

    // Write final state slice back to stateOut
    for (int p = tid; p < GDN_DV_BLK * (int)Dk; p += 256) {
        const int dv = p / (int)Dk;
        const int dk = p % (int)Dk;
        const LongType sidx = ((LongType)b * H + h) * Dk * Dv + (LongType)dk * Dv + (dv0 + dv);
        stateOut[sidx] = S_s[dv * (128 + 4) + dk];
    }
}

// ---------------------------------------------------------------------------
// sm_80+ TF32 / Dual-TF32 Tensor Core MMA Chunked Prefill Kernels (FP32 / BF16 / FP16)
// ---------------------------------------------------------------------------
// - BF16/FP16 storage: single-pass TF32 (10-bit mantissa, 8-bit exp; lossless
//   input conversion) with full FP32 accumulation & full FP32 recurrent state S.
// - FP32 storage (used by Qwen3.8-27B / Qwen3.5 GDN layers): Dual-TF32 3-MMA
//   emulation (x = x_hi + x_lo, A@B = A_hi@B_hi + A_hi@B_lo + A_lo@B_hi),
//   delivering ~20-bit mantissa (~1e-6 relErr, 100x tighter than 1e-4 parity)
//   at Tensor Core throughput with full FP32 state S & exact FP32 block-16 (I+A)^{-1}.
// Shared memory stays under 48 KB in both kernels (2 concurrent blocks/SM on
// Ampere/Ada/Blackwell) and eliminates all global-memory re-reads of K, V, U0,
// Kt, and Qeff inside inner loops.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static SD_DEVICE __forceinline__ uint32_t gdnToTf32(float v) {
    uint32_t out;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(out) : "f"(v));
    return out;
}

static SD_DEVICE __forceinline__ void gdnSplitTf32(float v, uint32_t& hi, uint32_t& lo) {
    hi = gdnToTf32(v);
    lo = gdnToTf32(v - __uint_as_float(hi));
}

static SD_DEVICE __forceinline__ void gdnMmaM16N8K8Tf32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

struct GdnFragA {
    uint32_t hi[4];
    uint32_t lo[4];
};

template <bool kDual>
static SD_DEVICE __forceinline__ GdnFragA gdnPackFragA(float v0, float v1, float v2, float v3) {
    GdnFragA f;
    if constexpr (kDual) {
        gdnSplitTf32(v0, f.hi[0], f.lo[0]);
        gdnSplitTf32(v1, f.hi[1], f.lo[1]);
        gdnSplitTf32(v2, f.hi[2], f.lo[2]);
        gdnSplitTf32(v3, f.hi[3], f.lo[3]);
    } else {
        f.hi[0] = gdnToTf32(v0);
        f.hi[1] = gdnToTf32(v1);
        f.hi[2] = gdnToTf32(v2);
        f.hi[3] = gdnToTf32(v3);
        f.lo[0] = f.lo[1] = f.lo[2] = f.lo[3] = 0u;
    }
    return f;
}

struct GdnFragB {
    uint32_t hi[2];
    uint32_t lo[2];
};

template <bool kDual>
static SD_DEVICE __forceinline__ GdnFragB gdnPackFragB(float fb0, float fb1) {
    GdnFragB f;
    if constexpr (kDual) {
        gdnSplitTf32(fb0, f.hi[0], f.lo[0]);
        gdnSplitTf32(fb1, f.hi[1], f.lo[1]);
    } else {
        f.hi[0] = gdnToTf32(fb0);
        f.hi[1] = gdnToTf32(fb1);
        f.lo[0] = f.lo[1] = 0u;
    }
    return f;
}

template <bool kDual>
static SD_DEVICE __forceinline__ void gdnMmaAccumB(
    float (&acc)[4], const GdnFragA& a, const GdnFragB& b) {
    if constexpr (kDual) {
        gdnMmaM16N8K8Tf32(acc[0], acc[1], acc[2], acc[3],
                          a.hi[0], a.hi[1], a.hi[2], a.hi[3], b.hi[0], b.hi[1],
                          acc[0], acc[1], acc[2], acc[3]);
        gdnMmaM16N8K8Tf32(acc[0], acc[1], acc[2], acc[3],
                          a.hi[0], a.hi[1], a.hi[2], a.hi[3], b.lo[0], b.lo[1],
                          acc[0], acc[1], acc[2], acc[3]);
        gdnMmaM16N8K8Tf32(acc[0], acc[1], acc[2], acc[3],
                          a.lo[0], a.lo[1], a.lo[2], a.lo[3], b.hi[0], b.hi[1],
                          acc[0], acc[1], acc[2], acc[3]);
    } else {
        gdnMmaM16N8K8Tf32(acc[0], acc[1], acc[2], acc[3],
                          a.hi[0], a.hi[1], a.hi[2], a.hi[3], b.hi[0], b.hi[1],
                          acc[0], acc[1], acc[2], acc[3]);
    }
}

template <bool kDual>
static SD_DEVICE __forceinline__ void gdnMmaAccum(
    float (&acc)[4], const GdnFragA& a, float fb0, float fb1) {
    gdnMmaAccumB<kDual>(acc, a, gdnPackFragB<kDual>(fb0, fb1));
}

static SD_DEVICE __forceinline__ void gdnCpAsyncCg16(void* smemDst, const void* gmemSrc, int srcBytes) {
    const uint32_t smemAddr = static_cast<uint32_t>(__cvta_generic_to_shared(smemDst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smemAddr), "l"(gmemSrc), "r"(srcBytes));
}

static SD_DEVICE __forceinline__ void gdnCpAsyncCommit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <typename T>
static SD_DEVICE __forceinline__ void gdnMmaM16N8K16Half(
    float (&acc)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    if constexpr (std::is_same<T, bfloat16>::value) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, "
            "{%4, %5, %6, %7}, "
            "{%8, %9}, "
            "{%10, %11, %12, %13};\n"
            : "=f"(acc[0]), "=f"(acc[1]), "=f"(acc[2]), "=f"(acc[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
              "r"(b0), "r"(b1),
              "f"(acc[0]), "f"(acc[1]), "f"(acc[2]), "f"(acc[3]));
    } else if constexpr (std::is_same<T, float16>::value) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, "
            "{%4, %5, %6, %7}, "
            "{%8, %9}, "
            "{%10, %11, %12, %13};\n"
            : "=f"(acc[0]), "=f"(acc[1]), "=f"(acc[2]), "=f"(acc[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
              "r"(b0), "r"(b1),
              "f"(acc[0]), "f"(acc[1]), "f"(acc[2]), "f"(acc[3]));
    }
}

template <typename T>
static SD_DEVICE __forceinline__ float4 gdnLoadHalf4AsFloat4(const T* ptr) {
    const uint2 packed = __ldg(reinterpret_cast<const uint2*>(ptr));
    if constexpr (std::is_same<T, bfloat16>::value) {
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.y));
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    } else {
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&packed.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&packed.y));
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    }
}

template <typename T>
static SD_DEVICE __forceinline__ uint32_t gdnFloat2ToHalfPair(float a, float b) {
    if constexpr (std::is_same<T, bfloat16>::value) {
        const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&h);
    } else {
        const __half2 h = __floats2half2_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&h);
    }
}

static SD_DEVICE __forceinline__ uint32_t gdnFloat2ToFp16Pair(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

template <typename T>
static SD_DEVICE __forceinline__ uint4 gdnLoad8AsFp16Uint4(const T* ptr) {
    if constexpr (std::is_same<T, float16>::value) {
        return __ldg(reinterpret_cast<const uint4*>(ptr));
    } else if constexpr (std::is_same<T, bfloat16>::value) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(ptr));
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
        return make_uint4(
            gdnFloat2ToFp16Pair(f0.x, f0.y),
            gdnFloat2ToFp16Pair(f1.x, f1.y),
            gdnFloat2ToFp16Pair(f2.x, f2.y),
            gdnFloat2ToFp16Pair(f3.x, f3.y));
    } else {
        const float4 v0 = __ldg(reinterpret_cast<const float4*>(ptr));
        const float4 v1 = __ldg(reinterpret_cast<const float4*>(ptr + 4));
        return make_uint4(
            gdnFloat2ToFp16Pair(v0.x, v0.y),
            gdnFloat2ToFp16Pair(v0.z, v0.w),
            gdnFloat2ToFp16Pair(v1.x, v1.y),
            gdnFloat2ToFp16Pair(v1.z, v1.w));
    }
}

template <int N>
static SD_DEVICE __forceinline__ void gdnCpAsyncWait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
#endif

static constexpr int GDN_MMA_MAT_STRIDE = 65;   // 64 + 1 padding (bank-conflict-free)
static constexpr int GDN_MMA_TILE_STRIDE = 40;  // 32 + 8 padding (16B aligned for ST.S.128 + 0 bank conflicts on column-major MMA reads)
static constexpr int GDN_MMA_HALF32_STRIDE = 40; // 32 + 8 uint16_t padding (80B = 16B aligned for cp.async + 0 bank conflicts for m16n8k16)
static constexpr int GDN_MMA_HALF64_STRIDE = 72; // 64 + 8 uint16_t padding (144B = 16B aligned for cp.async + 0 bank conflicts for m16n8k16)
static constexpr int GDN_MMA_S_STRIDE = 132;    // 128 + 4 padding (bank-conflict-free)
static constexpr int GDN_MMA_U_STRIDE = 40;     // 32 + 8 padding (0 bank conflicts on column-major B2a/B3 MMA reads)
static constexpr int GDN_MMA_K64_STRIDE = 68;   // 64 + 4 padding (bank-conflict-free, 16B aligned for cp.async)
static constexpr int GDN_MMA_K32_STRIDE = 36;   // 32 + 4 padding (bank-conflict-free, 16B aligned for cp.async)
static constexpr int GDN_MMA_K16_STRIDE = 20;   // 16 + 4 padding (bank-conflict-free, 16B aligned for cp.async)
static constexpr int GDN_MMA_SCAN_TILE_FLOATS = 4 * GDN_CHUNK * GDN_MMA_K16_STRIDE; // 5,120 == 2*64*40 >= 2*64*36=4,608 >= 64*68=4,352
static constexpr int GDN_DV_BLK16 = 16;
static constexpr int GDN_MMA_U16_STRIDE = 24;   // 16 + 8 padding (bank-conflict-free)
static constexpr int GDN_MMA_SCAN16_TILE_FLOATS = 5184; // (16+128)*72/2 = 5,184 floats (20,736 B: fits B1 20,480 B & full-Dk B3 20,736 B)

template <typename T, bool kDual = std::is_same<T, float>::value>
SD_KERNEL __launch_bounds__(256, 3) void gdnChunkIntraMmaKernel(
    const T* __restrict__ q,
    const T* __restrict__ k,
    const T* __restrict__ v,
    const T* __restrict__ betaArr,
    const T* __restrict__ gateArr,
    const T* __restrict__ dtBias,
    LongType dtBiasS0,
    const T* __restrict__ ssmA,
    LongType ssmAS0,
    float* __restrict__ Kt,
    float* __restrict__ U0,
    float* __restrict__ MOut,
    float* __restrict__ lcgOut,
    const LongType* __restrict__ actualLen,
    LongType B, LongType L, LongType H, LongType Dk, LongType Dv,
    LongType nC,
    LongType qkGroup, LongType qS0, LongType qS1, LongType qS2, LongType qS3,
    LongType kS0, LongType kS1, LongType kS2, LongType kS3,
    LongType vS0, LongType vS1, LongType vS2, LongType vS3,
    LongType bS0, LongType bS1, LongType bS2,
    LongType gS0, LongType gS1, LongType gS2)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int c   = blockIdx.x;
    const int bh  = blockIdx.y;
    const int b   = bh / static_cast<int>(H);
    const int h   = bh % static_cast<int>(H);
    const int t0  = c * GDN_CHUNK;
    const LongType effL = (actualLen != nullptr)
        ? max(static_cast<LongType>(0), min(L, *actualLen))
        : L;
    if (static_cast<LongType>(t0) >= effL) return;
    const int tt  = static_cast<int>(min(static_cast<LongType>(GDN_CHUNK), effL - static_cast<LongType>(t0)));
    const int tid = threadIdx.x;  // 0..255
    const int warpId = tid >> 5;  // 0..7
    const int lane   = tid & 31;  // 0..31
    const int g      = lane >> 2; // 0..7
    const int t      = lane & 3;  // 0..3
    const int wm     = warpId >> 1;  // 0..3 (16 rows per warp)
    const int wn     = warpId & 1;   // 0..1 (32 cols per warp for 64x64, 16 cols for 64x32)

    extern __shared__ char smem_raw[];
    float* lcg_s = reinterpret_cast<float*>(smem_raw);                    // [64]
    float* bet_s = lcg_s + GDN_CHUNK;                                     // [64]
    float* eg_s  = bet_s + GDN_CHUNK;                                     // [64]
    float* bg_s  = eg_s  + GDN_CHUNK;                                     // [64]
    float* As    = bg_s  + GDN_CHUNK;                                     // [64 * 65]
    float* buf0  = As    + GDN_CHUNK * GDN_MMA_MAT_STRIDE;                // [64 * 33]

    // ---- Step 0: cumulative log-gate lcg, beta, exp(lcg), beta*exp(lcg) ----
    // Load all 64 gate and beta values from DRAM in parallel across 128 threads, then run
    // the exact reproducible::add prefix sum in SMEM (eliminating 64 serial DRAM misses in tid==0).
    if (tid < GDN_CHUNK) {
        eg_s[tid] = (tid < tt)
            ? gatedDeltaLoadGate<T, float>(
                  gateArr, b * gS0 + static_cast<LongType>(t0 + tid) * gS1 + h * gS2,
                  dtBias, dtBiasS0, ssmA, ssmAS0, static_cast<LongType>(h))
            : 0.0f;
    } else if (tid < 2 * GDN_CHUNK) {
        const int i = tid - GDN_CHUNK;
        bet_s[i] = (i < tt)
            ? gatedDeltaLoadBeta<T, float>(
                  betaArr, b * bS0 + static_cast<LongType>(t0 + i) * bS1 + h * bS2, ssmA != nullptr)
            : 0.0f;
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < GDN_CHUNK; ++i) {
            acc = reproducible::add<float>(acc, eg_s[i]);
            lcg_s[i] = acc;
        }
    }
    __syncthreads();

    if (tid < GDN_CHUNK) {
        const float eg = __expf(lcg_s[tid]);
        eg_s[tid] = eg;
        bg_s[tid] = bet_s[tid] * eg;
        const LongType chunk_off = (static_cast<LongType>(b) * H + h) * nC * GDN_CHUNK
                                 + static_cast<LongType>(c) * GDN_CHUNK;
        lcgOut[chunk_off + tid] = lcg_s[tid];
    }

    const T* k_bh = k + static_cast<LongType>(b) * kS0 + static_cast<LongType>(h / qkGroup) * kS2;
    const T* q_bh = q + static_cast<LongType>(b) * qS0 + static_cast<LongType>(h / qkGroup) * qS2;
    const T* v_bh = v + static_cast<LongType>(b) * vS0 + static_cast<LongType>(h) * vS2;

    // ---- Step 1: A = K @ K^T and M = Q @ K^T via TF32 MMA (4x2 warp grid over 64x64) ----
    // Alias K/Q staging tiles into As + buf0 (>= 6,720 floats) while accumulators live in registers.
    float* kst = As;
    float* qst = buf0;
    const int iBase = wm * 16;
    const int jBase = wn * 32;
    float accA[4][4] = {};
    float accM[4][4] = {};

    constexpr bool kIsHalfT = std::is_same<T, bfloat16>::value || std::is_same<T, float16>::value;
    const bool kVec4 = std::is_same<T, float>::value && (kS3 == 1) && ((kS1 & 3) == 0) &&
                       ((reinterpret_cast<uintptr_t>(k_bh) & 15u) == 0u);
    const bool qVec4 = std::is_same<T, float>::value && (qS3 == 1) && ((qS1 & 3) == 0) &&
                       ((reinterpret_cast<uintptr_t>(q_bh) & 15u) == 0u);
    const bool vVec4 = std::is_same<T, float>::value && (vS3 == 1) && ((vS1 & 3) == 0) &&
                       ((reinterpret_cast<uintptr_t>(v_bh) & 15u) == 0u);
    const bool kHalfVec8 = kIsHalfT && (kS3 == 1) && ((kS1 & 7) == 0) &&
                           ((reinterpret_cast<uintptr_t>(k_bh) & 15u) == 0u);
    const bool qHalfVec8 = kIsHalfT && (qS3 == 1) && ((qS1 & 7) == 0) &&
                           ((reinterpret_cast<uintptr_t>(q_bh) & 15u) == 0u);
    const bool kHalfVec4 = kIsHalfT && (kS3 == 1) && ((kS1 & 3) == 0) &&
                           ((reinterpret_cast<uintptr_t>(k_bh) & 7u) == 0u);
    const bool vHalfVec4 = kIsHalfT && (vS3 == 1) && ((vS1 & 3) == 0) &&
                           ((reinterpret_cast<uintptr_t>(v_bh) & 7u) == 0u);

    const bool useDoubleBufA1 =
        std::is_same<T, float>::value && kVec4 && qVec4 && ((Dk & 15) == 0) && (Dk >= 16);
    const bool useHalfMmaA1 =
        kIsHalfT && kHalfVec8 && qHalfVec8 && ((Dk & 31) == 0) && (Dk >= 32);
    if constexpr (kIsHalfT) {
        if (useHalfMmaA1) {
            constexpr int kHalfTile32  = GDN_CHUNK * GDN_MMA_HALF32_STRIDE; // 2,560 uint16_t (5,120 B)
            constexpr int kHalfStage32 = 2 * kHalfTile32;                   // 5,120 uint16_t (10,240 B; 2 stages = 20,480 B <= 26,880 B)
            uint16_t* halfBase = reinterpret_cast<uint16_t*>(As);
            const int i32   = tid >> 2;        // 0..63
            const int d8_32 = (tid & 3) << 3;  // 0, 8, 16, 24
            const int numSteps32 = static_cast<int>(Dk >> 5);

            uint16_t* kDst0 = halfBase;
            uint16_t* qDst0 = halfBase + kHalfTile32;
            const void* kSrc0 = (i32 < tt)
                ? static_cast<const void*>(k_bh + static_cast<LongType>(t0 + i32) * kS1 + d8_32)
                : static_cast<const void*>(k_bh);
            const void* qSrc0 = (i32 < tt)
                ? static_cast<const void*>(q_bh + static_cast<LongType>(t0 + i32) * qS1 + d8_32)
                : static_cast<const void*>(q_bh);
            gdnCpAsyncCg16(kDst0 + i32 * GDN_MMA_HALF32_STRIDE + d8_32, kSrc0, (i32 < tt) ? 16 : 0);
            gdnCpAsyncCg16(qDst0 + i32 * GDN_MMA_HALF32_STRIDE + d8_32, qSrc0, (i32 < tt) ? 16 : 0);
            gdnCpAsyncCommit();
            gdnCpAsyncWait<0>();
            __syncthreads();

            for (int step = 0; step < numSteps32; ++step) {
                const int cur = step & 1;
                const int nxt = cur ^ 1;
                if (step + 1 < numSteps32) {
                    const LongType dtNext = static_cast<LongType>(step + 1) << 5;
                    uint16_t* kDst = halfBase + nxt * kHalfStage32;
                    uint16_t* qDst = kDst + kHalfTile32;
                    const void* kSrc = (i32 < tt)
                        ? static_cast<const void*>(k_bh + static_cast<LongType>(t0 + i32) * kS1 + dtNext + d8_32)
                        : static_cast<const void*>(k_bh);
                    const void* qSrc = (i32 < tt)
                        ? static_cast<const void*>(q_bh + static_cast<LongType>(t0 + i32) * qS1 + dtNext + d8_32)
                        : static_cast<const void*>(q_bh);
                    gdnCpAsyncCg16(kDst + i32 * GDN_MMA_HALF32_STRIDE + d8_32, kSrc, (i32 < tt) ? 16 : 0);
                    gdnCpAsyncCg16(qDst + i32 * GDN_MMA_HALF32_STRIDE + d8_32, qSrc, (i32 < tt) ? 16 : 0);
                    gdnCpAsyncCommit();
                }
                if (jBase <= iBase + 15) {
                    const uint16_t* kCur = halfBase + cur * kHalfStage32;
                    const uint16_t* qCur = kCur + kHalfTile32;
                    #pragma unroll
                    for (int kk = 0; kk < 32; kk += 16) {
                        const int kCol0 = kk + (t << 1);
                        const int kCol1 = kCol0 + 8;
                        const uint32_t ka0 = *reinterpret_cast<const uint32_t*>(kCur + (iBase + g)     * GDN_MMA_HALF32_STRIDE + kCol0);
                        const uint32_t ka1 = *reinterpret_cast<const uint32_t*>(kCur + (iBase + g + 8) * GDN_MMA_HALF32_STRIDE + kCol0);
                        const uint32_t ka2 = *reinterpret_cast<const uint32_t*>(kCur + (iBase + g)     * GDN_MMA_HALF32_STRIDE + kCol1);
                        const uint32_t ka3 = *reinterpret_cast<const uint32_t*>(kCur + (iBase + g + 8) * GDN_MMA_HALF32_STRIDE + kCol1);
                        const uint32_t qa0 = *reinterpret_cast<const uint32_t*>(qCur + (iBase + g)     * GDN_MMA_HALF32_STRIDE + kCol0);
                        const uint32_t qa1 = *reinterpret_cast<const uint32_t*>(qCur + (iBase + g + 8) * GDN_MMA_HALF32_STRIDE + kCol0);
                        const uint32_t qa2 = *reinterpret_cast<const uint32_t*>(qCur + (iBase + g)     * GDN_MMA_HALF32_STRIDE + kCol1);
                        const uint32_t qa3 = *reinterpret_cast<const uint32_t*>(qCur + (iBase + g + 8) * GDN_MMA_HALF32_STRIDE + kCol1);
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            const int jb = jBase + nt * 8;
                            if (jb <= iBase + 15) {
                                const uint32_t kb0 = *reinterpret_cast<const uint32_t*>(kCur + (jb + g) * GDN_MMA_HALF32_STRIDE + kCol0);
                                const uint32_t kb1 = *reinterpret_cast<const uint32_t*>(kCur + (jb + g) * GDN_MMA_HALF32_STRIDE + kCol1);
                                gdnMmaM16N8K16Half<T>(accA[nt], ka0, ka1, ka2, ka3, kb0, kb1);
                                gdnMmaM16N8K16Half<T>(accM[nt], qa0, qa1, qa2, qa3, kb0, kb1);
                            }
                        }
                    }
                }
                if (step + 1 < numSteps32) {
                    gdnCpAsyncWait<0>();
                }
                __syncthreads();
            }
        }
    }
    if constexpr (std::is_same<T, float>::value) {
        if (useDoubleBufA1) {
            constexpr int kStage16Floats = 2 * GDN_CHUNK * GDN_MMA_K16_STRIDE; // 2,560
            constexpr int kTile16Floats  = GDN_CHUNK * GDN_MMA_K16_STRIDE;     // 1,280
            const int i16   = tid >> 2;         // 0..63
            const int d4_16 = (tid & 3) << 2;   // 0, 4, 8, 12
            const int numSteps16 = static_cast<int>(Dk >> 4);
            // Pre-stage tile 0 while Step 0's eg_s/bg_s/lcgOut finish before the barrier.
            float* kDst0 = As;
            float* qDst0 = As + kTile16Floats;
            const void* kSrc0 = (i16 < tt)
                ? static_cast<const void*>(k_bh + static_cast<LongType>(t0 + i16) * kS1 + d4_16)
                : static_cast<const void*>(k_bh);
            const void* qSrc0 = (i16 < tt)
                ? static_cast<const void*>(q_bh + static_cast<LongType>(t0 + i16) * qS1 + d4_16)
                : static_cast<const void*>(q_bh);
            gdnCpAsyncCg16(kDst0 + i16 * GDN_MMA_K16_STRIDE + d4_16, kSrc0, (i16 < tt) ? 16 : 0);
            gdnCpAsyncCg16(qDst0 + i16 * GDN_MMA_K16_STRIDE + d4_16, qSrc0, (i16 < tt) ? 16 : 0);
            gdnCpAsyncCommit();
            gdnCpAsyncWait<0>();
            __syncthreads();

            for (int step = 0; step < numSteps16; ++step) {
                const int cur = step & 1;
                const int nxt = cur ^ 1;
                if (step + 1 < numSteps16) {
                    const LongType dtNext = static_cast<LongType>(step + 1) << 4;
                    float* kDst = As + nxt * kStage16Floats;
                    float* qDst = kDst + kTile16Floats;
                    const void* kSrc = (i16 < tt)
                        ? static_cast<const void*>(k_bh + static_cast<LongType>(t0 + i16) * kS1 + dtNext + d4_16)
                        : static_cast<const void*>(k_bh);
                    const void* qSrc = (i16 < tt)
                        ? static_cast<const void*>(q_bh + static_cast<LongType>(t0 + i16) * qS1 + dtNext + d4_16)
                        : static_cast<const void*>(q_bh);
                    gdnCpAsyncCg16(kDst + i16 * GDN_MMA_K16_STRIDE + d4_16, kSrc, (i16 < tt) ? 16 : 0);
                    gdnCpAsyncCg16(qDst + i16 * GDN_MMA_K16_STRIDE + d4_16, qSrc, (i16 < tt) ? 16 : 0);
                    gdnCpAsyncCommit();
                }
                if (jBase <= iBase + 15) {
                    const float* kCur = As + cur * kStage16Floats;
                    const float* qCur = kCur + kTile16Floats;
                    #pragma unroll
                    for (int kk = 0; kk < 16; kk += 8) {
                        const GdnFragA ka = gdnPackFragA<kDual>(
                            kCur[(iBase + g)     * GDN_MMA_K16_STRIDE + (kk + t)],
                            kCur[(iBase + g + 8) * GDN_MMA_K16_STRIDE + (kk + t)],
                            kCur[(iBase + g)     * GDN_MMA_K16_STRIDE + (kk + t + 4)],
                            kCur[(iBase + g + 8) * GDN_MMA_K16_STRIDE + (kk + t + 4)]);
                        const GdnFragA qa = gdnPackFragA<kDual>(
                            qCur[(iBase + g)     * GDN_MMA_K16_STRIDE + (kk + t)],
                            qCur[(iBase + g + 8) * GDN_MMA_K16_STRIDE + (kk + t)],
                            qCur[(iBase + g)     * GDN_MMA_K16_STRIDE + (kk + t + 4)],
                            qCur[(iBase + g + 8) * GDN_MMA_K16_STRIDE + (kk + t + 4)]);
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            const int jb = jBase + nt * 8;
                            if (jb <= iBase + 15) {
                                const GdnFragB kb = gdnPackFragB<kDual>(
                                    kCur[(jb + g) * GDN_MMA_K16_STRIDE + (kk + t)],
                                    kCur[(jb + g) * GDN_MMA_K16_STRIDE + (kk + t + 4)]);
                                gdnMmaAccumB<kDual>(accA[nt], ka, kb);
                                gdnMmaAccumB<kDual>(accM[nt], qa, kb);
                            }
                        }
                    }
                }
                if (step + 1 < numSteps16) {
                    gdnCpAsyncWait<0>();
                }
                __syncthreads();
            }
        }
    }
    if (!useDoubleBufA1 && !useHalfMmaA1) {
        __syncthreads();
        for (LongType dt = 0; dt < Dk; dt += 32) {
            const int tw = static_cast<int>(min(static_cast<LongType>(32), Dk - dt));
            if constexpr (std::is_same<T, float>::value) {
                if (kVec4 && qVec4 && tw == 32) {
                    for (int p4 = tid; p4 < (GDN_CHUNK * 32) / 4; p4 += 256) {
                        const int r  = p4 >> 3;
                        const int c4 = (p4 & 7) << 2;
                        float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        if (r < tt) {
                            kv = __ldg(reinterpret_cast<const float4*>(k_bh + static_cast<LongType>(t0 + r) * kS1 + dt + c4));
                            qv = __ldg(reinterpret_cast<const float4*>(q_bh + static_cast<LongType>(t0 + r) * qS1 + dt + c4));
                        }
                        *reinterpret_cast<float4*>(kst + r * GDN_MMA_TILE_STRIDE + c4) = kv;
                        *reinterpret_cast<float4*>(qst + r * GDN_MMA_TILE_STRIDE + c4) = qv;
                    }
                } else {
                    for (int p = tid; p < GDN_CHUNK * 32; p += 256) {
                        const int r  = p >> 5;
                        const int cc = p & 31;
                        float kv = 0.0f;
                        float qv = 0.0f;
                        if (r < tt && cc < tw) {
                            const LongType kidx = static_cast<LongType>(t0 + r) * kS1 + (dt + cc) * kS3;
                            const LongType qidx = static_cast<LongType>(t0 + r) * qS1 + (dt + cc) * qS3;
                            kv = static_cast<float>(k_bh[kidx]);
                            qv = static_cast<float>(q_bh[qidx]);
                        }
                        kst[r * GDN_MMA_TILE_STRIDE + cc] = kv;
                        qst[r * GDN_MMA_TILE_STRIDE + cc] = qv;
                    }
                }
            } else {
                for (int p = tid; p < GDN_CHUNK * 32; p += 256) {
                    const int r  = p >> 5;
                    const int cc = p & 31;
                    float kv = 0.0f;
                    float qv = 0.0f;
                    if (r < tt && cc < tw) {
                        const LongType kidx = static_cast<LongType>(t0 + r) * kS1 + (dt + cc) * kS3;
                        const LongType qidx = static_cast<LongType>(t0 + r) * qS1 + (dt + cc) * qS3;
                        kv = static_cast<float>(k_bh[kidx]);
                        qv = static_cast<float>(q_bh[qidx]);
                    }
                    kst[r * GDN_MMA_TILE_STRIDE + cc] = kv;
                    qst[r * GDN_MMA_TILE_STRIDE + cc] = qv;
                }
            }
            __syncthreads();

            if (jBase <= iBase + 15) {
                for (int kk = 0; kk < tw; kk += 8) {
                    const GdnFragA ka = gdnPackFragA<kDual>(
                        kst[(iBase + g)     * GDN_MMA_TILE_STRIDE + (kk + t)],
                        kst[(iBase + g + 8) * GDN_MMA_TILE_STRIDE + (kk + t)],
                        kst[(iBase + g)     * GDN_MMA_TILE_STRIDE + (kk + t + 4)],
                        kst[(iBase + g + 8) * GDN_MMA_TILE_STRIDE + (kk + t + 4)]);
                    const GdnFragA qa = gdnPackFragA<kDual>(
                        qst[(iBase + g)     * GDN_MMA_TILE_STRIDE + (kk + t)],
                        qst[(iBase + g + 8) * GDN_MMA_TILE_STRIDE + (kk + t)],
                        qst[(iBase + g)     * GDN_MMA_TILE_STRIDE + (kk + t + 4)],
                        qst[(iBase + g + 8) * GDN_MMA_TILE_STRIDE + (kk + t + 4)]);

                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int jb = jBase + nt * 8;
                        if (jb <= iBase + 15) {
                            const GdnFragB kb = gdnPackFragB<kDual>(
                                kst[(jb + g) * GDN_MMA_TILE_STRIDE + (kk + t)],
                                kst[(jb + g) * GDN_MMA_TILE_STRIDE + (kk + t + 4)]);
                            gdnMmaAccumB<kDual>(accA[nt], ka, kb);
                            gdnMmaAccumB<kDual>(accM[nt], qa, kb);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    // Write scaled A (strict lower triangular) into As and M (lower triangular) directly to MOut.
    // Upper-triangular 16x16 blocks (jb > iBase + 15) are never read by Step 2-4 or gdnChunkScanMmaKernel
    // (both skip kk >= (wm42+1)*16), cutting 37.5% of MOut DRAM writes; float2 halves store instruction count.
    const LongType m_base = ((static_cast<LongType>(b) * H + h) * nC + c)
                          * static_cast<LongType>(GDN_CHUNK * GDN_CHUNK);
    const bool mVec2 = ((reinterpret_cast<uintptr_t>(MOut) & 7u) == 0u);
    if (jBase <= iBase + 15) {
        const int r0 = iBase + g;
        const int r1 = iBase + g + 8;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int jb = jBase + nt * 8;
            if (jb <= iBase + 15) {
                const int c0 = jb + t * 2;
                const int c1 = c0 + 1;
                float a00 = 0.0f, m00 = 0.0f, a01 = 0.0f, m01 = 0.0f;
                float a10 = 0.0f, m10 = 0.0f, a11 = 0.0f, m11 = 0.0f;
                if (r0 < tt) {
                    const float lcgR0 = lcg_s[r0];
                    const float betR0 = bet_s[r0];
                    if (c0 <= r0) {
                        const float d0 = __expf(lcgR0 - lcg_s[c0]);
                        m00 = accM[nt][0] * d0;
                        if (c0 < r0) a00 = betR0 * d0 * accA[nt][0];
                    }
                    if (c1 <= r0) {
                        const float d1 = __expf(lcgR0 - lcg_s[c1]);
                        m01 = accM[nt][1] * d1;
                        if (c1 < r0) a01 = betR0 * d1 * accA[nt][1];
                    }
                }
                if (r1 < tt) {
                    const float lcgR1 = lcg_s[r1];
                    const float betR1 = bet_s[r1];
                    if (c0 <= r1) {
                        const float d0 = __expf(lcgR1 - lcg_s[c0]);
                        m10 = accM[nt][2] * d0;
                        if (c0 < r1) a10 = betR1 * d0 * accA[nt][2];
                    }
                    if (c1 <= r1) {
                        const float d1 = __expf(lcgR1 - lcg_s[c1]);
                        m11 = accM[nt][3] * d1;
                        if (c1 < r1) a11 = betR1 * d1 * accA[nt][3];
                    }
                }
                As[r0 * GDN_MMA_MAT_STRIDE + c0] = a00;
                As[r0 * GDN_MMA_MAT_STRIDE + c1] = a01;
                As[r1 * GDN_MMA_MAT_STRIDE + c0] = a10;
                As[r1 * GDN_MMA_MAT_STRIDE + c1] = a11;
                if constexpr (!kDual) {
                    // !kDual Scan Step B2a immediately narrows MIn to 10-bit TF32; storing M in 10-bit FP16
                    // halves MOut/MIn DRAM traffic (-157MB/layer at L=2048, H=48) with identical 10-bit precision.
                    uint16_t* MOut16 = reinterpret_cast<uint16_t*>(MOut);
                    const __half2 h0 = __floats2half2_rn(m00, m01);
                    const __half2 h1 = __floats2half2_rn(m10, m11);
                    __stcs(reinterpret_cast<uint32_t*>(MOut16 + m_base + static_cast<LongType>(r0) * GDN_CHUNK + c0),
                           *reinterpret_cast<const uint32_t*>(&h0));
                    __stcs(reinterpret_cast<uint32_t*>(MOut16 + m_base + static_cast<LongType>(r1) * GDN_CHUNK + c0),
                           *reinterpret_cast<const uint32_t*>(&h1));
                } else if (mVec2) {
                    __stcs(reinterpret_cast<float2*>(MOut + m_base + static_cast<LongType>(r0) * GDN_CHUNK + c0),
                           make_float2(m00, m01));
                    __stcs(reinterpret_cast<float2*>(MOut + m_base + static_cast<LongType>(r1) * GDN_CHUNK + c0),
                           make_float2(m10, m11));
                } else {
                    MOut[m_base + static_cast<LongType>(r0) * GDN_CHUNK + c0] = m00;
                    MOut[m_base + static_cast<LongType>(r0) * GDN_CHUNK + c1] = m01;
                    MOut[m_base + static_cast<LongType>(r1) * GDN_CHUNK + c0] = m10;
                    MOut[m_base + static_cast<LongType>(r1) * GDN_CHUNK + c1] = m11;
                }
            }
        }
    }
    __syncthreads();

    // ---- Step 2: Exact FP32 4-stage block-16 triangular inverse X = (I + A)^{-1} ----
    // Stage 1: Invert the four 16x16 diagonal blocks D_0..D_3 in parallel (zero __syncthreads).
    if (warpId < 4) {
        const int base = warpId * 16;
        for (int r = 0; r < 16; ++r) {
            float x = 0.0f;
            if (lane < 16) {
                x = (lane == r) ? 1.0f : 0.0f;
                if (lane < r) {
                    for (int kk = lane; kk < r; ++kk) {
                        x = fmaf(-As[(base + r) * GDN_MMA_MAT_STRIDE + (base + kk)],
                                 As[(base + kk) * GDN_MMA_MAT_STRIDE + (base + lane)], x);
                    }
                }
            }
            __syncwarp();
            if (lane < 16) {
                As[(base + r) * GDN_MMA_MAT_STRIDE + (base + lane)] = x;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    // Stage 2: Sub-diagonal blocks X_{1,0}, X_{2,1}, X_{3,2} into buf0[0..2] (leaving A untouched in As).
    // 6 warps active (2 warps/block -> 2x faster) with bank-conflict-free stride 17 (6*16*17=1,632 <= 2,560 floats).
    constexpr int kInvSlotStride = 17;
    constexpr int kInvSlotFloats = 16 * kInvSlotStride;  // 272
    {
        float outReg2[4];
        if (warpId < 6) {
            const int blk  = warpId >> 1;   // 0..2
            const int half = warpId & 1;    // 0..1
            const int Rb   = (blk + 1) * 16;
            const int Cb   = blk * 16;
            float* slot = buf0 + blk * kInvSlotFloats;
            const int pBase = half * 128 + lane;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int p  = pBase + u * 32;
                const int r  = p >> 4;
                const int cc = p & 15;
                float s = 0.0f;
                for (int kk = cc; kk < 16; ++kk) {
                    s = fmaf(As[(Rb + r) * GDN_MMA_MAT_STRIDE + (Cb + kk)],
                             As[(Cb + kk) * GDN_MMA_MAT_STRIDE + (Cb + cc)], s);
                }
                slot[r * kInvSlotStride + cc] = s;
            }
        }
        __syncthreads();
        if (warpId < 6) {
            const int blk  = warpId >> 1;
            const int half = warpId & 1;
            const int Rb   = (blk + 1) * 16;
            float* slot = buf0 + blk * kInvSlotFloats;
            const int pBase = half * 128 + lane;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int p  = pBase + u * 32;
                const int r  = p >> 4;
                const int cc = p & 15;
                float s = 0.0f;
                for (int kk = 0; kk <= r; ++kk) {
                    s = fmaf(As[(Rb + r) * GDN_MMA_MAT_STRIDE + (Rb + kk)],
                             slot[kk * kInvSlotStride + cc], s);
                }
                outReg2[u] = -s;
            }
        }
        __syncthreads();
        if (warpId < 6) {
            const int blk  = warpId >> 1;
            const int half = warpId & 1;
            float* slot = buf0 + blk * kInvSlotFloats;
            const int pBase = half * 128 + lane;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int p  = pBase + u * 32;
                const int r  = p >> 4;
                const int cc = p & 15;
                slot[r * kInvSlotStride + cc] = outReg2[u];
            }
        }
    }
    __syncthreads();

    // Stage 3: Second sub-diagonal blocks X_{2,0} -> buf0[3], X_{3,1} -> buf0[4].
    // All 8 warps active (4 warps/block -> 4x faster, 2 elems/thread).
    {
        const int blk = warpId >> 2;   // 0..1
        const int sub = warpId & 3;    // 0..3
        const int Rb  = (blk + 2) * 16;
        const int Mb  = (blk + 1) * 16;
        const int Cb  = blk * 16;
        const float* xPrev = buf0 + blk * kInvSlotFloats;
        float* slot = buf0 + (3 + blk) * kInvSlotFloats;
        const int pBase = sub * 64 + lane;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int p  = pBase + u * 32;
            const int r  = p >> 4;
            const int cc = p & 15;
            float s = 0.0f;
            for (int kk = cc; kk < 16; ++kk) {
                s = fmaf(As[(Rb + r) * GDN_MMA_MAT_STRIDE + (Cb + kk)],
                         As[(Cb + kk) * GDN_MMA_MAT_STRIDE + (Cb + cc)], s);
            }
            for (int kk = 0; kk < 16; ++kk) {
                s = fmaf(As[(Rb + r) * GDN_MMA_MAT_STRIDE + (Mb + kk)],
                         xPrev[kk * kInvSlotStride + cc], s);
            }
            slot[r * kInvSlotStride + cc] = s;
        }
        __syncthreads();
        float outReg3[2];
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int p  = pBase + u * 32;
            const int r  = p >> 4;
            const int cc = p & 15;
            float s = 0.0f;
            for (int kk = 0; kk <= r; ++kk) {
                s = fmaf(As[(Rb + r) * GDN_MMA_MAT_STRIDE + (Rb + kk)],
                         slot[kk * kInvSlotStride + cc], s);
            }
            outReg3[u] = -s;
        }
        __syncthreads();
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int p  = pBase + u * 32;
            const int r  = p >> 4;
            const int cc = p & 15;
            slot[r * kInvSlotStride + cc] = outReg3[u];
        }
    }
    __syncthreads();

    // Stage 4: Bottom-left block X_{3,0} written straight into As[48..63, 0..15].
    // All 256 threads active (1 element per thread -> 8x faster than single-warp!).
    {
        const float* x10 = buf0 + 0 * kInvSlotFloats;
        const float* x20 = buf0 + 3 * kInvSlotFloats;
        float* slot = buf0 + 5 * kInvSlotFloats;
        const int r  = tid >> 4;
        const int cc = tid & 15;
        float s = 0.0f;
        for (int kk = cc; kk < 16; ++kk) {
            s = fmaf(As[(48 + r) * GDN_MMA_MAT_STRIDE + kk],
                     As[kk * GDN_MMA_MAT_STRIDE + cc], s);
        }
        for (int kk = 0; kk < 16; ++kk) {
            s = fmaf(As[(48 + r) * GDN_MMA_MAT_STRIDE + (16 + kk)],
                     x10[kk * kInvSlotStride + cc], s);
        }
        for (int kk = 0; kk < 16; ++kk) {
            s = fmaf(As[(48 + r) * GDN_MMA_MAT_STRIDE + (32 + kk)],
                     x20[kk * kInvSlotStride + cc], s);
        }
        slot[r * kInvSlotStride + cc] = s;
        __syncthreads();
        float s2 = 0.0f;
        for (int kk = 0; kk <= r; ++kk) {
            s2 = fmaf(As[(48 + r) * GDN_MMA_MAT_STRIDE + (48 + kk)],
                      slot[kk * kInvSlotStride + cc], s2);
        }
        As[(48 + r) * GDN_MMA_MAT_STRIDE + cc] = -s2;
    }
    __syncthreads();

    // Scatter X_{1,0}, X_{2,1}, X_{3,2}, X_{2,0}, X_{3,1} from buf0[0..4] into As in parallel.
    {
        static constexpr int kBlkR[5] = {16, 32, 48, 32, 48};
        static constexpr int kBlkC[5] = { 0, 16, 32,  0, 16};
        for (int idx = tid; idx < 5 * 256; idx += 256) {
            const int bi = idx >> 8;
            const int p  = idx & 255;
            const int r  = p >> 4;
            const int cc = p & 15;
            As[(kBlkR[bi] + r) * GDN_MMA_MAT_STRIDE + (kBlkC[bi] + cc)] =
                buf0[bi * kInvSlotFloats + r * kInvSlotStride + cc];
        }
    }
    __syncthreads();

    const LongType base_off = (static_cast<LongType>(b) * H + h) * nC + c;
    const LongType kt_base  = base_off * static_cast<LongType>(GDN_CHUNK) * Dk;
    const LongType u0_base  = base_off * static_cast<LongType>(GDN_CHUNK) * Dv;
    const int cBase32 = wn * 16;
    const int kTriEnd = (wm + 1) * 16;  // Both X (As) and M (Ms) are lower-triangular

    // For !kDual, convert As[64x64] in-place to 10-bit FP16 (matching TF32 mantissa precision) so
    // Steps 3 (Kt = As @ bg*K) and 4 (U0 = As @ beta*V) execute at 2x Tensor Core throughput via
    // mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 with zero extra SMEM and zero bank conflicts.
    uint16_t* AsH  = reinterpret_cast<uint16_t*>(As);
    uint16_t* bufH = reinterpret_cast<uint16_t*>(buf0);
    if constexpr (!kDual) {
        uint32_t asPairs[8];
        #pragma unroll
        for (int idx = 0; idx < 8; ++idx) {
            const int p2 = tid + idx * 256;
            const int r  = p2 >> 5;
            const int c2 = (p2 & 31) << 1;
            asPairs[idx] = gdnFloat2ToFp16Pair(
                As[r * GDN_MMA_MAT_STRIDE + c2],
                As[r * GDN_MMA_MAT_STRIDE + c2 + 1]);
        }
        __syncthreads();
        #pragma unroll
        for (int idx = 0; idx < 8; ++idx) {
            const int p2 = tid + idx * 256;
            const int r  = p2 >> 5;
            const int c2 = (p2 & 31) << 1;
            *reinterpret_cast<uint32_t*>(AsH + r * GDN_MMA_HALF64_STRIDE + c2) = asPairs[idx];
        }
        __syncthreads();
    }

    // ---- Step 3: Kt = X @ (bg * K) (32-col tiles, zero global re-reads) ----
    for (LongType d0 = 0; d0 < Dk; d0 += 32) {
        const int tw = static_cast<int>(min(static_cast<LongType>(32), Dk - d0));
        if constexpr (!kDual) {
            if constexpr (std::is_same<T, float>::value) {
                if (kVec4 && tw == 32) {
                    for (int p4 = tid; p4 < (GDN_CHUNK * 32) / 4; p4 += 256) {
                        const int r  = p4 >> 3;
                        const int c4 = (p4 & 7) << 2;
                        float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        if (r < tt) {
                            const float bg = bg_s[r];
                            const float4 kv = __ldg(reinterpret_cast<const float4*>(k_bh + static_cast<LongType>(t0 + r) * kS1 + d0 + c4));
                            val = make_float4(bg * kv.x, bg * kv.y, bg * kv.z, bg * kv.w);
                        }
                        bufH[(c4 + 0) * GDN_MMA_HALF64_STRIDE + r] = __half_as_ushort(__float2half_rn(val.x));
                        bufH[(c4 + 1) * GDN_MMA_HALF64_STRIDE + r] = __half_as_ushort(__float2half_rn(val.y));
                        bufH[(c4 + 2) * GDN_MMA_HALF64_STRIDE + r] = __half_as_ushort(__float2half_rn(val.z));
                        bufH[(c4 + 3) * GDN_MMA_HALF64_STRIDE + r] = __half_as_ushort(__float2half_rn(val.w));
                    }
                } else {
                    for (int p = tid; p < GDN_CHUNK * 32; p += 256) {
                        const int r  = p >> 5;
                        const int cc = p & 31;
                        float val = 0.0f;
                        if (r < tt && cc < tw) {
                            const LongType kidx = static_cast<LongType>(t0 + r) * kS1 + (d0 + cc) * kS3;
                            val = bg_s[r] * static_cast<float>(k_bh[kidx]);
                        }
                        bufH[cc * GDN_MMA_HALF64_STRIDE + r] = __half_as_ushort(__float2half_rn(val));
                    }
                }
            } else if constexpr (kIsHalfT) {
                if (kHalfVec4 && tw == 32) {
                    for (int p4 = tid; p4 < (GDN_CHUNK * 32) / 4; p4 += 256) {
                        const int r  = p4 >> 3;
                        const int c4 = (p4 & 7) << 2;
                        float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        if (r < tt) {
                            const float bg = bg_s[r];
                            const float4 kv = gdnLoadHalf4AsFloat4<T>(k_bh + static_cast<LongType>(t0 + r) * kS1 + d0 + c4);
                            val = make_float4(bg * kv.x, bg * kv.y, bg * kv.z, bg * kv.w);
                        }
                        bufH[(c4 + 0) * GDN_MMA_HALF64_STRIDE + r] = __half_as_ushort(__float2half_rn(val.x));
                        bufH[(c4 + 1) * GDN_MMA_HALF64_STRIDE + r] = __half_as_ushort(__float2half_rn(val.y));
                        bufH[(c4 + 2) * GDN_MMA_HALF64_STRIDE + r] = __half_as_ushort(__float2half_rn(val.z));
                        bufH[(c4 + 3) * GDN_MMA_HALF64_STRIDE + r] = __half_as_ushort(__float2half_rn(val.w));
                    }
                } else {
                    for (int p = tid; p < GDN_CHUNK * 32; p += 256) {
                        const int r  = p >> 5;
                        const int cc = p & 31;
                        float val = 0.0f;
                        if (r < tt && cc < tw) {
                            const LongType kidx = static_cast<LongType>(t0 + r) * kS1 + (d0 + cc) * kS3;
                            val = bg_s[r] * static_cast<float>(k_bh[kidx]);
                        }
                        bufH[cc * GDN_MMA_HALF64_STRIDE + r] = __half_as_ushort(__float2half_rn(val));
                    }
                }
            } else {
                for (int p = tid; p < GDN_CHUNK * 32; p += 256) {
                    const int r  = p >> 5;
                    const int cc = p & 31;
                    float val = 0.0f;
                    if (r < tt && cc < tw) {
                        const LongType kidx = static_cast<LongType>(t0 + r) * kS1 + (d0 + cc) * kS3;
                        val = bg_s[r] * static_cast<float>(k_bh[kidx]);
                    }
                    bufH[cc * GDN_MMA_HALF64_STRIDE + r] = __half_as_ushort(__float2half_rn(val));
                }
            }
            __syncthreads();

            float accKt[2][4] = {};
            for (int kk = 0; kk < kTriEnd; kk += 16) {
                const int kCol0 = kk + (t << 1);
                const int kCol1 = kCol0 + 8;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(AsH + (iBase + g)     * GDN_MMA_HALF64_STRIDE + kCol0);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(AsH + (iBase + g + 8) * GDN_MMA_HALF64_STRIDE + kCol0);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(AsH + (iBase + g)     * GDN_MMA_HALF64_STRIDE + kCol1);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(AsH + (iBase + g + 8) * GDN_MMA_HALF64_STRIDE + kCol1);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int col = cBase32 + nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(bufH + col * GDN_MMA_HALF64_STRIDE + kCol0);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(bufH + col * GDN_MMA_HALF64_STRIDE + kCol1);
                    gdnMmaM16N8K16Half<float16>(accKt[nt], a0, a1, a2, a3, b0, b1);
                }
            }

            uint16_t* Kt16 = reinterpret_cast<uint16_t*>(Kt);
            const bool kt16Vec2 = ((Dk & 1) == 0) && ((reinterpret_cast<uintptr_t>(Kt16) & 3u) == 0u);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int r0 = iBase + g;
                const int r1 = iBase + g + 8;
                const int c0 = cBase32 + nt * 8 + t * 2;
                const int c1 = c0 + 1;
                if (kt16Vec2 && d0 + c1 < Dk) {
                    const __half2 h0 = __floats2half2_rn(accKt[nt][0], accKt[nt][1]);
                    const __half2 h1 = __floats2half2_rn(accKt[nt][2], accKt[nt][3]);
                    __stcs(reinterpret_cast<uint32_t*>(Kt16 + kt_base + static_cast<LongType>(r0) * Dk + d0 + c0),
                           *reinterpret_cast<const uint32_t*>(&h0));
                    __stcs(reinterpret_cast<uint32_t*>(Kt16 + kt_base + static_cast<LongType>(r1) * Dk + d0 + c0),
                           *reinterpret_cast<const uint32_t*>(&h1));
                } else {
                    if (d0 + c0 < Dk) {
                        Kt16[kt_base + static_cast<LongType>(r0) * Dk + d0 + c0] =
                            __half_as_ushort(__float2half_rn(accKt[nt][0]));
                        Kt16[kt_base + static_cast<LongType>(r1) * Dk + d0 + c0] =
                            __half_as_ushort(__float2half_rn(accKt[nt][2]));
                    }
                    if (d0 + c1 < Dk) {
                        Kt16[kt_base + static_cast<LongType>(r0) * Dk + d0 + c1] =
                            __half_as_ushort(__float2half_rn(accKt[nt][1]));
                        Kt16[kt_base + static_cast<LongType>(r1) * Dk + d0 + c1] =
                            __half_as_ushort(__float2half_rn(accKt[nt][3]));
                    }
                }
            }
            __syncthreads();
            continue;
        }
        if constexpr (std::is_same<T, float>::value) {
            if (kVec4 && tw == 32) {
                for (int p4 = tid; p4 < (GDN_CHUNK * 32) / 4; p4 += 256) {
                    const int r  = p4 >> 3;
                    const int c4 = (p4 & 7) << 2;
                    float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (r < tt) {
                        const float bg = bg_s[r];
                        const float4 kv = __ldg(reinterpret_cast<const float4*>(k_bh + static_cast<LongType>(t0 + r) * kS1 + d0 + c4));
                        val = make_float4(bg * kv.x, bg * kv.y, bg * kv.z, bg * kv.w);
                    }
                    *reinterpret_cast<float4*>(buf0 + r * GDN_MMA_TILE_STRIDE + c4) = val;
                }
            } else {
                for (int p = tid; p < GDN_CHUNK * 32; p += 256) {
                    const int r  = p >> 5;
                    const int cc = p & 31;
                    float val = 0.0f;
                    if (r < tt && cc < tw) {
                        const LongType kidx = static_cast<LongType>(t0 + r) * kS1 + (d0 + cc) * kS3;
                        val = bg_s[r] * static_cast<float>(k_bh[kidx]);
                    }
                    buf0[r * GDN_MMA_TILE_STRIDE + cc] = val;
                }
            }
        } else if constexpr (kIsHalfT) {
            if (kHalfVec4 && tw == 32) {
                for (int p4 = tid; p4 < (GDN_CHUNK * 32) / 4; p4 += 256) {
                    const int r  = p4 >> 3;
                    const int c4 = (p4 & 7) << 2;
                    float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (r < tt) {
                        const float bg = bg_s[r];
                        const float4 kv = gdnLoadHalf4AsFloat4<T>(k_bh + static_cast<LongType>(t0 + r) * kS1 + d0 + c4);
                        val = make_float4(bg * kv.x, bg * kv.y, bg * kv.z, bg * kv.w);
                    }
                    *reinterpret_cast<float4*>(buf0 + r * GDN_MMA_TILE_STRIDE + c4) = val;
                }
            } else {
                for (int p = tid; p < GDN_CHUNK * 32; p += 256) {
                    const int r  = p >> 5;
                    const int cc = p & 31;
                    float val = 0.0f;
                    if (r < tt && cc < tw) {
                        const LongType kidx = static_cast<LongType>(t0 + r) * kS1 + (d0 + cc) * kS3;
                        val = bg_s[r] * static_cast<float>(k_bh[kidx]);
                    }
                    buf0[r * GDN_MMA_TILE_STRIDE + cc] = val;
                }
            }
        } else {
            for (int p = tid; p < GDN_CHUNK * 32; p += 256) {
                const int r  = p >> 5;
                const int cc = p & 31;
                float val = 0.0f;
                if (r < tt && cc < tw) {
                    const LongType kidx = static_cast<LongType>(t0 + r) * kS1 + (d0 + cc) * kS3;
                    val = bg_s[r] * static_cast<float>(k_bh[kidx]);
                }
                buf0[r * GDN_MMA_TILE_STRIDE + cc] = val;
            }
        }
        __syncthreads();

        // Kt_tile = As @ buf0
        float accKt[2][4] = {};
        for (int kk = 0; kk < kTriEnd; kk += 8) {
            const GdnFragA af = gdnPackFragA<kDual>(
                As[(iBase + g)     * GDN_MMA_MAT_STRIDE + (kk + t)],
                As[(iBase + g + 8) * GDN_MMA_MAT_STRIDE + (kk + t)],
                As[(iBase + g)     * GDN_MMA_MAT_STRIDE + (kk + t + 4)],
                As[(iBase + g + 8) * GDN_MMA_MAT_STRIDE + (kk + t + 4)]);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col = cBase32 + nt * 8 + g;
                gdnMmaAccum<kDual>(accKt[nt], af,
                                   buf0[(kk + t)     * GDN_MMA_TILE_STRIDE + col],
                                   buf0[(kk + t + 4) * GDN_MMA_TILE_STRIDE + col]);
            }
        }

        const bool ktVec2 = ((Dk & 1) == 0) && ((reinterpret_cast<uintptr_t>(Kt) & 7u) == 0u);
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int r0 = iBase + g;
            const int r1 = iBase + g + 8;
            const int c0 = cBase32 + nt * 8 + t * 2;
            const int c1 = c0 + 1;
            if (ktVec2 && d0 + c1 < Dk) {
                __stcs(reinterpret_cast<float2*>(Kt + kt_base + static_cast<LongType>(r0) * Dk + d0 + c0),
                       make_float2(accKt[nt][0], accKt[nt][1]));
                __stcs(reinterpret_cast<float2*>(Kt + kt_base + static_cast<LongType>(r1) * Dk + d0 + c0),
                       make_float2(accKt[nt][2], accKt[nt][3]));
            } else {
                if (d0 + c0 < Dk) {
                    Kt[kt_base + static_cast<LongType>(r0) * Dk + d0 + c0] = accKt[nt][0];
                    Kt[kt_base + static_cast<LongType>(r1) * Dk + d0 + c0] = accKt[nt][2];
                }
                if (d0 + c1 < Dk) {
                    Kt[kt_base + static_cast<LongType>(r0) * Dk + d0 + c1] = accKt[nt][1];
                    Kt[kt_base + static_cast<LongType>(r1) * Dk + d0 + c1] = accKt[nt][3];
                }
            }
        }
        __syncthreads();
    }

    // ---- Step 4: U0 = X @ (beta * V) (32-col tiles; MU0 eliminated algebraically) ----
    for (LongType d0 = 0; d0 < Dv; d0 += 32) {
        const int tw = static_cast<int>(min(static_cast<LongType>(32), Dv - d0));
        if constexpr (!kDual) {
            if constexpr (std::is_same<T, float>::value) {
                if (vVec4 && tw == 32) {
                    for (int p4 = tid; p4 < (GDN_CHUNK * 32) / 4; p4 += 256) {
                        const int r  = p4 >> 3;
                        const int c4 = (p4 & 7) << 2;
                        float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        if (r < tt) {
                            const float bt = bet_s[r];
                            const float4 vv = __ldg(reinterpret_cast<const float4*>(v_bh + static_cast<LongType>(t0 + r) * vS1 + d0 + c4));
                            val = make_float4(bt * vv.x, bt * vv.y, bt * vv.z, bt * vv.w);
                        }
                        bufH[(c4 + 0) * GDN_MMA_HALF64_STRIDE + r] = __half_as_ushort(__float2half_rn(val.x));
                        bufH[(c4 + 1) * GDN_MMA_HALF64_STRIDE + r] = __half_as_ushort(__float2half_rn(val.y));
                        bufH[(c4 + 2) * GDN_MMA_HALF64_STRIDE + r] = __half_as_ushort(__float2half_rn(val.z));
                        bufH[(c4 + 3) * GDN_MMA_HALF64_STRIDE + r] = __half_as_ushort(__float2half_rn(val.w));
                    }
                } else {
                    for (int p = tid; p < GDN_CHUNK * 32; p += 256) {
                        const int r  = p >> 5;
                        const int cc = p & 31;
                        float val = 0.0f;
                        if (r < tt && cc < tw) {
                            const LongType vidx = static_cast<LongType>(t0 + r) * vS1 + (d0 + cc) * vS3;
                            val = bet_s[r] * static_cast<float>(v_bh[vidx]);
                        }
                        bufH[cc * GDN_MMA_HALF64_STRIDE + r] = __half_as_ushort(__float2half_rn(val));
                    }
                }
            } else if constexpr (kIsHalfT) {
                if (vHalfVec4 && tw == 32) {
                    for (int p4 = tid; p4 < (GDN_CHUNK * 32) / 4; p4 += 256) {
                        const int r  = p4 >> 3;
                        const int c4 = (p4 & 7) << 2;
                        float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        if (r < tt) {
                            const float bt = bet_s[r];
                            const float4 vv = gdnLoadHalf4AsFloat4<T>(v_bh + static_cast<LongType>(t0 + r) * vS1 + d0 + c4);
                            val = make_float4(bt * vv.x, bt * vv.y, bt * vv.z, bt * vv.w);
                        }
                        bufH[(c4 + 0) * GDN_MMA_HALF64_STRIDE + r] = __half_as_ushort(__float2half_rn(val.x));
                        bufH[(c4 + 1) * GDN_MMA_HALF64_STRIDE + r] = __half_as_ushort(__float2half_rn(val.y));
                        bufH[(c4 + 2) * GDN_MMA_HALF64_STRIDE + r] = __half_as_ushort(__float2half_rn(val.z));
                        bufH[(c4 + 3) * GDN_MMA_HALF64_STRIDE + r] = __half_as_ushort(__float2half_rn(val.w));
                    }
                } else {
                    for (int p = tid; p < GDN_CHUNK * 32; p += 256) {
                        const int r  = p >> 5;
                        const int cc = p & 31;
                        float val = 0.0f;
                        if (r < tt && cc < tw) {
                            const LongType vidx = static_cast<LongType>(t0 + r) * vS1 + (d0 + cc) * vS3;
                            val = bet_s[r] * static_cast<float>(v_bh[vidx]);
                        }
                        bufH[cc * GDN_MMA_HALF64_STRIDE + r] = __half_as_ushort(__float2half_rn(val));
                    }
                }
            } else {
                for (int p = tid; p < GDN_CHUNK * 32; p += 256) {
                    const int r  = p >> 5;
                    const int cc = p & 31;
                    float val = 0.0f;
                    if (r < tt && cc < tw) {
                        const LongType vidx = static_cast<LongType>(t0 + r) * vS1 + (d0 + cc) * vS3;
                        val = bet_s[r] * static_cast<float>(v_bh[vidx]);
                    }
                    bufH[cc * GDN_MMA_HALF64_STRIDE + r] = __half_as_ushort(__float2half_rn(val));
                }
            }
            __syncthreads();

            float accU0[2][4] = {};
            for (int kk = 0; kk < kTriEnd; kk += 16) {
                const int kCol0 = kk + (t << 1);
                const int kCol1 = kCol0 + 8;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(AsH + (iBase + g)     * GDN_MMA_HALF64_STRIDE + kCol0);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(AsH + (iBase + g + 8) * GDN_MMA_HALF64_STRIDE + kCol0);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(AsH + (iBase + g)     * GDN_MMA_HALF64_STRIDE + kCol1);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(AsH + (iBase + g + 8) * GDN_MMA_HALF64_STRIDE + kCol1);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int col = cBase32 + nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(bufH + col * GDN_MMA_HALF64_STRIDE + kCol0);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(bufH + col * GDN_MMA_HALF64_STRIDE + kCol1);
                    gdnMmaM16N8K16Half<float16>(accU0[nt], a0, a1, a2, a3, b0, b1);
                }
            }
            const bool u0Vec2 = ((Dv & 1) == 0) && ((reinterpret_cast<uintptr_t>(U0) & 7u) == 0u);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int r0 = iBase + g;
                const int r1 = iBase + g + 8;
                const int c0 = cBase32 + nt * 8 + t * 2;
                const int c1 = c0 + 1;
                if (u0Vec2 && d0 + c1 < Dv) {
                    __stcs(reinterpret_cast<float2*>(U0 + u0_base + static_cast<LongType>(r0) * Dv + d0 + c0),
                           make_float2(accU0[nt][0], accU0[nt][1]));
                    __stcs(reinterpret_cast<float2*>(U0 + u0_base + static_cast<LongType>(r1) * Dv + d0 + c0),
                           make_float2(accU0[nt][2], accU0[nt][3]));
                } else {
                    if (d0 + c0 < Dv) {
                        U0[u0_base + static_cast<LongType>(r0) * Dv + d0 + c0] = accU0[nt][0];
                        U0[u0_base + static_cast<LongType>(r1) * Dv + d0 + c0] = accU0[nt][2];
                    }
                    if (d0 + c1 < Dv) {
                        U0[u0_base + static_cast<LongType>(r0) * Dv + d0 + c1] = accU0[nt][1];
                        U0[u0_base + static_cast<LongType>(r1) * Dv + d0 + c1] = accU0[nt][3];
                    }
                }
            }
            __syncthreads();
            continue;
        }
        if constexpr (std::is_same<T, float>::value) {
            if (vVec4 && tw == 32) {
                for (int p4 = tid; p4 < (GDN_CHUNK * 32) / 4; p4 += 256) {
                    const int r  = p4 >> 3;
                    const int c4 = (p4 & 7) << 2;
                    float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (r < tt) {
                        const float bt = bet_s[r];
                        const float4 vv = __ldg(reinterpret_cast<const float4*>(v_bh + static_cast<LongType>(t0 + r) * vS1 + d0 + c4));
                        val = make_float4(bt * vv.x, bt * vv.y, bt * vv.z, bt * vv.w);
                    }
                    *reinterpret_cast<float4*>(buf0 + r * GDN_MMA_TILE_STRIDE + c4) = val;
                }
            } else {
                for (int p = tid; p < GDN_CHUNK * 32; p += 256) {
                    const int r  = p >> 5;
                    const int cc = p & 31;
                    float val = 0.0f;
                    if (r < tt && cc < tw) {
                        const LongType vidx = static_cast<LongType>(t0 + r) * vS1 + (d0 + cc) * vS3;
                        val = bet_s[r] * static_cast<float>(v_bh[vidx]);
                    }
                    buf0[r * GDN_MMA_TILE_STRIDE + cc] = val;
                }
            }
        } else if constexpr (kIsHalfT) {
            if (vHalfVec4 && tw == 32) {
                for (int p4 = tid; p4 < (GDN_CHUNK * 32) / 4; p4 += 256) {
                    const int r  = p4 >> 3;
                    const int c4 = (p4 & 7) << 2;
                    float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (r < tt) {
                        const float bt = bet_s[r];
                        const float4 vv = gdnLoadHalf4AsFloat4<T>(v_bh + static_cast<LongType>(t0 + r) * vS1 + d0 + c4);
                        val = make_float4(bt * vv.x, bt * vv.y, bt * vv.z, bt * vv.w);
                    }
                    *reinterpret_cast<float4*>(buf0 + r * GDN_MMA_TILE_STRIDE + c4) = val;
                }
            } else {
                for (int p = tid; p < GDN_CHUNK * 32; p += 256) {
                    const int r  = p >> 5;
                    const int cc = p & 31;
                    float val = 0.0f;
                    if (r < tt && cc < tw) {
                        const LongType vidx = static_cast<LongType>(t0 + r) * vS1 + (d0 + cc) * vS3;
                        val = bet_s[r] * static_cast<float>(v_bh[vidx]);
                    }
                    buf0[r * GDN_MMA_TILE_STRIDE + cc] = val;
                }
            }
        } else {
            for (int p = tid; p < GDN_CHUNK * 32; p += 256) {
                const int r  = p >> 5;
                const int cc = p & 31;
                float val = 0.0f;
                if (r < tt && cc < tw) {
                    const LongType vidx = static_cast<LongType>(t0 + r) * vS1 + (d0 + cc) * vS3;
                    val = bet_s[r] * static_cast<float>(v_bh[vidx]);
                }
                buf0[r * GDN_MMA_TILE_STRIDE + cc] = val;
            }
        }
        __syncthreads();

        float accU0[2][4] = {};
        for (int kk = 0; kk < kTriEnd; kk += 8) {
            const GdnFragA af = gdnPackFragA<kDual>(
                As[(iBase + g)     * GDN_MMA_MAT_STRIDE + (kk + t)],
                As[(iBase + g + 8) * GDN_MMA_MAT_STRIDE + (kk + t)],
                As[(iBase + g)     * GDN_MMA_MAT_STRIDE + (kk + t + 4)],
                As[(iBase + g + 8) * GDN_MMA_MAT_STRIDE + (kk + t + 4)]);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col = cBase32 + nt * 8 + g;
                gdnMmaAccum<kDual>(accU0[nt], af,
                                   buf0[(kk + t)     * GDN_MMA_TILE_STRIDE + col],
                                   buf0[(kk + t + 4) * GDN_MMA_TILE_STRIDE + col]);
            }
        }
        const bool u0Vec2 = ((Dv & 1) == 0) && ((reinterpret_cast<uintptr_t>(U0) & 7u) == 0u);
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int r0 = iBase + g;
            const int r1 = iBase + g + 8;
            const int c0 = cBase32 + nt * 8 + t * 2;
            const int c1 = c0 + 1;
            if (u0Vec2 && d0 + c1 < Dv) {
                __stcs(reinterpret_cast<float2*>(U0 + u0_base + static_cast<LongType>(r0) * Dv + d0 + c0),
                       make_float2(accU0[nt][0], accU0[nt][1]));
                __stcs(reinterpret_cast<float2*>(U0 + u0_base + static_cast<LongType>(r1) * Dv + d0 + c0),
                       make_float2(accU0[nt][2], accU0[nt][3]));
            } else {
                if (d0 + c0 < Dv) {
                    U0[u0_base + static_cast<LongType>(r0) * Dv + d0 + c0] = accU0[nt][0];
                    U0[u0_base + static_cast<LongType>(r1) * Dv + d0 + c0] = accU0[nt][2];
                }
                if (d0 + c1 < Dv) {
                    U0[u0_base + static_cast<LongType>(r0) * Dv + d0 + c1] = accU0[nt][1];
                    U0[u0_base + static_cast<LongType>(r1) * Dv + d0 + c1] = accU0[nt][3];
                }
            }
        }
        __syncthreads();
    }
#endif
}

template <typename T, bool kDual = std::is_same<T, float>::value>
SD_KERNEL __launch_bounds__(256, 2) void gdnChunkScanMmaKernel(
    const T* __restrict__ q,
    const T* __restrict__ k,
    const float* __restrict__ Kt,
    const float* __restrict__ U0,
    const float* __restrict__ MIn,
    const float* __restrict__ lcgIn,
    const LongType* __restrict__ actualLen,
    const T* stateIn,
    T* stateOut,
    const int32_t* __restrict__ commitFlag,
    T* __restrict__ y,
    LongType B, LongType L, LongType H, LongType Dk, LongType Dv,
    LongType nC,
    LongType qkGroup,
    LongType qS0, LongType qS1, LongType qS2, LongType qS3,
    LongType kS0, LongType kS1, LongType kS2, LongType kS3,
    LongType yS0, LongType yS1, LongType yS2, LongType yS3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int dvBlk  = blockIdx.x;
    const int bh     = blockIdx.y;
    const int b      = bh / static_cast<int>(H);
    const int h      = bh % static_cast<int>(H);
    const int dv0    = dvBlk * GDN_DV_BLK;
    const int tid    = threadIdx.x;
    const int warpId = tid >> 5;  // 0..7
    const int lane   = tid & 31;  // 0..31
    const int g      = lane >> 2; // 0..7
    const int t      = lane & 3;  // 0..3
    const LongType effL = (actualLen != nullptr)
        ? max(static_cast<LongType>(0), min(L, *actualLen))
        : L;

    // 4x2 warp layout for U and y ([64, 32])
    const int wm42 = warpId >> 1;  // 0..3 (16 rows of i)
    const int wn42 = warpId & 1;   // 0..1 (16 cols of dv)
    // 2x4 warp layout for S update ([32, 64] per dt tile)
    const int wm24 = warpId >> 2;  // 0..1 (16 rows of dv)
    const int wn24 = warpId & 3;   // 0..3 (16 cols of dk)

    extern __shared__ char smem_raw[];
    float* S_s    = reinterpret_cast<float*>(smem_raw);             // [32 * 132]
    float* U_s    = S_s    + GDN_DV_BLK * GDN_MMA_S_STRIDE;         // [64 * 40]
    float* tile_s = U_s    + GDN_CHUNK * GDN_MMA_U_STRIDE;          // [max(64*68, 2*64*36) = 4,608]
    float* r_s    = tile_s + GDN_MMA_SCAN_TILE_FLOATS;              // [64]
    float* eg_s   = r_s    + GDN_CHUNK;                             // [64]
    float* tileKt_s = tile_s;
    float* tileQ_s  = tile_s + GDN_CHUNK * GDN_MMA_K32_STRIDE;

    // Coalesced load of initial recurrent state slice [32, Dk] from stateIn (adjacent threads read contiguous dv = 0..31)
    const LongType stateBase = (static_cast<LongType>(b) * H + h) * Dk * Dv;
    for (int p = tid; p < GDN_DV_BLK * 128; p += 256) {
        const int dk = p >> 5;
        const int dv = p & 31;
        S_s[dv * GDN_MMA_S_STRIDE + dk] = (stateIn != nullptr && dk < static_cast<int>(Dk))
            ? static_cast<float>(stateIn[stateBase + static_cast<LongType>(dk) * Dv + (dv0 + dv)])
            : 0.0f;
    }
    __syncthreads();

    const T* q_bh = q + static_cast<LongType>(b) * qS0 + static_cast<LongType>(h / qkGroup) * qS2;
    const T* k_bh = k + static_cast<LongType>(b) * kS0 + static_cast<LongType>(h / qkGroup) * kS2;
    T* y_bh       = y + static_cast<LongType>(b) * yS0 + static_cast<LongType>(h) * yS2;
    const int iBase  = wm42 * 16;
    const int dvBase = wn42 * 16;
    const bool u0Vec2 = ((Dv & 1) == 0) && ((dv0 & 1) == 0) &&
                        ((reinterpret_cast<uintptr_t>(U0) & 7u) == 0u);
    const bool ktScanVec4 = ((Dk & 3) == 0) && ((reinterpret_cast<uintptr_t>(Kt) & 15u) == 0u);
    const bool mScanVec4  = ((reinterpret_cast<uintptr_t>(MIn) & 15u) == 0u);
    constexpr bool kIsHalfT = std::is_same<T, bfloat16>::value || std::is_same<T, float16>::value;
    const bool qScanVec4  = std::is_same<T, float>::value && (qS3 == 1) && ((qS1 & 3) == 0) &&
                            ((reinterpret_cast<uintptr_t>(q_bh) & 15u) == 0u);
    const bool kScanVec4  = std::is_same<T, float>::value && (kS3 == 1) && ((kS1 & 3) == 0) &&
                            ((reinterpret_cast<uintptr_t>(k_bh) & 15u) == 0u);
    const bool yScanVec2  = std::is_same<T, float>::value && (yS3 == 1) && ((yS1 & 1) == 0) &&
                            ((dv0 & 1) == 0) && ((reinterpret_cast<uintptr_t>(y_bh) & 7u) == 0u);
    const bool qHalfVec4  = kIsHalfT && (qS3 == 1) && ((qS1 & 3) == 0) &&
                            ((reinterpret_cast<uintptr_t>(q_bh) & 7u) == 0u);
    const bool kHalfVec4  = kIsHalfT && (kS3 == 1) && ((kS1 & 3) == 0) &&
                            ((reinterpret_cast<uintptr_t>(k_bh) & 7u) == 0u);
    const bool yHalfVec2  = kIsHalfT && (yS3 == 1) && ((yS1 & 1) == 0) &&
                            ((dv0 & 1) == 0) && ((reinterpret_cast<uintptr_t>(y_bh) & 3u) == 0u);

    for (int c = 0; c < static_cast<int>(nC); ++c) {
        const int t0 = c * GDN_CHUNK;
        const int tv = static_cast<int>(min(static_cast<LongType>(GDN_CHUNK), L - static_cast<LongType>(t0)));
        const int tt = static_cast<int>(max(static_cast<LongType>(0), min(static_cast<LongType>(tv), effL - static_cast<LongType>(t0))));
        const LongType chunk_off = (static_cast<LongType>(b) * H + h) * nC * GDN_CHUNK
                                 + static_cast<LongType>(c) * GDN_CHUNK;
        const LongType io_off = ((static_cast<LongType>(b) * H + h) * nC + c) * static_cast<LongType>(GDN_CHUNK);

        if (tt > 0) {
            const bool qHalfVec8 = kIsHalfT && (qS3 == 1) && ((qS1 & 7) == 0) &&
                                   ((reinterpret_cast<uintptr_t>(q_bh) & 15u) == 0u);
            const bool useFp16DoubleBufB1 =
                (!kDual) && ktScanVec4 && ((Dk & 31) == 0) && (Dk >= 32) &&
                ((std::is_same<T, float>::value && qScanVec4) || qHalfVec8);
            const bool useDoubleBufB1 =
                (!useFp16DoubleBufB1) &&
                ktScanVec4 && ((Dk & 15) == 0) && (Dk >= 16) &&
                ((std::is_same<T, float>::value && qScanVec4) || (kIsHalfT && qHalfVec4));
            const int i16  = tid >> 2;         // 0..63
            const int d4_16 = (tid & 3) << 2;  // 0, 4, 8, 12
            const int d8_32 = (tid & 3) << 3;  // 0, 8, 16, 24
            constexpr int kStage16Floats = 2 * GDN_CHUNK * GDN_MMA_K16_STRIDE; // 2,560
            constexpr int kTile16Floats  = GDN_CHUNK * GDN_MMA_K16_STRIDE;     // 1,280
            constexpr int kTileH32       = GDN_CHUNK * GDN_MMA_HALF32_STRIDE;  // 2,560 uint16_t (5,120 B)
            constexpr int kStageH32      = 2 * kTileH32;                       // 5,120 uint16_t (10,240 B; 2 stages = 20,480 B)

            // Overlap stage-0 Kt+Q fetch with r_s/eg_s expf computation.
            const uint16_t* Kt16 = reinterpret_cast<const uint16_t*>(Kt);
            uint16_t* tileH = reinterpret_cast<uint16_t*>(tile_s);
            uint2 ktHalfPref0 = make_uint2(0u, 0u);
            uint4 qFp16Pref0 = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (!kDual) {
                if (useFp16DoubleBufB1) {
                    uint16_t* ktDst0 = tileH;
                    uint16_t* qDst0  = tileH + kTileH32;
                    gdnCpAsyncCg16(ktDst0 + i16 * GDN_MMA_HALF32_STRIDE + d8_32,
                                   Kt16 + io_off * Dk + static_cast<LongType>(i16) * Dk + d8_32, 16);
                    if constexpr (std::is_same<T, float16>::value) {
                        const void* qSrc0 = (i16 < tt)
                            ? static_cast<const void*>(q_bh + static_cast<LongType>(t0 + i16) * qS1 + d8_32)
                            : static_cast<const void*>(q_bh);
                        gdnCpAsyncCg16(qDst0 + i16 * GDN_MMA_HALF32_STRIDE + d8_32, qSrc0, (i16 < tt) ? 16 : 0);
                    } else {
                        qFp16Pref0 = (i16 < tt)
                            ? gdnLoad8AsFp16Uint4<T>(q_bh + static_cast<LongType>(t0 + i16) * qS1 + d8_32)
                            : make_uint4(0u, 0u, 0u, 0u);
                    }
                    gdnCpAsyncCommit();
                }
            }
            if (useDoubleBufB1) {
                float* ktDst0 = tile_s;
                float* qDst0  = tile_s + kTile16Floats;
                if constexpr (!kDual) {
                    ktHalfPref0 = __ldg(reinterpret_cast<const uint2*>(
                        Kt16 + io_off * Dk + static_cast<LongType>(i16) * Dk + d4_16));
                } else {
                    gdnCpAsyncCg16(ktDst0 + i16 * GDN_MMA_K16_STRIDE + d4_16,
                                   Kt + io_off * Dk + static_cast<LongType>(i16) * Dk + d4_16, 16);
                }
                if constexpr (std::is_same<T, float>::value) {
                    const void* qSrc0 = (i16 < tt)
                        ? static_cast<const void*>(q_bh + static_cast<LongType>(t0 + i16) * qS1 + d4_16)
                        : static_cast<const void*>(q_bh);
                    gdnCpAsyncCg16(qDst0 + i16 * GDN_MMA_K16_STRIDE + d4_16, qSrc0, (i16 < tt) ? 16 : 0);
                }
                if constexpr (kDual || std::is_same<T, float>::value) {
                    gdnCpAsyncCommit();
                }
                if constexpr (kIsHalfT) {
                    *reinterpret_cast<float4*>(qDst0 + i16 * GDN_MMA_K16_STRIDE + d4_16) = (i16 < tt)
                        ? gdnLoadHalf4AsFloat4<T>(q_bh + static_cast<LongType>(t0 + i16) * qS1 + d4_16)
                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }

            const float lcgLast = __ldg(lcgIn + chunk_off + GDN_CHUNK - 1);
            const float gateScale = __expf(lcgLast);
            if (tid < GDN_CHUNK) {
                const float lv = __ldg(lcgIn + chunk_off + tid);
                r_s[tid]  = __expf(lcgLast - lv);
                eg_s[tid] = __expf(lv);
            }
            if constexpr (!kDual) {
                if (useFp16DoubleBufB1) {
                    if constexpr (!std::is_same<T, float16>::value) {
                        *reinterpret_cast<uint4*>(tileH + kTileH32 + i16 * GDN_MMA_HALF32_STRIDE + d8_32) = qFp16Pref0;
                    }
                    gdnCpAsyncWait<0>();
                }
            }
            if (useDoubleBufB1) {
                if constexpr (!kDual) {
                    const float2 h01 = __half22float2(*reinterpret_cast<const __half2*>(&ktHalfPref0.x));
                    const float2 h23 = __half22float2(*reinterpret_cast<const __half2*>(&ktHalfPref0.y));
                    *reinterpret_cast<float4*>(tile_s + i16 * GDN_MMA_K16_STRIDE + d4_16) =
                        make_float4(h01.x, h01.y, h23.x, h23.y);
                }
                if constexpr (kDual || std::is_same<T, float>::value) {
                    gdnCpAsyncWait<0>();
                }
            }
            __syncthreads();

            // ---- Fused B1 (Kt @ S) + B2b (Q @ S) in ONE pass over S_s ----
            float accU[2][4] = {};
            float accQ[2][4] = {};
            if constexpr (!kDual) {
                if (useFp16DoubleBufB1) {
                    // 2x Tensor Core throughput: direct cp.async 64x32 FP16 Kt + FP16 Q with m16n8k16.f16
                    // while keeping recurrent state S_s in exact FP32 in SMEM.
                    const int numSteps32 = static_cast<int>(Dk >> 5);
                    for (int step = 0; step < numSteps32; ++step) {
                        const int cur = step & 1;
                        const int nxt = cur ^ 1;
                        const LongType dt = static_cast<LongType>(step) << 5;
                        uint4 qPrefNext = make_uint4(0u, 0u, 0u, 0u);
                        if (step + 1 < numSteps32) {
                            const LongType dtNext = dt + 32;
                            uint16_t* ktDst = tileH + nxt * kStageH32;
                            uint16_t* qDst  = ktDst + kTileH32;
                            gdnCpAsyncCg16(ktDst + i16 * GDN_MMA_HALF32_STRIDE + d8_32,
                                           Kt16 + io_off * Dk + static_cast<LongType>(i16) * Dk + dtNext + d8_32, 16);
                            if constexpr (std::is_same<T, float16>::value) {
                                const void* qSrc = (i16 < tt)
                                    ? static_cast<const void*>(q_bh + static_cast<LongType>(t0 + i16) * qS1 + dtNext + d8_32)
                                    : static_cast<const void*>(q_bh);
                                gdnCpAsyncCg16(qDst + i16 * GDN_MMA_HALF32_STRIDE + d8_32, qSrc, (i16 < tt) ? 16 : 0);
                            } else {
                                qPrefNext = (i16 < tt)
                                    ? gdnLoad8AsFp16Uint4<T>(q_bh + static_cast<LongType>(t0 + i16) * qS1 + dtNext + d8_32)
                                    : make_uint4(0u, 0u, 0u, 0u);
                            }
                            gdnCpAsyncCommit();
                        }
                        const uint16_t* ktCur = tileH + cur * kStageH32;
                        const uint16_t* qCur  = ktCur + kTileH32;
                        #pragma unroll
                        for (int kk = 0; kk < 32; kk += 16) {
                            const int kCol0 = kk + (t << 1);
                            const int kCol1 = kCol0 + 8;
                            const uint32_t kt0 = *reinterpret_cast<const uint32_t*>(ktCur + (iBase + g)     * GDN_MMA_HALF32_STRIDE + kCol0);
                            const uint32_t kt1 = *reinterpret_cast<const uint32_t*>(ktCur + (iBase + g + 8) * GDN_MMA_HALF32_STRIDE + kCol0);
                            const uint32_t kt2 = *reinterpret_cast<const uint32_t*>(ktCur + (iBase + g)     * GDN_MMA_HALF32_STRIDE + kCol1);
                            const uint32_t kt3 = *reinterpret_cast<const uint32_t*>(ktCur + (iBase + g + 8) * GDN_MMA_HALF32_STRIDE + kCol1);
                            const uint32_t q0  = *reinterpret_cast<const uint32_t*>(qCur  + (iBase + g)     * GDN_MMA_HALF32_STRIDE + kCol0);
                            const uint32_t q1  = *reinterpret_cast<const uint32_t*>(qCur  + (iBase + g + 8) * GDN_MMA_HALF32_STRIDE + kCol0);
                            const uint32_t q2  = *reinterpret_cast<const uint32_t*>(qCur  + (iBase + g)     * GDN_MMA_HALF32_STRIDE + kCol1);
                            const uint32_t q3  = *reinterpret_cast<const uint32_t*>(qCur  + (iBase + g + 8) * GDN_MMA_HALF32_STRIDE + kCol1);
                            #pragma unroll
                            for (int nt = 0; nt < 2; ++nt) {
                                const int dv = dvBase + nt * 8 + g;
                                const float2 s01 = *reinterpret_cast<const float2*>(S_s + dv * GDN_MMA_S_STRIDE + (dt + kCol0));
                                const float2 s23 = *reinterpret_cast<const float2*>(S_s + dv * GDN_MMA_S_STRIDE + (dt + kCol1));
                                const uint32_t sb0 = gdnFloat2ToFp16Pair(s01.x, s01.y);
                                const uint32_t sb1 = gdnFloat2ToFp16Pair(s23.x, s23.y);
                                gdnMmaM16N8K16Half<float16>(accU[nt], kt0, kt1, kt2, kt3, sb0, sb1);
                                gdnMmaM16N8K16Half<float16>(accQ[nt], q0, q1, q2, q3, sb0, sb1);
                            }
                        }
                        if (step + 1 < numSteps32) {
                            if constexpr (!std::is_same<T, float16>::value) {
                                uint16_t* qDst = tileH + nxt * kStageH32 + kTileH32;
                                *reinterpret_cast<uint4*>(qDst + i16 * GDN_MMA_HALF32_STRIDE + d8_32) = qPrefNext;
                            }
                            gdnCpAsyncWait<0>();
                        }
                        __syncthreads();
                    }
                }
            }
            if (useDoubleBufB1) {
                const int numSteps16 = static_cast<int>(Dk >> 4);
                for (int step = 0; step < numSteps16; ++step) {
                    const int cur = step & 1;
                    const int nxt = cur ^ 1;
                    const LongType dt = static_cast<LongType>(step) << 4;
                    uint2 ktHalfPrefNext = make_uint2(0u, 0u);
                    if (step + 1 < numSteps16) {
                        const LongType dtNext = dt + 16;
                        float* ktDst = tile_s + nxt * kStage16Floats;
                        float* qDst  = ktDst + kTile16Floats;
                        if constexpr (!kDual) {
                            ktHalfPrefNext = __ldg(reinterpret_cast<const uint2*>(
                                Kt16 + io_off * Dk + static_cast<LongType>(i16) * Dk + dtNext + d4_16));
                        } else {
                            gdnCpAsyncCg16(ktDst + i16 * GDN_MMA_K16_STRIDE + d4_16,
                                           Kt + io_off * Dk + static_cast<LongType>(i16) * Dk + dtNext + d4_16, 16);
                        }
                        if constexpr (std::is_same<T, float>::value) {
                            const void* qSrc = (i16 < tt)
                                ? static_cast<const void*>(q_bh + static_cast<LongType>(t0 + i16) * qS1 + dtNext + d4_16)
                                : static_cast<const void*>(q_bh);
                            gdnCpAsyncCg16(qDst + i16 * GDN_MMA_K16_STRIDE + d4_16, qSrc, (i16 < tt) ? 16 : 0);
                        }
                        if constexpr (kDual || std::is_same<T, float>::value) {
                            gdnCpAsyncCommit();
                        }
                        if constexpr (kIsHalfT) {
                            *reinterpret_cast<float4*>(qDst + i16 * GDN_MMA_K16_STRIDE + d4_16) = (i16 < tt)
                                ? gdnLoadHalf4AsFloat4<T>(q_bh + static_cast<LongType>(t0 + i16) * qS1 + dtNext + d4_16)
                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        }
                    }
                    const float* ktCur = tile_s + cur * kStage16Floats;
                    const float* qCur  = ktCur + kTile16Floats;
                    #pragma unroll
                    for (int kk = 0; kk < 16; kk += 8) {
                        const GdnFragA afKt = gdnPackFragA<kDual>(
                            ktCur[(iBase + g)     * GDN_MMA_K16_STRIDE + (kk + t)],
                            ktCur[(iBase + g + 8) * GDN_MMA_K16_STRIDE + (kk + t)],
                            ktCur[(iBase + g)     * GDN_MMA_K16_STRIDE + (kk + t + 4)],
                            ktCur[(iBase + g + 8) * GDN_MMA_K16_STRIDE + (kk + t + 4)]);
                        const GdnFragA afQ = gdnPackFragA<kDual>(
                            qCur[(iBase + g)     * GDN_MMA_K16_STRIDE + (kk + t)],
                            qCur[(iBase + g + 8) * GDN_MMA_K16_STRIDE + (kk + t)],
                            qCur[(iBase + g)     * GDN_MMA_K16_STRIDE + (kk + t + 4)],
                            qCur[(iBase + g + 8) * GDN_MMA_K16_STRIDE + (kk + t + 4)]);
                        #pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            const int dv = dvBase + nt * 8 + g;
                            const GdnFragB sb = gdnPackFragB<kDual>(
                                S_s[dv * GDN_MMA_S_STRIDE + (dt + kk + t)],
                                S_s[dv * GDN_MMA_S_STRIDE + (dt + kk + t + 4)]);
                            gdnMmaAccumB<kDual>(accU[nt], afKt, sb);
                            gdnMmaAccumB<kDual>(accQ[nt], afQ, sb);
                        }
                    }
                    if (step + 1 < numSteps16) {
                        if constexpr (!kDual) {
                            float* ktDst = tile_s + nxt * kStage16Floats;
                            const float2 h01 = __half22float2(*reinterpret_cast<const __half2*>(&ktHalfPrefNext.x));
                            const float2 h23 = __half22float2(*reinterpret_cast<const __half2*>(&ktHalfPrefNext.y));
                            *reinterpret_cast<float4*>(ktDst + i16 * GDN_MMA_K16_STRIDE + d4_16) =
                                make_float4(h01.x, h01.y, h23.x, h23.y);
                        }
                        if constexpr (kDual || std::is_same<T, float>::value) {
                            gdnCpAsyncWait<0>();
                        }
                    }
                    __syncthreads();
                }
            }
            if (!useFp16DoubleBufB1 && !useDoubleBufB1) {
            for (LongType dt = 0; dt < Dk; dt += 32) {
                const int tw = static_cast<int>(min(static_cast<LongType>(32), Dk - dt));
                bool usedAsync = false;
                if constexpr (!kDual) {
                    for (int p = tid; p < GDN_CHUNK * 32; p += 256) {
                        const int i  = p >> 5;
                        const int dd = p & 31;
                        tileKt_s[i * GDN_MMA_K32_STRIDE + dd] = (dd < tw)
                            ? __half2float(__ushort_as_half(__ldg(Kt16 + io_off * Dk + static_cast<LongType>(i) * Dk + dt + dd)))
                            : 0.0f;
                    }
                } else if (tw == 32 && ktScanVec4) {
                    for (int p4 = tid; p4 < (GDN_CHUNK * 32) / 4; p4 += 256) {
                        const int i  = p4 >> 3;
                        const int d4 = (p4 & 7) << 2;
                        gdnCpAsyncCg16(tileKt_s + i * GDN_MMA_K32_STRIDE + d4,
                                       Kt + io_off * Dk + static_cast<LongType>(i) * Dk + dt + d4, 16);
                    }
                    usedAsync = true;
                } else {
                    for (int p = tid; p < GDN_CHUNK * 32; p += 256) {
                        const int i  = p >> 5;
                        const int dd = p & 31;
                        tileKt_s[i * GDN_MMA_K32_STRIDE + dd] = (dd < tw)
                            ? __ldg(Kt + io_off * Dk + static_cast<LongType>(i) * Dk + dt + dd)
                            : 0.0f;
                    }
                }
                if constexpr (std::is_same<T, float>::value) {
                    if (tw == 32 && qScanVec4) {
                        for (int p4 = tid; p4 < (GDN_CHUNK * 32) / 4; p4 += 256) {
                            const int i  = p4 >> 3;
                            const int d4 = (p4 & 7) << 2;
                            const void* src = (i < tt)
                                ? static_cast<const void*>(q_bh + static_cast<LongType>(t0 + i) * qS1 + dt + d4)
                                : static_cast<const void*>(q_bh);
                            gdnCpAsyncCg16(tileQ_s + i * GDN_MMA_K32_STRIDE + d4, src, (i < tt) ? 16 : 0);
                        }
                        usedAsync = true;
                    } else {
                        for (int p = tid; p < GDN_CHUNK * 32; p += 256) {
                            const int i  = p >> 5;
                            const int dd = p & 31;
                            float qv = 0.0f;
                            if (i < tt && dd < tw) {
                                qv = static_cast<float>(q_bh[static_cast<LongType>(t0 + i) * qS1 + (dt + dd) * qS3]);
                            }
                            tileQ_s[i * GDN_MMA_K32_STRIDE + dd] = qv;
                        }
                    }
                } else {
                    for (int p = tid; p < GDN_CHUNK * 32; p += 256) {
                        const int i  = p >> 5;
                        const int dd = p & 31;
                        float qv = 0.0f;
                        if (i < tt && dd < tw) {
                            qv = static_cast<float>(q_bh[static_cast<LongType>(t0 + i) * qS1 + (dt + dd) * qS3]);
                        }
                        tileQ_s[i * GDN_MMA_K32_STRIDE + dd] = qv;
                    }
                }
                if (usedAsync) {
                    gdnCpAsyncCommit();
                    gdnCpAsyncWait<0>();
                }
                __syncthreads();

                for (int kk = 0; kk < tw; kk += 8) {
                    const GdnFragA afKt = gdnPackFragA<kDual>(
                        tileKt_s[(iBase + g)     * GDN_MMA_K32_STRIDE + (kk + t)],
                        tileKt_s[(iBase + g + 8) * GDN_MMA_K32_STRIDE + (kk + t)],
                        tileKt_s[(iBase + g)     * GDN_MMA_K32_STRIDE + (kk + t + 4)],
                        tileKt_s[(iBase + g + 8) * GDN_MMA_K32_STRIDE + (kk + t + 4)]);
                    const GdnFragA afQ = gdnPackFragA<kDual>(
                        tileQ_s[(iBase + g)     * GDN_MMA_K32_STRIDE + (kk + t)],
                        tileQ_s[(iBase + g + 8) * GDN_MMA_K32_STRIDE + (kk + t)],
                        tileQ_s[(iBase + g)     * GDN_MMA_K32_STRIDE + (kk + t + 4)],
                        tileQ_s[(iBase + g + 8) * GDN_MMA_K32_STRIDE + (kk + t + 4)]);
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int dv = dvBase + nt * 8 + g;
                        const GdnFragB sb = gdnPackFragB<kDual>(
                            S_s[dv * GDN_MMA_S_STRIDE + (dt + kk + t)],
                            S_s[dv * GDN_MMA_S_STRIDE + (dt + kk + t + 4)]);
                        gdnMmaAccumB<kDual>(accU[nt], afKt, sb);
                        gdnMmaAccumB<kDual>(accQ[nt], afQ, sb);
                    }
                }
                __syncthreads();
            }
            }

            // Launch async lower-triangular MIn[64x64] staging into tile_s (skipping upper-triangular
            // 16x16 blocks c >= (i & ~15) + 16 that B2a never reads — saves 37.5% of MIn DRAM traffic).
            const LongType m_base = ((static_cast<LongType>(b) * H + h) * nC + c)
                                  * static_cast<LongType>(GDN_CHUNK * GDN_CHUNK);
            uint16_t* mH_b2a  = tileH;                                        // [64 x 72] = 9,216 B
            uint16_t* uTH_b2a = mH_b2a + GDN_CHUNK * GDN_MMA_HALF64_STRIDE;   // [32 x 72] = 4,608 B
            if constexpr (!kDual) {
                // Direct cp.async.cg 16B loads of FP16 MIn into mH_b2a (zero unpack, overlapped with U0).
                const uint16_t* MIn16 = reinterpret_cast<const uint16_t*>(MIn);
                const int i0  = tid >> 3;
                const int c80 = (tid & 7) << 3;
                if (c80 < (i0 & ~15) + 16) {
                    gdnCpAsyncCg16(mH_b2a + i0 * GDN_MMA_HALF64_STRIDE + c80,
                                   MIn16 + m_base + static_cast<LongType>(i0) * GDN_CHUNK + c80, 16);
                }
                const int i1  = (tid + 256) >> 3;
                const int c81 = ((tid + 256) & 7) << 3;
                if (c81 < (i1 & ~15) + 16) {
                    gdnCpAsyncCg16(mH_b2a + i1 * GDN_MMA_HALF64_STRIDE + c81,
                                   MIn16 + m_base + static_cast<LongType>(i1) * GDN_CHUNK + c81, 16);
                }
                gdnCpAsyncCommit();
            } else if (mScanVec4) {
                for (int p4 = tid; p4 < (GDN_CHUNK * GDN_CHUNK) / 4; p4 += 256) {
                    const int i  = p4 >> 4;
                    const int c4 = (p4 & 15) << 2;
                    if (c4 < (i & ~15) + 16) {
                        gdnCpAsyncCg16(tile_s + i * GDN_MMA_K64_STRIDE + c4,
                                       MIn + m_base + static_cast<LongType>(i) * GDN_CHUNK + c4, 16);
                    }
                }
                gdnCpAsyncCommit();
            } else {
                for (int p4 = tid; p4 < (GDN_CHUNK * GDN_CHUNK) / 4; p4 += 256) {
                    const int i  = p4 >> 4;
                    const int c4 = (p4 & 15) << 2;
                    if (c4 < (i & ~15) + 16) {
                        const float4 vec = __ldg(reinterpret_cast<const float4*>(
                            MIn + m_base + static_cast<LongType>(i) * GDN_CHUNK + c4));
                        *reinterpret_cast<float4*>(tile_s + i * GDN_MMA_K64_STRIDE + c4) = vec;
                    }
                }
            }

            if (u0Vec2) {
                const int r0 = iBase + g;
                const int r1 = iBase + g + 8;
                const float* u0Base = U0 + io_off * Dv;
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int d0 = dvBase + nt * 8 + t * 2;
                    float v00 = 0.0f, v01 = 0.0f, v10 = 0.0f, v11 = 0.0f;
                    if (r0 < tt) {
                        const float2 u0p = __ldcs(reinterpret_cast<const float2*>(
                            u0Base + static_cast<LongType>(r0) * Dv + (dv0 + d0)));
                        v00 = u0p.x - accU[nt][0];
                        v01 = u0p.y - accU[nt][1];
                    }
                    U_s[r0 * GDN_MMA_U_STRIDE + d0]     = v00;
                    U_s[r0 * GDN_MMA_U_STRIDE + d0 + 1] = v01;
                    if (r1 < tt) {
                        const float2 u0p = __ldcs(reinterpret_cast<const float2*>(
                            u0Base + static_cast<LongType>(r1) * Dv + (dv0 + d0)));
                        v10 = u0p.x - accU[nt][2];
                        v11 = u0p.y - accU[nt][3];
                    }
                    U_s[r1 * GDN_MMA_U_STRIDE + d0]     = v10;
                    U_s[r1 * GDN_MMA_U_STRIDE + d0 + 1] = v11;
                    if constexpr (!kDual) {
                        uTH_b2a[d0       * GDN_MMA_HALF64_STRIDE + r0] = __half_as_ushort(__float2half_rn(v00));
                        uTH_b2a[(d0 + 1) * GDN_MMA_HALF64_STRIDE + r0] = __half_as_ushort(__float2half_rn(v01));
                        uTH_b2a[d0       * GDN_MMA_HALF64_STRIDE + r1] = __half_as_ushort(__float2half_rn(v10));
                        uTH_b2a[(d0 + 1) * GDN_MMA_HALF64_STRIDE + r1] = __half_as_ushort(__float2half_rn(v11));
                    }
                }
            } else {
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int rows[4] = {iBase + g, iBase + g, iBase + g + 8, iBase + g + 8};
                    const int dvs[4]  = {dvBase + nt * 8 + t * 2, dvBase + nt * 8 + t * 2 + 1,
                                         dvBase + nt * 8 + t * 2, dvBase + nt * 8 + t * 2 + 1};
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int row = rows[e];
                        const int dv  = dvs[e];
                        float val = 0.0f;
                        if (row < tt) {
                            const float u0v = __ldg(U0 + io_off * Dv + static_cast<LongType>(row) * Dv + (dv0 + dv));
                            val = u0v - accU[nt][e];
                        }
                        U_s[row * GDN_MMA_U_STRIDE + dv] = val;
                        if constexpr (!kDual) {
                            uTH_b2a[dv * GDN_MMA_HALF64_STRIDE + row] = __half_as_ushort(__float2half_rn(val));
                        }
                    }
                }
            }
            if constexpr (!kDual) {
                gdnCpAsyncWait<0>();
            } else if (mScanVec4) {
                gdnCpAsyncWait<0>();
            }
            __syncthreads();

            // ---- B2a: accY[i, dv] = sum_{j<=i} M[i, j] * U_corr[j, dv] (lower-triangular skip) ----
            float accY[2][4] = {};
            const int kTriEnd = (wm42 + 1) * 16;
            if constexpr (!kDual) {
                for (int kk = 0; kk < kTriEnd; kk += 16) {
                    const int kCol0 = kk + (t << 1);
                    const int kCol1 = kCol0 + 8;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(mH_b2a + (iBase + g)     * GDN_MMA_HALF64_STRIDE + kCol0);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(mH_b2a + (iBase + g + 8) * GDN_MMA_HALF64_STRIDE + kCol0);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(mH_b2a + (iBase + g)     * GDN_MMA_HALF64_STRIDE + kCol1);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(mH_b2a + (iBase + g + 8) * GDN_MMA_HALF64_STRIDE + kCol1);
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int dv = dvBase + nt * 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(uTH_b2a + dv * GDN_MMA_HALF64_STRIDE + kCol0);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(uTH_b2a + dv * GDN_MMA_HALF64_STRIDE + kCol1);
                        gdnMmaM16N8K16Half<float16>(accY[nt], a0, a1, a2, a3, b0, b1);
                    }
                }
            } else {
                for (int kk = 0; kk < kTriEnd; kk += 8) {
                    const GdnFragA af = gdnPackFragA<kDual>(
                        tile_s[(iBase + g)     * GDN_MMA_K64_STRIDE + (kk + t)],
                        tile_s[(iBase + g + 8) * GDN_MMA_K64_STRIDE + (kk + t)],
                        tile_s[(iBase + g)     * GDN_MMA_K64_STRIDE + (kk + t + 4)],
                        tile_s[(iBase + g + 8) * GDN_MMA_K64_STRIDE + (kk + t + 4)]);
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int dv = dvBase + nt * 8 + g;
                        gdnMmaAccum<kDual>(accY[nt], af,
                                           U_s[(kk + t)     * GDN_MMA_U_STRIDE + dv],
                                           U_s[(kk + t + 4) * GDN_MMA_U_STRIDE + dv]);
                    }
                }
            }
            __syncthreads();

            // Pre-stage B3's first K[64x64] tile via cp.async so it overlaps with U_s *= r_s and y global stores.
            const bool kPreStaged0 = kDual && std::is_same<T, float>::value && kScanVec4 && (Dk >= 64);
            if constexpr (kDual && std::is_same<T, float>::value) {
                if (kPreStaged0) {
                    for (int p4 = tid; p4 < (GDN_CHUNK * 64) / 4; p4 += 256) {
                        const int i  = p4 >> 4;
                        const int d4 = (p4 & 15) << 2;
                        const void* src = (i < tt)
                            ? static_cast<const void*>(k_bh + static_cast<LongType>(t0 + i) * kS1 + d4)
                            : static_cast<const void*>(k_bh);
                        gdnCpAsyncCg16(tile_s + i * GDN_MMA_K64_STRIDE + d4, src, (i < tt) ? 16 : 0);
                    }
                    gdnCpAsyncCommit();
                }
            }

            // Scale U_s by r_s[row] for B3 (!kDual writes directly transposed FP16 uTH_b3[32x72] into tile_s).
            uint16_t* uTH_b3 = tileH;                                        // [32 x 72] = 4,608 B
            uint16_t* kTH_b3 = uTH_b3 + GDN_DV_BLK * GDN_MMA_HALF64_STRIDE;  // [64 x 72] = 9,216 B
            for (int p = tid; p < GDN_CHUNK * GDN_DV_BLK; p += 256) {
                const int row = p >> 5;
                const int dv  = p & 31;
                const float us = U_s[row * GDN_MMA_U_STRIDE + dv] * r_s[row];
                if constexpr (!kDual) {
                    uTH_b3[dv * GDN_MMA_HALF64_STRIDE + row] = __half_as_ushort(__float2half_rn(us));
                } else {
                    U_s[row * GDN_MMA_U_STRIDE + dv] = us;
                }
            }

            // Write y[i, dv] = accY[i, dv] + eg[i] * accQ[i, dv] (accQ already computed in fused B1+B2b).
            if constexpr (std::is_same<T, float>::value) {
                if (yScanVec2) {
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int r0 = iBase + g;
                        const int r1 = iBase + g + 8;
                        const int d0 = dvBase + nt * 8 + t * 2;
                        if (r0 < tt) {
                            const float eg0 = eg_s[r0];
                            __stcs(reinterpret_cast<float2*>(y_bh + static_cast<LongType>(t0 + r0) * yS1 + dv0 + d0),
                                   make_float2(accY[nt][0] + eg0 * accQ[nt][0], accY[nt][1] + eg0 * accQ[nt][1]));
                        }
                        if (r1 < tt) {
                            const float eg1 = eg_s[r1];
                            __stcs(reinterpret_cast<float2*>(y_bh + static_cast<LongType>(t0 + r1) * yS1 + dv0 + d0),
                                   make_float2(accY[nt][2] + eg1 * accQ[nt][2], accY[nt][3] + eg1 * accQ[nt][3]));
                        }
                    }
                } else {
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int rows[4] = {iBase + g, iBase + g, iBase + g + 8, iBase + g + 8};
                        const int dvs[4]  = {dvBase + nt * 8 + t * 2, dvBase + nt * 8 + t * 2 + 1,
                                             dvBase + nt * 8 + t * 2, dvBase + nt * 8 + t * 2 + 1};
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const int row = rows[e];
                            const int dv  = dvs[e];
                            if (row < tt) {
                                y_bh[static_cast<LongType>(t0 + row) * yS1 + static_cast<LongType>(dv0 + dv) * yS3] =
                                    static_cast<T>(accY[nt][e] + eg_s[row] * accQ[nt][e]);
                            }
                        }
                    }
                }
            } else if constexpr (kIsHalfT) {
                if (yHalfVec2) {
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int r0 = iBase + g;
                        const int r1 = iBase + g + 8;
                        const int d0 = dvBase + nt * 8 + t * 2;
                        if (r0 < tt) {
                            const float eg0 = eg_s[r0];
                            *reinterpret_cast<uint32_t*>(y_bh + static_cast<LongType>(t0 + r0) * yS1 + dv0 + d0) =
                                gdnFloat2ToHalfPair<T>(accY[nt][0] + eg0 * accQ[nt][0], accY[nt][1] + eg0 * accQ[nt][1]);
                        }
                        if (r1 < tt) {
                            const float eg1 = eg_s[r1];
                            *reinterpret_cast<uint32_t*>(y_bh + static_cast<LongType>(t0 + r1) * yS1 + dv0 + d0) =
                                gdnFloat2ToHalfPair<T>(accY[nt][2] + eg1 * accQ[nt][2], accY[nt][3] + eg1 * accQ[nt][3]);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int rows[4] = {iBase + g, iBase + g, iBase + g + 8, iBase + g + 8};
                        const int dvs[4]  = {dvBase + nt * 8 + t * 2, dvBase + nt * 8 + t * 2 + 1,
                                             dvBase + nt * 8 + t * 2, dvBase + nt * 8 + t * 2 + 1};
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const int row = rows[e];
                            const int dv  = dvs[e];
                            if (row < tt) {
                                y_bh[static_cast<LongType>(t0 + row) * yS1 + static_cast<LongType>(dv0 + dv) * yS3] =
                                    static_cast<T>(accY[nt][e] + eg_s[row] * accQ[nt][e]);
                            }
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int rows[4] = {iBase + g, iBase + g, iBase + g + 8, iBase + g + 8};
                    const int dvs[4]  = {dvBase + nt * 8 + t * 2, dvBase + nt * 8 + t * 2 + 1,
                                         dvBase + nt * 8 + t * 2, dvBase + nt * 8 + t * 2 + 1};
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int row = rows[e];
                        const int dv  = dvs[e];
                        if (row < tt) {
                            y_bh[static_cast<LongType>(t0 + row) * yS1 + static_cast<LongType>(dv0 + dv) * yS3] =
                                static_cast<T>(accY[nt][e] + eg_s[row] * accQ[nt][e]);
                        }
                    }
                }
            }

        // ---- B3: S[dv, dk] = gateScale * S[dv, dk] + U_scaled^T @ K ----
        const int dvSBase = wm24 * 16;
        const int dkSBase = wn24 * 16;
        for (LongType dt = 0; dt < Dk; dt += 64) {
            const int tw = static_cast<int>(min(static_cast<LongType>(64), Dk - dt));
            if constexpr (!kDual) {
                if constexpr (std::is_same<T, float>::value) {
                    if (kScanVec4 && tw == 64) {
                        for (int p4 = tid; p4 < (GDN_CHUNK * 64) / 4; p4 += 256) {
                            const int i  = p4 >> 4;
                            const int d4 = (p4 & 15) << 2;
                            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            if (i < tt) {
                                kv = __ldg(reinterpret_cast<const float4*>(
                                    k_bh + static_cast<LongType>(t0 + i) * kS1 + dt + d4));
                            }
                            kTH_b3[(d4 + 0) * GDN_MMA_HALF64_STRIDE + i] = __half_as_ushort(__float2half_rn(kv.x));
                            kTH_b3[(d4 + 1) * GDN_MMA_HALF64_STRIDE + i] = __half_as_ushort(__float2half_rn(kv.y));
                            kTH_b3[(d4 + 2) * GDN_MMA_HALF64_STRIDE + i] = __half_as_ushort(__float2half_rn(kv.z));
                            kTH_b3[(d4 + 3) * GDN_MMA_HALF64_STRIDE + i] = __half_as_ushort(__float2half_rn(kv.w));
                        }
                    } else {
                        for (int p = tid; p < GDN_CHUNK * 64; p += 256) {
                            const int i  = p >> 6;
                            const int dd = p & 63;
                            float kv = 0.0f;
                            if (i < tt && dd < tw) {
                                kv = static_cast<float>(k_bh[static_cast<LongType>(t0 + i) * kS1 + (dt + dd) * kS3]);
                            }
                            kTH_b3[dd * GDN_MMA_HALF64_STRIDE + i] = __half_as_ushort(__float2half_rn(kv));
                        }
                    }
                } else if constexpr (kIsHalfT) {
                    if (kHalfVec4 && tw == 64) {
                        for (int p4 = tid; p4 < (GDN_CHUNK * 64) / 4; p4 += 256) {
                            const int i  = p4 >> 4;
                            const int d4 = (p4 & 15) << 2;
                            if (i < tt) {
                                if constexpr (std::is_same<T, float16>::value) {
                                    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
                                        k_bh + static_cast<LongType>(t0 + i) * kS1 + dt + d4));
                                    kTH_b3[(d4 + 0) * GDN_MMA_HALF64_STRIDE + i] = static_cast<uint16_t>(raw.x & 0xFFFFu);
                                    kTH_b3[(d4 + 1) * GDN_MMA_HALF64_STRIDE + i] = static_cast<uint16_t>(raw.x >> 16);
                                    kTH_b3[(d4 + 2) * GDN_MMA_HALF64_STRIDE + i] = static_cast<uint16_t>(raw.y & 0xFFFFu);
                                    kTH_b3[(d4 + 3) * GDN_MMA_HALF64_STRIDE + i] = static_cast<uint16_t>(raw.y >> 16);
                                } else {
                                    const float4 kv = gdnLoadHalf4AsFloat4<T>(
                                        k_bh + static_cast<LongType>(t0 + i) * kS1 + dt + d4);
                                    kTH_b3[(d4 + 0) * GDN_MMA_HALF64_STRIDE + i] = __half_as_ushort(__float2half_rn(kv.x));
                                    kTH_b3[(d4 + 1) * GDN_MMA_HALF64_STRIDE + i] = __half_as_ushort(__float2half_rn(kv.y));
                                    kTH_b3[(d4 + 2) * GDN_MMA_HALF64_STRIDE + i] = __half_as_ushort(__float2half_rn(kv.z));
                                    kTH_b3[(d4 + 3) * GDN_MMA_HALF64_STRIDE + i] = __half_as_ushort(__float2half_rn(kv.w));
                                }
                            } else {
                                kTH_b3[(d4 + 0) * GDN_MMA_HALF64_STRIDE + i] = 0u;
                                kTH_b3[(d4 + 1) * GDN_MMA_HALF64_STRIDE + i] = 0u;
                                kTH_b3[(d4 + 2) * GDN_MMA_HALF64_STRIDE + i] = 0u;
                                kTH_b3[(d4 + 3) * GDN_MMA_HALF64_STRIDE + i] = 0u;
                            }
                        }
                    } else {
                        for (int p = tid; p < GDN_CHUNK * 64; p += 256) {
                            const int i  = p >> 6;
                            const int dd = p & 63;
                            float kv = 0.0f;
                            if (i < tt && dd < tw) {
                                kv = static_cast<float>(k_bh[static_cast<LongType>(t0 + i) * kS1 + (dt + dd) * kS3]);
                            }
                            kTH_b3[dd * GDN_MMA_HALF64_STRIDE + i] = __half_as_ushort(__float2half_rn(kv));
                        }
                    }
                } else {
                    for (int p = tid; p < GDN_CHUNK * 64; p += 256) {
                        const int i  = p >> 6;
                        const int dd = p & 63;
                        float kv = 0.0f;
                        if (i < tt && dd < tw) {
                            kv = static_cast<float>(k_bh[static_cast<LongType>(t0 + i) * kS1 + (dt + dd) * kS3]);
                        }
                        kTH_b3[dd * GDN_MMA_HALF64_STRIDE + i] = __half_as_ushort(__float2half_rn(kv));
                    }
                }
                __syncthreads();

                if (dkSBase < tw) {
                    float accS[2][4];
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int r0 = dvSBase + g;
                        const int r1 = dvSBase + g + 8;
                        const int d0 = static_cast<int>(dt) + dkSBase + nt * 8 + t * 2;
                        accS[nt][0] = gateScale * S_s[r0 * GDN_MMA_S_STRIDE + d0];
                        accS[nt][1] = gateScale * S_s[r0 * GDN_MMA_S_STRIDE + d0 + 1];
                        accS[nt][2] = gateScale * S_s[r1 * GDN_MMA_S_STRIDE + d0];
                        accS[nt][3] = gateScale * S_s[r1 * GDN_MMA_S_STRIDE + d0 + 1];
                    }
                    for (int kk = 0; kk < GDN_CHUNK; kk += 16) {
                        const int kCol0 = kk + (t << 1);
                        const int kCol1 = kCol0 + 8;
                        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(uTH_b3 + (dvSBase + g)     * GDN_MMA_HALF64_STRIDE + kCol0);
                        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(uTH_b3 + (dvSBase + g + 8) * GDN_MMA_HALF64_STRIDE + kCol0);
                        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(uTH_b3 + (dvSBase + g)     * GDN_MMA_HALF64_STRIDE + kCol1);
                        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(uTH_b3 + (dvSBase + g + 8) * GDN_MMA_HALF64_STRIDE + kCol1);
                        #pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            const int dd = dkSBase + nt * 8 + g;
                            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(kTH_b3 + dd * GDN_MMA_HALF64_STRIDE + kCol0);
                            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(kTH_b3 + dd * GDN_MMA_HALF64_STRIDE + kCol1);
                            gdnMmaM16N8K16Half<float16>(accS[nt], a0, a1, a2, a3, b0, b1);
                        }
                    }
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int r0 = dvSBase + g;
                        const int r1 = dvSBase + g + 8;
                        const int d0 = static_cast<int>(dt) + dkSBase + nt * 8 + t * 2;
                        S_s[r0 * GDN_MMA_S_STRIDE + d0]     = accS[nt][0];
                        S_s[r0 * GDN_MMA_S_STRIDE + d0 + 1] = accS[nt][1];
                        S_s[r1 * GDN_MMA_S_STRIDE + d0]     = accS[nt][2];
                        S_s[r1 * GDN_MMA_S_STRIDE + d0 + 1] = accS[nt][3];
                    }
                }
                __syncthreads();
                continue;
            }
            if constexpr (std::is_same<T, float>::value) {
                if (dt == 0 && kPreStaged0) {
                    gdnCpAsyncWait<0>();
                } else if (kScanVec4 && tw == 64) {
                    for (int p4 = tid; p4 < (GDN_CHUNK * 64) / 4; p4 += 256) {
                        const int i  = p4 >> 4;
                        const int d4 = (p4 & 15) << 2;
                        const void* src = (i < tt)
                            ? static_cast<const void*>(k_bh + static_cast<LongType>(t0 + i) * kS1 + dt + d4)
                            : static_cast<const void*>(k_bh);
                        gdnCpAsyncCg16(tile_s + i * GDN_MMA_K64_STRIDE + d4, src, (i < tt) ? 16 : 0);
                    }
                    gdnCpAsyncCommit();
                    gdnCpAsyncWait<0>();
                } else {
                    for (int p = tid; p < GDN_CHUNK * 64; p += 256) {
                        const int i  = p >> 6;
                        const int dd = p & 63;
                        float kv = 0.0f;
                        if (i < tt && dd < tw) {
                            kv = static_cast<float>(k_bh[static_cast<LongType>(t0 + i) * kS1 + (dt + dd) * kS3]);
                        }
                        tile_s[i * GDN_MMA_K64_STRIDE + dd] = kv;
                    }
                }
            } else if constexpr (kIsHalfT) {
                if (kHalfVec4 && tw == 64) {
                    for (int p4 = tid; p4 < (GDN_CHUNK * 64) / 4; p4 += 256) {
                        const int i  = p4 >> 4;
                        const int d4 = (p4 & 15) << 2;
                        *reinterpret_cast<float4*>(tile_s + i * GDN_MMA_K64_STRIDE + d4) = (i < tt)
                            ? gdnLoadHalf4AsFloat4<T>(k_bh + static_cast<LongType>(t0 + i) * kS1 + dt + d4)
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                } else {
                    for (int p = tid; p < GDN_CHUNK * 64; p += 256) {
                        const int i  = p >> 6;
                        const int dd = p & 63;
                        float kv = 0.0f;
                        if (i < tt && dd < tw) {
                            kv = static_cast<float>(k_bh[static_cast<LongType>(t0 + i) * kS1 + (dt + dd) * kS3]);
                        }
                        tile_s[i * GDN_MMA_K64_STRIDE + dd] = kv;
                    }
                }
            } else {
                for (int p = tid; p < GDN_CHUNK * 64; p += 256) {
                    const int i  = p >> 6;
                    const int dd = p & 63;
                    float kv = 0.0f;
                    if (i < tt && dd < tw) {
                        kv = static_cast<float>(k_bh[static_cast<LongType>(t0 + i) * kS1 + (dt + dd) * kS3]);
                    }
                    tile_s[i * GDN_MMA_K64_STRIDE + dd] = kv;
                }
            }
            __syncthreads();

            if (dkSBase < tw) {
                float accS[2][4];
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int r0 = dvSBase + g;
                    const int r1 = dvSBase + g + 8;
                    const int d0 = static_cast<int>(dt) + dkSBase + nt * 8 + t * 2;
                    accS[nt][0] = gateScale * S_s[r0 * GDN_MMA_S_STRIDE + d0];
                    accS[nt][1] = gateScale * S_s[r0 * GDN_MMA_S_STRIDE + d0 + 1];
                    accS[nt][2] = gateScale * S_s[r1 * GDN_MMA_S_STRIDE + d0];
                    accS[nt][3] = gateScale * S_s[r1 * GDN_MMA_S_STRIDE + d0 + 1];
                }
                for (int kk = 0; kk < GDN_CHUNK; kk += 8) {
                    const GdnFragA af = gdnPackFragA<kDual>(
                        U_s[(kk + t)     * GDN_MMA_U_STRIDE + (dvSBase + g)],
                        U_s[(kk + t)     * GDN_MMA_U_STRIDE + (dvSBase + g + 8)],
                        U_s[(kk + t + 4) * GDN_MMA_U_STRIDE + (dvSBase + g)],
                        U_s[(kk + t + 4) * GDN_MMA_U_STRIDE + (dvSBase + g + 8)]);
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int dd = dkSBase + nt * 8 + g;
                        gdnMmaAccum<kDual>(accS[nt], af,
                                           tile_s[(kk + t)     * GDN_MMA_K64_STRIDE + dd],
                                           tile_s[(kk + t + 4) * GDN_MMA_K64_STRIDE + dd]);
                    }
                }
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int r0 = dvSBase + g;
                    const int r1 = dvSBase + g + 8;
                    const int d0 = static_cast<int>(dt) + dkSBase + nt * 8 + t * 2;
                    S_s[r0 * GDN_MMA_S_STRIDE + d0]     = accS[nt][0];
                    S_s[r0 * GDN_MMA_S_STRIDE + d0 + 1] = accS[nt][1];
                    S_s[r1 * GDN_MMA_S_STRIDE + d0]     = accS[nt][2];
                    S_s[r1 * GDN_MMA_S_STRIDE + d0 + 1] = accS[nt][3];
                }
            }
            __syncthreads();
        }
        }  // end if (tt > 0)

        // ---- B4: Frozen-state readout for padded rows [tt .. tv - 1] (when actualLen < L) ----
        if (tt < tv) {
            float accPad[2][4] = {};
            for (LongType dt = 0; dt < Dk; dt += 64) {
                const int tw = static_cast<int>(min(static_cast<LongType>(64), Dk - dt));
                for (int p = tid; p < GDN_CHUNK * 64; p += 256) {
                    const int i  = p >> 6;
                    const int dd = p & 63;
                    float qv = 0.0f;
                    if (i >= tt && i < tv && dd < tw) {
                        qv = static_cast<float>(q_bh[static_cast<LongType>(t0 + i) * qS1 + (dt + dd) * qS3]);
                    }
                    tile_s[i * GDN_MMA_K64_STRIDE + dd] = qv;
                }
                __syncthreads();

                for (int kk = 0; kk < tw; kk += 8) {
                    const GdnFragA af = gdnPackFragA<kDual>(
                        tile_s[(iBase + g)     * GDN_MMA_K64_STRIDE + (kk + t)],
                        tile_s[(iBase + g + 8) * GDN_MMA_K64_STRIDE + (kk + t)],
                        tile_s[(iBase + g)     * GDN_MMA_K64_STRIDE + (kk + t + 4)],
                        tile_s[(iBase + g + 8) * GDN_MMA_K64_STRIDE + (kk + t + 4)]);
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int dv = dvBase + nt * 8 + g;
                        gdnMmaAccum<kDual>(accPad[nt], af,
                                           S_s[dv * GDN_MMA_S_STRIDE + (dt + kk + t)],
                                           S_s[dv * GDN_MMA_S_STRIDE + (dt + kk + t + 4)]);
                    }
                }
                __syncthreads();
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int rows[4] = {iBase + g, iBase + g, iBase + g + 8, iBase + g + 8};
                const int dvs[4]  = {dvBase + nt * 8 + t * 2, dvBase + nt * 8 + t * 2 + 1,
                                     dvBase + nt * 8 + t * 2, dvBase + nt * 8 + t * 2 + 1};
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int row = rows[e];
                    const int dv  = dvs[e];
                    if (row >= tt && row < tv) {
                        y_bh[static_cast<LongType>(t0 + row) * yS1 + static_cast<LongType>(dv0 + dv) * yS3] =
                            static_cast<T>(accPad[nt][e]);
                    }
                }
            }
            __syncthreads();
        }
    }

    // Coalesced write of final recurrent state slice directly to stateTarget (honors in-place commitFlag)
    T* stateTarget = gatedDeltaStateTarget<T>(stateIn, stateOut, commitFlag);
    for (int p = tid; p < GDN_DV_BLK * static_cast<int>(Dk); p += 256) {
        const int dk = p >> 5;
        const int dv = p & 31;
        stateTarget[stateBase + static_cast<LongType>(dk) * Dv + (dv0 + dv)] =
            static_cast<T>(S_s[dv * GDN_MMA_S_STRIDE + dk]);
    }
#endif
}

// ---------------------------------------------------------------------------
// Kernel B (Dv16 Occupancy Specialization, !kDual FP16 MMA):
// Halves Dv tile (32 -> 16) when numDvBlocks32 * B * H <= 48 (e.g. NemoChonk
// Dv=64, H=24: grid=(2,24)=48 CTAs -> grid=(4,24)=96 CTAs = 2 CTAs/SM, 16
// warps/SM, zero tail wave). Uses 35,840 B SMEM (leaves ~28 KB L1/SM), 4x2
// warps (16x8 MMA/warp = half the B1/B2a accumulators), and 1x8 warps in B3
// covering ALL Dk<=128 columns in a single pass with zero dt loop.
// ---------------------------------------------------------------------------
template <typename T>
SD_KERNEL __launch_bounds__(256, 2) void gdnChunkScanMmaDv16Kernel(
    const T* __restrict__ q,
    const T* __restrict__ k,
    const float* __restrict__ Kt,
    const float* __restrict__ U0,
    const float* __restrict__ MIn,
    const float* __restrict__ lcgIn,
    const LongType* __restrict__ actualLen,
    const T* stateIn,
    T* stateOut,
    const int32_t* __restrict__ commitFlag,
    T* __restrict__ y,
    LongType B, LongType L, LongType H, LongType Dk, LongType Dv,
    LongType nC,
    LongType qkGroup,
    LongType qS0, LongType qS1, LongType qS2, LongType qS3,
    LongType kS0, LongType kS1, LongType kS2, LongType kS3,
    LongType yS0, LongType yS1, LongType yS2, LongType yS3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int dvBlk  = blockIdx.x;
    const int bh     = blockIdx.y;
    const int b      = bh / static_cast<int>(H);
    const int h      = bh % static_cast<int>(H);
    const int dv0    = dvBlk * GDN_DV_BLK16;
    const int tid    = threadIdx.x;
    const int warpId = tid >> 5;  // 0..7
    const int lane   = tid & 31;  // 0..31
    const int g      = lane >> 2; // 0..7
    const int t      = lane & 3;  // 0..3
    const LongType effL = (actualLen != nullptr)
        ? max(static_cast<LongType>(0), min(L, *actualLen))
        : L;

    // 4x2 warp layout for U and y ([64, 16] -> 16x8 tile per warp)
    const int wm42 = warpId >> 1;  // 0..3 (16 rows of i)
    const int wn42 = warpId & 1;   // 0..1 (8 cols of dv)

    extern __shared__ char smem_raw[];
    float* S_s    = reinterpret_cast<float*>(smem_raw);             // [16 * 132] = 8,448 B
    float* U_s    = S_s    + GDN_DV_BLK16 * GDN_MMA_S_STRIDE;       // [64 * 24]  = 6,144 B
    float* tile_s = U_s    + GDN_CHUNK * GDN_MMA_U16_STRIDE;        // [5,184]    = 20,736 B
    float* r_s    = tile_s + GDN_MMA_SCAN16_TILE_FLOATS;            // [64]       = 256 B
    float* eg_s   = r_s    + GDN_CHUNK;                             // [64]       = 256 B
    float* tileKt_s = tile_s;
    float* tileQ_s  = tile_s + GDN_CHUNK * GDN_MMA_K32_STRIDE;

    const LongType stateBase = (static_cast<LongType>(b) * H + h) * Dk * Dv;
    for (int p = tid; p < GDN_DV_BLK16 * 128; p += 256) {
        const int dk = p >> 4;
        const int dv = p & 15;
        S_s[dv * GDN_MMA_S_STRIDE + dk] = (stateIn != nullptr && dk < static_cast<int>(Dk))
            ? static_cast<float>(stateIn[stateBase + static_cast<LongType>(dk) * Dv + (dv0 + dv)])
            : 0.0f;
    }
    __syncthreads();

    const T* q_bh = q + static_cast<LongType>(b) * qS0 + static_cast<LongType>(h / qkGroup) * qS2;
    const T* k_bh = k + static_cast<LongType>(b) * kS0 + static_cast<LongType>(h / qkGroup) * kS2;
    T* y_bh       = y + static_cast<LongType>(b) * yS0 + static_cast<LongType>(h) * yS2;
    const int iBase  = wm42 * 16;
    const int dvBase = wn42 * 8;
    const bool u0Vec2 = ((Dv & 1) == 0) && ((dv0 & 1) == 0) &&
                        ((reinterpret_cast<uintptr_t>(U0) & 7u) == 0u);
    const bool ktScanVec4 = ((Dk & 3) == 0) && ((reinterpret_cast<uintptr_t>(Kt) & 15u) == 0u);
    constexpr bool kIsHalfT = std::is_same<T, bfloat16>::value || std::is_same<T, float16>::value;
    const bool qScanVec4  = std::is_same<T, float>::value && (qS3 == 1) && ((qS1 & 3) == 0) &&
                            ((reinterpret_cast<uintptr_t>(q_bh) & 15u) == 0u);
    const bool kScanVec4  = std::is_same<T, float>::value && (kS3 == 1) && ((kS1 & 3) == 0) &&
                            ((reinterpret_cast<uintptr_t>(k_bh) & 15u) == 0u);
    const bool yScanVec2  = std::is_same<T, float>::value && (yS3 == 1) && ((yS1 & 1) == 0) &&
                            ((dv0 & 1) == 0) && ((reinterpret_cast<uintptr_t>(y_bh) & 7u) == 0u);
    const bool qHalfVec4  = kIsHalfT && (qS3 == 1) && ((qS1 & 3) == 0) &&
                            ((reinterpret_cast<uintptr_t>(q_bh) & 7u) == 0u);
    const bool kHalfVec4  = kIsHalfT && (kS3 == 1) && ((kS1 & 3) == 0) &&
                            ((reinterpret_cast<uintptr_t>(k_bh) & 7u) == 0u);
    const bool yHalfVec2  = kIsHalfT && (yS3 == 1) && ((yS1 & 1) == 0) &&
                            ((dv0 & 1) == 0) && ((reinterpret_cast<uintptr_t>(y_bh) & 3u) == 0u);

    for (int c = 0; c < static_cast<int>(nC); ++c) {
        const int t0 = c * GDN_CHUNK;
        const int tv = static_cast<int>(min(static_cast<LongType>(GDN_CHUNK), L - static_cast<LongType>(t0)));
        const int tt = static_cast<int>(max(static_cast<LongType>(0), min(static_cast<LongType>(tv), effL - static_cast<LongType>(t0))));
        const LongType chunk_off = (static_cast<LongType>(b) * H + h) * nC * GDN_CHUNK
                                 + static_cast<LongType>(c) * GDN_CHUNK;
        const LongType io_off = ((static_cast<LongType>(b) * H + h) * nC + c) * static_cast<LongType>(GDN_CHUNK);

        if (tt > 0) {
            const bool qHalfVec8 = kIsHalfT && (qS3 == 1) && ((qS1 & 7) == 0) &&
                                   ((reinterpret_cast<uintptr_t>(q_bh) & 15u) == 0u);
            const bool useFp16DoubleBufB1 =
                ktScanVec4 && ((Dk & 31) == 0) && (Dk >= 32) &&
                ((std::is_same<T, float>::value && qScanVec4) || qHalfVec8);
            const bool useDoubleBufB1 =
                (!useFp16DoubleBufB1) &&
                ktScanVec4 && ((Dk & 15) == 0) && (Dk >= 16) &&
                ((std::is_same<T, float>::value && qScanVec4) || (kIsHalfT && qHalfVec4));
            const int i16  = tid >> 2;         // 0..63
            const int d4_16 = (tid & 3) << 2;  // 0, 4, 8, 12
            const int d8_32 = (tid & 3) << 3;  // 0, 8, 16, 24
            constexpr int kStage16Floats = 2 * GDN_CHUNK * GDN_MMA_K16_STRIDE; // 2,560
            constexpr int kTile16Floats  = GDN_CHUNK * GDN_MMA_K16_STRIDE;     // 1,280
            constexpr int kTileH32       = GDN_CHUNK * GDN_MMA_HALF32_STRIDE;  // 2,560 uint16_t
            constexpr int kStageH32      = 2 * kTileH32;                       // 5,120 uint16_t

            const uint16_t* Kt16 = reinterpret_cast<const uint16_t*>(Kt);
            uint16_t* tileH = reinterpret_cast<uint16_t*>(tile_s);
            uint2 ktHalfPref0 = make_uint2(0u, 0u);
            uint4 qFp16Pref0 = make_uint4(0u, 0u, 0u, 0u);
            if (useFp16DoubleBufB1) {
                uint16_t* ktDst0 = tileH;
                uint16_t* qDst0  = tileH + kTileH32;
                gdnCpAsyncCg16(ktDst0 + i16 * GDN_MMA_HALF32_STRIDE + d8_32,
                               Kt16 + io_off * Dk + static_cast<LongType>(i16) * Dk + d8_32, 16);
                if constexpr (std::is_same<T, float16>::value) {
                    const void* qSrc0 = (i16 < tt)
                        ? static_cast<const void*>(q_bh + static_cast<LongType>(t0 + i16) * qS1 + d8_32)
                        : static_cast<const void*>(q_bh);
                    gdnCpAsyncCg16(qDst0 + i16 * GDN_MMA_HALF32_STRIDE + d8_32, qSrc0, (i16 < tt) ? 16 : 0);
                } else {
                    qFp16Pref0 = (i16 < tt)
                        ? gdnLoad8AsFp16Uint4<T>(q_bh + static_cast<LongType>(t0 + i16) * qS1 + d8_32)
                        : make_uint4(0u, 0u, 0u, 0u);
                }
                gdnCpAsyncCommit();
            } else if (useDoubleBufB1) {
                float* qDst0 = tile_s + kTile16Floats;
                ktHalfPref0 = __ldg(reinterpret_cast<const uint2*>(
                    Kt16 + io_off * Dk + static_cast<LongType>(i16) * Dk + d4_16));
                if constexpr (std::is_same<T, float>::value) {
                    const void* qSrc0 = (i16 < tt)
                        ? static_cast<const void*>(q_bh + static_cast<LongType>(t0 + i16) * qS1 + d4_16)
                        : static_cast<const void*>(q_bh);
                    gdnCpAsyncCg16(qDst0 + i16 * GDN_MMA_K16_STRIDE + d4_16, qSrc0, (i16 < tt) ? 16 : 0);
                    gdnCpAsyncCommit();
                } else if constexpr (kIsHalfT) {
                    *reinterpret_cast<float4*>(qDst0 + i16 * GDN_MMA_K16_STRIDE + d4_16) = (i16 < tt)
                        ? gdnLoadHalf4AsFloat4<T>(q_bh + static_cast<LongType>(t0 + i16) * qS1 + d4_16)
                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }

            const float lcgLast = __ldg(lcgIn + chunk_off + GDN_CHUNK - 1);
            const float gateScale = __expf(lcgLast);
            if (tid < GDN_CHUNK) {
                const float lv = __ldg(lcgIn + chunk_off + tid);
                r_s[tid]  = __expf(lcgLast - lv);
                eg_s[tid] = __expf(lv);
            }
            if (useFp16DoubleBufB1) {
                if constexpr (!std::is_same<T, float16>::value) {
                    *reinterpret_cast<uint4*>(tileH + kTileH32 + i16 * GDN_MMA_HALF32_STRIDE + d8_32) = qFp16Pref0;
                }
                gdnCpAsyncWait<0>();
            } else if (useDoubleBufB1) {
                const float2 h01 = __half22float2(*reinterpret_cast<const __half2*>(&ktHalfPref0.x));
                const float2 h23 = __half22float2(*reinterpret_cast<const __half2*>(&ktHalfPref0.y));
                *reinterpret_cast<float4*>(tile_s + i16 * GDN_MMA_K16_STRIDE + d4_16) =
                    make_float4(h01.x, h01.y, h23.x, h23.y);
                if constexpr (std::is_same<T, float>::value) {
                    gdnCpAsyncWait<0>();
                }
            }
            __syncthreads();

            // ---- Fused B1 (Kt @ S) + B2b (Q @ S) in ONE pass over S_s (16x8 tile per warp) ----
            float accU[4] = {};
            float accQ[4] = {};
            const int dvLane = dvBase + g;
            if (useFp16DoubleBufB1) {
                const int numSteps32 = static_cast<int>(Dk >> 5);
                for (int step = 0; step < numSteps32; ++step) {
                    const int cur = step & 1;
                    const int nxt = cur ^ 1;
                    const LongType dt = static_cast<LongType>(step) << 5;
                    uint4 qPrefNext = make_uint4(0u, 0u, 0u, 0u);
                    if (step + 1 < numSteps32) {
                        const LongType dtNext = dt + 32;
                        uint16_t* ktDst = tileH + nxt * kStageH32;
                        uint16_t* qDst  = ktDst + kTileH32;
                        gdnCpAsyncCg16(ktDst + i16 * GDN_MMA_HALF32_STRIDE + d8_32,
                                       Kt16 + io_off * Dk + static_cast<LongType>(i16) * Dk + dtNext + d8_32, 16);
                        if constexpr (std::is_same<T, float16>::value) {
                            const void* qSrc = (i16 < tt)
                                ? static_cast<const void*>(q_bh + static_cast<LongType>(t0 + i16) * qS1 + dtNext + d8_32)
                                : static_cast<const void*>(q_bh);
                            gdnCpAsyncCg16(qDst + i16 * GDN_MMA_HALF32_STRIDE + d8_32, qSrc, (i16 < tt) ? 16 : 0);
                        } else {
                            qPrefNext = (i16 < tt)
                                ? gdnLoad8AsFp16Uint4<T>(q_bh + static_cast<LongType>(t0 + i16) * qS1 + dtNext + d8_32)
                                : make_uint4(0u, 0u, 0u, 0u);
                        }
                        gdnCpAsyncCommit();
                    }
                    const uint16_t* ktCur = tileH + cur * kStageH32;
                    const uint16_t* qCur  = ktCur + kTileH32;
                    #pragma unroll
                    for (int kk = 0; kk < 32; kk += 16) {
                        const int kCol0 = kk + (t << 1);
                        const int kCol1 = kCol0 + 8;
                        const uint32_t kt0 = *reinterpret_cast<const uint32_t*>(ktCur + (iBase + g)     * GDN_MMA_HALF32_STRIDE + kCol0);
                        const uint32_t kt1 = *reinterpret_cast<const uint32_t*>(ktCur + (iBase + g + 8) * GDN_MMA_HALF32_STRIDE + kCol0);
                        const uint32_t kt2 = *reinterpret_cast<const uint32_t*>(ktCur + (iBase + g)     * GDN_MMA_HALF32_STRIDE + kCol1);
                        const uint32_t kt3 = *reinterpret_cast<const uint32_t*>(ktCur + (iBase + g + 8) * GDN_MMA_HALF32_STRIDE + kCol1);
                        const uint32_t q0  = *reinterpret_cast<const uint32_t*>(qCur  + (iBase + g)     * GDN_MMA_HALF32_STRIDE + kCol0);
                        const uint32_t q1  = *reinterpret_cast<const uint32_t*>(qCur  + (iBase + g + 8) * GDN_MMA_HALF32_STRIDE + kCol0);
                        const uint32_t q2  = *reinterpret_cast<const uint32_t*>(qCur  + (iBase + g)     * GDN_MMA_HALF32_STRIDE + kCol1);
                        const uint32_t q3  = *reinterpret_cast<const uint32_t*>(qCur  + (iBase + g + 8) * GDN_MMA_HALF32_STRIDE + kCol1);
                        const float2 s01 = *reinterpret_cast<const float2*>(S_s + dvLane * GDN_MMA_S_STRIDE + (dt + kCol0));
                        const float2 s23 = *reinterpret_cast<const float2*>(S_s + dvLane * GDN_MMA_S_STRIDE + (dt + kCol1));
                        const uint32_t sb0 = gdnFloat2ToFp16Pair(s01.x, s01.y);
                        const uint32_t sb1 = gdnFloat2ToFp16Pair(s23.x, s23.y);
                        gdnMmaM16N8K16Half<float16>(accU, kt0, kt1, kt2, kt3, sb0, sb1);
                        gdnMmaM16N8K16Half<float16>(accQ, q0, q1, q2, q3, sb0, sb1);
                    }
                    if (step + 1 < numSteps32) {
                        if constexpr (!std::is_same<T, float16>::value) {
                            uint16_t* qDst = tileH + nxt * kStageH32 + kTileH32;
                            *reinterpret_cast<uint4*>(qDst + i16 * GDN_MMA_HALF32_STRIDE + d8_32) = qPrefNext;
                        }
                        gdnCpAsyncWait<0>();
                    }
                    __syncthreads();
                }
            } else if (useDoubleBufB1) {
                const int numSteps16 = static_cast<int>(Dk >> 4);
                for (int step = 0; step < numSteps16; ++step) {
                    const int cur = step & 1;
                    const int nxt = cur ^ 1;
                    const LongType dt = static_cast<LongType>(step) << 4;
                    uint2 ktHalfPrefNext = make_uint2(0u, 0u);
                    if (step + 1 < numSteps16) {
                        const LongType dtNext = dt + 16;
                        float* qDst = tile_s + nxt * kStage16Floats + kTile16Floats;
                        ktHalfPrefNext = __ldg(reinterpret_cast<const uint2*>(
                            Kt16 + io_off * Dk + static_cast<LongType>(i16) * Dk + dtNext + d4_16));
                        if constexpr (std::is_same<T, float>::value) {
                            const void* qSrc = (i16 < tt)
                                ? static_cast<const void*>(q_bh + static_cast<LongType>(t0 + i16) * qS1 + dtNext + d4_16)
                                : static_cast<const void*>(q_bh);
                            gdnCpAsyncCg16(qDst + i16 * GDN_MMA_K16_STRIDE + d4_16, qSrc, (i16 < tt) ? 16 : 0);
                            gdnCpAsyncCommit();
                        } else if constexpr (kIsHalfT) {
                            *reinterpret_cast<float4*>(qDst + i16 * GDN_MMA_K16_STRIDE + d4_16) = (i16 < tt)
                                ? gdnLoadHalf4AsFloat4<T>(q_bh + static_cast<LongType>(t0 + i16) * qS1 + dtNext + d4_16)
                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        }
                    }
                    const float* ktCur = tile_s + cur * kStage16Floats;
                    const float* qCur  = ktCur + kTile16Floats;
                    #pragma unroll
                    for (int kk = 0; kk < 16; kk += 8) {
                        const GdnFragA afKt = gdnPackFragA<false>(
                            ktCur[(iBase + g)     * GDN_MMA_K16_STRIDE + (kk + t)],
                            ktCur[(iBase + g + 8) * GDN_MMA_K16_STRIDE + (kk + t)],
                            ktCur[(iBase + g)     * GDN_MMA_K16_STRIDE + (kk + t + 4)],
                            ktCur[(iBase + g + 8) * GDN_MMA_K16_STRIDE + (kk + t + 4)]);
                        const GdnFragA afQ = gdnPackFragA<false>(
                            qCur[(iBase + g)     * GDN_MMA_K16_STRIDE + (kk + t)],
                            qCur[(iBase + g + 8) * GDN_MMA_K16_STRIDE + (kk + t)],
                            qCur[(iBase + g)     * GDN_MMA_K16_STRIDE + (kk + t + 4)],
                            qCur[(iBase + g + 8) * GDN_MMA_K16_STRIDE + (kk + t + 4)]);
                        gdnMmaAccum<false>(accU, afKt,
                                           S_s[dvLane * GDN_MMA_S_STRIDE + (dt + kk + t)],
                                           S_s[dvLane * GDN_MMA_S_STRIDE + (dt + kk + t + 4)]);
                        gdnMmaAccum<false>(accQ, afQ,
                                           S_s[dvLane * GDN_MMA_S_STRIDE + (dt + kk + t)],
                                           S_s[dvLane * GDN_MMA_S_STRIDE + (dt + kk + t + 4)]);
                    }
                    if (step + 1 < numSteps16) {
                        float* ktDst = tile_s + nxt * kStage16Floats;
                        const float2 h01 = __half22float2(*reinterpret_cast<const __half2*>(&ktHalfPrefNext.x));
                        const float2 h23 = __half22float2(*reinterpret_cast<const __half2*>(&ktHalfPrefNext.y));
                        *reinterpret_cast<float4*>(ktDst + i16 * GDN_MMA_K16_STRIDE + d4_16) =
                            make_float4(h01.x, h01.y, h23.x, h23.y);
                        if constexpr (std::is_same<T, float>::value) {
                            gdnCpAsyncWait<0>();
                        }
                    }
                    __syncthreads();
                }
            } else {
                for (LongType dt = 0; dt < Dk; dt += 32) {
                    const int tw = static_cast<int>(min(static_cast<LongType>(32), Dk - dt));
                    for (int p = tid; p < GDN_CHUNK * 32; p += 256) {
                        const int i  = p >> 5;
                        const int dd = p & 31;
                        float ktv = 0.0f;
                        float qv  = 0.0f;
                        if (dd < tw) {
                            ktv = __half2float(__ushort_as_half(Kt16[io_off * Dk + static_cast<LongType>(i) * Dk + dt + dd]));
                            if (i < tt) {
                                qv = static_cast<float>(q_bh[static_cast<LongType>(t0 + i) * qS1 + (dt + dd) * qS3]);
                            }
                        }
                        tileKt_s[i * GDN_MMA_K32_STRIDE + dd] = ktv;
                        tileQ_s[i * GDN_MMA_K32_STRIDE + dd]  = qv;
                    }
                    __syncthreads();
                    for (int kk = 0; kk < tw; kk += 8) {
                        const GdnFragA afKt = gdnPackFragA<false>(
                            tileKt_s[(iBase + g)     * GDN_MMA_K32_STRIDE + (kk + t)],
                            tileKt_s[(iBase + g + 8) * GDN_MMA_K32_STRIDE + (kk + t)],
                            tileKt_s[(iBase + g)     * GDN_MMA_K32_STRIDE + (kk + t + 4)],
                            tileKt_s[(iBase + g + 8) * GDN_MMA_K32_STRIDE + (kk + t + 4)]);
                        const GdnFragA afQ = gdnPackFragA<false>(
                            tileQ_s[(iBase + g)     * GDN_MMA_K32_STRIDE + (kk + t)],
                            tileQ_s[(iBase + g + 8) * GDN_MMA_K32_STRIDE + (kk + t)],
                            tileQ_s[(iBase + g)     * GDN_MMA_K32_STRIDE + (kk + t + 4)],
                            tileQ_s[(iBase + g + 8) * GDN_MMA_K32_STRIDE + (kk + t + 4)]);
                        gdnMmaAccum<false>(accU, afKt,
                                           S_s[dvLane * GDN_MMA_S_STRIDE + (dt + kk + t)],
                                           S_s[dvLane * GDN_MMA_S_STRIDE + (dt + kk + t + 4)]);
                        gdnMmaAccum<false>(accQ, afQ,
                                           S_s[dvLane * GDN_MMA_S_STRIDE + (dt + kk + t)],
                                           S_s[dvLane * GDN_MMA_S_STRIDE + (dt + kk + t + 4)]);
                    }
                    __syncthreads();
                }
            }

            // Launch async lower-triangular MIn[64x64] staging into tileH (overlapped with U0 subtract)
            const LongType m_base = ((static_cast<LongType>(b) * H + h) * nC + c)
                                  * static_cast<LongType>(GDN_CHUNK * GDN_CHUNK);
            uint16_t* mH_b2a  = tileH;                                        // [64 x 72] = 9,216 B
            uint16_t* uTH_b2a = mH_b2a + GDN_CHUNK * GDN_MMA_HALF64_STRIDE;   // [16 x 72] = 2,304 B
            {
                const uint16_t* MIn16 = reinterpret_cast<const uint16_t*>(MIn);
                const int i0  = tid >> 3;
                const int c80 = (tid & 7) << 3;
                if (c80 < (i0 & ~15) + 16) {
                    gdnCpAsyncCg16(mH_b2a + i0 * GDN_MMA_HALF64_STRIDE + c80,
                                   MIn16 + m_base + static_cast<LongType>(i0) * GDN_CHUNK + c80, 16);
                }
                const int i1  = (tid + 256) >> 3;
                const int c81 = ((tid + 256) & 7) << 3;
                if (c81 < (i1 & ~15) + 16) {
                    gdnCpAsyncCg16(mH_b2a + i1 * GDN_MMA_HALF64_STRIDE + c81,
                                   MIn16 + m_base + static_cast<LongType>(i1) * GDN_CHUNK + c81, 16);
                }
                gdnCpAsyncCommit();
            }

            const int r0 = iBase + g;
            const int r1 = iBase + g + 8;
            const int d0 = dvBase + t * 2;
            if (u0Vec2) {
                const float* u0Base = U0 + io_off * Dv;
                float v00 = 0.0f, v01 = 0.0f, v10 = 0.0f, v11 = 0.0f;
                if (r0 < tt) {
                    const float2 u0p = __ldcs(reinterpret_cast<const float2*>(
                        u0Base + static_cast<LongType>(r0) * Dv + (dv0 + d0)));
                    v00 = u0p.x - accU[0];
                    v01 = u0p.y - accU[1];
                }
                U_s[r0 * GDN_MMA_U16_STRIDE + d0]     = v00;
                U_s[r0 * GDN_MMA_U16_STRIDE + d0 + 1] = v01;
                if (r1 < tt) {
                    const float2 u0p = __ldcs(reinterpret_cast<const float2*>(
                        u0Base + static_cast<LongType>(r1) * Dv + (dv0 + d0)));
                    v10 = u0p.x - accU[2];
                    v11 = u0p.y - accU[3];
                }
                U_s[r1 * GDN_MMA_U16_STRIDE + d0]     = v10;
                U_s[r1 * GDN_MMA_U16_STRIDE + d0 + 1] = v11;
                uTH_b2a[d0       * GDN_MMA_HALF64_STRIDE + r0] = __half_as_ushort(__float2half_rn(v00));
                uTH_b2a[(d0 + 1) * GDN_MMA_HALF64_STRIDE + r0] = __half_as_ushort(__float2half_rn(v01));
                uTH_b2a[d0       * GDN_MMA_HALF64_STRIDE + r1] = __half_as_ushort(__float2half_rn(v10));
                uTH_b2a[(d0 + 1) * GDN_MMA_HALF64_STRIDE + r1] = __half_as_ushort(__float2half_rn(v11));
            } else {
                const int rows[4] = {r0, r0, r1, r1};
                const int dvs[4]  = {d0, d0 + 1, d0, d0 + 1};
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int row = rows[e];
                    const int dv  = dvs[e];
                    float val = 0.0f;
                    if (row < tt) {
                        const float u0v = __ldg(U0 + io_off * Dv + static_cast<LongType>(row) * Dv + (dv0 + dv));
                        val = u0v - accU[e];
                    }
                    U_s[row * GDN_MMA_U16_STRIDE + dv] = val;
                    uTH_b2a[dv * GDN_MMA_HALF64_STRIDE + row] = __half_as_ushort(__float2half_rn(val));
                }
            }
            gdnCpAsyncWait<0>();
            __syncthreads();

            // ---- B2a: accY[i, dv] = sum_{j<=i} M[i, j] * U_corr[j, dv] ----
            float accY[4] = {};
            const int kTriEnd = (wm42 + 1) * 16;
            for (int kk = 0; kk < kTriEnd; kk += 16) {
                const int kCol0 = kk + (t << 1);
                const int kCol1 = kCol0 + 8;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(mH_b2a + (iBase + g)     * GDN_MMA_HALF64_STRIDE + kCol0);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(mH_b2a + (iBase + g + 8) * GDN_MMA_HALF64_STRIDE + kCol0);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(mH_b2a + (iBase + g)     * GDN_MMA_HALF64_STRIDE + kCol1);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(mH_b2a + (iBase + g + 8) * GDN_MMA_HALF64_STRIDE + kCol1);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(uTH_b2a + dvLane * GDN_MMA_HALF64_STRIDE + kCol0);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(uTH_b2a + dvLane * GDN_MMA_HALF64_STRIDE + kCol1);
                gdnMmaM16N8K16Half<float16>(accY, a0, a1, a2, a3, b0, b1);
            }
            __syncthreads();

            // Scale U_s by r_s[row] into transposed FP16 uTH_b3[16 x 72] AND write y[i, dv]
            uint16_t* uTH_b3 = tileH;                                          // [16 x 72]  = 2,304 B
            uint16_t* kTH_b3 = uTH_b3 + GDN_DV_BLK16 * GDN_MMA_HALF64_STRIDE;  // [128 x 72] = 18,432 B
            for (int p = tid; p < GDN_CHUNK * GDN_DV_BLK16; p += 256) {
                const int row = p >> 4;
                const int dv  = p & 15;
                const float us = U_s[row * GDN_MMA_U16_STRIDE + dv] * r_s[row];
                uTH_b3[dv * GDN_MMA_HALF64_STRIDE + row] = __half_as_ushort(__float2half_rn(us));
            }

            if constexpr (std::is_same<T, float>::value) {
                if (yScanVec2) {
                    if (r0 < tt) {
                        const float eg0 = eg_s[r0];
                        __stcs(reinterpret_cast<float2*>(y_bh + static_cast<LongType>(t0 + r0) * yS1 + dv0 + d0),
                               make_float2(accY[0] + eg0 * accQ[0], accY[1] + eg0 * accQ[1]));
                    }
                    if (r1 < tt) {
                        const float eg1 = eg_s[r1];
                        __stcs(reinterpret_cast<float2*>(y_bh + static_cast<LongType>(t0 + r1) * yS1 + dv0 + d0),
                               make_float2(accY[2] + eg1 * accQ[2], accY[3] + eg1 * accQ[3]));
                    }
                } else {
                    const int rows[4] = {r0, r0, r1, r1};
                    const int dvs[4]  = {d0, d0 + 1, d0, d0 + 1};
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        if (rows[e] < tt) {
                            y_bh[static_cast<LongType>(t0 + rows[e]) * yS1 + static_cast<LongType>(dv0 + dvs[e]) * yS3] =
                                static_cast<T>(accY[e] + eg_s[rows[e]] * accQ[e]);
                        }
                    }
                }
            } else if constexpr (kIsHalfT) {
                if (yHalfVec2) {
                    if (r0 < tt) {
                        const float eg0 = eg_s[r0];
                        *reinterpret_cast<uint32_t*>(y_bh + static_cast<LongType>(t0 + r0) * yS1 + dv0 + d0) =
                            gdnFloat2ToHalfPair<T>(accY[0] + eg0 * accQ[0], accY[1] + eg0 * accQ[1]);
                    }
                    if (r1 < tt) {
                        const float eg1 = eg_s[r1];
                        *reinterpret_cast<uint32_t*>(y_bh + static_cast<LongType>(t0 + r1) * yS1 + dv0 + d0) =
                            gdnFloat2ToHalfPair<T>(accY[2] + eg1 * accQ[2], accY[3] + eg1 * accQ[3]);
                    }
                } else {
                    const int rows[4] = {r0, r0, r1, r1};
                    const int dvs[4]  = {d0, d0 + 1, d0, d0 + 1};
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        if (rows[e] < tt) {
                            y_bh[static_cast<LongType>(t0 + rows[e]) * yS1 + static_cast<LongType>(dv0 + dvs[e]) * yS3] =
                                static_cast<T>(accY[e] + eg_s[rows[e]] * accQ[e]);
                        }
                    }
                }
            }

            // ---- B3: Single-pass S[16, Dk] = gateScale * S + U_scaled^T @ K (1x8 warps, ZERO dt loop!) ----
            if constexpr (std::is_same<T, float>::value) {
                if (kScanVec4 && Dk == 128) {
                    for (int p4 = tid; p4 < (GDN_CHUNK * 128) / 4; p4 += 256) {
                        const int i  = p4 >> 5;
                        const int d4 = (p4 & 31) << 2;
                        float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        if (i < tt) {
                            kv = __ldg(reinterpret_cast<const float4*>(
                                k_bh + static_cast<LongType>(t0 + i) * kS1 + d4));
                        }
                        kTH_b3[(d4 + 0) * GDN_MMA_HALF64_STRIDE + i] = __half_as_ushort(__float2half_rn(kv.x));
                        kTH_b3[(d4 + 1) * GDN_MMA_HALF64_STRIDE + i] = __half_as_ushort(__float2half_rn(kv.y));
                        kTH_b3[(d4 + 2) * GDN_MMA_HALF64_STRIDE + i] = __half_as_ushort(__float2half_rn(kv.z));
                        kTH_b3[(d4 + 3) * GDN_MMA_HALF64_STRIDE + i] = __half_as_ushort(__float2half_rn(kv.w));
                    }
                } else {
                    const int dkInt = static_cast<int>(Dk);
                    for (int p = tid; p < GDN_CHUNK * dkInt; p += 256) {
                        const int i  = p / dkInt;
                        const int dd = p - i * dkInt;
                        float kv = 0.0f;
                        if (i < tt) {
                            kv = static_cast<float>(k_bh[static_cast<LongType>(t0 + i) * kS1 + static_cast<LongType>(dd) * kS3]);
                        }
                        kTH_b3[dd * GDN_MMA_HALF64_STRIDE + i] = __half_as_ushort(__float2half_rn(kv));
                    }
                }
            } else if constexpr (kIsHalfT) {
                if (kHalfVec4 && Dk == 128) {
                    for (int p4 = tid; p4 < (GDN_CHUNK * 128) / 4; p4 += 256) {
                        const int i  = p4 >> 5;
                        const int d4 = (p4 & 31) << 2;
                        if (i < tt) {
                            if constexpr (std::is_same<T, float16>::value) {
                                const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
                                    k_bh + static_cast<LongType>(t0 + i) * kS1 + d4));
                                kTH_b3[(d4 + 0) * GDN_MMA_HALF64_STRIDE + i] = static_cast<uint16_t>(raw.x & 0xFFFFu);
                                kTH_b3[(d4 + 1) * GDN_MMA_HALF64_STRIDE + i] = static_cast<uint16_t>(raw.x >> 16);
                                kTH_b3[(d4 + 2) * GDN_MMA_HALF64_STRIDE + i] = static_cast<uint16_t>(raw.y & 0xFFFFu);
                                kTH_b3[(d4 + 3) * GDN_MMA_HALF64_STRIDE + i] = static_cast<uint16_t>(raw.y >> 16);
                            } else {
                                const float4 kv = gdnLoadHalf4AsFloat4<T>(
                                    k_bh + static_cast<LongType>(t0 + i) * kS1 + d4);
                                kTH_b3[(d4 + 0) * GDN_MMA_HALF64_STRIDE + i] = __half_as_ushort(__float2half_rn(kv.x));
                                kTH_b3[(d4 + 1) * GDN_MMA_HALF64_STRIDE + i] = __half_as_ushort(__float2half_rn(kv.y));
                                kTH_b3[(d4 + 2) * GDN_MMA_HALF64_STRIDE + i] = __half_as_ushort(__float2half_rn(kv.z));
                                kTH_b3[(d4 + 3) * GDN_MMA_HALF64_STRIDE + i] = __half_as_ushort(__float2half_rn(kv.w));
                            }
                        } else {
                            kTH_b3[(d4 + 0) * GDN_MMA_HALF64_STRIDE + i] = 0u;
                            kTH_b3[(d4 + 1) * GDN_MMA_HALF64_STRIDE + i] = 0u;
                            kTH_b3[(d4 + 2) * GDN_MMA_HALF64_STRIDE + i] = 0u;
                            kTH_b3[(d4 + 3) * GDN_MMA_HALF64_STRIDE + i] = 0u;
                        }
                    }
                } else {
                    const int dkInt = static_cast<int>(Dk);
                    for (int p = tid; p < GDN_CHUNK * dkInt; p += 256) {
                        const int i  = p / dkInt;
                        const int dd = p - i * dkInt;
                        float kv = 0.0f;
                        if (i < tt) {
                            kv = static_cast<float>(k_bh[static_cast<LongType>(t0 + i) * kS1 + static_cast<LongType>(dd) * kS3]);
                        }
                        kTH_b3[dd * GDN_MMA_HALF64_STRIDE + i] = __half_as_ushort(__float2half_rn(kv));
                    }
                }
            }
            __syncthreads();

            // 1x8 warp layout: warpId owns columns [warpId*16 .. warpId*16 + 15], all 16 dv rows
            const int dkSBase = warpId * 16;
            if (dkSBase < static_cast<int>(Dk)) {
                float accS[2][4];
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int sR0 = g;
                    const int sR1 = g + 8;
                    const int sD0 = dkSBase + nt * 8 + t * 2;
                    accS[nt][0] = gateScale * S_s[sR0 * GDN_MMA_S_STRIDE + sD0];
                    accS[nt][1] = gateScale * S_s[sR0 * GDN_MMA_S_STRIDE + sD0 + 1];
                    accS[nt][2] = gateScale * S_s[sR1 * GDN_MMA_S_STRIDE + sD0];
                    accS[nt][3] = gateScale * S_s[sR1 * GDN_MMA_S_STRIDE + sD0 + 1];
                }
                for (int kk = 0; kk < GDN_CHUNK; kk += 16) {
                    const int kCol0 = kk + (t << 1);
                    const int kCol1 = kCol0 + 8;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(uTH_b3 + g       * GDN_MMA_HALF64_STRIDE + kCol0);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(uTH_b3 + (g + 8) * GDN_MMA_HALF64_STRIDE + kCol0);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(uTH_b3 + g       * GDN_MMA_HALF64_STRIDE + kCol1);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(uTH_b3 + (g + 8) * GDN_MMA_HALF64_STRIDE + kCol1);
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int dd = dkSBase + nt * 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(kTH_b3 + dd * GDN_MMA_HALF64_STRIDE + kCol0);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(kTH_b3 + dd * GDN_MMA_HALF64_STRIDE + kCol1);
                        gdnMmaM16N8K16Half<float16>(accS[nt], a0, a1, a2, a3, b0, b1);
                    }
                }
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int sR0 = g;
                    const int sR1 = g + 8;
                    const int sD0 = dkSBase + nt * 8 + t * 2;
                    S_s[sR0 * GDN_MMA_S_STRIDE + sD0]     = accS[nt][0];
                    S_s[sR0 * GDN_MMA_S_STRIDE + sD0 + 1] = accS[nt][1];
                    S_s[sR1 * GDN_MMA_S_STRIDE + sD0]     = accS[nt][2];
                    S_s[sR1 * GDN_MMA_S_STRIDE + sD0 + 1] = accS[nt][3];
                }
            }
            __syncthreads();
        }  // end if (tt > 0)

        // ---- B4: Frozen-state readout for padded rows [tt .. tv - 1] (when actualLen < L) ----
        if (tt < tv) {
            float accPad[4] = {};
            const int dvLane = dvBase + g;
            for (LongType dt = 0; dt < Dk; dt += 64) {
                const int tw = static_cast<int>(min(static_cast<LongType>(64), Dk - dt));
                for (int p = tid; p < GDN_CHUNK * 64; p += 256) {
                    const int i  = p >> 6;
                    const int dd = p & 63;
                    float qv = 0.0f;
                    if (i >= tt && i < tv && dd < tw) {
                        qv = static_cast<float>(q_bh[static_cast<LongType>(t0 + i) * qS1 + (dt + dd) * qS3]);
                    }
                    tile_s[i * GDN_MMA_K64_STRIDE + dd] = qv;
                }
                __syncthreads();
                for (int kk = 0; kk < tw; kk += 8) {
                    const GdnFragA af = gdnPackFragA<false>(
                        tile_s[(iBase + g)     * GDN_MMA_K64_STRIDE + (kk + t)],
                        tile_s[(iBase + g + 8) * GDN_MMA_K64_STRIDE + (kk + t)],
                        tile_s[(iBase + g)     * GDN_MMA_K64_STRIDE + (kk + t + 4)],
                        tile_s[(iBase + g + 8) * GDN_MMA_K64_STRIDE + (kk + t + 4)]);
                    gdnMmaAccum<false>(accPad, af,
                                       S_s[dvLane * GDN_MMA_S_STRIDE + (dt + kk + t)],
                                       S_s[dvLane * GDN_MMA_S_STRIDE + (dt + kk + t + 4)]);
                }
                __syncthreads();
            }
            const int rows[4] = {iBase + g, iBase + g, iBase + g + 8, iBase + g + 8};
            const int dvs[4]  = {dvBase + t * 2, dvBase + t * 2 + 1,
                                 dvBase + t * 2, dvBase + t * 2 + 1};
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                if (rows[e] >= tt && rows[e] < tv) {
                    y_bh[static_cast<LongType>(t0 + rows[e]) * yS1 + static_cast<LongType>(dv0 + dvs[e]) * yS3] =
                        static_cast<T>(accPad[e]);
                }
            }
            __syncthreads();
        }
    }

    T* stateTarget = gatedDeltaStateTarget<T>(stateIn, stateOut, commitFlag);
    for (int p = tid; p < GDN_DV_BLK16 * static_cast<int>(Dk); p += 256) {
        const int dk = p >> 4;
        const int dv = p & 15;
        stateTarget[stateBase + static_cast<LongType>(dk) * Dv + (dv0 + dv)] =
            static_cast<T>(S_s[dv * GDN_MMA_S_STRIDE + dk]);
    }
#endif
}

// ---------------------------------------------------------------------------
// Persistent per-(device, stream) scratch slab for chunked GDN prefill.
//
// All chunked intermediates (workingState, workingStateOut, optional Q/K norm
// buffers, Kt, U0, MU0, Qeff, lcg) are strictly ephemeral within a single
// gatedDeltaRule call and strictly serialized along `stream`. Sharing one
// persistent slab across every GDN layer in a captured CUDA graph avoids
// bump-allocating ~230 MB x 48 layers = ~11 GB from tl_captureWorkspace and
// works even on warm DSP disk-cache hits where the first call is already inside
// stream capture (via cudaStreamCaptureModeRelaxed around cudaMalloc).
// ---------------------------------------------------------------------------
struct GdnChunkScratchKey {
    int deviceId;
    uintptr_t streamId;
    bool operator==(const GdnChunkScratchKey& o) const {
        return deviceId == o.deviceId && streamId == o.streamId;
    }
};

struct GdnChunkScratchKeyHash {
    size_t operator()(const GdnChunkScratchKey& k) const {
        size_t h = std::hash<int>{}(k.deviceId);
        h ^= std::hash<uintptr_t>{}(k.streamId) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

struct GdnChunkScratchSlot {
    void* ptr = nullptr;
    size_t bytes = 0;
    bool usedInCapture = false;
    std::vector<void*> pinnedCaptureSlabs;
};

static inline size_t gdnAlign256(size_t n) {
    return (n + 255ULL) & ~255ULL;
}

static void* acquireGdnChunkScratch(int deviceId, cudaStream_t stream, size_t neededBytes, bool capturing) {
    if (neededBytes == 0) return nullptr;
    const size_t alignedBytes = gdnAlign256(neededBytes);
    const GdnChunkScratchKey key{deviceId, reinterpret_cast<uintptr_t>(stream)};
    static std::mutex lock;
    static std::unordered_map<GdnChunkScratchKey, GdnChunkScratchSlot, GdnChunkScratchKeyHash> slabs;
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
            DebugHelper::clearExpectedCudaErrorNoexcept(err, "acquireGdnChunkScratch");
        }
        newPtr = nullptr;
    }

    if (exchanged) {
        cudaStreamCaptureMode restore = prevMode;
        (void)cudaThreadExchangeStreamCaptureMode(&restore);
    }
    if (newPtr == nullptr) {
        return nullptr;
    }

    if (slot.ptr != nullptr) {
        if (slot.usedInCapture || capturing) {
            // Never free a slab whose device address may be baked into an active CUDA graph.
            slot.pinnedCaptureSlabs.push_back(slot.ptr);
        } else {
            (void)cudaStreamSynchronize(stream);
            (void)cudaFree(slot.ptr);
        }
    }
    slot.ptr = newPtr;
    slot.bytes = alignedBytes;
    slot.usedInCapture = capturing;
    return slot.ptr;
}

static bool gdnForceDualTf32() {
    static const bool forced = []() -> bool {
        const char* env = std::getenv("ND4J_GDN_DUAL_TF32");
        if (env == nullptr || env[0] == '\0') return false;
        return env[0] == '1' || env[0] == 't' || env[0] == 'T' || env[0] == 'y' || env[0] == 'Y';
    }();
    return forced;
}

// ---------------------------------------------------------------------------
// Host launcher for sm_80+ Tensor Core MMA chunked path (compact M, direct state I/O)
// ---------------------------------------------------------------------------
template<typename T, bool kDual = std::is_same<T, float>::value>
static void launchGatedDeltaRuleChunkedMma(
    const T* q, const T* k, const T* v,
    const T* betaArr, const T* gateArr,
    const T* dtBias, LongType dtBiasS0,
    const T* ssmA, LongType ssmAS0,
    const LongType* actualLenDevice,
    const T* stateIn,
    T* stateOut,
    const int32_t* commitFlagDevice,
    float* d_Kt,
    float* d_U0,
    float* d_M,
    float* d_lcg,
    T* out,
    LongType B, LongType L, LongType H, LongType Dk, LongType Dv,
    LongType qkGroup, LongType qS0, LongType qS1, LongType qS2, LongType qS3,
    LongType kS0, LongType kS1, LongType kS2, LongType kS3,
    LongType vS0, LongType vS1, LongType vS2, LongType vS3,
    LongType bS0, LongType bS1, LongType bS2,
    LongType gS0, LongType gS1, LongType gS2,
    LongType oS0, LongType oS1, LongType oS2, LongType oS3,
    cudaStream_t stream)
{
    const LongType nC = (L + GDN_CHUNK - 1) / GDN_CHUNK;
    dim3 gridA(nC, B * H, 1);
    const dim3 intraDims = gatedDeltaNamedBlockDims("gdn_chunk", nC, 256, 256, 256);
    const LongType numDvBlocks = (Dv + GDN_DV_BLK - 1) / GDN_DV_BLK;
    dim3 gridB(numDvBlocks, B * H, 1);
    const dim3 scanDims = gatedDeltaNamedBlockDims("gdn_chunk", numDvBlocks, 256, 256, 256);

    // Kernel A MMA smem: 4*64 + 64*65 + 64*33 = 6,528 floats = 26,112 bytes (3 CTAs/SM = 78.3 KB -> requires MaxShared carveout)
    const size_t smemAMma = (4 * GDN_CHUNK
                             + GDN_CHUNK * GDN_MMA_MAT_STRIDE
                             + GDN_CHUNK * GDN_MMA_TILE_STRIDE) * sizeof(float);
    const size_t launchSmemAMma = std::max<size_t>(smemAMma, intraDims.z);
    {
        static bool configuredCarveoutA[16] = {};
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 16 && !configuredCarveoutA[dev]) {
            cudaFuncSetAttribute(gdnChunkIntraMmaKernel<T, kDual>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            configuredCarveoutA[dev] = true;
        }
    }
    if (launchSmemAMma > 48ULL * 1024ULL &&
        cudaFuncSetAttribute(gdnChunkIntraMmaKernel<T, kDual>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(launchSmemAMma)) != cudaSuccess) {
        THROW_EXCEPTION("gdnChunkIntraMmaKernel shared-memory opt-in failed");
    }
    gdnChunkIntraMmaKernel<T, kDual><<<gridA, intraDims.y, launchSmemAMma, stream>>>(
        q, k, v, betaArr, gateArr, dtBias, dtBiasS0, ssmA, ssmAS0,
        d_Kt, d_U0, d_M, d_lcg, actualLenDevice,
        B, L, H, Dk, Dv, nC,
        qkGroup, qS0, qS1, qS2, qS3,
        kS0, kS1, kS2, kS3,
        vS0, vS1, vS2, vS3,
        bS0, bS1, bS2,
        gS0, gS1, gS2);
    DebugHelper::checkGlobalErrorCode("gdnChunkIntraMmaKernel failed");

    // Kernel B MMA: when Dv=64, H=24 (NemoChonk: numDvBlocks*B*H = 48 = 1 CTA/SM), halve Dv
    // tile 32 -> 16 so grid=(4,24)=96 CTAs = 2 CTAs/SM (16 warps/SM, zero tail wave, 35.8 KB SMEM,
    // ~28 KB L1/SM, single-pass 1x8 B3 with zero dt loop).
    if constexpr (!kDual) {
        if ((Dv > 0) && ((Dv & 15) == 0) && (Dk > 0) && (Dk <= 128) && (numDvBlocks * B * H <= 48)) {
            const LongType numDvBlocks16 = Dv / GDN_DV_BLK16;
            dim3 gridB16(numDvBlocks16, B * H, 1);
            const size_t smemB16 = (static_cast<size_t>(GDN_DV_BLK16) * GDN_MMA_S_STRIDE
                                    + static_cast<size_t>(GDN_CHUNK) * GDN_MMA_U16_STRIDE
                                    + static_cast<size_t>(GDN_MMA_SCAN16_TILE_FLOATS)
                                    + 2 * GDN_CHUNK) * sizeof(float);
            const size_t launchSmemB16 = std::max<size_t>(smemB16, scanDims.z);
            {
                static bool configuredCarveoutB16[16] = {};
                int dev = 0;
                if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 16 && !configuredCarveoutB16[dev]) {
                    cudaFuncSetAttribute(gdnChunkScanMmaDv16Kernel<T>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout,
                                         cudaSharedmemCarveoutMaxShared);
                    configuredCarveoutB16[dev] = true;
                }
            }
            if (launchSmemB16 > 48ULL * 1024ULL &&
                cudaFuncSetAttribute(gdnChunkScanMmaDv16Kernel<T>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(launchSmemB16)) != cudaSuccess) {
                THROW_EXCEPTION("gdnChunkScanMmaDv16Kernel shared-memory opt-in failed");
            }
            gdnChunkScanMmaDv16Kernel<T><<<gridB16, scanDims.y, launchSmemB16, stream>>>(
                q, k, d_Kt, d_U0, d_M, d_lcg, actualLenDevice,
                stateIn, stateOut, commitFlagDevice, out,
                B, L, H, Dk, Dv, nC, qkGroup,
                qS0, qS1, qS2, qS3,
                kS0, kS1, kS2, kS3,
                oS0, oS1, oS2, oS3);
            DebugHelper::checkGlobalErrorCode("gdnChunkScanMmaDv16Kernel failed");
            return;
        }
    }

    // Kernel B MMA smem: 32*132 + 64*40 + 4608 (2*64*36 >= 64*68) + 2*64 = 11,520 floats = 46,080 bytes (2 CTAs/SM = 92.2 KB -> requires MaxShared carveout)
    const size_t smemBMma = (static_cast<size_t>(GDN_DV_BLK) * GDN_MMA_S_STRIDE
                             + static_cast<size_t>(GDN_CHUNK) * GDN_MMA_U_STRIDE
                             + static_cast<size_t>(GDN_MMA_SCAN_TILE_FLOATS)
                             + 2 * GDN_CHUNK) * sizeof(float);
    const size_t launchSmemBMma = std::max<size_t>(smemBMma, scanDims.z);
    {
        static bool configuredCarveoutB[16] = {};
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 16 && !configuredCarveoutB[dev]) {
            cudaFuncSetAttribute(gdnChunkScanMmaKernel<T, kDual>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            configuredCarveoutB[dev] = true;
        }
    }
    if (launchSmemBMma > 48ULL * 1024ULL &&
        cudaFuncSetAttribute(gdnChunkScanMmaKernel<T, kDual>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(launchSmemBMma)) != cudaSuccess) {
        THROW_EXCEPTION("gdnChunkScanMmaKernel shared-memory opt-in failed");
    }
    gdnChunkScanMmaKernel<T, kDual><<<gridB, scanDims.y, launchSmemBMma, stream>>>(
        q, k, d_Kt, d_U0, d_M, d_lcg, actualLenDevice,
        stateIn, stateOut, commitFlagDevice, out,
        B, L, H, Dk, Dv, nC, qkGroup,
        qS0, qS1, qS2, qS3,
        kS0, kS1, kS2, kS3,
        oS0, oS1, oS2, oS3);
    DebugHelper::checkGlobalErrorCode("gdnChunkScanMmaKernel failed");
}

// ---------------------------------------------------------------------------
// Host launcher for scalar chunked fallback path (double / pre-Ampere / unaligned Dk)
// ---------------------------------------------------------------------------
template<typename T>
static void launchGatedDeltaRuleChunked(
    const T* q, const T* k, const T* v,
    const T* betaArr, const T* gateArr,
    const T* dtBias, LongType dtBiasS0,
    const T* ssmA, LongType ssmAS0,
    const LongType* actualLenDevice,
    typename simdOps::AggregateType<T>::type* workingStateIn,
    typename simdOps::AggregateType<T>::type* workingStateOut,
    typename simdOps::AggregateType<T>::type* d_Kt,
    typename simdOps::AggregateType<T>::type* d_U0,
    typename simdOps::AggregateType<T>::type* d_MU0,
    typename simdOps::AggregateType<T>::type* d_Qeff,
    typename simdOps::AggregateType<T>::type* d_lcg,
    T* out,
    LongType B, LongType L, LongType H, LongType Dk, LongType Dv,
    LongType qkGroup, LongType qS0, LongType qS1, LongType qS2, LongType qS3,
    LongType kS0, LongType kS1, LongType kS2, LongType kS3,
    LongType vS0, LongType vS1, LongType vS2, LongType vS3,
    LongType bS0, LongType bS1, LongType bS2,
    LongType gS0, LongType gS1, LongType gS2,
    LongType oS0, LongType oS1, LongType oS2, LongType oS3,
    cudaStream_t stream)
{
    using AccT = typename simdOps::AggregateType<T>::type;
    const LongType nC = (L + GDN_CHUNK - 1) / GDN_CHUNK;

    dim3 gridA(nC, B * H, 1);
    const dim3 intraDims = gatedDeltaNamedBlockDims("gdn_chunk", nC, 256, 256, 256);
    const LongType numDvBlocks = (Dv + GDN_DV_BLK - 1) / GDN_DV_BLK;
    dim3 gridB(numDvBlocks, B * H, 1);
    const dim3 scanDims = gatedDeltaNamedBlockDims("gdn_chunk", numDvBlocks, 256, 256, 256);

    // Kernel A: (nC, B*H, 1) blocks, 256 threads each
    // Shared memory: 4*C + C*(C+1) + 2*C*36  (lcg,bet,eg,bg = 4C; As = C*(C+1); kst,qst = 2*C*36)
    const size_t smemA =
        (4 * GDN_CHUNK + GDN_CHUNK * (GDN_CHUNK + 1) + 2 * GDN_CHUNK * 36) * sizeof(AccT);
    const size_t launchSmemA = std::max<size_t>(smemA, intraDims.z);
    if (cudaFuncSetAttribute(gdnChunkIntraKernel<T>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(launchSmemA)) != cudaSuccess) {
        THROW_EXCEPTION("gdnChunkIntraKernel shared-memory opt-in failed");
    }
    gdnChunkIntraKernel<T><<<gridA, intraDims.y, launchSmemA, stream>>>(
        q, k, v, betaArr, gateArr, dtBias, dtBiasS0, ssmA, ssmAS0,
        d_Kt, d_U0, d_MU0, d_Qeff, d_lcg, actualLenDevice,
        B, L, H, Dk, Dv, nC,
        qkGroup, qS0, qS1, qS2, qS3,
        kS0, kS1, kS2, kS3,
        vS0, vS1, vS2, vS3,
        bS0, bS1, bS2,
        gS0, gS1, gS2);
    DebugHelper::checkGlobalErrorCode("gdnChunkIntraKernel failed");

    // Kernel B: (Dv/DV_BLK, B*H, 1) blocks, 256 threads each
    // Shared memory: S_s[DV_BLK*(Dk+4)] + U_s[C*(DV_BLK+4)] + lcg_s[C] + r_s[C] + kst_s[C*(Dk+4)]
    // For Dk=128, DV_BLK=32, C=64:
    const size_t smemB = ((LongType)GDN_DV_BLK * (128 + 4) +
                          (LongType)GDN_CHUNK   * (GDN_DV_BLK + 4) +
                          2 * GDN_CHUNK +
                          (LongType)GDN_CHUNK   * (128 + 4)) * sizeof(AccT);
    // smemB (~60KB) exceeds the 48KB default dynamic shared-memory limit; launching
    // without this opt-in fails with cudaErrorInvalidValue on every architecture.
    const size_t launchSmemB = std::max<size_t>(smemB, scanDims.z);
    if (cudaFuncSetAttribute(gdnChunkScanKernel<T>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(launchSmemB)) != cudaSuccess) {
        THROW_EXCEPTION("gdnChunkScanKernel shared-memory opt-in failed");
    }
    gdnChunkScanKernel<T><<<gridB, scanDims.y, launchSmemB, stream>>>(
        q, k, d_Kt, d_U0, d_MU0, d_Qeff, d_lcg, actualLenDevice,
        workingStateIn, workingStateOut, out,
        B, L, H, Dk, Dv, nC, qkGroup,
        qS0, qS1, qS2, qS3,
        kS0, kS1, kS2, kS3,
        oS0, oS1, oS2, oS3);
    DebugHelper::checkGlobalErrorCode("gdnChunkScanKernel failed");
}

// Normalizes Q and K [B, L, H_qk, D_k] into dense row-major temporary buffers
// before launchGatedDeltaRuleChunked when fused Q/K RMSNorm is active (prefill L >= 64).
// One warp per (b, t, h_qk) row, grid-stride over rows, zero shared memory.
template <typename T>
SD_KERNEL __launch_bounds__(256, 4) static void gdnNormalizeQkPairKernel(
    const T* __restrict__ qSrc,
    const T* __restrict__ kSrc,
    T* __restrict__ qDst,
    T* __restrict__ kDst,
    const LongType B, const LongType L, const LongType H_qk, const LongType D_k,
    const LongType qS0, const LongType qS1, const LongType qS2, const LongType qS3,
    const LongType kS0, const LongType kS1, const LongType kS2, const LongType kS3,
    const double qkNormEps, const double qNormScale, const double kNormScale) {
    using AccT = typename simdOps::AggregateType<T>::type;
    const LongType totalRows = B * L * H_qk;
    const LongType globalTid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType warpIdx = globalTid >> 5;
    const LongType totalWarps = (static_cast<LongType>(gridDim.x) * blockDim.x) >> 5;
    const unsigned int lane = static_cast<unsigned int>(threadIdx.x & 31u);
    const AccT eps = static_cast<AccT>(qkNormEps);
    const AccT qScale = static_cast<AccT>(qNormScale);
    const AccT kScale = static_cast<AccT>(kNormScale);
    const bool useU32 = (totalRows <= 0x7FFFFFFFLL);
    const uint32_t h32 = static_cast<uint32_t>(H_qk);
    const uint32_t l32 = static_cast<uint32_t>(L);
    const bool unitStride = (qS3 == 1 && kS3 == 1);

    auto loadVal = [](const T* __restrict__ ptr) -> AccT {
        if constexpr (std::is_same<T, float>::value || std::is_same<T, double>::value) {
            return static_cast<AccT>(__ldg(ptr));
        } else {
            return static_cast<AccT>(*ptr);
        }
    };

    if (D_k == 128 && unitStride) {
        // Register-cached single-read path for D_k == 128 (STACK:0):
        // eliminates the redundant second global memory read of qSrc and kSrc while
        // preserving exact per-lane reproducible accumulation order.
        for (LongType row = warpIdx; row < totalRows; row += totalWarps) {
            LongType h_qk, t, b;
            if (useU32) {
                const uint32_t r32 = static_cast<uint32_t>(row);
                const uint32_t bt32 = r32 / h32;
                h_qk = static_cast<LongType>(r32 - bt32 * h32);
                if (B == 1) {
                    t = static_cast<LongType>(bt32);
                    b = 0;
                } else {
                    const uint32_t b32 = bt32 / l32;
                    t = static_cast<LongType>(bt32 - b32 * l32);
                    b = static_cast<LongType>(b32);
                }
            } else {
                h_qk = row % H_qk;
                const LongType bt = row / H_qk;
                t = bt % L;
                b = bt / L;
            }
            const T* __restrict__ qRow = qSrc + b * qS0 + t * qS1 + h_qk * qS2;
            const T* __restrict__ kRow = kSrc + b * kS0 + t * kS1 + h_qk * kS2;
            T* __restrict__ qOutRow = qDst + row * 128;
            T* __restrict__ kOutRow = kDst + row * 128;

            if constexpr (std::is_same<T, float>::value) {
                const bool aligned16 =
                    (((reinterpret_cast<uintptr_t>(qRow) | reinterpret_cast<uintptr_t>(kRow) |
                       reinterpret_cast<uintptr_t>(qOutRow) | reinterpret_cast<uintptr_t>(kOutRow)) & 15u) == 0u);
                if (aligned16) {
                    const float4 qv = __ldcs(reinterpret_cast<const float4*>(qRow) + lane);
                    const float4 kv = __ldcs(reinterpret_cast<const float4*>(kRow) + lane);

                    AccT qSq = static_cast<AccT>(0);
                    qSq = reproducible::add<AccT>(qSq, reproducible::multiply<AccT>(qv.x, qv.x));
                    qSq = reproducible::add<AccT>(qSq, reproducible::multiply<AccT>(qv.y, qv.y));
                    qSq = reproducible::add<AccT>(qSq, reproducible::multiply<AccT>(qv.z, qv.z));
                    qSq = reproducible::add<AccT>(qSq, reproducible::multiply<AccT>(qv.w, qv.w));

                    AccT kSq = static_cast<AccT>(0);
                    kSq = reproducible::add<AccT>(kSq, reproducible::multiply<AccT>(kv.x, kv.x));
                    kSq = reproducible::add<AccT>(kSq, reproducible::multiply<AccT>(kv.y, kv.y));
                    kSq = reproducible::add<AccT>(kSq, reproducible::multiply<AccT>(kv.z, kv.z));
                    kSq = reproducible::add<AccT>(kSq, reproducible::multiply<AccT>(kv.w, kv.w));

                    #pragma unroll
                    for (unsigned int offset = 16; offset > 0; offset >>= 1) {
                        qSq = reproducible::add<AccT>(qSq, __shfl_xor_sync(0xffffffffu, qSq, offset));
                        kSq = reproducible::add<AccT>(kSq, __shfl_xor_sync(0xffffffffu, kSq, offset));
                    }
                    const AccT qInv = reproducible::multiply<AccT>(
                        qScale,
                        reproducible::divide<AccT>(
                            static_cast<AccT>(1),
                            sd::math::sd_sqrt<AccT, AccT>(
                                reproducible::add<AccT>(reproducible::divide<AccT>(qSq, static_cast<AccT>(128)), eps))));
                    const AccT kInv = reproducible::multiply<AccT>(
                        kScale,
                        reproducible::divide<AccT>(
                            static_cast<AccT>(1),
                            sd::math::sd_sqrt<AccT, AccT>(
                                reproducible::add<AccT>(reproducible::divide<AccT>(kSq, static_cast<AccT>(128)), eps))));

                    float4 qOut;
                    qOut.x = reproducible::multiply<AccT>(qv.x, qInv);
                    qOut.y = reproducible::multiply<AccT>(qv.y, qInv);
                    qOut.z = reproducible::multiply<AccT>(qv.z, qInv);
                    qOut.w = reproducible::multiply<AccT>(qv.w, qInv);
                    float4 kOut;
                    kOut.x = reproducible::multiply<AccT>(kv.x, kInv);
                    kOut.y = reproducible::multiply<AccT>(kv.y, kInv);
                    kOut.z = reproducible::multiply<AccT>(kv.z, kInv);
                    kOut.w = reproducible::multiply<AccT>(kv.w, kInv);

                    __stcs(reinterpret_cast<float4*>(qOutRow) + lane, qOut);
                    __stcs(reinterpret_cast<float4*>(kOutRow) + lane, kOut);
                    continue;
                }
            }

            const AccT q0 = loadVal(qRow + lane);
            const AccT q1 = loadVal(qRow + lane + 32);
            const AccT q2 = loadVal(qRow + lane + 64);
            const AccT q3 = loadVal(qRow + lane + 96);
            const AccT k0 = loadVal(kRow + lane);
            const AccT k1 = loadVal(kRow + lane + 32);
            const AccT k2 = loadVal(kRow + lane + 64);
            const AccT k3 = loadVal(kRow + lane + 96);

            AccT qSq = static_cast<AccT>(0);
            qSq = reproducible::add<AccT>(qSq, reproducible::multiply<AccT>(q0, q0));
            qSq = reproducible::add<AccT>(qSq, reproducible::multiply<AccT>(q1, q1));
            qSq = reproducible::add<AccT>(qSq, reproducible::multiply<AccT>(q2, q2));
            qSq = reproducible::add<AccT>(qSq, reproducible::multiply<AccT>(q3, q3));

            AccT kSq = static_cast<AccT>(0);
            kSq = reproducible::add<AccT>(kSq, reproducible::multiply<AccT>(k0, k0));
            kSq = reproducible::add<AccT>(kSq, reproducible::multiply<AccT>(k1, k1));
            kSq = reproducible::add<AccT>(kSq, reproducible::multiply<AccT>(k2, k2));
            kSq = reproducible::add<AccT>(kSq, reproducible::multiply<AccT>(k3, k3));

            #pragma unroll
            for (unsigned int offset = 16; offset > 0; offset >>= 1) {
                qSq = reproducible::add<AccT>(qSq, __shfl_xor_sync(0xffffffffu, qSq, offset));
                kSq = reproducible::add<AccT>(kSq, __shfl_xor_sync(0xffffffffu, kSq, offset));
            }
            const AccT qInv = reproducible::multiply<AccT>(
                qScale,
                reproducible::divide<AccT>(
                    static_cast<AccT>(1),
                    sd::math::sd_sqrt<AccT, AccT>(
                        reproducible::add<AccT>(reproducible::divide<AccT>(qSq, static_cast<AccT>(128)), eps))));
            const AccT kInv = reproducible::multiply<AccT>(
                kScale,
                reproducible::divide<AccT>(
                    static_cast<AccT>(1),
                    sd::math::sd_sqrt<AccT, AccT>(
                        reproducible::add<AccT>(reproducible::divide<AccT>(kSq, static_cast<AccT>(128)), eps))));

            qOutRow[lane]      = static_cast<T>(reproducible::multiply<AccT>(q0, qInv));
            qOutRow[lane + 32] = static_cast<T>(reproducible::multiply<AccT>(q1, qInv));
            qOutRow[lane + 64] = static_cast<T>(reproducible::multiply<AccT>(q2, qInv));
            qOutRow[lane + 96] = static_cast<T>(reproducible::multiply<AccT>(q3, qInv));
            kOutRow[lane]      = static_cast<T>(reproducible::multiply<AccT>(k0, kInv));
            kOutRow[lane + 32] = static_cast<T>(reproducible::multiply<AccT>(k1, kInv));
            kOutRow[lane + 64] = static_cast<T>(reproducible::multiply<AccT>(k2, kInv));
            kOutRow[lane + 96] = static_cast<T>(reproducible::multiply<AccT>(k3, kInv));
        }
        return;
    }

    for (LongType row = warpIdx; row < totalRows; row += totalWarps) {
        const LongType h_qk = row % H_qk;
        const LongType bt = row / H_qk;
        const LongType t = bt % L;
        const LongType b = bt / L;
        const LongType qBase = b * qS0 + t * qS1 + h_qk * qS2;
        const LongType kBase = b * kS0 + t * kS1 + h_qk * kS2;
        const LongType dstBase = row * D_k;

        AccT qSq = static_cast<AccT>(0);
        AccT kSq = static_cast<AccT>(0);
        for (LongType dk = lane; dk < D_k; dk += 32) {
            const AccT qv = static_cast<AccT>(qSrc[qBase + dk * qS3]);
            const AccT kv = static_cast<AccT>(kSrc[kBase + dk * kS3]);
            qSq = reproducible::add<AccT>(qSq, reproducible::multiply<AccT>(qv, qv));
            kSq = reproducible::add<AccT>(kSq, reproducible::multiply<AccT>(kv, kv));
        }
        #pragma unroll
        for (unsigned int offset = 16; offset > 0; offset >>= 1) {
            qSq = reproducible::add<AccT>(qSq, __shfl_xor_sync(0xffffffffu, qSq, offset));
            kSq = reproducible::add<AccT>(kSq, __shfl_xor_sync(0xffffffffu, kSq, offset));
        }
        const AccT qInv = reproducible::multiply<AccT>(
            qScale,
            reproducible::divide<AccT>(
                static_cast<AccT>(1),
                sd::math::sd_sqrt<AccT, AccT>(
                    reproducible::add<AccT>(reproducible::divide<AccT>(qSq, static_cast<AccT>(D_k)), eps))));
        const AccT kInv = reproducible::multiply<AccT>(
            kScale,
            reproducible::divide<AccT>(
                static_cast<AccT>(1),
                sd::math::sd_sqrt<AccT, AccT>(
                    reproducible::add<AccT>(reproducible::divide<AccT>(kSq, static_cast<AccT>(D_k)), eps))));
        for (LongType dk = lane; dk < D_k; dk += 32) {
            qDst[dstBase + dk] = static_cast<T>(
                reproducible::multiply<AccT>(static_cast<AccT>(qSrc[qBase + dk * qS3]), qInv));
            kDst[dstBase + dk] = static_cast<T>(
                reproducible::multiply<AccT>(static_cast<AccT>(kSrc[kBase + dk * kS3]), kInv));
        }
    }
}

template <typename T>
static void gatedDeltaRuleFromArrays(
                     LaunchContext* context, NDArray* Q, NDArray* K, NDArray* V,
                     NDArray* beta, NDArray* gate, NDArray* stateIn,
                     NDArray* actualLen, NDArray* output, NDArray* stateOut,
                     NDArray* prefixOut, NDArray* commitFlag,
                     NDArray* dtBias, NDArray* ssmA,
                     double qkNormEps, double qNormScale, double kNormScale) {
    using AccT = typename simdOps::AggregateType<T>::type;
    const auto* commitFlagDevice =
        commitFlag != nullptr ? reinterpret_cast<const int32_t*>(commitFlag->specialBuffer()) : nullptr;
    const auto* dtBiasDevice =
        dtBias != nullptr ? reinterpret_cast<const T*>(dtBias->specialBuffer()) : nullptr;
    const LongType dtBiasS0 = dtBias != nullptr ? dtBias->strideAt(0) : 0;
    const auto* ssmADevice =
        ssmA != nullptr ? reinterpret_cast<const T*>(ssmA->specialBuffer()) : nullptr;
    const LongType ssmAS0 = ssmA != nullptr ? ssmA->strideAt(0) : 0;

    // H is the value-head count; Q/K may carry fewer (grouped) heads, each shared
    // by qkGroup consecutive value heads (validated by the op).
    const auto B = Q->sizeAt(0);
    const auto L = Q->sizeAt(1);
    const auto H = V->sizeAt(2);
    const LongType qkGroup = H / Q->sizeAt(2);
    const auto D_k = Q->sizeAt(3);
    const auto D_v = V->sizeAt(3);

    auto stream = context->getCudaStream();
    static unsigned long long gdrTraceCallCount = 0;
    const unsigned long long gdrCallId = gdrTraceCallCount++;
    const LongType stateElems = B * H * D_k * D_v;
    const size_t stateBytes = stateElems * sizeof(AccT);
    int deviceId = sd::AffinityManager::currentDeviceId();
    // Promoted scratch for launchGatedDeltaRuleChunked's internal WY-representation
    // temporaries; released when the manager leaves scope. The sequential kernel
    // needs none of this: its accumulator lives in shared memory for the whole
    // step loop and is stored to stateOut/stateIn once (see
    // gatedDeltaRuleSequenceKernel's doc comment above), so it allocates nothing
    // and stays graph-capture safe.
    //
    // A directState fast path that points this scratch straight at stateOut's
    // buffer (skipping the allocation below when dtypes match and the layout
    // is safe) is not safe here: it would contradict the "allocates nothing"
    // invariant documented just above, and would double-write state when
    // directState is false -- launchGatedDeltaRule already performs the
    // complete, commit-flag-gated write into stateIn/stateOut by itself
    // (gatedDeltaStateTarget below), so a trailing copy from a
    // separately-populated scratch would stomp that correct result with the
    // pre-call snapshot. See the corresponding note at the end of the
    // sequential branch.
    // The chunked (WY) prefill uses a single persistent per-(device, stream)
    // scratch slab shared across all GDN layers in a captured CUDA graph
    // (0 bytes of tl_captureWorkspace); the sequential path keeps the state in
    // shared memory and allocates nothing.
    const size_t chunkIntraSharedMemory =
        (4 * GDN_CHUNK + GDN_CHUNK * (GDN_CHUNK + 1) + 2 * GDN_CHUNK * 36) * sizeof(AccT);
    const size_t chunkScanSharedMemory =
        ((LongType)GDN_DV_BLK * (128 + 4) +
         (LongType)GDN_CHUNK * (GDN_DV_BLK + 4) +
         2 * GDN_CHUNK +
         (LongType)GDN_CHUNK * (128 + 4)) * sizeof(AccT);
    int maxSharedMemory = 0;
    cudaDeviceGetAttribute(
        &maxSharedMemory, cudaDevAttrMaxSharedMemoryPerBlockOptin, deviceId);
    const bool useChunked = (L >= GDN_CHUNK)
        && (prefixOut == nullptr)
        && (D_v % GDN_DV_BLK == 0)
        && (D_k <= 128)
        && (chunkIntraSharedMemory <= static_cast<size_t>(maxSharedMemory))
        && (chunkScanSharedMemory <= static_cast<size_t>(maxSharedMemory));
    // Both paths address the recurrent state as dense row-major [B, H, D_k, D_v]; the layout contract is checked by the
    // public entry BEFORE the prepare..register bracket opens.

    // GDR_PRECHECK: env-gated (ND4J_GDR_POSTCHECK=1 shares the switch). Syncs the
    // stream THEN scans every input for non-finite values AT LAUNCH TIME. This is
    // the at-launch counterpart to GDR_POSTCHECK: the fixture capture happens at
    // lineage-dump time (after failure), so clean fixture inputs do NOT prove the
    // kernel received clean inputs. If this fires, an input was corrupted between
    // its producing op and this call; if clean while the output postcheck fails,
    // the corruption is generated INSIDE the call (scratch/state race).
    static const bool gdrPreCheck = [] {
        const char* e = std::getenv("ND4J_GDR_POSTCHECK");
        return e != nullptr && e[0] == '1';
    }();
    if (gdrPreCheck && L <= 16) {
        // NEVER sync a stream that is capturing a CUDA graph — the sync invalidates
        // the capture and fails the whole plan execution (status 50 KERNEL_FAILURE).
        if (DebugHelper::streamIsBeingCaptured(stream)) {
            fprintf(stderr, "[GDR-PRECHECK] call=%llu L=%lld SKIP: stream capturing\n",
                    gdrCallId, (long long)L);
        } else {
        DebugHelper::syncForHostRead(stream, "gatedDeltaRule: GDR_PRECHECK input scan");
        auto scanArr = [](const char* name, NDArray* a) -> std::string {
            if (a == nullptr) return name + std::string("=null");
            const LongType n = a->lengthOf();
            unsigned long long nanC = 0, infC = 0;
            double mn = 0.0, mx = 0.0;
            bool first = true;
            for (LongType i = 0; i < n; ++i) {
                const double v = static_cast<double>(a->e<AccT>(i));
                if (std::isnan(v)) { nanC++; continue; }
                if (std::isinf(v)) { infC++; continue; }
                if (first) { mn = mx = v; first = false; }
                else { mn = std::min(mn, v); mx = std::max(mx, v); }
            }
            char buf[192];
            snprintf(buf, sizeof(buf), "%s[n=%lld nan=%llu inf=%llu min=%.6g max=%.6g]",
                     name, (long long)n, nanC, infC, mn, mx);
            return std::string(buf);
        };
        fprintf(stderr, "[GDR-PRECHECK] call=%llu L=%lld sOut=%p %s %s %s %s %s %s\n",
                gdrCallId, (long long)L, (void*)stateOut->specialBuffer(),
                scanArr("Q", Q).c_str(), scanArr("K", K).c_str(), scanArr("V", V).c_str(),
                scanArr("beta", beta).c_str(), scanArr("gate", gate).c_str(),
                scanArr("sIn", stateIn).c_str());
        fflush(stderr);
        }
    }

    // GDR_LAUNCH_TRACE: host-side only (no sync, no device reads, no value dumps).
    // Enabled via ND4J_GDR_LAUNCH_TRACE=1. Records exactly what device memory the
    // kernels were handed at launch time so a post-mortem lineage dump can be
    // diffed against it (catches stale input pointers, recycled pool scratch,
    // stream switches, and stale actualLen host mirror without perturbing timing).
    static const bool gdrLaunchTrace = [] {
        const char* e = std::getenv("ND4J_GDR_LAUNCH_TRACE");
        return e != nullptr && e[0] == '1';
    }();
    if (gdrLaunchTrace) {
        static void* gdrTraceLastStream = nullptr;
        const LongType lenHost =
            (actualLen != nullptr && actualLen->buffer() != nullptr)
                ? *reinterpret_cast<const LongType*>(actualLen->buffer())
                : -1;
        fprintf(stderr,
                "[GDR-TRACE] call=%llu seq=%d L=%lld B=%lld H=%lld dk=%lld dv=%lld "
                "Q=%p K=%p V=%p beta=%p gate=%p sIn=%p len=%p lenHost=%lld "
                "out=%p sOut=%p stream=%p streamPrev=%p useChunked=%d\n",
                gdrCallId,
                actualLen != nullptr ? 1 : 0,
                (long long)L, (long long)B, (long long)H,
                (long long)D_k, (long long)D_v,
                (void*)Q->specialBuffer(), (void*)K->specialBuffer(),
                (void*)V->specialBuffer(), (void*)beta->specialBuffer(),
                (void*)gate->specialBuffer(),
                stateIn != nullptr ? (void*)stateIn->specialBuffer() : nullptr,
                actualLen != nullptr ? (void*)actualLen->specialBuffer() : nullptr,
                (long long)lenHost,
                (void*)output->specialBuffer(), (void*)stateOut->specialBuffer(),
                (void*)*stream, gdrTraceLastStream,
                useChunked ? 1 : 0);
        fflush(stderr);
        gdrTraceLastStream = (void*)*stream;
    }

    bool useMmaChunked = false;
    if constexpr (std::is_same<T, float>::value ||
                  std::is_same<T, bfloat16>::value ||
                  std::is_same<T, float16>::value) {
        if (useChunked && D_k > 0 && D_k <= 128 && (D_k % 16) == 0 && D_v > 0 && (D_v % GDN_DV_BLK) == 0) {
            int ccMajor = 0;
            (void)cudaDeviceGetAttribute(&ccMajor, cudaDevAttrComputeCapabilityMajor, deviceId);
            useMmaChunked = (ccMajor >= 8);
        }
    }

    void* chunkSlab = nullptr;
    size_t stateRegionBytes = 0;
    size_t qkNormRegionBytes = 0;
    size_t ktRegionBytes = 0;
    size_t u0RegionBytes = 0;
    size_t mOrMu0RegionBytes = 0;
    size_t qeffRegionBytes = 0;
    size_t lcgRegionBytes = 0;
    if (useChunked) {
        const LongType nC = (L + GDN_CHUNK - 1) / GDN_CHUNK;
        if (qkNormEps >= 0.0) {
            const LongType H_qk = Q->sizeAt(2);
            qkNormRegionBytes = gdnAlign256(static_cast<size_t>(B * L * H_qk * D_k) * sizeof(T));
        }
        const bool useDualMma = useMmaChunked && std::is_same<T, float>::value &&
            (gdnForceDualTf32() || !sd::Environment::getInstance().cublasTf32Enabled() ||
             CublasHelper::inDeterministicWindow());
        if (useMmaChunked) {
            // Compact MMA slab: Kt + U0 + M(64x64) + lcg (+ optional Q/K norm), zero workingState!
            // In single-TF32 (!useDualMma) mode, both Kt and M are stored in 10-bit FP16 (matching TF32 precision).
            const size_t ktMBytes = useDualMma ? sizeof(float) : sizeof(uint16_t);
            ktRegionBytes     = gdnAlign256(static_cast<size_t>(B * H * nC * GDN_CHUNK * D_k) * ktMBytes);
            u0RegionBytes     = gdnAlign256(static_cast<size_t>(B * H * nC * GDN_CHUNK * D_v) * sizeof(float));
            mOrMu0RegionBytes = gdnAlign256(static_cast<size_t>(B * H * nC * GDN_CHUNK * GDN_CHUNK) * ktMBytes);
            lcgRegionBytes    = gdnAlign256(static_cast<size_t>(B * H * nC * GDN_CHUNK) * sizeof(float));
        } else {
            stateRegionBytes  = gdnAlign256(stateBytes);
            ktRegionBytes     = gdnAlign256(static_cast<size_t>(B * H * nC * GDN_CHUNK * D_k) * sizeof(AccT));
            u0RegionBytes     = gdnAlign256(static_cast<size_t>(B * H * nC * GDN_CHUNK * D_v) * sizeof(AccT));
            mOrMu0RegionBytes = gdnAlign256(static_cast<size_t>(B * H * nC * GDN_CHUNK * D_v) * sizeof(AccT));
            qeffRegionBytes   = gdnAlign256(static_cast<size_t>(B * H * nC * GDN_CHUNK * D_k) * sizeof(AccT));
            lcgRegionBytes    = gdnAlign256(static_cast<size_t>(B * H * nC * GDN_CHUNK) * sizeof(AccT));
        }
        const size_t totalSlabBytes =
            2ULL * stateRegionBytes + 2ULL * qkNormRegionBytes
            + ktRegionBytes + u0RegionBytes + mOrMu0RegionBytes + qeffRegionBytes + lcgRegionBytes;
        chunkSlab = acquireGdnChunkScratch(
            deviceId, *stream, totalSlabBytes, DebugHelper::streamIsBeingCaptured(stream));
    }

    if (useChunked && chunkSlab != nullptr) {
        // Slice all strictly ephemeral chunked intermediates out of the single
        // persistent per-(device, stream) slab (256-byte aligned, zero capture
        // workspace consumption across all layers in a merged CUDA graph).
        char* slabCursor = static_cast<char*>(chunkSlab);
        AccT* workingState = nullptr;
        AccT* workingStateOut = nullptr;
        if (!useMmaChunked) {
            workingState = reinterpret_cast<AccT*>(slabCursor);
            slabCursor += stateRegionBytes;
            workingStateOut = reinterpret_cast<AccT*>(slabCursor);
            slabCursor += stateRegionBytes;
        }

        T* qNormBuf = nullptr;
        T* kNormBuf = nullptr;
        if (qkNormEps >= 0.0) {
            qNormBuf = reinterpret_cast<T*>(slabCursor);
            slabCursor += qkNormRegionBytes;
            kNormBuf = reinterpret_cast<T*>(slabCursor);
            slabCursor += qkNormRegionBytes;
        }

        const T* qChunkPtr = reinterpret_cast<const T*>(Q->specialBuffer());
        const T* kChunkPtr = reinterpret_cast<const T*>(K->specialBuffer());
        LongType qChunkS0 = Q->strideAt(0), qChunkS1 = Q->strideAt(1), qChunkS2 = Q->strideAt(2), qChunkS3 = Q->strideAt(3);
        LongType kChunkS0 = K->strideAt(0), kChunkS1 = K->strideAt(1), kChunkS2 = K->strideAt(2), kChunkS3 = K->strideAt(3);
        if (qkNormEps >= 0.0) {
            const LongType H_qk = Q->sizeAt(2);
            const LongType qkRows = B * L * H_qk;
            const dim3 normDims = getGridStrideLaunchDims("gdn_state_copy", qkRows * 32);
            if (normDims.y < 32 || (normDims.y % 32) != 0) {
                THROW_EXCEPTION("gdn_state_copy: block must be a multiple of 32 for Q/K norm");
            }
            gdnNormalizeQkPairKernel<T><<<normDims.x, normDims.y, normDims.z, *stream>>>(
                qChunkPtr, kChunkPtr, qNormBuf, kNormBuf,
                B, L, H_qk, D_k,
                qChunkS0, qChunkS1, qChunkS2, qChunkS3,
                kChunkS0, kChunkS1, kChunkS2, kChunkS3,
                qkNormEps, qNormScale, kNormScale);
            DebugHelper::checkGlobalErrorCode("gdnNormalizeQkPairKernel failed");
            qChunkPtr = qNormBuf;
            kChunkPtr = kNormBuf;
            qChunkS0 = L * H_qk * D_k;
            qChunkS1 = H_qk * D_k;
            qChunkS2 = D_k;
            qChunkS3 = 1;
            kChunkS0 = qChunkS0;
            kChunkS1 = qChunkS1;
            kChunkS2 = qChunkS2;
            kChunkS3 = 1;
        }

        if constexpr (std::is_same<T, float>::value ||
                      std::is_same<T, bfloat16>::value ||
                      std::is_same<T, float16>::value) {
            if (useMmaChunked) {
                float* d_Kt  = reinterpret_cast<float*>(slabCursor); slabCursor += ktRegionBytes;
                float* d_U0  = reinterpret_cast<float*>(slabCursor); slabCursor += u0RegionBytes;
                float* d_M   = reinterpret_cast<float*>(slabCursor); slabCursor += mOrMu0RegionBytes;
                float* d_lcg = reinterpret_cast<float*>(slabCursor);
                auto invokeMmaChunked = [&](auto dualTag) {
                    constexpr bool kDualMode = decltype(dualTag)::value;
                    launchGatedDeltaRuleChunkedMma<T, kDualMode>(
                        qChunkPtr,
                        kChunkPtr,
                        reinterpret_cast<const T*>(V->specialBuffer()),
                        reinterpret_cast<const T*>(beta->specialBuffer()),
                        reinterpret_cast<const T*>(gate->specialBuffer()),
                        dtBiasDevice, dtBiasS0, ssmADevice, ssmAS0,
                        actualLen != nullptr ? reinterpret_cast<const LongType*>(actualLen->specialBuffer()) : nullptr,
                        stateIn != nullptr ? reinterpret_cast<const T*>(stateIn->specialBuffer()) : nullptr,
                        reinterpret_cast<T*>(stateOut->specialBuffer()),
                        commitFlagDevice,
                        d_Kt, d_U0, d_M, d_lcg,
                        reinterpret_cast<T*>(output->specialBuffer()),
                        B, L, H, D_k, D_v,
                        qkGroup, qChunkS0, qChunkS1, qChunkS2, qChunkS3,
                        kChunkS0, kChunkS1, kChunkS2, kChunkS3,
                        V->strideAt(0), V->strideAt(1), V->strideAt(2), V->strideAt(3),
                        beta->strideAt(0), beta->strideAt(1), beta->strideAt(2),
                        gate->strideAt(0), gate->strideAt(1), gate->strideAt(2),
                        output->strideAt(0), output->strideAt(1), output->strideAt(2), output->strideAt(3),
                        *stream);
                };
                if constexpr (std::is_same<T, float>::value) {
                    const bool useDual = gdnForceDualTf32()
                        || !sd::Environment::getInstance().cublasTf32Enabled()
                        || CublasHelper::inDeterministicWindow();
                    if (useDual) {
                        invokeMmaChunked(std::true_type{});
                    } else {
                        invokeMmaChunked(std::false_type{});
                    }
                } else {
                    invokeMmaChunked(std::false_type{});
                }
            }
        }
        if (!useMmaChunked) {
            AccT* d_Kt   = reinterpret_cast<AccT*>(slabCursor); slabCursor += ktRegionBytes;
            AccT* d_U0   = reinterpret_cast<AccT*>(slabCursor); slabCursor += u0RegionBytes;
            AccT* d_MU0  = reinterpret_cast<AccT*>(slabCursor); slabCursor += mOrMu0RegionBytes;
            AccT* d_Qeff = reinterpret_cast<AccT*>(slabCursor); slabCursor += qeffRegionBytes;
            AccT* d_lcg  = reinterpret_cast<AccT*>(slabCursor);

            // The state seed and the state store share one named geometry over stateElems (validated by the public entry).
            const dim3 stateCopyDims = gdnStateCopyDims(stateElems);
            if (stateIn != nullptr) {
                convertStateKernel<T, AccT><<<stateCopyDims.x, stateCopyDims.y, stateCopyDims.z, *stream>>>(
                    reinterpret_cast<const T*>(stateIn->specialBuffer()), workingState, stateElems);
                DebugHelper::checkGlobalErrorCode("gatedDeltaRule state initialization failed");
            } else {
                auto zeroStatus = sd::memory::CudaMemoryPool::memsetAsync(workingState, 0, stateBytes, *stream);
                if (zeroStatus != cudaSuccess) {
                    std::string msg = std::string("gatedDeltaRule: zeroing the recurrent state failed: ") +
                                      cudaGetErrorString(zeroStatus);
                    THROW_EXCEPTION(msg.c_str());
                }
            }

            launchGatedDeltaRuleChunked<T>(
                qChunkPtr,
                kChunkPtr,
                reinterpret_cast<const T*>(V->specialBuffer()),
                reinterpret_cast<const T*>(beta->specialBuffer()),
                reinterpret_cast<const T*>(gate->specialBuffer()),
                dtBiasDevice, dtBiasS0, ssmADevice, ssmAS0,
                actualLen != nullptr ? reinterpret_cast<const LongType*>(actualLen->specialBuffer()) : nullptr,
                workingState, workingStateOut,
                d_Kt, d_U0, d_MU0, d_Qeff, d_lcg,
                reinterpret_cast<T*>(output->specialBuffer()),
                B, L, H, D_k, D_v,
                qkGroup, qChunkS0, qChunkS1, qChunkS2, qChunkS3,
                kChunkS0, kChunkS1, kChunkS2, kChunkS3,
                V->strideAt(0), V->strideAt(1), V->strideAt(2), V->strideAt(3),
                beta->strideAt(0), beta->strideAt(1), beta->strideAt(2),
                gate->strideAt(0), gate->strideAt(1), gate->strideAt(2),
                output->strideAt(0), output->strideAt(1), output->strideAt(2), output->strideAt(3),
                *stream);

            // storeStateKernel (not a plain convertStateKernel copy): the chunked
            // path's final store must honor the same in-place commit rule as the
            // sequential kernel's gatedDeltaStateTarget (commitFlag set -> write
            // back into stateIn in place; otherwise -> stateOut), or a speculative/
            // non-committing chunked prefill would corrupt the live recurrent state.
            storeStateKernel<AccT, T><<<stateCopyDims.x, stateCopyDims.y, stateCopyDims.z, *stream>>>(
                workingStateOut, stateIn != nullptr ? reinterpret_cast<const T*>(stateIn->specialBuffer()) : nullptr,
                reinterpret_cast<T*>(stateOut->specialBuffer()), commitFlagDevice, stateElems);
        }
    } else {
        launchGatedDeltaRule<T>(
            reinterpret_cast<const T*>(Q->specialBuffer()),
            reinterpret_cast<const T*>(K->specialBuffer()),
            reinterpret_cast<const T*>(V->specialBuffer()),
            reinterpret_cast<const T*>(beta->specialBuffer()),
            reinterpret_cast<const T*>(gate->specialBuffer()),
            dtBiasDevice, dtBiasS0, ssmADevice, ssmAS0,
            actualLen ? reinterpret_cast<const LongType*>(actualLen->specialBuffer()) : nullptr,
            stateIn != nullptr ? reinterpret_cast<const T*>(stateIn->specialBuffer()) : nullptr,
            reinterpret_cast<T*>(stateOut->specialBuffer()),
            commitFlagDevice,
            reinterpret_cast<T*>(output->specialBuffer()),
            prefixOut != nullptr ? reinterpret_cast<T*>(prefixOut->specialBuffer()) : nullptr,
            prefixOut != nullptr ? prefixOut->sizeAt(0) : static_cast<LongType>(0),
            B, L, H, D_k, D_v,
            qkGroup, Q->strideAt(0), Q->strideAt(1), Q->strideAt(2), Q->strideAt(3),
            K->strideAt(0), K->strideAt(1), K->strideAt(2), K->strideAt(3),
            V->strideAt(0), V->strideAt(1), V->strideAt(2), V->strideAt(3),
            beta->strideAt(0), beta->strideAt(1), beta->strideAt(2),
            gate->strideAt(0), gate->strideAt(1), gate->strideAt(2),
            output->strideAt(0), output->strideAt(1), output->strideAt(2), output->strideAt(3),
            qkNormEps, qNormScale, kNormScale,
            *stream);
        // No scratch, no copy-back: launchGatedDeltaRule already performed the
        // complete commit-flag-gated write directly into stateIn/stateOut via
        // gatedDeltaStateTarget (see the manager comment above).
    }
    DebugHelper::checkGlobalErrorCode("gatedDeltaRule state write-back failed");

    // GDR_POSTCHECK: env-gated (ND4J_GDR_POSTCHECK=1) immediate post-call verification.
    // ONE stream-scoped host wait (syncForHostRead) then a finite scan of output + stateOut. This pins down
    // WHEN slot 460 becomes garbage: if the scan right here reports non-finite values,
    // the GDR execution itself produced them (kernel/harness bug despite good inputs);
    // if it reports finite, something AFTER the call overwrote the buffers (post-call
    // clobber by another op / stale baked-address reader). Expensive — diagnostics only.
    static const bool gdrPostCheck = [] {
        const char* e = std::getenv("ND4J_GDR_POSTCHECK");
        return e != nullptr && e[0] == '1';
    }();
    if (gdrPostCheck && L > 1) {
        if (DebugHelper::streamIsBeingCaptured(stream)) {
            fprintf(stderr, "[GDR-POSTCHECK] call=%llu L=%lld SKIP: stream capturing\n",
                    gdrCallId, (long long)L);
        } else {
        // Throws with the stream error as its cause if the GDR execution failed.
        DebugHelper::syncForHostRead(stream, "gatedDeltaRule: GDR_POSTCHECK output scan");
        const auto L_ = static_cast<LongType>(L);
        const auto outElems = output->lengthOf();
        unsigned long long outNan = 0, outInf = 0, stNan = 0, stInf = 0;
        double outMin = 0.0, outMax = 0.0;
        bool first = true;
        for (LongType i = 0; i < outElems; ++i) {
            const double v = static_cast<double>(output->e<AccT>(i));
            if (std::isnan(v)) { outNan++; continue; }
            if (std::isinf(v)) { outInf++; continue; }
            if (first) { outMin = outMax = v; first = false; }
            else { outMin = std::min(outMin, v); outMax = std::max(outMax, v); }
        }
        const LongType stElems = stateOut->lengthOf();
        for (LongType i = 0; i < stElems; ++i) {
            const double v = static_cast<double>(stateOut->e<AccT>(i));
            if (std::isnan(v)) stNan++;
            else if (std::isinf(v)) stInf++;
        }
        fprintf(stderr,
                "[GDR-POSTCHECK] call=%llu L=%lld out=%p(%lld elems) outNan=%llu outInf=%llu "
                "min=%.6g max=%.6g | sOut=%p stNan=%llu stInf=%llu\n",
                gdrCallId, (long long)L_, (void*)output->specialBuffer(), (long long)outElems,
                outNan, outInf, outMin, outMax,
                (void*)stateOut->specialBuffer(), stNan, stInf);
        if (outNan || outInf || stNan || stInf) {
            fprintf(stderr,
                    "[GDR-POSTCHECK] *** NON-FINITE DETECTED AT GDR OUTPUT — GDR produced the garbage itself ***\n");
        }
        }
    }
}

void gatedDeltaRule(LaunchContext* context, NDArray* Q, NDArray* K, NDArray* V,
                     NDArray* beta, NDArray* gate, NDArray* stateIn,
                     NDArray* actualLen, NDArray* output, NDArray* stateOut,
                     NDArray* commitFlag, NDArray* dtBias, NDArray* ssmA,
                     double qkNormEps, double qNormScale, double kNormScale) {
    gatedDeltaRuleWithPrefix(context, Q, K, V, beta, gate, stateIn, actualLen,
                             output, stateOut, nullptr, commitFlag, dtBias, ssmA,
                             qkNormEps, qNormScale, kNormScale);
}

template <typename T>
SD_KERNEL static void scatterStridedStateKernel(
    const T* __restrict__ srcDense,
    T* __restrict__ dstStrided,
    const int32_t* __restrict__ commitFlag,
    bool writeWhenCommitted,
    LongType B, LongType H, LongType D_k, LongType D_v,
    LongType s0, LongType s1, LongType s2, LongType s3) {
    if (commitFlag != nullptr) {
        const bool committed = (*commitFlag != 0);
        if (committed != writeWhenCommitted) return;
    }
    const LongType total = B * H * D_k * D_v;
    const LongType hd = H * D_k * D_v;
    const LongType dkdv = D_k * D_v;
    const LongType idx0 = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
    for (LongType i = idx0; i < total; i += stride) {
        const LongType b = i / hd;
        const LongType rem0 = i - b * hd;
        const LongType h = rem0 / dkdv;
        const LongType rem1 = rem0 - h * dkdv;
        const LongType dk = rem1 / D_v;
        const LongType dv = rem1 - dk * D_v;
        dstStrided[b * s0 + h * s1 + dk * s2 + dv * s3] = srcDense[i];
    }
}

template <typename T>
static void scatterStridedState(LaunchContext* context, NDArray* srcDense, NDArray* dstStrided,
                                NDArray* commitFlag, bool writeWhenCommitted) {
    auto* stream = context->getCudaStream();
    const dim3 dims = gdnStateCopyDims(srcDense->lengthOf());
    const int32_t* commitFlagDevice = commitFlag != nullptr
        ? reinterpret_cast<const int32_t*>(commitFlag->specialBuffer()) : nullptr;
    if (commitFlag != nullptr) {
        // Upload dstStrided first if host-actual so untouched elements remain valid when the flag skips the write.
        NDArray::prepareSpecialUse({dstStrided}, {dstStrided, srcDense, commitFlag});
    } else {
        NDArray::prepareSpecialUse({dstStrided}, {srcDense});
    }
    scatterStridedStateKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(
        reinterpret_cast<const T*>(srcDense->specialBuffer()),
        reinterpret_cast<T*>(dstStrided->specialBuffer()),
        commitFlagDevice, writeWhenCommitted,
        dstStrided->sizeAt(0), dstStrided->sizeAt(1), dstStrided->sizeAt(2), dstStrided->sizeAt(3),
        dstStrided->strideAt(0), dstStrided->strideAt(1), dstStrided->strideAt(2), dstStrided->strideAt(3));
    DebugHelper::checkGlobalErrorCode("gatedDeltaRule strided state write-back failed");
    if (commitFlag != nullptr) {
        NDArray::registerSpecialUse({dstStrided}, {dstStrided, srcDense, commitFlag});
    } else {
        NDArray::registerSpecialUse({dstStrided}, {srcDense});
    }
}

void gatedDeltaRuleWithPrefix(LaunchContext* context, NDArray* Q, NDArray* K, NDArray* V,
                              NDArray* beta, NDArray* gate, NDArray* stateIn,
                              NDArray* actualLen, NDArray* output, NDArray* stateOut,
                              NDArray* prefixOut, NDArray* commitFlag,
                              NDArray* dtBias, NDArray* ssmA,
                              double qkNormEps, double qNormScale, double kNormScale) {
    if (Q->sizeAt(3) > GDR_CUDA_MAX_HEAD_DIM) {
        THROW_EXCEPTION("gatedDeltaRule: key head dimension exceeds supported CUDA maximum");
    }
    // Prefix capture rides the sequential path; actualLen already forces it.
    if (prefixOut != nullptr && actualLen == nullptr) {
        THROW_EXCEPTION("gatedDeltaRuleWithPrefix: prefix capture requires an actualLen input");
    }
    // Range-overlap predicate over byte intervals.
    auto rangesOverlap = [](const void* aStart, size_t aBytes,
                            const void* bStart, size_t bBytes) {
        const auto a = reinterpret_cast<std::uintptr_t>(aStart);
        const auto b = reinterpret_cast<std::uintptr_t>(bStart);
        return a < b + bBytes && b < a + aBytes;
    };
    const size_t stateBytes = static_cast<size_t>(stateOut->lengthOf()) * stateOut->sizeOfT();
    const size_t outputBytes = static_cast<size_t>(output->lengthOf()) * output->sizeOfT();
    if (prefixOut != nullptr) {
        // Companion storage contract (range-aware): the prefix snapshot must not
        // overlap the committed state, the committed stateIn, or the activations.
        const size_t prefixBytes = static_cast<size_t>(prefixOut->lengthOf()) * prefixOut->sizeOfT();
        const bool aliasesStateIn = stateIn != nullptr
            && rangesOverlap(stateIn->specialBuffer(), stateBytes,
                             prefixOut->specialBuffer(), prefixBytes);
        const bool aliasesStateOut = rangesOverlap(stateOut->specialBuffer(), stateBytes,
                             prefixOut->specialBuffer(), prefixBytes);
        const bool aliasesOutput = rangesOverlap(output->specialBuffer(), outputBytes,
                             prefixOut->specialBuffer(), prefixBytes);
        if (aliasesStateIn || aliasesStateOut || aliasesOutput) {
            THROW_EXCEPTION("gatedDeltaRuleWithPrefix: prefixOut must not overlap stateIn, stateOut, or output");
        }
    }
    // stateIn / stateOut, with or without a prefix output (array/ArrayByteOverlap.h, ADR-0141): the SAME view is
    // equal-buffer reuse (the direct-state fast path relies on it); DISJOINT views (including interleaved columns of
    // one buffer) are staged through dense row-major temporaries below; any partial overlap has no defined result.
    const ArrayByteOverlap stateOverlap =
        stateIn != nullptr ? classifyArrayByteOverlap(stateIn, stateOut) : ArrayByteOverlap::DISJOINT;
    if (stateIn != nullptr && stateOverlap == ArrayByteOverlap::MAY_OVERLAP) {
        THROW_EXCEPTION("gatedDeltaRule: stateIn partially overlaps stateOut");
    }

    // Named geometry is validated before the bracket opens; the launchers re-derive the identical dims.
    (void)gatedDeltaNamedBlockDims("gated_delta_rule_sequence",
                                   Q->sizeAt(0) * V->sizeAt(2) * ((V->sizeAt(3) + 31) / 32), 32, 1024, 32);
    (void)gatedDeltaNamedBlockDims("gdn_chunk", (Q->sizeAt(1) + GDN_CHUNK - 1) / GDN_CHUNK, 256, 256, 256);
    (void)gatedDeltaNamedBlockDims("gdn_chunk", (V->sizeAt(3) + GDN_DV_BLK - 1) / GDN_DV_BLK, 256, 256, 256);
    (void)gdnStateCopyDims(stateOut->lengthOf());
    if (qkNormEps >= 0.0) {
        const dim3 normDims = getGridStrideLaunchDims("gdn_state_copy", Q->sizeAt(0) * Q->sizeAt(1) * Q->sizeAt(2) * 32);
        if (normDims.y < 32 || (normDims.y % 32) != 0) {
            THROW_EXCEPTION("gdn_state_copy: block must be a multiple of 32 for Q/K norm");
        }
    }
    // The split-kernel block cap (registry key "gated_delta_rule_split") is validated before the bracket below opens;
    // launchGatedDeltaRule re-derives it.
    (void)gdrSplitBlockCap();

    // The CUDA kernels address recurrent state as dense row-major [B, H, D_k, D_v]. Stage strided
    // (non-dense) stateIn / stateOut views into dense row-major temporaries and scatter results back
    // through each view's own strides, honoring commitFlag on device without host synchronization.
    const bool stateInNeedsStage = stateIn != nullptr && !shape::isDenseRowMajor(stateIn->shapeInfo());
    const bool stateOutNeedsStage = !shape::isDenseRowMajor(stateOut->shapeInfo());
    const bool sameStridedView =
        stateInNeedsStage && stateOutNeedsStage && stateOverlap == ArrayByteOverlap::IN_PLACE;

    NDArray* stateInDense = nullptr;
    NDArray* stateOutDense = nullptr;
    std::vector<LongType> stateShape = {stateOut->sizeAt(0), stateOut->sizeAt(1), stateOut->sizeAt(2), stateOut->sizeAt(3)};
    if (stateInNeedsStage) {
        stateInDense = new NDArray('c', stateShape, stateIn->dataType(), context);
        stateInDense->assign(stateIn);
    }
    if (stateOutNeedsStage) {
        if (sameStridedView) {
            stateOutDense = stateInDense;
        } else {
            stateOutDense = new NDArray('c', stateShape, stateOut->dataType(), context);
        }
    }

    NDArray* effectiveStateIn = stateInDense != nullptr ? stateInDense : stateIn;
    NDArray* effectiveStateOut = stateOutDense != nullptr ? stateOutDense : stateOut;

    NDArray::prepareSpecialUse({output, effectiveStateOut}, {Q, K, V, beta, gate, actualLen, dtBias, ssmA});
    // stateIn is READ (the initial state; convertStateKernel in the chunked path) and, with a commit flag, ALSO written in
    // place (the flag's value decides at run time): it is in both lists. A write-only listing never uploads a host-written state.
    if (effectiveStateIn != nullptr && commitFlag != nullptr) NDArray::prepareSpecialUse({effectiveStateIn}, {effectiveStateIn, commitFlag});
    else if (effectiveStateIn != nullptr) NDArray::prepareSpecialUse({}, {effectiveStateIn});
    if (prefixOut != nullptr) NDArray::prepareSpecialUse({prefixOut}, {});

    BUILD_SINGLE_SELECTOR(
        Q->dataType(), gatedDeltaRuleFromArrays,
        (context, Q, K, V, beta, gate, effectiveStateIn, actualLen, output, effectiveStateOut, prefixOut, commitFlag, dtBias, ssmA, qkNormEps, qNormScale, kNormScale),
        SD_FLOAT_TYPES);

    NDArray::registerSpecialUse({output, effectiveStateOut}, {Q, K, V, beta, gate, actualLen, dtBias, ssmA});
    if (effectiveStateIn != nullptr && commitFlag != nullptr) NDArray::registerSpecialUse({effectiveStateIn}, {effectiveStateIn, commitFlag});
    else if (effectiveStateIn != nullptr) NDArray::registerSpecialUse({}, {effectiveStateIn});
    if (prefixOut != nullptr) NDArray::registerSpecialUse({prefixOut}, {});

    if (sameStridedView) {
        BUILD_SINGLE_SELECTOR(stateOut->dataType(), scatterStridedState,
                              (context, stateInDense, stateOut, nullptr, false), SD_FLOAT_TYPES);
    } else {
        if (stateOutDense != nullptr) {
            BUILD_SINGLE_SELECTOR(stateOut->dataType(), scatterStridedState,
                                  (context, stateOutDense, stateOut, commitFlag, false), SD_FLOAT_TYPES);
        }
        if (stateInDense != nullptr && commitFlag != nullptr) {
            BUILD_SINGLE_SELECTOR(stateIn->dataType(), scatterStridedState,
                                  (context, stateInDense, stateIn, commitFlag, true), SD_FLOAT_TYPES);
        }
    }

    if (stateOutDense != nullptr && stateOutDense != stateInDense) {
        MmulHelper::deleteTemporary(stateOutDense);
    }
    if (stateInDense != nullptr) {
        MmulHelper::deleteTemporary(stateInDense);
    }
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
