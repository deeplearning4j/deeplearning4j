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
// CUDA implementation of ggml_qmatmul — fused dequant-dot kernels.
//
// Grid: (N_blocks, M_blocks)  where N_blocks = ceil(N / WARP_PER_BLOCK) and
//       M_blocks  = M  (one block per output row m).
//
// GEMV / decode path (small M):
//   Each warp handles one output element (m, n).
//   Threads 0..31 each load their slice of the K-dimension packed block,
//   dequantize on-register, multiply with the activation, and warp-reduce.
//
// For larger M the kernel loops over M rows, reusing the loaded weight block.
// This is a correctness-first implementation; the GEMV (M=1) path is the
// performance target.
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_ggml_qmatmul)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#include <ops/declarable/helpers/ggml_qmatmul.h>
#include <graph/gpu/CapturedDeviceScratch.h>
#include <ops/declarable/helpers/ggml_dequantize.h>
#include <ops/declarable/helpers/activation_mul.h>
#include <math/KernelMathConstants.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <graph/kernelspec/GgmlBlockDecodeTemplates.h>
#include <array/NDArray.h>
#include <helpers/BlasDelegation.h>
#include <helpers/DebugHelper.h>
#include <helpers/MmulHelper.h>
#include <helpers/cublasHelper.h>
#include <execution/ZludaRuntime.h>
#include <execution/cuda/LaunchDims.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <system/Environment.h>
#include <system/env_functions.h>
#include <types/bfloat16.h>
#include <types/float16.h>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>

#include <climits>
#include <cstdlib>
#include <list>
#include <mutex>
#include <unordered_map>
#include <vector>

// Defined (global scope) in NativeDynamicShapePlan_batchgemm.cu — true when DSP's
// CublasGapStreamGuard already configured the cuBLAS handle stream + workspace.
extern SD_TLS_EXPORT thread_local bool tl_cublasGapStreamReady;

namespace sd {
namespace ops {
namespace helpers {

// ─── Q8_0 fused dequant+dot kernel ───────────────────────────────────────────
// Grid: (ceil(N/WARPS_PER_BLOCK), min(M, maxGridDimY))   Block: (32 * WARPS_PER_BLOCK)
// Each warp computes the (m,n) output elements of its column n, striding over the rows m by gridDim.y (a legal M
// exceeds the grid-y limit).
// numBlocks = K / 32

#define WARPS_PER_BLOCK_QMM 4

// Vectorized 4-element activation load helper for K-aligned (K % 256 == 0) Q4_K/Q6_K inner loops.
// Uses single 128-bit float4 / 64-bit uint2 __ldg loads when the row pointer is 16-byte aligned,
// falling back to 4 scalar loads for unaligned pointers or double precision.
template <typename ActT, typename AccT>
SD_DEVICE SD_INLINE void qmmLoad4(const ActT* __restrict__ ptr, bool aligned16,
                                  AccT& a0, AccT& a1, AccT& a2, AccT& a3) {
    if constexpr (std::is_same<ActT, float>::value) {
        if (aligned16) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(ptr));
            a0 = static_cast<AccT>(v.x);
            a1 = static_cast<AccT>(v.y);
            a2 = static_cast<AccT>(v.z);
            a3 = static_cast<AccT>(v.w);
            return;
        }
    } else if constexpr (std::is_same<ActT, float16>::value) {
        if (aligned16) {
            const uint2 v = __ldg(reinterpret_cast<const uint2*>(ptr));
            const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
            const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
            a0 = static_cast<AccT>(f01.x);
            a1 = static_cast<AccT>(f01.y);
            a2 = static_cast<AccT>(f23.x);
            a3 = static_cast<AccT>(f23.y);
            return;
        }
    } else if constexpr (std::is_same<ActT, bfloat16>::value) {
        if (aligned16) {
            const uint2 v = __ldg(reinterpret_cast<const uint2*>(ptr));
            a0 = static_cast<AccT>(__uint_as_float((v.x & 0xFFFFu) << 16));
            a1 = static_cast<AccT>(__uint_as_float(v.x & 0xFFFF0000u));
            a2 = static_cast<AccT>(__uint_as_float((v.y & 0xFFFFu) << 16));
            a3 = static_cast<AccT>(__uint_as_float(v.y & 0xFFFF0000u));
            return;
        }
    }
    a0 = static_cast<AccT>(ptr[0]);
    a1 = static_cast<AccT>(ptr[1]);
    a2 = static_cast<AccT>(ptr[2]);
    a3 = static_cast<AccT>(ptr[3]);
}

// Decode Q4_K block header from a preloaded 128-bit uint4 (branchless across pairIdx < 2 vs >= 2).
template <typename AccT>
SD_DEVICE SD_INLINE void qmmDecodeQ4KHeaderUint4(uint4 hdr, int pairIdx, int s0,
                                                 AccT& dSc0, AccT& dMin0,
                                                 AccT& dSc1, AccT& dMin1) {
    const float2 ddmin = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
    const AccT d    = static_cast<AccT>(ddmin.x);
    const AccT dmin = static_cast<AccT>(ddmin.y);
    const int sh0 = (s0 & 3) * 8;
    const int sh1 = sh0 + 8;
    const uint32_t b4_0 = (hdr.y >> sh0) & 0xFFu;
    const uint32_t b4_1 = (hdr.y >> sh1) & 0xFFu;
    const uint32_t b8_0 = (hdr.z >> sh0) & 0xFFu;
    const uint32_t b8_1 = (hdr.z >> sh1) & 0xFFu;
    const uint32_t p0 = (hdr.w >> sh0) & 0xFFu;
    const uint32_t p1 = (hdr.w >> sh1) & 0xFFu;
    const bool hiPair = (pairIdx >= 2);
    const int sc0 = static_cast<int>(hiPair ? ((p0 & 15u) | ((b4_0 >> 6) << 4)) : (b4_0 & 63u));
    const int m0  = static_cast<int>(hiPair ? ((p0 >> 4)  | ((b8_0 >> 6) << 4)) : (b8_0 & 63u));
    const int sc1 = static_cast<int>(hiPair ? ((p1 & 15u) | ((b4_1 >> 6) << 4)) : (b4_1 & 63u));
    const int m1  = static_cast<int>(hiPair ? ((p1 >> 4)  | ((b8_1 >> 6) << 4)) : (b8_1 & 63u));
    dSc0  = d    * static_cast<AccT>(sc0);
    dMin0 = dmin * static_cast<AccT>(m0);
    dSc1  = d    * static_cast<AccT>(sc1);
    dMin1 = dmin * static_cast<AccT>(m1);
}

// Decode Q4_K block header (d, dmin, and this lane's pair sc0/m0/sc1/m1) plus this lane's
// 4 packed nibble bytes using a single 128-bit uint4 + 32-bit uint32 __ldg load when aligned.
template <typename AccT>
SD_DEVICE SD_INLINE void qmmLoadQ4KHeaderAndQs(const uint8_t* __restrict__ block,
                                               bool aligned16,
                                               int pairIdx, int s0, int s1, int qsOff,
                                               AccT& dSc0, AccT& dMin0,
                                               AccT& dSc1, AccT& dMin1,
                                               uint32_t& q4) {
    if (aligned16) {
        const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(block));
        q4 = __ldg(reinterpret_cast<const uint32_t*>(block + qsOff));
        qmmDecodeQ4KHeaderUint4<AccT>(hdr, pairIdx, s0, dSc0, dMin0, dSc1, dMin1);
        return;
    }
    kernelspec::ggml::ScalarAccess access{block};
    const AccT d    = static_cast<AccT>(static_cast<float>(access.half(0)));
    const AccT dmin = static_cast<AccT>(static_cast<float>(access.half(2)));
    int sc0, m0, sc1, m1;
    if (pairIdx < 2) {
        sc0 = static_cast<int>(block[4 + s0] & 63);
        m0  = static_cast<int>(block[8 + s0] & 63);
        sc1 = static_cast<int>(block[4 + s1] & 63);
        m1  = static_cast<int>(block[8 + s1] & 63);
    } else {
        const int r0 = s0 & 3;
        const int r1 = s1 & 3;
        const uint8_t p0 = block[12 + r0];
        const uint8_t p1 = block[12 + r1];
        sc0 = static_cast<int>((p0 & 15) | ((block[4 + r0] >> 6) << 4));
        m0  = static_cast<int>((p0 >> 4) | ((block[8 + r0] >> 6) << 4));
        sc1 = static_cast<int>((p1 & 15) | ((block[4 + r1] >> 6) << 4));
        m1  = static_cast<int>((p1 >> 4) | ((block[8 + r1] >> 6) << 4));
    }
    q4 = 0;
    memcpy(&q4, block + qsOff, sizeof(uint32_t));
    dSc0  = d    * static_cast<AccT>(sc0);
    dMin0 = dmin * static_cast<AccT>(m0);
    dSc1  = d    * static_cast<AccT>(sc1);
    dMin1 = dmin * static_cast<AccT>(m1);
}

template <typename ActT, typename OutT, bool ExactSerialOrder>
SD_KERNEL static void ggmlQMatMulQ8_0Kernel(
    const ActT*    __restrict__ act,        // [M, K]
    const uint8_t* __restrict__ wBytes,     // [N * numBlocks * 34]
    OutT*          __restrict__ out,        // [M, N]
    long long M,
    long long N,
    long long K,
    long long numBlocks)                    // K / 32
{
    using AccT = kernelspec::DoubleOrFloat32AccT<ActT, OutT>;

    // warpId within block → which n we handle
    int warpId   = threadIdx.x / 32;
    int laneId   = threadIdx.x % 32;
    long long n  = (long long)blockIdx.x * WARPS_PER_BLOCK_QMM + warpId;
    if (n >= N) return;

    const uint8_t* wRow = wBytes + n * numBlocks * 34;

    for (long long m = (long long)blockIdx.y; m < M; m += gridDim.y) {
        const ActT* aRow = act + m * K;

        AccT acc = 0;

        for (long long b = 0; b < numBlocks; ++b) {
            const uint8_t* block = wRow + b * 34;
            kernelspec::ggml::ScalarAccess access{block};
            const AccT weight =
                static_cast<AccT>(static_cast<float>(kernelspec::ggml::decode(access, GGML_QUANT_Q8_0, laneId)));
            long long kIdx = b * 32 + laneId;
            const AccT av = (kIdx < K) ? static_cast<AccT>(aRow[kIdx]) : static_cast<AccT>(0);
            const AccT prod = av * weight;
            if constexpr (ExactSerialOrder) {
                // Accumulate the 32 decoded products in exact ascending K order (matching CPU / ReferenceLane).
                for (int l = 0; l < 32; ++l) {
                    const AccT laneProd = __shfl_sync(0xffffffffu, prod, l);
                    if (laneId == 0) acc += laneProd;
                }
            } else {
                acc += prod;
            }
        }

        if constexpr (!ExactSerialOrder) {
            acc = sd::device::warpReduceSum<AccT>(acc);
        }

        if (laneId == 0) {
            long long outIdx = m * N + n;
            out[outIdx] = static_cast<OutT>(acc);
        }
    }
}

// Fast multi-row warp-per-row Q8_0 decode kernel (!ExactSerialOrder):
// Fast multi-row warp-per-row Q8_0 decode kernel (!ExactSerialOrder):
// Matches GgmlBlockDecodeTemplates.h format 4 bit-for-bit:
//   32 elements / 34-byte block: d (fp16 at 0..1), qs[32] (int8 at 2..33).
// Streams packed weights ONCE per BM activation rows (2x-4x VRAM bandwidth reduction for
// continuous batching M=2..15). For BM=1 aligned decode, 4 groups of 8 lanes process
// Round 148: Strictly-in-bounds warp-cooperative 128-bit LDG.128 staging into per-warp SMEM.
// Stages nBytes <= 272 contiguous weight bytes in 1 warp-wave of coalesced LDG.128 + head/tail
// bytes (zero OOB reads), replacing per-lane unaligned LDG.8/16/32 across Q8_0/Q4_K/Q5_K/Q6_K.
SD_DEVICE SD_INLINE const uint8_t* qmmStageRawBytes(
    uint4* __restrict__ sU4, const uint8_t* __restrict__ srcBytes, int nBytes, int lane) {
    uint8_t* sBytes = reinterpret_cast<uint8_t*>(sU4);
    const uintptr_t sAddr = reinterpret_cast<uintptr_t>(srcBytes);
    const uintptr_t first16 = (sAddr + 15u) & ~static_cast<uintptr_t>(15u);
    const int head = (first16 <= sAddr + static_cast<uintptr_t>(nBytes))
        ? static_cast<int>(first16 - sAddr) : nBytes;
    const int nVec16 = (nBytes - head) >> 4;
    const int tailOff = head + (nVec16 << 4);
    const int tailLen = nBytes - tailOff;
    if (lane < nVec16) {
        sU4[1 + lane] = __ldg(reinterpret_cast<const uint4*>(first16) + lane);
    }
    if (lane < head) {
        sBytes[(16 - head) + lane] = __ldg(srcBytes + lane);
    }
    if (lane < tailLen) {
        sBytes[16 + (nVec16 << 4) + lane] = __ldg(srcBytes + tailOff + lane);
    }
    __syncwarp();
    return sBytes + (16 - head);
}

SD_DEVICE SD_INLINE float qmmReadSmemHalf(const uint8_t* p) {
    uint16_t bits;
    if ((reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
        bits = *reinterpret_cast<const uint16_t*>(p);
    } else {
        bits = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    }
    __half h;
    memcpy(&h, &bits, sizeof(uint16_t));
    return __half2float(h);
}

SD_DEVICE SD_INLINE uint32_t qmmReadSmemU32(const uint8_t* p) {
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

// Round 148 + Round 155A + Round 156A + Round 186: Warp-cooperative 128-bit LDG.128 SMEM-staged
// Q8_0 decode (8 blocks = 272 B staged in <=17 coalesced LDG.128/warp), extended to BM=2..8 with
// CTA-shared SMEM BF16/FP16 activation staging (4x less L1/L2 activation traffic), register-prefetched
// 16B-aligned uint4 weight double-buffering (overlapping DRAM weight fetch with all BM*4 FMAs),
// branch-free half/u32 SMEM decode, and 6 CTAs/SM occupancy (24 warps/SM on sm_89/sm_121).
template <typename ActT, typename OutT, int BM>
SD_KERNEL __launch_bounds__(WARPS_PER_BLOCK_QMM * 32, BM <= 1 ? 8 : 6) static void ggmlQMatMulQ8_0WarpKernel(
    const ActT*    __restrict__ act,        // [M, K]
    const uint8_t* __restrict__ wBytes,     // [N * numBlocks * 34]
    OutT*          __restrict__ out,        // [M, N]
    long long M,
    long long N,
    long long K,
    long long numBlocks)                    // K / 32
{
    using AccT = kernelspec::DoubleOrFloat32AccT<ActT, OutT>;

    const int warpId = static_cast<int>(threadIdx.x) >> 5;
    const int laneId = static_cast<int>(threadIdx.x) & 31;
    const long long n = static_cast<long long>(blockIdx.x) * WARPS_PER_BLOCK_QMM + warpId;

    if constexpr (BM == 1) {
        if (n >= N) return;
        const uint8_t* wRow = wBytes + n * numBlocks * 34;
        __shared__ __align__(16) uint4 sQ8WarpBuf[WARPS_PER_BLOCK_QMM][19];
        const bool alignedAct = ((reinterpret_cast<uintptr_t>(act) & 15u) == 0);
        if (M == 1 && alignedAct && numBlocks >= 4) {
            const int blkInGrp = laneId >> 3;  // 0..3
            const int sub      = laneId & 7;   // 0..7
            const int qsOff    = 2 + sub * 4;
            const int elemOff  = blkInGrp * 32 + sub * 4;

            auto accum4Smem = [&](const uint8_t* sRaw4, long long bBase, AccT& targetAcc) {
                const uint8_t* blk = sRaw4 + blkInGrp * 34;
                const AccT d = static_cast<AccT>(qmmReadSmemHalf(blk));
                const uint32_t q4 = qmmReadSmemU32(blk + qsOff);
                AccT a0, a1, a2, a3;
                qmmLoad4<ActT, AccT>(act + bBase * 32 + elemOff, true, a0, a1, a2, a3);
                const AccT dot = a0 * static_cast<AccT>(static_cast<int>(static_cast<int8_t>(q4 & 0xFFu)))
                               + a1 * static_cast<AccT>(static_cast<int>(static_cast<int8_t>((q4 >> 8) & 0xFFu)))
                               + a2 * static_cast<AccT>(static_cast<int>(static_cast<int8_t>((q4 >> 16) & 0xFFu)))
                               + a3 * static_cast<AccT>(static_cast<int>(static_cast<int8_t>(q4 >> 24)));
                targetAcc += d * dot;
            };

            AccT acc0 = static_cast<AccT>(0);
            AccT acc1 = static_cast<AccT>(0);
            long long b = 0;
            for (; b + 7 < numBlocks; b += 8) {
                const uint8_t* sRaw = qmmStageRawBytes(sQ8WarpBuf[warpId], wRow + b * 34, 272, laneId);
                accum4Smem(sRaw,       b,     acc0);
                accum4Smem(sRaw + 136, b + 4, acc1);
                __syncwarp();
            }
            if (b + 3 < numBlocks) {
                const uint8_t* sRaw = qmmStageRawBytes(sQ8WarpBuf[warpId], wRow + b * 34, 136, laneId);
                accum4Smem(sRaw, b, acc0);
                __syncwarp();
                b += 4;
            }
            for (; b < numBlocks; ++b) {
                const uint8_t* blk = wRow + b * 34;
                kernelspec::ggml::ScalarAccess access{blk};
                const AccT d = static_cast<AccT>(static_cast<float>(access.half(0)));
                const AccT w = d * static_cast<AccT>(static_cast<int>(static_cast<int8_t>(blk[2 + laneId])));
                acc0 += static_cast<AccT>(act[b * 32 + laneId]) * w;
            }
            const AccT sum = sd::device::warpReduceSum<AccT>(acc0 + acc1);
            if (laneId == 0) {
                out[n] = static_cast<OutT>(sum);
            }
            return;
        }
    } else {
        // Round 186 fast path: BF16/FP16 activations with 16-byte aligned act rows & 8-block-aligned
        // Q8_0 rows (K % 256 == 0, e.g. Qwen4/LLM lm_head K=2048..8192). All 4 warps share ONE 4 KB
        // SMEM activation tile (loaded in 2 coalesced LDG.128 per thread) while overlapping the next
        // 272 B (17 uint4) Q8_0 weight fetch in registers with current-chunk FMAs.
        constexpr bool kFastHalfAct =
            (std::is_same<ActT, bfloat16>::value || std::is_same<ActT, float16>::value) &&
            std::is_same<AccT, float>::value;
        const bool rowsAligned = ((reinterpret_cast<uintptr_t>(act) & 15u) == 0u) &&
                                 (((K * static_cast<long long>(sizeof(ActT))) & 15LL) == 0LL);
        const bool wAligned16 = ((reinterpret_cast<uintptr_t>(wBytes) & 15u) == 0u) &&
                                ((numBlocks & 7LL) == 0LL) && (numBlocks >= 8);
        if constexpr (kFastHalfAct) {
            if (rowsAligned && wAligned16) {
                // 4 KB (for BM=8) activation tile + 1,088 B weight tile = 5.1 KB SMEM -> 6 CTAs/SM!
                __shared__ __align__(16) uint2 sActU2[BM][64];
                __shared__ __align__(16) uint4 sQ8Fast[WARPS_PER_BLOCK_QMM][17];

                const int tid = static_cast<int>(threadIdx.x);
                const int blkInGrp = laneId >> 3;  // 0..3
                const int sub      = laneId & 7;   // 0..7
                const int qsOff    = 2 + sub * 4;
                const int grpU2    = blkInGrp * 8 + sub;  // 0..31 within 128 elems
                const bool oddBlk  = (blkInGrp & 1) != 0;
                const bool validN  = (n < N);
                const uint4* wRowU4 = validN ? reinterpret_cast<const uint4*>(wBytes + n * numBlocks * 34) : nullptr;
                const long long kU4Stride = K >> 3;  // 8 half/bf16 elems per uint4

                for (long long mBase = static_cast<long long>(blockIdx.y) * BM;
                     mBase < M;
                     mBase += static_cast<long long>(gridDim.y) * BM) {
                    const bool fullTile = (mBase + BM <= M);
                    const uint4* actU4Base = reinterpret_cast<const uint4*>(act + mBase * K);
                    AccT acc0[BM];
                    AccT acc1[BM];
#pragma unroll
                    for (int mi = 0; mi < BM; ++mi) {
                        acc0[mi] = static_cast<AccT>(0);
                        acc1[mi] = static_cast<AccT>(0);
                    }

                    // Prologue: kick off first 272 B (17 uint4) Q8_0 weight fetch before loop
                    uint4 nextW;
                    if (validN && laneId < 17) {
                        nextW = __ldg(wRowU4 + laneId);
                    }

                    auto accum4FromSmem = [&](const uint8_t* sRaw4, int u2Base, AccT (&targetAcc)[BM]) {
                        const uint8_t* blk = sRaw4 + blkInGrp * 34;
                        // 34 is even and sRaw4 is 16B-aligned -> blk is always 2B-aligned
                        __half dh;
                        memcpy(&dh, blk, sizeof(uint16_t));
                        const AccT d = static_cast<AccT>(__half2float(dh));
                        const uint8_t* qp = blk + qsOff;
                        uint32_t q4;
                        if (oddBlk) {
                            q4 = *reinterpret_cast<const uint32_t*>(qp);
                        } else {
                            const uint16_t lo = *reinterpret_cast<const uint16_t*>(qp);
                            const uint16_t hi = *reinterpret_cast<const uint16_t*>(qp + 2);
                            q4 = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                        }
                        const AccT q0 = static_cast<AccT>(static_cast<int>(static_cast<int8_t>(q4 & 0xFFu)));
                        const AccT q1 = static_cast<AccT>(static_cast<int>(static_cast<int8_t>((q4 >> 8) & 0xFFu)));
                        const AccT q2 = static_cast<AccT>(static_cast<int>(static_cast<int8_t>((q4 >> 16) & 0xFFu)));
                        const AccT q3 = static_cast<AccT>(static_cast<int>(static_cast<int8_t>(q4 >> 24)));
                        const int u2Idx = u2Base + grpU2;
#pragma unroll
                        for (int mi = 0; mi < BM; ++mi) {
                            const uint2 v = sActU2[mi][u2Idx];
                            AccT a0, a1, a2, a3;
                            if constexpr (std::is_same<ActT, bfloat16>::value) {
                                a0 = static_cast<AccT>(__uint_as_float((v.x & 0xFFFFu) << 16));
                                a1 = static_cast<AccT>(__uint_as_float(v.x & 0xFFFF0000u));
                                a2 = static_cast<AccT>(__uint_as_float((v.y & 0xFFFFu) << 16));
                                a3 = static_cast<AccT>(__uint_as_float(v.y & 0xFFFF0000u));
                            } else {
                                const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
                                const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
                                a0 = static_cast<AccT>(f01.x);
                                a1 = static_cast<AccT>(f01.y);
                                a2 = static_cast<AccT>(f23.x);
                                a3 = static_cast<AccT>(f23.y);
                            }
                            const AccT dot = a0 * q0 + a1 * q1 + a2 * q2 + a3 * q3;
                            targetAcc[mi] += d * dot;
                        }
                    };

                    constexpr int kActU4Total = BM * 32;  // 256 elems = 32 uint4 per row
                    uint4* sActU4Flat = reinterpret_cast<uint4*>(sActU2);
                    for (long long b = 0; b < numBlocks; b += 8) {
                        const long long kU4Off = b << 2;  // b * 32 / 8
                        // All 128 threads cooperatively stage BM x 256 activation elems into SMEM (<= 2 LDG.128/thread)
                        for (int idx = tid; idx < kActU4Total; idx += WARPS_PER_BLOCK_QMM * 32) {
                            const int mi = idx >> 5;
                            const int colU4 = idx & 31;
                            if (fullTile || mBase + mi < M) {
                                sActU4Flat[idx] = __ldg(actU4Base + static_cast<long long>(mi) * kU4Stride + kU4Off + colU4);
                            } else {
                                sActU4Flat[idx] = make_uint4(0u, 0u, 0u, 0u);
                            }
                        }
                        if (validN && laneId < 17) {
                            sQ8Fast[warpId][laneId] = nextW;
                        }
                        __syncthreads();

                        // Prefetch NEXT 272 B weight chunk in flight while computing current 8 blocks!
                        if (validN && (b + 8 < numBlocks) && laneId < 17) {
                            nextW = __ldg(wRowU4 + ((b + 8) >> 3) * 17LL + laneId);
                        }

                        if (validN) {
                            const uint8_t* sRaw = reinterpret_cast<const uint8_t*>(sQ8Fast[warpId]);
                            accum4FromSmem(sRaw,       0,  acc0);
                            accum4FromSmem(sRaw + 136, 32, acc1);
                        }
                        __syncthreads();
                    }

                    if (validN) {
#pragma unroll
                        for (int mi = 0; mi < BM; ++mi) {
                            if (fullTile || mBase + mi < M) {
                                const AccT sum = sd::device::warpReduceSum<AccT>(acc0[mi] + acc1[mi]);
                                if (laneId == 0) {
                                    out[(mBase + mi) * N + n] = static_cast<OutT>(sum);
                                }
                            }
                        }
                    }
                }
                return;
            }
        }

        if (n >= N) return;
        const uint8_t* wRow = wBytes + n * numBlocks * 34;
        __shared__ __align__(16) uint4 sQ8WarpBuf[WARPS_PER_BLOCK_QMM][19];
        if (numBlocks >= 4) {
            const int blkInGrp = laneId >> 3;  // 0..3
            const int sub      = laneId & 7;   // 0..7
            const int qsOff    = 2 + sub * 4;
            const int elemOff  = blkInGrp * 32 + sub * 4;

            for (long long mBase = static_cast<long long>(blockIdx.y) * BM;
                 mBase < M;
                 mBase += static_cast<long long>(gridDim.y) * BM) {
                const ActT* actBase = act + mBase * K;
                const bool fullTile = (mBase + BM <= M);
                AccT acc0[BM];
                AccT acc1[BM];
#pragma unroll
                for (int mi = 0; mi < BM; ++mi) {
                    acc0[mi] = static_cast<AccT>(0);
                    acc1[mi] = static_cast<AccT>(0);
                }

                auto accum4SmemMulti = [&](const uint8_t* sRaw4, long long bBase, AccT (&targetAcc)[BM]) {
                    const uint8_t* blk = sRaw4 + blkInGrp * 34;
                    const AccT d = static_cast<AccT>(qmmReadSmemHalf(blk));
                    const uint32_t q4 = qmmReadSmemU32(blk + qsOff);
                    const AccT q0 = static_cast<AccT>(static_cast<int>(static_cast<int8_t>(q4 & 0xFFu)));
                    const AccT q1 = static_cast<AccT>(static_cast<int>(static_cast<int8_t>((q4 >> 8) & 0xFFu)));
                    const AccT q2 = static_cast<AccT>(static_cast<int>(static_cast<int8_t>((q4 >> 16) & 0xFFu)));
                    const AccT q3 = static_cast<AccT>(static_cast<int>(static_cast<int8_t>(q4 >> 24)));
                    const long long kOff = bBase * 32 + elemOff;
                    if (fullTile) {
#pragma unroll
                        for (int mi = 0; mi < BM; ++mi) {
                            AccT a0, a1, a2, a3;
                            qmmLoad4<ActT, AccT>(actBase + static_cast<long long>(mi) * K + kOff, rowsAligned, a0, a1, a2, a3);
                            const AccT dot = a0 * q0 + a1 * q1 + a2 * q2 + a3 * q3;
                            targetAcc[mi] += d * dot;
                        }
                    } else {
#pragma unroll
                        for (int mi = 0; mi < BM; ++mi) {
                            if (mBase + mi < M) {
                                AccT a0, a1, a2, a3;
                                qmmLoad4<ActT, AccT>(actBase + static_cast<long long>(mi) * K + kOff, rowsAligned, a0, a1, a2, a3);
                                const AccT dot = a0 * q0 + a1 * q1 + a2 * q2 + a3 * q3;
                                targetAcc[mi] += d * dot;
                            }
                        }
                    }
                };

                long long b = 0;
                for (; b + 7 < numBlocks; b += 8) {
                    const uint8_t* sRaw = qmmStageRawBytes(sQ8WarpBuf[warpId], wRow + b * 34, 272, laneId);
                    accum4SmemMulti(sRaw,       b,     acc0);
                    accum4SmemMulti(sRaw + 136, b + 4, acc1);
                    __syncwarp();
                }
                if (b + 3 < numBlocks) {
                    const uint8_t* sRaw = qmmStageRawBytes(sQ8WarpBuf[warpId], wRow + b * 34, 136, laneId);
                    accum4SmemMulti(sRaw, b, acc0);
                    __syncwarp();
                    b += 4;
                }
                for (; b < numBlocks; ++b) {
                    const uint8_t* blk = wRow + b * 34;
                    kernelspec::ggml::ScalarAccess access{blk};
                    const AccT d = static_cast<AccT>(static_cast<float>(access.half(0)));
                    const AccT w = d * static_cast<AccT>(static_cast<int>(static_cast<int8_t>(blk[2 + laneId])));
                    const long long kIdx = b * 32 + laneId;
#pragma unroll
                    for (int mi = 0; mi < BM; ++mi) {
                        if (fullTile || mBase + mi < M) {
                            acc0[mi] += static_cast<AccT>(actBase[static_cast<long long>(mi) * K + kIdx]) * w;
                        }
                    }
                }
#pragma unroll
                for (int mi = 0; mi < BM; ++mi) {
                    if (fullTile || mBase + mi < M) {
                        const AccT sum = sd::device::warpReduceSum<AccT>(acc0[mi] + acc1[mi]);
                        if (laneId == 0) {
                            out[(mBase + mi) * N + n] = static_cast<OutT>(sum);
                        }
                    }
                }
            }
            return;
        }
    }

    if (n >= N) return;
    const uint8_t* wRow = wBytes + n * numBlocks * 34;

    for (long long mBase = static_cast<long long>(blockIdx.y) * BM;
         mBase < M;
         mBase += static_cast<long long>(gridDim.y) * BM) {
        const ActT* aRows[BM];
        bool validRow[BM];
        AccT acc[BM];
#pragma unroll
        for (int mi = 0; mi < BM; ++mi) {
            const long long m = mBase + mi;
            validRow[mi] = (m < M);
            aRows[mi] = validRow[mi] ? (act + m * K) : act;
            acc[mi] = static_cast<AccT>(0);
        }

        for (long long b = 0; b < numBlocks; ++b) {
            const uint8_t* block = wRow + b * 34;
            kernelspec::ggml::ScalarAccess access{block};
            const AccT d = static_cast<AccT>(static_cast<float>(access.half(0)));
            const AccT w = d * static_cast<AccT>(static_cast<int>(static_cast<int8_t>(block[2 + laneId])));
            const long long kIdx = b * 32 + laneId;
#pragma unroll
            for (int mi = 0; mi < BM; ++mi) {
                if (validRow[mi]) {
                    acc[mi] += static_cast<AccT>(aRows[mi][kIdx]) * w;
                }
            }
        }

#pragma unroll
        for (int mi = 0; mi < BM; ++mi) {
            if (validRow[mi]) {
                const AccT sum = sd::device::warpReduceSum<AccT>(acc[mi]);
                if (laneId == 0) {
                    out[(mBase + mi) * N + n] = static_cast<OutT>(sum);
                }
            }
        }
    }
}

// Round 156A: 4-warp-per-row K-split Q8_0 decode kernel for M <= 8 with small N (<= 2048):
// 1 output row per block (N blocks x 128 threads), 4 warps stride across 8-block LDG.128 SMEM chunks
// for full SM occupancy on wide GPUs (fills all 48 SMs on GB10 for HC down_inject N=260, QSA N=64, etc.).
template <typename ActT, typename OutT, int BM>
SD_KERNEL __launch_bounds__(128, BM <= 1 ? 6 : 4) static void ggmlQMatMulQ8_0SplitKKernel(
    const ActT*    __restrict__ act,
    const uint8_t* __restrict__ wBytes,
    OutT*          __restrict__ out,
    long long M,
    long long N,
    long long K,
    long long numBlocks)
{
    using AccT = kernelspec::DoubleOrFloat32AccT<ActT, OutT>;

    const long long n = static_cast<long long>(blockIdx.x);
    if (n >= N) return;
    const int warpId = static_cast<int>(threadIdx.x) >> 5;
    const int laneId = static_cast<int>(threadIdx.x) & 31;

    __shared__ __align__(16) uint4 sQ8SplitBuf[WARPS_PER_BLOCK_QMM][19];
    const uint8_t* wRow = wBytes + n * numBlocks * 34;

    if constexpr (BM == 1) {
        const bool alignedAct = ((reinterpret_cast<uintptr_t>(act) & 15u) == 0);

        AccT acc = static_cast<AccT>(0);
        if (alignedAct) {
            const int blkInGrp = laneId >> 3;
            const int sub      = laneId & 7;
            const int qsOff    = 2 + sub * 4;
            const int elemOff  = blkInGrp * 32 + sub * 4;

            auto accum4Smem = [&](const uint8_t* sRaw4, long long bBase, AccT& targetAcc) {
                const uint8_t* blk = sRaw4 + blkInGrp * 34;
                const AccT d = static_cast<AccT>(qmmReadSmemHalf(blk));
                const uint32_t q4 = qmmReadSmemU32(blk + qsOff);
                AccT a0, a1, a2, a3;
                qmmLoad4<ActT, AccT>(act + bBase * 32 + elemOff, true, a0, a1, a2, a3);
                const AccT dot = a0 * static_cast<AccT>(static_cast<int>(static_cast<int8_t>(q4 & 0xFFu)))
                               + a1 * static_cast<AccT>(static_cast<int>(static_cast<int8_t>((q4 >> 8) & 0xFFu)))
                               + a2 * static_cast<AccT>(static_cast<int>(static_cast<int8_t>((q4 >> 16) & 0xFFu)))
                               + a3 * static_cast<AccT>(static_cast<int>(static_cast<int8_t>(q4 >> 24)));
                targetAcc += d * dot;
            };

            const long long numChunks8 = numBlocks >> 3;
            AccT acc0 = static_cast<AccT>(0);
            AccT acc1 = static_cast<AccT>(0);
            for (long long c = warpId; c < numChunks8; c += WARPS_PER_BLOCK_QMM) {
                const long long bBase = c << 3;
                const uint8_t* sRaw = qmmStageRawBytes(sQ8SplitBuf[warpId], wRow + bBase * 34, 272, laneId);
                accum4Smem(sRaw,       bBase,     acc0);
                accum4Smem(sRaw + 136, bBase + 4, acc1);
                __syncwarp();
            }
            acc = acc0 + acc1;
            if (warpId == 0) {
                long long b = numChunks8 << 3;
                if (b + 3 < numBlocks) {
                    const uint8_t* sRaw = qmmStageRawBytes(sQ8SplitBuf[0], wRow + b * 34, 136, laneId);
                    accum4Smem(sRaw, b, acc);
                    __syncwarp();
                    b += 4;
                }
                for (; b < numBlocks; ++b) {
                    const uint8_t* blk = wRow + b * 34;
                    kernelspec::ggml::ScalarAccess access{blk};
                    const AccT d = static_cast<AccT>(static_cast<float>(access.half(0)));
                    const AccT w = d * static_cast<AccT>(static_cast<int>(static_cast<int8_t>(blk[2 + laneId])));
                    acc += static_cast<AccT>(act[b * 32 + laneId]) * w;
                }
            }
        } else {
            for (long long b = warpId; b < numBlocks; b += WARPS_PER_BLOCK_QMM) {
                const uint8_t* block = wRow + b * 34;
                kernelspec::ggml::ScalarAccess access{block};
                const AccT d = static_cast<AccT>(static_cast<float>(access.half(0)));
                const AccT w = d * static_cast<AccT>(static_cast<int>(static_cast<int8_t>(block[2 + laneId])));
                acc += static_cast<AccT>(act[b * 32 + laneId]) * w;
            }
        }

        const AccT warpSum = sd::device::warpReduceSum<AccT>(acc);
        __shared__ AccT warpPartials[WARPS_PER_BLOCK_QMM];
        if (laneId == 0) warpPartials[warpId] = warpSum;
        __syncthreads();
        if (threadIdx.x == 0) {
            AccT total = static_cast<AccT>(0);
#pragma unroll
            for (int w = 0; w < WARPS_PER_BLOCK_QMM; ++w) total += warpPartials[w];
            out[n] = static_cast<OutT>(total);
        }
    } else {
        const int blkInGrp = laneId >> 3;
        const int sub      = laneId & 7;
        const int qsOff    = 2 + sub * 4;
        const int elemOff  = blkInGrp * 32 + sub * 4;
        const bool rowsAligned = ((reinterpret_cast<uintptr_t>(act) & 15u) == 0u) &&
                                 (((K * static_cast<long long>(sizeof(ActT))) & 15LL) == 0LL);
        __shared__ AccT warpPartials[BM][WARPS_PER_BLOCK_QMM];
        const long long numChunks8 = numBlocks >> 3;

        for (long long mBase = static_cast<long long>(blockIdx.y) * BM;
             mBase < M;
             mBase += static_cast<long long>(gridDim.y) * BM) {
            const ActT* actBase = act + mBase * K;
            const bool fullTile = (mBase + BM <= M);
            AccT acc[BM];
#pragma unroll
            for (int mi = 0; mi < BM; ++mi) acc[mi] = static_cast<AccT>(0);

            auto accum4SmemMulti = [&](const uint8_t* sRaw4, long long bBase) {
                const uint8_t* blk = sRaw4 + blkInGrp * 34;
                const AccT d = static_cast<AccT>(qmmReadSmemHalf(blk));
                const uint32_t q4 = qmmReadSmemU32(blk + qsOff);
                const AccT w0 = d * static_cast<AccT>(static_cast<int>(static_cast<int8_t>(q4 & 0xFFu)));
                const AccT w1 = d * static_cast<AccT>(static_cast<int>(static_cast<int8_t>((q4 >> 8) & 0xFFu)));
                const AccT w2 = d * static_cast<AccT>(static_cast<int>(static_cast<int8_t>((q4 >> 16) & 0xFFu)));
                const AccT w3 = d * static_cast<AccT>(static_cast<int>(static_cast<int8_t>(q4 >> 24)));
                const long long kOff = bBase * 32 + elemOff;
                if (fullTile) {
#pragma unroll
                    for (int mi = 0; mi < BM; ++mi) {
                        AccT a0, a1, a2, a3;
                        qmmLoad4<ActT, AccT>(actBase + static_cast<long long>(mi) * K + kOff, rowsAligned, a0, a1, a2, a3);
                        acc[mi] += a0 * w0 + a1 * w1 + a2 * w2 + a3 * w3;
                    }
                } else {
#pragma unroll
                    for (int mi = 0; mi < BM; ++mi) {
                        if (mBase + mi < M) {
                            AccT a0, a1, a2, a3;
                            qmmLoad4<ActT, AccT>(actBase + static_cast<long long>(mi) * K + kOff, rowsAligned, a0, a1, a2, a3);
                            acc[mi] += a0 * w0 + a1 * w1 + a2 * w2 + a3 * w3;
                        }
                    }
                }
            };

            for (long long c = warpId; c < numChunks8; c += WARPS_PER_BLOCK_QMM) {
                const long long bBase = c << 3;
                const uint8_t* sRaw = qmmStageRawBytes(sQ8SplitBuf[warpId], wRow + bBase * 34, 272, laneId);
                accum4SmemMulti(sRaw,       bBase);
                accum4SmemMulti(sRaw + 136, bBase + 4);
                __syncwarp();
            }
            if (warpId == 0) {
                long long b = numChunks8 << 3;
                if (b + 3 < numBlocks) {
                    const uint8_t* sRaw = qmmStageRawBytes(sQ8SplitBuf[0], wRow + b * 34, 136, laneId);
                    accum4SmemMulti(sRaw, b);
                    __syncwarp();
                    b += 4;
                }
                for (; b < numBlocks; ++b) {
                    const uint8_t* blk = wRow + b * 34;
                    kernelspec::ggml::ScalarAccess access{blk};
                    const AccT d = static_cast<AccT>(static_cast<float>(access.half(0)));
                    const AccT w = d * static_cast<AccT>(static_cast<int>(static_cast<int8_t>(blk[2 + laneId])));
                    const long long kIdx = b * 32 + laneId;
#pragma unroll
                    for (int mi = 0; mi < BM; ++mi) {
                        if (fullTile || mBase + mi < M) {
                            acc[mi] += static_cast<AccT>(actBase[static_cast<long long>(mi) * K + kIdx]) * w;
                        }
                    }
                }
            }

#pragma unroll
            for (int mi = 0; mi < BM; ++mi) {
                if (fullTile || mBase + mi < M) {
                    const AccT ws = sd::device::warpReduceSum<AccT>(acc[mi]);
                    if (laneId == 0) warpPartials[mi][warpId] = ws;
                }
            }
            __syncthreads();
            if (static_cast<int>(threadIdx.x) < BM) {
                const int mi = static_cast<int>(threadIdx.x);
                if (fullTile || mBase + mi < M) {
                    AccT total = static_cast<AccT>(0);
#pragma unroll
                    for (int w = 0; w < WARPS_PER_BLOCK_QMM; ++w) total += warpPartials[mi][w];
                    out[(mBase + mi) * N + n] = static_cast<OutT>(total);
                }
            }
            if (mBase + static_cast<long long>(gridDim.y) * BM < M) __syncthreads();
        }
    }
}

// Fast multi-row warp-per-row Q4_0 decode kernel (!ExactSerialOrder):
// Matches GgmlBlockDecodeTemplates.h format 0 bit-for-bit:
//   32 elements / 18-byte block: d (fp16 at 0..1), qs[16] (nibbles at 2..17).
template <typename ActT, typename OutT, int BM>
SD_KERNEL static void ggmlQMatMulQ4_0WarpKernel(
    const ActT*    __restrict__ act,        // [M, K]
    const uint8_t* __restrict__ wBytes,     // [N * numBlocks * 18]
    OutT*          __restrict__ out,        // [M, N]
    long long M,
    long long N,
    long long K,
    long long numBlocks)                    // K / 32
{
    using AccT = kernelspec::DoubleOrFloat32AccT<ActT, OutT>;

    const int warpId = static_cast<int>(threadIdx.x) >> 5;
    const int laneId = static_cast<int>(threadIdx.x) & 31;
    const long long n = static_cast<long long>(blockIdx.x) * WARPS_PER_BLOCK_QMM + warpId;
    if (n >= N) return;

    const int qByteOff = 2 + (laneId & 15);
    const int qShift = (laneId >> 4) << 2;
    const uint8_t* wRow = wBytes + n * numBlocks * 18;

    for (long long mBase = static_cast<long long>(blockIdx.y) * BM;
         mBase < M;
         mBase += static_cast<long long>(gridDim.y) * BM) {
        const ActT* aRows[BM];
        bool validRow[BM];
        AccT acc[BM];
#pragma unroll
        for (int mi = 0; mi < BM; ++mi) {
            const long long m = mBase + mi;
            validRow[mi] = (m < M);
            aRows[mi] = validRow[mi] ? (act + m * K) : act;
            acc[mi] = static_cast<AccT>(0);
        }

        for (long long b = 0; b < numBlocks; ++b) {
            const uint8_t* block = wRow + b * 18;
            kernelspec::ggml::ScalarAccess access{block};
            const AccT d = static_cast<AccT>(static_cast<float>(access.half(0)));
            const int q = (static_cast<int>(block[qByteOff] >> qShift) & 15) - 8;
            const AccT w = d * static_cast<AccT>(q);
            const long long kIdx = b * 32 + laneId;
#pragma unroll
            for (int mi = 0; mi < BM; ++mi) {
                if (validRow[mi]) {
                    acc[mi] += static_cast<AccT>(aRows[mi][kIdx]) * w;
                }
            }
        }

#pragma unroll
        for (int mi = 0; mi < BM; ++mi) {
            if (validRow[mi]) {
                const AccT sum = sd::device::warpReduceSum<AccT>(acc[mi]);
                if (laneId == 0) {
                    out[(mBase + mi) * N + n] = static_cast<OutT>(sum);
                }
            }
        }
    }
}

// ─── Q4_K fused dequant+dot kernel ───────────────────────────────────────────
// numBlocks = K / 256.  Each block has 256 elements packed in 144 bytes.
// One block per (m,n) output element; BLOCK_SIZE_GGML_QMATMUL threads process the 256 elements per Q4_K block.

template <typename ActT, typename OutT, bool ExactSerialOrder>
SD_KERNEL static void ggmlQMatMulQ4KKernel(
    const ActT*    __restrict__ act,
    const uint8_t* __restrict__ wBytes,
    OutT*          __restrict__ out,
    long long M,
    long long N,
    long long K,
    long long numBlocks)   // K / 256
{
    long long n = (long long)blockIdx.x;
    if (n >= N) return;

    using AccT = kernelspec::DoubleOrFloat32AccT<ActT, OutT>;

    const uint8_t* wRow = wBytes + n * numBlocks * 144;
    int tid   = threadIdx.x;                // 0..blockDim.x-1
    int nThreads = blockDim.x;
    constexpr int kSharedSize = ExactSerialOrder ? 256 : 32;
    __shared__ AccT sharedBuf[kSharedSize];

    // The rows m stride by gridDim.y (grid.y = min(M, maxGridDimY)); the trip count depends on blockIdx.y alone, so
    // every thread of the block runs the same iterations and reaches each barrier.
    for (long long m = (long long)blockIdx.y; m < M; m += gridDim.y) {
        const ActT* aRow = act + m * K;

        AccT acc = 0;

        for (long long b = 0; b < numBlocks; ++b) {
            const uint8_t* block   = wRow + b * 144;
            kernelspec::ggml::ScalarAccess access{block};
            long long kBase = b * 256;

            if constexpr (ExactSerialOrder) {
                // Parallel coalesced load + decode across threads; fold in exact ascending K order on tid == 0.
                for (int e = tid; e < 256; e += nThreads) {
                    const AccT wVal =
                        static_cast<AccT>(static_cast<float>(kernelspec::ggml::decode(access, GGML_QUANT_Q4_K, e)));
                    long long kIdx = kBase + e;
                    sharedBuf[e] = (kIdx < K) ? (static_cast<AccT>(aRow[kIdx]) * wVal) : static_cast<AccT>(0);
                }
                __syncthreads();
                if (tid == 0) {
                    for (int e = 0; e < 256; ++e) {
                        acc += sharedBuf[e];
                    }
                }
                __syncthreads();
            } else {
                for (int e = tid; e < 256; e += nThreads) {
                    const AccT wVal =
                        static_cast<AccT>(static_cast<float>(kernelspec::ggml::decode(access, GGML_QUANT_Q4_K, e)));
                    long long kIdx = kBase + e;
                    if (kIdx < K) {
                        acc += static_cast<AccT>(aRow[kIdx]) * wVal;
                    }
                }
            }
        }

        if constexpr (ExactSerialOrder) {
            if (tid == 0) {
                out[m * N + n] = static_cast<OutT>(acc);
            }
        } else {
            const AccT total = sd::device::blockReduceSum<AccT>(acc, sharedBuf);
            if (tid == 0) {
                out[m * N + n] = static_cast<OutT>(total);
            }
            // The next row's reduction rewrites sharedBuf: every thread must finish reading this row's partials first.
            __syncthreads();
        }
    }
}

// Fast multi-row warp-per-row Q4_K decode kernel (!ExactSerialOrder):
// WARPS_PER_BLOCK_QMM rows per block, 32 lanes per row, zero shared memory and zero __syncthreads().
// Streams packed weights ONCE per BM activation rows (2x-4x VRAM bandwidth reduction for
// continuous batching M=2..15). Each lane processes 8 elements per 256-element Q4_K super-block
// (4 low nibbles in sub-block 2*pairIdx and 4 high nibbles in sub-block 2*pairIdx+1).
template <typename ActT, typename OutT, int BM>
SD_KERNEL __launch_bounds__(WARPS_PER_BLOCK_QMM * 32, BM <= 4 ? 6 : 4) static void ggmlQMatMulQ4KWarpKernel(
    const ActT*    __restrict__ act,
    const uint8_t* __restrict__ wBytes,
    OutT*          __restrict__ out,
    long long M,
    long long N,
    long long K,
    long long numBlocks)   // K / 256
{
    using AccT = kernelspec::DoubleOrFloat32AccT<ActT, OutT>;

    const int warpId = static_cast<int>(threadIdx.x) >> 5;
    const int laneId = static_cast<int>(threadIdx.x) & 31;
    const long long n = static_cast<long long>(blockIdx.x) * WARPS_PER_BLOCK_QMM + warpId;
    if (n >= N) return;

    const int pairIdx = laneId >> 3;        // 0..3: which 64-element pair (sub-blocks 2*pairIdx, 2*pairIdx+1)
    const int sub     = laneId & 7;         // 0..7: 4 consecutive elements within the 32-element sub-block
    const int s0      = pairIdx * 2;        // even sub-block (low nibbles)
    const int s1      = s0 + 1;             // odd sub-block  (high nibbles)
    const int qsOff   = 16 + pairIdx * 32 + sub * 4;
    const int elem0   = s0 * 32 + sub * 4;
    const int elem1   = s1 * 32 + sub * 4;

    const uint8_t* wRow = wBytes + n * numBlocks * 144;
    const bool alignedBlock = ((reinterpret_cast<uintptr_t>(wBytes) & 15u) == 0);
    const bool alignedAct   = ((reinterpret_cast<uintptr_t>(act) & 15u) == 0);

    // M == 1 decode fast path: 4x super-block prefetch (576B in flight per warp to saturate LPDDR5X/HBM)
    // with branchless header decode and 4 independent accumulators. Keep minBlocksPerSM=6 (verified
    // ~240 GB/s on sm_121; forcing 8 CTAs/SM crushed sm_121 to 56 regs and regressed Gemma-4 by +65 ms).
    if constexpr (BM == 1) {
        if (M == 1 && blockIdx.y == 0 && alignedBlock && alignedAct) {
            AccT acc0 = static_cast<AccT>(0);
            AccT acc1 = static_cast<AccT>(0);
            AccT acc2 = static_cast<AccT>(0);
            AccT acc3 = static_cast<AccT>(0);

            auto accumBlock = [&](uint4 hdr, uint32_t q4, long long kBase, AccT& acc) {
                AccT dSc0, dMin0, dSc1, dMin1;
                qmmDecodeQ4KHeaderUint4<AccT>(hdr, pairIdx, s0, dSc0, dMin0, dSc1, dMin1);
                AccT a0, a1, a2, a3, b0, b1, b2, b3;
                qmmLoad4<ActT, AccT>(act + kBase + elem0, true, a0, a1, a2, a3);
                qmmLoad4<ActT, AccT>(act + kBase + elem1, true, b0, b1, b2, b3);
                const AccT dot0 = a0 * static_cast<AccT>(q4 & 0x0Fu)
                                + a1 * static_cast<AccT>((q4 >> 8) & 0x0Fu)
                                + a2 * static_cast<AccT>((q4 >> 16) & 0x0Fu)
                                + a3 * static_cast<AccT>((q4 >> 24) & 0x0Fu);
                const AccT sum0 = a0 + a1 + a2 + a3;
                const AccT dot1 = b0 * static_cast<AccT>((q4 >> 4) & 0x0Fu)
                                + b1 * static_cast<AccT>((q4 >> 12) & 0x0Fu)
                                + b2 * static_cast<AccT>((q4 >> 20) & 0x0Fu)
                                + b3 * static_cast<AccT>(q4 >> 28);
                const AccT sum1 = b0 + b1 + b2 + b3;
                acc += (dSc0 * dot0 - dMin0 * sum0) + (dSc1 * dot1 - dMin1 * sum1);
            };

            long long b = 0;
            for (; b + 3 < numBlocks; b += 4) {
                const uint8_t* blk0 = wRow + b * 144;
                const uint8_t* blk1 = blk0 + 144;
                const uint8_t* blk2 = blk0 + 288;
                const uint8_t* blk3 = blk0 + 432;
                const uint4 hdr0 = __ldg(reinterpret_cast<const uint4*>(blk0));
                const uint32_t q4_0 = __ldcs(reinterpret_cast<const uint32_t*>(blk0 + qsOff));
                const uint4 hdr1 = __ldg(reinterpret_cast<const uint4*>(blk1));
                const uint32_t q4_1 = __ldcs(reinterpret_cast<const uint32_t*>(blk1 + qsOff));
                const uint4 hdr2 = __ldg(reinterpret_cast<const uint4*>(blk2));
                const uint32_t q4_2 = __ldcs(reinterpret_cast<const uint32_t*>(blk2 + qsOff));
                const uint4 hdr3 = __ldg(reinterpret_cast<const uint4*>(blk3));
                const uint32_t q4_3 = __ldcs(reinterpret_cast<const uint32_t*>(blk3 + qsOff));

                const long long kBase = b * 256;
                accumBlock(hdr0, q4_0, kBase,       acc0);
                accumBlock(hdr1, q4_1, kBase + 256, acc1);
                accumBlock(hdr2, q4_2, kBase + 512, acc2);
                accumBlock(hdr3, q4_3, kBase + 768, acc3);
            }
            for (; b < numBlocks; ++b) {
                const uint8_t* blk = wRow + b * 144;
                const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
                const uint32_t q4 = __ldcs(reinterpret_cast<const uint32_t*>(blk + qsOff));
                accumBlock(hdr, q4, b * 256, acc0);
            }
            const AccT sum = sd::device::warpReduceSum<AccT>((acc0 + acc1) + (acc2 + acc3));
            if (laneId == 0) {
                out[n] = static_cast<OutT>(sum);
            }
            return;
        }
    }

    // Round 162: 4-block-in-flight (2x unrolled double-buffered) fullTile fast path for BM > 1
    // (speculative verify M=K+1, e.g. EXAONE-32B BM=4). Keeps 576B in flight per warp (matching BM==1's
    // 239 GB/s LPDDR5X pipeline), eliminates per-row bounds predicates and mi*K address multiplies in
    // the hot loop, and holds REG<=80 (STACK:0, 6 CTAs/SM).
    if (alignedBlock && alignedAct && numBlocks > 0) {
        const bool rowsAligned16 = (((K * static_cast<long long>(sizeof(ActT))) & 15LL) == 0LL);
        if (rowsAligned16) {
            for (long long mBase = static_cast<long long>(blockIdx.y) * BM;
                 mBase < M;
                 mBase += static_cast<long long>(gridDim.y) * BM) {
                const bool fullTile = (mBase + BM <= M);
                const ActT* aBase0 = act + mBase * K;
                AccT acc[BM];
#pragma unroll
                for (int mi = 0; mi < BM; ++mi) {
                    acc[mi] = static_cast<AccT>(0);
                }

                if (fullTile) {
                    // Round 164: Pre-scale wLo0..3 = dSc0*qLo - dMin0 and wHi0..3 = dSc1*qHi - dMin1 ONCE
                    // before the BM loop: cuts per-block ALU 72 -> 40 FLOPs (1.8x) and frees dSc0/dMin0/dot0/sum0
                    // (4 live regs) across the BM loop, eliminating sm_121 STACK:8 while holding 288B in flight.
                    auto accumBlockFull = [&](uint4 hdr, uint32_t q4, long long kBase) {
                        AccT dSc0, dMin0, dSc1, dMin1;
                        qmmDecodeQ4KHeaderUint4<AccT>(hdr, pairIdx, s0, dSc0, dMin0, dSc1, dMin1);
                        {
                            const ActT* pLo = aBase0 + kBase + elem0;
                            const AccT wLo0 = dSc0 * static_cast<AccT>(q4 & 0x0Fu) - dMin0;
                            const AccT wLo1 = dSc0 * static_cast<AccT>((q4 >> 8) & 0x0Fu) - dMin0;
                            const AccT wLo2 = dSc0 * static_cast<AccT>((q4 >> 16) & 0x0Fu) - dMin0;
                            const AccT wLo3 = dSc0 * static_cast<AccT>((q4 >> 24) & 0x0Fu) - dMin0;
#pragma unroll
                            for (int mi = 0; mi < BM; ++mi) {
                                AccT a0, a1, a2, a3;
                                qmmLoad4<ActT, AccT>(pLo, true, a0, a1, a2, a3);
                                acc[mi] += a0 * wLo0 + a1 * wLo1 + a2 * wLo2 + a3 * wLo3;
                                pLo += K;
                            }
                        }
                        {
                            const ActT* pHi = aBase0 + kBase + elem0 + 32;
                            const AccT wHi0 = dSc1 * static_cast<AccT>((q4 >> 4) & 0x0Fu) - dMin1;
                            const AccT wHi1 = dSc1 * static_cast<AccT>((q4 >> 12) & 0x0Fu) - dMin1;
                            const AccT wHi2 = dSc1 * static_cast<AccT>((q4 >> 20) & 0x0Fu) - dMin1;
                            const AccT wHi3 = dSc1 * static_cast<AccT>(q4 >> 28) - dMin1;
#pragma unroll
                            for (int mi = 0; mi < BM; ++mi) {
                                AccT b0, b1, b2, b3;
                                qmmLoad4<ActT, AccT>(pHi, true, b0, b1, b2, b3);
                                acc[mi] += b0 * wHi0 + b1 * wHi1 + b2 * wHi2 + b3 * wHi3;
                                pHi += K;
                            }
                        }
                    };

                    long long b = 0;
                    for (; b + 3 < numBlocks; b += 4) {
                        const uint8_t* blk0 = wRow + b * 144;
                        const uint8_t* blk1 = blk0 + 144;
                        const uint8_t* blk2 = blk0 + 288;
                        const uint8_t* blk3 = blk0 + 432;
                        const uint4 hdr0 = __ldg(reinterpret_cast<const uint4*>(blk0));
                        const uint32_t q4_0 = __ldcs(reinterpret_cast<const uint32_t*>(blk0 + qsOff));
                        const uint4 hdr1 = __ldg(reinterpret_cast<const uint4*>(blk1));
                        const uint32_t q4_1 = __ldcs(reinterpret_cast<const uint32_t*>(blk1 + qsOff));
                        const uint4 hdr2 = __ldg(reinterpret_cast<const uint4*>(blk2));
                        const uint32_t q4_2 = __ldcs(reinterpret_cast<const uint32_t*>(blk2 + qsOff));
                        const uint4 hdr3 = __ldg(reinterpret_cast<const uint4*>(blk3));
                        const uint32_t q4_3 = __ldcs(reinterpret_cast<const uint32_t*>(blk3 + qsOff));
                        accumBlockFull(hdr0, q4_0, b * 256);
                        accumBlockFull(hdr1, q4_1, (b + 1) * 256);
                        accumBlockFull(hdr2, q4_2, (b + 2) * 256);
                        accumBlockFull(hdr3, q4_3, (b + 3) * 256);
                    }
                    for (; b < numBlocks; ++b) {
                        const uint8_t* blk = wRow + b * 144;
                        const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
                        const uint32_t q4 = __ldcs(reinterpret_cast<const uint32_t*>(blk + qsOff));
                        accumBlockFull(hdr, q4, b * 256);
                    }
#pragma unroll
                    for (int mi = 0; mi < BM; ++mi) {
                        const AccT sum = sd::device::warpReduceSum<AccT>(acc[mi]);
                        if (laneId == 0) {
                            out[(mBase + mi) * N + n] = static_cast<OutT>(sum);
                        }
                    }
                } else {
                    for (long long b = 0; b < numBlocks; ++b) {
                        const uint8_t* blk = wRow + b * 144;
                        const uint4 curHdr = __ldg(reinterpret_cast<const uint4*>(blk));
                        const uint32_t curQ4 = __ldcs(reinterpret_cast<const uint32_t*>(blk + qsOff));
                        AccT dSc0, dMin0, dSc1, dMin1;
                        qmmDecodeQ4KHeaderUint4<AccT>(curHdr, pairIdx, s0, dSc0, dMin0, dSc1, dMin1);
                        const long long kBase = b * 256;
                        {
                            const ActT* pLo = aBase0 + kBase + elem0;
                            const AccT wLo0 = dSc0 * static_cast<AccT>(curQ4 & 0x0Fu) - dMin0;
                            const AccT wLo1 = dSc0 * static_cast<AccT>((curQ4 >> 8) & 0x0Fu) - dMin0;
                            const AccT wLo2 = dSc0 * static_cast<AccT>((curQ4 >> 16) & 0x0Fu) - dMin0;
                            const AccT wLo3 = dSc0 * static_cast<AccT>((curQ4 >> 24) & 0x0Fu) - dMin0;
#pragma unroll
                            for (int mi = 0; mi < BM; ++mi) {
                                if (mBase + mi < M) {
                                    AccT a0, a1, a2, a3;
                                    qmmLoad4<ActT, AccT>(pLo, true, a0, a1, a2, a3);
                                    acc[mi] += a0 * wLo0 + a1 * wLo1 + a2 * wLo2 + a3 * wLo3;
                                }
                                pLo += K;
                            }
                        }
                        {
                            const ActT* pHi = aBase0 + kBase + elem0 + 32;
                            const AccT wHi0 = dSc1 * static_cast<AccT>((curQ4 >> 4) & 0x0Fu) - dMin1;
                            const AccT wHi1 = dSc1 * static_cast<AccT>((curQ4 >> 12) & 0x0Fu) - dMin1;
                            const AccT wHi2 = dSc1 * static_cast<AccT>((curQ4 >> 20) & 0x0Fu) - dMin1;
                            const AccT wHi3 = dSc1 * static_cast<AccT>(curQ4 >> 28) - dMin1;
#pragma unroll
                            for (int mi = 0; mi < BM; ++mi) {
                                if (mBase + mi < M) {
                                    AccT b0, b1, b2, b3;
                                    qmmLoad4<ActT, AccT>(pHi, true, b0, b1, b2, b3);
                                    acc[mi] += b0 * wHi0 + b1 * wHi1 + b2 * wHi2 + b3 * wHi3;
                                }
                                pHi += K;
                            }
                        }
                    }
#pragma unroll
                    for (int mi = 0; mi < BM; ++mi) {
                        if (mBase + mi < M) {
                            const AccT sum = sd::device::warpReduceSum<AccT>(acc[mi]);
                            if (laneId == 0) {
                                out[(mBase + mi) * N + n] = static_cast<OutT>(sum);
                            }
                        }
                    }
                }
            }
            return;
        }
    }

    for (long long mBase = static_cast<long long>(blockIdx.y) * BM;
         mBase < M;
         mBase += static_cast<long long>(gridDim.y) * BM) {
        const ActT* aBase0 = act + mBase * K;
        AccT acc[BM];
#pragma unroll
        for (int mi = 0; mi < BM; ++mi) {
            acc[mi] = static_cast<AccT>(0);
        }

        for (long long b = 0; b < numBlocks; ++b) {
            const uint8_t* block = wRow + b * 144;
            AccT dSc0, dMin0, dSc1, dMin1;
            uint32_t q4;
            qmmLoadQ4KHeaderAndQs<AccT>(block, alignedBlock, pairIdx, s0, s1, qsOff,
                                        dSc0, dMin0, dSc1, dMin1, q4);
            const long long kBase = b * 256;
            {
                const ActT* pLo = aBase0 + kBase + elem0;
                const AccT wLo0 = dSc0 * static_cast<AccT>(q4 & 0x0Fu) - dMin0;
                const AccT wLo1 = dSc0 * static_cast<AccT>((q4 >> 8) & 0x0Fu) - dMin0;
                const AccT wLo2 = dSc0 * static_cast<AccT>((q4 >> 16) & 0x0Fu) - dMin0;
                const AccT wLo3 = dSc0 * static_cast<AccT>((q4 >> 24) & 0x0Fu) - dMin0;
#pragma unroll
                for (int mi = 0; mi < BM; ++mi) {
                    if (mBase + mi < M) {
                        AccT a0, a1, a2, a3;
                        qmmLoad4<ActT, AccT>(pLo, alignedAct, a0, a1, a2, a3);
                        acc[mi] += a0 * wLo0 + a1 * wLo1 + a2 * wLo2 + a3 * wLo3;
                    }
                    pLo += K;
                }
            }
            {
                const ActT* pHi = aBase0 + kBase + elem0 + 32;
                const AccT wHi0 = dSc1 * static_cast<AccT>((q4 >> 4) & 0x0Fu) - dMin1;
                const AccT wHi1 = dSc1 * static_cast<AccT>((q4 >> 12) & 0x0Fu) - dMin1;
                const AccT wHi2 = dSc1 * static_cast<AccT>((q4 >> 20) & 0x0Fu) - dMin1;
                const AccT wHi3 = dSc1 * static_cast<AccT>(q4 >> 28) - dMin1;
#pragma unroll
                for (int mi = 0; mi < BM; ++mi) {
                    if (mBase + mi < M) {
                        AccT b0, b1, b2, b3;
                        qmmLoad4<ActT, AccT>(pHi, alignedAct, b0, b1, b2, b3);
                        acc[mi] += b0 * wHi0 + b1 * wHi1 + b2 * wHi2 + b3 * wHi3;
                    }
                    pHi += K;
                }
            }
        }

#pragma unroll
        for (int mi = 0; mi < BM; ++mi) {
            if (mBase + mi < M) {
                const AccT sum = sd::device::warpReduceSum<AccT>(acc[mi]);
                if (laneId == 0) {
                    out[(mBase + mi) * N + n] = static_cast<OutT>(sum);
                }
            }
        }
    }
}

// 4-warp-per-row K-split Q4_K decode kernel for M == 1 with small N (<= 2048):
// 1 output row per block (N blocks x 128 threads), 4 warps stride across K super-blocks
// for 4x higher SM occupancy on wide-SM GPUs (e.g. RTX 4090 128 SMs).
template <typename ActT, typename OutT, int BM>
SD_KERNEL __launch_bounds__(128, BM <= 1 ? 6 : 4) static void ggmlQMatMulQ4KSplitKKernel(
    const ActT*    __restrict__ act,
    const uint8_t* __restrict__ wBytes,
    OutT*          __restrict__ out,
    long long M,
    long long N,
    long long K,
    long long numBlocks)
{
    using AccT = kernelspec::DoubleOrFloat32AccT<ActT, OutT>;

    const long long n = static_cast<long long>(blockIdx.x);
    if (n >= N) return;
    const int warpId = static_cast<int>(threadIdx.x) >> 5;
    const int laneId = static_cast<int>(threadIdx.x) & 31;

    const int pairIdx = laneId >> 3;
    const int sub     = laneId & 7;
    const int s0      = pairIdx * 2;
    const int s1      = s0 + 1;
    const int qsOff   = 16 + pairIdx * 32 + sub * 4;
    const int elem0   = s0 * 32 + sub * 4;
    const int elem1   = s1 * 32 + sub * 4;

    const uint8_t* wRow = wBytes + n * numBlocks * 144;
    const bool alignedBlock = ((reinterpret_cast<uintptr_t>(wBytes) & 15u) == 0);

    if constexpr (BM == 1) {
        const bool alignedAct = ((reinterpret_cast<uintptr_t>(act) & 15u) == 0);
        AccT acc = static_cast<AccT>(0);
        if (alignedBlock && alignedAct) {
            AccT acc0 = static_cast<AccT>(0);
            AccT acc1 = static_cast<AccT>(0);
            auto accumBlock = [&](uint4 hdr, uint32_t q4, long long kBase, AccT& targetAcc) {
                AccT dSc0, dMin0, dSc1, dMin1;
                qmmDecodeQ4KHeaderUint4<AccT>(hdr, pairIdx, s0, dSc0, dMin0, dSc1, dMin1);
                AccT a0, a1, a2, a3, b0, b1, b2, b3;
                qmmLoad4<ActT, AccT>(act + kBase + elem0, true, a0, a1, a2, a3);
                qmmLoad4<ActT, AccT>(act + kBase + elem1, true, b0, b1, b2, b3);
                const AccT dot0 = a0 * static_cast<AccT>(q4 & 0x0Fu)
                                + a1 * static_cast<AccT>((q4 >> 8) & 0x0Fu)
                                + a2 * static_cast<AccT>((q4 >> 16) & 0x0Fu)
                                + a3 * static_cast<AccT>((q4 >> 24) & 0x0Fu);
                const AccT sum0 = a0 + a1 + a2 + a3;
                const AccT dot1 = b0 * static_cast<AccT>((q4 >> 4) & 0x0Fu)
                                + b1 * static_cast<AccT>((q4 >> 12) & 0x0Fu)
                                + b2 * static_cast<AccT>((q4 >> 20) & 0x0Fu)
                                + b3 * static_cast<AccT>(q4 >> 28);
                const AccT sum1 = b0 + b1 + b2 + b3;
                targetAcc += (dSc0 * dot0 - dMin0 * sum0) + (dSc1 * dot1 - dMin1 * sum1);
            };

            long long b = warpId;
            constexpr long long kStep2 = 2 * WARPS_PER_BLOCK_QMM;
            for (; b + WARPS_PER_BLOCK_QMM < numBlocks; b += kStep2) {
                const uint8_t* blk0 = wRow + b * 144;
                const uint8_t* blk1 = blk0 + WARPS_PER_BLOCK_QMM * 144;
                const uint4 hdr0 = __ldg(reinterpret_cast<const uint4*>(blk0));
                const uint32_t q4_0 = __ldg(reinterpret_cast<const uint32_t*>(blk0 + qsOff));
                const uint4 hdr1 = __ldg(reinterpret_cast<const uint4*>(blk1));
                const uint32_t q4_1 = __ldg(reinterpret_cast<const uint32_t*>(blk1 + qsOff));
                accumBlock(hdr0, q4_0, b * 256, acc0);
                accumBlock(hdr1, q4_1, (b + WARPS_PER_BLOCK_QMM) * 256, acc1);
            }
            if (b < numBlocks) {
                const uint8_t* blk = wRow + b * 144;
                const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
                const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(blk + qsOff));
                accumBlock(hdr, q4, b * 256, acc0);
            }
            acc = acc0 + acc1;
        } else {
            for (long long b = warpId; b < numBlocks; b += WARPS_PER_BLOCK_QMM) {
                const uint8_t* block = wRow + b * 144;
                AccT dSc0, dMin0, dSc1, dMin1;
                uint32_t q4;
                qmmLoadQ4KHeaderAndQs<AccT>(block, alignedBlock, pairIdx, s0, s1, qsOff,
                                            dSc0, dMin0, dSc1, dMin1, q4);

                const long long kBase = b * 256;
                AccT a0, a1, a2, a3;
                qmmLoad4<ActT, AccT>(act + kBase + elem0, alignedAct, a0, a1, a2, a3);
                const AccT dot0 = a0 * static_cast<AccT>(q4 & 0x0Fu)
                                + a1 * static_cast<AccT>((q4 >> 8) & 0x0Fu)
                                + a2 * static_cast<AccT>((q4 >> 16) & 0x0Fu)
                                + a3 * static_cast<AccT>((q4 >> 24) & 0x0Fu);
                const AccT sum0 = a0 + a1 + a2 + a3;

                AccT b0, b1, b2, b3;
                qmmLoad4<ActT, AccT>(act + kBase + elem1, alignedAct, b0, b1, b2, b3);
                const AccT dot1 = b0 * static_cast<AccT>((q4 >> 4) & 0x0Fu)
                                + b1 * static_cast<AccT>((q4 >> 12) & 0x0Fu)
                                + b2 * static_cast<AccT>((q4 >> 20) & 0x0Fu)
                                + b3 * static_cast<AccT>(q4 >> 28);
                const AccT sum1 = b0 + b1 + b2 + b3;

                acc += (dSc0 * dot0 - dMin0 * sum0) + (dSc1 * dot1 - dMin1 * sum1);
            }
        }

        const AccT warpSum = sd::device::warpReduceSum<AccT>(acc);
        __shared__ AccT warpPartials[WARPS_PER_BLOCK_QMM];
        if (laneId == 0) warpPartials[warpId] = warpSum;
        __syncthreads();
        if (threadIdx.x == 0) {
            AccT total = static_cast<AccT>(0);
#pragma unroll
            for (int w = 0; w < WARPS_PER_BLOCK_QMM; ++w) total += warpPartials[w];
            out[n] = static_cast<OutT>(total);
        }
    } else {
        const bool rowsAligned = ((reinterpret_cast<uintptr_t>(act) & 15u) == 0u) &&
                                 (((K * static_cast<long long>(sizeof(ActT))) & 15LL) == 0LL);
        __shared__ AccT warpPartials[BM][WARPS_PER_BLOCK_QMM];

        for (long long mBase = static_cast<long long>(blockIdx.y) * BM;
             mBase < M;
             mBase += static_cast<long long>(gridDim.y) * BM) {
            const ActT* actBase = act + mBase * K;
            const bool fullTile = (mBase + BM <= M);
            AccT acc[BM];
#pragma unroll
            for (int mi = 0; mi < BM; ++mi) acc[mi] = static_cast<AccT>(0);

            for (long long b = warpId; b < numBlocks; b += WARPS_PER_BLOCK_QMM) {
                const uint8_t* block = wRow + b * 144;
                AccT dSc0, dMin0, dSc1, dMin1;
                uint32_t q4;
                qmmLoadQ4KHeaderAndQs<AccT>(block, alignedBlock, pairIdx, s0, s1, qsOff,
                                            dSc0, dMin0, dSc1, dMin1, q4);
                const AccT w0_0 = dSc0 * static_cast<AccT>(q4 & 0x0Fu) - dMin0;
                const AccT w0_1 = dSc0 * static_cast<AccT>((q4 >> 8) & 0x0Fu) - dMin0;
                const AccT w0_2 = dSc0 * static_cast<AccT>((q4 >> 16) & 0x0Fu) - dMin0;
                const AccT w0_3 = dSc0 * static_cast<AccT>((q4 >> 24) & 0x0Fu) - dMin0;
                const AccT w1_0 = dSc1 * static_cast<AccT>((q4 >> 4) & 0x0Fu) - dMin1;
                const AccT w1_1 = dSc1 * static_cast<AccT>((q4 >> 12) & 0x0Fu) - dMin1;
                const AccT w1_2 = dSc1 * static_cast<AccT>((q4 >> 20) & 0x0Fu) - dMin1;
                const AccT w1_3 = dSc1 * static_cast<AccT>(q4 >> 28) - dMin1;

                const long long kBase = b * 256;
                if (fullTile) {
#pragma unroll
                    for (int mi = 0; mi < BM; ++mi) {
                        const ActT* row = actBase + static_cast<long long>(mi) * K + kBase;
                        AccT a0, a1, a2, a3, b0, b1, b2, b3;
                        qmmLoad4<ActT, AccT>(row + elem0, rowsAligned, a0, a1, a2, a3);
                        qmmLoad4<ActT, AccT>(row + elem1, rowsAligned, b0, b1, b2, b3);
                        acc[mi] += (a0 * w0_0 + a1 * w0_1 + a2 * w0_2 + a3 * w0_3)
                                 + (b0 * w1_0 + b1 * w1_1 + b2 * w1_2 + b3 * w1_3);
                    }
                } else {
#pragma unroll
                    for (int mi = 0; mi < BM; ++mi) {
                        if (mBase + mi < M) {
                            const ActT* row = actBase + static_cast<long long>(mi) * K + kBase;
                            AccT a0, a1, a2, a3, b0, b1, b2, b3;
                            qmmLoad4<ActT, AccT>(row + elem0, rowsAligned, a0, a1, a2, a3);
                            qmmLoad4<ActT, AccT>(row + elem1, rowsAligned, b0, b1, b2, b3);
                            acc[mi] += (a0 * w0_0 + a1 * w0_1 + a2 * w0_2 + a3 * w0_3)
                                     + (b0 * w1_0 + b1 * w1_1 + b2 * w1_2 + b3 * w1_3);
                        }
                    }
                }
            }

#pragma unroll
            for (int mi = 0; mi < BM; ++mi) {
                if (fullTile || mBase + mi < M) {
                    const AccT ws = sd::device::warpReduceSum<AccT>(acc[mi]);
                    if (laneId == 0) warpPartials[mi][warpId] = ws;
                }
            }
            __syncthreads();
            if (static_cast<int>(threadIdx.x) < BM) {
                const int mi = static_cast<int>(threadIdx.x);
                if (fullTile || mBase + mi < M) {
                    AccT total = static_cast<AccT>(0);
#pragma unroll
                    for (int w = 0; w < WARPS_PER_BLOCK_QMM; ++w) total += warpPartials[mi][w];
                    out[(mBase + mi) * N + n] = static_cast<OutT>(total);
                }
            }
            if (mBase + static_cast<long long>(gridDim.y) * BM < M) __syncthreads();
        }
    }
}

// Fast multi-row warp-per-row Q5_K decode kernel (!ExactSerialOrder):
// Matches GgmlBlockDecodeTemplates.h format 9 bit-for-bit:
//   256 elements / 176-byte super-block (11 x 16B, always 16-byte aligned when wBytes is):
//   d (fp16 at 0..1), dmin (fp16 at 2..3), scales[12] (at 4..15), qh[32] (at 16..47), qs[128] (at 48..175).
// Uses the same 4-group x 8-lane vectorized layout as ggmlQMatMulQ4KWarpKernel:
// 128-bit uint4 header __ldg + 32-bit qh4/qs4 __ldcs + qmmLoad4 activation loads, 4x unrolled on BM==1.
template <typename ActT, typename OutT, int BM>
SD_KERNEL __launch_bounds__(WARPS_PER_BLOCK_QMM * 32, BM <= 1 ? 8 : 4) static void ggmlQMatMulQ5KWarpKernel(
    const ActT*    __restrict__ act,
    const uint8_t* __restrict__ wBytes,
    OutT*          __restrict__ out,
    long long M,
    long long N,
    long long K,
    long long numBlocks)   // K / 256
{
    using AccT = kernelspec::DoubleOrFloat32AccT<ActT, OutT>;

    const int warpId = static_cast<int>(threadIdx.x) >> 5;
    const int laneId = static_cast<int>(threadIdx.x) & 31;
    const long long n = static_cast<long long>(blockIdx.x) * WARPS_PER_BLOCK_QMM + warpId;
    if (n >= N) return;

    const int pairIdx = laneId >> 3;   // 0..3
    const int sub     = laneId & 7;    // 0..7
    const int s0      = pairIdx * 2;
    const int s1      = s0 + 1;
    const int qhOff   = 16 + sub * 4;
    const int qsOff   = 48 + pairIdx * 32 + sub * 4;
    const int elem0   = s0 * 32 + sub * 4;
    const int elem1   = s1 * 32 + sub * 4;

    const uint8_t* wRow = wBytes + n * numBlocks * 176;
    const bool alignedBlock = ((reinterpret_cast<uintptr_t>(wBytes) & 15u) == 0);
    const bool alignedAct   = ((reinterpret_cast<uintptr_t>(act) & 15u) == 0);

    if constexpr (BM == 1) {
        if (M == 1 && alignedBlock && alignedAct) {
            AccT acc0 = static_cast<AccT>(0);
            AccT acc1 = static_cast<AccT>(0);
            AccT acc2 = static_cast<AccT>(0);
            AccT acc3 = static_cast<AccT>(0);

            auto accumBlock = [&](uint4 hdr, uint32_t qh4, uint32_t qs4, long long kBase, AccT& targetAcc) {
                AccT dSc0, dMin0, dSc1, dMin1;
                qmmDecodeQ4KHeaderUint4<AccT>(hdr, pairIdx, s0, dSc0, dMin0, dSc1, dMin1);
                AccT a0, a1, a2, a3, b0, b1, b2, b3;
                qmmLoad4<ActT, AccT>(act + kBase + elem0, true, a0, a1, a2, a3);
                qmmLoad4<ActT, AccT>(act + kBase + elem1, true, b0, b1, b2, b3);
                const uint32_t h0 = qh4 >> s0;
                const uint32_t h1 = qh4 >> s1;
                const AccT dot0 = a0 * static_cast<AccT>((qs4 & 0x0Fu)         | ((h0 & 1u) << 4))
                                + a1 * static_cast<AccT>(((qs4 >> 8) & 0x0Fu)  | (((h0 >> 8) & 1u) << 4))
                                + a2 * static_cast<AccT>(((qs4 >> 16) & 0x0Fu) | (((h0 >> 16) & 1u) << 4))
                                + a3 * static_cast<AccT>(((qs4 >> 24) & 0x0Fu) | (((h0 >> 24) & 1u) << 4));
                const AccT sum0 = a0 + a1 + a2 + a3;
                const AccT dot1 = b0 * static_cast<AccT>(((qs4 >> 4) & 0x0Fu)  | ((h1 & 1u) << 4))
                                + b1 * static_cast<AccT>(((qs4 >> 12) & 0x0Fu) | (((h1 >> 8) & 1u) << 4))
                                + b2 * static_cast<AccT>(((qs4 >> 20) & 0x0Fu) | (((h1 >> 16) & 1u) << 4))
                                + b3 * static_cast<AccT>((qs4 >> 28)           | (((h1 >> 24) & 1u) << 4));
                const AccT sum1 = b0 + b1 + b2 + b3;
                targetAcc += (dSc0 * dot0 - dMin0 * sum0) + (dSc1 * dot1 - dMin1 * sum1);
            };

            long long b = 0;
            for (; b + 3 < numBlocks; b += 4) {
                const uint8_t* blk0 = wRow + b * 176;
                const uint8_t* blk1 = blk0 + 176;
                const uint8_t* blk2 = blk0 + 352;
                const uint8_t* blk3 = blk0 + 528;
                const uint4 hdr0    = __ldg(reinterpret_cast<const uint4*>(blk0));
                const uint32_t qh0  = __ldcs(reinterpret_cast<const uint32_t*>(blk0 + qhOff));
                const uint32_t qs0  = __ldcs(reinterpret_cast<const uint32_t*>(blk0 + qsOff));
                const uint4 hdr1    = __ldg(reinterpret_cast<const uint4*>(blk1));
                const uint32_t qh1  = __ldcs(reinterpret_cast<const uint32_t*>(blk1 + qhOff));
                const uint32_t qs1  = __ldcs(reinterpret_cast<const uint32_t*>(blk1 + qsOff));
                const uint4 hdr2    = __ldg(reinterpret_cast<const uint4*>(blk2));
                const uint32_t qh2  = __ldcs(reinterpret_cast<const uint32_t*>(blk2 + qhOff));
                const uint32_t qs2  = __ldcs(reinterpret_cast<const uint32_t*>(blk2 + qsOff));
                const uint4 hdr3    = __ldg(reinterpret_cast<const uint4*>(blk3));
                const uint32_t qh3  = __ldcs(reinterpret_cast<const uint32_t*>(blk3 + qhOff));
                const uint32_t qs3  = __ldcs(reinterpret_cast<const uint32_t*>(blk3 + qsOff));

                const long long kBase = b * 256;
                accumBlock(hdr0, qh0, qs0, kBase,       acc0);
                accumBlock(hdr1, qh1, qs1, kBase + 256, acc1);
                accumBlock(hdr2, qh2, qs2, kBase + 512, acc2);
                accumBlock(hdr3, qh3, qs3, kBase + 768, acc3);
            }
            for (; b < numBlocks; ++b) {
                const uint8_t* blk = wRow + b * 176;
                const uint4 hdr    = __ldg(reinterpret_cast<const uint4*>(blk));
                const uint32_t qh  = __ldcs(reinterpret_cast<const uint32_t*>(blk + qhOff));
                const uint32_t qs  = __ldcs(reinterpret_cast<const uint32_t*>(blk + qsOff));
                accumBlock(hdr, qh, qs, b * 256, acc0);
            }
            const AccT sum = sd::device::warpReduceSum<AccT>((acc0 + acc1) + (acc2 + acc3));
            if (laneId == 0) {
                out[n] = static_cast<OutT>(sum);
            }
            return;
        }
    }

    for (long long mBase = static_cast<long long>(blockIdx.y) * BM;
         mBase < M;
         mBase += static_cast<long long>(gridDim.y) * BM) {
        const ActT* aRows[BM];
        bool validRow[BM];
        AccT acc[BM];
#pragma unroll
        for (int mi = 0; mi < BM; ++mi) {
            const long long m = mBase + mi;
            validRow[mi] = (m < M);
            aRows[mi] = validRow[mi] ? (act + m * K) : act;
            acc[mi] = static_cast<AccT>(0);
        }

        for (long long b = 0; b < numBlocks; ++b) {
            const uint8_t* block = wRow + b * 176;
            AccT dSc0, dMin0, dSc1, dMin1;
            uint32_t qs4, qh4;
            if (alignedBlock) {
                const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(block));
                qh4 = __ldg(reinterpret_cast<const uint32_t*>(block + qhOff));
                qs4 = __ldg(reinterpret_cast<const uint32_t*>(block + qsOff));
                qmmDecodeQ4KHeaderUint4<AccT>(hdr, pairIdx, s0, dSc0, dMin0, dSc1, dMin1);
            } else {
                qmmLoadQ4KHeaderAndQs<AccT>(block, false, pairIdx, s0, s1, qsOff,
                                            dSc0, dMin0, dSc1, dMin1, qs4);
                qh4 = 0;
                memcpy(&qh4, block + qhOff, sizeof(uint32_t));
            }
            const uint32_t h0 = qh4 >> s0;
            const uint32_t h1 = qh4 >> s1;
            const AccT qLo0 = static_cast<AccT>((qs4 & 0x0Fu)         | ((h0 & 1u) << 4));
            const AccT qLo1 = static_cast<AccT>(((qs4 >> 8) & 0x0Fu)  | (((h0 >> 8) & 1u) << 4));
            const AccT qLo2 = static_cast<AccT>(((qs4 >> 16) & 0x0Fu) | (((h0 >> 16) & 1u) << 4));
            const AccT qLo3 = static_cast<AccT>(((qs4 >> 24) & 0x0Fu) | (((h0 >> 24) & 1u) << 4));
            const AccT qHi0 = static_cast<AccT>(((qs4 >> 4) & 0x0Fu)  | ((h1 & 1u) << 4));
            const AccT qHi1 = static_cast<AccT>(((qs4 >> 12) & 0x0Fu) | (((h1 >> 8) & 1u) << 4));
            const AccT qHi2 = static_cast<AccT>(((qs4 >> 20) & 0x0Fu) | (((h1 >> 16) & 1u) << 4));
            const AccT qHi3 = static_cast<AccT>((qs4 >> 28)           | (((h1 >> 24) & 1u) << 4));

            const long long kBase = b * 256;
            const long long k0 = kBase + elem0;
            const long long k1 = kBase + elem1;
#pragma unroll
            for (int mi = 0; mi < BM; ++mi) {
                if (validRow[mi]) {
                    const ActT* aRow = aRows[mi];
                    AccT a0, a1, a2, a3, b0, b1, b2, b3;
                    qmmLoad4<ActT, AccT>(aRow + k0, alignedAct, a0, a1, a2, a3);
                    const AccT dot0 = a0 * qLo0 + a1 * qLo1 + a2 * qLo2 + a3 * qLo3;
                    const AccT sum0 = a0 + a1 + a2 + a3;
                    qmmLoad4<ActT, AccT>(aRow + k1, alignedAct, b0, b1, b2, b3);
                    const AccT dot1 = b0 * qHi0 + b1 * qHi1 + b2 * qHi2 + b3 * qHi3;
                    const AccT sum1 = b0 + b1 + b2 + b3;
                    acc[mi] += (dSc0 * dot0 - dMin0 * sum0) + (dSc1 * dot1 - dMin1 * sum1);
                }
            }
        }

#pragma unroll
        for (int mi = 0; mi < BM; ++mi) {
            if (validRow[mi]) {
                const AccT sum = sd::device::warpReduceSum<AccT>(acc[mi]);
                if (laneId == 0) {
                    out[(mBase + mi) * N + n] = static_cast<OutT>(sum);
                }
            }
        }
    }
}

// 4-warp-per-row K-split Q5_K decode kernel for M == 1 with small N (<= 2048).
template <typename ActT, typename OutT, int BM>
SD_KERNEL __launch_bounds__(128, BM <= 1 ? 6 : 4) static void ggmlQMatMulQ5KSplitKKernel(
    const ActT*    __restrict__ act,
    const uint8_t* __restrict__ wBytes,
    OutT*          __restrict__ out,
    long long M,
    long long N,
    long long K,
    long long numBlocks)
{
    using AccT = kernelspec::DoubleOrFloat32AccT<ActT, OutT>;

    const long long n = static_cast<long long>(blockIdx.x);
    if (n >= N) return;
    const int warpId = static_cast<int>(threadIdx.x) >> 5;
    const int laneId = static_cast<int>(threadIdx.x) & 31;

    const int pairIdx = laneId >> 3;
    const int sub     = laneId & 7;
    const int s0      = pairIdx * 2;
    const int s1      = s0 + 1;
    const int qhOff   = 16 + sub * 4;
    const int qsOff   = 48 + pairIdx * 32 + sub * 4;
    const int elem0   = s0 * 32 + sub * 4;
    const int elem1   = s1 * 32 + sub * 4;

    const uint8_t* wRow = wBytes + n * numBlocks * 176;
    const bool alignedBlock = ((reinterpret_cast<uintptr_t>(wBytes) & 15u) == 0);

    if constexpr (BM == 1) {
        const bool alignedAct = ((reinterpret_cast<uintptr_t>(act) & 15u) == 0);
        AccT acc = static_cast<AccT>(0);
        if (alignedBlock && alignedAct) {
            AccT acc0 = static_cast<AccT>(0);
            AccT acc1 = static_cast<AccT>(0);
            auto accumBlock = [&](uint4 hdr, uint32_t qh4, uint32_t qs4, long long kBase, AccT& targetAcc) {
                AccT dSc0, dMin0, dSc1, dMin1;
                qmmDecodeQ4KHeaderUint4<AccT>(hdr, pairIdx, s0, dSc0, dMin0, dSc1, dMin1);
                AccT a0, a1, a2, a3, b0, b1, b2, b3;
                qmmLoad4<ActT, AccT>(act + kBase + elem0, true, a0, a1, a2, a3);
                qmmLoad4<ActT, AccT>(act + kBase + elem1, true, b0, b1, b2, b3);
                const uint32_t h0 = qh4 >> s0;
                const uint32_t h1 = qh4 >> s1;
                const AccT dot0 = a0 * static_cast<AccT>((qs4 & 0x0Fu)         | ((h0 & 1u) << 4))
                                + a1 * static_cast<AccT>(((qs4 >> 8) & 0x0Fu)  | (((h0 >> 8) & 1u) << 4))
                                + a2 * static_cast<AccT>(((qs4 >> 16) & 0x0Fu) | (((h0 >> 16) & 1u) << 4))
                                + a3 * static_cast<AccT>(((qs4 >> 24) & 0x0Fu) | (((h0 >> 24) & 1u) << 4));
                const AccT sum0 = a0 + a1 + a2 + a3;
                const AccT dot1 = b0 * static_cast<AccT>(((qs4 >> 4) & 0x0Fu)  | ((h1 & 1u) << 4))
                                + b1 * static_cast<AccT>(((qs4 >> 12) & 0x0Fu) | (((h1 >> 8) & 1u) << 4))
                                + b2 * static_cast<AccT>(((qs4 >> 20) & 0x0Fu) | (((h1 >> 16) & 1u) << 4))
                                + b3 * static_cast<AccT>((qs4 >> 28)           | (((h1 >> 24) & 1u) << 4));
                const AccT sum1 = b0 + b1 + b2 + b3;
                targetAcc += (dSc0 * dot0 - dMin0 * sum0) + (dSc1 * dot1 - dMin1 * sum1);
            };

            long long b = warpId;
            constexpr long long kStep2 = 2 * WARPS_PER_BLOCK_QMM;
            for (; b + WARPS_PER_BLOCK_QMM < numBlocks; b += kStep2) {
                const uint8_t* blk0 = wRow + b * 176;
                const uint8_t* blk1 = blk0 + WARPS_PER_BLOCK_QMM * 176;
                const uint4 hdr0    = __ldg(reinterpret_cast<const uint4*>(blk0));
                const uint32_t qh0  = __ldcs(reinterpret_cast<const uint32_t*>(blk0 + qhOff));
                const uint32_t qs0  = __ldcs(reinterpret_cast<const uint32_t*>(blk0 + qsOff));
                const uint4 hdr1    = __ldg(reinterpret_cast<const uint4*>(blk1));
                const uint32_t qh1  = __ldcs(reinterpret_cast<const uint32_t*>(blk1 + qhOff));
                const uint32_t qs1  = __ldcs(reinterpret_cast<const uint32_t*>(blk1 + qsOff));
                accumBlock(hdr0, qh0, qs0, b * 256, acc0);
                accumBlock(hdr1, qh1, qs1, (b + WARPS_PER_BLOCK_QMM) * 256, acc1);
            }
            if (b < numBlocks) {
                const uint8_t* blk = wRow + b * 176;
                const uint4 hdr    = __ldg(reinterpret_cast<const uint4*>(blk));
                const uint32_t qh  = __ldcs(reinterpret_cast<const uint32_t*>(blk + qhOff));
                const uint32_t qs  = __ldcs(reinterpret_cast<const uint32_t*>(blk + qsOff));
                accumBlock(hdr, qh, qs, b * 256, acc0);
            }
            acc = acc0 + acc1;
        } else {
            for (long long b = warpId; b < numBlocks; b += WARPS_PER_BLOCK_QMM) {
                const uint8_t* block = wRow + b * 176;
                AccT dSc0, dMin0, dSc1, dMin1;
                uint32_t qs4, qh4 = 0;
                qmmLoadQ4KHeaderAndQs<AccT>(block, alignedBlock, pairIdx, s0, s1, qsOff,
                                            dSc0, dMin0, dSc1, dMin1, qs4);
                memcpy(&qh4, block + qhOff, sizeof(uint32_t));
                const uint32_t h0 = qh4 >> s0;
                const uint32_t h1 = qh4 >> s1;
                const long long kBase = b * 256;
                AccT a0, a1, a2, a3, b0, b1, b2, b3;
                qmmLoad4<ActT, AccT>(act + kBase + elem0, alignedAct, a0, a1, a2, a3);
                qmmLoad4<ActT, AccT>(act + kBase + elem1, alignedAct, b0, b1, b2, b3);
                const AccT dot0 = a0 * static_cast<AccT>((qs4 & 0x0Fu)         | ((h0 & 1u) << 4))
                                + a1 * static_cast<AccT>(((qs4 >> 8) & 0x0Fu)  | (((h0 >> 8) & 1u) << 4))
                                + a2 * static_cast<AccT>(((qs4 >> 16) & 0x0Fu) | (((h0 >> 16) & 1u) << 4))
                                + a3 * static_cast<AccT>(((qs4 >> 24) & 0x0Fu) | (((h0 >> 24) & 1u) << 4));
                const AccT sum0 = a0 + a1 + a2 + a3;
                const AccT dot1 = b0 * static_cast<AccT>(((qs4 >> 4) & 0x0Fu)  | ((h1 & 1u) << 4))
                                + b1 * static_cast<AccT>(((qs4 >> 12) & 0x0Fu) | (((h1 >> 8) & 1u) << 4))
                                + b2 * static_cast<AccT>(((qs4 >> 20) & 0x0Fu) | (((h1 >> 16) & 1u) << 4))
                                + b3 * static_cast<AccT>((qs4 >> 28)           | (((h1 >> 24) & 1u) << 4));
                const AccT sum1 = b0 + b1 + b2 + b3;
                acc += (dSc0 * dot0 - dMin0 * sum0) + (dSc1 * dot1 - dMin1 * sum1);
            }
        }

        const AccT warpSum = sd::device::warpReduceSum<AccT>(acc);
        __shared__ AccT warpPartials[WARPS_PER_BLOCK_QMM];
        if (laneId == 0) warpPartials[warpId] = warpSum;
        __syncthreads();
        if (threadIdx.x == 0) {
            AccT total = static_cast<AccT>(0);
#pragma unroll
            for (int w = 0; w < WARPS_PER_BLOCK_QMM; ++w) total += warpPartials[w];
            out[n] = static_cast<OutT>(total);
        }
    } else {
        const bool rowsAligned = ((reinterpret_cast<uintptr_t>(act) & 15u) == 0u) &&
                                 (((K * static_cast<long long>(sizeof(ActT))) & 15LL) == 0LL);
        __shared__ AccT warpPartials[BM][WARPS_PER_BLOCK_QMM];

        for (long long mBase = static_cast<long long>(blockIdx.y) * BM;
             mBase < M;
             mBase += static_cast<long long>(gridDim.y) * BM) {
            const ActT* actBase = act + mBase * K;
            const bool fullTile = (mBase + BM <= M);
            AccT acc[BM];
#pragma unroll
            for (int mi = 0; mi < BM; ++mi) acc[mi] = static_cast<AccT>(0);

            for (long long b = warpId; b < numBlocks; b += WARPS_PER_BLOCK_QMM) {
                const uint8_t* block = wRow + b * 176;
                AccT dSc0, dMin0, dSc1, dMin1;
                uint32_t qs4, qh4 = 0;
                qmmLoadQ4KHeaderAndQs<AccT>(block, alignedBlock, pairIdx, s0, s1, qsOff,
                                            dSc0, dMin0, dSc1, dMin1, qs4);
                if (alignedBlock) {
                    qh4 = __ldcs(reinterpret_cast<const uint32_t*>(block + qhOff));
                } else {
                    memcpy(&qh4, block + qhOff, sizeof(uint32_t));
                }
                const uint32_t h0 = qh4 >> s0;
                const uint32_t h1 = qh4 >> s1;
                const AccT w0_0 = dSc0 * static_cast<AccT>((qs4 & 0x0Fu)         | ((h0 & 1u) << 4)) - dMin0;
                const AccT w0_1 = dSc0 * static_cast<AccT>(((qs4 >> 8) & 0x0Fu)  | (((h0 >> 8) & 1u) << 4)) - dMin0;
                const AccT w0_2 = dSc0 * static_cast<AccT>(((qs4 >> 16) & 0x0Fu) | (((h0 >> 16) & 1u) << 4)) - dMin0;
                const AccT w0_3 = dSc0 * static_cast<AccT>(((qs4 >> 24) & 0x0Fu) | (((h0 >> 24) & 1u) << 4)) - dMin0;
                const AccT w1_0 = dSc1 * static_cast<AccT>(((qs4 >> 4) & 0x0Fu)  | ((h1 & 1u) << 4)) - dMin1;
                const AccT w1_1 = dSc1 * static_cast<AccT>(((qs4 >> 12) & 0x0Fu) | (((h1 >> 8) & 1u) << 4)) - dMin1;
                const AccT w1_2 = dSc1 * static_cast<AccT>(((qs4 >> 20) & 0x0Fu) | (((h1 >> 16) & 1u) << 4)) - dMin1;
                const AccT w1_3 = dSc1 * static_cast<AccT>((qs4 >> 28)           | (((h1 >> 24) & 1u) << 4)) - dMin1;

                const long long kBase = b * 256;
                if (fullTile) {
#pragma unroll
                    for (int mi = 0; mi < BM; ++mi) {
                        const ActT* row = actBase + static_cast<long long>(mi) * K + kBase;
                        AccT a0, a1, a2, a3, b0, b1, b2, b3;
                        qmmLoad4<ActT, AccT>(row + elem0, rowsAligned, a0, a1, a2, a3);
                        qmmLoad4<ActT, AccT>(row + elem1, rowsAligned, b0, b1, b2, b3);
                        acc[mi] += (a0 * w0_0 + a1 * w0_1 + a2 * w0_2 + a3 * w0_3)
                                 + (b0 * w1_0 + b1 * w1_1 + b2 * w1_2 + b3 * w1_3);
                    }
                } else {
#pragma unroll
                    for (int mi = 0; mi < BM; ++mi) {
                        if (mBase + mi < M) {
                            const ActT* row = actBase + static_cast<long long>(mi) * K + kBase;
                            AccT a0, a1, a2, a3, b0, b1, b2, b3;
                            qmmLoad4<ActT, AccT>(row + elem0, rowsAligned, a0, a1, a2, a3);
                            qmmLoad4<ActT, AccT>(row + elem1, rowsAligned, b0, b1, b2, b3);
                            acc[mi] += (a0 * w0_0 + a1 * w0_1 + a2 * w0_2 + a3 * w0_3)
                                     + (b0 * w1_0 + b1 * w1_1 + b2 * w1_2 + b3 * w1_3);
                        }
                    }
                }
            }

#pragma unroll
            for (int mi = 0; mi < BM; ++mi) {
                if (fullTile || mBase + mi < M) {
                    const AccT ws = sd::device::warpReduceSum<AccT>(acc[mi]);
                    if (laneId == 0) warpPartials[mi][warpId] = ws;
                }
            }
            __syncthreads();
            if (static_cast<int>(threadIdx.x) < BM) {
                const int mi = static_cast<int>(threadIdx.x);
                if (fullTile || mBase + mi < M) {
                    AccT total = static_cast<AccT>(0);
#pragma unroll
                    for (int w = 0; w < WARPS_PER_BLOCK_QMM; ++w) total += warpPartials[mi][w];
                    out[(mBase + mi) * N + n] = static_cast<OutT>(total);
                }
            }
            if (mBase + static_cast<long long>(gridDim.y) * BM < M) __syncthreads();
        }
    }
}

// ─── Q6_K fused dequant+dot kernel ───────────────────────────────────────────
// numBlocks = K / 256.  Block: BLOCK_SIZE_GGML_QMATMUL threads.

template <typename ActT, typename OutT, bool ExactSerialOrder>
SD_KERNEL static void ggmlQMatMulQ6KKernel(
    const ActT*    __restrict__ act,
    const uint8_t* __restrict__ wBytes,
    OutT*          __restrict__ out,
    long long M,
    long long N,
    long long K,
    long long numBlocks)
{
    long long n = (long long)blockIdx.x;
    if (n >= N) return;

    using AccT = kernelspec::DoubleOrFloat32AccT<ActT, OutT>;

    const uint8_t* wRow = wBytes + n * numBlocks * 210;
    int tid     = threadIdx.x;
    int nThreads = blockDim.x;
    constexpr int kSharedSize = ExactSerialOrder ? 256 : 32;
    __shared__ AccT sharedBuf[kSharedSize];

    // The rows m stride by gridDim.y (grid.y = min(M, maxGridDimY)); the trip count depends on blockIdx.y alone, so
    // every thread of the block runs the same iterations and reaches each barrier.
    for (long long m = (long long)blockIdx.y; m < M; m += gridDim.y) {
        const ActT* aRow = act + m * K;

        AccT acc = 0;

        for (long long b = 0; b < numBlocks; ++b) {
            const uint8_t* block   = wRow + b * 210;
            kernelspec::ggml::ScalarAccess access{block};

            long long kBase = b * 256;

            if constexpr (ExactSerialOrder) {
                // Parallel coalesced load + decode across threads; fold in exact ascending K order on tid == 0.
                for (int e = tid; e < 256; e += nThreads) {
                    const AccT wVal =
                        static_cast<AccT>(static_cast<float>(kernelspec::ggml::decode(access, GGML_QUANT_Q6_K, e)));
                    long long kIdx = kBase + e;
                    sharedBuf[e] = (kIdx < K) ? (static_cast<AccT>(aRow[kIdx]) * wVal) : static_cast<AccT>(0);
                }
                __syncthreads();
                if (tid == 0) {
                    for (int e = 0; e < 256; ++e) {
                        acc += sharedBuf[e];
                    }
                }
                __syncthreads();
            } else {
                for (int e = tid; e < 256; e += nThreads) {
                    const AccT wVal =
                        static_cast<AccT>(static_cast<float>(kernelspec::ggml::decode(access, GGML_QUANT_Q6_K, e)));
                    long long kIdx = kBase + e;
                    if (kIdx < K) {
                        acc += static_cast<AccT>(aRow[kIdx]) * wVal;
                    }
                }
            }
        }

        if constexpr (ExactSerialOrder) {
            if (tid == 0) {
                out[m * N + n] = static_cast<OutT>(acc);
            }
        } else {
            const AccT total = sd::device::blockReduceSum<AccT>(acc, sharedBuf);
            if (tid == 0) {
                out[m * N + n] = static_cast<OutT>(total);
            }
            __syncthreads();
        }
    }
}

// Fast multi-row warp-per-row Q6_K decode kernel (!ExactSerialOrder):
// WARPS_PER_BLOCK_QMM rows per block, 32 lanes per row, zero shared memory and zero __syncthreads().
// Matches GgmlBlockDecodeTemplates.h format 10 bit-for-bit:
//   256 elements / 210-byte super-block: ql[128], qh[64], scales[16] (int8), d (fp16 at 208).
// Streams packed weights ONCE per BM activation rows (2x-4x VRAM bandwidth reduction for
// continuous batching M=2..15).
// Coalesced Q6_K tail (scales[16] + d[2] = 18 bytes at offset 192, always 2-byte aligned when
// wBytes is 2-byte aligned since block stride is 210): lanes 0..8 each load one uint16_t via __ldg
// and broadcast across the warp with __shfl_sync + hardware __half2float for d.
template <typename AccT>
SD_DEVICE SD_INLINE void qmmLoadQ6KBlockMeta(
    const uint8_t* __restrict__ block,
    bool aligned2,
    int laneId,
    int is,
    AccT& dOut,
    int (&scH0)[4],
    int (&scH1)[4])
{
    if (aligned2) {
        const uint16_t* tail16 = reinterpret_cast<const uint16_t*>(block + 192);
        const unsigned int raw = (laneId < 9) ? static_cast<unsigned int>(__ldg(tail16 + laneId)) : 0u;
        const unsigned int dBits = __shfl_sync(0xFFFFFFFFu, raw, 8);
        dOut = static_cast<AccT>(__half2float(__ushort_as_half(static_cast<unsigned short>(dBits))));
        const int shift = is * 8;
        const unsigned int p0 = __shfl_sync(0xFFFFFFFFu, raw, 0);
        const unsigned int p1 = __shfl_sync(0xFFFFFFFFu, raw, 1);
        const unsigned int p2 = __shfl_sync(0xFFFFFFFFu, raw, 2);
        const unsigned int p3 = __shfl_sync(0xFFFFFFFFu, raw, 3);
        const unsigned int p4 = __shfl_sync(0xFFFFFFFFu, raw, 4);
        const unsigned int p5 = __shfl_sync(0xFFFFFFFFu, raw, 5);
        const unsigned int p6 = __shfl_sync(0xFFFFFFFFu, raw, 6);
        const unsigned int p7 = __shfl_sync(0xFFFFFFFFu, raw, 7);
        scH0[0] = static_cast<int>(static_cast<int8_t>((p0 >> shift) & 0xFFu));
        scH0[1] = static_cast<int>(static_cast<int8_t>((p1 >> shift) & 0xFFu));
        scH0[2] = static_cast<int>(static_cast<int8_t>((p2 >> shift) & 0xFFu));
        scH0[3] = static_cast<int>(static_cast<int8_t>((p3 >> shift) & 0xFFu));
        scH1[0] = static_cast<int>(static_cast<int8_t>((p4 >> shift) & 0xFFu));
        scH1[1] = static_cast<int>(static_cast<int8_t>((p5 >> shift) & 0xFFu));
        scH1[2] = static_cast<int>(static_cast<int8_t>((p6 >> shift) & 0xFFu));
        scH1[3] = static_cast<int>(static_cast<int8_t>((p7 >> shift) & 0xFFu));
    } else {
        kernelspec::ggml::ScalarAccess access{block};
        dOut = static_cast<AccT>(static_cast<float>(access.half(208)));
        scH0[0] = static_cast<int>(static_cast<int8_t>(__ldg(block + 192 + is)));
        scH0[1] = static_cast<int>(static_cast<int8_t>(__ldg(block + 194 + is)));
        scH0[2] = static_cast<int>(static_cast<int8_t>(__ldg(block + 196 + is)));
        scH0[3] = static_cast<int>(static_cast<int8_t>(__ldg(block + 198 + is)));
        scH1[0] = static_cast<int>(static_cast<int8_t>(__ldg(block + 200 + is)));
        scH1[1] = static_cast<int>(static_cast<int8_t>(__ldg(block + 202 + is)));
        scH1[2] = static_cast<int>(static_cast<int8_t>(__ldg(block + 204 + is)));
        scH1[3] = static_cast<int>(static_cast<int8_t>(__ldg(block + 206 + is)));
    }
}

template <typename ActT, typename AccT>
SD_DEVICE SD_INLINE AccT qmmLoadAct1(const ActT* __restrict__ ptr) {
    if constexpr (std::is_same<ActT, float>::value) {
        return static_cast<AccT>(__ldg(ptr));
    } else if constexpr (std::is_same<ActT, float16>::value) {
        const unsigned short bits = __ldg(reinterpret_cast<const unsigned short*>(ptr));
        return static_cast<AccT>(__half2float(__ushort_as_half(bits)));
    } else if constexpr (std::is_same<ActT, bfloat16>::value) {
        const unsigned short bits = __ldg(reinterpret_cast<const unsigned short*>(ptr));
        return static_cast<AccT>(__uint_as_float(static_cast<unsigned int>(bits) << 16));
    } else {
        return static_cast<AccT>(*ptr);
    }
}

template <typename ActT, typename AccT>
SD_DEVICE SD_INLINE void qmmLoadAct2(const ActT* __restrict__ ptr, AccT& a0, AccT& a1) {
    if constexpr (std::is_same<ActT, float16>::value) {
        const uint32_t bits = __ldg(reinterpret_cast<const uint32_t*>(ptr));
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&bits));
        a0 = static_cast<AccT>(f.x);
        a1 = static_cast<AccT>(f.y);
    } else if constexpr (std::is_same<ActT, bfloat16>::value) {
        const uint32_t bits = __ldg(reinterpret_cast<const uint32_t*>(ptr));
        a0 = static_cast<AccT>(__uint_as_float((bits & 0xFFFFu) << 16));
        a1 = static_cast<AccT>(__uint_as_float(bits & 0xFFFF0000u));
    } else if constexpr (std::is_same<ActT, float>::value) {
        const float2 f = __ldg(reinterpret_cast<const float2*>(ptr));
        a0 = static_cast<AccT>(f.x);
        a1 = static_cast<AccT>(f.y);
    } else {
        a0 = static_cast<AccT>(ptr[0]);
        a1 = static_cast<AccT>(ptr[1]);
    }
}

template <typename ActT, typename AccT>
SD_DEVICE SD_INLINE void qmmLoadAct4(const ActT* __restrict__ ptr,
                                     AccT& a0, AccT& a1, AccT& a2, AccT& a3) {
    if constexpr (std::is_same<ActT, float16>::value) {
        const uint2 bits = __ldg(reinterpret_cast<const uint2*>(ptr));
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&bits.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&bits.y));
        a0 = static_cast<AccT>(f0.x);
        a1 = static_cast<AccT>(f0.y);
        a2 = static_cast<AccT>(f1.x);
        a3 = static_cast<AccT>(f1.y);
    } else if constexpr (std::is_same<ActT, bfloat16>::value) {
        const uint2 bits = __ldg(reinterpret_cast<const uint2*>(ptr));
        a0 = static_cast<AccT>(__uint_as_float((bits.x & 0xFFFFu) << 16));
        a1 = static_cast<AccT>(__uint_as_float(bits.x & 0xFFFF0000u));
        a2 = static_cast<AccT>(__uint_as_float((bits.y & 0xFFFFu) << 16));
        a3 = static_cast<AccT>(__uint_as_float(bits.y & 0xFFFF0000u));
    } else if constexpr (std::is_same<ActT, float>::value) {
        const float4 f = __ldg(reinterpret_cast<const float4*>(ptr));
        a0 = static_cast<AccT>(f.x);
        a1 = static_cast<AccT>(f.y);
        a2 = static_cast<AccT>(f.z);
        a3 = static_cast<AccT>(f.w);
    } else {
        a0 = static_cast<AccT>(ptr[0]);
        a1 = static_cast<AccT>(ptr[1]);
        a2 = static_cast<AccT>(ptr[2]);
        a3 = static_cast<AccT>(ptr[3]);
    }
}

template <bool Aligned4>
SD_DEVICE SD_INLINE uint32_t qmmLoadU32FromU16Aligned(const uint8_t* __restrict__ ptr) {
    if constexpr (Aligned4) {
        return __ldg(reinterpret_cast<const uint32_t*>(ptr));
    } else {
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ptr);
        const uint32_t lo = static_cast<uint32_t>(__ldg(p16));
        const uint32_t hi = static_cast<uint32_t>(__ldg(p16 + 1));
        return lo | (hi << 16);
    }
}

// Quarter-pair Q6_K metadata decoder from an already-prefetched tail16 raw register
// (lanes 0..8 hold uint16_t scales[16]+d[2]). Separating the load from the shuffles lets
// the 4-block unrolled loop issue all 4 blocks' ql/qh/tail loads before any warp sync.
template <typename AccT>
SD_DEVICE SD_INLINE void qmmDecodeQ6KMetaQPairFromRaw(
    unsigned int raw,
    int halfIdx,
    int qPair,
    int is,
    AccT& dsLo,
    AccT& dsHi)
{
    const unsigned int dBits = __shfl_sync(0xFFFFFFFFu, raw, 8);
    const AccT d = static_cast<AccT>(__half2float(__ushort_as_half(static_cast<unsigned short>(dBits))));
    const int scWordIdx = halfIdx * 4 + qPair;
    const unsigned int scLoPair = __shfl_sync(0xFFFFFFFFu, raw, scWordIdx);
    const unsigned int scHiPair = __shfl_sync(0xFFFFFFFFu, raw, scWordIdx + 2);
    const int shift = is * 8;
    const int scLo = static_cast<int>(static_cast<int8_t>((scLoPair >> shift) & 0xFFu));
    const int scHi = static_cast<int>(static_cast<int8_t>((scHiPair >> shift) & 0xFFu));
    dsLo = d * static_cast<AccT>(scLo);
    dsHi = d * static_cast<AccT>(scHi);
}

// Quarter-pair Q6_K metadata loader: lanes 0..8 load scales[16]+d[2] as uint16_t, then each lane
// shuffles only d and the 2 scales for its (halfIdx, qPair) quarter pair (3 shuffles vs 5/9).
template <typename AccT>
SD_DEVICE SD_INLINE void qmmLoadQ6KBlockMetaQPair(
    const uint8_t* __restrict__ block,
    int laneId,
    int halfIdx,
    int qPair,
    int is,
    AccT& dsLo,
    AccT& dsHi)
{
    const uint16_t* tail16 = reinterpret_cast<const uint16_t*>(block + 192);
    const unsigned int raw = (laneId < 9) ? static_cast<unsigned int>(__ldg(tail16 + laneId)) : 0u;
    qmmDecodeQ6KMetaQPairFromRaw<AccT>(raw, halfIdx, qPair, is, dsLo, dsHi);
}

// Half-lane Q6_K metadata loader: lanes 0..8 load scales[16]+d[2] as uint16_t, then each lane
// shuffles only d and the 4 scales for its own 128-element half (5 shuffles vs 9).
template <typename AccT>
SD_DEVICE SD_INLINE void qmmLoadQ6KBlockMetaHalf(
    const uint8_t* __restrict__ block,
    int laneId,
    int halfIdx,
    int is,
    AccT& dOut,
    int& sc0, int& sc1, int& sc2, int& sc3)
{
    const uint16_t* tail16 = reinterpret_cast<const uint16_t*>(block + 192);
    const unsigned int raw = (laneId < 9) ? static_cast<unsigned int>(__ldg(tail16 + laneId)) : 0u;
    const unsigned int dBits = __shfl_sync(0xFFFFFFFFu, raw, 8);
    dOut = static_cast<AccT>(__half2float(__ushort_as_half(static_cast<unsigned short>(dBits))));
    const int scBase = halfIdx * 4;
    const int shift = is * 8;
    sc0 = static_cast<int>(static_cast<int8_t>((__shfl_sync(0xFFFFFFFFu, raw, scBase + 0) >> shift) & 0xFFu));
    sc1 = static_cast<int>(static_cast<int8_t>((__shfl_sync(0xFFFFFFFFu, raw, scBase + 1) >> shift) & 0xFFu));
    sc2 = static_cast<int>(static_cast<int8_t>((__shfl_sync(0xFFFFFFFFu, raw, scBase + 2) >> shift) & 0xFFu));
    sc3 = static_cast<int>(static_cast<int8_t>((__shfl_sync(0xFFFFFFFFu, raw, scBase + 3) >> shift) & 0xFFu));
}

template <typename ActT, typename OutT, int BM>
SD_KERNEL __launch_bounds__(WARPS_PER_BLOCK_QMM * 32, BM <= 1 ? 8 : (BM <= 4 ? 6 : 4)) static void ggmlQMatMulQ6KWarpKernel(
    const ActT*    __restrict__ act,
    const uint8_t* __restrict__ wBytes,
    OutT*          __restrict__ out,
    long long M,
    long long N,
    long long K,
    long long numBlocks)   // K / 256
{
    using AccT = kernelspec::DoubleOrFloat32AccT<ActT, OutT>;

    const int warpId = static_cast<int>(threadIdx.x) >> 5;
    const int laneId = static_cast<int>(threadIdx.x) & 31;
    const long long n = static_cast<long long>(blockIdx.x) * WARPS_PER_BLOCK_QMM + warpId;
    if (n >= N) return;

    const int is = laneId >> 4;  // 0 for lanes 0..15, 1 for lanes 16..31 (used by multi-row path)
    const long long rowByteOff = n * numBlocks * 210LL;
    const uint8_t* wRow = wBytes + rowByteOff;
    const bool aligned2 = ((reinterpret_cast<uintptr_t>(wBytes) & 1u) == 0);
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(wBytes) & 15u) == 0);
    const bool alignedActVec4 = ((reinterpret_cast<uintptr_t>(act) & (sizeof(ActT) * 4 - 1)) == 0);

    // M == 1 vectorized decode fast path: software-pipelined 128-bit LDG.128 bulk staging of
    // 4 consecutive Q6_K super-blocks (840 bytes -> at most 54 aligned uint4s = 2 LDG.128/lane)
    // into a 896B/warp shared-memory buffer, overlapped with 1-cycle LDS consumption and zero
    // __shfl_sync barriers or divergent predicates. Drops 24 unaligned LDG.8/16/32 per quad to
    // 2 coalesced 128-bit LDG.128 and lowers register pressure to <=64 regs (8 CTAs/SM).
    if constexpr (BM == 1) {
        __shared__ alignas(16) uint4 sQ6WarpBuf[WARPS_PER_BLOCK_QMM][56];
        if (M == 1 && blockIdx.y == 0 && aligned2 && alignedActVec4) {
            const int halfIdx   = laneId >> 4;        // 0..1
            const int qPair     = (laneId >> 3) & 1;  // 0 -> q0/q2, 1 -> q1/q3
            const int chunk     = laneId & 7;         // 0..7
            const int isQPair   = chunk >> 2;         // 0 for l0 in 0..12, 1 for l0 in 16..28
            const int l0        = chunk * 4;          // 0, 4, ..., 28
            const int qlOff     = halfIdx * 64 + qPair * 32 + l0;
            const int qhOff     = 128 + halfIdx * 32 + l0;
            const int scLoOff   = 192 + halfIdx * 8 + qPair * 2 + isQPair;
            const int scHiOff   = scLoOff + 4;
            const int actOff    = halfIdx * 128 + qPair * 32 + l0;
            const int qhShiftLo = qPair * 2;
            const int qhShiftHi = qhShiftLo + 4;

            auto accumQ6Block = [&](uint16_t dBits, int8_t scLo, int8_t scHi, uint32_t ql4, uint32_t qh4,
                                    long long kBase, AccT& acc) {
                const AccT d = static_cast<AccT>(__half2float(__ushort_as_half(dBits)));
                const AccT dsLo = d * static_cast<AccT>(static_cast<int>(scLo));
                const AccT dsHi = d * static_cast<AccT>(static_cast<int>(scHi));
                const long long aBase = kBase + actOff;
                AccT x0, x1, x2, x3;
                qmmLoadAct4<ActT, AccT>(act + aBase, x0, x1, x2, x3);
                const uint32_t qlB0 = ql4 & 0xFFu;
                const uint32_t qlB1 = (ql4 >> 8) & 0xFFu;
                const uint32_t qlB2 = (ql4 >> 16) & 0xFFu;
                const uint32_t qlB3 = ql4 >> 24;
                const uint32_t qhB0 = qh4 & 0xFFu;
                const uint32_t qhB1 = (qh4 >> 8) & 0xFFu;
                const uint32_t qhB2 = (qh4 >> 16) & 0xFFu;
                const uint32_t qhB3 = qh4 >> 24;
                const AccT xSumLo = (x0 + x1) + (x2 + x3);
                const AccT sumLo =
                    static_cast<AccT>((qlB0 & 0xFu) | (((qhB0 >> qhShiftLo) & 3u) << 4)) * x0 +
                    static_cast<AccT>((qlB1 & 0xFu) | (((qhB1 >> qhShiftLo) & 3u) << 4)) * x1 +
                    static_cast<AccT>((qlB2 & 0xFu) | (((qhB2 >> qhShiftLo) & 3u) << 4)) * x2 +
                    static_cast<AccT>((qlB3 & 0xFu) | (((qhB3 >> qhShiftLo) & 3u) << 4)) * x3 -
                    static_cast<AccT>(32.0f) * xSumLo;
                acc += dsLo * sumLo;

                qmmLoadAct4<ActT, AccT>(act + aBase + 64, x0, x1, x2, x3);
                const AccT xSumHi = (x0 + x1) + (x2 + x3);
                const AccT sumHi =
                    static_cast<AccT>((qlB0 >> 4) | (((qhB0 >> qhShiftHi) & 3u) << 4)) * x0 +
                    static_cast<AccT>((qlB1 >> 4) | (((qhB1 >> qhShiftHi) & 3u) << 4)) * x1 +
                    static_cast<AccT>((qlB2 >> 4) | (((qhB2 >> qhShiftHi) & 3u) << 4)) * x2 +
                    static_cast<AccT>((qlB3 >> 4) | (((qhB3 >> qhShiftHi) & 3u) << 4)) * x3 -
                    static_cast<AccT>(32.0f) * xSumHi;
                acc += dsHi * sumHi;
            };

            auto loadSmemU32 = [](const uint8_t* p) -> uint32_t {
                if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
                    return *reinterpret_cast<const uint32_t*>(p);
                }
                const uint16_t lo = *reinterpret_cast<const uint16_t*>(p);
                const uint16_t hi = *reinterpret_cast<const uint16_t*>(p + 2);
                return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
            };
            auto accumQ6SmemBlock = [&](const uint8_t* sBlk, long long kBase, AccT& acc) {
                const uint32_t ql = loadSmemU32(sBlk + qlOff);
                const uint32_t qh = loadSmemU32(sBlk + qhOff);
                const int8_t scLo = *reinterpret_cast<const int8_t*>(sBlk + scLoOff);
                const int8_t scHi = *reinterpret_cast<const int8_t*>(sBlk + scHiOff);
                const uint16_t dBits = *reinterpret_cast<const uint16_t*>(sBlk + 208);
                accumQ6Block(dBits, scLo, scHi, ql, qh, kBase, acc);
            };

            AccT acc0 = static_cast<AccT>(0);
            AccT acc1 = static_cast<AccT>(0);
            AccT acc2 = static_cast<AccT>(0);
            AccT acc3 = static_cast<AccT>(0);
            long long b = 0;

            if (aligned16 && numBlocks >= 4) {
                const long long totalWeightBytes = N * numBlocks * 210LL;
                long long quadLimitB = numBlocks - 4;
                if (rowByteOff + quadLimitB * 210LL + 864LL > totalWeightBytes) {
                    quadLimitB -= 4;
                }
                if (quadLimitB >= 0) {
                    uint4* warpSmem = sQ6WarpBuf[warpId];
                    auto loadQuad16 = [&](long long bIdx, uint4& v0, uint4& v1, int& lead) {
                        const uintptr_t raw = reinterpret_cast<uintptr_t>(wRow + bIdx * 210LL);
                        lead = static_cast<int>(raw & 15u);
                        const uint4* src = reinterpret_cast<const uint4*>(raw & ~static_cast<uintptr_t>(15u));
                        v0 = __ldg(src + laneId);
                        if (laneId < 22) {
                            v1 = __ldg(src + 32 + laneId);
                        }
                    };
                    uint4 curV0, curV1;
                    int curLead = 0;
                    loadQuad16(0, curV0, curV1, curLead);
                    for (; b <= quadLimitB; b += 4) {
                        warpSmem[laneId] = curV0;
                        if (laneId < 22) {
                            warpSmem[32 + laneId] = curV1;
                        }
                        __syncwarp();
                        const int lead = curLead;
                        const long long kBase = b * 256LL;
                        if (b + 4 <= quadLimitB) {
                            loadQuad16(b + 4, curV0, curV1, curLead);
                        }
                        const uint8_t* sBlk = reinterpret_cast<const uint8_t*>(warpSmem) + lead;
                        accumQ6SmemBlock(sBlk,       kBase,       acc0);
                        accumQ6SmemBlock(sBlk + 210, kBase + 256, acc1);
                        accumQ6SmemBlock(sBlk + 420, kBase + 512, acc2);
                        accumQ6SmemBlock(sBlk + 630, kBase + 768, acc3);
                        __syncwarp();
                    }
                }
            }
            for (; b < numBlocks; ++b) {
                const uint8_t* blk = wRow + b * 210;
                const uint32_t ql = qmmLoadU32FromU16Aligned<false>(blk + qlOff);
                const uint32_t qh = qmmLoadU32FromU16Aligned<false>(blk + qhOff);
                const int8_t scLo = __ldg(reinterpret_cast<const int8_t*>(blk + scLoOff));
                const int8_t scHi = __ldg(reinterpret_cast<const int8_t*>(blk + scHiOff));
                const uint16_t dBits = __ldg(reinterpret_cast<const uint16_t*>(blk + 208));
                accumQ6Block(dBits, scLo, scHi, ql, qh, b * 256, acc0);
            }
            const AccT sum = sd::device::warpReduceSum<AccT>((acc0 + acc1) + (acc2 + acc3));
            if (laneId == 0) {
                out[n] = static_cast<OutT>(sum);
            }
            return;
        }
    } else {
        // Round 155A: SMEM-staged 128-bit LDG.128 bulk fetch for Q6_K BM=2..8 (speculative verify M=K+1).
        __shared__ alignas(16) uint4 sQ6WarpBuf[WARPS_PER_BLOCK_QMM][56];
        const bool rowsAlignedVec4 = alignedActVec4 &&
                                     (((K * static_cast<long long>(sizeof(ActT))) & 7LL) == 0LL);
        if (aligned2 && rowsAlignedVec4 && aligned16 && numBlocks >= 4) {
            const int halfIdx   = laneId >> 4;
            const int qPair     = (laneId >> 3) & 1;
            const int chunk     = laneId & 7;
            const int isQPair   = chunk >> 2;
            const int l0        = chunk * 4;
            const int qlOff     = halfIdx * 64 + qPair * 32 + l0;
            const int qhOff     = 128 + halfIdx * 32 + l0;
            const int scLoOff   = 192 + halfIdx * 8 + qPair * 2 + isQPair;
            const int scHiOff   = scLoOff + 4;
            const int actOff    = halfIdx * 128 + qPair * 32 + l0;
            const int qhShiftLo = qPair * 2;
            const int qhShiftHi = qhShiftLo + 4;

            auto loadSmemU32 = [](const uint8_t* p) -> uint32_t {
                if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
                    return *reinterpret_cast<const uint32_t*>(p);
                }
                const uint16_t lo = *reinterpret_cast<const uint16_t*>(p);
                const uint16_t hi = *reinterpret_cast<const uint16_t*>(p + 2);
                return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
            };

            const long long totalWeightBytes = N * numBlocks * 210LL;
            long long quadLimitB = numBlocks - 4;
            if (rowByteOff + quadLimitB * 210LL + 864LL > totalWeightBytes) {
                quadLimitB -= 4;
            }

            for (long long mBase = static_cast<long long>(blockIdx.y) * BM;
                 mBase < M;
                 mBase += static_cast<long long>(gridDim.y) * BM) {
                const bool fullTile = (mBase + BM <= M);
                const ActT* aBase0 = act + mBase * K;
                AccT acc[BM];
#pragma unroll
                for (int mi = 0; mi < BM; ++mi) {
                    acc[mi] = static_cast<AccT>(0);
                }

                // Round 161 + Round 164: Split low/high nibble passes, pre-scale wLo0..3 / wHi0..3 ONCE
                // before the BM loop (frees dsLo/dsHi regs & eliminates 2*BM muls), and step pLo/pHi += K.
                auto accumQ6BlockMulti = [&](uint16_t dBits, int8_t scLo, int8_t scHi,
                                             uint32_t ql4, uint32_t qh4, long long kBase) {
                    const AccT d = static_cast<AccT>(__half2float(__ushort_as_half(dBits)));
                    const AccT dsLo = d * static_cast<AccT>(static_cast<int>(scLo));
                    const AccT dsHi = d * static_cast<AccT>(static_cast<int>(scHi));
                    const uint32_t qlB0 = ql4 & 0xFFu;
                    const uint32_t qlB1 = (ql4 >> 8) & 0xFFu;
                    const uint32_t qlB2 = (ql4 >> 16) & 0xFFu;
                    const uint32_t qlB3 = ql4 >> 24;
                    const uint32_t qhB0 = qh4 & 0xFFu;
                    const uint32_t qhB1 = (qh4 >> 8) & 0xFFu;
                    const uint32_t qhB2 = (qh4 >> 16) & 0xFFu;
                    const uint32_t qhB3 = qh4 >> 24;
                    const long long aBase = kBase + actOff;
                    {
                        const AccT wLo0 = dsLo * static_cast<AccT>(static_cast<int>((qlB0 & 0xFu) | (((qhB0 >> qhShiftLo) & 3u) << 4)) - 32);
                        const AccT wLo1 = dsLo * static_cast<AccT>(static_cast<int>((qlB1 & 0xFu) | (((qhB1 >> qhShiftLo) & 3u) << 4)) - 32);
                        const AccT wLo2 = dsLo * static_cast<AccT>(static_cast<int>((qlB2 & 0xFu) | (((qhB2 >> qhShiftLo) & 3u) << 4)) - 32);
                        const AccT wLo3 = dsLo * static_cast<AccT>(static_cast<int>((qlB3 & 0xFu) | (((qhB3 >> qhShiftLo) & 3u) << 4)) - 32);
#pragma unroll
                        for (int mi = 0; mi < BM; ++mi) {
                            if (fullTile || (mBase + mi < M)) {
                                AccT x0, x1, x2, x3;
                                qmmLoadAct4<ActT, AccT>(aBase0 + mi * K + aBase, x0, x1, x2, x3);
                                acc[mi] += wLo0 * x0 + wLo1 * x1 + wLo2 * x2 + wLo3 * x3;
                            }
                        }
                    }
                    {
                        const AccT wHi0 = dsHi * static_cast<AccT>(static_cast<int>((qlB0 >> 4) | (((qhB0 >> qhShiftHi) & 3u) << 4)) - 32);
                        const AccT wHi1 = dsHi * static_cast<AccT>(static_cast<int>((qlB1 >> 4) | (((qhB1 >> qhShiftHi) & 3u) << 4)) - 32);
                        const AccT wHi2 = dsHi * static_cast<AccT>(static_cast<int>((qlB2 >> 4) | (((qhB2 >> qhShiftHi) & 3u) << 4)) - 32);
                        const AccT wHi3 = dsHi * static_cast<AccT>(static_cast<int>((qlB3 >> 4) | (((qhB3 >> qhShiftHi) & 3u) << 4)) - 32);
#pragma unroll
                        for (int mi = 0; mi < BM; ++mi) {
                            if (fullTile || (mBase + mi < M)) {
                                AccT x0, x1, x2, x3;
                                qmmLoadAct4<ActT, AccT>(aBase0 + mi * K + aBase + 64, x0, x1, x2, x3);
                                acc[mi] += wHi0 * x0 + wHi1 * x1 + wHi2 * x2 + wHi3 * x3;
                            }
                        }
                    }
                };

                auto accumQ6SmemBlockMulti = [&](const uint8_t* sBlk, long long kBase) {
                    const uint32_t ql = loadSmemU32(sBlk + qlOff);
                    const uint32_t qh = loadSmemU32(sBlk + qhOff);
                    const int8_t scLo = *reinterpret_cast<const int8_t*>(sBlk + scLoOff);
                    const int8_t scHi = *reinterpret_cast<const int8_t*>(sBlk + scHiOff);
                    const uint16_t dBits = *reinterpret_cast<const uint16_t*>(sBlk + 208);
                    accumQ6BlockMulti(dBits, scLo, scHi, ql, qh, kBase);
                };

                long long b = 0;
                if (quadLimitB >= 0) {
                    uint4* warpSmem = sQ6WarpBuf[warpId];
                    auto loadQuad16 = [&](long long bIdx, uint4& v0, uint4& v1, int& lead) {
                        const uintptr_t raw = reinterpret_cast<uintptr_t>(wRow + bIdx * 210LL);
                        lead = static_cast<int>(raw & 15u);
                        const uint4* src = reinterpret_cast<const uint4*>(raw & ~static_cast<uintptr_t>(15u));
                        v0 = __ldg(src + laneId);
                        if (laneId < 22) {
                            v1 = __ldg(src + 32 + laneId);
                        }
                    };
                    uint4 curV0, curV1;
                    int curLead = 0;
                    loadQuad16(0, curV0, curV1, curLead);
                    for (; b <= quadLimitB; b += 4) {
                        warpSmem[laneId] = curV0;
                        if (laneId < 22) {
                            warpSmem[32 + laneId] = curV1;
                        }
                        __syncwarp();
                        const int lead = curLead;
                        const long long kBase = b * 256LL;
                        if (b + 4 <= quadLimitB) {
                            loadQuad16(b + 4, curV0, curV1, curLead);
                        }
                        const uint8_t* sBlk = reinterpret_cast<const uint8_t*>(warpSmem) + lead;
                        accumQ6SmemBlockMulti(sBlk,       kBase);
                        accumQ6SmemBlockMulti(sBlk + 210, kBase + 256);
                        accumQ6SmemBlockMulti(sBlk + 420, kBase + 512);
                        accumQ6SmemBlockMulti(sBlk + 630, kBase + 768);
                        __syncwarp();
                    }
                }
                for (; b < numBlocks; ++b) {
                    const uint8_t* blk = wRow + b * 210;
                    const uint32_t ql = qmmLoadU32FromU16Aligned<false>(blk + qlOff);
                    const uint32_t qh = qmmLoadU32FromU16Aligned<false>(blk + qhOff);
                    const int8_t scLo = __ldg(reinterpret_cast<const int8_t*>(blk + scLoOff));
                    const int8_t scHi = __ldg(reinterpret_cast<const int8_t*>(blk + scHiOff));
                    const uint16_t dBits = __ldg(reinterpret_cast<const uint16_t*>(blk + 208));
                    accumQ6BlockMulti(dBits, scLo, scHi, ql, qh, b * 256);
                }
#pragma unroll
                for (int mi = 0; mi < BM; ++mi) {
                    if (fullTile || (mBase + mi < M)) {
                        const AccT sum = sd::device::warpReduceSum<AccT>(acc[mi]);
                        if (laneId == 0) {
                            out[(mBase + mi) * N + n] = static_cast<OutT>(sum);
                        }
                    }
                }
            }
            return;
        }
    }

    for (long long mBase = static_cast<long long>(blockIdx.y) * BM;
         mBase < M;
         mBase += static_cast<long long>(gridDim.y) * BM) {
        const ActT* aRows[BM];
        bool validRow[BM];
        AccT acc[BM];
#pragma unroll
        for (int mi = 0; mi < BM; ++mi) {
            const long long m = mBase + mi;
            validRow[mi] = (m < M);
            aRows[mi] = validRow[mi] ? (act + m * K) : act;
            acc[mi] = static_cast<AccT>(0);
        }

        for (long long b = 0; b < numBlocks; ++b) {
            const uint8_t* block = wRow + b * 210;
            kernelspec::ggml::ScalarAccess access{block};
            const AccT d = static_cast<AccT>(static_cast<float>(access.half(208)));
            const long long kBase = b * 256;

            AccT blockSum[BM];
#pragma unroll
            for (int mi = 0; mi < BM; ++mi) {
                blockSum[mi] = static_cast<AccT>(0);
            }

#pragma unroll
            for (int halfIdx = 0; halfIdx < 2; ++halfIdx) {
                const uint8_t ql0 = block[halfIdx * 64 + laneId];
                const uint8_t ql1 = block[halfIdx * 64 + 32 + laneId];
                const uint8_t qh  = block[128 + halfIdx * 32 + laneId];
                const int scBase  = 192 + halfIdx * 8 + is;
                const int sc0 = static_cast<int>(static_cast<int8_t>(block[scBase]));
                const int sc1 = static_cast<int>(static_cast<int8_t>(block[scBase + 2]));
                const int sc2 = static_cast<int>(static_cast<int8_t>(block[scBase + 4]));
                const int sc3 = static_cast<int>(static_cast<int8_t>(block[scBase + 6]));

                const AccT w0 = static_cast<AccT>(sc0 * ((static_cast<int>(ql0 & 0xF) | (static_cast<int>(qh & 3) << 4)) - 32));
                const AccT w1 = static_cast<AccT>(sc1 * ((static_cast<int>(ql1 & 0xF) | (static_cast<int>((qh >> 2) & 3) << 4)) - 32));
                const AccT w2 = static_cast<AccT>(sc2 * ((static_cast<int>(ql0 >> 4)  | (static_cast<int>((qh >> 4) & 3) << 4)) - 32));
                const AccT w3 = static_cast<AccT>(sc3 * ((static_cast<int>(ql1 >> 4)  | (static_cast<int>((qh >> 6) & 3) << 4)) - 32));

                const long long hBase = kBase + halfIdx * 128 + laneId;
#pragma unroll
                for (int mi = 0; mi < BM; ++mi) {
                    if (validRow[mi]) {
                        const ActT* aRow = aRows[mi];
                        blockSum[mi] += w0 * static_cast<AccT>(aRow[hBase]) +
                                        w1 * static_cast<AccT>(aRow[hBase + 32]) +
                                        w2 * static_cast<AccT>(aRow[hBase + 64]) +
                                        w3 * static_cast<AccT>(aRow[hBase + 96]);
                    }
                }
            }
#pragma unroll
            for (int mi = 0; mi < BM; ++mi) {
                if (validRow[mi]) {
                    acc[mi] += d * blockSum[mi];
                }
            }
        }

#pragma unroll
        for (int mi = 0; mi < BM; ++mi) {
            if (validRow[mi]) {
                const AccT sum = sd::device::warpReduceSum<AccT>(acc[mi]);
                if (laneId == 0) {
                    out[(mBase + mi) * N + n] = static_cast<OutT>(sum);
                }
            }
        }
    }
}

// 4-warp-per-row K-split Q6_K decode kernel for M == 1 with small N (<= 2048):
// Round 161: Upgraded from 15 uncoalesced byte/half global loads per block to software-pipelined
// 128-bit LDG.128 warp-SMEM staging (contiguous per-warp K slices: 4-block quads + 1-block uint4
// staging) + 4-elem-per-lane vectorized qmmLoadAct4 + __launch_bounds__(128, 8).
template <typename ActT, typename OutT>
SD_KERNEL __launch_bounds__(WARPS_PER_BLOCK_QMM * 32, 8) static void ggmlQMatMulQ6KSplitKKernel(
    const ActT*    __restrict__ act,
    const uint8_t* __restrict__ wBytes,
    OutT*          __restrict__ out,
    long long N,
    long long K,
    long long numBlocks)
{
    using AccT = kernelspec::DoubleOrFloat32AccT<ActT, OutT>;

    const long long n = static_cast<long long>(blockIdx.x);
    if (n >= N) return;
    const int warpId = static_cast<int>(threadIdx.x) >> 5;
    const int laneId = static_cast<int>(threadIdx.x) & 31;
    const long long rowByteOff = n * numBlocks * 210LL;
    const uint8_t* wRow = wBytes + rowByteOff;
    const bool aligned2 = ((reinterpret_cast<uintptr_t>(wBytes) & 1u) == 0);
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(wBytes) & 15u) == 0);
    const bool alignedActVec4 = ((reinterpret_cast<uintptr_t>(act) & (sizeof(ActT) * 4 - 1)) == 0);

    __shared__ alignas(16) uint4 sQ6WarpBuf[WARPS_PER_BLOCK_QMM][56];
    __shared__ AccT warpPartials[WARPS_PER_BLOCK_QMM];

    AccT acc = static_cast<AccT>(0);
    if (aligned2 && alignedActVec4) {
        const int halfIdx   = laneId >> 4;        // 0..1
        const int qPair     = (laneId >> 3) & 1;  // 0 -> q0/q2, 1 -> q1/q3
        const int chunk     = laneId & 7;         // 0..7
        const int isQPair   = chunk >> 2;         // 0 for l0 in 0..12, 1 for l0 in 16..28
        const int l0        = chunk * 4;          // 0, 4, ..., 28
        const int qlOff     = halfIdx * 64 + qPair * 32 + l0;
        const int qhOff     = 128 + halfIdx * 32 + l0;
        const int scLoOff   = 192 + halfIdx * 8 + qPair * 2 + isQPair;
        const int scHiOff   = scLoOff + 4;
        const int actOff    = halfIdx * 128 + qPair * 32 + l0;
        const int qhShiftLo = qPair * 2;
        const int qhShiftHi = qhShiftLo + 4;

        auto accumQ6Block = [&](uint16_t dBits, int8_t scLo, int8_t scHi, uint32_t ql4, uint32_t qh4,
                                long long kBase, AccT& targetAcc) {
            const AccT d = static_cast<AccT>(__half2float(__ushort_as_half(dBits)));
            const AccT dsLo = d * static_cast<AccT>(static_cast<int>(scLo));
            const AccT dsHi = d * static_cast<AccT>(static_cast<int>(scHi));
            const long long aBase = kBase + actOff;
            AccT x0, x1, x2, x3;
            qmmLoadAct4<ActT, AccT>(act + aBase, x0, x1, x2, x3);
            const uint32_t qlB0 = ql4 & 0xFFu;
            const uint32_t qlB1 = (ql4 >> 8) & 0xFFu;
            const uint32_t qlB2 = (ql4 >> 16) & 0xFFu;
            const uint32_t qlB3 = ql4 >> 24;
            const uint32_t qhB0 = qh4 & 0xFFu;
            const uint32_t qhB1 = (qh4 >> 8) & 0xFFu;
            const uint32_t qhB2 = (qh4 >> 16) & 0xFFu;
            const uint32_t qhB3 = qh4 >> 24;
            const AccT xSumLo = (x0 + x1) + (x2 + x3);
            const AccT sumLo =
                static_cast<AccT>((qlB0 & 0xFu) | (((qhB0 >> qhShiftLo) & 3u) << 4)) * x0 +
                static_cast<AccT>((qlB1 & 0xFu) | (((qhB1 >> qhShiftLo) & 3u) << 4)) * x1 +
                static_cast<AccT>((qlB2 & 0xFu) | (((qhB2 >> qhShiftLo) & 3u) << 4)) * x2 +
                static_cast<AccT>((qlB3 & 0xFu) | (((qhB3 >> qhShiftLo) & 3u) << 4)) * x3 -
                static_cast<AccT>(32.0f) * xSumLo;
            targetAcc += dsLo * sumLo;

            qmmLoadAct4<ActT, AccT>(act + aBase + 64, x0, x1, x2, x3);
            const AccT xSumHi = (x0 + x1) + (x2 + x3);
            const AccT sumHi =
                static_cast<AccT>((qlB0 >> 4) | (((qhB0 >> qhShiftHi) & 3u) << 4)) * x0 +
                static_cast<AccT>((qlB1 >> 4) | (((qhB1 >> qhShiftHi) & 3u) << 4)) * x1 +
                static_cast<AccT>((qlB2 >> 4) | (((qhB2 >> qhShiftHi) & 3u) << 4)) * x2 +
                static_cast<AccT>((qlB3 >> 4) | (((qhB3 >> qhShiftHi) & 3u) << 4)) * x3 -
                static_cast<AccT>(32.0f) * xSumHi;
            targetAcc += dsHi * sumHi;
        };

        auto loadSmemU32 = [](const uint8_t* p) -> uint32_t {
            if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
                return *reinterpret_cast<const uint32_t*>(p);
            }
            const uint16_t lo = *reinterpret_cast<const uint16_t*>(p);
            const uint16_t hi = *reinterpret_cast<const uint16_t*>(p + 2);
            return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
        };
        auto accumQ6SmemBlock = [&](const uint8_t* sBlk, long long kBase, AccT& targetAcc) {
            const uint32_t ql = loadSmemU32(sBlk + qlOff);
            const uint32_t qh = loadSmemU32(sBlk + qhOff);
            const int8_t scLo = *reinterpret_cast<const int8_t*>(sBlk + scLoOff);
            const int8_t scHi = *reinterpret_cast<const int8_t*>(sBlk + scHiOff);
            const uint16_t dBits = *reinterpret_cast<const uint16_t*>(sBlk + 208);
            accumQ6Block(dBits, scLo, scHi, ql, qh, kBase, targetAcc);
        };

        const long long bStart = (numBlocks * warpId) / WARPS_PER_BLOCK_QMM;
        const long long bEnd   = (numBlocks * (warpId + 1)) / WARPS_PER_BLOCK_QMM;
        const long long totalWeightBytes = N * numBlocks * 210LL;
        uint4* warpSmem = sQ6WarpBuf[warpId];

        AccT acc0 = static_cast<AccT>(0);
        AccT acc1 = static_cast<AccT>(0);
        AccT acc2 = static_cast<AccT>(0);
        AccT acc3 = static_cast<AccT>(0);
        long long b = bStart;

        if (aligned16 && bEnd - bStart >= 4) {
            long long quadLimitB = bEnd - 4;
            while (quadLimitB >= bStart && rowByteOff + quadLimitB * 210LL + 864LL > totalWeightBytes) {
                quadLimitB -= 4;
            }
            if (quadLimitB >= bStart) {
                auto loadQuad16 = [&](long long bIdx, uint4& v0, uint4& v1, int& lead) {
                    const uintptr_t raw = reinterpret_cast<uintptr_t>(wRow + bIdx * 210LL);
                    lead = static_cast<int>(raw & 15u);
                    const uint4* src = reinterpret_cast<const uint4*>(raw & ~static_cast<uintptr_t>(15u));
                    v0 = __ldg(src + laneId);
                    if (laneId < 22) {
                        v1 = __ldg(src + 32 + laneId);
                    }
                };
                uint4 curV0, curV1;
                int curLead = 0;
                loadQuad16(b, curV0, curV1, curLead);
                for (; b <= quadLimitB; b += 4) {
                    warpSmem[laneId] = curV0;
                    if (laneId < 22) {
                        warpSmem[32 + laneId] = curV1;
                    }
                    __syncwarp();
                    const int lead = curLead;
                    const long long kBase = b * 256LL;
                    if (b + 4 <= quadLimitB) {
                        loadQuad16(b + 4, curV0, curV1, curLead);
                    }
                    const uint8_t* sBlk = reinterpret_cast<const uint8_t*>(warpSmem) + lead;
                    accumQ6SmemBlock(sBlk,       kBase,       acc0);
                    accumQ6SmemBlock(sBlk + 210, kBase + 256, acc1);
                    accumQ6SmemBlock(sBlk + 420, kBase + 512, acc2);
                    accumQ6SmemBlock(sBlk + 630, kBase + 768, acc3);
                    __syncwarp();
                }
            }
        }
        for (; b < bEnd; ++b) {
            if (aligned16 && rowByteOff + b * 210LL + 240LL <= totalWeightBytes) {
                const uintptr_t raw = reinterpret_cast<uintptr_t>(wRow + b * 210LL);
                const int lead = static_cast<int>(raw & 15u);
                const uint4* src = reinterpret_cast<const uint4*>(raw & ~static_cast<uintptr_t>(15u));
                if (laneId < 15) {
                    warpSmem[laneId] = __ldg(src + laneId);
                }
                __syncwarp();
                const uint8_t* sBlk = reinterpret_cast<const uint8_t*>(warpSmem) + lead;
                accumQ6SmemBlock(sBlk, b * 256LL, acc0);
                __syncwarp();
            } else {
                const uint8_t* blk = wRow + b * 210LL;
                const uint32_t ql = qmmLoadU32FromU16Aligned<false>(blk + qlOff);
                const uint32_t qh = qmmLoadU32FromU16Aligned<false>(blk + qhOff);
                const int8_t scLo = __ldg(reinterpret_cast<const int8_t*>(blk + scLoOff));
                const int8_t scHi = __ldg(reinterpret_cast<const int8_t*>(blk + scHiOff));
                const uint16_t dBits = __ldg(reinterpret_cast<const uint16_t*>(blk + 208));
                accumQ6Block(dBits, scLo, scHi, ql, qh, b * 256LL, acc0);
            }
        }
        acc = (acc0 + acc1) + (acc2 + acc3);
    } else {
        const int is = laneId >> 4;
        for (long long b = warpId; b < numBlocks; b += WARPS_PER_BLOCK_QMM) {
            const uint8_t* block = wRow + b * 210;
            kernelspec::ggml::ScalarAccess access{block};
            const AccT d = static_cast<AccT>(static_cast<float>(access.half(208)));
            const long long kBase = b * 256;
            AccT blockSum = static_cast<AccT>(0);
#pragma unroll
            for (int halfIdx = 0; halfIdx < 2; ++halfIdx) {
                const uint8_t ql0 = __ldg(block + halfIdx * 64 + laneId);
                const uint8_t ql1 = __ldg(block + halfIdx * 64 + 32 + laneId);
                const uint8_t qh  = __ldg(block + 128 + halfIdx * 32 + laneId);
                const int scBase  = 192 + halfIdx * 8 + is;
                const int sc0 = static_cast<int>(static_cast<int8_t>(__ldg(block + scBase)));
                const int sc1 = static_cast<int>(static_cast<int8_t>(__ldg(block + scBase + 2)));
                const int sc2 = static_cast<int>(static_cast<int8_t>(__ldg(block + scBase + 4)));
                const int sc3 = static_cast<int>(static_cast<int8_t>(__ldg(block + scBase + 6)));

                const AccT w0 = static_cast<AccT>(sc0 * ((static_cast<int>(ql0 & 0xF) | (static_cast<int>(qh & 3) << 4)) - 32));
                const AccT w1 = static_cast<AccT>(sc1 * ((static_cast<int>(ql1 & 0xF) | (static_cast<int>((qh >> 2) & 3) << 4)) - 32));
                const AccT w2 = static_cast<AccT>(sc2 * ((static_cast<int>(ql0 >> 4)  | (static_cast<int>((qh >> 4) & 3) << 4)) - 32));
                const AccT w3 = static_cast<AccT>(sc3 * ((static_cast<int>(ql1 >> 4)  | (static_cast<int>((qh >> 6) & 3) << 4)) - 32));

                const long long hBase = kBase + halfIdx * 128 + laneId;
                blockSum += w0 * static_cast<AccT>(act[hBase]) +
                            w1 * static_cast<AccT>(act[hBase + 32]) +
                            w2 * static_cast<AccT>(act[hBase + 64]) +
                            w3 * static_cast<AccT>(act[hBase + 96]);
            }
            acc += d * blockSum;
        }
    }

    const AccT warpSum = sd::device::warpReduceSum<AccT>(acc);
    if (laneId == 0) warpPartials[warpId] = warpSum;
    __syncthreads();
    if (threadIdx.x == 0) {
        AccT total = static_cast<AccT>(0);
#pragma unroll
        for (int w = 0; w < WARPS_PER_BLOCK_QMM; ++w) total += warpPartials[w];
        out[n] = static_cast<OutT>(total);
    }
}

// ─── Q3_K warp-per-row & K-split fused dequant+dot kernels (Round 150) ──────
// Block size: 110 bytes for 256 elements (hmask[32], qs[64], scales[12], d[2]).
// 4-group x 8-lane vectorized layout: each lane owns 4 contiguous elements in 2 adjacent
// 32-elem groups (g0, g1), sharing 1 scale per 4-elem group (2 scales/lane vs 8),
// 1 uint32 hm4 + 1 uint32 qs4 from LDG.128 warp-staged SMEM (4 blocks = 440 B in <=28 LDG.128),
// and 2 vectorized qmmLoad4 activation loads.
template <typename ActT, typename AccT>
SD_DEVICE SD_INLINE AccT qmmAccumQ3KBlockSmem(
    const uint8_t* __restrict__ sBlk,
    const ActT*    __restrict__ aRow,
    long long kBase,
    bool alignedAct,
    int sub, int halfIdx,
    int g0, int g1, int qsOff,
    int qShift0, int qShift1,
    int elem0, int elem1)
{
    const AccT d = static_cast<AccT>(qmmReadSmemHalf(sBlk + 108));
    const uint32_t hm4 = qmmReadSmemU32(sBlk + sub * 4);
    const uint32_t qs4 = qmmReadSmemU32(sBlk + qsOff);

    const int s0 = (g0 << 1) | halfIdx;
    const int s1 = (g1 << 1) | halfIdx;
    const int sc0 = (((static_cast<int>(sBlk[96 + (s0 & 7)]) >> (4 * (s0 >> 3))) & 15)
                   | (((static_cast<int>(sBlk[104 + (s0 & 3)]) >> (2 * (s0 >> 2))) & 3) << 4)) - 32;
    const int sc1 = (((static_cast<int>(sBlk[96 + (s1 & 7)]) >> (4 * (s1 >> 3))) & 15)
                   | (((static_cast<int>(sBlk[104 + (s1 & 3)]) >> (2 * (s1 >> 2))) & 3) << 4)) - 32;

    AccT a0, a1, a2, a3, b0, b1, b2, b3;
    qmmLoad4<ActT, AccT>(aRow + kBase + elem0, alignedAct, a0, a1, a2, a3);
    qmmLoad4<ActT, AccT>(aRow + kBase + elem1, alignedAct, b0, b1, b2, b3);

    const int q0_0 = static_cast<int>((qs4 >> qShift0) & 3u)        - (((hm4 >> g0) & 1u) ? 0 : 4);
    const int q0_1 = static_cast<int>((qs4 >> (8 + qShift0)) & 3u)  - (((hm4 >> (8 + g0)) & 1u) ? 0 : 4);
    const int q0_2 = static_cast<int>((qs4 >> (16 + qShift0)) & 3u) - (((hm4 >> (16 + g0)) & 1u) ? 0 : 4);
    const int q0_3 = static_cast<int>((qs4 >> (24 + qShift0)) & 3u) - (((hm4 >> (24 + g0)) & 1u) ? 0 : 4);

    const int q1_0 = static_cast<int>((qs4 >> qShift1) & 3u)        - (((hm4 >> g1) & 1u) ? 0 : 4);
    const int q1_1 = static_cast<int>((qs4 >> (8 + qShift1)) & 3u)  - (((hm4 >> (8 + g1)) & 1u) ? 0 : 4);
    const int q1_2 = static_cast<int>((qs4 >> (16 + qShift1)) & 3u) - (((hm4 >> (16 + g1)) & 1u) ? 0 : 4);
    const int q1_3 = static_cast<int>((qs4 >> (24 + qShift1)) & 3u) - (((hm4 >> (24 + g1)) & 1u) ? 0 : 4);

    const AccT dot0 = a0 * static_cast<AccT>(q0_0) + a1 * static_cast<AccT>(q0_1)
                    + a2 * static_cast<AccT>(q0_2) + a3 * static_cast<AccT>(q0_3);
    const AccT dot1 = b0 * static_cast<AccT>(q1_0) + b1 * static_cast<AccT>(q1_1)
                    + b2 * static_cast<AccT>(q1_2) + b3 * static_cast<AccT>(q1_3);
    return (d * static_cast<AccT>(sc0)) * dot0 + (d * static_cast<AccT>(sc1)) * dot1;
}

template <typename ActT, typename OutT, int BM>
SD_KERNEL __launch_bounds__(WARPS_PER_BLOCK_QMM * 32, 8) static void ggmlQMatMulQ3KWarpKernel(
    const ActT*    __restrict__ act,
    const uint8_t* __restrict__ wBytes,
    OutT*          __restrict__ out,
    long long M,
    long long N,
    long long K,
    long long numBlocks)   // K / 256
{
    using AccT = kernelspec::DoubleOrFloat32AccT<ActT, OutT>;

    const int warpId = static_cast<int>(threadIdx.x) >> 5;
    const int laneId = static_cast<int>(threadIdx.x) & 31;
    const long long n = static_cast<long long>(blockIdx.x) * WARPS_PER_BLOCK_QMM + warpId;
    if (n >= N) return;

    const int pair    = laneId >> 3;   // 0..3
    const int sub     = laneId & 7;    // 0..7
    const int halfIdx = sub >> 2;      // 0..1
    const int g0      = pair * 2;
    const int g1      = g0 + 1;
    const int qsOff   = ((pair < 2) ? 32 : 64) + sub * 4;
    const int qShift0 = (pair & 1) * 4;
    const int qShift1 = qShift0 + 2;
    const int elem0   = g0 * 32 + sub * 4;
    const int elem1   = g1 * 32 + sub * 4;
    const uint8_t* wRow = wBytes + n * numBlocks * 110;
    const bool alignedAct = ((reinterpret_cast<uintptr_t>(act) & 15u) == 0);

    if constexpr (BM == 1) {
        if (M == 1) {
            __shared__ __align__(16) uint4 sQ3WarpBuf[WARPS_PER_BLOCK_QMM][29];
            AccT acc0 = static_cast<AccT>(0);
            AccT acc1 = static_cast<AccT>(0);
            AccT acc2 = static_cast<AccT>(0);
            AccT acc3 = static_cast<AccT>(0);
            long long b = 0;
            for (; b + 3 < numBlocks; b += 4) {
                const uint8_t* sRaw = qmmStageRawBytes(sQ3WarpBuf[warpId], wRow + b * 110, 440, laneId);
                const long long kBase = b * 256;
                acc0 += qmmAccumQ3KBlockSmem<ActT, AccT>(sRaw,       act, kBase,       alignedAct, sub, halfIdx, g0, g1, qsOff, qShift0, qShift1, elem0, elem1);
                acc1 += qmmAccumQ3KBlockSmem<ActT, AccT>(sRaw + 110, act, kBase + 256, alignedAct, sub, halfIdx, g0, g1, qsOff, qShift0, qShift1, elem0, elem1);
                acc2 += qmmAccumQ3KBlockSmem<ActT, AccT>(sRaw + 220, act, kBase + 512, alignedAct, sub, halfIdx, g0, g1, qsOff, qShift0, qShift1, elem0, elem1);
                acc3 += qmmAccumQ3KBlockSmem<ActT, AccT>(sRaw + 330, act, kBase + 768, alignedAct, sub, halfIdx, g0, g1, qsOff, qShift0, qShift1, elem0, elem1);
                __syncwarp();
            }
            for (; b < numBlocks; ++b) {
                const uint8_t* sRaw = qmmStageRawBytes(sQ3WarpBuf[warpId], wRow + b * 110, 110, laneId);
                acc0 += qmmAccumQ3KBlockSmem<ActT, AccT>(sRaw, act, b * 256, alignedAct, sub, halfIdx, g0, g1, qsOff, qShift0, qShift1, elem0, elem1);
                __syncwarp();
            }
            const AccT sum = sd::device::warpReduceSum<AccT>((acc0 + acc1) + (acc2 + acc3));
            if (laneId == 0) {
                out[n] = static_cast<OutT>(sum);
            }
            return;
        }
    }

    __shared__ __align__(16) uint4 sQ3TileBuf[WARPS_PER_BLOCK_QMM][9];
    for (long long mBase = static_cast<long long>(blockIdx.y) * BM;
         mBase < M;
         mBase += static_cast<long long>(gridDim.y) * BM) {
        const ActT* aRows[BM];
        bool validRow[BM];
        AccT acc[BM];
#pragma unroll
        for (int mi = 0; mi < BM; ++mi) {
            const long long m = mBase + mi;
            validRow[mi] = (m < M);
            aRows[mi] = validRow[mi] ? (act + m * K) : act;
            acc[mi] = static_cast<AccT>(0);
        }

        for (long long b = 0; b < numBlocks; ++b) {
            const uint8_t* sBlk = qmmStageRawBytes(sQ3TileBuf[warpId], wRow + b * 110, 110, laneId);
            const AccT d = static_cast<AccT>(qmmReadSmemHalf(sBlk + 108));
            const uint32_t hm4 = qmmReadSmemU32(sBlk + sub * 4);
            const uint32_t qs4 = qmmReadSmemU32(sBlk + qsOff);

            const int s0 = (g0 << 1) | halfIdx;
            const int s1 = (g1 << 1) | halfIdx;
            const int sc0 = (((static_cast<int>(sBlk[96 + (s0 & 7)]) >> (4 * (s0 >> 3))) & 15)
                           | (((static_cast<int>(sBlk[104 + (s0 & 3)]) >> (2 * (s0 >> 2))) & 3) << 4)) - 32;
            const int sc1 = (((static_cast<int>(sBlk[96 + (s1 & 7)]) >> (4 * (s1 >> 3))) & 15)
                           | (((static_cast<int>(sBlk[104 + (s1 & 3)]) >> (2 * (s1 >> 2))) & 3) << 4)) - 32;
            const AccT ds0 = d * static_cast<AccT>(sc0);
            const AccT ds1 = d * static_cast<AccT>(sc1);

            const AccT w0_0 = ds0 * static_cast<AccT>(static_cast<int>((qs4 >> qShift0) & 3u)        - (((hm4 >> g0) & 1u) ? 0 : 4));
            const AccT w0_1 = ds0 * static_cast<AccT>(static_cast<int>((qs4 >> (8 + qShift0)) & 3u)  - (((hm4 >> (8 + g0)) & 1u) ? 0 : 4));
            const AccT w0_2 = ds0 * static_cast<AccT>(static_cast<int>((qs4 >> (16 + qShift0)) & 3u) - (((hm4 >> (16 + g0)) & 1u) ? 0 : 4));
            const AccT w0_3 = ds0 * static_cast<AccT>(static_cast<int>((qs4 >> (24 + qShift0)) & 3u) - (((hm4 >> (24 + g0)) & 1u) ? 0 : 4));
            const AccT w1_0 = ds1 * static_cast<AccT>(static_cast<int>((qs4 >> qShift1) & 3u)        - (((hm4 >> g1) & 1u) ? 0 : 4));
            const AccT w1_1 = ds1 * static_cast<AccT>(static_cast<int>((qs4 >> (8 + qShift1)) & 3u)  - (((hm4 >> (8 + g1)) & 1u) ? 0 : 4));
            const AccT w1_2 = ds1 * static_cast<AccT>(static_cast<int>((qs4 >> (16 + qShift1)) & 3u) - (((hm4 >> (16 + g1)) & 1u) ? 0 : 4));
            const AccT w1_3 = ds1 * static_cast<AccT>(static_cast<int>((qs4 >> (24 + qShift1)) & 3u) - (((hm4 >> (24 + g1)) & 1u) ? 0 : 4));
            __syncwarp();

            const long long k0 = b * 256 + elem0;
            const long long k1 = b * 256 + elem1;
#pragma unroll
            for (int mi = 0; mi < BM; ++mi) {
                if (validRow[mi]) {
                    const ActT* aRow = aRows[mi];
                    AccT a0, a1, a2, a3, b0, b1, b2, b3;
                    qmmLoad4<ActT, AccT>(aRow + k0, alignedAct, a0, a1, a2, a3);
                    qmmLoad4<ActT, AccT>(aRow + k1, alignedAct, b0, b1, b2, b3);
                    acc[mi] += (a0 * w0_0 + a1 * w0_1 + a2 * w0_2 + a3 * w0_3)
                             + (b0 * w1_0 + b1 * w1_1 + b2 * w1_2 + b3 * w1_3);
                }
            }
        }

#pragma unroll
        for (int mi = 0; mi < BM; ++mi) {
            if (validRow[mi]) {
                const AccT sum = sd::device::warpReduceSum<AccT>(acc[mi]);
                if (laneId == 0) {
                    out[(mBase + mi) * N + n] = static_cast<OutT>(sum);
                }
            }
        }
    }
}

template <typename ActT, typename OutT>
SD_KERNEL __launch_bounds__(128, 6) static void ggmlQMatMulQ3KSplitKKernel(
    const ActT*    __restrict__ act,
    const uint8_t* __restrict__ wBytes,
    OutT*          __restrict__ out,
    long long N,
    long long K,
    long long numBlocks)
{
    using AccT = kernelspec::DoubleOrFloat32AccT<ActT, OutT>;

    const long long n = static_cast<long long>(blockIdx.x);
    if (n >= N) return;
    const int warpId = static_cast<int>(threadIdx.x) >> 5;
    const int laneId = static_cast<int>(threadIdx.x) & 31;

    const int pair    = laneId >> 3;
    const int sub     = laneId & 7;
    const int halfIdx = sub >> 2;
    const int g0      = pair * 2;
    const int g1      = g0 + 1;
    const int qsOff   = ((pair < 2) ? 32 : 64) + sub * 4;
    const int qShift0 = (pair & 1) * 4;
    const int qShift1 = qShift0 + 2;
    const int elem0   = g0 * 32 + sub * 4;
    const int elem1   = g1 * 32 + sub * 4;
    const uint8_t* wRow = wBytes + n * numBlocks * 110;
    const bool alignedAct = ((reinterpret_cast<uintptr_t>(act) & 15u) == 0);

    __shared__ __align__(16) uint4 sQ3SplitBuf[WARPS_PER_BLOCK_QMM][29];
    const long long numChunks4 = numBlocks >> 2;
    AccT acc0 = static_cast<AccT>(0);
    AccT acc1 = static_cast<AccT>(0);
    AccT acc2 = static_cast<AccT>(0);
    AccT acc3 = static_cast<AccT>(0);
    for (long long c = warpId; c < numChunks4; c += WARPS_PER_BLOCK_QMM) {
        const long long bBase = c << 2;
        const uint8_t* sRaw = qmmStageRawBytes(sQ3SplitBuf[warpId], wRow + bBase * 110, 440, laneId);
        const long long kBase = bBase * 256;
        acc0 += qmmAccumQ3KBlockSmem<ActT, AccT>(sRaw,       act, kBase,       alignedAct, sub, halfIdx, g0, g1, qsOff, qShift0, qShift1, elem0, elem1);
        acc1 += qmmAccumQ3KBlockSmem<ActT, AccT>(sRaw + 110, act, kBase + 256, alignedAct, sub, halfIdx, g0, g1, qsOff, qShift0, qShift1, elem0, elem1);
        acc2 += qmmAccumQ3KBlockSmem<ActT, AccT>(sRaw + 220, act, kBase + 512, alignedAct, sub, halfIdx, g0, g1, qsOff, qShift0, qShift1, elem0, elem1);
        acc3 += qmmAccumQ3KBlockSmem<ActT, AccT>(sRaw + 330, act, kBase + 768, alignedAct, sub, halfIdx, g0, g1, qsOff, qShift0, qShift1, elem0, elem1);
        __syncwarp();
    }
    AccT acc = (acc0 + acc1) + (acc2 + acc3);
    if (warpId == 0) {
        for (long long b = numChunks4 << 2; b < numBlocks; ++b) {
            const uint8_t* sRaw = qmmStageRawBytes(sQ3SplitBuf[0], wRow + b * 110, 110, laneId);
            acc += qmmAccumQ3KBlockSmem<ActT, AccT>(sRaw, act, b * 256, alignedAct, sub, halfIdx, g0, g1, qsOff, qShift0, qShift1, elem0, elem1);
            __syncwarp();
        }
    }

    const AccT warpSum = sd::device::warpReduceSum<AccT>(acc);
    __shared__ AccT warpPartials[WARPS_PER_BLOCK_QMM];
    if (laneId == 0) warpPartials[warpId] = warpSum;
    __syncthreads();
    if (threadIdx.x == 0) {
        AccT total = static_cast<AccT>(0);
#pragma unroll
        for (int w = 0; w < WARPS_PER_BLOCK_QMM; ++w) total += warpPartials[w];
        out[n] = static_cast<OutT>(total);
    }
}

// ─── Q2_K warp-per-row & K-split fused dequant+dot kernels (Round 150) ──────
// Block size: 84 bytes for 256 elements (scales[16], qs[64], d[2], dmin[2]).
// 4-block LDG.128 warp staging (336 B = 21 x 16B) + 4-elem/lane qmmLoad4 activation loads.
template <typename ActT, typename AccT>
SD_DEVICE SD_INLINE AccT qmmAccumQ2KBlockSmem(
    const uint8_t* __restrict__ sBlk,
    const ActT*    __restrict__ aRow,
    long long kBase,
    bool alignedAct,
    int halfIdx, int g0, int g1,
    int qsOff, int qShift0, int qShift1,
    int elem0, int elem1)
{
    const AccT d    = static_cast<AccT>(qmmReadSmemHalf(sBlk + 80));
    const AccT dmin = static_cast<AccT>(qmmReadSmemHalf(sBlk + 82));
    const uint32_t qs4 = qmmReadSmemU32(sBlk + qsOff);

    const uint8_t sc0 = sBlk[(g0 << 1) | halfIdx];
    const uint8_t sc1 = sBlk[(g1 << 1) | halfIdx];

    AccT a0, a1, a2, a3, b0, b1, b2, b3;
    qmmLoad4<ActT, AccT>(aRow + kBase + elem0, alignedAct, a0, a1, a2, a3);
    qmmLoad4<ActT, AccT>(aRow + kBase + elem1, alignedAct, b0, b1, b2, b3);

    const AccT dot0 = a0 * static_cast<AccT>((qs4 >> qShift0) & 3u)
                    + a1 * static_cast<AccT>((qs4 >> (8 + qShift0)) & 3u)
                    + a2 * static_cast<AccT>((qs4 >> (16 + qShift0)) & 3u)
                    + a3 * static_cast<AccT>((qs4 >> (24 + qShift0)) & 3u);
    const AccT sum0 = a0 + a1 + a2 + a3;

    const AccT dot1 = b0 * static_cast<AccT>((qs4 >> qShift1) & 3u)
                    + b1 * static_cast<AccT>((qs4 >> (8 + qShift1)) & 3u)
                    + b2 * static_cast<AccT>((qs4 >> (16 + qShift1)) & 3u)
                    + b3 * static_cast<AccT>((qs4 >> (24 + qShift1)) & 3u);
    const AccT sum1 = b0 + b1 + b2 + b3;

    return ((d * static_cast<AccT>(sc0 & 15)) * dot0 - (dmin * static_cast<AccT>(sc0 >> 4)) * sum0)
         + ((d * static_cast<AccT>(sc1 & 15)) * dot1 - (dmin * static_cast<AccT>(sc1 >> 4)) * sum1);
}

template <typename ActT, typename OutT, int BM>
SD_KERNEL __launch_bounds__(WARPS_PER_BLOCK_QMM * 32, 8) static void ggmlQMatMulQ2KWarpKernel(
    const ActT*    __restrict__ act,
    const uint8_t* __restrict__ wBytes,
    OutT*          __restrict__ out,
    long long M,
    long long N,
    long long K,
    long long numBlocks)   // K / 256
{
    using AccT = kernelspec::DoubleOrFloat32AccT<ActT, OutT>;

    const int warpId = static_cast<int>(threadIdx.x) >> 5;
    const int laneId = static_cast<int>(threadIdx.x) & 31;
    const long long n = static_cast<long long>(blockIdx.x) * WARPS_PER_BLOCK_QMM + warpId;
    if (n >= N) return;

    const int pair    = laneId >> 3;
    const int sub     = laneId & 7;
    const int halfIdx = sub >> 2;
    const int g0      = pair * 2;
    const int g1      = g0 + 1;
    const int qsOff   = ((pair < 2) ? 16 : 48) + sub * 4;
    const int qShift0 = (pair & 1) * 4;
    const int qShift1 = qShift0 + 2;
    const int elem0   = g0 * 32 + sub * 4;
    const int elem1   = g1 * 32 + sub * 4;
    const uint8_t* wRow = wBytes + n * numBlocks * 84;
    const bool alignedAct = ((reinterpret_cast<uintptr_t>(act) & 15u) == 0);

    if constexpr (BM == 1) {
        if (M == 1) {
            __shared__ __align__(16) uint4 sQ2WarpBuf[WARPS_PER_BLOCK_QMM][22];
            AccT acc0 = static_cast<AccT>(0);
            AccT acc1 = static_cast<AccT>(0);
            AccT acc2 = static_cast<AccT>(0);
            AccT acc3 = static_cast<AccT>(0);
            long long b = 0;
            for (; b + 3 < numBlocks; b += 4) {
                const uint8_t* sRaw = qmmStageRawBytes(sQ2WarpBuf[warpId], wRow + b * 84, 336, laneId);
                const long long kBase = b * 256;
                acc0 += qmmAccumQ2KBlockSmem<ActT, AccT>(sRaw,       act, kBase,       alignedAct, halfIdx, g0, g1, qsOff, qShift0, qShift1, elem0, elem1);
                acc1 += qmmAccumQ2KBlockSmem<ActT, AccT>(sRaw + 84,  act, kBase + 256, alignedAct, halfIdx, g0, g1, qsOff, qShift0, qShift1, elem0, elem1);
                acc2 += qmmAccumQ2KBlockSmem<ActT, AccT>(sRaw + 168, act, kBase + 512, alignedAct, halfIdx, g0, g1, qsOff, qShift0, qShift1, elem0, elem1);
                acc3 += qmmAccumQ2KBlockSmem<ActT, AccT>(sRaw + 252, act, kBase + 768, alignedAct, halfIdx, g0, g1, qsOff, qShift0, qShift1, elem0, elem1);
                __syncwarp();
            }
            for (; b < numBlocks; ++b) {
                const uint8_t* sRaw = qmmStageRawBytes(sQ2WarpBuf[warpId], wRow + b * 84, 84, laneId);
                acc0 += qmmAccumQ2KBlockSmem<ActT, AccT>(sRaw, act, b * 256, alignedAct, halfIdx, g0, g1, qsOff, qShift0, qShift1, elem0, elem1);
                __syncwarp();
            }
            const AccT sum = sd::device::warpReduceSum<AccT>((acc0 + acc1) + (acc2 + acc3));
            if (laneId == 0) {
                out[n] = static_cast<OutT>(sum);
            }
            return;
        }
    }

    __shared__ __align__(16) uint4 sQ2TileBuf[WARPS_PER_BLOCK_QMM][7];
    for (long long mBase = static_cast<long long>(blockIdx.y) * BM;
         mBase < M;
         mBase += static_cast<long long>(gridDim.y) * BM) {
        const ActT* aRows[BM];
        bool validRow[BM];
        AccT acc[BM];
#pragma unroll
        for (int mi = 0; mi < BM; ++mi) {
            const long long m = mBase + mi;
            validRow[mi] = (m < M);
            aRows[mi] = validRow[mi] ? (act + m * K) : act;
            acc[mi] = static_cast<AccT>(0);
        }

        for (long long b = 0; b < numBlocks; ++b) {
            const uint8_t* sBlk = qmmStageRawBytes(sQ2TileBuf[warpId], wRow + b * 84, 84, laneId);
            const AccT d    = static_cast<AccT>(qmmReadSmemHalf(sBlk + 80));
            const AccT dmin = static_cast<AccT>(qmmReadSmemHalf(sBlk + 82));
            const uint32_t qs4 = qmmReadSmemU32(sBlk + qsOff);
            const uint8_t sc0 = sBlk[(g0 << 1) | halfIdx];
            const uint8_t sc1 = sBlk[(g1 << 1) | halfIdx];
            const AccT dSc0 = d * static_cast<AccT>(sc0 & 15);
            const AccT dMn0 = dmin * static_cast<AccT>(sc0 >> 4);
            const AccT dSc1 = d * static_cast<AccT>(sc1 & 15);
            const AccT dMn1 = dmin * static_cast<AccT>(sc1 >> 4);

            const AccT w0_0 = dSc0 * static_cast<AccT>((qs4 >> qShift0) & 3u)        - dMn0;
            const AccT w0_1 = dSc0 * static_cast<AccT>((qs4 >> (8 + qShift0)) & 3u)  - dMn0;
            const AccT w0_2 = dSc0 * static_cast<AccT>((qs4 >> (16 + qShift0)) & 3u) - dMn0;
            const AccT w0_3 = dSc0 * static_cast<AccT>((qs4 >> (24 + qShift0)) & 3u) - dMn0;
            const AccT w1_0 = dSc1 * static_cast<AccT>((qs4 >> qShift1) & 3u)        - dMn1;
            const AccT w1_1 = dSc1 * static_cast<AccT>((qs4 >> (8 + qShift1)) & 3u)  - dMn1;
            const AccT w1_2 = dSc1 * static_cast<AccT>((qs4 >> (16 + qShift1)) & 3u) - dMn1;
            const AccT w1_3 = dSc1 * static_cast<AccT>((qs4 >> (24 + qShift1)) & 3u) - dMn1;
            __syncwarp();

            const long long k0 = b * 256 + elem0;
            const long long k1 = b * 256 + elem1;
#pragma unroll
            for (int mi = 0; mi < BM; ++mi) {
                if (validRow[mi]) {
                    const ActT* aRow = aRows[mi];
                    AccT a0, a1, a2, a3, b0, b1, b2, b3;
                    qmmLoad4<ActT, AccT>(aRow + k0, alignedAct, a0, a1, a2, a3);
                    qmmLoad4<ActT, AccT>(aRow + k1, alignedAct, b0, b1, b2, b3);
                    acc[mi] += (a0 * w0_0 + a1 * w0_1 + a2 * w0_2 + a3 * w0_3)
                             + (b0 * w1_0 + b1 * w1_1 + b2 * w1_2 + b3 * w1_3);
                }
            }
        }

#pragma unroll
        for (int mi = 0; mi < BM; ++mi) {
            if (validRow[mi]) {
                const AccT sum = sd::device::warpReduceSum<AccT>(acc[mi]);
                if (laneId == 0) {
                    out[(mBase + mi) * N + n] = static_cast<OutT>(sum);
                }
            }
        }
    }
}

template <typename ActT, typename OutT>
SD_KERNEL __launch_bounds__(128, 6) static void ggmlQMatMulQ2KSplitKKernel(
    const ActT*    __restrict__ act,
    const uint8_t* __restrict__ wBytes,
    OutT*          __restrict__ out,
    long long N,
    long long K,
    long long numBlocks)
{
    using AccT = kernelspec::DoubleOrFloat32AccT<ActT, OutT>;

    const long long n = static_cast<long long>(blockIdx.x);
    if (n >= N) return;
    const int warpId = static_cast<int>(threadIdx.x) >> 5;
    const int laneId = static_cast<int>(threadIdx.x) & 31;

    const int pair    = laneId >> 3;
    const int sub     = laneId & 7;
    const int halfIdx = sub >> 2;
    const int g0      = pair * 2;
    const int g1      = g0 + 1;
    const int qsOff   = ((pair < 2) ? 16 : 48) + sub * 4;
    const int qShift0 = (pair & 1) * 4;
    const int qShift1 = qShift0 + 2;
    const int elem0   = g0 * 32 + sub * 4;
    const int elem1   = g1 * 32 + sub * 4;
    const uint8_t* wRow = wBytes + n * numBlocks * 84;
    const bool alignedAct = ((reinterpret_cast<uintptr_t>(act) & 15u) == 0);

    __shared__ __align__(16) uint4 sQ2SplitBuf[WARPS_PER_BLOCK_QMM][22];
    const long long numChunks4 = numBlocks >> 2;
    AccT acc0 = static_cast<AccT>(0);
    AccT acc1 = static_cast<AccT>(0);
    AccT acc2 = static_cast<AccT>(0);
    AccT acc3 = static_cast<AccT>(0);
    for (long long c = warpId; c < numChunks4; c += WARPS_PER_BLOCK_QMM) {
        const long long bBase = c << 2;
        const uint8_t* sRaw = qmmStageRawBytes(sQ2SplitBuf[warpId], wRow + bBase * 84, 336, laneId);
        const long long kBase = bBase * 256;
        acc0 += qmmAccumQ2KBlockSmem<ActT, AccT>(sRaw,       act, kBase,       alignedAct, halfIdx, g0, g1, qsOff, qShift0, qShift1, elem0, elem1);
        acc1 += qmmAccumQ2KBlockSmem<ActT, AccT>(sRaw + 84,  act, kBase + 256, alignedAct, halfIdx, g0, g1, qsOff, qShift0, qShift1, elem0, elem1);
        acc2 += qmmAccumQ2KBlockSmem<ActT, AccT>(sRaw + 168, act, kBase + 512, alignedAct, halfIdx, g0, g1, qsOff, qShift0, qShift1, elem0, elem1);
        acc3 += qmmAccumQ2KBlockSmem<ActT, AccT>(sRaw + 252, act, kBase + 768, alignedAct, halfIdx, g0, g1, qsOff, qShift0, qShift1, elem0, elem1);
        __syncwarp();
    }
    AccT acc = (acc0 + acc1) + (acc2 + acc3);
    if (warpId == 0) {
        for (long long b = numChunks4 << 2; b < numBlocks; ++b) {
            const uint8_t* sRaw = qmmStageRawBytes(sQ2SplitBuf[0], wRow + b * 84, 84, laneId);
            acc += qmmAccumQ2KBlockSmem<ActT, AccT>(sRaw, act, b * 256, alignedAct, halfIdx, g0, g1, qsOff, qShift0, qShift1, elem0, elem1);
            __syncwarp();
        }
    }

    const AccT warpSum = sd::device::warpReduceSum<AccT>(acc);
    __shared__ AccT warpPartials[WARPS_PER_BLOCK_QMM];
    if (laneId == 0) warpPartials[warpId] = warpSum;
    __syncthreads();
    if (threadIdx.x == 0) {
        AccT total = static_cast<AccT>(0);
#pragma unroll
        for (int w = 0; w < WARPS_PER_BLOCK_QMM; ++w) total += warpPartials[w];
        out[n] = static_cast<OutT>(total);
    }
}

// ─── Q8_K warp-per-row fused dequant+dot kernel (BM-tiled across M) ─────────
// Block size: 292 bytes for 256 elements (float d[4], int8 qs[256], int16 bsums[16]).
template <typename ActT, typename OutT, int BM>
SD_KERNEL static void ggmlQMatMulQ8KWarpKernel(
    const ActT*    __restrict__ act,
    const uint8_t* __restrict__ wBytes,
    OutT*          __restrict__ out,
    long long M,
    long long N,
    long long K,
    long long numBlocks)   // K / 256
{
    using AccT = kernelspec::DoubleOrFloat32AccT<ActT, OutT>;

    const int warpId = static_cast<int>(threadIdx.x) >> 5;
    const int laneId = static_cast<int>(threadIdx.x) & 31;
    const long long n = static_cast<long long>(blockIdx.x) * WARPS_PER_BLOCK_QMM + warpId;
    if (n >= N) return;

    const uint8_t* wRow = wBytes + n * numBlocks * 292;

    for (long long mBase = static_cast<long long>(blockIdx.y) * BM;
         mBase < M;
         mBase += static_cast<long long>(gridDim.y) * BM) {
        const ActT* aRows[BM];
        bool validRow[BM];
        AccT acc[BM];
#pragma unroll
        for (int mi = 0; mi < BM; ++mi) {
            const long long m = mBase + mi;
            validRow[mi] = (m < M);
            aRows[mi] = validRow[mi] ? (act + m * K) : act;
            acc[mi] = static_cast<AccT>(0);
        }

        for (long long b = 0; b < numBlocks; ++b) {
            const uint8_t* block = wRow + b * 292;
            kernelspec::ggml::ScalarAccess access{block};
            const AccT d = static_cast<AccT>(static_cast<float>(access.f32(0)));

            AccT w[8];
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int8_t q = static_cast<int8_t>(block[4 + g * 32 + laneId]);
                w[g] = d * static_cast<AccT>(q);
            }

            const long long kBase = b * 256 + laneId;
#pragma unroll
            for (int mi = 0; mi < BM; ++mi) {
                if (validRow[mi]) {
                    const ActT* aRow = aRows[mi];
#pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        acc[mi] += static_cast<AccT>(aRow[kBase + g * 32]) * w[g];
                    }
                }
            }
        }

#pragma unroll
        for (int mi = 0; mi < BM; ++mi) {
            if (validRow[mi]) {
                const AccT sum = sd::device::warpReduceSum<AccT>(acc[mi]);
                if (laneId == 0) {
                    out[(mBase + mi) * N + n] = static_cast<OutT>(sum);
                }
            }
        }
    }
}

// ─── IQ4_XS warp-per-row & K-split fused dequant+dot kernels (Round 150) ────
// Block size: 136 bytes for 256 elements (d[2], scales_h[2], scales_l[4], qs[128]).
// 2-block LDG.128 warp staging (272 B = 17 x 16B) + register-only __shfl_sync IQ4_NL LUT
// (zero constant-cache LDC replays) + 4-elem/lane qmmLoad4 activation loads.
template <typename ActT, typename AccT>
SD_DEVICE SD_INLINE AccT qmmAccumIQ4XSBlockSmem(
    const uint8_t* __restrict__ sBlk,
    const ActT*    __restrict__ aRow,
    long long kBase,
    bool alignedAct,
    int pair, int g0, int g1,
    int byteOff, int nibbleShift,
    int elem0, int elem1,
    int iq4LutLane)
{
    const AccT dBase = static_cast<AccT>(qmmReadSmemHalf(sBlk));
    const uint32_t scalesH = static_cast<uint32_t>(sBlk[2]) | (static_cast<uint32_t>(sBlk[3]) << 8);
    const uint32_t scByte = static_cast<uint32_t>(sBlk[4 + pair]);
    const int sc0 = static_cast<int>((scByte & 15u) | (((scalesH >> (g0 << 1)) & 3u) << 4)) - 32;
    const int sc1 = static_cast<int>((scByte >> 4)  | (((scalesH >> (g1 << 1)) & 3u) << 4)) - 32;

    const uint32_t qs0 = qmmReadSmemU32(sBlk + 8 + g0 * 16 + byteOff);
    const uint32_t qs1 = qmmReadSmemU32(sBlk + 8 + g1 * 16 + byteOff);

    AccT a0, a1, a2, a3, b0, b1, b2, b3;
    qmmLoad4<ActT, AccT>(aRow + kBase + elem0, alignedAct, a0, a1, a2, a3);
    qmmLoad4<ActT, AccT>(aRow + kBase + elem1, alignedAct, b0, b1, b2, b3);

    const int q0_0 = __shfl_sync(0xffffffffu, iq4LutLane, static_cast<int>((qs0 >> nibbleShift) & 15u));
    const int q0_1 = __shfl_sync(0xffffffffu, iq4LutLane, static_cast<int>((qs0 >> (8 + nibbleShift)) & 15u));
    const int q0_2 = __shfl_sync(0xffffffffu, iq4LutLane, static_cast<int>((qs0 >> (16 + nibbleShift)) & 15u));
    const int q0_3 = __shfl_sync(0xffffffffu, iq4LutLane, static_cast<int>((qs0 >> (24 + nibbleShift)) & 15u));

    const int q1_0 = __shfl_sync(0xffffffffu, iq4LutLane, static_cast<int>((qs1 >> nibbleShift) & 15u));
    const int q1_1 = __shfl_sync(0xffffffffu, iq4LutLane, static_cast<int>((qs1 >> (8 + nibbleShift)) & 15u));
    const int q1_2 = __shfl_sync(0xffffffffu, iq4LutLane, static_cast<int>((qs1 >> (16 + nibbleShift)) & 15u));
    const int q1_3 = __shfl_sync(0xffffffffu, iq4LutLane, static_cast<int>((qs1 >> (24 + nibbleShift)) & 15u));

    const AccT dot0 = a0 * static_cast<AccT>(q0_0) + a1 * static_cast<AccT>(q0_1)
                    + a2 * static_cast<AccT>(q0_2) + a3 * static_cast<AccT>(q0_3);
    const AccT dot1 = b0 * static_cast<AccT>(q1_0) + b1 * static_cast<AccT>(q1_1)
                    + b2 * static_cast<AccT>(q1_2) + b3 * static_cast<AccT>(q1_3);
    return (dBase * static_cast<AccT>(sc0)) * dot0 + (dBase * static_cast<AccT>(sc1)) * dot1;
}

template <typename ActT, typename OutT, int BM>
SD_KERNEL __launch_bounds__(WARPS_PER_BLOCK_QMM * 32, 8) static void ggmlQMatMulIQ4XSWarpKernel(
    const ActT*    __restrict__ act,
    const uint8_t* __restrict__ wBytes,
    OutT*          __restrict__ out,
    long long M,
    long long N,
    long long K,
    long long numBlocks)   // K / 256
{
    using AccT = kernelspec::DoubleOrFloat32AccT<ActT, OutT>;

    const int warpId = static_cast<int>(threadIdx.x) >> 5;
    const int laneId = static_cast<int>(threadIdx.x) & 31;
    const long long n = static_cast<long long>(blockIdx.x) * WARPS_PER_BLOCK_QMM + warpId;
    if (n >= N) return;

    const int pair        = laneId >> 3;           // 0..3
    const int sub         = laneId & 7;            // 0..7
    const int g0          = pair * 2;
    const int g1          = g0 + 1;
    const int byteOff     = (sub & 3) * 4;
    const int nibbleShift = (sub >> 2) << 2;       // 0 for sub 0..3, 4 for sub 4..7
    const int elem0       = g0 * 32 + sub * 4;
    const int elem1       = g1 * 32 + sub * 4;
    const int iq4LutLane  = kernelspec::ggml::gridByte(kernelspec::ggml::Grid::IQ4_NL, laneId & 15, 0);
    const uint8_t* wRow = wBytes + n * numBlocks * 136;
    const bool alignedAct = ((reinterpret_cast<uintptr_t>(act) & 15u) == 0);

    if constexpr (BM == 1) {
        if (M == 1) {
            __shared__ __align__(16) uint4 sIq4WarpBuf[WARPS_PER_BLOCK_QMM][19];
            AccT acc0 = static_cast<AccT>(0);
            AccT acc1 = static_cast<AccT>(0);
            long long b = 0;
            for (; b + 1 < numBlocks; b += 2) {
                const uint8_t* sRaw = qmmStageRawBytes(sIq4WarpBuf[warpId], wRow + b * 136, 272, laneId);
                const long long kBase = b * 256;
                acc0 += qmmAccumIQ4XSBlockSmem<ActT, AccT>(sRaw,       act, kBase,       alignedAct, pair, g0, g1, byteOff, nibbleShift, elem0, elem1, iq4LutLane);
                acc1 += qmmAccumIQ4XSBlockSmem<ActT, AccT>(sRaw + 136, act, kBase + 256, alignedAct, pair, g0, g1, byteOff, nibbleShift, elem0, elem1, iq4LutLane);
                __syncwarp();
            }
            if (b < numBlocks) {
                const uint8_t* sRaw = qmmStageRawBytes(sIq4WarpBuf[warpId], wRow + b * 136, 136, laneId);
                acc0 += qmmAccumIQ4XSBlockSmem<ActT, AccT>(sRaw, act, b * 256, alignedAct, pair, g0, g1, byteOff, nibbleShift, elem0, elem1, iq4LutLane);
                __syncwarp();
            }
            const AccT sum = sd::device::warpReduceSum<AccT>(acc0 + acc1);
            if (laneId == 0) {
                out[n] = static_cast<OutT>(sum);
            }
            return;
        }
    }

    __shared__ __align__(16) uint4 sIq4TileBuf[WARPS_PER_BLOCK_QMM][11];
    for (long long mBase = static_cast<long long>(blockIdx.y) * BM;
         mBase < M;
         mBase += static_cast<long long>(gridDim.y) * BM) {
        const ActT* aRows[BM];
        bool validRow[BM];
        AccT acc[BM];
#pragma unroll
        for (int mi = 0; mi < BM; ++mi) {
            const long long m = mBase + mi;
            validRow[mi] = (m < M);
            aRows[mi] = validRow[mi] ? (act + m * K) : act;
            acc[mi] = static_cast<AccT>(0);
        }

        for (long long b = 0; b < numBlocks; ++b) {
            const uint8_t* sBlk = qmmStageRawBytes(sIq4TileBuf[warpId], wRow + b * 136, 136, laneId);
            const AccT dBase = static_cast<AccT>(qmmReadSmemHalf(sBlk));
            const uint32_t scalesH = static_cast<uint32_t>(sBlk[2]) | (static_cast<uint32_t>(sBlk[3]) << 8);
            const uint32_t scByte = static_cast<uint32_t>(sBlk[4 + pair]);
            const AccT dG0 = dBase * static_cast<AccT>(static_cast<int>((scByte & 15u) | (((scalesH >> (g0 << 1)) & 3u) << 4)) - 32);
            const AccT dG1 = dBase * static_cast<AccT>(static_cast<int>((scByte >> 4)  | (((scalesH >> (g1 << 1)) & 3u) << 4)) - 32);
            const uint32_t qs0 = qmmReadSmemU32(sBlk + 8 + g0 * 16 + byteOff);
            const uint32_t qs1 = qmmReadSmemU32(sBlk + 8 + g1 * 16 + byteOff);
            __syncwarp();

            const AccT w0_0 = dG0 * static_cast<AccT>(__shfl_sync(0xffffffffu, iq4LutLane, static_cast<int>((qs0 >> nibbleShift) & 15u)));
            const AccT w0_1 = dG0 * static_cast<AccT>(__shfl_sync(0xffffffffu, iq4LutLane, static_cast<int>((qs0 >> (8 + nibbleShift)) & 15u)));
            const AccT w0_2 = dG0 * static_cast<AccT>(__shfl_sync(0xffffffffu, iq4LutLane, static_cast<int>((qs0 >> (16 + nibbleShift)) & 15u)));
            const AccT w0_3 = dG0 * static_cast<AccT>(__shfl_sync(0xffffffffu, iq4LutLane, static_cast<int>((qs0 >> (24 + nibbleShift)) & 15u)));
            const AccT w1_0 = dG1 * static_cast<AccT>(__shfl_sync(0xffffffffu, iq4LutLane, static_cast<int>((qs1 >> nibbleShift) & 15u)));
            const AccT w1_1 = dG1 * static_cast<AccT>(__shfl_sync(0xffffffffu, iq4LutLane, static_cast<int>((qs1 >> (8 + nibbleShift)) & 15u)));
            const AccT w1_2 = dG1 * static_cast<AccT>(__shfl_sync(0xffffffffu, iq4LutLane, static_cast<int>((qs1 >> (16 + nibbleShift)) & 15u)));
            const AccT w1_3 = dG1 * static_cast<AccT>(__shfl_sync(0xffffffffu, iq4LutLane, static_cast<int>((qs1 >> (24 + nibbleShift)) & 15u)));

            const long long k0 = b * 256 + elem0;
            const long long k1 = b * 256 + elem1;
#pragma unroll
            for (int mi = 0; mi < BM; ++mi) {
                if (validRow[mi]) {
                    const ActT* aRow = aRows[mi];
                    AccT a0, a1, a2, a3, b0, b1, b2, b3;
                    qmmLoad4<ActT, AccT>(aRow + k0, alignedAct, a0, a1, a2, a3);
                    qmmLoad4<ActT, AccT>(aRow + k1, alignedAct, b0, b1, b2, b3);
                    acc[mi] += (a0 * w0_0 + a1 * w0_1 + a2 * w0_2 + a3 * w0_3)
                             + (b0 * w1_0 + b1 * w1_1 + b2 * w1_2 + b3 * w1_3);
                }
            }
        }

#pragma unroll
        for (int mi = 0; mi < BM; ++mi) {
            if (validRow[mi]) {
                const AccT sum = sd::device::warpReduceSum<AccT>(acc[mi]);
                if (laneId == 0) {
                    out[(mBase + mi) * N + n] = static_cast<OutT>(sum);
                }
            }
        }
    }
}

template <typename ActT, typename OutT>
SD_KERNEL __launch_bounds__(128, 6) static void ggmlQMatMulIQ4XSSplitKKernel(
    const ActT*    __restrict__ act,
    const uint8_t* __restrict__ wBytes,
    OutT*          __restrict__ out,
    long long N,
    long long K,
    long long numBlocks)
{
    using AccT = kernelspec::DoubleOrFloat32AccT<ActT, OutT>;

    const long long n = static_cast<long long>(blockIdx.x);
    if (n >= N) return;
    const int warpId = static_cast<int>(threadIdx.x) >> 5;
    const int laneId = static_cast<int>(threadIdx.x) & 31;

    const int pair        = laneId >> 3;
    const int sub         = laneId & 7;
    const int g0          = pair * 2;
    const int g1          = g0 + 1;
    const int byteOff     = (sub & 3) * 4;
    const int nibbleShift = (sub >> 2) << 2;
    const int elem0       = g0 * 32 + sub * 4;
    const int elem1       = g1 * 32 + sub * 4;
    const int iq4LutLane  = kernelspec::ggml::gridByte(kernelspec::ggml::Grid::IQ4_NL, laneId & 15, 0);
    const uint8_t* wRow = wBytes + n * numBlocks * 136;
    const bool alignedAct = ((reinterpret_cast<uintptr_t>(act) & 15u) == 0);

    __shared__ __align__(16) uint4 sIq4SplitBuf[WARPS_PER_BLOCK_QMM][19];
    const long long numChunks2 = numBlocks >> 1;
    AccT acc0 = static_cast<AccT>(0);
    AccT acc1 = static_cast<AccT>(0);
    for (long long c = warpId; c < numChunks2; c += WARPS_PER_BLOCK_QMM) {
        const long long bBase = c << 1;
        const uint8_t* sRaw = qmmStageRawBytes(sIq4SplitBuf[warpId], wRow + bBase * 136, 272, laneId);
        const long long kBase = bBase * 256;
        acc0 += qmmAccumIQ4XSBlockSmem<ActT, AccT>(sRaw,       act, kBase,       alignedAct, pair, g0, g1, byteOff, nibbleShift, elem0, elem1, iq4LutLane);
        acc1 += qmmAccumIQ4XSBlockSmem<ActT, AccT>(sRaw + 136, act, kBase + 256, alignedAct, pair, g0, g1, byteOff, nibbleShift, elem0, elem1, iq4LutLane);
        __syncwarp();
    }
    AccT acc = acc0 + acc1;
    if (warpId == 0 && (numBlocks & 1LL)) {
        const long long b = numBlocks - 1;
        const uint8_t* sRaw = qmmStageRawBytes(sIq4SplitBuf[0], wRow + b * 136, 136, laneId);
        acc += qmmAccumIQ4XSBlockSmem<ActT, AccT>(sRaw, act, b * 256, alignedAct, pair, g0, g1, byteOff, nibbleShift, elem0, elem1, iq4LutLane);
        __syncwarp();
    }

    const AccT warpSum = sd::device::warpReduceSum<AccT>(acc);
    __shared__ AccT warpPartials[WARPS_PER_BLOCK_QMM];
    if (laneId == 0) warpPartials[warpId] = warpSum;
    __syncthreads();
    if (threadIdx.x == 0) {
        AccT total = static_cast<AccT>(0);
#pragma unroll
        for (int w = 0; w < WARPS_PER_BLOCK_QMM; ++w) total += warpPartials[w];
        out[n] = static_cast<OutT>(total);
    }
}

// ─── BM-tiled warp-per-row kernel for remaining 32-element block formats ────
// Covers Q4_1, Q5_0, Q5_1, Q8_1, IQ4_NL (and any other 32-elem format) with weight reuse across BM rows.
template <typename ActT, typename OutT, int BM>
SD_KERNEL static void ggmlQMatMulWarpTiledKernel(
    const ActT*    __restrict__ act,
    const uint8_t* __restrict__ wBytes,
    OutT*          __restrict__ out,
    long long M,
    long long N,
    long long K,
    long long numBlocks,
    int format,
    int bytesPerBlock)
{
    using AccT = kernelspec::DoubleOrFloat32AccT<ActT, OutT>;

    const int warpId = static_cast<int>(threadIdx.x) >> 5;
    const int laneId = static_cast<int>(threadIdx.x) & 31;
    const long long n = static_cast<long long>(blockIdx.x) * WARPS_PER_BLOCK_QMM + warpId;
    if (n >= N) return;

    const uint8_t* wRow = wBytes + n * numBlocks * bytesPerBlock;

    for (long long mBase = static_cast<long long>(blockIdx.y) * BM;
         mBase < M;
         mBase += static_cast<long long>(gridDim.y) * BM) {
        const ActT* aRows[BM];
        bool validRow[BM];
        AccT acc[BM];
#pragma unroll
        for (int mi = 0; mi < BM; ++mi) {
            const long long m = mBase + mi;
            validRow[mi] = (m < M);
            aRows[mi] = validRow[mi] ? (act + m * K) : act;
            acc[mi] = static_cast<AccT>(0);
        }

        for (long long b = 0; b < numBlocks; ++b) {
            kernelspec::ggml::ScalarAccess access{wRow + b * bytesPerBlock};
            const AccT weight =
                static_cast<AccT>(static_cast<float>(kernelspec::ggml::decode(access, format, laneId)));
            const long long kIdx = b * 32 + laneId;
#pragma unroll
            for (int mi = 0; mi < BM; ++mi) {
                if (validRow[mi]) {
                    acc[mi] += static_cast<AccT>(aRows[mi][kIdx]) * weight;
                }
            }
        }

#pragma unroll
        for (int mi = 0; mi < BM; ++mi) {
            if (validRow[mi]) {
                const AccT sum = sd::device::warpReduceSum<AccT>(acc[mi]);
                if (laneId == 0) {
                    out[(mBase + mi) * N + n] = static_cast<OutT>(sum);
                }
            }
        }
    }
}

// ─── generic kernels: every other GGML block format ──────────────────────────
// The format, its bytes per block and (for the block kernel) its elements per block are runtime arguments, and every
// weight is decoded through the one ggml::decode (GgmlBlockDecodeTemplates.h; the device tables hold the IQ grids).
// Under ExactSerialOrder (when BLAS/helpers are disabled for ReferenceLane parity), every product is folded in exact
// ascending K order. Under normal execution, warpReduceSum / blockReduceSum perform parallel reduction without
// per-block barriers.

template <typename ActT, typename OutT, bool ExactSerialOrder>
SD_KERNEL static void ggmlQMatMulWarpKernel(
    const ActT*    __restrict__ act,        // [M, K]
    const uint8_t* __restrict__ wBytes,     // [N * numBlocks * bytesPerBlock]
    OutT*          __restrict__ out,        // [M, N]
    long long M,
    long long N,
    long long K,
    long long numBlocks,                    // K / 32
    int format,
    int bytesPerBlock)
{
    using AccT = kernelspec::DoubleOrFloat32AccT<ActT, OutT>;

    int warpId   = threadIdx.x / 32;
    int laneId   = threadIdx.x % 32;
    long long n  = (long long)blockIdx.x * WARPS_PER_BLOCK_QMM + warpId;
    if (n >= N) return;

    const uint8_t* wRow = wBytes + n * numBlocks * bytesPerBlock;

    for (long long m = (long long)blockIdx.y; m < M; m += gridDim.y) {
        const ActT* aRow = act + m * K;

        AccT acc = 0;
        for (long long b = 0; b < numBlocks; ++b) {
            kernelspec::ggml::ScalarAccess access{wRow + b * bytesPerBlock};
            const AccT weight =
                static_cast<AccT>(static_cast<float>(kernelspec::ggml::decode(access, format, laneId)));
            const AccT prod = static_cast<AccT>(aRow[b * 32 + laneId]) * weight;
            if constexpr (ExactSerialOrder) {
                for (int l = 0; l < 32; ++l) {
                    const AccT laneProd = __shfl_sync(0xffffffffu, prod, l);
                    if (laneId == 0) acc += laneProd;
                }
            } else {
                acc += prod;
            }
        }

        if constexpr (!ExactSerialOrder) {
            acc = sd::device::warpReduceSum<AccT>(acc);
        }

        if (laneId == 0) {
            out[m * N + n] = static_cast<OutT>(acc);
        }
    }
}

template <typename ActT, typename OutT, bool ExactSerialOrder>
SD_KERNEL static void ggmlQMatMulBlockKernel(
    const ActT*    __restrict__ act,
    const uint8_t* __restrict__ wBytes,
    OutT*          __restrict__ out,
    long long M,
    long long N,
    long long K,
    long long numBlocks,   // K / elementsPerBlock
    int format,
    int bytesPerBlock,
    int elementsPerBlock)
{
    long long n = (long long)blockIdx.x;
    if (n >= N) return;

    using AccT = kernelspec::DoubleOrFloat32AccT<ActT, OutT>;

    const uint8_t* wRow = wBytes + n * numBlocks * bytesPerBlock;
    int tid      = threadIdx.x;
    int nThreads = blockDim.x;
    constexpr int kSharedSize = ExactSerialOrder ? 256 : 32;
    __shared__ AccT sharedBuf[kSharedSize];

    // The trip count depends on blockIdx.y alone, so every thread of the block reaches each barrier.
    for (long long m = (long long)blockIdx.y; m < M; m += gridDim.y) {
        const ActT* aRow = act + m * K;

        AccT acc = 0;
        for (long long b = 0; b < numBlocks; ++b) {
            kernelspec::ggml::ScalarAccess access{wRow + b * bytesPerBlock};
            long long kBase = b * elementsPerBlock;
            if constexpr (ExactSerialOrder) {
                for (int chunkBase = 0; chunkBase < elementsPerBlock; chunkBase += 256) {
                    const int chunkLen = (elementsPerBlock - chunkBase) < 256 ? (elementsPerBlock - chunkBase) : 256;
                    for (int e = tid; e < chunkLen; e += nThreads) {
                        const int elem = chunkBase + e;
                        const AccT wVal = static_cast<AccT>(static_cast<float>(kernelspec::ggml::decode(access, format, elem)));
                        sharedBuf[e] = static_cast<AccT>(aRow[kBase + elem]) * wVal;
                    }
                    __syncthreads();
                    if (tid == 0) {
                        for (int e = 0; e < chunkLen; ++e) {
                            acc += sharedBuf[e];
                        }
                    }
                    __syncthreads();
                }
            } else {
                for (int e = tid; e < elementsPerBlock; e += nThreads) {
                    const AccT wVal = static_cast<AccT>(static_cast<float>(kernelspec::ggml::decode(access, format, e)));
                    acc += static_cast<AccT>(aRow[kBase + e]) * wVal;
                }
            }
        }

        if constexpr (ExactSerialOrder) {
            if (tid == 0) {
                out[m * N + n] = static_cast<OutT>(acc);
            }
        } else {
            const AccT total = sd::device::blockReduceSum<AccT>(acc, sharedBuf);
            if (tid == 0) {
                out[m * N + n] = static_cast<OutT>(total);
            }
            __syncthreads();
        }
    }
}

// ─── Prefill path (M >= 16): contiguous on-GPU dequantize + cuBLAS GEMM ─────
// For large M (prompt prefill), launching N*M matvec blocks re-reads and re-decodes the packed
// weight matrix M times with zero reuse. Instead, dequantize a tile [nTile, K] of weights once
// into a persistent per-device thread-local scratch buffer (capped at 64 MiB, capture-safe)
// and run cublasGemmEx: C_cm[nTile, M] = W_cm^T[nTile, K] * A_cm[K, M] with ldc = N.

template <typename W, int FixedFormat, int FixedElems, int FixedBytes>
SD_KERNEL static void ggmlQMatMulDequantDenseKernel(
    const uint8_t* __restrict__ wBytes,
    W*             __restrict__ out,
    long long totalElems,
    int runtimeFormat,
    int runtimeElems,
    int runtimeBytes)
{
    const int fmt = (FixedFormat >= 0) ? FixedFormat : runtimeFormat;
    const long long step = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < totalElems;
         idx += step) {
        long long blockIdxFlat;
        int elemInBlock;
        int bpb;
        if constexpr (FixedElems == 32) {
            blockIdxFlat = idx >> 5;
            elemInBlock = static_cast<int>(idx & 31);
            bpb = FixedBytes;
        } else if constexpr (FixedElems == 256) {
            blockIdxFlat = idx >> 8;
            elemInBlock = static_cast<int>(idx & 255);
            bpb = FixedBytes;
        } else {
            blockIdxFlat = idx / runtimeElems;
            elemInBlock = static_cast<int>(idx - blockIdxFlat * runtimeElems);
            bpb = runtimeBytes;
        }
        kernelspec::ggml::ScalarAccess access{wBytes + blockIdxFlat * bpb};
        out[idx] = static_cast<W>(static_cast<float>(kernelspec::ggml::decode(access, fmt, elemInBlock)));
    }
}

// Warp-cooperative Q4_K dense dequantization: 1 warp (32 lanes) per 256-element (144-byte) block.
// Lanes 0..7 decode the 8 sub-block (d*scale, dmin*min) pairs once per block and shuffle-broadcast
// to all 32 lanes; each lane then reads 4 coalesced qs bytes and writes 8 coalesced output elements.
// Uses kernelspec::ggml::Float rounding boundaries, matching GgmlBlockDecodeTemplates.h bit-for-bit.
// Round 141: Helper for aligned 32-bit load and vectorized 4-element store (64-bit uint2 for
// BF16/FP16, 128-bit float4 for FP32) shared across Q4_K / Q5_K / Q6_K dense block dequantizers.
SD_DEVICE SD_INLINE uint32_t ggmlDequantReadU32(const uint8_t* __restrict__ p) {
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

template <typename W>
SD_DEVICE SD_INLINE W ggmlDequantCastScalar(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (std::is_same<W, bfloat16>::value) {
        const __nv_bfloat16 bf = __float2bfloat16_rn(v);
        return bfloat16::fromBits(*reinterpret_cast<const uint16_t*>(&bf));
    }
#endif
    return static_cast<W>(v);
}

template <typename W>
SD_DEVICE SD_INLINE void ggmlDequantStoreVec4(
    W* __restrict__ dst, float v0, float v1, float v2, float v3, bool aligned8, bool aligned16) {
    if constexpr (std::is_same<W, bfloat16>::value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if (aligned8) {
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(v0, v1);
            const __nv_bfloat162 b23 = __floats2bfloat162_rn(v2, v3);
            *reinterpret_cast<uint2*>(dst) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&b01),
                *reinterpret_cast<const uint32_t*>(&b23));
            return;
        }
#endif
    } else if constexpr (std::is_same<W, float16>::value) {
        if (aligned8) {
            const __half2 h01 = __floats2half2_rn(v0, v1);
            const __half2 h23 = __floats2half2_rn(v2, v3);
            *reinterpret_cast<uint2*>(dst) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&h01),
                *reinterpret_cast<const uint32_t*>(&h23));
            return;
        }
    } else if constexpr (std::is_same<W, float>::value) {
        if (aligned16) {
            *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
            return;
        }
    }
    dst[0] = ggmlDequantCastScalar<W>(v0);
    dst[1] = ggmlDequantCastScalar<W>(v1);
    dst[2] = ggmlDequantCastScalar<W>(v2);
    dst[3] = ggmlDequantCastScalar<W>(v3);
}

// Round 148: LDG.128 warp-staged Q4_K dense dequantization (144 B -> 9 coalesced LDG.128/warp
// into 1,408 B SMEM, 1-cycle SMEM scale/qs reads, 2x uint2 BF16/FP16 or 2x float4 FP32 stores).
template <typename W>
SD_KERNEL __launch_bounds__(256, 4) static void ggmlQ4KDequantDenseBlockKernel(
    const uint8_t* __restrict__ wBytes,
    W* __restrict__ out,
    LongType numBlocks) {
    __shared__ __align__(16) uint4 sQ4Warp[8][11];
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int p = lane >> 3;
    const int g4 = lane & 7;
    const int s0 = p * 2;
    const int s1 = s0 + 1;
    const int sh0 = (s0 & 3) * 8;
    const int sh1 = (s1 & 3) * 8;
    const LongType warpGlobal = (static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const LongType totalWarps = (static_cast<LongType>(gridDim.x) * blockDim.x) >> 5;
    const bool aligned8 = ((reinterpret_cast<uintptr_t>(out) & 7u) == 0u);
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);

    for (LongType b = warpGlobal; b < numBlocks; b += totalWarps) {
        const uint8_t* blk = qmmStageRawBytes(sQ4Warp[warp], wBytes + b * 144, 144, lane);
        const float d = qmmReadSmemHalf(blk);
        const float dmin = qmmReadSmemHalf(blk + 2);
        const uint32_t scW0 = qmmReadSmemU32(blk + 4);
        const uint32_t scW1 = qmmReadSmemU32(blk + 8);
        const uint32_t ls0 = (scW0 >> sh0) & 255u;
        const uint32_t lm0 = (scW1 >> sh0) & 255u;
        const uint32_t ls1 = (scW0 >> sh1) & 255u;
        const uint32_t lm1 = (scW1 >> sh1) & 255u;
        int sc0, mn0, sc1, mn1;
        if (p < 2) {
            sc0 = static_cast<int>(ls0 & 63u); mn0 = static_cast<int>(lm0 & 63u);
            sc1 = static_cast<int>(ls1 & 63u); mn1 = static_cast<int>(lm1 & 63u);
        } else {
            const uint32_t scW2 = qmmReadSmemU32(blk + 12);
            const uint32_t pk0 = (scW2 >> sh0) & 255u;
            const uint32_t pk1 = (scW2 >> sh1) & 255u;
            sc0 = static_cast<int>((pk0 & 15u) | ((ls0 >> 6) << 4));
            mn0 = static_cast<int>((pk0 >> 4) | ((lm0 >> 6) << 4));
            sc1 = static_cast<int>((pk1 & 15u) | ((ls1 >> 6) << 4));
            mn1 = static_cast<int>((pk1 >> 4) | ((lm1 >> 6) << 4));
        }
        const float ds0 = d * static_cast<float>(sc0);
        const float dm0 = dmin * static_cast<float>(mn0);
        const float ds1 = d * static_cast<float>(sc1);
        const float dm1 = dmin * static_cast<float>(mn1);
        const uint32_t q4 = qmmReadSmemU32(blk + 16 + p * 32 + (g4 << 2));
        float v0[4], v1[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t qb = (q4 >> (k * 8)) & 255u;
            v0[k] = fmaf(ds0, static_cast<float>(qb & 15u), -dm0);
            v1[k] = fmaf(ds1, static_cast<float>(qb >> 4), -dm1);
        }
        W* dstBlk = out + (b << 8);
        ggmlDequantStoreVec4<W>(dstBlk + (s0 << 5) + (g4 << 2), v0[0], v0[1], v0[2], v0[3], aligned8, aligned16);
        ggmlDequantStoreVec4<W>(dstBlk + (s1 << 5) + (g4 << 2), v1[0], v1[1], v1[2], v1[3], aligned8, aligned16);
        __syncwarp();
    }
}

// Round 148: LDG.128 warp-staged Q6_K dense dequantization (210 B -> <=13 coalesced LDG.128/warp
// into 1,920 B SMEM, 1-cycle SMEM scale/ql/qh reads, 2x uint2 BF16/FP16 or 2x float4 FP32 stores).
template <typename W>
SD_KERNEL __launch_bounds__(256, 4) static void ggmlQ6KDequantDenseBlockKernel(
    const uint8_t* __restrict__ wBytes,
    W* __restrict__ out,
    LongType numBlocks) {
    __shared__ __align__(16) uint4 sQ6Warp[8][15];
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int halfIdx = lane >> 4;
    const int qPair = (lane >> 3) & 1;
    const int g4 = lane & 7;
    const int isQ = g4 >> 2;
    const int scLoOff = 192 + halfIdx * 8 + qPair * 2 + isQ;
    const int scHiOff = scLoOff + 4;
    const int qhShiftLo = qPair * 2;
    const int qhShiftHi = qhShiftLo + 4;
    const int dstOffLo = halfIdx * 128 + qPair * 32 + (g4 << 2);
    const int dstOffHi = dstOffLo + 64;
    const LongType warpGlobal = (static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const LongType totalWarps = (static_cast<LongType>(gridDim.x) * blockDim.x) >> 5;
    const bool aligned8 = ((reinterpret_cast<uintptr_t>(out) & 7u) == 0u);
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);

    for (LongType b = warpGlobal; b < numBlocks; b += totalWarps) {
        const uint8_t* blk = qmmStageRawBytes(sQ6Warp[warp], wBytes + b * 210, 210, lane);
        const float d = qmmReadSmemHalf(blk + 208);
        const float scLo = d * static_cast<float>(static_cast<int8_t>(blk[scLoOff]));
        const float scHi = d * static_cast<float>(static_cast<int8_t>(blk[scHiOff]));
        const uint32_t ql4 = qmmReadSmemU32(blk + halfIdx * 64 + qPair * 32 + (g4 << 2));
        const uint32_t qh4 = qmmReadSmemU32(blk + 128 + halfIdx * 32 + (g4 << 2));
        float vLo[4], vHi[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t qlb = (ql4 >> (k * 8)) & 255u;
            const uint32_t qhb = (qh4 >> (k * 8)) & 255u;
            vLo[k] = scLo * static_cast<float>(static_cast<int>((qlb & 15u) | (((qhb >> qhShiftLo) & 3u) << 4)) - 32);
            vHi[k] = scHi * static_cast<float>(static_cast<int>((qlb >> 4) | (((qhb >> qhShiftHi) & 3u) << 4)) - 32);
        }
        W* dstBlk = out + (b << 8);
        ggmlDequantStoreVec4<W>(dstBlk + dstOffLo, vLo[0], vLo[1], vLo[2], vLo[3], aligned8, aligned16);
        ggmlDequantStoreVec4<W>(dstBlk + dstOffHi, vHi[0], vHi[1], vHi[2], vHi[3], aligned8, aligned16);
        __syncwarp();
    }
}

// Vectorized Q8_0 dense dequantization: 4 threads per 32-element (34-byte) block (8 blocks/warp,
// 64 blocks = 2048 elements per 256-thread CTA). Lane (lane & 3) == 0 decodes fp16 scale d once and
// Round 147: Warp-cooperative 128-bit LDG.128 Q8_0 dense block dequantization:
// 1 warp stages 8 consecutive 34-byte Q8_0 blocks (272 bytes) into a 304B per-warp SMEM buffer
// using <=17 coalesced LDG.128 (replacing 256 LDG.S8 + 8 LDG.U16 + 32 __shfl_sync per warp = 15x
// fewer global loads), then each lane converts 8 contiguous int8s via hardware bf16x2/f16x2 and
// writes coalesced 128-bit uint4 (BF16/FP16) or dual float4 (FP32) stores.
template <typename W>
SD_KERNEL __launch_bounds__(256, 4) static void ggmlQ8_0DequantDenseBlockKernel(
    const uint8_t* __restrict__ wBytes,
    W* __restrict__ out,
    LongType numBlocks) {
    __shared__ __align__(16) uint4 sQ8Warp[8][19];
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int bLocal = lane >> 2;
    const int sub = lane & 3;
    const int groupLeader = lane & ~3;
    const LongType warpGlobal = (static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const LongType totalWarps = (static_cast<LongType>(gridDim.x) * blockDim.x) >> 5;
    const LongType numFullGroups = numBlocks >> 3;
    const bool outAligned16 = ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);

    auto store8 = [&](W* dst, float v0, float v1, float v2, float v3,
                      float v4, float v5, float v6, float v7) {
        if constexpr (std::is_same<W, bfloat16>::value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (outAligned16) {
                const __nv_bfloat162 b01 = __floats2bfloat162_rn(v0, v1);
                const __nv_bfloat162 b23 = __floats2bfloat162_rn(v2, v3);
                const __nv_bfloat162 b45 = __floats2bfloat162_rn(v4, v5);
                const __nv_bfloat162 b67 = __floats2bfloat162_rn(v6, v7);
                uint4 packed;
                packed.x = *reinterpret_cast<const uint32_t*>(&b01);
                packed.y = *reinterpret_cast<const uint32_t*>(&b23);
                packed.z = *reinterpret_cast<const uint32_t*>(&b45);
                packed.w = *reinterpret_cast<const uint32_t*>(&b67);
                *reinterpret_cast<uint4*>(dst) = packed;
                return;
            }
#endif
        } else if constexpr (std::is_same<W, float16>::value) {
            if (outAligned16) {
                const __half2 h01 = __floats2half2_rn(v0, v1);
                const __half2 h23 = __floats2half2_rn(v2, v3);
                const __half2 h45 = __floats2half2_rn(v4, v5);
                const __half2 h67 = __floats2half2_rn(v6, v7);
                uint4 packed;
                packed.x = *reinterpret_cast<const uint32_t*>(&h01);
                packed.y = *reinterpret_cast<const uint32_t*>(&h23);
                packed.z = *reinterpret_cast<const uint32_t*>(&h45);
                packed.w = *reinterpret_cast<const uint32_t*>(&h67);
                *reinterpret_cast<uint4*>(dst) = packed;
                return;
            }
        } else if constexpr (std::is_same<W, float>::value) {
            if (outAligned16) {
                reinterpret_cast<float4*>(dst)[0] = make_float4(v0, v1, v2, v3);
                reinterpret_cast<float4*>(dst)[1] = make_float4(v4, v5, v6, v7);
                return;
            }
        }
        dst[0] = ggmlDequantCastScalar<W>(v0); dst[1] = ggmlDequantCastScalar<W>(v1);
        dst[2] = ggmlDequantCastScalar<W>(v2); dst[3] = ggmlDequantCastScalar<W>(v3);
        dst[4] = ggmlDequantCastScalar<W>(v4); dst[5] = ggmlDequantCastScalar<W>(v5);
        dst[6] = ggmlDequantCastScalar<W>(v6); dst[7] = ggmlDequantCastScalar<W>(v7);
    };

    uint4* sU4 = sQ8Warp[warp];
    uint8_t* sBytes = reinterpret_cast<uint8_t*>(sU4);
    for (LongType g = warpGlobal; g < numFullGroups; g += totalWarps) {
        const LongType bBase = g << 3;
        const uint8_t* srcBytes = wBytes + bBase * 34;
        const uintptr_t sAddr = reinterpret_cast<uintptr_t>(srcBytes);
        const uintptr_t first16 = (sAddr + 15u) & ~static_cast<uintptr_t>(15u);
        const int head = static_cast<int>(first16 - sAddr);
        const int nVec16 = (272 - head) >> 4;
        const int tailOff = head + (nVec16 << 4);
        const int tailLen = 272 - tailOff;
        if (lane < nVec16) {
            sU4[1 + lane] = __ldg(reinterpret_cast<const uint4*>(first16) + lane);
        }
        if (lane < head) {
            sBytes[(16 - head) + lane] = __ldg(srcBytes + lane);
        }
        if (lane < tailLen) {
            sBytes[16 + (nVec16 << 4) + lane] = __ldg(srcBytes + tailOff + lane);
        }
        __syncwarp();

        const uint8_t* blk = sBytes + (16 - head) + bLocal * 34;
        const uint16_t dBits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
        __half dHalf;
        memcpy(&dHalf, &dBits, sizeof(uint16_t));
        const float d = __half2float(dHalf);
        const uint8_t* qPtr = blk + 2 + (sub << 3);
        const float v0 = d * static_cast<float>(static_cast<int8_t>(qPtr[0]));
        const float v1 = d * static_cast<float>(static_cast<int8_t>(qPtr[1]));
        const float v2 = d * static_cast<float>(static_cast<int8_t>(qPtr[2]));
        const float v3 = d * static_cast<float>(static_cast<int8_t>(qPtr[3]));
        const float v4 = d * static_cast<float>(static_cast<int8_t>(qPtr[4]));
        const float v5 = d * static_cast<float>(static_cast<int8_t>(qPtr[5]));
        const float v6 = d * static_cast<float>(static_cast<int8_t>(qPtr[6]));
        const float v7 = d * static_cast<float>(static_cast<int8_t>(qPtr[7]));
        store8(out + ((bBase + bLocal) << 5) + (sub << 3), v0, v1, v2, v3, v4, v5, v6, v7);
        __syncwarp();
    }

    if (warpGlobal == 0) {
        const LongType b = (numFullGroups << 3) + bLocal;
        float dVal = 0.0f;
        if (b < numBlocks && sub == 0) {
            kernelspec::ggml::ScalarAccess access{wBytes + b * 34};
            dVal = static_cast<float>(access.half(0));
        }
        const float d = __shfl_sync(0xffffffffu, dVal, groupLeader);
        if (b < numBlocks) {
            const uint8_t* blk = wBytes + b * 34;
            const uint8_t* qPtr = blk + 2 + (sub << 3);
            const float v0 = d * static_cast<float>(static_cast<int8_t>(__ldg(qPtr + 0)));
            const float v1 = d * static_cast<float>(static_cast<int8_t>(__ldg(qPtr + 1)));
            const float v2 = d * static_cast<float>(static_cast<int8_t>(__ldg(qPtr + 2)));
            const float v3 = d * static_cast<float>(static_cast<int8_t>(__ldg(qPtr + 3)));
            const float v4 = d * static_cast<float>(static_cast<int8_t>(__ldg(qPtr + 4)));
            const float v5 = d * static_cast<float>(static_cast<int8_t>(__ldg(qPtr + 5)));
            const float v6 = d * static_cast<float>(static_cast<int8_t>(__ldg(qPtr + 6)));
            const float v7 = d * static_cast<float>(static_cast<int8_t>(__ldg(qPtr + 7)));
            store8(out + (b << 5) + (sub << 3), v0, v1, v2, v3, v4, v5, v6, v7);
        }
    }
}

// Round 148: LDG.128 warp-staged Q5_K dense dequantization (176 B -> 11 coalesced LDG.128/warp
// into 1,664 B SMEM vs 224 per-lane global loads = 20x fewer global load instructions!).
template <typename W>
SD_KERNEL __launch_bounds__(256, 4) static void ggmlQ5KDequantDenseBlockKernel(
    const uint8_t* __restrict__ wBytes,
    W* __restrict__ out,
    LongType numBlocks) {
    __shared__ __align__(16) uint4 sQ5Warp[8][13];
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int p = lane >> 3;
    const int g4 = lane & 7;
    const int s0 = p * 2;
    const int s1 = s0 + 1;
    const int sh0 = (s0 & 3) * 8;
    const int sh1 = (s1 & 3) * 8;
    const LongType warpGlobal = (static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const LongType totalWarps = (static_cast<LongType>(gridDim.x) * blockDim.x) >> 5;
    const bool aligned8 = ((reinterpret_cast<uintptr_t>(out) & 7u) == 0u);
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);

    for (LongType b = warpGlobal; b < numBlocks; b += totalWarps) {
        const uint8_t* blk = qmmStageRawBytes(sQ5Warp[warp], wBytes + b * 176, 176, lane);
        const float d = qmmReadSmemHalf(blk);
        const float dmin = qmmReadSmemHalf(blk + 2);
        const uint32_t scW0 = qmmReadSmemU32(blk + 4);
        const uint32_t scW1 = qmmReadSmemU32(blk + 8);
        const uint32_t ls0 = (scW0 >> sh0) & 255u;
        const uint32_t lm0 = (scW1 >> sh0) & 255u;
        const uint32_t ls1 = (scW0 >> sh1) & 255u;
        const uint32_t lm1 = (scW1 >> sh1) & 255u;
        int sc0, mn0, sc1, mn1;
        if (p < 2) {
            sc0 = static_cast<int>(ls0 & 63u); mn0 = static_cast<int>(lm0 & 63u);
            sc1 = static_cast<int>(ls1 & 63u); mn1 = static_cast<int>(lm1 & 63u);
        } else {
            const uint32_t scW2 = qmmReadSmemU32(blk + 12);
            const uint32_t pk0 = (scW2 >> sh0) & 255u;
            const uint32_t pk1 = (scW2 >> sh1) & 255u;
            sc0 = static_cast<int>((pk0 & 15u) | ((ls0 >> 6) << 4));
            mn0 = static_cast<int>((pk0 >> 4) | ((lm0 >> 6) << 4));
            sc1 = static_cast<int>((pk1 & 15u) | ((ls1 >> 6) << 4));
            mn1 = static_cast<int>((pk1 >> 4) | ((lm1 >> 6) << 4));
        }
        const float ds0 = d * static_cast<float>(sc0);
        const float dm0 = dmin * static_cast<float>(mn0);
        const float ds1 = d * static_cast<float>(sc1);
        const float dm1 = dmin * static_cast<float>(mn1);
        const uint32_t qh4 = qmmReadSmemU32(blk + 16 + (g4 << 2));
        const uint32_t q4 = qmmReadSmemU32(blk + 48 + p * 32 + (g4 << 2));
        float v0[4], v1[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t qb = (q4 >> (k * 8)) & 255u;
            const uint32_t qhb = (qh4 >> (k * 8)) & 255u;
            const int q0i = static_cast<int>(qb & 15u) | static_cast<int>(((qhb >> s0) & 1u) << 4);
            const int q1i = static_cast<int>(qb >> 4) | static_cast<int>(((qhb >> s1) & 1u) << 4);
            v0[k] = fmaf(ds0, static_cast<float>(q0i), -dm0);
            v1[k] = fmaf(ds1, static_cast<float>(q1i), -dm1);
        }
        W* dstBlk = out + (b << 8);
        ggmlDequantStoreVec4<W>(dstBlk + (s0 << 5) + (g4 << 2), v0[0], v0[1], v0[2], v0[3], aligned8, aligned16);
        ggmlDequantStoreVec4<W>(dstBlk + (s1 << 5) + (g4 << 2), v1[0], v1[1], v1[2], v1[3], aligned8, aligned16);
        __syncwarp();
    }
}

// Round 149: LDG.128 warp-staged + 4-elem/lane vectorized Q3_K dense dequantization
// (110 B -> <=7 coalesced LDG.128/warp into 1,152 B SMEM, 0 __shfl_sync, 2x uint2/float4 stores).
template <typename W>
SD_KERNEL __launch_bounds__(256, 4) static void ggmlQ3KDequantDenseBlockKernel(
    const uint8_t* __restrict__ wBytes,
    W* __restrict__ out,
    LongType numBlocks) {
    __shared__ __align__(16) uint4 sQ3Warp[8][9];
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int g0 = lane >> 3;        // 0..3 (qIdx)
    const int g1 = g0 + 4;           // 4..7
    const int sub = lane & 7;        // 0..7
    const int is = sub >> 2;         // 0..1
    const int s0 = 2 * g0 + is;
    const int s1 = 2 * g1 + is;
    const int qShift = 2 * g0;
    const LongType warpGlobal = (static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const LongType totalWarps = (static_cast<LongType>(gridDim.x) * blockDim.x) >> 5;
    const bool aligned8 = ((reinterpret_cast<uintptr_t>(out) & 7u) == 0u);
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);

    for (LongType b = warpGlobal; b < numBlocks; b += totalWarps) {
        const uint8_t* blk = qmmStageRawBytes(sQ3Warp[warp], wBytes + b * 110, 110, lane);
        const float d = qmmReadSmemHalf(blk + 108);
        const int low0  = (static_cast<int>(blk[96 + (s0 & 7)]) >> (4 * (s0 >> 3))) & 15;
        const int high0 = (static_cast<int>(blk[104 + (s0 & 3)]) >> (2 * (s0 >> 2))) & 3;
        const float sc0 = d * static_cast<float>((low0 | (high0 << 4)) - 32);
        const int low1  = (static_cast<int>(blk[96 + (s1 & 7)]) >> (4 * (s1 >> 3))) & 15;
        const int high1 = (static_cast<int>(blk[104 + (s1 & 3)]) >> (2 * (s1 >> 2))) & 3;
        const float sc1 = d * static_cast<float>((low1 | (high1 << 4)) - 32);

        const uint32_t hm4  = qmmReadSmemU32(blk + (sub << 2));
        const uint32_t qs40 = qmmReadSmemU32(blk + 32 + (sub << 2));
        const uint32_t qs41 = qmmReadSmemU32(blk + 64 + (sub << 2));
        float v0[4], v1[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int hm = static_cast<int>((hm4 >> (k * 8)) & 255u);
            const int q20 = static_cast<int>((qs40 >> (k * 8 + qShift)) & 3u);
            const int q0 = q20 - ((((~hm) >> g0) & 1) << 2);
            const int q21 = static_cast<int>((qs41 >> (k * 8 + qShift)) & 3u);
            const int q1 = q21 - ((((~hm) >> g1) & 1) << 2);
            v0[k] = sc0 * static_cast<float>(q0);
            v1[k] = sc1 * static_cast<float>(q1);
        }
        W* dstBlk = out + (b << 8);
        ggmlDequantStoreVec4<W>(dstBlk + (g0 << 5) + (sub << 2), v0[0], v0[1], v0[2], v0[3], aligned8, aligned16);
        ggmlDequantStoreVec4<W>(dstBlk + (g1 << 5) + (sub << 2), v1[0], v1[1], v1[2], v1[3], aligned8, aligned16);
        __syncwarp();
    }
}

// Round 149: LDG.128 warp-staged + 4-elem/lane vectorized Q2_K dense dequantization
// (84 B -> <=5 coalesced LDG.128/warp into 896 B SMEM, 0 __shfl_sync, 2x uint2/float4 stores).
template <typename W>
SD_KERNEL __launch_bounds__(256, 4) static void ggmlQ2KDequantDenseBlockKernel(
    const uint8_t* __restrict__ wBytes,
    W* __restrict__ out,
    LongType numBlocks) {
    __shared__ __align__(16) uint4 sQ2Warp[8][7];
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int g0 = lane >> 3;
    const int g1 = g0 + 4;
    const int sub = lane & 7;
    const int is = sub >> 2;
    const int s0 = 2 * g0 + is;
    const int s1 = 2 * g1 + is;
    const int qShift = 2 * g0;
    const LongType warpGlobal = (static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const LongType totalWarps = (static_cast<LongType>(gridDim.x) * blockDim.x) >> 5;
    const bool aligned8 = ((reinterpret_cast<uintptr_t>(out) & 7u) == 0u);
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);

    for (LongType b = warpGlobal; b < numBlocks; b += totalWarps) {
        const uint8_t* blk = qmmStageRawBytes(sQ2Warp[warp], wBytes + b * 84, 84, lane);
        const float d = qmmReadSmemHalf(blk + 80);
        const float dmin = qmmReadSmemHalf(blk + 82);
        const int sc0Byte = static_cast<int>(blk[s0]);
        const int sc1Byte = static_cast<int>(blk[s1]);
        const float ds0 = d * static_cast<float>(sc0Byte & 15);
        const float dm0 = dmin * static_cast<float>(sc0Byte >> 4);
        const float ds1 = d * static_cast<float>(sc1Byte & 15);
        const float dm1 = dmin * static_cast<float>(sc1Byte >> 4);

        const uint32_t qs40 = qmmReadSmemU32(blk + 16 + (sub << 2));
        const uint32_t qs41 = qmmReadSmemU32(blk + 48 + (sub << 2));
        float v0[4], v1[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int q0 = static_cast<int>((qs40 >> (k * 8 + qShift)) & 3u);
            const int q1 = static_cast<int>((qs41 >> (k * 8 + qShift)) & 3u);
            v0[k] = fmaf(ds0, static_cast<float>(q0), -dm0);
            v1[k] = fmaf(ds1, static_cast<float>(q1), -dm1);
        }
        W* dstBlk = out + (b << 8);
        ggmlDequantStoreVec4<W>(dstBlk + (g0 << 5) + (sub << 2), v0[0], v0[1], v0[2], v0[3], aligned8, aligned16);
        ggmlDequantStoreVec4<W>(dstBlk + (g1 << 5) + (sub << 2), v1[0], v1[1], v1[2], v1[3], aligned8, aligned16);
        __syncwarp();
    }
}

// ─── Blackwell (sm_100+) FP8 W8A8 prefill helpers ────────────────────────────
// On Blackwell (e.g. DGX Spark GB10 sm_121), FP8 E4M3 Tensor Cores deliver 2x
// the TFLOPS of BF16 and half the dequantized weight-scratch DRAM bandwidth
// (1 byte/elem vs 2 bytes/elem), with zero epilogue via cuBLASLt OUTER_VEC_32F.
static SD_DEVICE SD_INLINE uint16_t ggmlFloat2ToE4m3x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t packed = 0u;
    asm("{cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;}" : "=h"(packed) : "f"(lo), "f"(hi));
    return packed;
#else
    (void)lo; (void)hi;
    return 0u;
#endif
}

static SD_DEVICE SD_INLINE uint8_t ggmlFloatToE4m3(float v) {
    return static_cast<uint8_t>(ggmlFloat2ToE4m3x2(v, 0.0f) & 0xFFu);
}

// 1 block (256 threads = 8 warps) per output row n: header-only Pass 1 scale bound (16 B/block,
// 9x less traffic than scanning qs[], caching uint4 headers in SMEM for K <= 32768) + 2x-prefetched
// vectorized 1-pass Q4_K -> FP8 E4M3 quantization (e4m3x2 paired cvt, 4-byte coalesced stores).
SD_KERNEL __launch_bounds__(256, 4) static void ggmlQ4KDequantToFp8PerRowKernel(
    const uint8_t* __restrict__ wBytes,
    uint8_t* __restrict__ wFp8Out,
    float* __restrict__ wRowScaleOut,
    LongType N,
    LongType K,
    LongType numBlocks) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int numWarps = static_cast<int>(blockDim.x) >> 5;
    const int pairIdx = lane >> 3;
    const int sub = lane & 7;
    const int s0 = pairIdx * 2;
    const int s1 = s0 + 1;
    const int qsOff = 16 + pairIdx * 32 + sub * 4;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(wBytes) & 15u) == 0);
    const bool cacheHdrs = aligned16 && (numBlocks <= 128);
    __shared__ float warpMax[8];
    __shared__ float sInvScale;
    __shared__ uint4 sHdr[128];

    auto writeQ4KBlockFp8 = [&](uint8_t* dstBlk, float ds0, float dm0, float ds1, float dm1, uint32_t q4) {
        const uint16_t lo01 = ggmlFloat2ToE4m3x2(
            ds0 * static_cast<float>(q4 & 0x0Fu) - dm0,
            ds0 * static_cast<float>((q4 >> 8) & 0x0Fu) - dm0);
        const uint16_t lo23 = ggmlFloat2ToE4m3x2(
            ds0 * static_cast<float>((q4 >> 16) & 0x0Fu) - dm0,
            ds0 * static_cast<float>((q4 >> 24) & 0x0Fu) - dm0);
        const uint32_t loWord = static_cast<uint32_t>(lo01) | (static_cast<uint32_t>(lo23) << 16);

        const uint16_t hi01 = ggmlFloat2ToE4m3x2(
            ds1 * static_cast<float>((q4 >> 4) & 0x0Fu) - dm1,
            ds1 * static_cast<float>((q4 >> 12) & 0x0Fu) - dm1);
        const uint16_t hi23 = ggmlFloat2ToE4m3x2(
            ds1 * static_cast<float>((q4 >> 20) & 0x0Fu) - dm1,
            ds1 * static_cast<float>(q4 >> 28) - dm1);
        const uint32_t hiWord = static_cast<uint32_t>(hi01) | (static_cast<uint32_t>(hi23) << 16);

        // Reorder across the warp via register shuffles so all 32 lanes emit ONE contiguous
        // 256-byte streaming STG.64 (uint2 __stcs) store per block, preserving L2 activations.
        const int sb = lane >> 2;
        const int src0 = ((sb >> 1) << 3) | ((lane & 3) << 1);
        const bool pickHi = (sb & 1) != 0;
        const uint32_t l0 = __shfl_sync(0xFFFFFFFFu, loWord, src0);
        const uint32_t h0 = __shfl_sync(0xFFFFFFFFu, hiWord, src0);
        const uint32_t l1 = __shfl_sync(0xFFFFFFFFu, loWord, src0 + 1);
        const uint32_t h1 = __shfl_sync(0xFFFFFFFFu, hiWord, src0 + 1);
        __stcs(reinterpret_cast<uint2*>(dstBlk) + lane,
               make_uint2(pickHi ? h0 : l0, pickHi ? h1 : l1));
    };

    for (LongType n = static_cast<LongType>(blockIdx.x); n < N; n += static_cast<LongType>(gridDim.x)) {
        const uint8_t* wRow = wBytes + n * numBlocks * 144;
        float localMax = 0.0f;

        // Pass 1: 32 blocks per step (8 threads per block = 1 thread per sub-block), header-only.
        const int s = tid & 7;
        for (LongType b = static_cast<LongType>(tid >> 3); b < numBlocks; b += 32) {
            const uint8_t* blk = wRow + b * 144;
            float d, dmin;
            int scale, minV;
            if (aligned16) {
                const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
                if (cacheHdrs && s == 0) {
                    sHdr[b] = hdr;
                }
                const float2 ddmin = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
                d = ddmin.x;
                dmin = ddmin.y;
                const int sh = (s & 3) * 8;
                const uint32_t lowScale = (hdr.y >> sh) & 0xFFu;
                const uint32_t lowMin   = (hdr.z >> sh) & 0xFFu;
                const uint32_t packed   = (hdr.w >> sh) & 0xFFu;
                const bool hi = (s >= 4);
                scale = static_cast<int>(hi ? ((packed & 15u) | ((lowScale >> 6) << 4)) : (lowScale & 63u));
                minV  = static_cast<int>(hi ? ((packed >> 4)  | ((lowMin >> 6) << 4))   : (lowMin & 63u));
            } else {
                kernelspec::ggml::ScalarAccess access{blk};
                const int lowScale = static_cast<int>(blk[4 + (s & 3)]);
                const int lowMin   = static_cast<int>(blk[8 + (s & 3)]);
                const int packed   = static_cast<int>(blk[12 + (s & 3)]);
                scale = (s < 4) ? (lowScale & 63) : ((packed & 15) | ((lowScale >> 6) << 4));
                minV  = (s < 4) ? (lowMin & 63)   : ((packed >> 4) | ((lowMin >> 6) << 4));
                d    = static_cast<float>(access.half(0));
                dmin = static_cast<float>(access.half(2));
            }
            const float dScale = d * static_cast<float>(scale);
            const float dMin   = dmin * static_cast<float>(minV);
            const float lo = fabsf(dMin);
            const float hi = fabsf(dScale * 15.0f - dMin);
            if (isfinite(lo) && lo > localMax) localMax = lo;
            if (isfinite(hi) && hi > localMax) localMax = hi;
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other = __shfl_down_sync(0xffffffffu, localMax, offset);
            if (other > localMax) localMax = other;
        }
        if (lane == 0) warpMax[warp] = localMax;
        __syncthreads();
        if (warp == 0) {
            float bMax = lane < numWarps ? warpMax[lane] : 0.0f;
            #pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                const float other = __shfl_down_sync(0xffffffffu, bMax, offset);
                if (other > bMax) bMax = other;
            }
            if (lane == 0) {
                const bool valid = bMax > 0.0f && isfinite(bMax);
                wRowScaleOut[n] = valid ? (bMax / 448.0f) : 1.0f;
                sInvScale = valid ? (448.0f / bMax) : 0.0f;
            }
        }
        __syncthreads();

        const float invScale = sInvScale;
        uint8_t* dstRow = wFp8Out + n * K;
        if (cacheHdrs) {
            LongType b = warp;
            for (; b + numWarps < numBlocks; b += numWarps * 2) {
                const LongType b1 = b + numWarps;
                const uint32_t q4_0 = __ldg(reinterpret_cast<const uint32_t*>(wRow + b * 144 + qsOff));
                const uint32_t q4_1 = __ldg(reinterpret_cast<const uint32_t*>(wRow + b1 * 144 + qsOff));
                const uint4 hdr0 = sHdr[b];
                const uint4 hdr1 = sHdr[b1];
                float ds0, dm0, ds1, dm1;
                qmmDecodeQ4KHeaderUint4<float>(hdr0, pairIdx, s0, ds0, dm0, ds1, dm1);
                writeQ4KBlockFp8(dstRow + (b << 8), ds0 * invScale, dm0 * invScale, ds1 * invScale, dm1 * invScale, q4_0);
                qmmDecodeQ4KHeaderUint4<float>(hdr1, pairIdx, s0, ds0, dm0, ds1, dm1);
                writeQ4KBlockFp8(dstRow + (b1 << 8), ds0 * invScale, dm0 * invScale, ds1 * invScale, dm1 * invScale, q4_1);
            }
            for (; b < numBlocks; b += numWarps) {
                const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(wRow + b * 144 + qsOff));
                float ds0, dm0, ds1, dm1;
                qmmDecodeQ4KHeaderUint4<float>(sHdr[b], pairIdx, s0, ds0, dm0, ds1, dm1);
                writeQ4KBlockFp8(dstRow + (b << 8), ds0 * invScale, dm0 * invScale, ds1 * invScale, dm1 * invScale, q4);
            }
        } else {
            for (LongType b = warp; b < numBlocks; b += numWarps) {
                const uint8_t* blk = wRow + b * 144;
                float ds0, dm0, ds1, dm1;
                uint32_t q4;
                qmmLoadQ4KHeaderAndQs<float>(blk, aligned16, pairIdx, s0, s1, qsOff, ds0, dm0, ds1, dm1, q4);
                writeQ4KBlockFp8(dstRow + (b << 8), ds0 * invScale, dm0 * invScale, ds1 * invScale, dm1 * invScale, q4);
            }
        }
        __syncthreads();
    }
}

// 1 block (256 threads = 8 warps) per output row n: header-only Pass 1 scale bound (18 B/block,
// 11.7x less traffic than scanning ql[]/qh[]) + 2x-prefetched 1-pass Q6_K -> FP8 E4M3 quantization.
// Because Q6_K val(q) = d * sc * (q - 32) with q in [0, 63], |val(q)| <= |d * sc| * 32.
SD_KERNEL __launch_bounds__(256, 4) static void ggmlQ6KDequantToFp8PerRowKernel(
    const uint8_t* __restrict__ wBytes,
    uint8_t* __restrict__ wFp8Out,
    float* __restrict__ wRowScaleOut,
    LongType N,
    LongType K,
    LongType numBlocks) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int is = lane >> 4;
    const int warp = tid >> 5;
    const int numWarps = static_cast<int>(blockDim.x) >> 5;
    const bool cacheHdrs = (numBlocks <= 128);
    __shared__ float warpMax[8];
    __shared__ float sInvScale;
    __shared__ float sD[128];
    __shared__ int8_t sSc[128][16];
    __shared__ alignas(16) uint32_t sWarpOut[8][64];  // 256 B per warp for contiguous 256B STG.64 stores

    for (LongType n = static_cast<LongType>(blockIdx.x); n < N; n += static_cast<LongType>(gridDim.x)) {
        const uint8_t* wRow = wBytes + n * numBlocks * 210;
        float localMax = 0.0f;

        // Pass 1: 16 blocks per step (16 threads per block = 1 thread per sub-block), header-only.
        // Cache d and sc[16] in SMEM for numBlocks <= 128 (K <= 32768) so Pass 2 avoids tail re-reads.
        const int s = tid & 15;
        for (LongType b = static_cast<LongType>(tid >> 4); b < numBlocks; b += 16) {
            const uint8_t* blk = wRow + b * 210;
            kernelspec::ggml::ScalarAccess access{blk};
            const float d = static_cast<float>(access.half(208));
            const int8_t sc = static_cast<int8_t>(blk[192 + s]);
            if (cacheHdrs) {
                sSc[b][s] = sc;
                if (s == 0) {
                    sD[b] = d;
                }
            }
            const float a = fabsf(d * static_cast<float>(sc)) * 32.0f;
            if (isfinite(a) && a > localMax) localMax = a;
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other = __shfl_down_sync(0xffffffffu, localMax, offset);
            if (other > localMax) localMax = other;
        }
        if (lane == 0) warpMax[warp] = localMax;
        __syncthreads();
        if (warp == 0) {
            float bMax = lane < numWarps ? warpMax[lane] : 0.0f;
            #pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                const float other = __shfl_down_sync(0xffffffffu, bMax, offset);
                if (other > bMax) bMax = other;
            }
            if (lane == 0) {
                const bool valid = bMax > 0.0f && isfinite(bMax);
                wRowScaleOut[n] = valid ? (bMax / 448.0f) : 1.0f;
                sInvScale = valid ? (448.0f / bMax) : 0.0f;
            }
        }
        __syncthreads();

        const float invScale = sInvScale;
        uint8_t* dstRow = wFp8Out + n * K;
        const bool vecAligned4 = ((reinterpret_cast<uintptr_t>(wBytes) & 1u) == 0u) &&
                                 ((reinterpret_cast<uintptr_t>(wFp8Out) & 7u) == 0u);
        if (vecAligned4) {
            const int halfIdx   = lane >> 4;
            const int qPair     = (lane >> 3) & 1;
            const int chunk     = lane & 7;
            const int isQPair   = chunk >> 2;
            const int l0        = chunk * 4;
            const int qlOff     = halfIdx * 64 + qPair * 32 + l0;
            const int qhOff     = 128 + halfIdx * 32 + l0;
            const int dstWord   = halfIdx * 32 + qPair * 8 + chunk;
            const int scLoIdx   = halfIdx * 8 + qPair * 2 + isQPair;
            const int scHiIdx   = scLoIdx + 4;
            const int qhShiftLo = qPair * 2;
            const int qhShiftHi = qhShiftLo + 4;
            const int qhSrcLane = lane & ~8;

            auto emitQ6BlockFp8 = [&](LongType blkIdx, float dsLo, float dsHi, uint32_t ql4, uint32_t qh4) {
                const float sLo = dsLo * invScale;
                const float sHi = dsHi * invScale;
                const uint32_t qlB0 = ql4 & 0xFFu;
                const uint32_t qlB1 = (ql4 >> 8) & 0xFFu;
                const uint32_t qlB2 = (ql4 >> 16) & 0xFFu;
                const uint32_t qlB3 = ql4 >> 24;
                const uint32_t qhB0 = qh4 & 0xFFu;
                const uint32_t qhB1 = (qh4 >> 8) & 0xFFu;
                const uint32_t qhB2 = (qh4 >> 16) & 0xFFu;
                const uint32_t qhB3 = qh4 >> 24;
                const uint16_t lo01 = ggmlFloat2ToE4m3x2(
                    sLo * static_cast<float>((static_cast<int>(qlB0 & 0xFu) | (static_cast<int>((qhB0 >> qhShiftLo) & 3u) << 4)) - 32),
                    sLo * static_cast<float>((static_cast<int>(qlB1 & 0xFu) | (static_cast<int>((qhB1 >> qhShiftLo) & 3u) << 4)) - 32));
                const uint16_t lo23 = ggmlFloat2ToE4m3x2(
                    sLo * static_cast<float>((static_cast<int>(qlB2 & 0xFu) | (static_cast<int>((qhB2 >> qhShiftLo) & 3u) << 4)) - 32),
                    sLo * static_cast<float>((static_cast<int>(qlB3 & 0xFu) | (static_cast<int>((qhB3 >> qhShiftLo) & 3u) << 4)) - 32));
                sWarpOut[warp][dstWord] =
                    static_cast<uint32_t>(lo01) | (static_cast<uint32_t>(lo23) << 16);

                const uint16_t hi01 = ggmlFloat2ToE4m3x2(
                    sHi * static_cast<float>((static_cast<int>(qlB0 >> 4) | (static_cast<int>((qhB0 >> qhShiftHi) & 3u) << 4)) - 32),
                    sHi * static_cast<float>((static_cast<int>(qlB1 >> 4) | (static_cast<int>((qhB1 >> qhShiftHi) & 3u) << 4)) - 32));
                const uint16_t hi23 = ggmlFloat2ToE4m3x2(
                    sHi * static_cast<float>((static_cast<int>(qlB2 >> 4) | (static_cast<int>((qhB2 >> qhShiftHi) & 3u) << 4)) - 32),
                    sHi * static_cast<float>((static_cast<int>(qlB3 >> 4) | (static_cast<int>((qhB3 >> qhShiftHi) & 3u) << 4)) - 32));
                sWarpOut[warp][dstWord + 16] =
                    static_cast<uint32_t>(hi01) | (static_cast<uint32_t>(hi23) << 16);

                __syncwarp();
                __stcs(reinterpret_cast<uint2*>(dstRow + (blkIdx << 8)) + lane,
                       reinterpret_cast<const uint2*>(sWarpOut[warp])[lane]);
            };

            const bool blkEvenAligned4 = (((reinterpret_cast<uintptr_t>(wRow) & 3u) == 0u) && ((warp & 1) == 0)) ||
                                         (((reinterpret_cast<uintptr_t>(wRow) & 3u) == 2u) && ((warp & 1) == 1));
            LongType b = warp;
            for (; b + numWarps < numBlocks; b += numWarps * 2) {
                const LongType b1 = b + numWarps;
                const uint8_t* blk0 = wRow + b * 210;
                const uint8_t* blk1 = wRow + b1 * 210;
                uint32_t ql0, qh0, ql1, qh1;
                if (blkEvenAligned4) {
                    ql0 = qmmLoadU32FromU16Aligned<true>(blk0 + qlOff);
                    qh0 = (qPair == 0) ? qmmLoadU32FromU16Aligned<true>(blk0 + qhOff) : 0u;
                    ql1 = qmmLoadU32FromU16Aligned<true>(blk1 + qlOff);
                    qh1 = (qPair == 0) ? qmmLoadU32FromU16Aligned<true>(blk1 + qhOff) : 0u;
                } else {
                    ql0 = qmmLoadU32FromU16Aligned<false>(blk0 + qlOff);
                    qh0 = (qPair == 0) ? qmmLoadU32FromU16Aligned<false>(blk0 + qhOff) : 0u;
                    ql1 = qmmLoadU32FromU16Aligned<false>(blk1 + qlOff);
                    qh1 = (qPair == 0) ? qmmLoadU32FromU16Aligned<false>(blk1 + qhOff) : 0u;
                }
                qh0 = __shfl_sync(0xFFFFFFFFu, qh0, qhSrcLane);
                qh1 = __shfl_sync(0xFFFFFFFFu, qh1, qhSrcLane);
                float dsLo0, dsHi0, dsLo1, dsHi1;
                if (cacheHdrs) {
                    const float d0 = sD[b];
                    const float d1 = sD[b1];
                    dsLo0 = d0 * static_cast<float>(sSc[b][scLoIdx]);
                    dsHi0 = d0 * static_cast<float>(sSc[b][scHiIdx]);
                    dsLo1 = d1 * static_cast<float>(sSc[b1][scLoIdx]);
                    dsHi1 = d1 * static_cast<float>(sSc[b1][scHiIdx]);
                } else {
                    qmmLoadQ6KBlockMetaQPair<float>(blk0, lane, halfIdx, qPair, isQPair, dsLo0, dsHi0);
                    qmmLoadQ6KBlockMetaQPair<float>(blk1, lane, halfIdx, qPair, isQPair, dsLo1, dsHi1);
                }
                emitQ6BlockFp8(b,  dsLo0, dsHi0, ql0, qh0);
                emitQ6BlockFp8(b1, dsLo1, dsHi1, ql1, qh1);
            }
            for (; b < numBlocks; b += numWarps) {
                const uint8_t* blk = wRow + b * 210;
                const uint32_t ql = blkEvenAligned4
                    ? qmmLoadU32FromU16Aligned<true>(blk + qlOff)
                    : qmmLoadU32FromU16Aligned<false>(blk + qlOff);
                uint32_t qh = (qPair == 0)
                    ? (blkEvenAligned4 ? qmmLoadU32FromU16Aligned<true>(blk + qhOff)
                                       : qmmLoadU32FromU16Aligned<false>(blk + qhOff))
                    : 0u;
                qh = __shfl_sync(0xFFFFFFFFu, qh, qhSrcLane);
                float dsLo, dsHi;
                if (cacheHdrs) {
                    const float d0 = sD[b];
                    dsLo = d0 * static_cast<float>(sSc[b][scLoIdx]);
                    dsHi = d0 * static_cast<float>(sSc[b][scHiIdx]);
                } else {
                    qmmLoadQ6KBlockMetaQPair<float>(blk, lane, halfIdx, qPair, isQPair, dsLo, dsHi);
                }
                emitQ6BlockFp8(b, dsLo, dsHi, ql, qh);
            }
        } else {
            for (LongType b = warp; b < numBlocks; b += numWarps) {
                const uint8_t* blk = wRow + b * 210;
                kernelspec::ggml::ScalarAccess access{blk};
                const float dScaled = static_cast<float>(access.half(208)) * invScale;
                uint8_t* dstBlk = dstRow + (b << 8);
                #pragma unroll
                for (int halfIdx = 0; halfIdx < 2; ++halfIdx) {
                    const uint8_t ql0 = blk[halfIdx * 64 + lane];
                    const uint8_t ql1 = blk[halfIdx * 64 + 32 + lane];
                    const uint8_t qh  = blk[128 + halfIdx * 32 + lane];
                    const int scBase  = 192 + halfIdx * 8 + is;
                    uint8_t* hDst = dstBlk + halfIdx * 128 + lane;
                    hDst[0]  = ggmlFloatToE4m3(dScaled * static_cast<float>(static_cast<int8_t>(blk[scBase]))     * static_cast<float>((static_cast<int>(ql0 & 0xF) | (static_cast<int>(qh & 3) << 4)) - 32));
                    hDst[32] = ggmlFloatToE4m3(dScaled * static_cast<float>(static_cast<int8_t>(blk[scBase + 2])) * static_cast<float>((static_cast<int>(ql1 & 0xF) | (static_cast<int>((qh >> 2) & 3) << 4)) - 32));
                    hDst[64] = ggmlFloatToE4m3(dScaled * static_cast<float>(static_cast<int8_t>(blk[scBase + 4])) * static_cast<float>((static_cast<int>(ql0 >> 4)  | (static_cast<int>((qh >> 4) & 3) << 4)) - 32));
                    hDst[96] = ggmlFloatToE4m3(dScaled * static_cast<float>(static_cast<int8_t>(blk[scBase + 6])) * static_cast<float>((static_cast<int>(ql1 >> 4)  | (static_cast<int>((qh >> 6) & 3) << 4)) - 32));
                }
            }
        }
        __syncthreads();
    }
}

// 1 block (256 threads) per token row m: quantize dense activations to FP8 E4M3 + per-row scale.
// For 16B-aligned FP16/BF16 rows with K <= 8192 (16 KiB), caches the uint4 row in shared memory
// during Pass 1 so Pass 2 performs zero DRAM re-reads.
template <typename ActT>
SD_KERNEL __launch_bounds__(256, 6) static void ggmlQuantizeActToFp8PerRowKernel(
    const ActT* __restrict__ act,
    uint8_t* __restrict__ actFp8Out,
    float* __restrict__ xRowScaleOut,
    LongType M,
    LongType K) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int numWarps = static_cast<int>(blockDim.x) >> 5;
    __shared__ float warpMax[8];
    __shared__ float sInvScale;
    constexpr LongType kMaxCachedVecs = 1024;  // 1024 * 16B = 16 KiB (covers K <= 8192 FP16/BF16)
    __shared__ uint4 sRowCache[kMaxCachedVecs];

    for (LongType m = static_cast<LongType>(blockIdx.x); m < M; m += static_cast<LongType>(gridDim.x)) {
        const ActT* srcRow = act + m * K;
        uint8_t* dstRow = actFp8Out + m * K;
        float localMax = 0.0f;

        bool vecFast = false;
        if constexpr (std::is_same<ActT, float16>::value || std::is_same<ActT, bfloat16>::value) {
            vecFast = ((reinterpret_cast<uintptr_t>(srcRow) & 15u) == 0u) && ((K & 7) == 0);
        }

        const LongType vecs = K >> 3;
        const bool useSmemCache = vecFast && (vecs <= kMaxCachedVecs);

        if constexpr (std::is_same<ActT, float16>::value || std::is_same<ActT, bfloat16>::value) {
            if (vecFast) {
                const auto* srcVec = reinterpret_cast<const uint4*>(srcRow);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                uint32_t accMax = 0u;
                for (LongType i = tid; i < vecs; i += static_cast<int>(blockDim.x)) {
                    const uint4 raw = __ldg(srcVec + i);
                    if (useSmemCache) sRowCache[i] = raw;
                    const uint32_t m01 = raw.x & 0x7FFF7FFFu;
                    const uint32_t m23 = raw.y & 0x7FFF7FFFu;
                    const uint32_t m45 = raw.z & 0x7FFF7FFFu;
                    const uint32_t m67 = raw.w & 0x7FFF7FFFu;
                    uint32_t p0, p1, p;
                    if constexpr (std::is_same<ActT, float16>::value) {
                        asm("max.f16x2 %0, %1, %2;" : "=r"(p0) : "r"(m01), "r"(m23));
                        asm("max.f16x2 %0, %1, %2;" : "=r"(p1) : "r"(m45), "r"(m67));
                        asm("max.f16x2 %0, %1, %2;" : "=r"(p)  : "r"(p0), "r"(p1));
                        asm("max.f16x2 %0, %1, %2;" : "=r"(accMax) : "r"(accMax), "r"(p));
                    } else {
                        asm("max.bf16x2 %0, %1, %2;" : "=r"(p0) : "r"(m01), "r"(m23));
                        asm("max.bf16x2 %0, %1, %2;" : "=r"(p1) : "r"(m45), "r"(m67));
                        asm("max.bf16x2 %0, %1, %2;" : "=r"(p)  : "r"(p0), "r"(p1));
                        asm("max.bf16x2 %0, %1, %2;" : "=r"(accMax) : "r"(accMax), "r"(p));
                    }
                }
                if constexpr (std::is_same<ActT, float16>::value) {
                    const float2 pm = __half22float2(*reinterpret_cast<const __half2*>(&accMax));
                    localMax = fmaxf(pm.x, pm.y);
                } else {
                    localMax = fmaxf(__uint_as_float((accMax & 0xFFFFu) << 16),
                                     __uint_as_float(accMax & 0xFFFF0000u));
                }
                constexpr float kFiniteLimit = std::is_same<ActT, float16>::value ? 65536.0f : 3.4e38f;
                if (__builtin_expect(!(localMax < kFiniteLimit), 0)) {
                    localMax = 0.0f;
                    for (LongType i = tid; i < vecs; i += static_cast<int>(blockDim.x)) {
                        const uint4 raw = useSmemCache ? sRowCache[i] : __ldg(srcVec + i);
                        float f[8];
                        if constexpr (std::is_same<ActT, float16>::value) {
                            const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
                            const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
                            const float2 a45 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
                            const float2 a67 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
                            f[0] = fabsf(a01.x); f[1] = fabsf(a01.y); f[2] = fabsf(a23.x); f[3] = fabsf(a23.y);
                            f[4] = fabsf(a45.x); f[5] = fabsf(a45.y); f[6] = fabsf(a67.x); f[7] = fabsf(a67.y);
                        } else {
                            f[0] = fabsf(__uint_as_float((raw.x & 0xFFFFu) << 16));
                            f[1] = fabsf(__uint_as_float(raw.x & 0xFFFF0000u));
                            f[2] = fabsf(__uint_as_float((raw.y & 0xFFFFu) << 16));
                            f[3] = fabsf(__uint_as_float(raw.y & 0xFFFF0000u));
                            f[4] = fabsf(__uint_as_float((raw.z & 0xFFFFu) << 16));
                            f[5] = fabsf(__uint_as_float(raw.z & 0xFFFF0000u));
                            f[6] = fabsf(__uint_as_float((raw.w & 0xFFFFu) << 16));
                            f[7] = fabsf(__uint_as_float(raw.w & 0xFFFF0000u));
                        }
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            if (isfinite(f[j]) && f[j] > localMax) localMax = f[j];
                        }
                    }
                }
#else
                for (LongType i = tid; i < vecs; i += static_cast<int>(blockDim.x)) {
                    const uint4 raw = __ldg(srcVec + i);
                    if (useSmemCache) sRowCache[i] = raw;
                    float f0, f1, f2, f3, f4, f5, f6, f7;
                    if constexpr (std::is_same<ActT, float16>::value) {
                        const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
                        const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
                        const float2 a45 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
                        const float2 a67 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
                        f0 = fabsf(a01.x); f1 = fabsf(a01.y); f2 = fabsf(a23.x); f3 = fabsf(a23.y);
                        f4 = fabsf(a45.x); f5 = fabsf(a45.y); f6 = fabsf(a67.x); f7 = fabsf(a67.y);
                    } else {
                        f0 = fabsf(__uint_as_float((raw.x & 0xFFFFu) << 16));
                        f1 = fabsf(__uint_as_float(raw.x & 0xFFFF0000u));
                        f2 = fabsf(__uint_as_float((raw.y & 0xFFFFu) << 16));
                        f3 = fabsf(__uint_as_float(raw.y & 0xFFFF0000u));
                        f4 = fabsf(__uint_as_float((raw.z & 0xFFFFu) << 16));
                        f5 = fabsf(__uint_as_float(raw.z & 0xFFFF0000u));
                        f6 = fabsf(__uint_as_float((raw.w & 0xFFFFu) << 16));
                        f7 = fabsf(__uint_as_float(raw.w & 0xFFFF0000u));
                    }
                    if (isfinite(f0) && f0 > localMax) localMax = f0;
                    if (isfinite(f1) && f1 > localMax) localMax = f1;
                    if (isfinite(f2) && f2 > localMax) localMax = f2;
                    if (isfinite(f3) && f3 > localMax) localMax = f3;
                    if (isfinite(f4) && f4 > localMax) localMax = f4;
                    if (isfinite(f5) && f5 > localMax) localMax = f5;
                    if (isfinite(f6) && f6 > localMax) localMax = f6;
                    if (isfinite(f7) && f7 > localMax) localMax = f7;
                }
#endif
            } else {
                for (LongType k = tid; k < K; k += static_cast<int>(blockDim.x)) {
                    const float a = fabsf(static_cast<float>(srcRow[k]));
                    if (isfinite(a) && a > localMax) localMax = a;
                }
            }
        } else {
            for (LongType k = tid; k < K; k += static_cast<int>(blockDim.x)) {
                const float a = fabsf(static_cast<float>(srcRow[k]));
                if (isfinite(a) && a > localMax) localMax = a;
            }
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other = __shfl_down_sync(0xffffffffu, localMax, offset);
            if (other > localMax) localMax = other;
        }
        if (lane == 0) warpMax[warp] = localMax;
        __syncthreads();
        if (warp == 0) {
            float bMax = lane < numWarps ? warpMax[lane] : 0.0f;
            #pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                const float other = __shfl_down_sync(0xffffffffu, bMax, offset);
                if (other > bMax) bMax = other;
            }
            if (lane == 0) {
                const bool valid = bMax > 0.0f && isfinite(bMax);
                xRowScaleOut[m] = valid ? (bMax / 448.0f) : 1.0f;
                sInvScale = valid ? (448.0f / bMax) : 0.0f;
            }
        }
        __syncthreads();

        const float invScale = sInvScale;
        if constexpr (std::is_same<ActT, float16>::value || std::is_same<ActT, bfloat16>::value) {
            if (vecFast) {
                const auto* srcVec = reinterpret_cast<const uint4*>(srcRow);
                auto* dstVec = reinterpret_cast<uint2*>(dstRow);
                for (LongType i = tid; i < vecs; i += static_cast<int>(blockDim.x)) {
                    const uint4 raw = useSmemCache ? sRowCache[i] : __ldg(srcVec + i);
                    float f0, f1, f2, f3, f4, f5, f6, f7;
                    if constexpr (std::is_same<ActT, float16>::value) {
                        const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
                        const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
                        const float2 a45 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
                        const float2 a67 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
                        f0 = a01.x; f1 = a01.y; f2 = a23.x; f3 = a23.y;
                        f4 = a45.x; f5 = a45.y; f6 = a67.x; f7 = a67.y;
                    } else {
                        f0 = __uint_as_float((raw.x & 0xFFFFu) << 16);
                        f1 = __uint_as_float(raw.x & 0xFFFF0000u);
                        f2 = __uint_as_float((raw.y & 0xFFFFu) << 16);
                        f3 = __uint_as_float(raw.y & 0xFFFF0000u);
                        f4 = __uint_as_float((raw.z & 0xFFFFu) << 16);
                        f5 = __uint_as_float(raw.z & 0xFFFF0000u);
                        f6 = __uint_as_float((raw.w & 0xFFFFu) << 16);
                        f7 = __uint_as_float(raw.w & 0xFFFF0000u);
                    }
                    const uint16_t p0 = ggmlFloat2ToE4m3x2(f0 * invScale, f1 * invScale);
                    const uint16_t p1 = ggmlFloat2ToE4m3x2(f2 * invScale, f3 * invScale);
                    const uint16_t p2 = ggmlFloat2ToE4m3x2(f4 * invScale, f5 * invScale);
                    const uint16_t p3 = ggmlFloat2ToE4m3x2(f6 * invScale, f7 * invScale);
                    __stcs(dstVec + i, make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                                                  static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16)));
                }
                __syncthreads();
                continue;
            }
        }
        for (LongType k = tid; k < K; k += static_cast<int>(blockDim.x)) {
            dstRow[k] = ggmlFloatToE4m3(static_cast<float>(srcRow[k]) * invScale);
        }
        __syncthreads();
    }
}

// Dedicated low-register (__launch_bounds__(256, 6)) zero-division row-persistent vec8 outer-scale
// epilogue for aligned Tier-2 FP8 W8A8 prefill. Split out from the vec4 fallback so nvcc does not
// union register files (keeps REG<=32..40, 6-8 CTAs/SM instead of REG=64), and supports ctasPerRow
// splitting so mid-M calls (e.g. M=64..256) keep all SMs 100% saturated.
template <typename OutT>
SD_KERNEL __launch_bounds__(256, 6) static void ggmlApplyOuterScaleRowVec8Kernel(
    const float* __restrict__ fp32Strip,
    const float* __restrict__ xRowScale,
    const float* __restrict__ wColScale,
    OutT* __restrict__ zOut,
    LongType outLd,
    LongType colStart,
    LongType rows,
    LongType stripCols,
    unsigned int ctasPerRow) {
    const LongType vec8PerRow = stripCols >> 3;
    const unsigned int colPhase = (ctasPerRow > 1u) ? (blockIdx.x % ctasPerRow) : 0u;
    const LongType r0 = static_cast<LongType>((ctasPerRow > 1u) ? (blockIdx.x / ctasPerRow) : blockIdx.x);
    const LongType rowStep = static_cast<LongType>((ctasPerRow > 1u) ? (gridDim.x / ctasPerRow) : gridDim.x);
    const LongType c8Start = static_cast<LongType>(colPhase) * 256LL + static_cast<LongType>(threadIdx.x);
    const LongType colStep = static_cast<LongType>(ctasPerRow) * 256LL;
    const float4* wsBase = reinterpret_cast<const float4*>(wColScale + colStart);
    for (LongType r = r0; r < rows; r += rowStep) {
        const float xs = __ldg(xRowScale + r);
        const float4* inRow = reinterpret_cast<const float4*>(fp32Strip + r * stripCols);
        OutT* outRow = zOut + r * outLd + colStart;
        for (LongType c8 = c8Start; c8 < vec8PerRow; c8 += colStep) {
            const LongType c4Idx = c8 << 1;
            const float4 v0 = __ldcs(inRow + c4Idx);
            const float4 v1 = __ldcs(inRow + c4Idx + 1);
            const float4 ws0 = __ldg(wsBase + c4Idx);
            const float4 ws1 = __ldg(wsBase + c4Idx + 1);
            if constexpr (std::is_same<OutT, float16>::value) {
                const __half2 h01 = __floats2half2_rn(v0.x * xs * ws0.x, v0.y * xs * ws0.y);
                const __half2 h23 = __floats2half2_rn(v0.z * xs * ws0.z, v0.w * xs * ws0.w);
                const __half2 h45 = __floats2half2_rn(v1.x * xs * ws1.x, v1.y * xs * ws1.y);
                const __half2 h67 = __floats2half2_rn(v1.z * xs * ws1.z, v1.w * xs * ws1.w);
                reinterpret_cast<uint4*>(outRow)[c8] = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&h01),
                    *reinterpret_cast<const uint32_t*>(&h23),
                    *reinterpret_cast<const uint32_t*>(&h45),
                    *reinterpret_cast<const uint32_t*>(&h67));
            } else if constexpr (std::is_same<OutT, bfloat16>::value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                uint32_t b01, b23, b45, b67;
                asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(b01) : "f"(v0.x * xs * ws0.x), "f"(v0.y * xs * ws0.y));
                asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(b23) : "f"(v0.z * xs * ws0.z), "f"(v0.w * xs * ws0.w));
                asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(b45) : "f"(v1.x * xs * ws1.x), "f"(v1.y * xs * ws1.y));
                asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(b67) : "f"(v1.z * xs * ws1.z), "f"(v1.w * xs * ws1.w));
                reinterpret_cast<uint4*>(outRow)[c8] = make_uint4(b01, b23, b45, b67);
#else
                alignas(16) bfloat16 out8[8];
                out8[0] = static_cast<bfloat16>(v0.x * xs * ws0.x);
                out8[1] = static_cast<bfloat16>(v0.y * xs * ws0.y);
                out8[2] = static_cast<bfloat16>(v0.z * xs * ws0.z);
                out8[3] = static_cast<bfloat16>(v0.w * xs * ws0.w);
                out8[4] = static_cast<bfloat16>(v1.x * xs * ws1.x);
                out8[5] = static_cast<bfloat16>(v1.y * xs * ws1.y);
                out8[6] = static_cast<bfloat16>(v1.z * xs * ws1.z);
                out8[7] = static_cast<bfloat16>(v1.w * xs * ws1.w);
                reinterpret_cast<uint4*>(outRow)[c8] = *reinterpret_cast<const uint4*>(out8);
#endif
            } else {
                auto* outF4 = reinterpret_cast<float4*>(outRow);
                outF4[c4Idx] = make_float4(
                    v0.x * xs * ws0.x, v0.y * xs * ws0.y, v0.z * xs * ws0.z, v0.w * xs * ws0.w);
                outF4[c4Idx + 1] = make_float4(
                    v1.x * xs * ws1.x, v1.y * xs * ws1.y, v1.z * xs * ws1.z, v1.w * xs * ws1.w);
            }
        }
    }
}

// Coalesced outer-scale epilogue fallback for unaligned Tier-2 FP8 W8A8 prefill:
// zOut[r, colStart + c] = OutT(fp32Strip[r, c] * xRowScale[r] * wColScale[colStart + c]).
// Supports in-place execution when fp32Strip == zOut (OutT == float, colStart == 0, stripCols == outLd).
template <typename OutT>
SD_KERNEL __launch_bounds__(256, 4) static void ggmlApplyOuterScaleKernel(
    const float* __restrict__ fp32Strip,
    const float* __restrict__ xRowScale,
    const float* __restrict__ wColScale,
    OutT* __restrict__ zOut,
    LongType outLd,
    LongType colStart,
    LongType rows,
    LongType stripCols) {
    const LongType totalVec4 = (rows * stripCols) >> 2;
    const LongType vec4PerRow = stripCols >> 2;
    const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
    const auto* inVec = reinterpret_cast<const float4*>(fp32Strip);
    const bool useU32Div = (totalVec4 <= 0x7FFFFFFFLL) && (vec4PerRow <= 0x7FFFFFFFLL);
    const uint32_t vpr32 = static_cast<uint32_t>(vec4PerRow);
    for (LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < totalVec4; idx += stride) {
        LongType r, c4;
        if (useU32Div) {
            const uint32_t u = static_cast<uint32_t>(idx);
            const uint32_t ru = u / vpr32;
            r = static_cast<LongType>(ru);
            c4 = static_cast<LongType>(u - ru * vpr32) << 2;
        } else {
            r = idx / vec4PerRow;
            c4 = (idx - r * vec4PerRow) << 2;
        }
        const float xs = __ldg(xRowScale + r);
        const float4 v = __ldcs(inVec + idx);
        const float4 ws = __ldg(reinterpret_cast<const float4*>(wColScale + colStart + c4));
        const LongType outOff = r * outLd + colStart + c4;
        if constexpr (std::is_same<OutT, float16>::value) {
            const __half2 h01 = __floats2half2_rn(v.x * xs * ws.x, v.y * xs * ws.y);
            const __half2 h23 = __floats2half2_rn(v.z * xs * ws.z, v.w * xs * ws.w);
            *reinterpret_cast<uint2*>(zOut + outOff) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&h01),
                *reinterpret_cast<const uint32_t*>(&h23));
        } else if constexpr (std::is_same<OutT, bfloat16>::value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            uint32_t b01, b23;
            asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(b01) : "f"(v.x * xs * ws.x), "f"(v.y * xs * ws.y));
            asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(b23) : "f"(v.z * xs * ws.z), "f"(v.w * xs * ws.w));
            *reinterpret_cast<uint2*>(zOut + outOff) = make_uint2(b01, b23);
#else
            alignas(8) bfloat16 out4[4];
            out4[0] = static_cast<bfloat16>(v.x * xs * ws.x);
            out4[1] = static_cast<bfloat16>(v.y * xs * ws.y);
            out4[2] = static_cast<bfloat16>(v.z * xs * ws.z);
            out4[3] = static_cast<bfloat16>(v.w * xs * ws.w);
            *reinterpret_cast<uint2*>(zOut + outOff) = *reinterpret_cast<const uint2*>(out4);
#endif
        } else {
            *reinterpret_cast<float4*>(zOut + outOff) = make_float4(
                v.x * xs * ws.x, v.y * xs * ws.y, v.z * xs * ws.z, v.w * xs * ws.w);
        }
    }
}

template <typename OutT>
static void launchGgmlApplyOuterScale(
    const float* fp32Strip,
    const float* xRowScale,
    const float* wColScale,
    OutT* zOut,
    LongType outLd,
    LongType colStart,
    LongType rows,
    LongType stripCols,
    unsigned int maxEpiBlocks,
    cudaStream_t stream) {
    constexpr unsigned int kEpiThreads = 256u;
    if (rows > 0 && ((stripCols & 7) == 0) && ((colStart & 7) == 0) && ((outLd & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(zOut) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(fp32Strip) & 15u) == 0u)) {
        const LongType vec8PerRow = stripCols >> 3;
        unsigned int ctasPerRow = 1u;
        unsigned int epiBlocks = maxEpiBlocks;
        if (rows < static_cast<LongType>(maxEpiBlocks)) {
            const unsigned int neededRowCtas = static_cast<unsigned int>(
                (vec8PerRow + kEpiThreads - 1) / kEpiThreads);
            const unsigned int targetRowCtas = static_cast<unsigned int>(
                (static_cast<LongType>(maxEpiBlocks) + rows - 1) / rows);
            ctasPerRow = neededRowCtas < targetRowCtas ? neededRowCtas : targetRowCtas;
            if (ctasPerRow < 1u) ctasPerRow = 1u;
            epiBlocks = static_cast<unsigned int>(rows) * ctasPerRow;
        }
        ggmlApplyOuterScaleRowVec8Kernel<OutT><<<epiBlocks, kEpiThreads, 0, stream>>>(
            fp32Strip, xRowScale, wColScale, zOut, outLd, colStart, rows, stripCols, ctasPerRow);
        return;
    }
    const LongType totalVec4 = (rows * stripCols) >> 2;
    const LongType neededBlocks = (totalVec4 + kEpiThreads - 1) / kEpiThreads;
    const unsigned int epiBlocks = neededBlocks < maxEpiBlocks
        ? static_cast<unsigned int>(neededBlocks > 0 ? neededBlocks : 1)
        : maxEpiBlocks;
    ggmlApplyOuterScaleKernel<OutT><<<epiBlocks, kEpiThreads, 0, stream>>>(
        fp32Strip, xRowScale, wColScale, zOut, outLd, colStart, rows, stripCols);
}

template <typename ActT>
static void launchQuantizeActToFp8PerRow(const void* actBuf, uint8_t* actFp8Out, float* xRowScaleOut,
                                         LongType M, LongType K, cudaStream_t stream) {
    // 16.03 KiB static sRowCache exceeds 64 KiB at 4 CTAs/SM (throttled to 3 CTAs/SM under default
    // carveout); MaxShared (99 KiB on sm_89/sm_121) unlocks full 6 CTAs/SM (2x occupancy).
    static bool configuredCarveout[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 16 && !configuredCarveout[dev]) {
        cudaFuncSetAttribute(ggmlQuantizeActToFp8PerRowKernel<ActT>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        configuredCarveout[dev] = true;
    }
    const unsigned int blocks = M < 4096 ? static_cast<unsigned int>(M) : 4096u;
    ggmlQuantizeActToFp8PerRowKernel<ActT><<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const ActT*>(actBuf), actFp8Out, xRowScaleOut, M, K);
}

template <typename SrcT, typename DstT>
SD_KERNEL static void ggmlCastDenseKernel(const SrcT* __restrict__ src,
                                          DstT* __restrict__ dst,
                                          LongType n) {
    const LongType tid = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
#if defined(HAS_FLOAT16)
    if constexpr (std::is_same<SrcT, float>::value && std::is_same<DstT, float16>::value) {
        const bool aligned4 = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u);
        if (aligned4) {
            const LongType vecN = n >> 2;
            const float4* src4 = reinterpret_cast<const float4*>(src);
            uint64_t* dst4 = reinterpret_cast<uint64_t*>(dst);
            for (LongType i = tid; i < vecN; i += step) {
                const float4 f = src4[i];
                const __half2 h01 = __floats2half2_rn(f.x, f.y);
                const __half2 h23 = __floats2half2_rn(f.z, f.w);
                union { __half2 pair[2]; uint64_t bits; } pack;
                pack.pair[0] = h01;
                pack.pair[1] = h23;
                dst4[i] = pack.bits;
            }
            const LongType tailStart = vecN << 2;
            for (LongType i = tailStart + tid; i < n; i += step) {
                dst[i] = static_cast<DstT>(src[i]);
            }
            return;
        }
    }
#endif
    for (LongType i = tid; i < n; i += step) {
        dst[i] = static_cast<DstT>(src[i]);
    }
}

template <typename SrcT, typename DstT>
static void launchCastDense(const void* srcBuf, void* dstBuf, LongType n,
                            const dim3& dims, cudaStream_t stream) {
    ggmlCastDenseKernel<SrcT, DstT><<<dims.x, dims.y, 0, stream>>>(
        reinterpret_cast<const SrcT*>(srcBuf),
        reinterpret_cast<DstT*>(dstBuf),
        n);
}

template <typename W>
static void launchDequantDense(const uint8_t* wBytes, void* scratchBuf, long long totalElems,
                               int quantType, int elemsPerBlock, int bytesPerBlock,
                               const dim3& dims, cudaStream_t stream) {
    W* dst = reinterpret_cast<W*>(scratchBuf);
    if (quantType == GGML_QUANT_Q4_K) {
        if ((totalElems & 255) == 0 && dims.y >= 32 && (dims.y & 31) == 0) {
            const long long numBlocks = totalElems >> 8;
            const long long warpsPerBlock = static_cast<long long>(dims.y >> 5);
            const long long neededBlocks = (numBlocks + warpsPerBlock - 1) / warpsPerBlock;
            const unsigned int gridX = neededBlocks < static_cast<long long>(dims.x)
                ? static_cast<unsigned int>(neededBlocks > 0 ? neededBlocks : 1)
                : dims.x;
            ggmlQ4KDequantDenseBlockKernel<W><<<gridX, dims.y, dims.z, stream>>>(
                wBytes, dst, numBlocks);
        } else {
            ggmlQMatMulDequantDenseKernel<W, GGML_QUANT_Q4_K, 256, 144><<<dims.x, dims.y, dims.z, stream>>>(
                wBytes, dst, totalElems, quantType, 256, 144);
        }
    } else if (quantType == GGML_QUANT_Q8_0) {
        if ((totalElems & 31) == 0 && dims.y >= 32 && (dims.y & 31) == 0) {
            const long long numBlocks = totalElems >> 5;
            const long long blocksPerCta = static_cast<long long>(dims.y >> 2);
            const long long neededBlocks = (numBlocks + blocksPerCta - 1) / blocksPerCta;
            const long long maxGrid = static_cast<long long>(std::max<unsigned int>(dims.x, 2048u));
            const unsigned int gridX = neededBlocks < maxGrid
                ? static_cast<unsigned int>(neededBlocks > 0 ? neededBlocks : 1)
                : static_cast<unsigned int>(maxGrid);
            ggmlQ8_0DequantDenseBlockKernel<W><<<gridX, dims.y, dims.z, stream>>>(
                wBytes, dst, numBlocks);
        } else {
            ggmlQMatMulDequantDenseKernel<W, GGML_QUANT_Q8_0, 32, 34><<<dims.x, dims.y, dims.z, stream>>>(
                wBytes, dst, totalElems, quantType, 32, 34);
        }
    } else if (quantType == GGML_QUANT_Q4_0) {
        ggmlQMatMulDequantDenseKernel<W, GGML_QUANT_Q4_0, 32, 18><<<dims.x, dims.y, dims.z, stream>>>(
            wBytes, dst, totalElems, quantType, 32, 18);
    } else if (quantType == GGML_QUANT_Q4_1) {
        ggmlQMatMulDequantDenseKernel<W, GGML_QUANT_Q4_1, 32, 20><<<dims.x, dims.y, dims.z, stream>>>(
            wBytes, dst, totalElems, quantType, 32, 20);
    } else if (quantType == GGML_QUANT_Q5_0) {
        ggmlQMatMulDequantDenseKernel<W, GGML_QUANT_Q5_0, 32, 22><<<dims.x, dims.y, dims.z, stream>>>(
            wBytes, dst, totalElems, quantType, 32, 22);
    } else if (quantType == GGML_QUANT_Q5_1) {
        ggmlQMatMulDequantDenseKernel<W, GGML_QUANT_Q5_1, 32, 24><<<dims.x, dims.y, dims.z, stream>>>(
            wBytes, dst, totalElems, quantType, 32, 24);
    } else if (quantType == GGML_QUANT_Q2_K) {
        if ((totalElems & 255) == 0 && dims.y >= 32 && (dims.y & 31) == 0) {
            const long long numBlocks = totalElems >> 8;
            const long long warpsPerBlock = static_cast<long long>(dims.y >> 5);
            const long long neededBlocks = (numBlocks + warpsPerBlock - 1) / warpsPerBlock;
            const long long maxGrid = static_cast<long long>(std::max<unsigned int>(dims.x, 2048u));
            const unsigned int gridX = neededBlocks < maxGrid
                ? static_cast<unsigned int>(neededBlocks > 0 ? neededBlocks : 1)
                : static_cast<unsigned int>(maxGrid);
            ggmlQ2KDequantDenseBlockKernel<W><<<gridX, dims.y, dims.z, stream>>>(
                wBytes, dst, numBlocks);
        } else {
            ggmlQMatMulDequantDenseKernel<W, GGML_QUANT_Q2_K, 256, 84><<<dims.x, dims.y, dims.z, stream>>>(
                wBytes, dst, totalElems, quantType, 256, 84);
        }
    } else if (quantType == GGML_QUANT_Q3_K) {
        if ((totalElems & 255) == 0 && dims.y >= 32 && (dims.y & 31) == 0) {
            const long long numBlocks = totalElems >> 8;
            const long long warpsPerBlock = static_cast<long long>(dims.y >> 5);
            const long long neededBlocks = (numBlocks + warpsPerBlock - 1) / warpsPerBlock;
            const long long maxGrid = static_cast<long long>(std::max<unsigned int>(dims.x, 2048u));
            const unsigned int gridX = neededBlocks < maxGrid
                ? static_cast<unsigned int>(neededBlocks > 0 ? neededBlocks : 1)
                : static_cast<unsigned int>(maxGrid);
            ggmlQ3KDequantDenseBlockKernel<W><<<gridX, dims.y, dims.z, stream>>>(
                wBytes, dst, numBlocks);
        } else {
            ggmlQMatMulDequantDenseKernel<W, GGML_QUANT_Q3_K, 256, 110><<<dims.x, dims.y, dims.z, stream>>>(
                wBytes, dst, totalElems, quantType, 256, 110);
        }
    } else if (quantType == GGML_QUANT_Q5_K) {
        if ((totalElems & 255) == 0 && dims.y >= 32 && (dims.y & 31) == 0) {
            const long long numBlocks = totalElems >> 8;
            const long long warpsPerBlock = static_cast<long long>(dims.y >> 5);
            const long long neededBlocks = (numBlocks + warpsPerBlock - 1) / warpsPerBlock;
            const long long maxGrid = static_cast<long long>(std::max<unsigned int>(dims.x, 2048u));
            const unsigned int gridX = neededBlocks < maxGrid
                ? static_cast<unsigned int>(neededBlocks > 0 ? neededBlocks : 1)
                : static_cast<unsigned int>(maxGrid);
            ggmlQ5KDequantDenseBlockKernel<W><<<gridX, dims.y, dims.z, stream>>>(
                wBytes, dst, numBlocks);
        } else {
            ggmlQMatMulDequantDenseKernel<W, GGML_QUANT_Q5_K, 256, 176><<<dims.x, dims.y, dims.z, stream>>>(
                wBytes, dst, totalElems, quantType, 256, 176);
        }
    } else if (quantType == GGML_QUANT_Q6_K) {
        if ((totalElems & 255) == 0 && dims.y >= 32 && (dims.y & 31) == 0) {
            const long long numBlocks = totalElems >> 8;
            const long long warpsPerBlock = static_cast<long long>(dims.y >> 5);
            const long long neededBlocks = (numBlocks + warpsPerBlock - 1) / warpsPerBlock;
            const long long maxGrid = static_cast<long long>(std::max<unsigned int>(dims.x, 2048u));
            const unsigned int gridX = neededBlocks < maxGrid
                ? static_cast<unsigned int>(neededBlocks > 0 ? neededBlocks : 1)
                : static_cast<unsigned int>(maxGrid);
            ggmlQ6KDequantDenseBlockKernel<W><<<gridX, dims.y, dims.z, stream>>>(
                wBytes, dst, numBlocks);
        } else {
            ggmlQMatMulDequantDenseKernel<W, GGML_QUANT_Q6_K, 256, 210><<<dims.x, dims.y, dims.z, stream>>>(
                wBytes, dst, totalElems, quantType, 256, 210);
        }
    } else if (quantType == GGML_QUANT_Q8_K) {
        ggmlQMatMulDequantDenseKernel<W, GGML_QUANT_Q8_K, 256, 292><<<dims.x, dims.y, dims.z, stream>>>(
            wBytes, dst, totalElems, quantType, 256, 292);
    } else if (quantType == GGML_QUANT_IQ4_NL) {
        ggmlQMatMulDequantDenseKernel<W, GGML_QUANT_IQ4_NL, 32, 18><<<dims.x, dims.y, dims.z, stream>>>(
            wBytes, dst, totalElems, quantType, 32, 18);
    } else if (quantType == GGML_QUANT_IQ4_XS) {
        ggmlQMatMulDequantDenseKernel<W, GGML_QUANT_IQ4_XS, 256, 136><<<dims.x, dims.y, dims.z, stream>>>(
            wBytes, dst, totalElems, quantType, 256, 136);
    } else {
        ggmlQMatMulDequantDenseKernel<W, -1, 0, 0><<<dims.x, dims.y, dims.z, stream>>>(
            wBytes, dst, totalElems, quantType, elemsPerBlock, bytesPerBlock);
    }
}

struct QMatMulDequantScratchSlot {
    void* ptr = nullptr;
    size_t bytes = 0;
};

static constexpr long long kQMatMulCublasMinM = 16;
static constexpr long long kQMatMulFp16TensorCoreMinM = 64;
static constexpr size_t kQMatMulMaxScratchBytesSmall = 64ULL * 1024ULL * 1024ULL;
static constexpr size_t kQMatMulMaxScratchBytesMid   = 128ULL * 1024ULL * 1024ULL;
static constexpr size_t kQMatMulMaxScratchBytesLarge = 256ULL * 1024ULL * 1024ULL;
static constexpr size_t kQMatMulActHalfMinAllocBytes = 16ULL * 1024ULL * 1024ULL;

static size_t qmatmulMaxScratchBytes(int device) {
    static size_t cachedLimit[16] = {};
    if (device < 0 || device >= 16) return kQMatMulMaxScratchBytesSmall;
    size_t limit = cachedLimit[device];
    if (limit == 0) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
            if (prop.totalGlobalMem >= (48ULL << 30)) {
                limit = kQMatMulMaxScratchBytesLarge;
            } else if (prop.totalGlobalMem >= (24ULL << 30)) {
                limit = kQMatMulMaxScratchBytesMid;
            } else {
                limit = kQMatMulMaxScratchBytesSmall;
            }
        } else {
            DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "qmatmulMaxScratchBytes");
            limit = kQMatMulMaxScratchBytesSmall;
        }
        cachedLimit[device] = limit;
    }
    return limit;
}

static bool qmatmulFp8PrefillEnabled() {
    static const bool enabled = []() -> bool {
        const char* env = std::getenv("ND4J_GGML_QMATMUL_FP8_PREFILL");
        if (env == nullptr || env[0] == '\0') return true;
        return !(env[0] == '0' || env[0] == 'f' || env[0] == 'F' || env[0] == 'n' || env[0] == 'N');
    }();
    return enabled;
}

// Zero-extra-VRAM sibling-projection quantized-activation reuse (e.g. Q/K/V and gate/up
// sharing the exact same input activation tensor X on the same stream).
// Keyed by DataBuffer contentGeneration + lastWriteTick + offset + specialBuffer pointer so
// any in-place write or allocation reuse invalidates immediately.
static bool qmatmulActReuseEnabled() {
    static const bool enabled = []() -> bool {
        const char* env = std::getenv("ND4J_GGML_QMATMUL_ACT_REUSE");
        if (env == nullptr || env[0] == '\0') return true;
        return !(env[0] == '0' || env[0] == 'f' || env[0] == 'F' ||
                 (env[0] == 'o' && (env[1] == 'f' || env[1] == 'F')));
    }();
    return enabled;
}

struct QMatMulSlabActTag {
    cudaStream_t stream = nullptr;
    uint64_t contentGen = 0;
    uint64_t writeTick = 0;
    LongType offset = 0;
    const void* actSpecialPtr = nullptr;
    DataType actType = DataType::UNKNOWN;
    long long M = 0;
    long long K = 0;
    int mode = 0;  // 1 = MXFP8, 2 = FP8 per-row
};

static std::mutex& qmatmulSlabActMutex() {
    static std::mutex m;
    return m;
}

static std::unordered_map<void*, QMatMulSlabActTag>& qmatmulSlabActTags() {
    static std::unordered_map<void*, QMatMulSlabActTag> tags;
    return tags;
}

static void invalidateQMatMulSlabActTag(void* scratchBuf) {
    if (scratchBuf == nullptr) return;
    std::lock_guard<std::mutex> lock(qmatmulSlabActMutex());
    qmatmulSlabActTags().erase(scratchBuf);
}

static bool buildQMatMulSlabActTag(NDArray* act, cudaStream_t stream, long long M, long long K,
                                   int mode, QMatMulSlabActTag& out) {
    if (!qmatmulActReuseEnabled() || act == nullptr) return false;
    DataBuffer* buf = act->dataBuffer();
    if (buf == nullptr || !buf->tracksContentWrites()) return false;
    out.stream = stream;
    out.contentGen = buf->contentGeneration();
    out.writeTick = static_cast<uint64_t>(buf->lastWriteTick());
    out.offset = act->offset();
    out.actSpecialPtr = act->specialBuffer();
    out.actType = act->dataType();
    out.M = M;
    out.K = K;
    out.mode = mode;
    return true;
}

static bool matchQMatMulSlabActTag(void* scratchBuf, const QMatMulSlabActTag& tag) {
    std::lock_guard<std::mutex> lock(qmatmulSlabActMutex());
    auto& tags = qmatmulSlabActTags();
    auto it = tags.find(scratchBuf);
    if (it == tags.end()) return false;
    const auto& cur = it->second;
    return cur.stream == tag.stream && cur.contentGen == tag.contentGen &&
           cur.writeTick == tag.writeTick && cur.offset == tag.offset &&
           cur.actSpecialPtr == tag.actSpecialPtr && cur.actType == tag.actType &&
           cur.M == tag.M && cur.K == tag.K && cur.mode == tag.mode;
}

static void recordQMatMulSlabActTag(void* scratchBuf, const QMatMulSlabActTag& tag) {
    std::lock_guard<std::mutex> lock(qmatmulSlabActMutex());
    qmatmulSlabActTags()[scratchBuf] = tag;
}

static void* ensureQMatMulDequantScratch(int device, size_t minRowBytes, size_t desiredBytes,
                                         cudaStream_t* stream, bool capturing, size_t* availBytes) {
    static thread_local QMatMulDequantScratchSlot tl_scratch[16] = {};
    if (device < 0 || device >= 16 || minRowBytes == 0 || desiredBytes < minRowBytes) return nullptr;
    if (tl_scratch[device].ptr != nullptr && tl_scratch[device].bytes >= desiredBytes) {
        sd::cuda::retainCapturedDeviceScratch(tl_scratch[device].ptr, capturing);
        *availBytes = tl_scratch[device].bytes;
        return tl_scratch[device].ptr;
    }
    if (capturing) {
        if (tl_scratch[device].ptr != nullptr && tl_scratch[device].bytes >= minRowBytes) {
            sd::cuda::retainCapturedDeviceScratch(tl_scratch[device].ptr, true);
            *availBytes = tl_scratch[device].bytes;
            return tl_scratch[device].ptr;
        }
        return nullptr;
    }
    if (tl_scratch[device].ptr != nullptr) {
        invalidateQMatMulSlabActTag(tl_scratch[device].ptr);
        sd::cuda::retireCapturedDeviceScratch(tl_scratch[device].ptr, stream);
        tl_scratch[device].ptr = nullptr;
        tl_scratch[device].bytes = 0;
    }
    void* p = nullptr;
    if (cudaMalloc(&p, desiredBytes) != cudaSuccess || p == nullptr) {
        DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "ensureQMatMulDequantScratch");
        return nullptr;
    }
    tl_scratch[device].ptr = p;
    tl_scratch[device].bytes = desiredBytes;
    *availBytes = desiredBytes;
    return p;
}

static void* ensureQMatMulActHalfScratch(int device, size_t neededBytes,
                                         cudaStream_t* stream, bool capturing) {
    static thread_local QMatMulDequantScratchSlot tl_actScratch[16] = {};
    if (device < 0 || device >= 16 || neededBytes == 0 || neededBytes > qmatmulMaxScratchBytes(device)) return nullptr;
    if (tl_actScratch[device].ptr != nullptr && tl_actScratch[device].bytes >= neededBytes) {
        sd::cuda::retainCapturedDeviceScratch(tl_actScratch[device].ptr, capturing);
        return tl_actScratch[device].ptr;
    }
    if (capturing) return nullptr;
    if (tl_actScratch[device].ptr != nullptr) {
        sd::cuda::retireCapturedDeviceScratch(tl_actScratch[device].ptr, stream);
        tl_actScratch[device].ptr = nullptr;
        tl_actScratch[device].bytes = 0;
    }
    const size_t allocBytes = neededBytes > kQMatMulActHalfMinAllocBytes
        ? neededBytes
        : kQMatMulActHalfMinAllocBytes;
    void* p = nullptr;
    if (cudaMalloc(&p, allocBytes) != cudaSuccess || p == nullptr) {
        DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "ensureQMatMulActHalfScratch");
        return nullptr;
    }
    tl_actScratch[device].ptr = p;
    tl_actScratch[device].bytes = allocBytes;
    return p;
}

static int qmatmulDeviceSmMajor(int device) {
    static int cachedMajor[16] = {};
    if (device < 0 || device >= 16) return 0;
    int major = cachedMajor[device];
    if (major <= 0) {
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess || major <= 0) {
            DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "qmatmulDeviceSmMajor");
            major = 0;
        }
        cachedMajor[device] = major;
    }
    return major;
}

static bool qmatmulSupportsCublasTypes(DataType actType, DataType outType, int device,
                                       cudaDataType* wAndACudaType, cudaDataType* outCudaType,
                                       cublasComputeType_t* computeType) {
    if (actType == DataType::FLOAT32 && outType == DataType::FLOAT32) {
        *wAndACudaType = CUDA_R_32F;
        *outCudaType = CUDA_R_32F;
        // cublasGemmEx with explicit CUBLAS_COMPUTE_32F ignores handle-level
        // CUBLAS_TF32_TENSOR_OP_MATH and forces SIMT SGEMM. Use FAST_TF32 when
        // the caller opted into cublasTf32Enabled() (e.g. applyOptimalLLMConfig),
        // we are outside a deterministic window, and the GPU has sm_80+ Tensor Cores.
        // Note: ggml_qmatmul uses cublasGemmEx (with the pre-bound workspace), never
        // cublasLt, so tl_cublasLtDisabled (capture safety for MmulHelper's cublasLt)
        // must not disable Tensor Cores here when cublasTf32Enabled() is opted in.
        const bool allowTf32 = !CublasHelper::inDeterministicWindow() &&
                               sd::Environment::getInstance().cublasTf32Enabled() &&
                               !zluda::isZludaRuntimeAvailable() &&
                               qmatmulDeviceSmMajor(device) >= 8;
        *computeType = allowTf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
        return true;
    }
    if (actType == DataType::HALF && (outType == DataType::HALF || outType == DataType::FLOAT32)) {
        *wAndACudaType = CUDA_R_16F;
        *outCudaType = (outType == DataType::HALF) ? CUDA_R_16F : CUDA_R_32F;
        *computeType = CUBLAS_COMPUTE_32F;
        return true;
    }
    if (actType == DataType::BFLOAT16 && (outType == DataType::BFLOAT16 || outType == DataType::FLOAT32)) {
        *wAndACudaType = CUDA_R_16BF;
        *outCudaType = (outType == DataType::BFLOAT16) ? CUDA_R_16BF : CUDA_R_32F;
        *computeType = CUBLAS_COMPUTE_32F;
        return true;
    }
    if (actType == DataType::DOUBLE && outType == DataType::DOUBLE) {
        *wAndACudaType = CUDA_R_64F;
        *outCudaType = CUDA_R_64F;
        *computeType = CUBLAS_COMPUTE_64F;
        return true;
    }
    return false;
}

static bool tryLaunchQMatMulCublas(LaunchContext* context, NDArray* act, const uint8_t* wDev, NDArray* result,
                                   long long M, long long N, long long K, int quantType,
                                   cudaStream_t* stream, bool capturing) {
    if (M < kQMatMulCublasMinM || N <= 0 || K <= 0) return false;
    if (M > INT_MAX || N > INT_MAX || K > INT_MAX) return false;

    const DataType actType = act->dataType();
    const DataType outType = result->dataType();
    cudaDataType wAndACudaType = CUDA_R_32F;
    cudaDataType outCudaType = CUDA_R_32F;
    cublasComputeType_t computeType = CUBLAS_COMPUTE_32F;
    if (!qmatmulSupportsCublasTypes(actType, outType, context->getDeviceID(),
                                    &wAndACudaType, &outCudaType, &computeType)) {
        return false;
    }

    const int bytesPerBlock = ggmlQMatMulBytesPerBlock(quantType);
    const int elemsPerBlock = ggmlQMatMulElemsPerBlock(quantType);
    const long long numBlocks = K / elemsPerBlock;

    // For large-M FLOAT32 prefill when the caller explicitly opted into reduced-mantissa
    // Tensor Core math (computeType == CUBLAS_COMPUTE_32F_FAST_TF32, sm_80+, non-deterministic,
    // non-ZLUDA), dequantize weights directly to FP16 and cast activations once to FP16 so
    // cublasGemmEx executes FP16xFP16->FP32 Tensor Cores (2x peak TFLOPS vs TF32 and 2x less
    // weight-scratch bandwidth, with FP32 accumulation and FP32 output).
    DataType dequantType = actType;
    const void* actGemmPtr = act->specialBuffer();
#if defined(HAS_FLOAT16)
    if (actType == DataType::FLOAT32 && outType == DataType::FLOAT32 &&
        computeType == CUBLAS_COMPUTE_32F_FAST_TF32 && M >= kQMatMulFp16TensorCoreMinM) {
        const size_t actHalfBytes = static_cast<size_t>(M) * static_cast<size_t>(K) * DataTypeUtils::sizeOf(DataType::HALF);
        void* actHalfBuf = ensureQMatMulActHalfScratch(context->getDeviceID(), actHalfBytes, stream, capturing);
        if (actHalfBuf != nullptr) {
            const LongType actElems = static_cast<LongType>(M) * static_cast<LongType>(K);
            const LongType castThreads = (actElems + 3) / 4;
            const dim3 castDims = getGridStrideLaunchDims("ggml_dequantize", castThreads);
            dequantType = DataType::HALF;
            BUILD_DOUBLE_SELECTOR(actType, dequantType, launchCastDense,
                                  (act->specialBuffer(), actHalfBuf, actElems, castDims, *stream),
                                  SD_FLOAT_TYPES, SD_FLOAT_TYPES);
            wAndACudaType = CUDA_R_16F;
            computeType = CUBLAS_COMPUTE_32F;
            actGemmPtr = actHalfBuf;
        }
    }
#endif

    const size_t maxScratchBytes = qmatmulMaxScratchBytes(context->getDeviceID());
    const size_t wElemBytes = DataTypeUtils::sizeOf(dequantType);
    const size_t outElemBytes = DataTypeUtils::sizeOf(outType);
    const size_t rowBytesOut = static_cast<size_t>(K) * wElemBytes;
    if (rowBytesOut == 0 || rowBytesOut > maxScratchBytes) return false;

    const size_t fullWeightBytes = static_cast<size_t>(N) * rowBytesOut;
    const size_t desiredBytes = fullWeightBytes < maxScratchBytes ? fullWeightBytes : maxScratchBytes;
    size_t availBytes = 0;
    void* scratchBuf = ensureQMatMulDequantScratch(context->getDeviceID(), rowBytesOut, desiredBytes,
                                                   stream, capturing, &availBytes);
    if (scratchBuf == nullptr) return false;
    invalidateQMatMulSlabActTag(scratchBuf);

    long long nTileMax = static_cast<long long>(availBytes / rowBytesOut);
    if (nTileMax > N) nTileMax = N;
    if (nTileMax < N && nTileMax >= 16) {
        // Keep output column offset n0 a multiple of 16 for Tensor Core pointer alignment.
        nTileMax = (nTileMax / 16) * 16;
    }
    if (nTileMax <= 0) return false;

    cublasHandle_t handle = *reinterpret_cast<cublasHandle_t*>(context->getCublasHandle());
    if (!tl_cublasGapStreamReady && !DebugHelper::inCaptureRegion() && DebugHelper::currentCaptureStream() == nullptr) {
        const cublasStatus_t streamStatus = cublasSetStream(handle, *stream);
        if (streamStatus != CUBLAS_STATUS_SUCCESS) {
            std::string msg = "ggml_qmatmul CUDA failed [cublasSetStream]; Error code: [" +
                              std::to_string(streamStatus) + "]";
            THROW_EXCEPTION(msg.c_str());
        }
    }

    const float alphaF = 1.0f;
    const float betaF = 0.0f;
    const double alphaD = 1.0;
    const double betaD = 0.0;
    const void* alphaPtr = (computeType == CUBLAS_COMPUTE_64F)
        ? static_cast<const void*>(&alphaD) : static_cast<const void*>(&alphaF);
    const void* betaPtr = (computeType == CUBLAS_COMPUTE_64F)
        ? static_cast<const void*>(&betaD) : static_cast<const void*>(&betaF);
    const cublasGemmAlgo_t gemmAlgo =
        (CublasHelper::inDeterministicWindow() ||
         (!sd::Environment::getInstance().cublasTf32Enabled() && tl_cublasLtDisabled))
            ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP;

    const long long packedRowBytes = numBlocks * bytesPerBlock;
    auto* outBase = reinterpret_cast<uint8_t*>(result->specialBuffer());

    for (long long n0 = 0; n0 < N; n0 += nTileMax) {
        const long long nTile = (N - n0) < nTileMax ? (N - n0) : nTileMax;
        const long long tileElems = nTile * K;
        const dim3 dequantDims = getGridStrideLaunchDims("ggml_dequantize", tileElems);
        const uint8_t* wTileBytes = wDev + n0 * packedRowBytes;

        BUILD_SINGLE_SELECTOR(dequantType, launchDequantDense,
                              (wTileBytes, scratchBuf, tileElems, quantType, elemsPerBlock, bytesPerBlock,
                               dequantDims, *stream),
                              SD_FLOAT_TYPES);

        // Row-major out[m, n0+n] = sum_k act[m, k] * W_tile[n, k] via column-major cuBLAS:
        //   W_cm [K, nTile] (ldw = K), A_cm [K, M] (lda = K), C_cm [nTile, M] (ldc = N)
        //   C_cm = W_cm^T * A_cm  (OP_T, OP_N)
        const cublasStatus_t gemmStatus = cublasGemmEx(
            handle,
            CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(nTile), static_cast<int>(M), static_cast<int>(K),
            alphaPtr,
            scratchBuf, wAndACudaType, static_cast<int>(K),
            actGemmPtr, wAndACudaType, static_cast<int>(K),
            betaPtr,
            outBase + static_cast<size_t>(n0) * outElemBytes, outCudaType, static_cast<int>(N),
            computeType,
            gemmAlgo);
        if (gemmStatus != CUBLAS_STATUS_SUCCESS) {
            std::string msg = "ggml_qmatmul CUDA failed [cublasGemmEx]; Error code: [" +
                              std::to_string(gemmStatus) + "]";
            THROW_EXCEPTION(msg.c_str());
        }
    }
    return true;
}

static bool qmatmulDeviceSupportsFp8(int device) {
    static int8_t cached[16] = {};
    if (device < 0 || device >= 16) return false;
    int8_t v = cached[device];
    if (v == 0) {
        int major = qmatmulDeviceSmMajor(device);
        int minor = 0;
        if (major == 8) {
            if (cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
                DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "qmatmulDeviceSupportsFp8");
                minor = 0;
            }
        }
        v = (major > 8 || (major == 8 && minor >= 9)) ? 1 : -1;
        cached[device] = v;
    }
    return v > 0;
}

static int qmatmulDeviceSmCount(int device) {
    static int cached[16] = {};
    if (device < 0 || device >= 16) return 48;
    int sm = cached[device];
    if (sm <= 0) {
        if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, device) != cudaSuccess || sm <= 0) {
            DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "qmatmulDeviceSmCount");
            sm = 48;
        }
        cached[device] = sm;
    }
    return sm;
}

// ─── Blackwell sm_100+ 1-pass MXFP8 (E4M3FN + VEC32_UE8M0) prefill kernels ────
// Q4_K sub-blocks are 32 elements and Q6_K quarters are 32 elements — an exact 1:1
// match to Blackwell MXFP8 VEC32_UE8M0. Each CTA processes a 128-row scale tile,
// buffers the swizzled UE8M0 quads in 512B/1KB shared memory, and flushes the
// entire 128x4 tile(s) with 100% coalesced 16-byte uint4 stores (eliminating the
// 8x L2 write-sector amplification of 512B-strided 4B scale scatters and absorbing
// paddedN/paddedM scale padding in-place).
static SD_DEVICE SD_INLINE int ggmlMxfp8SwizzleWordIdx(int r) {
    return ((r & 31) << 2) | (r >> 5);
}

static SD_DEVICE SD_INLINE void ggmlComputeUe8m0Scale(float bMax, uint8_t& ue8m0Out, float& invScaleOut) {
    if (!(bMax > 0.0f) || !isfinite(bMax)) {
        ue8m0Out = 127u;  // 2^0 = 1.0f; quantized payloads are 0
        invScaleOut = 0.0f;
        return;
    }
    const float ratio = bMax * (1.0f / 448.0f);
    const uint32_t bits = __float_as_uint(ratio);
    uint32_t exp = (bits >> 23) & 0xFFu;
    if ((bits & 0x7FFFFFu) != 0u) ++exp;
    if (exp < 1u) exp = 1u;
    if (exp > 253u) exp = 253u;
    ue8m0Out = static_cast<uint8_t>(exp);
    invScaleOut = __uint_as_float((254u - exp) << 23);
}

SD_KERNEL __launch_bounds__(256, 5) static void ggmlQ4KDequantToMxfp8Kernel(
    const uint8_t* __restrict__ wBytes,
    uint8_t* __restrict__ wFp8Out,
    uint8_t* __restrict__ wScaleSwizzledOut,
    LongType N,
    LongType paddedN,
    LongType K,
    LongType numBlocks,
    LongType paddedKBlocks) {
    (void)K;
    __shared__ alignas(16) uint32_t sScale[256];  // 2 contiguous 128x4 tiles = 1024 B
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint32_t numRowTiles = static_cast<uint32_t>(paddedN >> 7);
    const uint32_t numBlocks32 = static_cast<uint32_t>(numBlocks);
    const uint32_t totalTiles = numRowTiles * numBlocks32;
    const LongType kTiles = paddedKBlocks >> 2;
    const int pairIdx = lane >> 3;  // 0..3
    const int sub     = lane & 7;   // 0..7
    const int s0      = pairIdx * 2;
    const int s1      = s0 + 1;
    const int qsOff   = 16 + pairIdx * 32 + sub * 4;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(wBytes) & 15u) == 0u);

    auto emitQ4Block = [&](LongType blkIdx, int r, float ds0, float dm0, float ds1, float dm1, uint32_t q4) {
        const float bMax0 = fmaxf(fabsf(dm0), fabsf(ds0 * 15.0f - dm0));
        const float bMax1 = fmaxf(fabsf(dm1), fabsf(ds1 * 15.0f - dm1));
        uint8_t ue0, ue1;
        float inv0, inv1;
        ggmlComputeUe8m0Scale(bMax0, ue0, inv0);
        ggmlComputeUe8m0Scale(bMax1, ue1, inv1);

        const uint32_t pairPacked = static_cast<uint32_t>(ue0) | (static_cast<uint32_t>(ue1) << 8);
        const uint32_t hiPair = __shfl_down_sync(0xFFFFFFFFu, pairPacked, 8);
        if (lane == 0 || lane == 16) {
            const uint32_t quadUe = pairPacked | (hiPair << 16);
            const int swiz = ggmlMxfp8SwizzleWordIdx(r);
            sScale[(lane == 0 ? 0 : 128) + swiz] = quadUe;
        }

        ds0 *= inv0;
        dm0 *= inv0;
        ds1 *= inv1;
        dm1 *= inv1;

        const uint16_t lo01 = ggmlFloat2ToE4m3x2(
            ds0 * static_cast<float>(q4 & 0x0Fu) - dm0,
            ds0 * static_cast<float>((q4 >> 8) & 0x0Fu) - dm0);
        const uint16_t lo23 = ggmlFloat2ToE4m3x2(
            ds0 * static_cast<float>((q4 >> 16) & 0x0Fu) - dm0,
            ds0 * static_cast<float>((q4 >> 24) & 0x0Fu) - dm0);
        const uint32_t loWord = static_cast<uint32_t>(lo01) | (static_cast<uint32_t>(lo23) << 16);

        const uint16_t hi01 = ggmlFloat2ToE4m3x2(
            ds1 * static_cast<float>((q4 >> 4) & 0x0Fu) - dm1,
            ds1 * static_cast<float>((q4 >> 12) & 0x0Fu) - dm1);
        const uint16_t hi23 = ggmlFloat2ToE4m3x2(
            ds1 * static_cast<float>((q4 >> 20) & 0x0Fu) - dm1,
            ds1 * static_cast<float>(q4 >> 28) - dm1);
        const uint32_t hiWord = static_cast<uint32_t>(hi01) | (static_cast<uint32_t>(hi23) << 16);

        // Reorder across the warp via register shuffles so all 32 lanes emit ONE contiguous
        // 256-byte STG.64 (uint2) store per block (halves store transactions vs two STG.32).
        const int sb = lane >> 2;
        const int src0 = ((sb >> 1) << 3) | ((lane & 3) << 1);
        const bool pickHi = (sb & 1) != 0;
        const uint32_t l0 = __shfl_sync(0xFFFFFFFFu, loWord, src0);
        const uint32_t h0 = __shfl_sync(0xFFFFFFFFu, hiWord, src0);
        const uint32_t l1 = __shfl_sync(0xFFFFFFFFu, loWord, src0 + 1);
        const uint32_t h1 = __shfl_sync(0xFFFFFFFFu, hiWord, src0 + 1);
        __stcs(reinterpret_cast<uint2*>(wFp8Out + (blkIdx << 8)) + lane,
               make_uint2(pickHi ? h0 : l0, pickHi ? h1 : l1));
    };

    for (uint32_t tile = static_cast<uint32_t>(blockIdx.x); tile < totalTiles; tile += static_cast<uint32_t>(gridDim.x)) {
        const uint32_t rowTile = tile / numBlocks32;
        const uint32_t b = tile - rowTile * numBlocks32;
        const LongType rowBase = static_cast<LongType>(rowTile) << 7;
        const bool fullTile = (rowBase + 128 <= N);

        if (fullTile && aligned16) {
            // Software-pipelined 16-block loop: keep the next block's 144B LDG in flight while
            // converting & emitting STG.64 for the current block (hides LPDDR5X read latency).
            LongType curBlkIdx = (rowBase + warp) * numBlocks + static_cast<LongType>(b);
            const uint8_t* curBlk = wBytes + curBlkIdx * 144;
            uint4 curHdr = __ldg(reinterpret_cast<const uint4*>(curBlk));
            uint32_t curQ4 = __ldcs(reinterpret_cast<const uint32_t*>(curBlk + qsOff));
            const LongType stride8 = numBlocks << 3;
            const LongType stride8Bytes = stride8 * 144;
#pragma unroll 1
            for (int step = 0; step < 16; ++step) {
                const int r = warp + (step << 3);
                uint4 nextHdr;
                uint32_t nextQ4;
                if (step + 1 < 16) {
                    const uint8_t* nextBlk = curBlk + stride8Bytes;
                    nextHdr = __ldg(reinterpret_cast<const uint4*>(nextBlk));
                    nextQ4 = __ldcs(reinterpret_cast<const uint32_t*>(nextBlk + qsOff));
                }
                float ds0, dm0, ds1, dm1;
                qmmDecodeQ4KHeaderUint4<float>(curHdr, pairIdx, s0, ds0, dm0, ds1, dm1);
                emitQ4Block(curBlkIdx, r, ds0, dm0, ds1, dm1, curQ4);
                curBlkIdx += stride8;
                curBlk += stride8Bytes;
                curHdr = nextHdr;
                curQ4 = nextQ4;
            }
        } else {
            for (int step = 0; step < 16; ++step) {
                const int r = warp + (step << 3);
                const LongType row = rowBase + r;
                if (row < N) {
                    const LongType blkIdx = row * numBlocks + static_cast<LongType>(b);
                    const uint8_t* blk = wBytes + blkIdx * 144;
                    float ds0, dm0, ds1, dm1;
                    uint32_t q4;
                    qmmLoadQ4KHeaderAndQs<float>(blk, aligned16, pairIdx, s0, s1, qsOff, ds0, dm0, ds1, dm1, q4);
                    emitQ4Block(blkIdx, r, ds0, dm0, ds1, dm1, q4);
                } else if (lane == 0 || lane == 16) {
                    const int swiz = ggmlMxfp8SwizzleWordIdx(r);
                    sScale[(lane == 0 ? 0 : 128) + swiz] = 0x7F7F7F7Fu;
                }
            }
        }

        __syncthreads();
        if (tid < 64) {
            const LongType tileIdx0 = static_cast<LongType>(rowTile) * kTiles + (static_cast<LongType>(b) << 1);
            reinterpret_cast<uint4*>(wScaleSwizzledOut + (tileIdx0 << 9))[tid] =
                reinterpret_cast<const uint4*>(sScale)[tid];
        }
        if (tile + static_cast<uint32_t>(gridDim.x) < totalTiles) {
            __syncthreads();
        }
    }
}

SD_KERNEL __launch_bounds__(256, 5) static void ggmlQ6KDequantToMxfp8Kernel(
    const uint8_t* __restrict__ wBytes,
    uint8_t* __restrict__ wFp8Out,
    uint8_t* __restrict__ wScaleSwizzledOut,
    LongType N,
    LongType paddedN,
    LongType K,
    LongType numBlocks,
    LongType paddedKBlocks) {
    (void)K;
    __shared__ alignas(16) uint32_t sScale[256];     // 2 contiguous 128x4 tiles = 1024 B
    __shared__ alignas(16) uint32_t sWarpBuf[8][64]; // 256 B per warp for LDG.128 load + STG.64 store staging
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint32_t numRowTiles = static_cast<uint32_t>(paddedN >> 7);
    const uint32_t numBlocks32 = static_cast<uint32_t>(numBlocks);
    const uint32_t totalTiles = numRowTiles * numBlocks32;
    const LongType totalWeightBlocks = N * numBlocks;
    const LongType kTiles = paddedKBlocks >> 2;
    const int halfIdx = lane >> 4;
    const int isHalf  = (lane >> 3) & 1;
    const int l0      = (lane & 15) * 2;
    const int ql0Off  = halfIdx * 64 + l0;
    const int ql1Off  = ql0Off + 32;
    const int qhOff   = 128 + halfIdx * 32 + l0;
    const int scBase  = halfIdx * 4;
    const int shift   = isHalf * 8;
    const bool aligned2 = ((reinterpret_cast<uintptr_t>(wBytes) & 1u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(wFp8Out) & 7u) == 0u);

    auto emitQ6BlockAligned = [&](LongType blkIdx, int r, unsigned int raw, uint16_t ql0p, uint16_t ql1p, uint16_t qhp) {
        const unsigned int dBits = __shfl_sync(0xFFFFFFFFu, raw, 8);
        const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(dBits)));
        const float absD32 = fabsf(d) * 32.0f;

        const unsigned int p0 = __shfl_sync(0xFFFFFFFFu, raw, scBase + 0);
        const unsigned int p1 = __shfl_sync(0xFFFFFFFFu, raw, scBase + 1);
        const unsigned int p2 = __shfl_sync(0xFFFFFFFFu, raw, scBase + 2);
        const unsigned int p3 = __shfl_sync(0xFFFFFFFFu, raw, scBase + 3);

        auto quarterScale = [&](unsigned int pair, int& scOut, uint8_t& ueOut, float& invOut) {
            const int sLo = static_cast<int>(static_cast<int8_t>(pair & 0xFFu));
            const int sHi = static_cast<int>(static_cast<int8_t>((pair >> 8) & 0xFFu));
            scOut = static_cast<int>(static_cast<int8_t>((pair >> shift) & 0xFFu));
            const float maxSc = fmaxf(fabsf(static_cast<float>(sLo)), fabsf(static_cast<float>(sHi)));
            ggmlComputeUe8m0Scale(absD32 * maxSc, ueOut, invOut);
        };

        int sc0, sc1, sc2, sc3;
        uint8_t ue0, ue1, ue2, ue3;
        float inv0, inv1, inv2, inv3;
        quarterScale(p0, sc0, ue0, inv0);
        quarterScale(p1, sc1, ue1, inv1);
        quarterScale(p2, sc2, ue2, inv2);
        quarterScale(p3, sc3, ue3, inv3);

        if (l0 == 0) {
            const uint32_t quadUe = static_cast<uint32_t>(ue0) |
                                    (static_cast<uint32_t>(ue1) << 8) |
                                    (static_cast<uint32_t>(ue2) << 16) |
                                    (static_cast<uint32_t>(ue3) << 24);
            sScale[(halfIdx << 7) + ggmlMxfp8SwizzleWordIdx(r)] = quadUe;
        }

        const uint32_t ql0a = ql0p & 0xFFu, ql0b = ql0p >> 8;
        const uint32_t ql1a = ql1p & 0xFFu, ql1b = ql1p >> 8;
        const uint32_t qha  = qhp  & 0xFFu, qhb  = qhp  >> 8;

        const float ds0 = d * static_cast<float>(sc0) * inv0;
        const float ds1 = d * static_cast<float>(sc1) * inv1;
        const float ds2 = d * static_cast<float>(sc2) * inv2;
        const float ds3 = d * static_cast<float>(sc3) * inv3;

        const uint16_t o0 = ggmlFloat2ToE4m3x2(
            ds0 * static_cast<float>((static_cast<int>(ql0a & 0xFu) | (static_cast<int>(qha & 3u) << 4)) - 32),
            ds0 * static_cast<float>((static_cast<int>(ql0b & 0xFu) | (static_cast<int>(qhb & 3u) << 4)) - 32));
        const uint16_t o1 = ggmlFloat2ToE4m3x2(
            ds1 * static_cast<float>((static_cast<int>(ql1a & 0xFu) | (static_cast<int>((qha >> 2) & 3u) << 4)) - 32),
            ds1 * static_cast<float>((static_cast<int>(ql1b & 0xFu) | (static_cast<int>((qhb >> 2) & 3u) << 4)) - 32));
        const uint16_t o2 = ggmlFloat2ToE4m3x2(
            ds2 * static_cast<float>((static_cast<int>(ql0a >> 4) | (static_cast<int>((qha >> 4) & 3u) << 4)) - 32),
            ds2 * static_cast<float>((static_cast<int>(ql0b >> 4) | (static_cast<int>((qhb >> 4) & 3u) << 4)) - 32));
        const uint16_t o3 = ggmlFloat2ToE4m3x2(
            ds3 * static_cast<float>((static_cast<int>(ql1a >> 4) | (static_cast<int>((qha >> 6) & 3u) << 4)) - 32),
            ds3 * static_cast<float>((static_cast<int>(ql1b >> 4) | (static_cast<int>((qhb >> 6) & 3u) << 4)) - 32));

        // Stage 256B into per-warp SMEM and flush with ONE contiguous STG.64 (uint2) across all 32 lanes.
        uint16_t* sOut16 = reinterpret_cast<uint16_t*>(sWarpBuf[warp]) + halfIdx * 64 + (l0 >> 1);
        sOut16[0] = o0; sOut16[16] = o1; sOut16[32] = o2; sOut16[48] = o3;
        __syncwarp();
        __stcs(reinterpret_cast<uint2*>(wFp8Out + (blkIdx << 8)) + lane,
               reinterpret_cast<const uint2*>(sWarpBuf[warp])[lane]);
        __syncwarp();
    };

    auto processQ6BlockStaged = [&](LongType blkIdx, int r, const uint8_t* blk) {
        unsigned int raw;
        uint16_t ql0, ql1, qh;
        if (blkIdx + 1 < totalWeightBlocks) {
            // Safe 16B-aligned LDG.128 burst (14 x 16B = 224B; trailing <=14B stay within next 210B block).
            const uintptr_t addr = reinterpret_cast<uintptr_t>(blk);
            const int byteShift = static_cast<int>(addr & 15u);
            const uint4* base16 = reinterpret_cast<const uint4*>(addr & ~static_cast<uintptr_t>(15u));
            if (lane < 14) {
                reinterpret_cast<uint4*>(sWarpBuf[warp])[lane] = __ldcs(base16 + lane);
            }
            __syncwarp();
            const uint8_t* sBlk = reinterpret_cast<const uint8_t*>(sWarpBuf[warp]) + byteShift;
            raw = (lane < 9) ? static_cast<unsigned int>(reinterpret_cast<const uint16_t*>(sBlk + 192)[lane]) : 0u;
            ql0 = *reinterpret_cast<const uint16_t*>(sBlk + ql0Off);
            ql1 = *reinterpret_cast<const uint16_t*>(sBlk + ql1Off);
            qh  = *reinterpret_cast<const uint16_t*>(sBlk + qhOff);
            __syncwarp();
        } else {
            raw = (lane < 9) ? static_cast<unsigned int>(__ldg(reinterpret_cast<const uint16_t*>(blk + 192) + lane)) : 0u;
            ql0 = __ldg(reinterpret_cast<const uint16_t*>(blk + ql0Off));
            ql1 = __ldg(reinterpret_cast<const uint16_t*>(blk + ql1Off));
            qh  = __ldg(reinterpret_cast<const uint16_t*>(blk + qhOff));
        }
        emitQ6BlockAligned(blkIdx, r, raw, ql0, ql1, qh);
    };

    for (uint32_t tile = static_cast<uint32_t>(blockIdx.x); tile < totalTiles; tile += static_cast<uint32_t>(gridDim.x)) {
        const uint32_t rowTile = tile / numBlocks32;
        const uint32_t b = tile - rowTile * numBlocks32;
        const LongType rowBase = static_cast<LongType>(rowTile) << 7;
        const bool fullTile = (rowBase + 128 <= N);

        if (fullTile && aligned2) {
            // Software-pipelined 16-block loop: keep the next block's 14x LDG.128 burst in registers
            // while converting & flushing STG.64 for the current block (overlaps DRAM fetch with ALU+STG).
            const LongType stride8 = numBlocks << 3;
            const LongType stride8Bytes = stride8 * 210;
            LongType curBlkIdx = (rowBase + warp) * numBlocks + static_cast<LongType>(b);
            const uint8_t* curBlk = wBytes + curBlkIdx * 210;
            bool curFast = (curBlkIdx + 1 < totalWeightBlocks);
            uint4 curVec = make_uint4(0u, 0u, 0u, 0u);
            if (curFast && lane < 14) {
                const uint4* base16 = reinterpret_cast<const uint4*>(
                    reinterpret_cast<uintptr_t>(curBlk) & ~static_cast<uintptr_t>(15u));
                curVec = __ldcs(base16 + lane);
            }
#pragma unroll 1
            for (int step = 0; step < 16; ++step) {
                const int r = warp + (step << 3);
                unsigned int raw;
                uint16_t ql0, ql1, qh;
                if (curFast) {
                    const int byteShift = static_cast<int>(reinterpret_cast<uintptr_t>(curBlk) & 15u);
                    if (lane < 14) {
                        reinterpret_cast<uint4*>(sWarpBuf[warp])[lane] = curVec;
                    }
                    __syncwarp();
                    const uint8_t* sBlk = reinterpret_cast<const uint8_t*>(sWarpBuf[warp]) + byteShift;
                    raw = (lane < 9) ? static_cast<unsigned int>(reinterpret_cast<const uint16_t*>(sBlk + 192)[lane]) : 0u;
                    ql0 = *reinterpret_cast<const uint16_t*>(sBlk + ql0Off);
                    ql1 = *reinterpret_cast<const uint16_t*>(sBlk + ql1Off);
                    qh  = *reinterpret_cast<const uint16_t*>(sBlk + qhOff);
                    __syncwarp();
                } else {
                    raw = (lane < 9) ? static_cast<unsigned int>(__ldg(reinterpret_cast<const uint16_t*>(curBlk + 192) + lane)) : 0u;
                    ql0 = __ldg(reinterpret_cast<const uint16_t*>(curBlk + ql0Off));
                    ql1 = __ldg(reinterpret_cast<const uint16_t*>(curBlk + ql1Off));
                    qh  = __ldg(reinterpret_cast<const uint16_t*>(curBlk + qhOff));
                }
                const LongType nextBlkIdx = curBlkIdx + stride8;
                const uint8_t* nextBlk = curBlk + stride8Bytes;
                const bool nextFast = (step + 1 < 16) && (nextBlkIdx + 1 < totalWeightBlocks);
                uint4 nextVec = make_uint4(0u, 0u, 0u, 0u);
                if (nextFast && lane < 14) {
                    const uint4* nextBase16 = reinterpret_cast<const uint4*>(
                        reinterpret_cast<uintptr_t>(nextBlk) & ~static_cast<uintptr_t>(15u));
                    nextVec = __ldcs(nextBase16 + lane);
                }
                emitQ6BlockAligned(curBlkIdx, r, raw, ql0, ql1, qh);
                curBlkIdx = nextBlkIdx;
                curBlk = nextBlk;
                curFast = nextFast;
                curVec = nextVec;
            }
        } else {
            for (int step = 0; step < 16; ++step) {
                const int r = warp + (step << 3);
                const LongType row = rowBase + r;
                if (row < N) {
                    const LongType blkIdx = row * numBlocks + static_cast<LongType>(b);
                    const uint8_t* blk = wBytes + blkIdx * 210;
                    if (aligned2) {
                        processQ6BlockStaged(blkIdx, r, blk);
                    } else {
                        unsigned int raw = 0u;
                        if (lane < 9) {
                            raw = static_cast<unsigned int>(blk[192 + lane * 2]) |
                                  (static_cast<unsigned int>(blk[192 + lane * 2 + 1]) << 8);
                        }
                        const unsigned int dBits = __shfl_sync(0xFFFFFFFFu, raw, 8);
                        const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(dBits)));
                        const float absD32 = fabsf(d) * 32.0f;

                        const unsigned int p0 = __shfl_sync(0xFFFFFFFFu, raw, scBase + 0);
                        const unsigned int p1 = __shfl_sync(0xFFFFFFFFu, raw, scBase + 1);
                        const unsigned int p2 = __shfl_sync(0xFFFFFFFFu, raw, scBase + 2);
                        const unsigned int p3 = __shfl_sync(0xFFFFFFFFu, raw, scBase + 3);

                        auto quarterScale = [&](unsigned int pair, int& scOut, uint8_t& ueOut, float& invOut) {
                            const int sLo = static_cast<int>(static_cast<int8_t>(pair & 0xFFu));
                            const int sHi = static_cast<int>(static_cast<int8_t>((pair >> 8) & 0xFFu));
                            scOut = static_cast<int>(static_cast<int8_t>((pair >> shift) & 0xFFu));
                            const float maxSc = fmaxf(fabsf(static_cast<float>(sLo)), fabsf(static_cast<float>(sHi)));
                            ggmlComputeUe8m0Scale(absD32 * maxSc, ueOut, invOut);
                        };

                        int sc0, sc1, sc2, sc3;
                        uint8_t ue0, ue1, ue2, ue3;
                        float inv0, inv1, inv2, inv3;
                        quarterScale(p0, sc0, ue0, inv0);
                        quarterScale(p1, sc1, ue1, inv1);
                        quarterScale(p2, sc2, ue2, inv2);
                        quarterScale(p3, sc3, ue3, inv3);

                        if (l0 == 0) {
                            const uint32_t quadUe = static_cast<uint32_t>(ue0) |
                                                    (static_cast<uint32_t>(ue1) << 8) |
                                                    (static_cast<uint32_t>(ue2) << 16) |
                                                    (static_cast<uint32_t>(ue3) << 24);
                            sScale[(halfIdx << 7) + ggmlMxfp8SwizzleWordIdx(r)] = quadUe;
                        }

                        const uint16_t ql0p = static_cast<uint16_t>(blk[ql0Off]) | (static_cast<uint16_t>(blk[ql0Off + 1]) << 8);
                        const uint16_t ql1p = static_cast<uint16_t>(blk[ql1Off]) | (static_cast<uint16_t>(blk[ql1Off + 1]) << 8);
                        const uint16_t qhp  = static_cast<uint16_t>(blk[qhOff])  | (static_cast<uint16_t>(blk[qhOff + 1]) << 8);
                        const uint32_t ql0a = ql0p & 0xFFu, ql0b = ql0p >> 8;
                        const uint32_t ql1a = ql1p & 0xFFu, ql1b = ql1p >> 8;
                        const uint32_t qha  = qhp  & 0xFFu, qhb  = qhp  >> 8;

                        const float ds0 = d * static_cast<float>(sc0) * inv0;
                        const float ds1 = d * static_cast<float>(sc1) * inv1;
                        const float ds2 = d * static_cast<float>(sc2) * inv2;
                        const float ds3 = d * static_cast<float>(sc3) * inv3;

                        const uint16_t o0 = ggmlFloat2ToE4m3x2(
                            ds0 * static_cast<float>((static_cast<int>(ql0a & 0xFu) | (static_cast<int>(qha & 3u) << 4)) - 32),
                            ds0 * static_cast<float>((static_cast<int>(ql0b & 0xFu) | (static_cast<int>(qhb & 3u) << 4)) - 32));
                        const uint16_t o1 = ggmlFloat2ToE4m3x2(
                            ds1 * static_cast<float>((static_cast<int>(ql1a & 0xFu) | (static_cast<int>((qha >> 2) & 3u) << 4)) - 32),
                            ds1 * static_cast<float>((static_cast<int>(ql1b & 0xFu) | (static_cast<int>((qhb >> 2) & 3u) << 4)) - 32));
                        const uint16_t o2 = ggmlFloat2ToE4m3x2(
                            ds2 * static_cast<float>((static_cast<int>(ql0a >> 4) | (static_cast<int>((qha >> 4) & 3u) << 4)) - 32),
                            ds2 * static_cast<float>((static_cast<int>(ql0b >> 4) | (static_cast<int>((qhb >> 4) & 3u) << 4)) - 32));
                        const uint16_t o3 = ggmlFloat2ToE4m3x2(
                            ds3 * static_cast<float>((static_cast<int>(ql1a >> 4) | (static_cast<int>((qha >> 6) & 3u) << 4)) - 32),
                            ds3 * static_cast<float>((static_cast<int>(ql1b >> 4) | (static_cast<int>((qhb >> 6) & 3u) << 4)) - 32));

                        uint8_t* hDst = wFp8Out + (blkIdx << 8) + halfIdx * 128 + l0;
                        hDst[0]  = static_cast<uint8_t>(o0 & 0xFFu); hDst[1]  = static_cast<uint8_t>(o0 >> 8);
                        hDst[32] = static_cast<uint8_t>(o1 & 0xFFu); hDst[33] = static_cast<uint8_t>(o1 >> 8);
                        hDst[64] = static_cast<uint8_t>(o2 & 0xFFu); hDst[65] = static_cast<uint8_t>(o2 >> 8);
                        hDst[96] = static_cast<uint8_t>(o3 & 0xFFu); hDst[97] = static_cast<uint8_t>(o3 >> 8);
                    }
                } else if (l0 == 0) {
                    sScale[(halfIdx << 7) + ggmlMxfp8SwizzleWordIdx(r)] = 0x7F7F7F7Fu;
                }
            }
        }

        __syncthreads();
        if (tid < 64) {
            const LongType tileIdx0 = static_cast<LongType>(rowTile) * kTiles + (static_cast<LongType>(b) << 1);
            reinterpret_cast<uint4*>(wScaleSwizzledOut + (tileIdx0 << 9))[tid] =
                reinterpret_cast<const uint4*>(sScale)[tid];
        }
        if (tile + static_cast<uint32_t>(gridDim.x) < totalTiles) {
            __syncthreads();
        }
    }
}

// 1-pass MXFP8 activation quantizer: each 256-thread CTA owns a 128-row x 4-kBlock (128-element)
// scale tile. Each half-warp (16 threads) quantizes 1 row x 128 elements with 100% coalesced
// uint4 loads and uint2 stores, buffers the 128 swizzled UE8M0 quads in 512 B SMEM, and flushes
// the entire 512 B scale tile via 32 coalesced uint4 stores (zero 512B-strided 4B scale scatter).
template <typename ActT>
SD_KERNEL __launch_bounds__(256, 6) static void ggmlQuantizeActToMxfp8Kernel(
    const ActT* __restrict__ act,
    uint8_t* __restrict__ actFp8Out,
    uint8_t* __restrict__ xScaleSwizzledOut,
    LongType M,
    LongType paddedM,
    LongType K,
    LongType kBlocks,
    LongType paddedKBlocks) {
    static_assert(sizeof(ActT) == 2 || std::is_same<ActT, float>::value,
                  "MXFP8 activation quantizer requires HALF/BFLOAT16/FLOAT32");
    struct ActFloat8 {
        float4 lo;
        float4 hi;
    };
    using RawVec = typename std::conditional<std::is_same<ActT, float>::value, ActFloat8, uint4>::type;
    auto loadRaw = [](const ActT* ptr) -> RawVec {
        if constexpr (std::is_same<ActT, float>::value) {
            return ActFloat8{
                __ldcs(reinterpret_cast<const float4*>(ptr)),
                __ldcs(reinterpret_cast<const float4*>(ptr + 4))
            };
        } else {
            return __ldcs(reinterpret_cast<const uint4*>(ptr));
        }
    };
    __shared__ alignas(16) uint32_t sScale[128];  // 1 128x4 tile = 512 B
    const int tid = static_cast<int>(threadIdx.x);
    const int halfWarp = tid >> 4;    // 0..15 (16 rows per step)
    const int lane16   = tid & 15;    // 0..15 (4 kBlocks x 4 subLanes)
    const int kInTile  = lane16 >> 2; // 0..3
    const bool quadLeader = (lane16 == 0);
    const uint32_t numRowTiles = static_cast<uint32_t>(paddedM >> 7);
    const uint32_t kTiles32 = static_cast<uint32_t>(paddedKBlocks >> 2);
    const LongType kTiles = paddedKBlocks >> 2;
    const bool multiTile = (gridDim.x < kTiles32) || (gridDim.y < numRowTiles);

    auto absFinite = [](float v) -> float {
        const float a = fabsf(v);
        return (__float_as_uint(a) < 0x7F800000u) ? a : 0.0f;
    };

    for (uint32_t rowTile = static_cast<uint32_t>(blockIdx.y); rowTile < numRowTiles; rowTile += static_cast<uint32_t>(gridDim.y)) {
      for (uint32_t kTile = static_cast<uint32_t>(blockIdx.x); kTile < kTiles32; kTile += static_cast<uint32_t>(gridDim.x)) {
        const LongType rowBase = static_cast<LongType>(rowTile) << 7;
        const LongType kBlk = (static_cast<LongType>(kTile) << 2) + static_cast<LongType>(kInTile);
        const LongType kColOff = (static_cast<LongType>(kTile) << 7) + (static_cast<LongType>(lane16) << 3);
        const bool validK = (kBlk < kBlocks);
        const bool fullTile = (rowBase + 128 <= M) && validK;

        auto quantizeRawRow = [&](LongType elemOff, int r, RawVec raw) {
            float f0, f1, f2, f3, f4, f5, f6, f7;
            float localMax;
            if constexpr (std::is_same<ActT, float>::value) {
                f0 = raw.lo.x; f1 = raw.lo.y; f2 = raw.lo.z; f3 = raw.lo.w;
                f4 = raw.hi.x; f5 = raw.hi.y; f6 = raw.hi.z; f7 = raw.hi.w;
                const float m01 = fmaxf(fabsf(f0), fabsf(f1));
                const float m23 = fmaxf(fabsf(f2), fabsf(f3));
                const float m45 = fmaxf(fabsf(f4), fabsf(f5));
                const float m67 = fmaxf(fabsf(f6), fabsf(f7));
                localMax = fmaxf(fmaxf(m01, m23), fmaxf(m45, m67));
                if (__builtin_expect(!(localMax < 3.4e38f), 0)) {
                    localMax = fmaxf(fmaxf(absFinite(f0), absFinite(f1)), fmaxf(absFinite(f2), absFinite(f3)));
                    localMax = fmaxf(localMax, fmaxf(fmaxf(absFinite(f4), absFinite(f5)), fmaxf(absFinite(f6), absFinite(f7))));
                }
            } else if constexpr (std::is_same<ActT, float16>::value) {
                const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
                const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
                const float2 a45 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
                const float2 a67 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
                f0 = a01.x; f1 = a01.y; f2 = a23.x; f3 = a23.y;
                f4 = a45.x; f5 = a45.y; f6 = a67.x; f7 = a67.y;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                const uint32_t m01 = raw.x & 0x7FFF7FFFu;
                const uint32_t m23 = raw.y & 0x7FFF7FFFu;
                const uint32_t m45 = raw.z & 0x7FFF7FFFu;
                const uint32_t m67 = raw.w & 0x7FFF7FFFu;
                uint32_t pMax0, pMax1, pMax;
                asm("max.f16x2 %0, %1, %2;" : "=r"(pMax0) : "r"(m01), "r"(m23));
                asm("max.f16x2 %0, %1, %2;" : "=r"(pMax1) : "r"(m45), "r"(m67));
                asm("max.f16x2 %0, %1, %2;" : "=r"(pMax)  : "r"(pMax0), "r"(pMax1));
                const float2 pm = __half22float2(*reinterpret_cast<const __half2*>(&pMax));
                localMax = fmaxf(pm.x, pm.y);
                if (__builtin_expect(!(localMax < 65536.0f), 0)) {
                    localMax = fmaxf(fmaxf(absFinite(f0), absFinite(f1)), fmaxf(absFinite(f2), absFinite(f3)));
                    localMax = fmaxf(localMax, fmaxf(fmaxf(absFinite(f4), absFinite(f5)), fmaxf(absFinite(f6), absFinite(f7))));
                }
#else
                localMax = fmaxf(fmaxf(absFinite(f0), absFinite(f1)), fmaxf(absFinite(f2), absFinite(f3)));
                localMax = fmaxf(localMax, fmaxf(fmaxf(absFinite(f4), absFinite(f5)), fmaxf(absFinite(f6), absFinite(f7))));
#endif
            } else {
                f0 = __uint_as_float((raw.x & 0xFFFFu) << 16);
                f1 = __uint_as_float(raw.x & 0xFFFF0000u);
                f2 = __uint_as_float((raw.y & 0xFFFFu) << 16);
                f3 = __uint_as_float(raw.y & 0xFFFF0000u);
                f4 = __uint_as_float((raw.z & 0xFFFFu) << 16);
                f5 = __uint_as_float(raw.z & 0xFFFF0000u);
                f6 = __uint_as_float((raw.w & 0xFFFFu) << 16);
                f7 = __uint_as_float(raw.w & 0xFFFF0000u);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                const uint32_t m01 = raw.x & 0x7FFF7FFFu;
                const uint32_t m23 = raw.y & 0x7FFF7FFFu;
                const uint32_t m45 = raw.z & 0x7FFF7FFFu;
                const uint32_t m67 = raw.w & 0x7FFF7FFFu;
                uint32_t pMax0, pMax1, pMax;
                asm("max.bf16x2 %0, %1, %2;" : "=r"(pMax0) : "r"(m01), "r"(m23));
                asm("max.bf16x2 %0, %1, %2;" : "=r"(pMax1) : "r"(m45), "r"(m67));
                asm("max.bf16x2 %0, %1, %2;" : "=r"(pMax)  : "r"(pMax0), "r"(pMax1));
                localMax = fmaxf(__uint_as_float((pMax & 0xFFFFu) << 16), __uint_as_float(pMax & 0xFFFF0000u));
                if (__builtin_expect(!(localMax < 3.4e38f), 0)) {
                    localMax = fmaxf(fmaxf(absFinite(f0), absFinite(f1)), fmaxf(absFinite(f2), absFinite(f3)));
                    localMax = fmaxf(localMax, fmaxf(fmaxf(absFinite(f4), absFinite(f5)), fmaxf(absFinite(f6), absFinite(f7))));
                }
#else
                localMax = fmaxf(fmaxf(absFinite(f0), absFinite(f1)), fmaxf(absFinite(f2), absFinite(f3)));
                localMax = fmaxf(localMax, fmaxf(fmaxf(absFinite(f4), absFinite(f5)), fmaxf(absFinite(f6), absFinite(f7))));
#endif
            }
            float bMax = fmaxf(localMax, __shfl_xor_sync(0xFFFFFFFFu, localMax, 2));
            bMax = fmaxf(bMax, __shfl_xor_sync(0xFFFFFFFFu, bMax, 1));
            uint8_t ue8m0;
            float invScale;
            ggmlComputeUe8m0Scale(bMax, ue8m0, invScale);
            const uint16_t p0 = ggmlFloat2ToE4m3x2(f0 * invScale, f1 * invScale);
            const uint16_t p1 = ggmlFloat2ToE4m3x2(f2 * invScale, f3 * invScale);
            const uint16_t p2 = ggmlFloat2ToE4m3x2(f4 * invScale, f5 * invScale);
            const uint16_t p3 = ggmlFloat2ToE4m3x2(f6 * invScale, f7 * invScale);
            __stcs(reinterpret_cast<uint2*>(actFp8Out + elemOff),
                   make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                              static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16)));
            const uint32_t u0 = static_cast<uint32_t>(ue8m0);
            const uint32_t u1 = __shfl_down_sync(0xFFFFFFFFu, u0, 4);
            const uint32_t pair = u0 | (u1 << 8);
            const uint32_t hiPair = __shfl_down_sync(0xFFFFFFFFu, pair, 8);
            if (quadLeader) {
                sScale[ggmlMxfp8SwizzleWordIdx(r)] = pair | (hiPair << 16);
            }
        };

        if (fullTile) {
            const LongType rowStride16 = K << 4;
            LongType curOff = (rowBase + halfWarp) * K + kColOff;
            // Software-pipelined 8-step prefetch: overlap next-row uint4 __ldg latency
            // with the current row's FP8 conversion, STG.64, and warp scale shuffles.
            RawVec rawCur = loadRaw(act + curOff);
#pragma unroll 1
            for (int step = 0; step < 8; ++step) {
                const int r = (step << 4) + halfWarp;
                const LongType nextOff = curOff + rowStride16;
                RawVec rawNext;
                if (step < 7) {
                    rawNext = loadRaw(act + nextOff);
                }
                quantizeRawRow(curOff, r, rawCur);
                rawCur = rawNext;
                curOff = nextOff;
            }
        } else {
            for (int step = 0; step < 8; ++step) {
                const int r = (step << 4) + halfWarp;
                const LongType m = rowBase + r;
                const bool valid = (m < M) && validK;
                float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
                float f4 = 0.0f, f5 = 0.0f, f6 = 0.0f, f7 = 0.0f;
                float localMax = 0.0f;
                LongType elemOff = 0;
                if (valid) {
                    elemOff = m * K + kColOff;
                    const RawVec raw = loadRaw(act + elemOff);
                    if constexpr (std::is_same<ActT, float>::value) {
                        f0 = raw.lo.x; f1 = raw.lo.y; f2 = raw.lo.z; f3 = raw.lo.w;
                        f4 = raw.hi.x; f5 = raw.hi.y; f6 = raw.hi.z; f7 = raw.hi.w;
                    } else if constexpr (std::is_same<ActT, float16>::value) {
                        const float2 a01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
                        const float2 a23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
                        const float2 a45 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
                        const float2 a67 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
                        f0 = a01.x; f1 = a01.y; f2 = a23.x; f3 = a23.y;
                        f4 = a45.x; f5 = a45.y; f6 = a67.x; f7 = a67.y;
                    } else {
                        f0 = __uint_as_float((raw.x & 0xFFFFu) << 16);
                        f1 = __uint_as_float(raw.x & 0xFFFF0000u);
                        f2 = __uint_as_float((raw.y & 0xFFFFu) << 16);
                        f3 = __uint_as_float(raw.y & 0xFFFF0000u);
                        f4 = __uint_as_float((raw.z & 0xFFFFu) << 16);
                        f5 = __uint_as_float(raw.z & 0xFFFF0000u);
                        f6 = __uint_as_float((raw.w & 0xFFFFu) << 16);
                        f7 = __uint_as_float(raw.w & 0xFFFF0000u);
                    }
                    localMax = fmaxf(fmaxf(absFinite(f0), absFinite(f1)), fmaxf(absFinite(f2), absFinite(f3)));
                    localMax = fmaxf(localMax, fmaxf(fmaxf(absFinite(f4), absFinite(f5)), fmaxf(absFinite(f6), absFinite(f7))));
                }
                // Unconditional full-warp shuffles keep mask 0xFFFFFFFFu legal even when M is not a multiple of 2.
                float bMax = fmaxf(localMax, __shfl_xor_sync(0xFFFFFFFFu, localMax, 2));
                bMax = fmaxf(bMax, __shfl_xor_sync(0xFFFFFFFFu, bMax, 1));
                uint8_t ue8m0 = 127u;
                if (valid) {
                    float invScale;
                    ggmlComputeUe8m0Scale(bMax, ue8m0, invScale);
                    const uint16_t p0 = ggmlFloat2ToE4m3x2(f0 * invScale, f1 * invScale);
                    const uint16_t p1 = ggmlFloat2ToE4m3x2(f2 * invScale, f3 * invScale);
                    const uint16_t p2 = ggmlFloat2ToE4m3x2(f4 * invScale, f5 * invScale);
                    const uint16_t p3 = ggmlFloat2ToE4m3x2(f6 * invScale, f7 * invScale);
                    *reinterpret_cast<uint2*>(actFp8Out + elemOff) =
                        make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                                   static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
                }
                const uint32_t u0 = static_cast<uint32_t>(ue8m0);
                const uint32_t u1 = __shfl_down_sync(0xFFFFFFFFu, u0, 4);
                const uint32_t pair = u0 | (u1 << 8);
                const uint32_t hiPair = __shfl_down_sync(0xFFFFFFFFu, pair, 8);
                if (quadLeader) {
                    sScale[ggmlMxfp8SwizzleWordIdx(r)] = pair | (hiPair << 16);
                }
            }
        }

        __syncthreads();
        if (tid < 32) {
            const LongType tileIdx = static_cast<LongType>(rowTile) * kTiles + static_cast<LongType>(kTile);
            reinterpret_cast<uint4*>(xScaleSwizzledOut + (tileIdx << 9))[tid] =
                reinterpret_cast<const uint4*>(sScale)[tid];
        }
        if (multiTile) {
            __syncthreads();
        }
      }
    }
}

// Bit-exact storage-rounded activation-mul element for fused MXFP8 quantization:
// rounds act(g) and (act(g) * u) to ActT via hardware cvt.rn.{f16,bf16}.f32 so the
// quantized MXFP8 input is 0-ULP identical to running gelu_and_mul(tanh)/silu_and_mul
// followed by ggmlQuantizeActToMxfp8Kernel.
template <typename ActT, bool kIsGeluTanh>
SD_DEVICE SD_INLINE float ggmlActMulStorageFloat(float g, float u) {
    float actVal;
    if constexpr (kIsGeluTanh) {
        const float inner = static_cast<float>(math::kernel::kSqrtTwoOverPi) *
                            (g + static_cast<float>(math::kernel::kTanhGeluCubic) * g * g * g);
        actVal = 0.5f * g * (1.0f + sd::math::sd_tanh<float, float>(inner));
    } else {
        actVal = g * (1.0f / (1.0f + sd::math::sd_exp<float, float>(-g)));
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (std::is_same<ActT, float16>::value) {
        uint16_t aRaw, oRaw;
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(aRaw) : "f"(actVal));
        const float aRound = __half2float(__ushort_as_half(aRaw));
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(oRaw) : "f"(aRound * u));
        return __half2float(__ushort_as_half(oRaw));
    } else {
        uint16_t aRaw, oRaw;
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(aRaw) : "f"(actVal));
        const float aRound = __uint_as_float(static_cast<uint32_t>(aRaw) << 16);
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(oRaw) : "f"(aRound * u));
        return __uint_as_float(static_cast<uint32_t>(oRaw) << 16);
    }
#else
    const ActT aRound = static_cast<ActT>(actVal);
    const ActT oRound = static_cast<ActT>(static_cast<float>(aRound) * u);
    return static_cast<float>(oRound);
#endif
}

// Single-pass fused activation-mul + MXFP8 activation quantizer:
// reads gate and up directly via 128-bit __ldcs, computes bit-exact act(gate)*up in registers,
// and emits E4M3FN + swizzled UE8M0 scales directly to the MXFP8 slab — eliminating both the
// DRAM write and DRAM read of the intermediate [M, K] activation tensor (-44% DRAM traffic).
template <typename ActT, bool kIsGeluTanh>
SD_KERNEL __launch_bounds__(256, 5) static void ggmlActMulQuantizeToMxfp8Kernel(
    const ActT* __restrict__ gate,
    const ActT* __restrict__ up,
    uint8_t* __restrict__ actFp8Out,
    uint8_t* __restrict__ xScaleSwizzledOut,
    LongType M,
    LongType paddedM,
    LongType K,
    LongType kBlocks,
    LongType paddedKBlocks) {
    static_assert(sizeof(ActT) == 2, "ggmlActMulQuantizeToMxfp8Kernel requires HALF or BFLOAT16");
    __shared__ alignas(16) uint32_t sScale[128];  // 1 128x4 tile = 512 B
    const int tid = static_cast<int>(threadIdx.x);
    const int halfWarp = tid >> 4;    // 0..15 (16 rows per step)
    const int lane16   = tid & 15;    // 0..15 (4 kBlocks x 4 subLanes)
    const int kInTile  = lane16 >> 2; // 0..3
    const bool quadLeader = (lane16 == 0);
    const uint32_t numRowTiles = static_cast<uint32_t>(paddedM >> 7);
    const uint32_t kTiles32 = static_cast<uint32_t>(paddedKBlocks >> 2);
    const LongType kTiles = paddedKBlocks >> 2;
    const bool multiTile = (gridDim.x < kTiles32) || (gridDim.y < numRowTiles);

    auto absFinite = [](float v) -> float {
        const float a = fabsf(v);
        return (__float_as_uint(a) < 0x7F800000u) ? a : 0.0f;
    };

    auto evalPair = [](uint32_t gWord, uint32_t uWord, float& out0, float& out1) {
        if constexpr (std::is_same<ActT, float16>::value) {
            const float2 g2 = __half22float2(*reinterpret_cast<const __half2*>(&gWord));
            const float2 u2 = __half22float2(*reinterpret_cast<const __half2*>(&uWord));
            out0 = ggmlActMulStorageFloat<ActT, kIsGeluTanh>(g2.x, u2.x);
            out1 = ggmlActMulStorageFloat<ActT, kIsGeluTanh>(g2.y, u2.y);
        } else {
            out0 = ggmlActMulStorageFloat<ActT, kIsGeluTanh>(
                __uint_as_float((gWord & 0xFFFFu) << 16),
                __uint_as_float((uWord & 0xFFFFu) << 16));
            out1 = ggmlActMulStorageFloat<ActT, kIsGeluTanh>(
                __uint_as_float(gWord & 0xFFFF0000u),
                __uint_as_float(uWord & 0xFFFF0000u));
        }
    };

    for (uint32_t rowTile = static_cast<uint32_t>(blockIdx.y); rowTile < numRowTiles; rowTile += static_cast<uint32_t>(gridDim.y)) {
      for (uint32_t kTile = static_cast<uint32_t>(blockIdx.x); kTile < kTiles32; kTile += static_cast<uint32_t>(gridDim.x)) {
        const LongType rowBase = static_cast<LongType>(rowTile) << 7;
        const LongType kBlk = (static_cast<LongType>(kTile) << 2) + static_cast<LongType>(kInTile);
        const LongType kColOff = (static_cast<LongType>(kTile) << 7) + (static_cast<LongType>(lane16) << 3);
        const bool validK = (kBlk < kBlocks);
        const bool fullTile = (rowBase + 128 <= M) && validK;

        auto quantizePairRow = [&](LongType elemOff, int r, uint4 rawG, uint4 rawU) {
            float f0, f1, f2, f3, f4, f5, f6, f7;
            evalPair(rawG.x, rawU.x, f0, f1);
            evalPair(rawG.y, rawU.y, f2, f3);
            evalPair(rawG.z, rawU.z, f4, f5);
            evalPair(rawG.w, rawU.w, f6, f7);
            const float m01 = fmaxf(fabsf(f0), fabsf(f1));
            const float m23 = fmaxf(fabsf(f2), fabsf(f3));
            const float m45 = fmaxf(fabsf(f4), fabsf(f5));
            const float m67 = fmaxf(fabsf(f6), fabsf(f7));
            float localMax = fmaxf(fmaxf(m01, m23), fmaxf(m45, m67));
            if (__builtin_expect(!(localMax < 3.4e38f), 0)) {
                localMax = fmaxf(fmaxf(absFinite(f0), absFinite(f1)), fmaxf(absFinite(f2), absFinite(f3)));
                localMax = fmaxf(localMax, fmaxf(fmaxf(absFinite(f4), absFinite(f5)), fmaxf(absFinite(f6), absFinite(f7))));
            }
            float bMax = fmaxf(localMax, __shfl_xor_sync(0xFFFFFFFFu, localMax, 2));
            bMax = fmaxf(bMax, __shfl_xor_sync(0xFFFFFFFFu, bMax, 1));
            uint8_t ue8m0;
            float invScale;
            ggmlComputeUe8m0Scale(bMax, ue8m0, invScale);
            const uint16_t p0 = ggmlFloat2ToE4m3x2(f0 * invScale, f1 * invScale);
            const uint16_t p1 = ggmlFloat2ToE4m3x2(f2 * invScale, f3 * invScale);
            const uint16_t p2 = ggmlFloat2ToE4m3x2(f4 * invScale, f5 * invScale);
            const uint16_t p3 = ggmlFloat2ToE4m3x2(f6 * invScale, f7 * invScale);
            __stcs(reinterpret_cast<uint2*>(actFp8Out + elemOff),
                   make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                              static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16)));
            const uint32_t u0 = static_cast<uint32_t>(ue8m0);
            const uint32_t u1 = __shfl_down_sync(0xFFFFFFFFu, u0, 4);
            const uint32_t pair = u0 | (u1 << 8);
            const uint32_t hiPair = __shfl_down_sync(0xFFFFFFFFu, pair, 8);
            if (quadLeader) {
                sScale[ggmlMxfp8SwizzleWordIdx(r)] = pair | (hiPair << 16);
            }
        };

        if (fullTile) {
            const LongType rowStride16 = K << 4;
            LongType curOff = (rowBase + halfWarp) * K + kColOff;
#pragma unroll 1
            for (int step = 0; step < 8; ++step) {
                const int r = (step << 4) + halfWarp;
                const uint4 rawG = __ldcs(reinterpret_cast<const uint4*>(gate + curOff));
                const uint4 rawU = __ldcs(reinterpret_cast<const uint4*>(up + curOff));
                quantizePairRow(curOff, r, rawG, rawU);
                curOff += rowStride16;
            }
        } else {
            for (int step = 0; step < 8; ++step) {
                const int r = (step << 4) + halfWarp;
                const LongType m = rowBase + r;
                const bool valid = (m < M) && validK;
                float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
                float f4 = 0.0f, f5 = 0.0f, f6 = 0.0f, f7 = 0.0f;
                float localMax = 0.0f;
                LongType elemOff = 0;
                if (valid) {
                    elemOff = m * K + kColOff;
                    const uint4 rawG = __ldcs(reinterpret_cast<const uint4*>(gate + elemOff));
                    const uint4 rawU = __ldcs(reinterpret_cast<const uint4*>(up + elemOff));
                    evalPair(rawG.x, rawU.x, f0, f1);
                    evalPair(rawG.y, rawU.y, f2, f3);
                    evalPair(rawG.z, rawU.z, f4, f5);
                    evalPair(rawG.w, rawU.w, f6, f7);
                    localMax = fmaxf(fmaxf(absFinite(f0), absFinite(f1)), fmaxf(absFinite(f2), absFinite(f3)));
                    localMax = fmaxf(localMax, fmaxf(fmaxf(absFinite(f4), absFinite(f5)), fmaxf(absFinite(f6), absFinite(f7))));
                }
                float bMax = fmaxf(localMax, __shfl_xor_sync(0xFFFFFFFFu, localMax, 2));
                bMax = fmaxf(bMax, __shfl_xor_sync(0xFFFFFFFFu, bMax, 1));
                uint8_t ue8m0 = 127u;
                if (valid) {
                    float invScale;
                    ggmlComputeUe8m0Scale(bMax, ue8m0, invScale);
                    const uint16_t p0 = ggmlFloat2ToE4m3x2(f0 * invScale, f1 * invScale);
                    const uint16_t p1 = ggmlFloat2ToE4m3x2(f2 * invScale, f3 * invScale);
                    const uint16_t p2 = ggmlFloat2ToE4m3x2(f4 * invScale, f5 * invScale);
                    const uint16_t p3 = ggmlFloat2ToE4m3x2(f6 * invScale, f7 * invScale);
                    *reinterpret_cast<uint2*>(actFp8Out + elemOff) =
                        make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                                   static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
                }
                const uint32_t u0 = static_cast<uint32_t>(ue8m0);
                const uint32_t u1 = __shfl_down_sync(0xFFFFFFFFu, u0, 4);
                const uint32_t pair = u0 | (u1 << 8);
                const uint32_t hiPair = __shfl_down_sync(0xFFFFFFFFu, pair, 8);
                if (quadLeader) {
                    sScale[ggmlMxfp8SwizzleWordIdx(r)] = pair | (hiPair << 16);
                }
            }
        }

        __syncthreads();
        if (tid < 32) {
            const LongType tileIdx = static_cast<LongType>(rowTile) * kTiles + static_cast<LongType>(kTile);
            reinterpret_cast<uint4*>(xScaleSwizzledOut + (tileIdx << 9))[tid] =
                reinterpret_cast<const uint4*>(sScale)[tid];
        }
        if (multiTile) {
            __syncthreads();
        }
      }
    }
}

struct GgmlPendingActMulState {
    bool active = false;
    sd::LaunchContext* context = nullptr;
    sd::NDArray* gate = nullptr;
    sd::NDArray* up = nullptr;
    sd::NDArray* deferredOutput = nullptr;
    GgmlPendingActMulKind kind = GgmlPendingActMulKind::NONE;
};

static thread_local GgmlPendingActMulState tl_ggmlPendingActMul;

static bool qmatmulFuseActMulEnabled() {
    static const bool enabled = []() -> bool {
        const char* env = std::getenv("ND4J_GGML_QMATMUL_FUSE_ACTMUL");
        if (env == nullptr || env[0] == '\0') return true;
        return !(env[0] == '0' || env[0] == 'f' || env[0] == 'F' || env[0] == 'n' || env[0] == 'N' ||
                 (env[0] == 'o' && env[1] == 'f'));
    }();
    return enabled;
}

static void materializePendingActMul_(const GgmlPendingActMulState& st) {
    if (!st.active || st.gate == nullptr || st.up == nullptr || st.deferredOutput == nullptr) return;
    if (st.kind == GgmlPendingActMulKind::GELU_TANH_AND_MUL) {
#if NOT_EXCLUDED(OP_gelu_and_mul)
        geluTanhAndMul(st.context, st.gate, st.up, st.deferredOutput);
#endif
    } else if (st.kind == GgmlPendingActMulKind::SILU_AND_MUL) {
#if NOT_EXCLUDED(OP_silu_and_mul) || NOT_EXCLUDED(OP_swish_mul)
        siluAndMul(st.context, st.gate, st.up, st.deferredOutput);
#endif
    }
}

// Controlled by ND4J_GGML_QMATMUL_MXFP8:
//   unset / auto : enabled on sm_100+ for M >= 512 (M=1024 prefill wins by eliminating
//                  ggmlApplyOuterScaleKernel; M=256 warm chunks prefer Tier-2 FP8
//                  nvjet_sm121_qqsss_mma which has better SM occupancy)
//   "0" / "off"  : disabled
//   "1" / "on"   : enabled for M >= 16 (explicit A/B or small-M testing)
static int qmatmulMxfp8PrefillMode() {
    static const int mode = []() -> int {
        const char* env = std::getenv("ND4J_GGML_QMATMUL_MXFP8");
        if (env == nullptr || env[0] == '\0') return 2;
        if (env[0] == '0' || env[0] == 'f' || env[0] == 'F' || env[0] == 'n' || env[0] == 'N' ||
            (env[0] == 'o' && env[1] == 'f')) {
            return 0;
        }
        return 1;
    }();
    return mode;
}

// Persistent content-version-keyed per-device LRU cache for dequantized Q4_K/Q6_K -> FP8/MXFP8
// weights + scales on high-VRAM unified/datacenter GPUs (totalMem >= 48 GiB, freeMem >= 24 GiB).
// Eliminates redundant weight dequantization across multi-chunk prefill (e.g. 5-30 chunks of 1024)
// and subsequent warm chat turns while keeping 0 bytes allocated on 16-24 GB cards.
static bool qmatmulFp8WeightCacheEnabled() {
    static const bool enabled = []() -> bool {
        const char* env = std::getenv("ND4J_GGML_FP8_WEIGHT_CACHE");
        if (env == nullptr || env[0] == '\0') return true;
        return !(env[0] == '0' || env[0] == 'f' || env[0] == 'F' || env[0] == 'n' || env[0] == 'N' ||
                 (env[0] == 'o' && (env[1] == 'f' || env[1] == 'F')));
    }();
    return enabled;
}

struct GgmlFp8WeightKey {
    int deviceId;
    uint64_t contentGen;
    uint64_t writeTick;
    LongType offset;
    long long N;
    long long K;
    int quantType;
    int format;  // 1 = MXFP8 (UE8M0), 2 = FP8 per-row (FP32 scale)
    bool operator==(const GgmlFp8WeightKey& o) const {
        return deviceId == o.deviceId && contentGen == o.contentGen && writeTick == o.writeTick &&
               offset == o.offset && N == o.N && K == o.K && quantType == o.quantType && format == o.format;
    }
};

struct GgmlFp8WeightKeyHash {
    size_t operator()(const GgmlFp8WeightKey& k) const {
        size_t h = static_cast<size_t>(k.deviceId);
        auto mix = [&](uint64_t v) {
            h ^= static_cast<size_t>(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        mix(k.contentGen);
        mix(k.writeTick);
        mix(static_cast<uint64_t>(k.offset));
        mix(static_cast<uint64_t>(k.N));
        mix(static_cast<uint64_t>(k.K));
        mix((static_cast<uint64_t>(k.quantType) << 8) | static_cast<uint64_t>(k.format));
        return h;
    }
};

struct GgmlFp8WeightEntry {
    GgmlFp8WeightKey key;
    void* devPtr = nullptr;
    size_t bytes = 0;
    cudaEvent_t readyEvent = nullptr;
    cudaStream_t creatorStream = nullptr;
    bool ready = false;
};

struct GgmlFp8WeightDeviceCache {
    std::list<GgmlFp8WeightEntry> lru;
    std::unordered_map<GgmlFp8WeightKey, std::list<GgmlFp8WeightEntry>::iterator, GgmlFp8WeightKeyHash> index;
    size_t usedBytes = 0;
    size_t capBytes = 0;
    bool capInitialized = false;
};

static std::mutex& ggmlFp8WeightCacheMutex() {
    static std::mutex m;
    return m;
}

static std::unordered_map<int, GgmlFp8WeightDeviceCache>& ggmlFp8WeightDeviceCaches() {
    static std::unordered_map<int, GgmlFp8WeightDeviceCache> caches;
    return caches;
}

static bool buildGgmlFp8WeightKey(NDArray* weights, int deviceId, long long N, long long K,
                                  int quantType, int format, GgmlFp8WeightKey& out) {
    if (!qmatmulFp8WeightCacheEnabled() || weights == nullptr) return false;
    DataBuffer* buf = weights->dataBuffer();
    if (buf == nullptr || !buf->tracksContentWrites()) return false;
    out.deviceId = deviceId;
    out.contentGen = buf->contentGeneration();
    out.writeTick = static_cast<uint64_t>(buf->lastWriteTick());
    out.offset = weights->offset();
    out.N = N;
    out.K = K;
    out.quantType = quantType;
    out.format = format;
    return true;
}

static uint8_t* lookupCachedGgmlFp8Weight(const GgmlFp8WeightKey& key, cudaStream_t stream, bool capturing) {
    std::lock_guard<std::mutex> lock(ggmlFp8WeightCacheMutex());
    auto& dc = ggmlFp8WeightDeviceCaches()[key.deviceId];
    auto it = dc.index.find(key);
    if (it == dc.index.end()) return nullptr;
    auto listIt = it->second;
    if (!listIt->ready) {
        if (listIt->readyEvent != nullptr) {
            const cudaError_t q = cudaEventQuery(listIt->readyEvent);
            if (q == cudaSuccess) {
                listIt->ready = true;
                cudaEventDestroy(listIt->readyEvent);
                listIt->readyEvent = nullptr;
            } else if (capturing) {
                if (listIt->creatorStream != stream) return nullptr;
            } else if (listIt->creatorStream != stream) {
                if (cudaStreamWaitEvent(stream, listIt->readyEvent, 0) != cudaSuccess) return nullptr;
            }
        }
    }
    dc.lru.splice(dc.lru.begin(), dc.lru, listIt);
    return static_cast<uint8_t*>(listIt->devPtr);
}

static size_t ggmlEffectiveFreeGpuMemBytes(int deviceId, size_t cudaFreeMem, size_t cudaTotalMem) {
#if defined(__linux__)
    int integrated = 0;
    if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, deviceId) == cudaSuccess && integrated != 0) {
        // On Linux UMA/integrated GPUs (e.g. DGX Spark GB10), cudaMemGetInfo subtracts
        // reclaimable OS page cache (often 50-80 GiB after prior model loads), causing
        // the MXFP8 weight cache gate to latch capBytes=0 even with >70 GiB MemAvailable.
        FILE* f = std::fopen("/proc/meminfo", "r");
        if (f != nullptr) {
            char line[256];
            unsigned long long availKb = 0;
            while (std::fgets(line, sizeof(line), f) != nullptr) {
                if (std::sscanf(line, "MemAvailable: %llu kB", &availKb) == 1) {
                    break;
                }
            }
            std::fclose(f);
            if (availKb > 0) {
                size_t availBytes = static_cast<size_t>(availKb) * 1024ULL;
                if (availBytes > cudaTotalMem) availBytes = cudaTotalMem;
                if (availBytes > cudaFreeMem) return availBytes;
            }
        }
    }
#else
    (void)deviceId;
    (void)cudaTotalMem;
#endif
    return cudaFreeMem;
}

static uint8_t* allocCachedGgmlFp8WeightSlot(const GgmlFp8WeightKey& key, size_t bytes,
                                             cudaStream_t stream, cudaEvent_t& outEvent) {
    outEvent = nullptr;
    std::lock_guard<std::mutex> lock(ggmlFp8WeightCacheMutex());
    auto& dc = ggmlFp8WeightDeviceCaches()[key.deviceId];
    if (!dc.capInitialized) {
        size_t freeMem = 0, totalMem = 0;
        if (cudaMemGetInfo(&freeMem, &totalMem) == cudaSuccess) {
            freeMem = ggmlEffectiveFreeGpuMemBytes(key.deviceId, freeMem, totalMem);
            constexpr size_t kMinTotalMem = 48ULL << 30;  // 48 GiB+ GPUs only (zero alloc on 16-24 GB cards)
            constexpr size_t kMinFreeMem  = 24ULL << 30;  // require >= 24 GiB free at init
            constexpr size_t kReserveHeadroom = 16ULL << 30;  // always leave >= 16 GiB free for OS + KV + graphs
            constexpr size_t kMaxCacheBytes = 40ULL << 30;
            if (totalMem >= kMinTotalMem && freeMem >= kMinFreeMem && freeMem > kReserveHeadroom) {
                const size_t threeQuartersFree = (freeMem / 4ULL) * 3ULL;
                const size_t safeFree = freeMem - kReserveHeadroom;
                const size_t budget = threeQuartersFree < safeFree ? threeQuartersFree : safeFree;
                dc.capBytes = budget < kMaxCacheBytes ? budget : kMaxCacheBytes;
            } else {
                dc.capBytes = 0;
            }
        } else {
            cudaGetLastError();
            dc.capBytes = 0;
        }
        dc.capInitialized = true;
    }
    if (dc.capBytes == 0 || bytes > dc.capBytes) return nullptr;

    // Never evict live entries with cudaDeviceSynchronize() + cudaFree() inside the hot
    // inference loop. If the budget is full, return nullptr and use the transient scratch.
    if (dc.usedBytes + bytes > dc.capBytes) {
        return nullptr;
    }

    void* ptr = nullptr;
    bool usedAsync = false;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11020
    if (!zluda::isZludaRuntimeAvailable()) {
        int memPoolSupported = 0;
        if (cudaDeviceGetAttribute(&memPoolSupported, cudaDevAttrMemoryPoolsSupported, key.deviceId) == cudaSuccess &&
            memPoolSupported != 0) {
            if (cudaMallocAsync(&ptr, bytes, stream) == cudaSuccess && ptr != nullptr) {
                usedAsync = true;
            } else {
                cudaGetLastError();
                ptr = nullptr;
            }
        }
    }
#endif
    if (ptr == nullptr && (cudaMalloc(&ptr, bytes) != cudaSuccess || ptr == nullptr)) {
        cudaGetLastError();
        return nullptr;
    }
    cudaEvent_t ev = nullptr;
    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11020
        if (usedAsync) {
            cudaFreeAsync(ptr, stream);
        } else
#endif
        {
            cudaFree(ptr);
        }
        return nullptr;
    }
    GgmlFp8WeightEntry entry;
    entry.key = key;
    entry.devPtr = ptr;
    entry.bytes = bytes;
    entry.readyEvent = ev;
    entry.creatorStream = stream;
    entry.ready = false;
    dc.lru.push_front(entry);
    dc.index[key] = dc.lru.begin();
    dc.usedBytes += bytes;
    outEvent = ev;
    return static_cast<uint8_t*>(ptr);
}

static bool tryLaunchQMatMulMxfp8Blackwell(LaunchContext* context, NDArray* act, NDArray* weights, const uint8_t* wDev,
                                           NDArray* result, long long M, long long N, long long K,
                                           int quantType, cudaStream_t* stream, bool capturing,
                                           const GgmlPendingActMulState* fusedActMul = nullptr) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    const int mode = qmatmulMxfp8PrefillMode();
    if (mode == 0) return false;
    const int device = context->getDeviceID();
    const DataType actType = act->dataType();
    const DataType outType = result->dataType();
    const long long minM = (mode == 1 || actType == DataType::FLOAT32) ? 16 : 512;
    if (M < 16) return false;
    if (MmulHelper::ltMatmulMxfp8KnownUnsupported(device, outType)) return false;
    if (fusedActMul != nullptr) {
        if (actType != DataType::BFLOAT16 && actType != DataType::HALF) return false;
        if ((reinterpret_cast<uintptr_t>(fusedActMul->gate->specialBuffer()) & 15u) != 0u ||
            (reinterpret_cast<uintptr_t>(fusedActMul->up->specialBuffer()) & 15u) != 0u) {
            return false;
        }
    } else {
        if ((reinterpret_cast<uintptr_t>(act->specialBuffer()) & 15u) != 0u) return false;
        if (actType != DataType::BFLOAT16 && actType != DataType::HALF && actType != DataType::FLOAT32) return false;
    }

    // Check the persistent MXFP8 weight cache BEFORE enforcing the cold minM=512 gate:
    // once Chunk 1 (M>=512) has cached all Q4_K/Q6_K weights in MXFP8 format, tail chunks
    // (e.g. M=437) and warm-turn prefills (M=64..511) reuse the already-dequantized weights
    // with zero Q4_K/Q6_K->FP8-per-row re-dequant and zero outer-scale epilogue.
    GgmlFp8WeightKey wKey{};
    const bool wCacheable = buildGgmlFp8WeightKey(weights, device, N, K, quantType, /*format=*/1, wKey);
    uint8_t* cachedWPtr = wCacheable ? lookupCachedGgmlFp8Weight(wKey, *stream, capturing) : nullptr;
    const bool wAlreadyDequanted = (cachedWPtr != nullptr);
    if (!wAlreadyDequanted && M < minM) return false;

    auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
    const LongType paddedM = ((static_cast<LongType>(M) + 127) / 128) * 128;
    const LongType paddedN = ((static_cast<LongType>(N) + 127) / 128) * 128;
    const LongType kBlocks = static_cast<LongType>(K >> 5);  // K / 32 (K % 256 == 0 => kBlocks % 8 == 0)
    const LongType paddedKBlocks = ((kBlocks + 3) / 4) * 4;

    const size_t wFp8Bytes = align256(static_cast<size_t>(N) * static_cast<size_t>(K));
    const size_t wScaleBytes = align256(static_cast<size_t>(paddedN) * static_cast<size_t>(paddedKBlocks));
    const size_t xFp8Bytes = align256(static_cast<size_t>(M) * static_cast<size_t>(K));
    const size_t xScaleBytes = align256(static_cast<size_t>(paddedM) * static_cast<size_t>(paddedKBlocks));
    constexpr size_t kMinLtWsBytes = 8ULL * 1024ULL * 1024ULL;
    constexpr size_t kTargetLtWsBytes = 16ULL * 1024ULL * 1024ULL;

    const size_t slabWBytes = wAlreadyDequanted ? 0ULL : (wFp8Bytes + wScaleBytes);
    const size_t dataBytes = slabWBytes + xFp8Bytes + xScaleBytes;
    const size_t maxScratchBytes = qmatmulMaxScratchBytes(device);
    if (dataBytes + kMinLtWsBytes > maxScratchBytes) return false;

    const size_t desiredBytes = (dataBytes + kTargetLtWsBytes <= maxScratchBytes)
        ? (dataBytes + kTargetLtWsBytes) : maxScratchBytes;
    size_t availBytes = 0;
    void* scratchBuf = ensureQMatMulDequantScratch(device, dataBytes + kMinLtWsBytes, desiredBytes,
                                                   stream, capturing, &availBytes);
    if (scratchBuf == nullptr || availBytes < dataBytes + kMinLtWsBytes) return false;

    auto* base = static_cast<uint8_t*>(scratchBuf);
    // Place quantized activations (xFp8, xScale) at the front of the slab so consecutive
    // sibling projections (Q/K/V, gate/up) sharing the exact same X can reuse them with
    // zero extra VRAM even when N differs across projections.
    uint8_t* xFp8Ptr = base;
    uint8_t* xScalePtr = base + xFp8Bytes;
    void* ltWsPtr = base + dataBytes;
    const size_t rawWsBytes = (availBytes - dataBytes) & ~static_cast<size_t>(255ULL);
    const size_t ltWsBytes = rawWsBytes < kTargetLtWsBytes ? rawWsBytes : kTargetLtWsBytes;

    QMatMulSlabActTag actTag{};
    const bool actTrackable = (fusedActMul == nullptr) && !capturing &&
                              buildQMatMulSlabActTag(act, *stream, M, K, /*mode=*/1, actTag);
    const bool reuseQuantAct = actTrackable && matchQMatMulSlabActTag(scratchBuf, actTag);
    if (!reuseQuantAct) {
        invalidateQMatMulSlabActTag(scratchBuf);
    }

    cudaEvent_t wReadyEvent = nullptr;
    if (!wAlreadyDequanted && wCacheable && !capturing && M >= 512) {
        cachedWPtr = allocCachedGgmlFp8WeightSlot(wKey, wFp8Bytes + wScaleBytes, *stream, wReadyEvent);
    }
    uint8_t* wFp8Ptr = (cachedWPtr != nullptr) ? cachedWPtr : (base + xFp8Bytes + xScaleBytes);
    uint8_t* wScalePtr = (cachedWPtr != nullptr) ? (cachedWPtr + wFp8Bytes) : (base + xFp8Bytes + xScaleBytes + wFp8Bytes);

    if (!wAlreadyDequanted) {
        const LongType numBlocks = static_cast<LongType>(K >> 8);
        const LongType totalWTiles = (paddedN >> 7) * numBlocks;
        // Launch 1 CTA per 128x256 tile directly (up to 65535) so large Gemma-4/EXAONE matrices
        // (e.g. 3528 tiles) load-balance smoothly across SMs without 2-vs-3 persistent-loop tail
        // imbalance and skip the second loop-wrap __syncthreads().
        constexpr unsigned int maxWBlocks = 65535u;
        const unsigned int wBlocks = totalWTiles < maxWBlocks
            ? static_cast<unsigned int>(totalWTiles > 0 ? totalWTiles : 1)
            : maxWBlocks;
        if (quantType == GGML_QUANT_Q4_K) {
            ggmlQ4KDequantToMxfp8Kernel<<<wBlocks, 256, 0, *stream>>>(
                wDev, wFp8Ptr, wScalePtr, static_cast<LongType>(N), paddedN,
                static_cast<LongType>(K), numBlocks, paddedKBlocks);
        } else {
            ggmlQ6KDequantToMxfp8Kernel<<<wBlocks, 256, 0, *stream>>>(
                wDev, wFp8Ptr, wScalePtr, static_cast<LongType>(N), paddedN,
                static_cast<LongType>(K), numBlocks, paddedKBlocks);
        }
        if (wReadyEvent != nullptr) {
            cudaEventRecord(wReadyEvent, *stream);
        }
    }

    if (!reuseQuantAct) {
        const LongType numRowTiles = paddedM >> 7;
        const LongType numKTiles = paddedKBlocks >> 2;
        const unsigned int gx = numKTiles > 65535LL ? 65535u : static_cast<unsigned int>(numKTiles > 0 ? numKTiles : 1);
        const unsigned int gy = numRowTiles > 65535LL ? 65535u : static_cast<unsigned int>(numRowTiles > 0 ? numRowTiles : 1);
        const dim3 actGrid(gx, gy, 1u);
        if (fusedActMul != nullptr) {
            const bool isGeluTanh = (fusedActMul->kind == GgmlPendingActMulKind::GELU_TANH_AND_MUL);
            if (actType == DataType::BFLOAT16) {
                const auto* gPtr = static_cast<const bfloat16*>(fusedActMul->gate->specialBuffer());
                const auto* uPtr = static_cast<const bfloat16*>(fusedActMul->up->specialBuffer());
                if (isGeluTanh) {
                    ggmlActMulQuantizeToMxfp8Kernel<bfloat16, true><<<actGrid, 256, 0, *stream>>>(
                        gPtr, uPtr, xFp8Ptr, xScalePtr,
                        static_cast<LongType>(M), paddedM, static_cast<LongType>(K), kBlocks, paddedKBlocks);
                } else {
                    ggmlActMulQuantizeToMxfp8Kernel<bfloat16, false><<<actGrid, 256, 0, *stream>>>(
                        gPtr, uPtr, xFp8Ptr, xScalePtr,
                        static_cast<LongType>(M), paddedM, static_cast<LongType>(K), kBlocks, paddedKBlocks);
                }
            } else {
                const auto* gPtr = static_cast<const float16*>(fusedActMul->gate->specialBuffer());
                const auto* uPtr = static_cast<const float16*>(fusedActMul->up->specialBuffer());
                if (isGeluTanh) {
                    ggmlActMulQuantizeToMxfp8Kernel<float16, true><<<actGrid, 256, 0, *stream>>>(
                        gPtr, uPtr, xFp8Ptr, xScalePtr,
                        static_cast<LongType>(M), paddedM, static_cast<LongType>(K), kBlocks, paddedKBlocks);
                } else {
                    ggmlActMulQuantizeToMxfp8Kernel<float16, false><<<actGrid, 256, 0, *stream>>>(
                        gPtr, uPtr, xFp8Ptr, xScalePtr,
                        static_cast<LongType>(M), paddedM, static_cast<LongType>(K), kBlocks, paddedKBlocks);
                }
            }
        } else if (actType == DataType::BFLOAT16) {
            ggmlQuantizeActToMxfp8Kernel<bfloat16><<<actGrid, 256, 0, *stream>>>(
                static_cast<const bfloat16*>(act->specialBuffer()), xFp8Ptr, xScalePtr,
                static_cast<LongType>(M), paddedM, static_cast<LongType>(K), kBlocks, paddedKBlocks);
        } else if (actType == DataType::FLOAT32) {
            ggmlQuantizeActToMxfp8Kernel<float><<<actGrid, 256, 0, *stream>>>(
                static_cast<const float*>(act->specialBuffer()), xFp8Ptr, xScalePtr,
                static_cast<LongType>(M), paddedM, static_cast<LongType>(K), kBlocks, paddedKBlocks);
        } else {
            ggmlQuantizeActToMxfp8Kernel<float16><<<actGrid, 256, 0, *stream>>>(
                static_cast<const float16*>(act->specialBuffer()), xFp8Ptr, xScalePtr,
                static_cast<LongType>(M), paddedM, static_cast<LongType>(K), kBlocks, paddedKBlocks);
        }
    }

    const bool ok = MmulHelper::ltMatmulMxfp8(
        context, xFp8Ptr, wFp8Ptr, result->specialBuffer(), xScalePtr, wScalePtr,
        static_cast<LongType>(M), static_cast<LongType>(N), static_cast<LongType>(K),
        outType, ltWsPtr, ltWsBytes);
    if (ok && actTrackable) {
        recordQMatMulSlabActTag(scratchBuf, actTag);
    } else {
        invalidateQMatMulSlabActTag(scratchBuf);
    }
    return ok;
#else
    (void)context; (void)act; (void)weights; (void)wDev; (void)result; (void)M; (void)N; (void)K;
    (void)quantType; (void)stream; (void)capturing;
    return false;
#endif
}

// sm_89+ (Ada/Hopper/Blackwell, incl. DGX Spark GB10 sm_121) FP8 W8A8 prefill path:
// Tier 0 (sm_100+ Blackwell): 1-pass MXFP8 (E4M3FN + VEC32_UE8M0) directly into result with zero epilogue.
// Tier 1 (sm_100 datacenter): per-row FP8 OUTER_VEC_32F directly into result.
// Tier 2 (universal sm_89+): ltMatmulFp8RawFp32 + coalesced outer-scale epilogue (zero-strip
// in-place when outType == FLOAT32).
static bool tryLaunchQMatMulFp8Blackwell(LaunchContext* context, NDArray* act, NDArray* weights, const uint8_t* wDev,
                                         NDArray* result, long long M, long long N, long long K,
                                         int quantType, cudaStream_t* stream, bool capturing,
                                         const GgmlPendingActMulState* fusedActMul = nullptr) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11080
    if (!qmatmulFp8PrefillEnabled()) return false;
    if (!sd::Environment::getInstance().cublasTf32Enabled()) return false;
    if (quantType != GGML_QUANT_Q4_K && quantType != GGML_QUANT_Q6_K) return false;
    if (M < kQMatMulFp16TensorCoreMinM || N <= 0 || K <= 0) return false;
    if (M > INT_MAX || N > INT_MAX || K > INT_MAX) return false;
    if ((K & 255) != 0 || (N & 15) != 0) return false;
    if (CublasHelper::inDeterministicWindow() || zluda::isZludaRuntimeAvailable()) return false;

    const int device = context->getDeviceID();
    if (!qmatmulDeviceSupportsFp8(device)) return false;

    const DataType actType = act->dataType();
    const DataType outType = result->dataType();
    // Tier 0 (sm_100+ Blackwell MXFP8) also accelerates FLOAT32 activations produced by legacy
    // staged HALF->FLOAT32 GGUF models; Tier 1/2 (sm_89 Ada per-row FP8) remains HALF/BFLOAT16
    // only so explicit FLOAT32 activations preserve the FP16-TC / exact-FP32 contract on sm_89.
    if ((actType != DataType::BFLOAT16 && actType != DataType::HALF && actType != DataType::FLOAT32) ||
        (outType != DataType::BFLOAT16 && outType != DataType::HALF && outType != DataType::FLOAT32)) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(result->specialBuffer()) & 15u) != 0u) return false;

    // Tier 0 (sm_100+ Blackwell, incl. sm_120 RTX 5090 & sm_121 DGX Spark GB10):
    // 1-pass Q4_K/Q6_K -> MXFP8 (E4M3FN + VEC32_UE8M0) directly into result with zero epilogue.
    if (tryLaunchQMatMulMxfp8Blackwell(context, act, weights, wDev, result, M, N, K, quantType, stream, capturing,
                                       fusedActMul)) {
        return true;
    }
    if (fusedActMul != nullptr) {
        return false;
    }
    if (actType == DataType::FLOAT32) {
        return false;
    }

    auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
    const size_t wFp8Bytes = align256(static_cast<size_t>(N) * static_cast<size_t>(K));
    const size_t wScaleBytes = align256(static_cast<size_t>(N) * sizeof(float));
    const size_t xFp8Bytes = align256(static_cast<size_t>(M) * static_cast<size_t>(K));
    const size_t xScaleBytes = align256(static_cast<size_t>(M) * sizeof(float));
    constexpr size_t kMinLtWsBytes = 8ULL * 1024ULL * 1024ULL;
    constexpr size_t kTargetLtWsBytes = 16ULL * 1024ULL * 1024ULL;

    GgmlFp8WeightKey wKey{};
    const bool wCacheable = buildGgmlFp8WeightKey(weights, device, N, K, quantType, /*format=*/2, wKey);
    uint8_t* cachedWPtr = wCacheable ? lookupCachedGgmlFp8Weight(wKey, *stream, capturing) : nullptr;
    const bool wAlreadyDequanted = (cachedWPtr != nullptr);

    const size_t slabWBytes = wAlreadyDequanted ? 0ULL : (wFp8Bytes + wScaleBytes);
    const size_t dataBytes = slabWBytes + xFp8Bytes + xScaleBytes;
    const size_t maxScratchBytes = qmatmulMaxScratchBytes(device);
    if (dataBytes + kMinLtWsBytes > maxScratchBytes) return false;

    // Reserve enough slab space on warmup so Tier-2 FP32 strip buffers fit in a single strip
    // during CUDA graph capture whenever the device scratch cap allows.
    const size_t fullFp32StripBytes = (outType == DataType::FLOAT32)
        ? 0ULL
        : align256(static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float));
    const size_t idealBytes = dataBytes + kTargetLtWsBytes + fullFp32StripBytes;
    const size_t desiredBytes = idealBytes <= maxScratchBytes ? idealBytes : maxScratchBytes;
    size_t availBytes = 0;
    void* scratchBuf = ensureQMatMulDequantScratch(device, dataBytes + kMinLtWsBytes, desiredBytes,
                                                   stream, capturing, &availBytes);
    if (scratchBuf == nullptr || availBytes < dataBytes + kMinLtWsBytes) return false;

    auto* base = static_cast<uint8_t*>(scratchBuf);
    // Place quantized activations (xFp8, xRowScale) at the front of the slab for sibling reuse.
    uint8_t* xFp8Ptr = base;
    float* xRowScalePtr = reinterpret_cast<float*>(base + xFp8Bytes);
    void* ltWsPtr = base + dataBytes;
    const size_t rawWsBytes = (availBytes - dataBytes) & ~static_cast<size_t>(255ULL);
    const size_t ltWsBytes = rawWsBytes < kTargetLtWsBytes ? rawWsBytes : kTargetLtWsBytes;

    QMatMulSlabActTag actTag{};
    const bool actTrackable = !capturing && buildQMatMulSlabActTag(act, *stream, M, K, /*mode=*/2, actTag);
    const bool reuseQuantAct = actTrackable && matchQMatMulSlabActTag(scratchBuf, actTag);
    if (!reuseQuantAct) {
        invalidateQMatMulSlabActTag(scratchBuf);
    }

    cudaEvent_t wReadyEvent = nullptr;
    if (!wAlreadyDequanted && wCacheable && !capturing && M >= 512) {
        cachedWPtr = allocCachedGgmlFp8WeightSlot(wKey, wFp8Bytes + wScaleBytes, *stream, wReadyEvent);
    }
    uint8_t* wFp8Ptr = (cachedWPtr != nullptr) ? cachedWPtr : (base + xFp8Bytes + xScaleBytes);
    float* wRowScalePtr = reinterpret_cast<float*>(
        (cachedWPtr != nullptr) ? (cachedWPtr + wFp8Bytes) : (base + xFp8Bytes + xScaleBytes + wFp8Bytes));

    if (!wAlreadyDequanted) {
        const unsigned int wBlocks = N < 65535 ? static_cast<unsigned int>(N) : 65535u;
        const LongType numBlocks = static_cast<LongType>(K >> 8);
        if (quantType == GGML_QUANT_Q4_K) {
            ggmlQ4KDequantToFp8PerRowKernel<<<wBlocks, 256, 0, *stream>>>(
                wDev, wFp8Ptr, wRowScalePtr, static_cast<LongType>(N), static_cast<LongType>(K), numBlocks);
        } else {
            ggmlQ6KDequantToFp8PerRowKernel<<<wBlocks, 256, 0, *stream>>>(
                wDev, wFp8Ptr, wRowScalePtr, static_cast<LongType>(N), static_cast<LongType>(K), numBlocks);
        }
        if (wReadyEvent != nullptr) {
            cudaEventRecord(wReadyEvent, *stream);
        }
    }

    if (!reuseQuantAct) {
        if (actType == DataType::BFLOAT16) {
            launchQuantizeActToFp8PerRow<bfloat16>(act->specialBuffer(), xFp8Ptr, xRowScalePtr,
                                                   static_cast<LongType>(M), static_cast<LongType>(K), *stream);
        } else if (actType == DataType::HALF) {
            launchQuantizeActToFp8PerRow<float16>(act->specialBuffer(), xFp8Ptr, xRowScalePtr,
                                                  static_cast<LongType>(M), static_cast<LongType>(K), *stream);
        } else {
            launchQuantizeActToFp8PerRow<float>(act->specialBuffer(), xFp8Ptr, xRowScalePtr,
                                                static_cast<LongType>(M), static_cast<LongType>(K), *stream);
        }
        if (actTrackable) {
            recordQMatMulSlabActTag(scratchBuf, actTag);
        }
    }

    // Tier 1 (sm_100 datacenter Blackwell): zero-epilogue OUTER_VEC_32F directly into result.
    if (qmatmulDeviceSmMajor(device) >= 10 &&
        MmulHelper::ltMatmulFp8OuterVec(
            context, xFp8Ptr, wFp8Ptr, result->specialBuffer(), xRowScalePtr, wRowScalePtr,
            static_cast<LongType>(M), static_cast<LongType>(N), static_cast<LongType>(K),
            outType, ltWsPtr, ltWsBytes)) {
        return true;
    }

    // Tier 2 (Universal sm_89+, incl. sm_121 DGX Spark GB10 / sm_120 RTX 5090):
    // standard FP8xFP8 -> FP32 cuBLASLt GEMM (fastAccum=1 preferred) + coalesced outer-scale epilogue.
    const unsigned int maxEpiBlocks = static_cast<unsigned int>(qmatmulDeviceSmCount(device)) * 8u;

    // Fast path for FLOAT32 output (e.g. Gemma-4 ffn_gate / ple_gate): write directly to result
    // and scale in-place with zero strip buffer overhead.
    if (outType == DataType::FLOAT32) {
        auto* outFp32 = static_cast<float*>(result->specialBuffer());
        if (!MmulHelper::ltMatmulFp8RawFp32(
                context, xFp8Ptr, wFp8Ptr, outFp32,
                static_cast<LongType>(M), static_cast<LongType>(N), static_cast<LongType>(K),
                ltWsPtr, ltWsBytes)) {
            return false;
        }
        launchGgmlApplyOuterScale<float>(
            outFp32, xRowScalePtr, wRowScalePtr, outFp32,
            static_cast<LongType>(N), 0, static_cast<LongType>(M), static_cast<LongType>(N),
            maxEpiBlocks, *stream);
        return true;
    }

    // HALF / BFLOAT16 output: carve FP32 strip buffer from scratch slab beyond dataBytes + wsForTier2.
    const size_t minStripBytes = static_cast<size_t>(M) * 16ULL * sizeof(float);
    size_t wsForTier2 = ltWsBytes;
    if (availBytes < dataBytes + wsForTier2 + minStripBytes) {
        wsForTier2 = kMinLtWsBytes;
    }
    if (availBytes < dataBytes + wsForTier2 + minStripBytes) return false;

    const size_t fp32RegionBytes = (availBytes - dataBytes - wsForTier2) & ~static_cast<size_t>(255ULL);
    const size_t bytesPerCol = static_cast<size_t>(M) * sizeof(float);
    LongType maxStripCols = static_cast<LongType>(fp32RegionBytes / bytesPerCol);
    maxStripCols = (maxStripCols / 16) * 16;
    if (maxStripCols < 16) return false;
    if (maxStripCols > N) maxStripCols = static_cast<LongType>(N);

    auto* fp32StripPtr = reinterpret_cast<float*>(base + dataBytes + wsForTier2);
    for (LongType colStart = 0; colStart < N; colStart += maxStripCols) {
        const LongType stripCols = (N - colStart) < maxStripCols ? static_cast<LongType>(N - colStart) : maxStripCols;
        const uint8_t* wStripPtr = wFp8Ptr + static_cast<size_t>(colStart) * static_cast<size_t>(K);
        if (!MmulHelper::ltMatmulFp8RawFp32(
                context, xFp8Ptr, wStripPtr, fp32StripPtr,
                static_cast<LongType>(M), stripCols, static_cast<LongType>(K),
                ltWsPtr, wsForTier2)) {
            if (colStart == 0) return false;
            THROW_EXCEPTION("ggml_qmatmul FP8 Tier-2 cuBLASLt failed mid-strip");
        }
        if (outType == DataType::HALF) {
            launchGgmlApplyOuterScale<float16>(
                fp32StripPtr, xRowScalePtr, wRowScalePtr, static_cast<float16*>(result->specialBuffer()),
                static_cast<LongType>(N), colStart, static_cast<LongType>(M), stripCols,
                maxEpiBlocks, *stream);
        } else {
            launchGgmlApplyOuterScale<bfloat16>(
                fp32StripPtr, xRowScalePtr, wRowScalePtr, static_cast<bfloat16*>(result->specialBuffer()),
                static_cast<LongType>(N), colStart, static_cast<LongType>(M), stripCols,
                maxEpiBlocks, *stream);
        }
    }
    return true;
#else
    (void)context; (void)act; (void)weights; (void)wDev; (void)result; (void)M; (void)N; (void)K;
    (void)quantType; (void)stream; (void)capturing;
    return false;
#endif
}

// ─── template dispatch launcher ──────────────────────────────────────────────
// ActT: activation storage, OutT: output storage (both dispatched over SD_FLOAT_TYPES). dims: x = the device's grid-y
// limit (cudaDevAttrMaxGridDimY, which caps the row stride), y = BLOCK and z = SHARED of the "ggml_qmatmul" key.
template <typename ActT, typename OutT, bool ExactSerialOrder>
static void launchQMatMulOrder(NDArray* activations, const uint8_t* wBytes, NDArray* output,
                               long long M, long long N, long long K,
                               int quantType, const dim3& dims, cudaStream_t stream) {
    if (M == 0 || N == 0) return;  // no output element: nothing to launch
    // The M activation rows ride gridDim.y, whose limit is far below a legal M: grid.y = min(M, that limit), and every
    // kernel strides over m by gridDim.y. M is never clamped or rejected.
    const unsigned int rowBlocks =
        static_cast<unsigned int>(M < static_cast<long long>(dims.x) ? M : static_cast<long long>(dims.x));
    const ActT* act = reinterpret_cast<const ActT*>(activations->specialBuffer());
    OutT* out = reinterpret_cast<OutT*>(output->specialBuffer());
    const auto tiledRowBlocks = [&](int bm) -> unsigned int {
        const long long tiles = (M + bm - 1) / bm;
        const long long clamped = tiles < static_cast<long long>(dims.x) ? tiles : static_cast<long long>(dims.x);
        return static_cast<unsigned int>(clamped > 0 ? clamped : 1);
    };
    const int warpGridX = static_cast<int>((N + WARPS_PER_BLOCK_QMM - 1) / WARPS_PER_BLOCK_QMM);
    const dim3 warpBlock(32 * WARPS_PER_BLOCK_QMM);

    // Helper macro to dispatch BM = 1, 2, 3, 4, 5, 8 so M=5 (MTP K=4) and M=6..8
    // stream packed weights from VRAM ONCE instead of twice.
#define LAUNCH_QMM_BM(KERNEL, NBLOCKS)                                                             \
    do {                                                                                           \
        if (M == 1) {                                                                              \
            dim3 grid(warpGridX, tiledRowBlocks(1));                                               \
            KERNEL<ActT, OutT, 1><<<grid, warpBlock, 0, stream>>>(                                 \
                act, wBytes, out, M, N, K, (NBLOCKS));                                             \
        } else if (M == 2) {                                                                       \
            dim3 grid(warpGridX, tiledRowBlocks(2));                                               \
            KERNEL<ActT, OutT, 2><<<grid, warpBlock, 0, stream>>>(                                 \
                act, wBytes, out, M, N, K, (NBLOCKS));                                             \
        } else if (M == 3) {                                                                       \
            dim3 grid(warpGridX, tiledRowBlocks(3));                                               \
            KERNEL<ActT, OutT, 3><<<grid, warpBlock, 0, stream>>>(                                 \
                act, wBytes, out, M, N, K, (NBLOCKS));                                             \
        } else if (M == 4) {                                                                       \
            dim3 grid(warpGridX, tiledRowBlocks(4));                                               \
            KERNEL<ActT, OutT, 4><<<grid, warpBlock, 0, stream>>>(                                 \
                act, wBytes, out, M, N, K, (NBLOCKS));                                             \
        } else if (M == 5) {                                                                       \
            dim3 grid(warpGridX, tiledRowBlocks(5));                                               \
            KERNEL<ActT, OutT, 5><<<grid, warpBlock, 0, stream>>>(                                 \
                act, wBytes, out, M, N, K, (NBLOCKS));                                             \
        } else {                                                                                   \
            dim3 grid(warpGridX, tiledRowBlocks(8));                                               \
            KERNEL<ActT, OutT, 8><<<grid, warpBlock, 0, stream>>>(                                 \
                act, wBytes, out, M, N, K, (NBLOCKS));                                             \
        }                                                                                          \
    } while (0)

    // Round 156A: Multi-row K-split dispatch for M=1..8 on narrow N (<= 2048), giving
    // 4x more thread blocks across wide GPUs (e.g. GB10 48 SMs on Qwen4 HC down_inject N=260).
#define LAUNCH_QMM_SPLITK_BM(KERNEL, NBLOCKS)                                                      \
    do {                                                                                           \
        if (M == 1) {                                                                              \
            dim3 grid(static_cast<unsigned int>(N), 1);                                            \
            KERNEL<ActT, OutT, 1><<<grid, warpBlock, 0, stream>>>(                                 \
                act, wBytes, out, M, N, K, (NBLOCKS));                                             \
        } else if (M == 2) {                                                                       \
            dim3 grid(static_cast<unsigned int>(N), tiledRowBlocks(2));                            \
            KERNEL<ActT, OutT, 2><<<grid, warpBlock, 0, stream>>>(                                 \
                act, wBytes, out, M, N, K, (NBLOCKS));                                             \
        } else if (M == 3) {                                                                       \
            dim3 grid(static_cast<unsigned int>(N), tiledRowBlocks(3));                            \
            KERNEL<ActT, OutT, 3><<<grid, warpBlock, 0, stream>>>(                                 \
                act, wBytes, out, M, N, K, (NBLOCKS));                                             \
        } else if (M == 4) {                                                                       \
            dim3 grid(static_cast<unsigned int>(N), tiledRowBlocks(4));                            \
            KERNEL<ActT, OutT, 4><<<grid, warpBlock, 0, stream>>>(                                 \
                act, wBytes, out, M, N, K, (NBLOCKS));                                             \
        } else if (M == 5) {                                                                       \
            dim3 grid(static_cast<unsigned int>(N), tiledRowBlocks(5));                            \
            KERNEL<ActT, OutT, 5><<<grid, warpBlock, 0, stream>>>(                                 \
                act, wBytes, out, M, N, K, (NBLOCKS));                                             \
        } else {                                                                                   \
            dim3 grid(static_cast<unsigned int>(N), tiledRowBlocks(8));                            \
            KERNEL<ActT, OutT, 8><<<grid, warpBlock, 0, stream>>>(                                 \
                act, wBytes, out, M, N, K, (NBLOCKS));                                             \
        }                                                                                          \
    } while (0)

    if (quantType == GGML_QUANT_Q4_0) {  // Q4_0
        const long long numBlocks = K / 32;
        if constexpr (ExactSerialOrder) {
            dim3 grid(warpGridX, rowBlocks);
            ggmlQMatMulWarpKernel<ActT, OutT, true><<<grid, warpBlock, 0, stream>>>(
                act, wBytes, out, M, N, K, numBlocks, quantType, 18);
        } else {
            LAUNCH_QMM_BM(ggmlQMatMulQ4_0WarpKernel, numBlocks);
        }
    } else if (quantType == GGML_QUANT_Q8_0) {  // Q8_0
        const long long numBlocks = K / 32;
        if constexpr (ExactSerialOrder) {
            dim3 grid(warpGridX, rowBlocks);
            ggmlQMatMulQ8_0Kernel<ActT, OutT, true><<<grid, warpBlock, 0, stream>>>(
                act, wBytes, out, M, N, K, numBlocks);
        } else if (M <= 8 && N <= 2048 && numBlocks >= 32) {
            LAUNCH_QMM_SPLITK_BM(ggmlQMatMulQ8_0SplitKKernel, numBlocks);
        } else {
            LAUNCH_QMM_BM(ggmlQMatMulQ8_0WarpKernel, numBlocks);
        }
    } else if (quantType == GGML_QUANT_Q4_K) {  // Q4_K
        const long long numBlocks = K / 256;
        if constexpr (ExactSerialOrder) {
            dim3 grid((int)N, rowBlocks);
            dim3 block(dims.y);
            ggmlQMatMulQ4KKernel<ActT, OutT, true><<<grid, block, dims.z, stream>>>(
                act, wBytes, out, M, N, K, numBlocks);
        } else if (M <= 8 && N <= 2048 && numBlocks >= 8) {
            LAUNCH_QMM_SPLITK_BM(ggmlQMatMulQ4KSplitKKernel, numBlocks);
        } else {
            LAUNCH_QMM_BM(ggmlQMatMulQ4KWarpKernel, numBlocks);
        }
    } else if (quantType == GGML_QUANT_Q5_K) {  // Q5_K
        const long long numBlocks = K / 256;
        if constexpr (ExactSerialOrder) {
            dim3 grid((int)N, rowBlocks);
            dim3 block(dims.y);
            ggmlQMatMulBlockKernel<ActT, OutT, true><<<grid, block, dims.z, stream>>>(
                act, wBytes, out, M, N, K, numBlocks, quantType, 176, 256);
        } else if (M <= 8 && N <= 2048 && numBlocks >= 8) {
            LAUNCH_QMM_SPLITK_BM(ggmlQMatMulQ5KSplitKKernel, numBlocks);
        } else {
            LAUNCH_QMM_BM(ggmlQMatMulQ5KWarpKernel, numBlocks);
        }
    } else if (quantType == GGML_QUANT_Q6_K) {  // Q6_K
        const long long numBlocks = K / 256;
        if constexpr (ExactSerialOrder) {
            dim3 grid((int)N, rowBlocks);
            dim3 block(dims.y);
            ggmlQMatMulQ6KKernel<ActT, OutT, true><<<grid, block, dims.z, stream>>>(
                act, wBytes, out, M, N, K, numBlocks);
        } else if (M == 1 && N <= 2048 && numBlocks >= 8) {
            dim3 grid(static_cast<unsigned int>(N), 1);
            ggmlQMatMulQ6KSplitKKernel<ActT, OutT><<<grid, warpBlock, 0, stream>>>(
                act, wBytes, out, N, K, numBlocks);
        } else {
            LAUNCH_QMM_BM(ggmlQMatMulQ6KWarpKernel, numBlocks);
        }
    } else if (quantType == GGML_QUANT_Q3_K) {  // Q3_K
        const long long numBlocks = K / 256;
        if constexpr (ExactSerialOrder) {
            dim3 grid((int)N, rowBlocks);
            dim3 block(dims.y);
            ggmlQMatMulBlockKernel<ActT, OutT, true><<<grid, block, dims.z, stream>>>(
                act, wBytes, out, M, N, K, numBlocks, quantType, 110, 256);
        } else if (M == 1 && N <= 2048 && numBlocks >= 8) {
            dim3 grid(static_cast<unsigned int>(N), 1);
            ggmlQMatMulQ3KSplitKKernel<ActT, OutT><<<grid, warpBlock, 0, stream>>>(
                act, wBytes, out, N, K, numBlocks);
        } else {
            LAUNCH_QMM_BM(ggmlQMatMulQ3KWarpKernel, numBlocks);
        }
    } else if (quantType == GGML_QUANT_Q2_K) {  // Q2_K
        const long long numBlocks = K / 256;
        if constexpr (ExactSerialOrder) {
            dim3 grid((int)N, rowBlocks);
            dim3 block(dims.y);
            ggmlQMatMulBlockKernel<ActT, OutT, true><<<grid, block, dims.z, stream>>>(
                act, wBytes, out, M, N, K, numBlocks, quantType, 84, 256);
        } else if (M == 1 && N <= 2048 && numBlocks >= 8) {
            dim3 grid(static_cast<unsigned int>(N), 1);
            ggmlQMatMulQ2KSplitKKernel<ActT, OutT><<<grid, warpBlock, 0, stream>>>(
                act, wBytes, out, N, K, numBlocks);
        } else {
            LAUNCH_QMM_BM(ggmlQMatMulQ2KWarpKernel, numBlocks);
        }
    } else if (quantType == GGML_QUANT_Q8_K) {  // Q8_K
        const long long numBlocks = K / 256;
        if constexpr (ExactSerialOrder) {
            dim3 grid((int)N, rowBlocks);
            dim3 block(dims.y);
            ggmlQMatMulBlockKernel<ActT, OutT, true><<<grid, block, dims.z, stream>>>(
                act, wBytes, out, M, N, K, numBlocks, quantType, 292, 256);
        } else {
            LAUNCH_QMM_BM(ggmlQMatMulQ8KWarpKernel, numBlocks);
        }
    } else if (quantType == GGML_QUANT_IQ4_XS) {  // IQ4_XS
        const long long numBlocks = K / 256;
        if constexpr (ExactSerialOrder) {
            dim3 grid((int)N, rowBlocks);
            dim3 block(dims.y);
            ggmlQMatMulBlockKernel<ActT, OutT, true><<<grid, block, dims.z, stream>>>(
                act, wBytes, out, M, N, K, numBlocks, quantType, 136, 256);
        } else if (M == 1 && N <= 2048 && numBlocks >= 8) {
            dim3 grid(static_cast<unsigned int>(N), 1);
            ggmlQMatMulIQ4XSSplitKKernel<ActT, OutT><<<grid, warpBlock, 0, stream>>>(
                act, wBytes, out, N, K, numBlocks);
        } else {
            LAUNCH_QMM_BM(ggmlQMatMulIQ4XSWarpKernel, numBlocks);
        }
#undef LAUNCH_QMM_BM
#undef LAUNCH_QMM_SPLITK_BM
    } else {
        // Every other GGML block format, through the generic kernel of its block length. The entry point has already
        // REQUIREd a format the geometry table names (ggmlQMatMulBytesPerBlock), so both counts are positive here.
        const int bytesPerBlock = ggmlQMatMulBytesPerBlock(quantType);
        const int elementsPerBlock = ggmlQMatMulElemsPerBlock(quantType);
        const long long numBlocks = K / elementsPerBlock;
        if (elementsPerBlock == 32) {
            if constexpr (ExactSerialOrder) {
                dim3 grid(warpGridX, rowBlocks);
                ggmlQMatMulWarpKernel<ActT, OutT, true><<<grid, warpBlock, 0, stream>>>(
                    act, wBytes, out, M, N, K, numBlocks, quantType, bytesPerBlock);
            } else if (M == 1) {
                dim3 grid(warpGridX, tiledRowBlocks(1));
                ggmlQMatMulWarpTiledKernel<ActT, OutT, 1><<<grid, warpBlock, 0, stream>>>(
                    act, wBytes, out, M, N, K, numBlocks, quantType, bytesPerBlock);
            } else if (M == 2) {
                dim3 grid(warpGridX, tiledRowBlocks(2));
                ggmlQMatMulWarpTiledKernel<ActT, OutT, 2><<<grid, warpBlock, 0, stream>>>(
                    act, wBytes, out, M, N, K, numBlocks, quantType, bytesPerBlock);
            } else {
                dim3 grid(warpGridX, tiledRowBlocks(4));
                ggmlQMatMulWarpTiledKernel<ActT, OutT, 4><<<grid, warpBlock, 0, stream>>>(
                    act, wBytes, out, M, N, K, numBlocks, quantType, bytesPerBlock);
            }
        } else {
            dim3 grid((int)N, rowBlocks);
            dim3 block(dims.y);
            ggmlQMatMulBlockKernel<ActT, OutT, ExactSerialOrder><<<grid, block, dims.z, stream>>>(
                act, wBytes, out, M, N, K, numBlocks, quantType, bytesPerBlock, elementsPerBlock);
        }
    }
}

template <typename ActT, typename OutT>
static void launchQMatMul(NDArray* activations, const uint8_t* wBytes, NDArray* output,
                          long long M, long long N, long long K,
                          int quantType, const dim3& dims, cudaStream_t stream, bool exactSerialOrder) {
    if (exactSerialOrder) {
        launchQMatMulOrder<ActT, OutT, true>(activations, wBytes, output, M, N, K, quantType, dims, stream);
    } else {
        launchQMatMulOrder<ActT, OutT, false>(activations, wBytes, output, M, N, K, quantType, dims, stream);
    }
}

// An operand's logical C-order stream as one dense buffer: the array itself when its layout is dense in C order
// (VendorTensorLayout::isDenseC; a size-1 axis may carry any stride), otherwise a fresh C-order copy (NDArray::dup('c')
// assigns at the same logical coordinates, on the array's stream). The caller retires a copy with
// MmulHelper::deleteTemporary.
static NDArray* qmatmulDenseOperand(NDArray* arr) {
    return kernelspec::VendorTensorLayout::fromShapeInfo(arr->shapeInfo()).isDenseC() ? arr : arr->dup('c');
}

// Where the products are written: the output itself when it is dense in C order, otherwise a fresh dense C-order array
// of its shape and dtype that the caller assigns into the output (NDArray::assign honours the output's strides).
static NDArray* qmatmulDenseTarget(NDArray* output) {
    if (kernelspec::VendorTensorLayout::fromShapeInfo(output->shapeInfo()).isDenseC()) return output;
    std::vector<LongType> shape(output->shapeOf(), output->shapeOf() + output->rankOf());
    return new NDArray('c', shape, output->dataType(), output->getContext());
}

// ─── Unified 16-col INT8 Tensor Core MMA MMVQ (sm_80+, all 23 GGML/IQ/TQ formats) ──
// Ported from Basalt PR #5289 (unified 16-col INT8 MMA MMVQ), PR #5281 (sm_89 5120-wide
// IQ1_S/IQ2_XXS register-spill launch bounds), and PR #3658 (bit-exact __fdiv_rn Q8_1 scale).
//
// Orientation: Weights W = A (16 output rows x 32 K), Activations X = B (32 K x 8 batch cols).
// - MT = 2 weight tiles/warp (32 rows/warp x 4 warps = 128 output rows/CTA), or MT = 1 (64 rows/CTA)
//   on sm_89 for K >= 5120 IQ1_S/IQ2_XXS to hold 2 blocks/SM with zero register spills.
// - NT = 1 for 2 <= M <= 8, NT = 2 for 9 <= M <= 16 (16 activation columns).
// - Weight row n0=groupId and n1=groupId+8 match D fragment ownership directly (zero scale shuffles).
// - Bank-conflict-free split SMEM (actHi0/actHi1 [4][16][4]) for 128-element K super-tiles.
// - Mode ND4J_GGML_QMATMUL_INT8_MMVQ:
//   unset/auto (-1): 15-bit residual INT8 MMA for formats without dedicated LDG.128 SMEM-staged
//     multi-row Warp/SplitK kernels (IQ1/IQ2/IQ3/IQ4_NL/TQ/Q4_1/Q5_0/Q5_1/Q8_1), while keeping
//     Q8_0/Q4_K/Q5_K/Q6_K/Q4_0/IQ4_XS/Q3_K/Q2_K/Q8_K on their dedicated Warp/SplitK/cuBLAS paths
//     (measured 4.40x faster on Q8_0 MTP-4 verify on Spark GB10: 77.5 ms -> 17.6 ms, +44.7% tok/s).
//   1: force 15-bit residual exact INT8 MMA on all formats 0..22.
//   2/fast: force 1-pass 8-bit activation MMA on all formats 0..22.
//   0: disable.

static int qmmInt8MmaMmvqMode() {
    static const int mode = []() {
        const char* v = std::getenv("ND4J_GGML_QMATMUL_INT8_MMVQ");
        if (v == nullptr || v[0] == '\0') return -1;
        if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') {
            if (v[0] == 'f' || v[0] == 'F') {
                // "fast" -> mode 2, "false" -> mode 0
                if (v[1] == 'a' && v[2] == 's') return 2;
            }
            return 0;
        }
        if (v[0] == '2') return 2;
        return 1;
    }();
    return mode;
}

static bool qmmHasDedicatedMultiRowWarpKernel(int quantType) {
    switch (quantType) {
        case GGML_QUANT_Q4_0:
        case GGML_QUANT_Q8_0:
        case GGML_QUANT_Q2_K:
        case GGML_QUANT_Q3_K:
        case GGML_QUANT_Q4_K:
        case GGML_QUANT_Q5_K:
        case GGML_QUANT_Q6_K:
        case GGML_QUANT_Q8_K:
        case GGML_QUANT_IQ4_XS:
            return true;
        default:
            return false;
    }
}

static void qmmDeviceSmVersion(int device, int& major, int& minor) {
    major = qmatmulDeviceSmMajor(device);
    minor = 0;
    if (device >= 0 && device < 16 && major > 0) {
        static int8_t cachedMinor[16] = {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1};
        int8_t m = cachedMinor[device];
        if (m < 0) {
            int val = 0;
            if (cudaDeviceGetAttribute(&val, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess || val < 0) {
                DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "qmmDeviceSmVersion");
                val = 0;
            }
            m = static_cast<int8_t>(val);
            cachedMinor[device] = m;
        }
        minor = static_cast<int>(m);
    }
}

SD_DEVICE SD_INLINE uint16_t qmmLoadU16Unaligned(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

SD_DEVICE SD_INLINE uint32_t qmmLoadU32Unaligned(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

SD_DEVICE SD_INLINE float qmmLoadHalfUnaligned(const uint8_t* p) {
    return __half2float(__ushort_as_half(qmmLoadU16Unaligned(p)));
}

SD_DEVICE SD_INLINE uint32_t qmmPack4s8(int a, int b, int c, int d) {
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(a))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(b))) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(c))) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(d))) << 24);
}

// Branchless SWAR negation of 4 unsigned bytes in [0, 127] according to 4-bit sign mask s4.
SD_DEVICE SD_INLINE uint32_t qmmApplySign4(uint32_t g4, uint32_t s4) {
    const uint32_t bits = (s4 & 1u) | ((s4 & 2u) << 7) | ((s4 & 4u) << 14) | ((s4 & 8u) << 21);
    const uint32_t mask = bits * 0xFFu;
    const uint32_t neg = (0x80808080u - g4) ^ 0x80808080u;
    return (g4 & ~mask) | (neg & mask);
}

// Branchless SWAR IQ1_S / IQ1_M fold: converts 4 signed bytes in {-1, 0, +1} -> 8*w + (delta ? -1 : +1) in [-9, +9].
SD_DEVICE SD_INLINE uint32_t qmmIq1Fold4(uint32_t w4, uint32_t delta) {
    if (delta == 0u) {
        return ((w4 << 3) & 0xF8F8F8F8u) | 0x01010101u;
    }
    return (((w4 & 0x01010101u) * 0xF8u) ^ 0xF8F8F8F8u) | (w4 & 0xF0F0F0F0u) | 0x07070707u;
}

SD_DEVICE SD_INLINE int8_t qmmClampS8(float v) {
    int q = __float2int_rn(v);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return static_cast<int8_t>(q);
}

SD_DEVICE SD_INLINE float qmmLoadActFloat(const void* actPtr, int dtypeCode, long long idx) {
    if (dtypeCode == 0) {
        return reinterpret_cast<const float*>(actPtr)[idx];
    }
    if (dtypeCode == 1) {
        return static_cast<float>(reinterpret_cast<const float16*>(actPtr)[idx]);
    }
    return static_cast<float>(reinterpret_cast<const bfloat16*>(actPtr)[idx]);
}

SD_DEVICE SD_INLINE void qmmStoreOutFloat(void* outPtr, int dtypeCode, long long idx, float val) {
    if (dtypeCode == 0) {
        reinterpret_cast<float*>(outPtr)[idx] = val;
    } else if (dtypeCode == 1) {
        reinterpret_cast<float16*>(outPtr)[idx] = static_cast<float16>(val);
    } else {
        reinterpret_cast<bfloat16*>(outPtr)[idx] = static_cast<bfloat16>(val);
    }
}

SD_DEVICE SD_INLINE void qmmMmaS8M16N8K32(
    int32_t d[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(0), "r"(0), "r"(0), "r"(0));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d[0] = 0; d[1] = 0; d[2] = 0; d[3] = 0;
#endif
}

SD_HOST_DEVICE constexpr bool qmmFormatIsSplit16(int F) {
    return F == 7 || F == 10 || F == 13 || F == 18 || F == 20;
}

SD_HOST_DEVICE constexpr bool qmmFormatIsAffine(int F) {
    return F == 1 || F == 3 || F == 6 || F == 8 || F == 9;
}

template <int Format>
SD_DEVICE SD_INLINE void qmmDecodeMmaSubBlock(
    const uint8_t* __restrict__ wRowPtr,
    long long sbIdx,
    int t,
    uint32_t& w0,
    uint32_t& w1,
    float& d0,
    float& d1,
    float& bias0,
    float& bias1) {

    using namespace sd::kernelspec::ggml::device_tables;
    const int kBlockBytes = sd::kernelspec::ggml::blockBytes(Format);
    const int kBlockElems = sd::kernelspec::ggml::blockElements(Format);
    const long long blkIdx = (kBlockElems == 32) ? sbIdx : (sbIdx >> 3);
    const int group = (kBlockElems == 32) ? 0 : static_cast<int>(sbIdx & 7LL);
    const uint8_t* blk = wRowPtr + blkIdx * static_cast<long long>(kBlockBytes);

    bias0 = 0.0f;
    bias1 = 0.0f;

    if constexpr (Format == 0) {
        // Q4_0 (18 bytes / 32 elems)
        d0 = d1 = qmmLoadHalfUnaligned(blk);
        const uint8_t* qs = blk + 2 + 4 * t;
        const uint8_t b0 = qs[0], b1 = qs[1], b2 = qs[2], b3 = qs[3];
        w0 = qmmPack4s8(int(b0 & 15) - 8, int(b1 & 15) - 8, int(b2 & 15) - 8, int(b3 & 15) - 8);
        w1 = qmmPack4s8(int(b0 >> 4) - 8, int(b1 >> 4) - 8, int(b2 >> 4) - 8, int(b3 >> 4) - 8);
    } else if constexpr (Format == 1) {
        // Q4_1 (20 bytes / 32 elems)
        d0 = d1 = qmmLoadHalfUnaligned(blk);
        bias0 = bias1 = qmmLoadHalfUnaligned(blk + 2);
        const uint8_t* qs = blk + 4 + 4 * t;
        const uint8_t b0 = qs[0], b1 = qs[1], b2 = qs[2], b3 = qs[3];
        w0 = qmmPack4s8(int(b0 & 15), int(b1 & 15), int(b2 & 15), int(b3 & 15));
        w1 = qmmPack4s8(int(b0 >> 4), int(b1 >> 4), int(b2 >> 4), int(b3 >> 4));
    } else if constexpr (Format == 2) {
        // Q5_0 (22 bytes / 32 elems)
        d0 = d1 = qmmLoadHalfUnaligned(blk);
        const uint32_t qh = qmmLoadU32Unaligned(blk + 2);
        const uint8_t* qs = blk + 6 + 4 * t;
        const int base = 4 * t;
        int q0[4], q1[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t b = qs[i];
            q0[i] = (int(b & 15) | (int((qh >> (base + i)) & 1u) << 4)) - 16;
            q1[i] = (int(b >> 4) | (int((qh >> (16 + base + i)) & 1u) << 4)) - 16;
        }
        w0 = qmmPack4s8(q0[0], q0[1], q0[2], q0[3]);
        w1 = qmmPack4s8(q1[0], q1[1], q1[2], q1[3]);
    } else if constexpr (Format == 3) {
        // Q5_1 (24 bytes / 32 elems)
        d0 = d1 = qmmLoadHalfUnaligned(blk);
        bias0 = bias1 = qmmLoadHalfUnaligned(blk + 2);
        const uint32_t qh = qmmLoadU32Unaligned(blk + 4);
        const uint8_t* qs = blk + 8 + 4 * t;
        const int base = 4 * t;
        int q0[4], q1[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t b = qs[i];
            q0[i] = int(b & 15) | (int((qh >> (base + i)) & 1u) << 4);
            q1[i] = int(b >> 4) | (int((qh >> (16 + base + i)) & 1u) << 4);
        }
        w0 = qmmPack4s8(q0[0], q0[1], q0[2], q0[3]);
        w1 = qmmPack4s8(q1[0], q1[1], q1[2], q1[3]);
    } else if constexpr (Format == 4) {
        // Q8_0 (34 bytes / 32 elems)
        d0 = d1 = qmmLoadHalfUnaligned(blk);
        w0 = qmmLoadU32Unaligned(blk + 2 + 4 * t);
        w1 = qmmLoadU32Unaligned(blk + 18 + 4 * t);
    } else if constexpr (Format == 5) {
        // Q8_1 (36 bytes / 32 elems)
        d0 = d1 = qmmLoadHalfUnaligned(blk);
        w0 = qmmLoadU32Unaligned(blk + 4 + 4 * t);
        w1 = qmmLoadU32Unaligned(blk + 20 + 4 * t);
    } else if constexpr (Format == 6) {
        // Q2_K (84 bytes / 256 elems): fold 4-bit scale (<=15) * 2-bit q (<=3) <= 45 into s8
        const uint8_t sc0 = blk[2 * group];
        const uint8_t sc1 = blk[2 * group + 1];
        const int s0 = sc0 & 15;
        const int s1 = sc1 & 15;
        const float d = qmmLoadHalfUnaligned(blk + 80);
        const float dmin = qmmLoadHalfUnaligned(blk + 82);
        d0 = d1 = d;
        bias0 = -dmin * static_cast<float>(sc0 >> 4);
        bias1 = -dmin * static_cast<float>(sc1 >> 4);
        const uint8_t* qBase = blk + 16 + (group >> 2) * 32;
        const int shift = 2 * (group & 3);
        const int base = 4 * t;
        w0 = qmmPack4s8(
            ((qBase[base + 0] >> shift) & 3) * s0,
            ((qBase[base + 1] >> shift) & 3) * s0,
            ((qBase[base + 2] >> shift) & 3) * s0,
            ((qBase[base + 3] >> shift) & 3) * s0);
        w1 = qmmPack4s8(
            ((qBase[16 + base + 0] >> shift) & 3) * s1,
            ((qBase[16 + base + 1] >> shift) & 3) * s1,
            ((qBase[16 + base + 2] >> shift) & 3) * s1,
            ((qBase[16 + base + 3] >> shift) & 3) * s1);
    } else if constexpr (Format == 7) {
        // Q3_K (110 bytes / 256 elems, split16)
        const float d = qmmLoadHalfUnaligned(blk + 108);
        const int s0Idx = 2 * group;
        const int s1Idx = s0Idx + 1;
        const int lo0 = (blk[96 + (s0Idx & 7)] >> (4 * (s0Idx >> 3))) & 15;
        const int hi0 = (blk[104 + (s0Idx & 3)] >> (2 * (s0Idx >> 2))) & 3;
        const int lo1 = (blk[96 + (s1Idx & 7)] >> (4 * (s1Idx >> 3))) & 15;
        const int hi1 = (blk[104 + (s1Idx & 3)] >> (2 * (s1Idx >> 2))) & 3;
        d0 = d * static_cast<float>((lo0 | (hi0 << 4)) - 32);
        d1 = d * static_cast<float>((lo1 | (hi1 << 4)) - 32);
        const uint8_t* qBase = blk + 32 + (group >> 2) * 32;
        const int shift = 2 * (group & 3);
        const uint8_t hmBit = static_cast<uint8_t>(1u << group);
        const int base = 4 * t;
        int q0[4], q1[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int i0 = base + i;
            const int i1 = 16 + base + i;
            q0[i] = int((qBase[i0] >> shift) & 3) - ((blk[i0] & hmBit) ? 0 : 4);
            q1[i] = int((qBase[i1] >> shift) & 3) - ((blk[i1] & hmBit) ? 0 : 4);
        }
        w0 = qmmPack4s8(q0[0], q0[1], q0[2], q0[3]);
        w1 = qmmPack4s8(q1[0], q1[1], q1[2], q1[3]);
    } else if constexpr (Format == 8 || Format == 9) {
        // Q4_K (144 bytes) / Q5_K (176 bytes)
        const uint8_t lowScale = blk[4 + (group & 3)];
        const uint8_t lowMin = blk[8 + (group & 3)];
        const uint8_t packed = blk[12 + (group & 3)];
        const int sc = (group < 4) ? (lowScale & 63) : ((packed & 15) | ((lowScale >> 6) << 4));
        const int mn = (group < 4) ? (lowMin & 63) : ((packed >> 4) | ((lowMin >> 6) << 4));
        d0 = d1 = qmmLoadHalfUnaligned(blk) * static_cast<float>(sc);
        bias0 = bias1 = -qmmLoadHalfUnaligned(blk + 2) * static_cast<float>(mn);
        const uint8_t* qBase = blk + (Format == 8 ? 16 : 48) + (group >> 1) * 32;
        const int shift = 4 * (group & 1);
        const int base = 4 * t;
        if constexpr (Format == 8) {
            w0 = qmmPack4s8(
                (qBase[base + 0] >> shift) & 15, (qBase[base + 1] >> shift) & 15,
                (qBase[base + 2] >> shift) & 15, (qBase[base + 3] >> shift) & 15);
            w1 = qmmPack4s8(
                (qBase[16 + base + 0] >> shift) & 15, (qBase[16 + base + 1] >> shift) & 15,
                (qBase[16 + base + 2] >> shift) & 15, (qBase[16 + base + 3] >> shift) & 15);
        } else {
            int q0[4], q1[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int i0 = base + i;
                const int i1 = 16 + base + i;
                q0[i] = ((qBase[i0] >> shift) & 15) | (((blk[16 + i0] >> group) & 1) << 4);
                q1[i] = ((qBase[i1] >> shift) & 15) | (((blk[16 + i1] >> group) & 1) << 4);
            }
            w0 = qmmPack4s8(q0[0], q0[1], q0[2], q0[3]);
            w1 = qmmPack4s8(q1[0], q1[1], q1[2], q1[3]);
        }
    } else if constexpr (Format == 10) {
        // Q6_K (210 bytes / 256 elems, split16)
        const float d = qmmLoadHalfUnaligned(blk + 208);
        d0 = d * static_cast<float>(static_cast<int8_t>(blk[192 + 2 * group]));
        d1 = d * static_cast<float>(static_cast<int8_t>(blk[192 + 2 * group + 1]));
        const int half128 = group >> 2;
        const int quarter = group & 3;
        const uint8_t* qlBase = blk + half128 * 64 + (quarter & 1) * 32;
        const int qlShift = 4 * (quarter >> 1);
        const uint8_t* qhBase = blk + 128 + half128 * 32;
        const int qhShift = 2 * quarter;
        const int base = 4 * t;
        int q0[4], q1[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int i0 = base + i;
            const int i1 = 16 + base + i;
            q0[i] = (((qlBase[i0] >> qlShift) & 15) | (((qhBase[i0] >> qhShift) & 3) << 4)) - 32;
            q1[i] = (((qlBase[i1] >> qlShift) & 15) | (((qhBase[i1] >> qhShift) & 3) << 4)) - 32;
        }
        w0 = qmmPack4s8(q0[0], q0[1], q0[2], q0[3]);
        w1 = qmmPack4s8(q1[0], q1[1], q1[2], q1[3]);
    } else if constexpr (Format == 11) {
        // Q8_K (292 bytes / 256 elems)
        d0 = d1 = __uint_as_float(qmmLoadU32Unaligned(blk));
        const uint8_t* qs = blk + 4 + group * 32;
        w0 = qmmLoadU32Unaligned(qs + 4 * t);
        w1 = qmmLoadU32Unaligned(qs + 16 + 4 * t);
    } else if constexpr (Format == 12) {
        // IQ2_XXS (66 bytes / 256 elems)
        const uint32_t aux = qmmLoadU32Unaligned(blk + 6 + group * 8);
        d0 = d1 = (qmmLoadHalfUnaligned(blk) * (static_cast<float>((aux >> 28) & 15u) + 0.5f)) * 0.25f;
        const int l0 = t >> 1;
        const int l1 = 2 + l0;
        const int hi4 = t & 1;
        const uint32_t s7_0 = (aux >> (7 * l0)) & 127u;
        const uint32_t s8_0 = s7_0 | ((static_cast<uint32_t>(__popc(s7_0)) & 1u) << 7);
        const uint32_t s7_1 = (aux >> (7 * l1)) & 127u;
        const uint32_t s8_1 = s7_1 | ((static_cast<uint32_t>(__popc(s7_1)) & 1u) << 7);
        const uint64_t g0 = iq2xxs_grid[blk[2 + group * 8 + l0]];
        const uint64_t g1 = iq2xxs_grid[blk[2 + group * 8 + l1]];
        w0 = qmmApplySign4(hi4 ? static_cast<uint32_t>(g0 >> 32) : static_cast<uint32_t>(g0), (s8_0 >> (4 * hi4)) & 0xFu);
        w1 = qmmApplySign4(hi4 ? static_cast<uint32_t>(g1 >> 32) : static_cast<uint32_t>(g1), (s8_1 >> (4 * hi4)) & 0xFu);
    } else if constexpr (Format == 13) {
        // IQ2_XS (74 bytes / 256 elems, split16)
        const float dBase = qmmLoadHalfUnaligned(blk);
        const uint8_t scByte = blk[66 + group];
        d0 = (dBase * (static_cast<float>(scByte & 15u) + 0.5f)) * 0.25f;
        d1 = (dBase * (static_cast<float>(scByte >> 4) + 0.5f)) * 0.25f;
        const int l0 = t >> 1;
        const int l1 = 2 + l0;
        const int hi4 = t & 1;
        const uint16_t bits0 = qmmLoadU16Unaligned(blk + 2 + group * 8 + 2 * l0);
        const uint16_t bits1 = qmmLoadU16Unaligned(blk + 2 + group * 8 + 2 * l1);
        const uint32_t s7_0 = bits0 >> 9;
        const uint32_t s8_0 = s7_0 | ((static_cast<uint32_t>(__popc(s7_0)) & 1u) << 7);
        const uint32_t s7_1 = bits1 >> 9;
        const uint32_t s8_1 = s7_1 | ((static_cast<uint32_t>(__popc(s7_1)) & 1u) << 7);
        const uint64_t g0 = iq2xs_grid[bits0 & 511u];
        const uint64_t g1 = iq2xs_grid[bits1 & 511u];
        w0 = qmmApplySign4(hi4 ? static_cast<uint32_t>(g0 >> 32) : static_cast<uint32_t>(g0), (s8_0 >> (4 * hi4)) & 0xFu);
        w1 = qmmApplySign4(hi4 ? static_cast<uint32_t>(g1 >> 32) : static_cast<uint32_t>(g1), (s8_1 >> (4 * hi4)) & 0xFu);
    } else if constexpr (Format == 14) {
        // IQ3_XXS (98 bytes / 256 elems)
        const uint32_t aux = qmmLoadU32Unaligned(blk + 66 + group * 4);
        d0 = d1 = (qmmLoadHalfUnaligned(blk) * (static_cast<float>((aux >> 28) & 15u) + 0.5f)) * 0.5f;
        const int l0 = t >> 1;
        const int l1 = 2 + l0;
        const int hi4 = t & 1;
        const uint32_t s7_0 = (aux >> (7 * l0)) & 127u;
        const uint32_t s8_0 = s7_0 | ((static_cast<uint32_t>(__popc(s7_0)) & 1u) << 7);
        const uint32_t s7_1 = (aux >> (7 * l1)) & 127u;
        const uint32_t s8_1 = s7_1 | ((static_cast<uint32_t>(__popc(s7_1)) & 1u) << 7);
        w0 = qmmApplySign4(iq3xxs_grid[blk[2 + group * 8 + t]], (s8_0 >> (4 * hi4)) & 0xFu);
        w1 = qmmApplySign4(iq3xxs_grid[blk[2 + group * 8 + 4 + t]], (s8_1 >> (4 * hi4)) & 0xFu);
    } else if constexpr (Format == 15) {
        // IQ1_S (50 bytes / 256 elems) with vectorized SWAR iq1_fold
        const uint16_t high = qmmLoadU16Unaligned(blk + 34 + 2 * group);
        const uint32_t sc = (high >> 12) & 7u;
        const uint32_t delta = (high >> 15) & 1u;
        d0 = d1 = (qmmLoadHalfUnaligned(blk) * static_cast<float>(2u * sc + 1u)) * 0.125f;
        const int l0 = t >> 1;
        const int l1 = 2 + l0;
        const int hi4 = t & 1;
        const uint32_t idx0 = blk[2 + group * 4 + l0] | (((high >> (3 * l0)) & 7u) << 8);
        const uint32_t idx1 = blk[2 + group * 4 + l1] | (((high >> (3 * l1)) & 7u) << 8);
        const uint64_t g0 = iq1s_grid[idx0];
        const uint64_t g1 = iq1s_grid[idx1];
        w0 = qmmIq1Fold4(hi4 ? static_cast<uint32_t>(g0 >> 32) : static_cast<uint32_t>(g0), delta);
        w1 = qmmIq1Fold4(hi4 ? static_cast<uint32_t>(g1 >> 32) : static_cast<uint32_t>(g1), delta);
    } else if constexpr (Format == 16) {
        // IQ4_NL (18 bytes / 32 elems)
        d0 = d1 = qmmLoadHalfUnaligned(blk);
        const uint8_t* qs = blk + 2 + 4 * t;
        const uint8_t b0 = qs[0], b1 = qs[1], b2 = qs[2], b3 = qs[3];
        w0 = qmmPack4s8(kvalues_iq4nl[b0 & 15], kvalues_iq4nl[b1 & 15], kvalues_iq4nl[b2 & 15], kvalues_iq4nl[b3 & 15]);
        w1 = qmmPack4s8(kvalues_iq4nl[b0 >> 4], kvalues_iq4nl[b1 >> 4], kvalues_iq4nl[b2 >> 4], kvalues_iq4nl[b3 >> 4]);
    } else if constexpr (Format == 17) {
        // IQ3_S (110 bytes / 256 elems)
        const uint32_t sc = (blk[106 + (group >> 1)] >> (4 * (group & 1))) & 15u;
        d0 = d1 = qmmLoadHalfUnaligned(blk) * static_cast<float>(1u + 2u * sc);
        const uint8_t qh = blk[66 + group];
        const int l0 = t >> 1;
        const int l1 = 2 + l0;
        const int hi4 = t & 1;
        const uint32_t idx0 = blk[2 + group * 8 + t] | (((qh >> t) & 1u) << 8);
        const uint32_t idx1 = blk[2 + group * 8 + 4 + t] | (((qh >> (4 + t)) & 1u) << 8);
        const uint32_t s8_0 = blk[74 + group * 4 + l0];
        const uint32_t s8_1 = blk[74 + group * 4 + l1];
        w0 = qmmApplySign4(iq3s_grid[idx0], (s8_0 >> (4 * hi4)) & 0xFu);
        w1 = qmmApplySign4(iq3s_grid[idx1], (s8_1 >> (4 * hi4)) & 0xFu);
    } else if constexpr (Format == 18) {
        // IQ2_S (82 bytes / 256 elems, split16)
        const float dBase = qmmLoadHalfUnaligned(blk);
        const uint8_t scByte = blk[74 + group];
        d0 = (dBase * (static_cast<float>(scByte & 15u) + 0.5f)) * 0.25f;
        d1 = (dBase * (static_cast<float>(scByte >> 4) + 0.5f)) * 0.25f;
        const uint8_t qh = blk[66 + group];
        const int l0 = t >> 1;
        const int l1 = 2 + l0;
        const int hi4 = t & 1;
        const uint32_t idx0 = blk[2 + group * 4 + l0] | (((qh >> (2 * l0)) & 3u) << 8);
        const uint32_t idx1 = blk[2 + group * 4 + l1] | (((qh >> (2 * l1)) & 3u) << 8);
        const uint64_t g0 = iq2s_grid[idx0];
        const uint64_t g1 = iq2s_grid[idx1];
        const uint32_t s8_0 = blk[34 + group * 4 + l0];
        const uint32_t s8_1 = blk[34 + group * 4 + l1];
        w0 = qmmApplySign4(hi4 ? static_cast<uint32_t>(g0 >> 32) : static_cast<uint32_t>(g0), (s8_0 >> (4 * hi4)) & 0xFu);
        w1 = qmmApplySign4(hi4 ? static_cast<uint32_t>(g1 >> 32) : static_cast<uint32_t>(g1), (s8_1 >> (4 * hi4)) & 0xFu);
    } else if constexpr (Format == 19) {
        // IQ4_XS (136 bytes / 256 elems)
        const uint32_t scLow = (blk[4 + (group >> 1)] >> (4 * (group & 1))) & 15u;
        const uint32_t scHi = (qmmLoadU16Unaligned(blk + 2) >> (2 * group)) & 3u;
        d0 = d1 = qmmLoadHalfUnaligned(blk) * static_cast<float>(static_cast<int>(scLow | (scHi << 4)) - 32);
        const uint8_t* qs = blk + 8 + group * 16 + 4 * t;
        const uint8_t b0 = qs[0], b1 = qs[1], b2 = qs[2], b3 = qs[3];
        w0 = qmmPack4s8(kvalues_iq4nl[b0 & 15], kvalues_iq4nl[b1 & 15], kvalues_iq4nl[b2 & 15], kvalues_iq4nl[b3 & 15]);
        w1 = qmmPack4s8(kvalues_iq4nl[b0 >> 4], kvalues_iq4nl[b1 >> 4], kvalues_iq4nl[b2 >> 4], kvalues_iq4nl[b3 >> 4]);
    } else if constexpr (Format == 20) {
        // IQ1_M (56 bytes / 256 elems, split16) with vectorized SWAR iq1_fold
        const uint16_t u0 = qmmLoadU16Unaligned(blk + 48);
        const uint16_t u1 = qmmLoadU16Unaligned(blk + 50);
        const uint16_t u2 = qmmLoadU16Unaligned(blk + 52);
        const uint16_t u3 = qmmLoadU16Unaligned(blk + 54);
        const uint16_t dBits = static_cast<uint16_t>((u0 >> 12) | ((u1 >> 8) & 0xF0u) | ((u2 >> 4) & 0xF00u) | (u3 & 0xF000u));
        const float dBase = __half2float(__ushort_as_half(dBits));
        const uint16_t scWord = qmmLoadU16Unaligned(blk + 48 + 2 * (group >> 1));
        const uint32_t sc0 = (scWord >> (6 * (group & 1))) & 7u;
        const uint32_t sc1 = (scWord >> (6 * (group & 1) + 3)) & 7u;
        d0 = (dBase * static_cast<float>(2u * sc0 + 1u)) * 0.125f;
        d1 = (dBase * static_cast<float>(2u * sc1 + 1u)) * 0.125f;
        const int l0 = t >> 1;
        const int l1 = 2 + l0;
        const int hi4 = t & 1;
        const uint8_t h0 = blk[32 + group * 2];
        const uint8_t h1 = blk[32 + group * 2 + 1];
        const uint32_t nib0 = (h0 >> (4 * (l0 & 1))) & 15u;
        const uint32_t nib1 = (h1 >> (4 * (l1 & 1))) & 15u;
        const uint32_t idx0 = blk[group * 4 + l0] | ((nib0 & 7u) << 8);
        const uint32_t idx1 = blk[group * 4 + l1] | ((nib1 & 7u) << 8);
        const uint64_t g0 = iq1s_grid[idx0];
        const uint64_t g1 = iq1s_grid[idx1];
        w0 = qmmIq1Fold4(hi4 ? static_cast<uint32_t>(g0 >> 32) : static_cast<uint32_t>(g0), nib0 >> 3);
        w1 = qmmIq1Fold4(hi4 ? static_cast<uint32_t>(g1 >> 32) : static_cast<uint32_t>(g1), nib1 >> 3);
    } else if constexpr (Format == 21) {
        // TQ1_0 (54 bytes / 256 elems)
        d0 = d1 = qmmLoadHalfUnaligned(blk + 52);
        auto decodeTq1 = [&](int e) -> int {
            const int plane = (e < 160) ? (e / 32) : ((e < 240) ? ((e - 160) / 16) : ((e - 240) / 4));
            const int at = (e < 160) ? (e % 32) : ((e < 240) ? (32 + (e - 160) % 16) : (48 + (e - 240) % 4));
            int power = 1;
            for (int p = 0; p < plane; ++p) power *= 3;
            return (((static_cast<int>(blk[at]) * power) & 255) * 3 >> 8) - 1;
        };
        const int eBase = group * 32 + 4 * t;
        w0 = qmmPack4s8(decodeTq1(eBase + 0), decodeTq1(eBase + 1), decodeTq1(eBase + 2), decodeTq1(eBase + 3));
        w1 = qmmPack4s8(decodeTq1(eBase + 16), decodeTq1(eBase + 17), decodeTq1(eBase + 18), decodeTq1(eBase + 19));
    } else {
        // Format == 22: TQ2_0 (66 bytes / 256 elems)
        d0 = d1 = qmmLoadHalfUnaligned(blk + 64);
        const uint8_t* qBase = blk + (group >> 2) * 32;
        const int shift = 2 * (group & 3);
        const int base = 4 * t;
        w0 = qmmPack4s8(
            int((qBase[base + 0] >> shift) & 3) - 1,
            int((qBase[base + 1] >> shift) & 3) - 1,
            int((qBase[base + 2] >> shift) & 3) - 1,
            int((qBase[base + 3] >> shift) & 3) - 1);
        w1 = qmmPack4s8(
            int((qBase[16 + base + 0] >> shift) & 3) - 1,
            int((qBase[16 + base + 1] >> shift) & 3) - 1,
            int((qBase[16 + base + 2] >> shift) & 3) - 1,
            int((qBase[16 + base + 3] >> shift) & 3) - 1);
    }
}

template <int Format, int MT, int NT>
SD_KERNEL __launch_bounds__(128, 2) static void ggmlQMatMulInt8MmaMmvqKernel(
    const void* __restrict__ actPtr,
    int actDtypeCode,
    const uint8_t* __restrict__ wBytes,
    void* __restrict__ outPtr,
    int outDtypeCode,
    int M,
    long long N,
    long long K,
    long long rowBytes,
    bool exactResidual) {

    const int tid = threadIdx.x;
    const int warpId = tid >> 5;
    const int laneId = tid & 31;
    const int groupId = laneId >> 2;
    const int t = laneId & 3;

    constexpr int kCtaN = 4 * MT * 16;
    const long long ctaNBase = static_cast<long long>(blockIdx.x) * kCtaN;
    if (ctaNBase >= N) return;

    __shared__ uint32_t sActHi0[4][16][4];
    __shared__ uint32_t sActHi1[4][16][4];
    __shared__ uint32_t sActMid0[4][16][4];
    __shared__ uint32_t sActMid1[4][16][4];
    __shared__ uint32_t sActLo0[4][16][4];
    __shared__ uint32_t sActLo1[4][16][4];
    __shared__ float sActScaleHi[4][16];
    __shared__ float sActScaleMid[4][16];
    __shared__ float sActScaleLo[4][16];
    __shared__ float sActSum0[4][16];
    __shared__ float sActSum1[4][16];

    float acc[MT][NT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            acc[mt][nt][0] = 0.0f;
            acc[mt][nt][1] = 0.0f;
            acc[mt][nt][2] = 0.0f;
            acc[mt][nt][3] = 0.0f;
        }
    }

    const uint8_t* wPtr0[MT];
    const uint8_t* wPtr1[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const long long n0 = ctaNBase + static_cast<long long>((warpId * MT + mt) * 16 + groupId);
        const long long n1 = n0 + 8;
        wPtr0[mt] = (n0 < N) ? (wBytes + n0 * rowBytes) : wBytes;
        wPtr1[mt] = (n1 < N) ? (wBytes + n1 * rowBytes) : wBytes;
    }

    const long long totalSb = K / 32;
    for (long long sbBase = 0; sbBase < totalSb; sbBase += 4) {
        const int nSb = static_cast<int>((totalSb - sbBase) < 4 ? (totalSb - sbBase) : 4);

        // Cooperative warp-per-subblock activation quantization with bit-exact __fdiv_rn scale (PR #3658).
        if (warpId < nSb) {
            const long long kOff = (sbBase + warpId) * 32 + laneId;
            for (int m = 0; m < M; ++m) {
                const float x = qmmLoadActFloat(actPtr, actDtypeCode, static_cast<long long>(m) * K + kOff);
                float amax = fabsf(x);
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

                const float sHi = (amax > 0.0f && isfinite(amax)) ? __fdiv_rn(amax, 127.0f) : 0.0f;
                const float invHi = (amax > 0.0f && isfinite(amax)) ? __fdiv_rn(127.0f, amax) : 0.0f;
                const int8_t qHi = qmmClampS8(x * invHi);

                int8_t* dstHi = (laneId < 16)
                    ? reinterpret_cast<int8_t*>(sActHi0[warpId][m])
                    : reinterpret_cast<int8_t*>(sActHi1[warpId][m]);
                dstHi[laneId & 15] = qHi;

                if (exactResidual) {
                    const float rem1 = x - static_cast<float>(qHi) * sHi;
                    float r1max = fabsf(rem1);
                    r1max = fmaxf(r1max, __shfl_xor_sync(0xffffffffu, r1max, 16));
                    r1max = fmaxf(r1max, __shfl_xor_sync(0xffffffffu, r1max, 8));
                    r1max = fmaxf(r1max, __shfl_xor_sync(0xffffffffu, r1max, 4));
                    r1max = fmaxf(r1max, __shfl_xor_sync(0xffffffffu, r1max, 2));
                    r1max = fmaxf(r1max, __shfl_xor_sync(0xffffffffu, r1max, 1));
                    const float sMid = (r1max > 0.0f && isfinite(r1max)) ? __fdiv_rn(r1max, 127.0f) : 0.0f;
                    const float invMid = (r1max > 0.0f && isfinite(r1max)) ? __fdiv_rn(127.0f, r1max) : 0.0f;
                    const int8_t qMid = qmmClampS8(rem1 * invMid);
                    int8_t* dstMid = (laneId < 16)
                        ? reinterpret_cast<int8_t*>(sActMid0[warpId][m])
                        : reinterpret_cast<int8_t*>(sActMid1[warpId][m]);
                    dstMid[laneId & 15] = qMid;

                    const float rem2 = rem1 - static_cast<float>(qMid) * sMid;
                    float r2max = fabsf(rem2);
                    r2max = fmaxf(r2max, __shfl_xor_sync(0xffffffffu, r2max, 16));
                    r2max = fmaxf(r2max, __shfl_xor_sync(0xffffffffu, r2max, 8));
                    r2max = fmaxf(r2max, __shfl_xor_sync(0xffffffffu, r2max, 4));
                    r2max = fmaxf(r2max, __shfl_xor_sync(0xffffffffu, r2max, 2));
                    r2max = fmaxf(r2max, __shfl_xor_sync(0xffffffffu, r2max, 1));
                    const float sLo = (r2max > 0.0f && isfinite(r2max)) ? __fdiv_rn(r2max, 127.0f) : 0.0f;
                    const float invLo = (r2max > 0.0f && isfinite(r2max)) ? __fdiv_rn(127.0f, r2max) : 0.0f;
                    const int8_t qLo = qmmClampS8(rem2 * invLo);
                    int8_t* dstLo = (laneId < 16)
                        ? reinterpret_cast<int8_t*>(sActLo0[warpId][m])
                        : reinterpret_cast<int8_t*>(sActLo1[warpId][m]);
                    dstLo[laneId & 15] = qLo;
                    if (laneId == 0) {
                        sActScaleMid[warpId][m] = sMid;
                        sActScaleLo[warpId][m] = sLo;
                    }
                }

                if constexpr (qmmFormatIsAffine(Format)) {
                    float sHalf = x;
                    sHalf += __shfl_xor_sync(0xffffffffu, sHalf, 8);
                    sHalf += __shfl_xor_sync(0xffffffffu, sHalf, 4);
                    sHalf += __shfl_xor_sync(0xffffffffu, sHalf, 2);
                    sHalf += __shfl_xor_sync(0xffffffffu, sHalf, 1);
                    if (laneId == 0) sActSum0[warpId][m] = sHalf;
                    if (laneId == 16) sActSum1[warpId][m] = sHalf;
                }

                if (laneId == 0) {
                    sActScaleHi[warpId][m] = sHi;
                }
            }
        }
        __syncthreads();

        for (int sb = 0; sb < nSb; ++sb) {
            const long long sbIdx = sbBase + sb;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                uint32_t a0, a2, a1, a3;
                float d0_r0, d1_r0, b0_r0, b1_r0;
                float d0_r1, d1_r1, b0_r1, b1_r1;
                qmmDecodeMmaSubBlock<Format>(wPtr0[mt], sbIdx, t, a0, a2, d0_r0, d1_r0, b0_r0, b1_r0);
                qmmDecodeMmaSubBlock<Format>(wPtr1[mt], sbIdx, t, a1, a3, d0_r1, d1_r1, b0_r1, b1_r1);

#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const int mRowB = nt * 8 + groupId;
                    const uint32_t b0Hi = (mRowB < M) ? sActHi0[sb][mRowB][t] : 0u;
                    const uint32_t b1Hi = (mRowB < M) ? sActHi1[sb][mRowB][t] : 0u;

                    const int m0 = nt * 8 + 2 * t;
                    const int m1 = m0 + 1;
                    const float sh0 = (m0 < M) ? sActScaleHi[sb][m0] : 0.0f;
                    const float sh1 = (m1 < M) ? sActScaleHi[sb][m1] : 0.0f;

                    if constexpr (qmmFormatIsSplit16(Format)) {
                        int32_t res0[4], res1[4];
                        qmmMmaS8M16N8K32(res0, a0, a1, 0u, 0u, b0Hi, 0u);
                        qmmMmaS8M16N8K32(res1, 0u, 0u, a2, a3, 0u, b1Hi);
                        acc[mt][nt][0] = fmaf(d0_r0 * sh0, static_cast<float>(res0[0]),
                                              fmaf(d1_r0 * sh0, static_cast<float>(res1[0]), acc[mt][nt][0]));
                        acc[mt][nt][1] = fmaf(d0_r0 * sh1, static_cast<float>(res0[1]),
                                              fmaf(d1_r0 * sh1, static_cast<float>(res1[1]), acc[mt][nt][1]));
                        acc[mt][nt][2] = fmaf(d0_r1 * sh0, static_cast<float>(res0[2]),
                                              fmaf(d1_r1 * sh0, static_cast<float>(res1[2]), acc[mt][nt][2]));
                        acc[mt][nt][3] = fmaf(d0_r1 * sh1, static_cast<float>(res0[3]),
                                              fmaf(d1_r1 * sh1, static_cast<float>(res1[3]), acc[mt][nt][3]));

                        if (exactResidual) {
                            const uint32_t b0Mid = (mRowB < M) ? sActMid0[sb][mRowB][t] : 0u;
                            const uint32_t b1Mid = (mRowB < M) ? sActMid1[sb][mRowB][t] : 0u;
                            const float sm0 = (m0 < M) ? sActScaleMid[sb][m0] : 0.0f;
                            const float sm1 = (m1 < M) ? sActScaleMid[sb][m1] : 0.0f;
                            int32_t mid0[4], mid1[4];
                            qmmMmaS8M16N8K32(mid0, a0, a1, 0u, 0u, b0Mid, 0u);
                            qmmMmaS8M16N8K32(mid1, 0u, 0u, a2, a3, 0u, b1Mid);
                            acc[mt][nt][0] = fmaf(d0_r0 * sm0, static_cast<float>(mid0[0]),
                                                  fmaf(d1_r0 * sm0, static_cast<float>(mid1[0]), acc[mt][nt][0]));
                            acc[mt][nt][1] = fmaf(d0_r0 * sm1, static_cast<float>(mid0[1]),
                                                  fmaf(d1_r0 * sm1, static_cast<float>(mid1[1]), acc[mt][nt][1]));
                            acc[mt][nt][2] = fmaf(d0_r1 * sm0, static_cast<float>(mid0[2]),
                                                  fmaf(d1_r1 * sm0, static_cast<float>(mid1[2]), acc[mt][nt][2]));
                            acc[mt][nt][3] = fmaf(d0_r1 * sm1, static_cast<float>(mid0[3]),
                                                  fmaf(d1_r1 * sm1, static_cast<float>(mid1[3]), acc[mt][nt][3]));

                            const uint32_t b0Lo = (mRowB < M) ? sActLo0[sb][mRowB][t] : 0u;
                            const uint32_t b1Lo = (mRowB < M) ? sActLo1[sb][mRowB][t] : 0u;
                            const float sl0 = (m0 < M) ? sActScaleLo[sb][m0] : 0.0f;
                            const float sl1 = (m1 < M) ? sActScaleLo[sb][m1] : 0.0f;
                            int32_t lo0[4], lo1[4];
                            qmmMmaS8M16N8K32(lo0, a0, a1, 0u, 0u, b0Lo, 0u);
                            qmmMmaS8M16N8K32(lo1, 0u, 0u, a2, a3, 0u, b1Lo);
                            acc[mt][nt][0] = fmaf(d0_r0 * sl0, static_cast<float>(lo0[0]),
                                                  fmaf(d1_r0 * sl0, static_cast<float>(lo1[0]), acc[mt][nt][0]));
                            acc[mt][nt][1] = fmaf(d0_r0 * sl1, static_cast<float>(lo0[1]),
                                                  fmaf(d1_r0 * sl1, static_cast<float>(lo1[1]), acc[mt][nt][1]));
                            acc[mt][nt][2] = fmaf(d0_r1 * sl0, static_cast<float>(lo0[2]),
                                                  fmaf(d1_r1 * sl0, static_cast<float>(lo1[2]), acc[mt][nt][2]));
                            acc[mt][nt][3] = fmaf(d0_r1 * sl1, static_cast<float>(lo0[3]),
                                                  fmaf(d1_r1 * sl1, static_cast<float>(lo1[3]), acc[mt][nt][3]));
                        }
                    } else {
                        int32_t res[4];
                        qmmMmaS8M16N8K32(res, a0, a1, a2, a3, b0Hi, b1Hi);
                        acc[mt][nt][0] = fmaf(d0_r0 * sh0, static_cast<float>(res[0]), acc[mt][nt][0]);
                        acc[mt][nt][1] = fmaf(d0_r0 * sh1, static_cast<float>(res[1]), acc[mt][nt][1]);
                        acc[mt][nt][2] = fmaf(d0_r1 * sh0, static_cast<float>(res[2]), acc[mt][nt][2]);
                        acc[mt][nt][3] = fmaf(d0_r1 * sh1, static_cast<float>(res[3]), acc[mt][nt][3]);

                        if (exactResidual) {
                            const uint32_t b0Mid = (mRowB < M) ? sActMid0[sb][mRowB][t] : 0u;
                            const uint32_t b1Mid = (mRowB < M) ? sActMid1[sb][mRowB][t] : 0u;
                            const float sm0 = (m0 < M) ? sActScaleMid[sb][m0] : 0.0f;
                            const float sm1 = (m1 < M) ? sActScaleMid[sb][m1] : 0.0f;
                            int32_t mid[4];
                            qmmMmaS8M16N8K32(mid, a0, a1, a2, a3, b0Mid, b1Mid);
                            acc[mt][nt][0] = fmaf(d0_r0 * sm0, static_cast<float>(mid[0]), acc[mt][nt][0]);
                            acc[mt][nt][1] = fmaf(d0_r0 * sm1, static_cast<float>(mid[1]), acc[mt][nt][1]);
                            acc[mt][nt][2] = fmaf(d0_r1 * sm0, static_cast<float>(mid[2]), acc[mt][nt][2]);
                            acc[mt][nt][3] = fmaf(d0_r1 * sm1, static_cast<float>(mid[3]), acc[mt][nt][3]);

                            const uint32_t b0Lo = (mRowB < M) ? sActLo0[sb][mRowB][t] : 0u;
                            const uint32_t b1Lo = (mRowB < M) ? sActLo1[sb][mRowB][t] : 0u;
                            const float sl0 = (m0 < M) ? sActScaleLo[sb][m0] : 0.0f;
                            const float sl1 = (m1 < M) ? sActScaleLo[sb][m1] : 0.0f;
                            int32_t lo[4];
                            qmmMmaS8M16N8K32(lo, a0, a1, a2, a3, b0Lo, b1Lo);
                            acc[mt][nt][0] = fmaf(d0_r0 * sl0, static_cast<float>(lo[0]), acc[mt][nt][0]);
                            acc[mt][nt][1] = fmaf(d0_r0 * sl1, static_cast<float>(lo[1]), acc[mt][nt][1]);
                            acc[mt][nt][2] = fmaf(d0_r1 * sl0, static_cast<float>(lo[2]), acc[mt][nt][2]);
                            acc[mt][nt][3] = fmaf(d0_r1 * sl1, static_cast<float>(lo[3]), acc[mt][nt][3]);
                        }

                        if constexpr (qmmFormatIsAffine(Format)) {
                            const float sum0_m0 = (m0 < M) ? sActSum0[sb][m0] : 0.0f;
                            const float sum1_m0 = (m0 < M) ? sActSum1[sb][m0] : 0.0f;
                            const float sum0_m1 = (m1 < M) ? sActSum0[sb][m1] : 0.0f;
                            const float sum1_m1 = (m1 < M) ? sActSum1[sb][m1] : 0.0f;
                            acc[mt][nt][0] = fmaf(b0_r0, sum0_m0, fmaf(b1_r0, sum1_m0, acc[mt][nt][0]));
                            acc[mt][nt][1] = fmaf(b0_r0, sum0_m1, fmaf(b1_r0, sum1_m1, acc[mt][nt][1]));
                            acc[mt][nt][2] = fmaf(b0_r1, sum0_m0, fmaf(b1_r1, sum1_m0, acc[mt][nt][2]));
                            acc[mt][nt][3] = fmaf(b0_r1, sum0_m1, fmaf(b1_r1, sum1_m1, acc[mt][nt][3]));
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const long long n0 = ctaNBase + static_cast<long long>((warpId * MT + mt) * 16 + groupId);
        const long long n1 = n0 + 8;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int m0 = nt * 8 + 2 * t;
            const int m1 = m0 + 1;
            if (n0 < N) {
                if (m0 < M) qmmStoreOutFloat(outPtr, outDtypeCode, static_cast<long long>(m0) * N + n0, acc[mt][nt][0]);
                if (m1 < M) qmmStoreOutFloat(outPtr, outDtypeCode, static_cast<long long>(m1) * N + n0, acc[mt][nt][1]);
            }
            if (n1 < N) {
                if (m0 < M) qmmStoreOutFloat(outPtr, outDtypeCode, static_cast<long long>(m0) * N + n1, acc[mt][nt][2]);
                if (m1 < M) qmmStoreOutFloat(outPtr, outDtypeCode, static_cast<long long>(m1) * N + n1, acc[mt][nt][3]);
            }
        }
    }
}

template <int Format, int MT>
static void launchQMatMulInt8MmaTile(
    const void* actPtr, int actDtypeCode,
    const uint8_t* wBytes,
    void* outPtr, int outDtypeCode,
    int M, long long N, long long K, long long rowBytes,
    bool exactResidual, cudaStream_t stream) {

    constexpr int kCtaN = 4 * MT * 16;
    const dim3 grid(static_cast<unsigned int>((N + kCtaN - 1) / kCtaN), 1, 1);
    const dim3 block(128, 1, 1);
    if (M <= 8) {
        ggmlQMatMulInt8MmaMmvqKernel<Format, MT, 1><<<grid, block, 0, stream>>>(
            actPtr, actDtypeCode, wBytes, outPtr, outDtypeCode, M, N, K, rowBytes, exactResidual);
    } else {
        ggmlQMatMulInt8MmaMmvqKernel<Format, MT, 2><<<grid, block, 0, stream>>>(
            actPtr, actDtypeCode, wBytes, outPtr, outDtypeCode, M, N, K, rowBytes, exactResidual);
    }
}

static int qmmInt8MmaDtypeCode(DataType dt) {
    if (dt == DataType::FLOAT32) return 0;
    if (dt == DataType::HALF) return 1;
    if (dt == DataType::BFLOAT16) return 2;
    return -1;
}

static bool tryLaunchQMatMulInt8MmaMmvq(
    sd::LaunchContext* context,
    NDArray* act,
    const uint8_t* wBytes,
    NDArray* result,
    long long M,
    long long N,
    long long K,
    int quantType,
    cudaStream_t* stream) {

    const int mode = qmmInt8MmaMmvqMode();
    if (mode == 0) return false;
    if (mode < 0 && qmmHasDedicatedMultiRowWarpKernel(quantType)) return false;
    if (M < 2 || M > 16 || N <= 0 || K < 32 || (K & 31) != 0) return false;
    if (quantType < 0 || quantType > 22) return false;
    if (zluda::isZludaRuntimeAvailable()) return false;

    const int actCode = qmmInt8MmaDtypeCode(act->dataType());
    const int outCode = qmmInt8MmaDtypeCode(result->dataType());
    if (actCode < 0 || outCode < 0) return false;

    const int blockElems = sd::kernelspec::ggml::blockElements(quantType);
    const int blockBytes = sd::kernelspec::ggml::blockBytes(quantType);
    if (blockElems <= 0 || blockBytes <= 0 || (K % blockElems) != 0) return false;

    const int device = context->getDeviceID();
    int smMajor = 0, smMinor = 0;
    qmmDeviceSmVersion(device, smMajor, smMinor);
    if (smMajor < 8) return false;

    const bool exactResidual = (mode != 2);
    const long long rowBytes = (K / blockElems) * static_cast<long long>(blockBytes);
    const void* actPtr = act->specialBuffer();
    void* outPtr = result->specialBuffer();
    const int mInt = static_cast<int>(M);

    // Basalt PR #5281: sm_89 5120-wide IQ1_S / IQ2_XXS uses MT=1 (64 cols/CTA, 2 blocks/SM)
    // to prevent register spills on high-pressure codebook formats.
    const bool useSm89LowRegTile = (smMajor == 8 && smMinor == 9 && K >= 5120 &&
                                    (quantType == 12 || quantType == 15));

    switch (quantType) {
        case 0:  launchQMatMulInt8MmaTile<0, 2>(actPtr, actCode, wBytes, outPtr, outCode, mInt, N, K, rowBytes, exactResidual, *stream); return true;
        case 1:  launchQMatMulInt8MmaTile<1, 2>(actPtr, actCode, wBytes, outPtr, outCode, mInt, N, K, rowBytes, exactResidual, *stream); return true;
        case 2:  launchQMatMulInt8MmaTile<2, 2>(actPtr, actCode, wBytes, outPtr, outCode, mInt, N, K, rowBytes, exactResidual, *stream); return true;
        case 3:  launchQMatMulInt8MmaTile<3, 2>(actPtr, actCode, wBytes, outPtr, outCode, mInt, N, K, rowBytes, exactResidual, *stream); return true;
        case 4:  launchQMatMulInt8MmaTile<4, 2>(actPtr, actCode, wBytes, outPtr, outCode, mInt, N, K, rowBytes, exactResidual, *stream); return true;
        case 5:  launchQMatMulInt8MmaTile<5, 2>(actPtr, actCode, wBytes, outPtr, outCode, mInt, N, K, rowBytes, exactResidual, *stream); return true;
        case 6:  launchQMatMulInt8MmaTile<6, 2>(actPtr, actCode, wBytes, outPtr, outCode, mInt, N, K, rowBytes, exactResidual, *stream); return true;
        case 7:  launchQMatMulInt8MmaTile<7, 2>(actPtr, actCode, wBytes, outPtr, outCode, mInt, N, K, rowBytes, exactResidual, *stream); return true;
        case 8:  launchQMatMulInt8MmaTile<8, 2>(actPtr, actCode, wBytes, outPtr, outCode, mInt, N, K, rowBytes, exactResidual, *stream); return true;
        case 9:  launchQMatMulInt8MmaTile<9, 2>(actPtr, actCode, wBytes, outPtr, outCode, mInt, N, K, rowBytes, exactResidual, *stream); return true;
        case 10: launchQMatMulInt8MmaTile<10, 2>(actPtr, actCode, wBytes, outPtr, outCode, mInt, N, K, rowBytes, exactResidual, *stream); return true;
        case 11: launchQMatMulInt8MmaTile<11, 2>(actPtr, actCode, wBytes, outPtr, outCode, mInt, N, K, rowBytes, exactResidual, *stream); return true;
        case 12:
            if (useSm89LowRegTile) {
                launchQMatMulInt8MmaTile<12, 1>(actPtr, actCode, wBytes, outPtr, outCode, mInt, N, K, rowBytes, exactResidual, *stream);
            } else {
                launchQMatMulInt8MmaTile<12, 2>(actPtr, actCode, wBytes, outPtr, outCode, mInt, N, K, rowBytes, exactResidual, *stream);
            }
            return true;
        case 13: launchQMatMulInt8MmaTile<13, 2>(actPtr, actCode, wBytes, outPtr, outCode, mInt, N, K, rowBytes, exactResidual, *stream); return true;
        case 14: launchQMatMulInt8MmaTile<14, 2>(actPtr, actCode, wBytes, outPtr, outCode, mInt, N, K, rowBytes, exactResidual, *stream); return true;
        case 15:
            if (useSm89LowRegTile) {
                launchQMatMulInt8MmaTile<15, 1>(actPtr, actCode, wBytes, outPtr, outCode, mInt, N, K, rowBytes, exactResidual, *stream);
            } else {
                launchQMatMulInt8MmaTile<15, 2>(actPtr, actCode, wBytes, outPtr, outCode, mInt, N, K, rowBytes, exactResidual, *stream);
            }
            return true;
        case 16: launchQMatMulInt8MmaTile<16, 2>(actPtr, actCode, wBytes, outPtr, outCode, mInt, N, K, rowBytes, exactResidual, *stream); return true;
        case 17: launchQMatMulInt8MmaTile<17, 2>(actPtr, actCode, wBytes, outPtr, outCode, mInt, N, K, rowBytes, exactResidual, *stream); return true;
        case 18: launchQMatMulInt8MmaTile<18, 2>(actPtr, actCode, wBytes, outPtr, outCode, mInt, N, K, rowBytes, exactResidual, *stream); return true;
        case 19: launchQMatMulInt8MmaTile<19, 2>(actPtr, actCode, wBytes, outPtr, outCode, mInt, N, K, rowBytes, exactResidual, *stream); return true;
        case 20: launchQMatMulInt8MmaTile<20, 2>(actPtr, actCode, wBytes, outPtr, outCode, mInt, N, K, rowBytes, exactResidual, *stream); return true;
        case 21: launchQMatMulInt8MmaTile<21, 2>(actPtr, actCode, wBytes, outPtr, outCode, mInt, N, K, rowBytes, exactResidual, *stream); return true;
        case 22: launchQMatMulInt8MmaTile<22, 2>(actPtr, actCode, wBytes, outPtr, outCode, mInt, N, K, rowBytes, exactResidual, *stream); return true;
        default: return false;
    }
}

// ─── public entry point ───────────────────────────────────────────────────────
void ggmlQMatMul(sd::LaunchContext* context,
                 sd::NDArray* activations,
                 sd::NDArray* packedWeights,
                 sd::NDArray* output,
                 int quantType,
                 sd::LongType N,
                 sd::LongType K) {

    if (ggmlQMatMulBytesPerBlock(quantType) < 0) {
        THROW_EXCEPTION("ggml_qmatmul CUDA: unsupported quantType");
    }
    if (ggmlOutputDtypeCode(activations->dataType()) < 0 || ggmlOutputDtypeCode(output->dataType()) < 0) {
        THROW_EXCEPTION("ggml_qmatmul CUDA: activations and output must be FLOAT32/HALF/BFLOAT16/DOUBLE");
    }

    // Collapse leading dims into M before validation so we know whether prefill cuBLAS will run.
    sd::LongType M = 1;
    for (int i = 0; i < activations->rankOf() - 1; ++i) M *= activations->sizeAt(i);

    // Honor BLAS/helper withdrawal (SD_BLAS_FALLBACK, BlasHelper::ThreadDelegationOff, setEnableBlas(false),
    // helpersAllowed(false)): ReferenceLaneHarness and KernelSpec parity tests withdraw BLAS to test exact
    // ascending-K serial accumulation against the reference lane.
    const bool exactSerialOrder =
        sd::blasDelegationOff() || !sd::Environment::getInstance().isEnableBlas() || !sd::env_helpersAllowed();

    // Launch geometry for every 256-element format (the Q4_K / Q6_K kernels and the generic block kernel): registry key
    // "ggml_qmatmul" (GRID is structural, not configurable: the grids follow N and M; BLOCK = threads per block; SHARED =
    // unused dynamic bytes). The 32-element launches (Q8_0 and the generic warp kernel) do not read the key (their
    // kernels map warps to n through the compile-time WARPS_PER_BLOCK_QMM). The override is validated before the first
    // prepareSpecialUse so a bad value cannot leave an open bracket: the block reduction (blockReduceSum over
    // warpBuf[32]) uses full-warp shuffles, so BLOCK % 32 == 0 (BLOCK <= 1024 is part of the shared validator).
    const dim3 keyDims = getGridStrideLaunchDims("ggml_qmatmul", 1);
    if (ggmlQMatMulElemsPerBlock(quantType) != 32 && keyDims.y % 32 != 0) {
        THROW_EXCEPTION("ggml_qmatmul CUDA: BLOCK_SIZE_GGML_QMATMUL must be a multiple of 32");
    }
    if (!exactSerialOrder && M >= kQMatMulCublasMinM) {
        // Validate the dequantize launch override before the first prepareSpecialUse so an invalid override throws
        // cleanly without leaving an open special-use bracket.
        (void)getGridStrideLaunchDims("ggml_dequantize", 1);
    }
    // The cap of the row stride: the device's own grid-y limit (65535 on every CUDA architecture), queried once per
    // device and cached rather than hardcoded or re-queried on every launch.
    const int devId = context->getDeviceID();
    int maxGridY = 0;
    static int cachedMaxGridY[64] = {};
    if (devId >= 0 && devId < 64 && cachedMaxGridY[devId] > 0) {
        maxGridY = cachedMaxGridY[devId];
    } else {
        if (cudaDeviceGetAttribute(&maxGridY, cudaDevAttrMaxGridDimY, devId) != cudaSuccess ||
            maxGridY <= 0) {
            THROW_EXCEPTION("ggml_qmatmul CUDA: cannot read the device's grid-y limit");
        }
        if (devId >= 0 && devId < 64) {
            cachedMaxGridY[devId] = maxGridY;
        }
    }
    const dim3 dims(static_cast<unsigned int>(maxGridY), keyDims.y, keyDims.z);

    auto stream = context->getCudaStream();
    const bool capturing = DebugHelper::streamIsBeingCaptured(stream);
    if (!capturing) {
        DebugHelper::checkGlobalErrorCode("ggml_qmatmul CUDA inherited error before preparation");
    }

    // Check if the immediately preceding gelu_and_mul(tanh)/silu_and_mul deferred its
    // materialization into this ggml_qmatmul call for single-pass MXFP8 prefill fusion.
    GgmlPendingActMulState pendingActMul{};
    if (tl_ggmlPendingActMul.active) {
        if (tl_ggmlPendingActMul.deferredOutput == activations &&
            !exactSerialOrder && !capturing &&
            kernelspec::VendorTensorLayout::fromShapeInfo(activations->shapeInfo()).isDenseC()) {
            pendingActMul = tl_ggmlPendingActMul;
            tl_ggmlPendingActMul = GgmlPendingActMulState{};
        } else {
            static const bool kDiagActMul = []() {
                const char* v = std::getenv("ND4J_GGML_ACTMUL_DIAG");
                return v != nullptr && v[0] == '1';
            }();
            if (kDiagActMul) {
                static int printed = 0;
                if (printed < 16) {
                    ++printed;
                    fprintf(stderr, "[ACTMUL_CONSUME_DIAG] flushed_mismatch defOut=%p act=%p serial=%d cap=%d denseC=%d\n",
                            (void*)tl_ggmlPendingActMul.deferredOutput, (void*)activations,
                            exactSerialOrder ? 1 : 0, capturing ? 1 : 0,
                            kernelspec::VendorTensorLayout::fromShapeInfo(activations->shapeInfo()).isDenseC() ? 1 : 0);
                }
            }
            ggmlFlushPendingActMulPrologue();
        }
    }

    NDArray* weights = qmatmulDenseOperand(packedWeights);
    NDArray* result = qmatmulDenseTarget(output);

    if (pendingActMul.active) {
        NDArray::prepareSpecialUse({result}, {pendingActMul.gate, pendingActMul.up, weights});
        if (!capturing) {
            DebugHelper::checkGlobalErrorCode("ggml_qmatmul CUDA fused act-mul buffer preparation failed");
        }
        const uint8_t* wDevFused = reinterpret_cast<const uint8_t*>(weights->specialBuffer());
        NDArray* cacheableWeights = (weights == packedWeights) ? weights : nullptr;
        const bool handledFused = tryLaunchQMatMulFp8Blackwell(
            context, activations, cacheableWeights, wDevFused, result, M, N, K, quantType, stream, capturing,
            &pendingActMul);
        if (handledFused) {
            const auto launchError = cudaGetLastError();
            if (launchError != cudaSuccess) {
                int device = -1;
                cudaGetDevice(&device);
                std::string detail = "ggml_qmatmul CUDA fused act-mul launch failed: device=" +
                    std::to_string(device) + " error=" + cudaGetErrorString(launchError);
                THROW_EXCEPTION(detail.c_str());
            }
            NDArray::registerSpecialUse({result}, {pendingActMul.gate, pendingActMul.up, weights});
            if (result != output) {
                output->assign(result);
                MmulHelper::deleteTemporary(result);
            }
            if (weights != packedWeights) MmulHelper::deleteTemporary(weights);
            return;
        }
        // Fallback: MXFP8 declined (e.g. cold small M, unsupported quant, scratch cap);
        // materialize the deferred activation-mul before running the standard path.
        materializePendingActMul_(pendingActMul);
    }

    // The kernels read the activations as act[m * K + k] and the packed weights from their first byte, and write
    // out[m * N + n]: dense C-order buffers. Each operand is taken as its LOGICAL C-order stream whatever its layout (a
    // stepped, offset or permuted view, an F-order array) -- itself when dense, else its dense C-order copy -- and a
    // result that cannot be written directly is computed densely and assigned into the output.
    NDArray* act = qmatmulDenseOperand(activations);
    NDArray::prepareSpecialUse({result}, {act, weights});
    if (!capturing) {
        DebugHelper::checkGlobalErrorCode("ggml_qmatmul CUDA buffer preparation failed");
    }

    const uint8_t* wDev = reinterpret_cast<const uint8_t*>(weights->specialBuffer());

    bool handledByCublas = false;
    if (!exactSerialOrder) {
        NDArray* cacheableWeights = (weights == packedWeights) ? weights : nullptr;
        handledByCublas = tryLaunchQMatMulFp8Blackwell(context, act, cacheableWeights, wDev, result, M, N, K, quantType, stream, capturing);
        if (!handledByCublas) {
            handledByCublas = tryLaunchQMatMulInt8MmaMmvq(context, act, wDev, result, M, N, K, quantType, stream);
        }
        if (!handledByCublas) {
            handledByCublas = tryLaunchQMatMulCublas(context, act, wDev, result, M, N, K, quantType, stream, capturing);
        }
    }
    if (!handledByCublas) {
        BUILD_DOUBLE_SELECTOR(act->dataType(), result->dataType(), launchQMatMul,
                              (act, wDev, result, M, N, K, quantType, dims, *stream, exactSerialOrder),
                              SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    }

    // Do not publish successful output actuality after a failed launch. In
    // composite replay the next gap op would otherwise report this sticky error.
    if (!capturing) {
        const auto launchError = cudaGetLastError();
        if (launchError != cudaSuccess) {
            int device = -1;
            cudaGetDevice(&device);
            unsigned int streamFlags = 0;
            const auto streamStatus = cudaStreamGetFlags(*stream, &streamFlags);
            std::string detail = "ggml_qmatmul CUDA launch failed: device=" + std::to_string(device) +
                " contextDevice=" + std::to_string(context->getDeviceID()) +
                " stream=" + std::to_string(reinterpret_cast<uintptr_t>(*stream)) +
                " streamStatus=" + cudaGetErrorString(streamStatus) +
                " error=" + cudaGetErrorString(launchError);
            THROW_EXCEPTION(detail.c_str());
        }
    }
    NDArray::registerSpecialUse({result}, {act, weights});
    if (result != output) {
        output->assign(result);
        MmulHelper::deleteTemporary(result);
    }
    if (act != activations) MmulHelper::deleteTemporary(act);
    if (weights != packedWeights) MmulHelper::deleteTemporary(weights);
}

bool ggmlCanOfferActMulMxfp8Prologue(sd::LaunchContext* context,
                                     sd::NDArray* gate,
                                     sd::NDArray* up,
                                     sd::NDArray* deferredOutput,
                                     GgmlPendingActMulKind kind) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    static const bool kDiagActMul = []() {
        const char* v = std::getenv("ND4J_GGML_ACTMUL_DIAG");
        return v != nullptr && v[0] == '1';
    }();
    auto reject = [&](const char* why) -> bool {
        if (kDiagActMul) {
            static int printed = 0;
            if (printed < 16) {
                ++printed;
                fprintf(stderr, "[ACTMUL_OFFER_DIAG] reject=%s g=%p u=%p o=%p\n",
                        why, (void*)gate, (void*)up, (void*)deferredOutput);
            }
        }
        return false;
    };
    if (kind == GgmlPendingActMulKind::NONE || context == nullptr ||
        gate == nullptr || up == nullptr || deferredOutput == nullptr) {
        return reject("null_or_none");
    }
    if (!qmatmulFuseActMulEnabled() || !qmatmulFp8PrefillEnabled() || qmatmulMxfp8PrefillMode() == 0) {
        return reject("flags_disabled");
    }
    if (!sd::Environment::getInstance().cublasTf32Enabled() ||
        sd::blasDelegationOff() || !sd::Environment::getInstance().isEnableBlas() || !sd::env_helpersAllowed()) {
        return reject("blas_env");
    }
    if (CublasHelper::inDeterministicWindow() || zluda::isZludaRuntimeAvailable()) {
        return reject("det_or_zluda");
    }
    const DataType dt = gate->dataType();
    if ((dt != DataType::HALF && dt != DataType::BFLOAT16) ||
        up->dataType() != dt || deferredOutput->dataType() != dt) {
        return reject("dtype");
    }
    const int device = context->getDeviceID();
    if (!qmatmulDeviceSupportsFp8(device) || MmulHelper::ltMatmulMxfp8KnownUnsupported(device, dt)) {
        return reject("device_fp8");
    }
    if (gate->isEmpty() || up->isEmpty() || deferredOutput->isEmpty() ||
        !gate->isSameShape(up) || !gate->isSameShape(deferredOutput) || gate->rankOf() < 2) {
        return reject("shape");
    }
    if (!kernelspec::VendorTensorLayout::fromShapeInfo(gate->shapeInfo()).isDenseC() ||
        !kernelspec::VendorTensorLayout::fromShapeInfo(up->shapeInfo()).isDenseC() ||
        !kernelspec::VendorTensorLayout::fromShapeInfo(deferredOutput->shapeInfo()).isDenseC()) {
        return reject("layout");
    }
    if (deferredOutput->dataBuffer() == nullptr) {
        return reject("out_db_null");
    }
    const uintptr_t gateAddr = reinterpret_cast<uintptr_t>(gate->specialBuffer());
    const uintptr_t upAddr = reinterpret_cast<uintptr_t>(up->specialBuffer());
    const uintptr_t outAddr = reinterpret_cast<uintptr_t>(deferredOutput->specialBuffer());
    const size_t tensorBytes = static_cast<size_t>(gate->lengthOf()) * static_cast<size_t>(gate->sizeOfT());
    auto safeAliasOrDisjoint = [&](uintptr_t a, uintptr_t b) -> bool {
        if (a == b) return true;
        return (a > b) ? ((a - b) >= tensorBytes) : ((b - a) >= tensorBytes);
    };
    if (!safeAliasOrDisjoint(outAddr, gateAddr) || !safeAliasOrDisjoint(outAddr, upAddr)) {
        return reject("overlap");
    }
    const LongType K = gate->sizeAt(-1);
    const LongType M = (K > 0) ? (gate->lengthOf() / K) : 0;
    if (M < 16 || (K & 255) != 0) {
        return reject("mk_bounds");
    }
    auto* stream = context->getCudaStream();
    if (stream == nullptr || DebugHelper::streamIsBeingCaptured(stream)) {
        return reject("stream_capture");
    }
    if ((reinterpret_cast<uintptr_t>(gate->specialBuffer()) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(up->specialBuffer()) & 15u) != 0u) {
        return reject("align16");
    }
    return true;
#else
    (void)context; (void)gate; (void)up; (void)deferredOutput; (void)kind;
    return false;
#endif
}

void ggmlSetPendingActMulPrologue(sd::LaunchContext* context,
                                  sd::NDArray* gate,
                                  sd::NDArray* up,
                                  sd::NDArray* deferredOutput,
                                  GgmlPendingActMulKind kind) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    if (tl_ggmlPendingActMul.active) {
        ggmlFlushPendingActMulPrologue();
    }
    tl_ggmlPendingActMul.active = true;
    tl_ggmlPendingActMul.context = context;
    tl_ggmlPendingActMul.gate = gate;
    tl_ggmlPendingActMul.up = up;
    tl_ggmlPendingActMul.deferredOutput = deferredOutput;
    tl_ggmlPendingActMul.kind = kind;
#else
    (void)context; (void)gate; (void)up; (void)deferredOutput; (void)kind;
#endif
}

void ggmlFlushPendingActMulPrologue() {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    if (!tl_ggmlPendingActMul.active) return;
    const GgmlPendingActMulState st = tl_ggmlPendingActMul;
    tl_ggmlPendingActMul = GgmlPendingActMulState{};
    materializePendingActMul_(st);
#endif
}

bool ggmlHasPendingActMulPrologue() {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    return tl_ggmlPendingActMul.active;
#else
    return false;
#endif
}

void ggmlFlushPendingActMulIfUnsafeForSlot(sd::NDArray* const* inputs,
                                           int numInputs,
                                           sd::NDArray* const* outputs,
                                           int numOutputs) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    if (!tl_ggmlPendingActMul.active) return;

    auto arraysMayOverlap = [](sd::NDArray* a, sd::NDArray* b) -> bool {
        if (a == nullptr || b == nullptr) return true;
        if (a == b) return true;
        if (a->dataBuffer() != nullptr && b->dataBuffer() != nullptr && a->dataBuffer() == b->dataBuffer()) {
            return true;
        }
        const void* aSp = a->specialBuffer();
        const void* bSp = b->specialBuffer();
        if (aSp != nullptr && bSp != nullptr) {
            const uintptr_t a0 = reinterpret_cast<uintptr_t>(aSp);
            const uintptr_t b0 = reinterpret_cast<uintptr_t>(bSp);
            const size_t aBytes = static_cast<size_t>(a->lengthOf()) * static_cast<size_t>(a->sizeOfT());
            const size_t bBytes = static_cast<size_t>(b->lengthOf()) * static_cast<size_t>(b->sizeOfT());
            const uintptr_t a1 = a0 + (aBytes > 0 ? aBytes : 1u);
            const uintptr_t b1 = b0 + (bBytes > 0 ? bBytes : 1u);
            if (a0 < b1 && b0 < a1) return true;
        }
        return false;
    };

    sd::NDArray* deferredOut = tl_ggmlPendingActMul.deferredOutput;
    sd::NDArray* gate = tl_ggmlPendingActMul.gate;
    sd::NDArray* up = tl_ggmlPendingActMul.up;

    if (numInputs > 0 && inputs == nullptr) {
        ggmlFlushPendingActMulPrologue();
        return;
    }
    for (int i = 0; i < numInputs; ++i) {
        if (arraysMayOverlap(inputs[i], deferredOut)) {
            ggmlFlushPendingActMulPrologue();
            return;
        }
    }
    if (numOutputs > 0 && outputs == nullptr) {
        ggmlFlushPendingActMulPrologue();
        return;
    }
    for (int j = 0; j < numOutputs; ++j) {
        sd::NDArray* out = outputs[j];
        if (out == nullptr || out->specialBuffer() == nullptr ||
            arraysMayOverlap(out, gate) || arraysMayOverlap(out, up) || arraysMayOverlap(out, deferredOut)) {
            ggmlFlushPendingActMulPrologue();
            return;
        }
    }
#else
    (void)inputs; (void)numInputs; (void)outputs; (void)numOutputs;
#endif
}

// ggmlQMatMulBytesPerBlock and ggmlQMatMulElemsPerBlock are declared as
// static SD_INLINE in ggml_qmatmul.h — each TU gets its own inline copy.
// No redefinition needed here.

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_ggml_qmatmul)
