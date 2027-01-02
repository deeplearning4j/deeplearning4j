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

#include <ops/declarable/helpers/activation_mul.h>
#include <ops/declarable/helpers/modelopt_linear.h>
#include <array/NDArray.h>
#include <helpers/DebugHelper.h>
#include <graph/gpu/CapturedDeviceScratch.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <math/KernelMathConstants.h>
#include <ops/ops.h>

#include <algorithm>
#include <cstdint>

#include "execution/cuda/LaunchDims.h"

namespace sd {
namespace ops {
namespace helpers {

// Stack-free equivalent of shape::subArrayIndex(maxIdx, maxShapeInfo, minShapeInfo):
// avoids allocating two LongType[SD_MAX_RANK] arrays (512B local-memory spill per thread).
static SD_DEVICE SD_INLINE LongType activationMulBroadcastOffset(
    const LongType maxIdx, const LongType* maxShapeInfo, const LongType* minShapeInfo) {
    const int maxRank = shape::rank(maxShapeInfo);
    const int minRank = shape::rank(minShapeInfo);
    if (minRank == 0) return 0;
    const LongType* maxShape = shape::shapeOf(maxShapeInfo);
    const LongType* minShape = shape::shapeOf(minShapeInfo);
    const LongType* minStride = shape::stride(minShapeInfo);
    const int lead = maxRank - minRank;
    const int stop = lead > 0 ? lead : 0;
    LongType rem = maxIdx;
    LongType offset = 0;
    for (int d = maxRank - 1; d >= stop; --d) {
        const LongType maxDim = maxShape[d];
        LongType c = 0;
        if (maxDim > 1) {
            c = rem % maxDim;
            rem /= maxDim;
        }
        const int md = d - lead;
        if (md >= 0 && md < minRank) {
            const LongType minDim = minShape[md];
            const LongType mc = (minDim > 0) ? (minDim == 1 ? 0 : (c < minDim ? c : c % minDim)) : c;
            offset += mc * minStride[md];
        }
    }
    return offset;
}

// ─── SiLU and Mul (SwiGLU) CUDA kernel ──────────────────────────────────────


#if NOT_EXCLUDED(OP_swish_mul) || NOT_EXCLUDED(OP_silu_and_mul) || NOT_EXCLUDED(OP_fused_rms_norm_swiglu) || \
    NOT_EXCLUDED(OP_fused_gemm_swiglu)
template <typename X, typename Y, typename Z>
static SD_KERNEL void siluAndMulKernel(const X* gate, const Y* up, Z* output,
                                       const LongType* gateShape, const LongType* upShape,
                                       const LongType* outShape, const LongType len,
                                       const bool contiguous) {
    using ComputeT = typename sd::math::promote_type3<X, Y, Z>::type;
    using AccT = typename simdOps::AggregateType<ComputeT>::type;
    const LongType first = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
    if (contiguous) {
        for (LongType i = first; i < len; i += stride) {
            const X silu = simdOps::Swish<X>::op(gate[i], nullptr);
            const AccT u = static_cast<AccT>(up[i]);
            output[i] = static_cast<Z>(static_cast<AccT>(silu) * u);
        }
        return;
    }
    for (LongType i = first; i < len; i += stride) {
        const auto gOffset = activationMulBroadcastOffset(i, outShape, gateShape);
        const auto uOffset = activationMulBroadcastOffset(i, outShape, upShape);
        const auto zOffset = activationMulBroadcastOffset(i, outShape, outShape);
        const X silu = simdOps::Swish<X>::op(gate[gOffset], nullptr);
        const AccT u = static_cast<AccT>(up[uOffset]);
        output[zOffset] = static_cast<Z>(static_cast<AccT>(silu) * u);
    }
}

template <typename X, typename Y, typename Z>
static SD_KERNEL void siluAndMulRowStridedKernel(const X* __restrict__ gate, const Y* __restrict__ up,
                                                 Z* __restrict__ output,
                                                 const LongType rows, const LongType cols,
                                                 const LongType gateRowStride, const LongType upRowStride,
                                                 const LongType outRowStride, const LongType blocksPerRow) {
    using ComputeT = typename sd::math::promote_type3<X, Y, Z>::type;
    using AccT = typename simdOps::AggregateType<ComputeT>::type;
    const LongType colTile = static_cast<LongType>(blockIdx.x) % blocksPerRow;
    const LongType rowStart = static_cast<LongType>(blockIdx.x) / blocksPerRow;
    const LongType rowStep = static_cast<LongType>(gridDim.x) / blocksPerRow;
    const LongType colStart = colTile * static_cast<LongType>(blockDim.x) + static_cast<LongType>(threadIdx.x);
    const LongType colStep = blocksPerRow * static_cast<LongType>(blockDim.x);
    for (LongType r = rowStart; r < rows; r += rowStep) {
        const X* __restrict__ gRow = gate + r * gateRowStride;
        const Y* __restrict__ uRow = up + r * upRowStride;
        Z* __restrict__ zRow = output + r * outRowStride;
        for (LongType c = colStart; c < cols; c += colStep) {
            const X silu = simdOps::Swish<X>::op(gRow[c], nullptr);
            const AccT u = static_cast<AccT>(uRow[c]);
            zRow[c] = static_cast<Z>(static_cast<AccT>(silu) * u);
        }
    }
}

template <typename T>
SD_DEVICE SD_INLINE void actMulLoad4(const T* __restrict__ ptr, T (&vals)[4]) {
    if constexpr (std::is_same<T, float>::value) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(ptr));
        vals[0] = v.x; vals[1] = v.y; vals[2] = v.z; vals[3] = v.w;
    } else if constexpr (sizeof(T) == 2) {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(ptr));
        memcpy(vals, &v, 8);
    } else {
        vals[0] = ptr[0]; vals[1] = ptr[1]; vals[2] = ptr[2]; vals[3] = ptr[3];
    }
}

template <typename Z>
SD_DEVICE SD_INLINE void actMulStore4(Z* __restrict__ ptr, const Z (&vals)[4]) {
    if constexpr (std::is_same<Z, float>::value) {
        *reinterpret_cast<float4*>(ptr) = make_float4(vals[0], vals[1], vals[2], vals[3]);
    } else if constexpr (sizeof(Z) == 2) {
        uint2 packed;
        memcpy(&packed, vals, 8);
        *reinterpret_cast<uint2*>(ptr) = packed;
    } else {
        ptr[0] = vals[0]; ptr[1] = vals[1]; ptr[2] = vals[2]; ptr[3] = vals[3];
    }
}

template <typename T>
SD_DEVICE SD_INLINE void actMulLoad8(const T* __restrict__ ptr, T (&vals)[8]) {
    static_assert(sizeof(T) == 2, "actMulLoad8 requires 16-bit elements");
    const uint4 v = __ldcs(reinterpret_cast<const uint4*>(ptr));
    memcpy(vals, &v, 16);
}

template <typename Z>
SD_DEVICE SD_INLINE uint32_t actMulPackPair16FromFloat(float loF, float hiF) {
    static_assert(sizeof(Z) == 2, "actMulPackPair16FromFloat requires 16-bit elements");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#if defined(HAS_BFLOAT16)
    if constexpr (std::is_same<Z, bfloat16>::value) {
        uint32_t out;
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(loF), "f"(hiF));
        return out;
    }
#endif
#if defined(HAS_FLOAT16)
    if constexpr (std::is_same<Z, float16>::value) {
        uint32_t out;
        asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(loF), "f"(hiF));
        return out;
    }
#endif
#endif
    Z pair[2] = {static_cast<Z>(loF), static_cast<Z>(hiF)};
    uint32_t out;
    memcpy(&out, pair, 4);
    return out;
}

template <typename Z>
SD_DEVICE SD_INLINE uint4 actMulPack8FromFloat(const float (&vals)[8]) {
    static_assert(sizeof(Z) == 2, "actMulPack8FromFloat requires 16-bit elements");
    return make_uint4(
        actMulPackPair16FromFloat<Z>(vals[0], vals[1]),
        actMulPackPair16FromFloat<Z>(vals[2], vals[3]),
        actMulPackPair16FromFloat<Z>(vals[4], vals[5]),
        actMulPackPair16FromFloat<Z>(vals[6], vals[7]));
}

template <typename Z>
SD_DEVICE SD_INLINE void actMulStore8FromFloat(Z* __restrict__ ptr, const float (&vals)[8]) {
    static_assert(sizeof(Z) == 2, "actMulStore8FromFloat requires 16-bit elements");
    __stcs(reinterpret_cast<uint4*>(ptr), actMulPack8FromFloat<Z>(vals));
}

template <typename Z>
SD_DEVICE SD_INLINE uint32_t actMulFiniteAbsMaxPair16(uint32_t word, uint32_t curMax) {
    constexpr uint32_t kInfBits = std::is_same<Z, bfloat16>::value ? 0x7F80u : 0x7C00u;
    const uint32_t a0 = word & 0x7FFFu;
    const uint32_t a1 = (word >> 16) & 0x7FFFu;
    if (a0 < kInfBits && a0 > curMax) curMax = a0;
    if (a1 < kInfBits && a1 > curMax) curMax = a1;
    return curMax;
}

template <typename Z>
SD_DEVICE SD_INLINE uint32_t actMulFiniteAbsMaxVec8(uint4 packed, uint32_t curMax) {
    curMax = actMulFiniteAbsMaxPair16<Z>(packed.x, curMax);
    curMax = actMulFiniteAbsMaxPair16<Z>(packed.y, curMax);
    curMax = actMulFiniteAbsMaxPair16<Z>(packed.z, curMax);
    curMax = actMulFiniteAbsMaxPair16<Z>(packed.w, curMax);
    return curMax;
}

template <typename Z>
SD_DEVICE SD_INLINE void actMulEmitBlockAmax16(uint32_t localMaxBits, uint32_t* __restrict__ amaxBitsOut) {
    float localMax = 0.0f;
    if constexpr (std::is_same<Z, bfloat16>::value) {
        localMax = __uint_as_float(localMaxBits << 16);
    } else {
        localMax = __half2float(__ushort_as_half(static_cast<unsigned short>(localMaxBits)));
    }
    const unsigned int mask = 0xFFFFFFFFu;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_down_sync(mask, localMax, offset);
        if (other > localMax) localMax = other;
    }
    __shared__ float warpMax[8];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int numWarps = static_cast<int>(blockDim.x + 31) >> 5;
    if (lane == 0) warpMax[warp] = localMax;
    __syncthreads();
    if (warp == 0) {
        float bMax = (lane < numWarps) ? warpMax[lane] : 0.0f;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other = __shfl_down_sync(mask, bMax, offset);
            if (other > bMax) bMax = other;
        }
        if (lane == 0 && bMax > 0.0f) {
            atomicMax(amaxBitsOut, __float_as_uint(bMax));
        }
    }
}

template <typename Z>
SD_DEVICE SD_INLINE void actMulStore8(Z* __restrict__ ptr, const Z (&vals)[8]) {
    static_assert(sizeof(Z) == 2, "actMulStore8 requires 16-bit elements");
    uint4 packed;
    memcpy(&packed, vals, 16);
    __stcs(reinterpret_cast<uint4*>(ptr), packed);
}

// Bit-exact storage-rounded SiLU(g) returned in float: replaces 8-instruction branchy
// software bfloat16::operator=(float) with single-instruction hardware cvt.rn.{bf16,f16}.f32.
template <typename T>
SD_DEVICE SD_INLINE float actMulSwishStorageFloat(T g) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#if defined(HAS_BFLOAT16)
    if constexpr (std::is_same<T, bfloat16>::value) {
        const float x = static_cast<float>(g);
        const float s = x * (1.0f / (1.0f + sd::math::sd_exp<float, float>(-x)));
        uint16_t raw;
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(raw) : "f"(s));
        return __uint_as_float(static_cast<uint32_t>(raw) << 16);
    }
#endif
#if defined(HAS_FLOAT16)
    if constexpr (std::is_same<T, float16>::value) {
        const float x = static_cast<float>(g);
        const float s = x * (1.0f / (1.0f + sd::math::sd_exp<float, float>(-x)));
        uint16_t raw;
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(raw) : "f"(s));
        return __half2float(__ushort_as_half(raw));
    }
#endif
#endif
    return static_cast<float>(simdOps::Swish<T>::op(g, nullptr));
}

// Flat 1D contiguous 128-bit vec8 kernel for 16-bit types (BF16/FP16): 8 elements per thread
// per uint4 __ldcs load, hardware cvt.rn.{bf16,f16}.f32 SiLU storage round, and PTX cvt.rn.{bf16x2,f16x2}.f32 __stcs store.
template <typename T, bool kEmitAmax = false>
static SD_KERNEL __launch_bounds__(256, 6) void siluAndMulContigVec8Kernel(
    const T* __restrict__ gate, const T* __restrict__ up, T* __restrict__ output,
    const LongType vec8Len, uint32_t* __restrict__ amaxBitsOut = nullptr) {
    using AccT = typename simdOps::AggregateType<T>::type;
    const LongType first = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
    uint32_t localMaxBits = 0u;
    for (LongType i = first; i < vec8Len; i += stride) {
        const LongType base = i << 3;
        T g8[8], u8[8];
        actMulLoad8<T>(gate + base, g8);
        actMulLoad8<T>(up + base, u8);
        if constexpr (std::is_same<AccT, float>::value) {
            float o8[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                o8[k] = actMulSwishStorageFloat<T>(g8[k]) * static_cast<float>(u8[k]);
            }
            const uint4 packed = actMulPack8FromFloat<T>(o8);
            __stcs(reinterpret_cast<uint4*>(output + base), packed);
            if constexpr (kEmitAmax) {
                localMaxBits = actMulFiniteAbsMaxVec8<T>(packed, localMaxBits);
            }
        } else {
            T o8[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const T silu = simdOps::Swish<T>::op(g8[k], nullptr);
                o8[k] = static_cast<T>(static_cast<AccT>(silu) * static_cast<AccT>(u8[k]));
            }
            actMulStore8<T>(output + base, o8);
        }
    }
    if constexpr (kEmitAmax) {
        actMulEmitBlockAmax16<T>(localMaxBits, amaxBitsOut);
    }
}

// Flat 1D row-strided 128-bit vec8 kernel for 16-bit fused [M, 2*N] gate/up half-slices:
// 128-bit uint4 __ldcs/__stcs + hardware cvt.rn.{bf16,f16}.f32 SiLU + 32-bit div/mod index math.
template <typename T, bool kEmitAmax = false>
static SD_KERNEL __launch_bounds__(256, 6) void siluAndMulRowStridedVec8Kernel(
    const T* __restrict__ gate, const T* __restrict__ up, T* __restrict__ output,
    const LongType rows, const LongType colsVec8,
    const LongType gateRowStride, const LongType upRowStride, const LongType outRowStride,
    uint32_t* __restrict__ amaxBitsOut = nullptr) {
    using AccT = typename simdOps::AggregateType<T>::type;
    uint32_t localMaxBits = 0u;
    if (gridDim.y > 1 || rows >= 192) {
        // Zero-division 2D-tiled row-persistent path for prefill: gridDim.x blocks cooperate
        // across wide rows (e.g. Muse colsVec8=2048) while gridDim.y covers rows with zero empty blocks.
        const LongType tid = static_cast<LongType>(threadIdx.x);
        const LongType bd = static_cast<LongType>(blockDim.x);
        const LongType colStart = static_cast<LongType>(blockIdx.x) * bd + tid;
        const LongType colStep = static_cast<LongType>(gridDim.x) * bd;
        const LongType rowStart = (gridDim.y > 1) ? static_cast<LongType>(blockIdx.y) : static_cast<LongType>(blockIdx.x);
        const LongType rowStep = (gridDim.y > 1) ? static_cast<LongType>(gridDim.y) : static_cast<LongType>(gridDim.x);
        const LongType cStart = (gridDim.y > 1) ? colStart : tid;
        const LongType cStep = (gridDim.y > 1) ? colStep : bd;
        for (LongType r = rowStart; r < rows; r += rowStep) {
            const T* gRow = gate + r * gateRowStride;
            const T* uRow = up + r * upRowStride;
            T* oRow = output + r * outRowStride;
            for (LongType c = cStart; c < colsVec8; c += cStep) {
                const LongType b0 = c << 3;
                T g8[8], u8[8];
                actMulLoad8<T>(gRow + b0, g8);
                actMulLoad8<T>(uRow + b0, u8);
                if constexpr (std::is_same<AccT, float>::value) {
                    float o8[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        o8[k] = actMulSwishStorageFloat<T>(g8[k]) * static_cast<float>(u8[k]);
                    }
                    const uint4 packed = actMulPack8FromFloat<T>(o8);
                    __stcs(reinterpret_cast<uint4*>(oRow + b0), packed);
                    if constexpr (kEmitAmax) {
                        localMaxBits = actMulFiniteAbsMaxVec8<T>(packed, localMaxBits);
                    }
                } else {
                    T o8[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const T silu = simdOps::Swish<T>::op(g8[k], nullptr);
                        o8[k] = static_cast<T>(static_cast<AccT>(silu) * static_cast<AccT>(u8[k]));
                    }
                    actMulStore8<T>(oRow + b0, o8);
                }
            }
        }
    } else {
        const LongType totalVecs = rows * colsVec8;
        const LongType first = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
        const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
        const bool useU32 = (totalVecs <= 0x7FFFFFFFLL) && (colsVec8 <= 0x7FFFFFFFLL);
        const uint32_t cv32 = static_cast<uint32_t>(colsVec8);
        for (LongType idx = first; idx < totalVecs; idx += stride) {
            LongType r, c;
            if (useU32) {
                const uint32_t u = static_cast<uint32_t>(idx);
                const uint32_t ru = u / cv32;
                r = static_cast<LongType>(ru);
                c = static_cast<LongType>(u - ru * cv32) << 3;
            } else {
                r = idx / colsVec8;
                c = (idx - r * colsVec8) << 3;
            }
            T g8[8];
            T u8[8];
            actMulLoad8<T>(gate + r * gateRowStride + c, g8);
            actMulLoad8<T>(up + r * upRowStride + c, u8);
            if constexpr (std::is_same<AccT, float>::value) {
                float o8[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    o8[k] = actMulSwishStorageFloat<T>(g8[k]) * static_cast<float>(u8[k]);
                }
                const uint4 packed = actMulPack8FromFloat<T>(o8);
                __stcs(reinterpret_cast<uint4*>(output + r * outRowStride + c), packed);
                if constexpr (kEmitAmax) {
                    localMaxBits = actMulFiniteAbsMaxVec8<T>(packed, localMaxBits);
                }
            } else {
                T o8[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const T silu = simdOps::Swish<T>::op(g8[k], nullptr);
                    o8[k] = static_cast<T>(static_cast<AccT>(silu) * static_cast<AccT>(u8[k]));
                }
                actMulStore8<T>(output + r * outRowStride + c, o8);
            }
        }
    }
    if constexpr (kEmitAmax) {
        actMulEmitBlockAmax16<T>(localMaxBits, amaxBitsOut);
    }
}

// Flat 1D contiguous vec4 kernel: 4 elements per thread via __ldg + register-only
// memcpy unpack/pack (zero local-memory spills, zero 2D tail idle threads, 4 CTAs/SM),
// 2x unrolled on FP32 to keep two 128-bit float4 pairs in flight per thread.
template <typename T>
static SD_KERNEL __launch_bounds__(256, 4) void siluAndMulContigVec4Kernel(
    const T* __restrict__ gate, const T* __restrict__ up, T* __restrict__ output,
    const LongType vecLen) {
    using AccT = typename simdOps::AggregateType<T>::type;
    const LongType first = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
    if constexpr (std::is_same<T, float>::value) {
        LongType i = first;
        for (; i + stride < vecLen; i += stride * 2) {
            const LongType b0 = i << 2;
            const LongType b1 = (i + stride) << 2;
            T g0[4], u0[4], o0[4];
            T g1[4], u1[4], o1[4];
            actMulLoad4<T>(gate + b0, g0);
            actMulLoad4<T>(up + b0, u0);
            actMulLoad4<T>(gate + b1, g1);
            actMulLoad4<T>(up + b1, u1);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const T silu0 = simdOps::Swish<T>::op(g0[k], nullptr);
                o0[k] = static_cast<T>(static_cast<AccT>(silu0) * static_cast<AccT>(u0[k]));
                const T silu1 = simdOps::Swish<T>::op(g1[k], nullptr);
                o1[k] = static_cast<T>(static_cast<AccT>(silu1) * static_cast<AccT>(u1[k]));
            }
            actMulStore4<T>(output + b0, o0);
            actMulStore4<T>(output + b1, o1);
        }
        for (; i < vecLen; i += stride) {
            const LongType base = i << 2;
            T g4[4], u4[4], o4[4];
            actMulLoad4<T>(gate + base, g4);
            actMulLoad4<T>(up + base, u4);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const T silu = simdOps::Swish<T>::op(g4[k], nullptr);
                o4[k] = static_cast<T>(static_cast<AccT>(silu) * static_cast<AccT>(u4[k]));
            }
            actMulStore4<T>(output + base, o4);
        }
        return;
    }
    for (LongType i = first; i < vecLen; i += stride) {
        const LongType base = i << 2;
        T g4[4];
        T u4[4];
        T o4[4];
        actMulLoad4<T>(gate + base, g4);
        actMulLoad4<T>(up + base, u4);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const T silu = simdOps::Swish<T>::op(g4[k], nullptr);
            o4[k] = static_cast<T>(static_cast<AccT>(silu) * static_cast<AccT>(u4[k]));
        }
        actMulStore4<T>(output + base, o4);
    }
}

// Flat 1D row-strided vec4 kernel (e.g. fused [M, 2*N] gate/up half-slices):
// maps threads linearly across rows * colsVec4 so non-power-of-two column counts
// never leave tail blocks idle, with register-only 4-element __ldg loads/stores.
template <typename T>
static SD_KERNEL __launch_bounds__(256, 4) void siluAndMulRowStridedVecKernel(
    const T* __restrict__ gate, const T* __restrict__ up, T* __restrict__ output,
    const LongType rows, const LongType colsVec4,
    const LongType gateRowStride, const LongType upRowStride, const LongType outRowStride) {
    using AccT = typename simdOps::AggregateType<T>::type;
    const LongType totalVecs = rows * colsVec4;
    const LongType first = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
    for (LongType idx = first; idx < totalVecs; idx += stride) {
        const LongType r = idx / colsVec4;
        const LongType c = (idx - r * colsVec4) << 2;
        T g4[4];
        T u4[4];
        T o4[4];
        actMulLoad4<T>(gate + r * gateRowStride + c, g4);
        actMulLoad4<T>(up + r * upRowStride + c, u4);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const T silu = simdOps::Swish<T>::op(g4[k], nullptr);
            o4[k] = static_cast<T>(static_cast<AccT>(silu) * static_cast<AccT>(u4[k]));
        }
        actMulStore4<T>(output + r * outRowStride + c, o4);
    }
}

static bool hasUniformRowStride(const LongType* shapeInfo, LongType& rowStride) {
    const int rank = shape::rank(shapeInfo);
    if (rank < 1) return false;
    const LongType* sh = shape::shapeOf(shapeInfo);
    const LongType* st = shape::stride(shapeInfo);
    if (sh[rank - 1] <= 0 || st[rank - 1] != 1) return false;
    if (rank == 1) {
        rowStride = 0;
        return true;
    }
    rowStride = st[rank - 2];
    for (int d = rank - 3; d >= 0; --d) {
        if (sh[d] > 1 && st[d] != sh[d + 1] * st[d + 1]) {
            return false;
        }
    }
    return true;
}

template <typename X, typename Y, typename Z>
static void siluAndMulLauncher(NDArray* gate, NDArray* up, NDArray* output, LaunchContext* context) {
    auto stream = context->getCudaStream();
    const bool sameShape = gate->isSameShape(output) && up->isSameShape(output);
    LongType gRowStride = 0, uRowStride = 0, zRowStride = 0;
    if (sameShape &&
        hasUniformRowStride(gate->shapeInfo(), gRowStride) &&
        hasUniformRowStride(up->shapeInfo(), uRowStride) &&
        hasUniformRowStride(output->shapeInfo(), zRowStride)) {
        const auto dims = getLaunchDims("silu_and_mul");
        if (dims.x == 0 || dims.y == 0 || dims.y > 1024)
            THROW_EXCEPTION("siluAndMul: invalid silu_and_mul launch dimensions");
        const int rank = output->rankOf();
        const LongType cols = output->sizeAt(rank - 1);
        const LongType rows = output->lengthOf() / cols;
        const auto* gPtr = reinterpret_cast<const X*>(gate->specialBuffer());
        const auto* uPtr = reinterpret_cast<const Y*>(up->specialBuffer());
        auto* zPtr = reinterpret_cast<Z*>(output->specialBuffer());
        const bool aliased = (static_cast<const void*>(gPtr) == static_cast<const void*>(zPtr)) ||
                             (static_cast<const void*>(uPtr) == static_cast<const void*>(zPtr));
        if (!aliased) {
            if constexpr (std::is_same<X, Y>::value && std::is_same<X, Z>::value &&
                          (sizeof(X) == 2 || sizeof(X) == 4)) {
                if constexpr (sizeof(X) == 2) {
                    const bool aligned8 = (dims.y <= 256) &&
                                          ((cols & 7) == 0) &&
                                          (rows <= 1 || (((gRowStride & 7) == 0) && ((uRowStride & 7) == 0) &&
                                                         ((zRowStride & 7) == 0))) &&
                                          ((reinterpret_cast<uintptr_t>(gPtr) & 15u) == 0u) &&
                                          ((reinterpret_cast<uintptr_t>(uPtr) & 15u) == 0u) &&
                                          ((reinterpret_cast<uintptr_t>(zPtr) & 15u) == 0u);
                    if (aligned8) {
                        const LongType colsVec8 = cols >> 3;
                        const LongType totalVec8 = rows * colsVec8;
                        const LongType neededBlocks = (totalVec8 + dims.y - 1) / dims.y;
                        const unsigned int grid = static_cast<unsigned int>(
                            std::min<LongType>(static_cast<LongType>(dims.x), std::max<LongType>(1, neededBlocks)));
                        const bool fullyContig =
                            (rows <= 1) || (gRowStride == cols && uRowStride == cols && zRowStride == cols);
                        uint32_t* preAmaxPtr = nullptr;
#if NOT_EXCLUDED(OP_modelopt_nvfp4_linear) || NOT_EXCLUDED(OP_modelopt_fp8_linear)
                        if constexpr (std::is_same<X, bfloat16>::value || std::is_same<X, float16>::value) {
                            preAmaxPtr = modelOptClaimPrecomputedAmaxWriter(output, stream);
                        }
#endif
                        if (fullyContig) {
                            if (preAmaxPtr != nullptr) {
                                siluAndMulContigVec8Kernel<X, true><<<grid, dims.y, 0, *stream>>>(
                                    gPtr, uPtr, zPtr, totalVec8, preAmaxPtr);
                            } else {
                                siluAndMulContigVec8Kernel<X, false><<<grid, dims.y, 0, *stream>>>(
                                    gPtr, uPtr, zPtr, totalVec8);
                            }
                            if (!DebugHelper::streamIsBeingCaptured(stream))
                                DebugHelper::checkGlobalErrorCode("siluAndMulContigVec8Kernel failed");
                        } else {
                            if (rows >= 64 && colsVec8 >= dims.y) {
                                const unsigned int blocksPerRow = static_cast<unsigned int>(
                                    std::min<LongType>(8, (colsVec8 + dims.y - 1) / dims.y));
                                const unsigned int rowGrid = static_cast<unsigned int>(
                                    std::min<LongType>(rows, 4096));
                                const dim3 grid2d(blocksPerRow, rowGrid, 1u);
                                if (preAmaxPtr != nullptr) {
                                    siluAndMulRowStridedVec8Kernel<X, true><<<grid2d, dims.y, 0, *stream>>>(
                                        gPtr, uPtr, zPtr, rows, colsVec8, gRowStride, uRowStride, zRowStride, preAmaxPtr);
                                } else {
                                    siluAndMulRowStridedVec8Kernel<X, false><<<grid2d, dims.y, 0, *stream>>>(
                                        gPtr, uPtr, zPtr, rows, colsVec8, gRowStride, uRowStride, zRowStride);
                                }
                            } else {
                                if (preAmaxPtr != nullptr) {
                                    siluAndMulRowStridedVec8Kernel<X, true><<<grid, dims.y, 0, *stream>>>(
                                        gPtr, uPtr, zPtr, rows, colsVec8, gRowStride, uRowStride, zRowStride, preAmaxPtr);
                                } else {
                                    siluAndMulRowStridedVec8Kernel<X, false><<<grid, dims.y, 0, *stream>>>(
                                        gPtr, uPtr, zPtr, rows, colsVec8, gRowStride, uRowStride, zRowStride);
                                }
                            }
                            if (!DebugHelper::streamIsBeingCaptured(stream))
                                DebugHelper::checkGlobalErrorCode("siluAndMulRowStridedVec8Kernel failed");
                        }
                        return;
                    }
                }
                constexpr size_t VEC4_ALIGN = sizeof(X) * 4;
                const bool aligned = (dims.y <= 256) &&
                                     ((cols & 3) == 0) &&
                                     (rows <= 1 || (((gRowStride & 3) == 0) && ((uRowStride & 3) == 0) &&
                                                    ((zRowStride & 3) == 0))) &&
                                     ((reinterpret_cast<uintptr_t>(gPtr) & (VEC4_ALIGN - 1u)) == 0u) &&
                                     ((reinterpret_cast<uintptr_t>(uPtr) & (VEC4_ALIGN - 1u)) == 0u) &&
                                     ((reinterpret_cast<uintptr_t>(zPtr) & (VEC4_ALIGN - 1u)) == 0u);
                if (aligned) {
                    const LongType colsVec4 = cols >> 2;
                    const LongType totalVecs = rows * colsVec4;
                    const LongType neededBlocks = (totalVecs + dims.y - 1) / dims.y;
                    const unsigned int grid = static_cast<unsigned int>(
                        std::min<LongType>(static_cast<LongType>(dims.x), std::max<LongType>(1, neededBlocks)));
                    const bool fullyContig =
                        (rows <= 1) || (gRowStride == cols && uRowStride == cols && zRowStride == cols);
                    if (fullyContig) {
                        siluAndMulContigVec4Kernel<X><<<grid, dims.y, 0, *stream>>>(
                            gPtr, uPtr, zPtr, totalVecs);
                        if (!DebugHelper::streamIsBeingCaptured(stream))
                            DebugHelper::checkGlobalErrorCode("siluAndMulContigVec4Kernel failed");
                    } else {
                        siluAndMulRowStridedVecKernel<X><<<grid, dims.y, 0, *stream>>>(
                            gPtr, uPtr, zPtr, rows, colsVec4, gRowStride, uRowStride, zRowStride);
                        if (!DebugHelper::streamIsBeingCaptured(stream))
                            DebugHelper::checkGlobalErrorCode("siluAndMulRowStridedVecKernel failed");
                    }
                    return;
                }
            }
            const LongType neededBlocksPerRow = (cols + dims.y - 1) / dims.y;
            const LongType maxGrid = static_cast<LongType>(dims.x);
            LongType blocksPerRow = 1;
            if (rows < maxGrid && neededBlocksPerRow > 1) {
                blocksPerRow = std::min<LongType>(neededBlocksPerRow, std::max<LongType>(1, maxGrid / rows));
            }
            const LongType rowBlocks = std::min<LongType>(rows, std::max<LongType>(1, maxGrid / blocksPerRow));
            const unsigned int grid = static_cast<unsigned int>(rowBlocks * blocksPerRow);
            siluAndMulRowStridedKernel<X, Y, Z><<<grid, dims.y, 0, *stream>>>(
                gPtr, uPtr, zPtr, rows, cols, gRowStride, uRowStride, zRowStride, blocksPerRow);
            if (!DebugHelper::streamIsBeingCaptured(stream))
                DebugHelper::checkGlobalErrorCode("siluAndMulRowStridedKernel failed");
            return;
        }
    }
    // Reuse the framework's elementwise-pair launch policy; no shared scratch.
    const auto dims = getLaunchDims("pairwiseTransforms");
    if (dims.x == 0 || dims.y == 0 || dims.y > 1024)
        THROW_EXCEPTION("siluAndMul: invalid pairwiseTransforms launch dimensions");
    const auto* gateShape = gate->specialShapeInfo();
    const auto* upShape = up->specialShapeInfo();
    const auto* outShape = output->specialShapeInfo();
    const bool contiguous = sameShape &&
        gate->ordering() == 'c' && up->ordering() == 'c' && output->ordering() == 'c' &&
        shape::strideDescendingCAscendingF(gate->shapeInfo()) &&
        shape::strideDescendingCAscendingF(up->shapeInfo()) &&
        shape::strideDescendingCAscendingF(output->shapeInfo());
    siluAndMulKernel<X, Y, Z><<<dims.x, dims.y, 0, *stream>>>(
        reinterpret_cast<const X*>(gate->specialBuffer()),
        reinterpret_cast<const Y*>(up->specialBuffer()),
        reinterpret_cast<Z*>(output->specialBuffer()),
        gateShape, upShape, outShape, output->lengthOf(), contiguous);
    if (!DebugHelper::streamIsBeingCaptured(stream))
        DebugHelper::checkGlobalErrorCode("siluAndMulKernel failed");
}

void siluAndMul(LaunchContext* context, NDArray* gate, NDArray* up, NDArray* output) {
    if (output->isEmpty()) return;
    NDArray::prepareSpecialUse({output}, {gate, up});
    BUILD_TRIPLE_SELECTOR(gate->dataType(), up->dataType(), output->dataType(),
                          siluAndMulLauncher, (gate, up, output, context),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({output}, {gate, up});
}
#endif

#if NOT_EXCLUDED(OP_swish_mul) || NOT_EXCLUDED(OP_fused_rms_norm_swiglu) || NOT_EXCLUDED(OP_fused_gemm_swiglu)
// The gradients may alias gate, up or gradOut element for element: no restrict qualifiers.
template <typename X, typename D>
static SD_KERNEL void siluAndMulBackwardKernel(const X* gate, const X* up, const D* gradOut, X* gradGate, X* gradUp,
                                               const LongType* gateShape, const LongType* upShape,
                                               const LongType* dyShape, const LongType* dGateShape,
                                               const LongType* dUpShape, const LongType len, const bool contiguous) {
    using AccT = typename simdOps::AggregateType<typename sd::math::promote_type<X, D>::type>::type;
    const int rank = shape::rank(dyShape);
    const LongType first = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
    if (contiguous) {
        for (LongType i = first; i < len; i += stride) {
            AccT dGate, dUp;
            siluAndMulBackwardElement<AccT>(static_cast<AccT>(gate[i]), static_cast<AccT>(up[i]),
                                            static_cast<AccT>(gradOut[i]), dGate, dUp);
            gradGate[i] = static_cast<X>(dGate);
            gradUp[i] = static_cast<X>(dUp);
        }
        return;
    }
    const LongType* dyDim = shape::shapeOf(dyShape);
    const LongType* gStr = shape::stride(gateShape);
    const LongType* uStr = shape::stride(upShape);
    const LongType* dyStr = shape::stride(dyShape);
    const LongType* dgStr = shape::stride(dGateShape);
    const LongType* duStr = shape::stride(dUpShape);
    for (LongType i = first; i < len; i += stride) {
        LongType rem = i;
        LongType gOffset = 0, uOffset = 0, dyOffset = 0, dgOffset = 0, duOffset = 0;
        for (int d = rank - 1; d >= 0; --d) {
            const LongType dim = dyDim[d];
            if (dim > 1) {
                const LongType c = rem % dim;
                rem /= dim;
                gOffset += c * gStr[d];
                uOffset += c * uStr[d];
                dyOffset += c * dyStr[d];
                dgOffset += c * dgStr[d];
                duOffset += c * duStr[d];
            }
        }
        AccT dGate, dUp;
        siluAndMulBackwardElement<AccT>(static_cast<AccT>(gate[gOffset]), static_cast<AccT>(up[uOffset]),
                                        static_cast<AccT>(gradOut[dyOffset]), dGate, dUp);
        gradGate[dgOffset] = static_cast<X>(dGate);
        gradUp[duOffset] = static_cast<X>(dUp);
    }
}

static bool siluAndMulBackwardDense(NDArray* array) {
    return array->ordering() == 'c' && shape::strideDescendingCAscendingF(array->shapeInfo());
}

template <typename X, typename D>
static void siluAndMulBackwardLauncher(NDArray* gate, NDArray* up, NDArray* gradOut, NDArray* gradGate,
                                       NDArray* gradUp, LaunchContext* context) {
    auto stream = context->getCudaStream();
    const auto dims = getLaunchDims("pairwiseTransforms");
    if (dims.x == 0 || dims.y == 0 || dims.y > 1024)
        THROW_EXCEPTION("siluAndMulBackward: invalid pairwiseTransforms launch dimensions");
    const bool contiguous = siluAndMulBackwardDense(gate) && siluAndMulBackwardDense(up) &&
                            siluAndMulBackwardDense(gradOut) && siluAndMulBackwardDense(gradGate) &&
                            siluAndMulBackwardDense(gradUp);
    siluAndMulBackwardKernel<X, D><<<dims.x, dims.y, 0, *stream>>>(
        reinterpret_cast<const X*>(gate->specialBuffer()), reinterpret_cast<const X*>(up->specialBuffer()),
        reinterpret_cast<const D*>(gradOut->specialBuffer()), reinterpret_cast<X*>(gradGate->specialBuffer()),
        reinterpret_cast<X*>(gradUp->specialBuffer()), gate->specialShapeInfo(), up->specialShapeInfo(),
        gradOut->specialShapeInfo(), gradGate->specialShapeInfo(), gradUp->specialShapeInfo(), gradOut->lengthOf(),
        contiguous);
    if (!DebugHelper::streamIsBeingCaptured(stream))
        DebugHelper::checkGlobalErrorCode("siluAndMulBackwardKernel failed");
}

void siluAndMulBackward(LaunchContext* context, NDArray* gate, NDArray* up, NDArray* gradOut, NDArray* gradGate,
                        NDArray* gradUp) {
    if (!gate->isSameShape(gradOut) || !up->isSameShape(gradOut) || !gradGate->isSameShape(gradOut) ||
        !gradUp->isSameShape(gradOut))
        THROW_EXCEPTION("siluAndMulBackward: every operand must have gradOut's shape");
    const DataType type = gate->dataType();
    if (up->dataType() != type || gradGate->dataType() != type || gradUp->dataType() != type)
        THROW_EXCEPTION("siluAndMulBackward: gate, up, gradGate and gradUp must share one dtype");
    if (gradOut->isEmpty()) return;
    NDArray::prepareSpecialUse({gradGate, gradUp}, {gate, up, gradOut});
    BUILD_DOUBLE_SELECTOR(type, gradOut->dataType(), siluAndMulBackwardLauncher,
                          (gate, up, gradOut, gradGate, gradUp, context), SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({gradGate, gradUp}, {gate, up, gradOut});
}
#endif

// ─── GELU and Mul (GEGLU) CUDA kernel ───────────────────────────────────────

// Named launch dims of geluAndMul / geluTanhAndMul: registry key "activation_mul" (both kernels grid-stride, so GRID is a real
// cap, default 65535 == the former `if (gridSize > 65535) gridSize = 65535`; BLOCK = threads per block, <= 256 because both
// kernels are compiled with __launch_bounds__(256, 2); SHARED = unused dynamic bytes). Called by the public entries before
// their bracket opens and again by the launchers.
static dim3 activationMulDims(LongType len) {
    const dim3 dims = getGridStrideLaunchDims("activation_mul", len);
    if (dims.y > 256) {
        THROW_EXCEPTION("activation_mul: BLOCK_SIZE_ACTIVATION_MUL must be <= 256 (kernel __launch_bounds__)");
    }
    return dims;
}

// Both GELU variants follow the siluAndMul contract (helpers/activation_mul.h): gate, up and output keep their own
// floating types and layouts (any strides, exact elementwise aliasing), the activation runs in AggregateType<gate type>
// and is rounded to the gate's storage, and the product with up runs at the promoted accumulation type and rounds once
// at the store. Every operand is read before the output is stored.

// gelu(g) = 0.5 * g * (1 + erf(g / sqrt(2)))
template <typename X>
SD_DEVICE SD_INLINE X geluGateValue(const X gate) {
    using AccX = typename simdOps::AggregateType<X>::type;
    const AccX g = static_cast<AccX>(gate);
    return static_cast<X>(static_cast<AccX>(0.5) * g *
                          (static_cast<AccX>(1) +
                           sd::math::sd_erf<AccX, AccX>(g * static_cast<AccX>(0.7071067811865476))));
}

template <typename T>
SD_DEVICE SD_INLINE void geluMulLoad4(const T* __restrict__ ptr, T (&vals)[4]) {
    if constexpr (std::is_same<T, float>::value) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(ptr));
        vals[0] = v.x; vals[1] = v.y; vals[2] = v.z; vals[3] = v.w;
    } else if constexpr (sizeof(T) == 2) {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(ptr));
        memcpy(vals, &v, 8);
    } else {
        vals[0] = ptr[0]; vals[1] = ptr[1]; vals[2] = ptr[2]; vals[3] = ptr[3];
    }
}

template <typename Z>
SD_DEVICE SD_INLINE void geluMulStore4(Z* __restrict__ ptr, const Z (&vals)[4]) {
    if constexpr (std::is_same<Z, float>::value) {
        *reinterpret_cast<float4*>(ptr) = make_float4(vals[0], vals[1], vals[2], vals[3]);
    } else if constexpr (sizeof(Z) == 2) {
        uint2 packed;
        memcpy(&packed, vals, 8);
        *reinterpret_cast<uint2*>(ptr) = packed;
    } else {
        ptr[0] = vals[0]; ptr[1] = vals[1]; ptr[2] = vals[2]; ptr[3] = vals[3];
    }
}

template <typename X, typename Y, typename Z>
static SD_KERNEL __launch_bounds__(256, 4) void geluAndMulKernel(const X* gate, const Y* up, Z* output,
                                        const LongType* gateShape, const LongType* upShape,
                                        const LongType* outShape, const LongType len,
                                        const bool contiguous) {
    using ComputeT = typename sd::math::promote_type3<X, Y, Z>::type;
    using AccT = typename simdOps::AggregateType<ComputeT>::type;
    const LongType first = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;

    if (contiguous) {
        if constexpr ((sizeof(X) == 2 || sizeof(X) == 4) &&
                      (sizeof(Y) == 2 || sizeof(Y) == 4) &&
                      (sizeof(Z) == 2 || sizeof(Z) == 4)) {
            const bool aligned4 =
                ((len & 3) == 0) &&
                ((reinterpret_cast<uintptr_t>(gate) & (sizeof(X) * 4 - 1)) == 0) &&
                ((reinterpret_cast<uintptr_t>(up) & (sizeof(Y) * 4 - 1)) == 0) &&
                ((reinterpret_cast<uintptr_t>(output) & (sizeof(Z) * 4 - 1)) == 0);
            if (aligned4) {
                const LongType vecLen = len >> 2;
                for (LongType i = first; i < vecLen; i += stride) {
                    const LongType base = i << 2;
                    X g4[4];
                    Y u4[4];
                    Z o4[4];
                    geluMulLoad4<X>(gate + base, g4);
                    geluMulLoad4<Y>(up + base, u4);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const X gelu = geluGateValue<X>(g4[k]);
                        o4[k] = static_cast<Z>(static_cast<AccT>(gelu) * static_cast<AccT>(u4[k]));
                    }
                    geluMulStore4<Z>(output + base, o4);
                }
                return;
            }
        }
        for (LongType i = first; i < len; i += stride) {
            const X gelu = geluGateValue<X>(gate[i]);
            const AccT u = static_cast<AccT>(up[i]);
            output[i] = static_cast<Z>(static_cast<AccT>(gelu) * u);
        }
        return;
    }
    for (LongType i = first; i < len; i += stride) {
        const auto gOffset = activationMulBroadcastOffset(i, outShape, gateShape);
        const auto uOffset = activationMulBroadcastOffset(i, outShape, upShape);
        const auto zOffset = activationMulBroadcastOffset(i, outShape, outShape);
        const X gelu = geluGateValue<X>(gate[gOffset]);
        const AccT u = static_cast<AccT>(up[uOffset]);
        output[zOffset] = static_cast<Z>(static_cast<AccT>(gelu) * u);
    }
}

template <typename X, typename Y, typename Z>
static void geluAndMulLauncher(NDArray* gate, NDArray* up, NDArray* output, LaunchContext* context) {
    auto stream = context->getCudaStream();
    const auto len = output->lengthOf();

    const dim3 dims = activationMulDims(len);
    const bool contiguous = gate->isSameShape(output) && up->isSameShape(output) &&
        gate->ordering() == 'c' && up->ordering() == 'c' && output->ordering() == 'c' &&
        shape::strideDescendingCAscendingF(gate->shapeInfo()) &&
        shape::strideDescendingCAscendingF(up->shapeInfo()) &&
        shape::strideDescendingCAscendingF(output->shapeInfo());

    geluAndMulKernel<X, Y, Z><<<dims.x, dims.y, dims.z, *stream>>>(
        reinterpret_cast<const X*>(gate->specialBuffer()), reinterpret_cast<const Y*>(up->specialBuffer()),
        reinterpret_cast<Z*>(output->specialBuffer()), gate->specialShapeInfo(), up->specialShapeInfo(),
        output->specialShapeInfo(), len, contiguous);
    if (!DebugHelper::streamIsBeingCaptured(stream))
        DebugHelper::checkGlobalErrorCode("geluAndMulKernel failed");
}

void geluAndMul(LaunchContext* context, NDArray* gate, NDArray* up, NDArray* output) {
    if (output->isEmpty()) return;
    // The geometry is validated before the bracket opens.
    (void)activationMulDims(output->lengthOf());
    NDArray::prepareSpecialUse({output}, {gate, up});
    BUILD_TRIPLE_SELECTOR(gate->dataType(), up->dataType(), output->dataType(),
                          geluAndMulLauncher, (gate, up, output, context),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({output}, {gate, up});
}

// ─── GELU (tanh approx) and Mul CUDA kernel ─────────────────────────────────

// gelu_tanh(g) = 0.5 * g * (1 + tanh(sqrt(2/pi) * (g + 0.044715 * g^3))). Computed at AggregateType<gate type>, never
// narrowed below it: a DOUBLE gate stays double end to end (the SameDiff VJP differentiates in the graph's own dtype, so
// a float-narrowed forward fails a DOUBLE gradient check against its own finite differences). The constants are the
// double values of KernelMathConstants.h converted once to the accumulation type, as the CPU helper does.
template <typename X>
SD_DEVICE SD_INLINE X geluTanhGateValue(const X gate) {
    using AccX = typename simdOps::AggregateType<X>::type;
    const AccX g = static_cast<AccX>(gate);
    const AccX inner = static_cast<AccX>(math::kernel::kSqrtTwoOverPi) *
                       (g + static_cast<AccX>(math::kernel::kTanhGeluCubic) * g * g * g);
    return static_cast<X>(static_cast<AccX>(0.5) * g *
                          (static_cast<AccX>(1) + sd::math::sd_tanh<AccX, AccX>(inner)));
}

template <typename X, typename Y, typename Z>
static SD_KERNEL __launch_bounds__(256, 6) void geluTanhAndMulContigVec8Kernel(
    const X* __restrict__ gate, const Y* __restrict__ up, Z* __restrict__ output,
    const LongType vecLen) {
    static_assert(sizeof(X) == 2 && sizeof(Y) == 2 && sizeof(Z) == 2,
                  "geluTanhAndMulContigVec8Kernel requires 16-bit elements");
    using ComputeT = typename sd::math::promote_type3<X, Y, Z>::type;
    using AccT = typename simdOps::AggregateType<ComputeT>::type;
    const LongType first = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
    for (LongType i = first; i < vecLen; i += stride) {
        const LongType base = i << 3;
        const uint4 gRaw = __ldcs(reinterpret_cast<const uint4*>(gate + base));
        const uint4 uRaw = __ldcs(reinterpret_cast<const uint4*>(up + base));
        X g8[8];
        Y u8[8];
        memcpy(g8, &gRaw, 16);
        memcpy(u8, &uRaw, 16);
        if constexpr (std::is_same<AccT, float>::value) {
            float o8[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const X gelu = geluTanhGateValue<X>(g8[k]);
                o8[k] = static_cast<float>(gelu) * static_cast<float>(u8[k]);
            }
            actMulStore8FromFloat<Z>(output + base, o8);
        } else {
            Z o8[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const X gelu = geluTanhGateValue<X>(g8[k]);
                o8[k] = static_cast<Z>(static_cast<AccT>(gelu) * static_cast<AccT>(u8[k]));
            }
            uint4 packed;
            memcpy(&packed, o8, 16);
            __stcs(reinterpret_cast<uint4*>(output + base), packed);
        }
    }
}

template <typename X, typename Y, typename Z>
static SD_KERNEL __launch_bounds__(256, 4) void geluTanhAndMulKernel(const X* gate, const Y* up, Z* output,
                                            const LongType* gateShape, const LongType* upShape,
                                            const LongType* outShape, const LongType len,
                                            const bool contiguous) {
    using ComputeT = typename sd::math::promote_type3<X, Y, Z>::type;
    using AccT = typename simdOps::AggregateType<ComputeT>::type;
    const LongType first = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;

    if (contiguous) {
        if constexpr (sizeof(X) == 2 && sizeof(Y) == 2 && sizeof(Z) == 2) {
            const bool aligned8 =
                ((len & 7) == 0) &&
                ((reinterpret_cast<uintptr_t>(gate) & 15u) == 0) &&
                ((reinterpret_cast<uintptr_t>(up) & 15u) == 0) &&
                ((reinterpret_cast<uintptr_t>(output) & 15u) == 0);
            if (aligned8) {
                const LongType vecLen = len >> 3;
                for (LongType i = first; i < vecLen; i += stride) {
                    const LongType base = i << 3;
                    const uint4 gRaw = __ldg(reinterpret_cast<const uint4*>(gate + base));
                    const uint4 uRaw = __ldg(reinterpret_cast<const uint4*>(up + base));
                    X g8[8];
                    Y u8[8];
                    memcpy(g8, &gRaw, 16);
                    memcpy(u8, &uRaw, 16);
                    if constexpr (std::is_same<AccT, float>::value) {
                        float o8[8];
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const X gelu = geluTanhGateValue<X>(g8[k]);
                            o8[k] = static_cast<float>(gelu) * static_cast<float>(u8[k]);
                        }
                        actMulStore8FromFloat<Z>(output + base, o8);
                    } else {
                        Z o8[8];
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const X gelu = geluTanhGateValue<X>(g8[k]);
                            o8[k] = static_cast<Z>(static_cast<AccT>(gelu) * static_cast<AccT>(u8[k]));
                        }
                        uint4 packed;
                        memcpy(&packed, o8, 16);
                        *reinterpret_cast<uint4*>(output + base) = packed;
                    }
                }
                return;
            }
        }
        if constexpr ((sizeof(X) == 2 || sizeof(X) == 4) &&
                      (sizeof(Y) == 2 || sizeof(Y) == 4) &&
                      (sizeof(Z) == 2 || sizeof(Z) == 4)) {
            const bool aligned4 =
                ((len & 3) == 0) &&
                ((reinterpret_cast<uintptr_t>(gate) & (sizeof(X) * 4 - 1)) == 0) &&
                ((reinterpret_cast<uintptr_t>(up) & (sizeof(Y) * 4 - 1)) == 0) &&
                ((reinterpret_cast<uintptr_t>(output) & (sizeof(Z) * 4 - 1)) == 0);
            if (aligned4) {
                const LongType vecLen = len >> 2;
                for (LongType i = first; i < vecLen; i += stride) {
                    const LongType base = i << 2;
                    X g4[4];
                    Y u4[4];
                    Z o4[4];
                    geluMulLoad4<X>(gate + base, g4);
                    geluMulLoad4<Y>(up + base, u4);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const X gelu = geluTanhGateValue<X>(g4[k]);
                        o4[k] = static_cast<Z>(static_cast<AccT>(gelu) * static_cast<AccT>(u4[k]));
                    }
                    geluMulStore4<Z>(output + base, o4);
                }
                return;
            }
        }
        for (LongType i = first; i < len; i += stride) {
            const X gelu = geluTanhGateValue<X>(gate[i]);
            const AccT u = static_cast<AccT>(up[i]);
            output[i] = static_cast<Z>(static_cast<AccT>(gelu) * u);
        }
        return;
    }
    for (LongType i = first; i < len; i += stride) {
        const auto gOffset = activationMulBroadcastOffset(i, outShape, gateShape);
        const auto uOffset = activationMulBroadcastOffset(i, outShape, upShape);
        const auto zOffset = activationMulBroadcastOffset(i, outShape, outShape);
        const X gelu = geluTanhGateValue<X>(gate[gOffset]);
        const AccT u = static_cast<AccT>(up[uOffset]);
        output[zOffset] = static_cast<Z>(static_cast<AccT>(gelu) * u);
    }
}

template <typename X, typename Y, typename Z>
static void geluTanhAndMulLauncher(NDArray* gate, NDArray* up, NDArray* output, LaunchContext* context) {
    auto stream = context->getCudaStream();
    const auto len = output->lengthOf();

    const dim3 dims = activationMulDims(len);
    const bool contiguous = gate->isSameShape(output) && up->isSameShape(output) &&
        gate->ordering() == 'c' && up->ordering() == 'c' && output->ordering() == 'c' &&
        shape::strideDescendingCAscendingF(gate->shapeInfo()) &&
        shape::strideDescendingCAscendingF(up->shapeInfo()) &&
        shape::strideDescendingCAscendingF(output->shapeInfo());

    unsigned int launchGrid = dims.x;
    if (contiguous) {
        const auto* gPtr = reinterpret_cast<const X*>(gate->specialBuffer());
        const auto* uPtr = reinterpret_cast<const Y*>(up->specialBuffer());
        const auto* zPtr = reinterpret_cast<const Z*>(output->specialBuffer());
        if constexpr (sizeof(X) == 2 && sizeof(Y) == 2 && sizeof(Z) == 2) {
            if (((len & 7) == 0) &&
                ((reinterpret_cast<uintptr_t>(gPtr) & 15u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(uPtr) & 15u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(zPtr) & 15u) == 0u)) {
                const LongType vecLen = len >> 3;
                const LongType needed = (vecLen + dims.y - 1) / dims.y;
                const unsigned int vecGrid = static_cast<unsigned int>(
                    std::min<LongType>(static_cast<LongType>(dims.x), std::max<LongType>(1, needed)));
                geluTanhAndMulContigVec8Kernel<X, Y, Z><<<vecGrid, dims.y, 0, *stream>>>(
                    gPtr, uPtr, reinterpret_cast<Z*>(output->specialBuffer()), vecLen);
                if (!DebugHelper::streamIsBeingCaptured(stream))
                    DebugHelper::checkGlobalErrorCode("geluTanhAndMulContigVec8Kernel failed");
                return;
            }
        }
    }

    geluTanhAndMulKernel<X, Y, Z><<<launchGrid, dims.y, dims.z, *stream>>>(
        reinterpret_cast<const X*>(gate->specialBuffer()), reinterpret_cast<const Y*>(up->specialBuffer()),
        reinterpret_cast<Z*>(output->specialBuffer()), gate->specialShapeInfo(), up->specialShapeInfo(),
        output->specialShapeInfo(), len, contiguous);
    if (!DebugHelper::streamIsBeingCaptured(stream))
        DebugHelper::checkGlobalErrorCode("geluTanhAndMulKernel failed");
}

void geluTanhAndMul(LaunchContext* context, NDArray* gate, NDArray* up, NDArray* output) {
    if (output->isEmpty()) return;
    // The geometry is validated before the bracket opens.
    (void)activationMulDims(output->lengthOf());
    NDArray::prepareSpecialUse({output}, {gate, up});
    BUILD_TRIPLE_SELECTOR(gate->dataType(), up->dataType(), output->dataType(),
                          geluTanhAndMulLauncher, (gate, up, output, context),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({output}, {gate, up});
}

#if NOT_EXCLUDED(OP_fused_gemm_swiglu)
namespace {

constexpr unsigned int kFusedSwiGLUWarpSize = 32u;
constexpr int kFusedSwiGLUStagedLoads = 4;

template <typename W>
struct FusedSwiGLUVec2Unpack {
    static SD_DEVICE SD_INLINE float2 unpack(uint32_t raw);
};

#ifdef HAS_FLOAT16
template <>
struct FusedSwiGLUVec2Unpack<float16> {
    static SD_DEVICE SD_INLINE float2 unpack(uint32_t raw) {
        const __half2 h2 = *reinterpret_cast<const __half2*>(&raw);
        return __half22float2(h2);
    }
};
#endif

#ifdef HAS_BFLOAT16
template <>
struct FusedSwiGLUVec2Unpack<bfloat16> {
    static SD_DEVICE SD_INLINE float2 unpack(uint32_t raw) {
        return make_float2(__uint_as_float((raw & 0xFFFFu) << 16),
                           __uint_as_float(raw & 0xFFFF0000u));
    }
};
#endif

template <typename X>
static SD_DEVICE SD_INLINE float fusedSwiGLULoadX(const X* p) {
    if constexpr (std::is_same<X, float>::value) {
        return __ldg(p);
    }
#ifdef HAS_FLOAT16
    else if constexpr (std::is_same<X, float16>::value) {
        const unsigned short raw = __ldg(reinterpret_cast<const unsigned short*>(p));
        return __half2float(*reinterpret_cast<const __half*>(&raw));
    }
#endif
#ifdef HAS_BFLOAT16
    else if constexpr (std::is_same<X, bfloat16>::value) {
        const unsigned short raw = __ldg(reinterpret_cast<const unsigned short*>(p));
        return __uint_as_float(static_cast<unsigned int>(raw) << 16);
    }
#endif
    else {
        return static_cast<float>(*p);
    }
}

static SD_DEVICE SD_INLINE float4 fusedSwiGLULoadSplitPartial4(const float4* p) {
#if defined(__CUDA_ARCH__)
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
#else
    return *p;
#endif
}

static SD_DEVICE SD_INLINE bool fusedSwiGLUArriveTicketWarp0(unsigned int* __restrict__ tickets,
                                                             unsigned int tile, int splitK) {
    __syncwarp(0xffffffffu);
    int isLast = 0;
    if (threadIdx.x == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        unsigned int ticket;
        asm volatile("atom.release.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(ticket)
                     : "l"(tickets + tile)
                     : "memory");
        isLast = (ticket == static_cast<unsigned int>(splitK - 1)) ? 1 : 0;
        if (isLast) {
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
            tickets[tile] = 0u;
        }
#else
        __threadfence();
        const unsigned int ticket = atomicAdd(tickets + tile, 1u);
        isLast = (ticket == static_cast<unsigned int>(splitK - 1)) ? 1 : 0;
        if (isLast) {
            tickets[tile] = 0u;
        }
#endif
    }
    __syncwarp(0xffffffffu);
    return __shfl_sync(0xffffffffu, isLast, 0) != 0;
}

template <typename Y>
static SD_DEVICE SD_INLINE void storeFusedSwiGLUPair(Y* __restrict__ y, LongType row0,
                                                     float g0, float g1, float u0, float u1) {
    // Match siluAndMulKernel exactly: Swish rounds to Y storage once, then multiplies in float.
    const Y g0y = static_cast<Y>(g0);
    const Y g1y = static_cast<Y>(g1);
    const Y u0y = static_cast<Y>(u0);
    const Y u1y = static_cast<Y>(u1);
    const Y s0 = simdOps::Swish<Y>::op(g0y, nullptr);
    const Y s1 = simdOps::Swish<Y>::op(g1y, nullptr);
    y[row0]     = static_cast<Y>(static_cast<float>(s0) * static_cast<float>(u0y));
    y[row0 + 1] = static_cast<Y>(static_cast<float>(s1) * static_cast<float>(u1y));
}

// Single-kernel decode SwiGLU GEMV: y = silu(x @ wGate) * (x @ wUp) for M == 1,
// row-major [K, N] HALF/BFLOAT16 weights, deterministic Split-K with release/acquire
static SD_DEVICE SD_INLINE float fusedSwiGLULoadSplitFloat(const float* __restrict__ ptr) {
#if defined(__CUDA_ARCH__)
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

template <typename X>
static SD_DEVICE SD_INLINE float fusedSwiGLUSkipRmsPrologue(
    const X* __restrict__ x, const X* __restrict__ skip, const X* __restrict__ gamma,
    X* __restrict__ hiddenOut, float* __restrict__ sNormX, float* __restrict__ sRed,
    LongType K, LongType gammaStride, float epsilon, bool writeHidden) {
    const unsigned int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const unsigned int nThreads = blockDim.x * blockDim.y;
    float sumSq = 0.0f;
    for (LongType k = tid; k < K; k += nThreads) {
        const float h = static_cast<float>(x[k]) + static_cast<float>(skip[k]);
        sumSq += h * h;
        sNormX[k] = h * static_cast<float>(gamma[k * gammaStride]);
        if (writeHidden && hiddenOut != nullptr) {
            hiddenOut[k] = static_cast<X>(h);
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        sumSq += __shfl_down_sync(0xffffffffu, sumSq, off);
    }
    if (threadIdx.x == 0) {
        sRed[threadIdx.y] = sumSq;
    }
    __syncthreads();
    float invRms = 1.0f;
    if (threadIdx.y == 0) {
        if (threadIdx.x == 0) {
            float total = 0.0f;
            for (unsigned int w = 0; w < blockDim.y; ++w) {
                total += sRed[w];
            }
            invRms = rsqrtf(total / static_cast<float>(K) + epsilon);
        }
        invRms = __shfl_sync(0xffffffffu, invRms, 0);
    }
    return invRms;
}

// Vectorized 4-column-per-thread (256B/warp coalesced uint2 loads on both wGate and wUp)
// split-K fused SwiGLU GEMV (+ optional Skip+RMSNorm prologue) for M == 1 HALF/BFLOAT16 weights.
template <typename W, typename X, typename Y, bool HasSkipRms>
static SD_KERNEL void fusedGemvSwiGLUColumnVec4SplitKernel(
    const W* __restrict__ wGate, const W* __restrict__ wUp, const X* __restrict__ x,
    const X* __restrict__ skip, const X* __restrict__ gamma, X* __restrict__ hiddenOut,
    LongType gammaStride, float epsilon,
    float4* __restrict__ splitOut, float* __restrict__ splitSumSq,
    unsigned int* __restrict__ tickets, Y* __restrict__ y,
    LongType K, LongType N, int splitK) {
    extern __shared__ double fusedSwiGLUVec4SplitShared[];
    float* partials = reinterpret_cast<float*>(fusedSwiGLUVec4SplitShared);
    float* sNormX = partials + 8u * kFusedSwiGLUWarpSize * blockDim.y;
    const LongType colQuad = static_cast<LongType>(blockIdx.x) * kFusedSwiGLUWarpSize + threadIdx.x;
    const LongType row0 = colQuad * 4;
    const LongType depthStrideQuads = N / 4;
    const int splitIdx = static_cast<int>(blockIdx.y);
    const LongType perSplit = (K + splitK - 1) / splitK;
    const LongType kStart = static_cast<LongType>(splitIdx) * perSplit;
    const LongType kEnd = (kStart + perSplit < K) ? (kStart + perSplit) : K;
    const LongType sliceLen = kStart < kEnd ? (kEnd - kStart) : 0;

    if constexpr (HasSkipRms) {
        float* sRed = sNormX + perSplit;
        const unsigned int tid = threadIdx.y * blockDim.x + threadIdx.x;
        const unsigned int nThreads = blockDim.x * blockDim.y;
        const bool writeHidden = (blockIdx.x == 0) && (hiddenOut != nullptr);
        float sumSq = 0.0f;
        for (LongType i = tid; i < sliceLen; i += nThreads) {
            const LongType k = kStart + i;
            const float h = static_cast<float>(x[k]) + static_cast<float>(skip[k]);
            if (writeHidden) {
                hiddenOut[k] = static_cast<X>(h);
            }
            sumSq += h * h;
            sNormX[i] = h * static_cast<float>(gamma[k * gammaStride]);
        }
        for (int off = 16; off > 0; off >>= 1) {
            sumSq += __shfl_down_sync(0xffffffffu, sumSq, off);
        }
        if (threadIdx.x == 0) {
            sRed[threadIdx.y] = sumSq;
        }
        __syncthreads();
        if (tid == 0) {
            float total = 0.0f;
            for (unsigned int w = 0; w < blockDim.y; ++w) {
                total += sRed[w];
            }
            splitSumSq[static_cast<LongType>(splitIdx) * gridDim.x + blockIdx.x] = total;
        }
    }

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    if (row0 < N && sliceLen > 0) {
        const uint2* __restrict__ gQuads = reinterpret_cast<const uint2*>(wGate);
        const uint2* __restrict__ uQuads = reinterpret_cast<const uint2*>(wUp);
        const LongType step = blockDim.y;
        const LongType stepQuads = step * depthStrideQuads;
        const LongType unrollSpan = step * (kFusedSwiGLUStagedLoads - 1);
        LongType localK = threadIdx.y;
        const uint2* gPtr = gQuads + (kStart + localK) * depthStrideQuads + colQuad;
        const uint2* uPtr = uQuads + (kStart + localK) * depthStrideQuads + colQuad;
        for (; localK + unrollSpan < sliceLen; localK += step * kFusedSwiGLUStagedLoads) {
            uint2 rawG[kFusedSwiGLUStagedLoads];
            uint2 rawU[kFusedSwiGLUStagedLoads];
            float xVal[kFusedSwiGLUStagedLoads];
#pragma unroll
            for (int j = 0; j < kFusedSwiGLUStagedLoads; ++j) {
                rawG[j] = __ldg(gPtr + j * stepQuads);
                rawU[j] = __ldg(uPtr + j * stepQuads);
                if constexpr (HasSkipRms) {
                    xVal[j] = sNormX[localK + j * step];
                } else {
                    xVal[j] = fusedSwiGLULoadX(x + kStart + localK + j * step);
                }
            }
            gPtr += kFusedSwiGLUStagedLoads * stepQuads;
            uPtr += kFusedSwiGLUStagedLoads * stepQuads;
#pragma unroll
            for (int j = 0; j < kFusedSwiGLUStagedLoads; ++j) {
                const float2 fg01 = FusedSwiGLUVec2Unpack<W>::unpack(rawG[j].x);
                const float2 fg23 = FusedSwiGLUVec2Unpack<W>::unpack(rawG[j].y);
                const float2 fu01 = FusedSwiGLUVec2Unpack<W>::unpack(rawU[j].x);
                const float2 fu23 = FusedSwiGLUVec2Unpack<W>::unpack(rawU[j].y);
                const float xv = xVal[j];
                g0 = fmaf(fg01.x, xv, g0);
                g1 = fmaf(fg01.y, xv, g1);
                g2 = fmaf(fg23.x, xv, g2);
                g3 = fmaf(fg23.y, xv, g3);
                u0 = fmaf(fu01.x, xv, u0);
                u1 = fmaf(fu01.y, xv, u1);
                u2 = fmaf(fu23.x, xv, u2);
                u3 = fmaf(fu23.y, xv, u3);
            }
        }
        for (; localK < sliceLen; localK += step) {
            const uint2 rg = __ldg(gPtr);
            const uint2 ru = __ldg(uPtr);
            gPtr += stepQuads;
            uPtr += stepQuads;
            const float2 fg01 = FusedSwiGLUVec2Unpack<W>::unpack(rg.x);
            const float2 fg23 = FusedSwiGLUVec2Unpack<W>::unpack(rg.y);
            const float2 fu01 = FusedSwiGLUVec2Unpack<W>::unpack(ru.x);
            const float2 fu23 = FusedSwiGLUVec2Unpack<W>::unpack(ru.y);
            const float xv = HasSkipRms ? sNormX[localK] : fusedSwiGLULoadX(x + kStart + localK);
            g0 = fmaf(fg01.x, xv, g0);
            g1 = fmaf(fg01.y, xv, g1);
            g2 = fmaf(fg23.x, xv, g2);
            g3 = fmaf(fg23.y, xv, g3);
            u0 = fmaf(fu01.x, xv, u0);
            u1 = fmaf(fu01.y, xv, u1);
            u2 = fmaf(fu23.x, xv, u2);
            u3 = fmaf(fu23.y, xv, u3);
        }
    }
    if (threadIdx.y > 0) {
        const unsigned int base = (threadIdx.y - 1u) * (8u * kFusedSwiGLUWarpSize) + threadIdx.x;
        partials[base]                            = g0;
        partials[base + kFusedSwiGLUWarpSize]     = g1;
        partials[base + 2u * kFusedSwiGLUWarpSize] = g2;
        partials[base + 3u * kFusedSwiGLUWarpSize] = g3;
        partials[base + 4u * kFusedSwiGLUWarpSize] = u0;
        partials[base + 5u * kFusedSwiGLUWarpSize] = u1;
        partials[base + 6u * kFusedSwiGLUWarpSize] = u2;
        partials[base + 7u * kFusedSwiGLUWarpSize] = u3;
    }
    __syncthreads();
    if (threadIdx.y != 0) return;

    if (row0 < N) {
        float tg0 = g0, tg1 = g1, tg2 = g2, tg3 = g3;
        float tu0 = u0, tu1 = u1, tu2 = u2, tu3 = u3;
        for (unsigned int part = 1; part < blockDim.y; ++part) {
            const unsigned int base = (part - 1u) * (8u * kFusedSwiGLUWarpSize) + threadIdx.x;
            tg0 += partials[base];
            tg1 += partials[base + kFusedSwiGLUWarpSize];
            tg2 += partials[base + 2u * kFusedSwiGLUWarpSize];
            tg3 += partials[base + 3u * kFusedSwiGLUWarpSize];
            tu0 += partials[base + 4u * kFusedSwiGLUWarpSize];
            tu1 += partials[base + 5u * kFusedSwiGLUWarpSize];
            tu2 += partials[base + 6u * kFusedSwiGLUWarpSize];
            tu3 += partials[base + 7u * kFusedSwiGLUWarpSize];
        }
        const LongType slotBase = (static_cast<LongType>(splitIdx) * depthStrideQuads + colQuad) * 2;
        splitOut[slotBase]     = make_float4(tg0, tg1, tg2, tg3);
        splitOut[slotBase + 1] = make_float4(tu0, tu1, tu2, tu3);
    }
    if (fusedSwiGLUArriveTicketWarp0(tickets, blockIdx.x, splitK)) {
        float laneSq0 = 0.0f;
        if constexpr (HasSkipRms) {
            if (static_cast<int>(threadIdx.x) < splitK) {
                laneSq0 = fusedSwiGLULoadSplitFloat(
                    splitSumSq + static_cast<LongType>(threadIdx.x) * gridDim.x + blockIdx.x);
            }
        }
        float tg0 = 0.0f, tg1 = 0.0f, tg2 = 0.0f, tg3 = 0.0f;
        float tu0 = 0.0f, tu1 = 0.0f, tu2 = 0.0f, tu3 = 0.0f;
        if (row0 < N) {
            const float4* splitPtr = splitOut + colQuad * 2;
            const LongType splitStride = depthStrideQuads * 2;
            int s = 0;
            for (; s + 3 < splitK; s += 4) {
                const float4 vg0 = fusedSwiGLULoadSplitPartial4(splitPtr);
                const float4 vu0 = fusedSwiGLULoadSplitPartial4(splitPtr + 1);
                const float4 vg1 = fusedSwiGLULoadSplitPartial4(splitPtr + splitStride);
                const float4 vu1 = fusedSwiGLULoadSplitPartial4(splitPtr + splitStride + 1);
                const float4 vg2 = fusedSwiGLULoadSplitPartial4(splitPtr + 2 * splitStride);
                const float4 vu2 = fusedSwiGLULoadSplitPartial4(splitPtr + 2 * splitStride + 1);
                const float4 vg3 = fusedSwiGLULoadSplitPartial4(splitPtr + 3 * splitStride);
                const float4 vu3 = fusedSwiGLULoadSplitPartial4(splitPtr + 3 * splitStride + 1);
                splitPtr += 4 * splitStride;
                tg0 += vg0.x; tg0 += vg1.x; tg0 += vg2.x; tg0 += vg3.x;
                tg1 += vg0.y; tg1 += vg1.y; tg1 += vg2.y; tg1 += vg3.y;
                tg2 += vg0.z; tg2 += vg1.z; tg2 += vg2.z; tg2 += vg3.z;
                tg3 += vg0.w; tg3 += vg1.w; tg3 += vg2.w; tg3 += vg3.w;
                tu0 += vu0.x; tu0 += vu1.x; tu0 += vu2.x; tu0 += vu3.x;
                tu1 += vu0.y; tu1 += vu1.y; tu1 += vu2.y; tu1 += vu3.y;
                tu2 += vu0.z; tu2 += vu1.z; tu2 += vu2.z; tu2 += vu3.z;
                tu3 += vu0.w; tu3 += vu1.w; tu3 += vu2.w; tu3 += vu3.w;
            }
            if (s + 1 < splitK) {
                const float4 vg0 = fusedSwiGLULoadSplitPartial4(splitPtr);
                const float4 vu0 = fusedSwiGLULoadSplitPartial4(splitPtr + 1);
                const float4 vg1 = fusedSwiGLULoadSplitPartial4(splitPtr + splitStride);
                const float4 vu1 = fusedSwiGLULoadSplitPartial4(splitPtr + splitStride + 1);
                splitPtr += 2 * splitStride;
                s += 2;
                tg0 += vg0.x; tg0 += vg1.x;
                tg1 += vg0.y; tg1 += vg1.y;
                tg2 += vg0.z; tg2 += vg1.z;
                tg3 += vg0.w; tg3 += vg1.w;
                tu0 += vu0.x; tu0 += vu1.x;
                tu1 += vu0.y; tu1 += vu1.y;
                tu2 += vu0.z; tu2 += vu1.z;
                tu3 += vu0.w; tu3 += vu1.w;
            }
            if (s < splitK) {
                const float4 vg = fusedSwiGLULoadSplitPartial4(splitPtr);
                const float4 vu = fusedSwiGLULoadSplitPartial4(splitPtr + 1);
                tg0 += vg.x;
                tg1 += vg.y;
                tg2 += vg.z;
                tg3 += vg.w;
                tu0 += vu.x;
                tu1 += vu.y;
                tu2 += vu.z;
                tu3 += vu.w;
            }
        }
        float invRms = 1.0f;
        if constexpr (HasSkipRms) {
            float totalSq = 0.0f;
            const int firstChunk = splitK < kFusedSwiGLUWarpSize ? splitK : kFusedSwiGLUWarpSize;
            for (int s = 0; s < firstChunk; ++s) {
                totalSq += __shfl_sync(0xffffffffu, laneSq0, s);
            }
            for (int sBase = kFusedSwiGLUWarpSize; sBase < splitK; sBase += kFusedSwiGLUWarpSize) {
                const int sIdx = sBase + static_cast<int>(threadIdx.x);
                const float laneSq = (sIdx < splitK)
                    ? fusedSwiGLULoadSplitFloat(splitSumSq + static_cast<LongType>(sIdx) * gridDim.x + blockIdx.x)
                    : 0.0f;
                const int chunk = (splitK - sBase) < kFusedSwiGLUWarpSize ? (splitK - sBase) : kFusedSwiGLUWarpSize;
                for (int s = 0; s < chunk; ++s) {
                    totalSq += __shfl_sync(0xffffffffu, laneSq, s);
                }
            }
            invRms = rsqrtf(totalSq / static_cast<float>(K) + epsilon);
        }
        if (row0 < N) {
            if constexpr (HasSkipRms) {
                tg0 *= invRms;
                tg1 *= invRms;
                tg2 *= invRms;
                tg3 *= invRms;
                tu0 *= invRms;
                tu1 *= invRms;
                tu2 *= invRms;
                tu3 *= invRms;
            }
            storeFusedSwiGLUPair(y, row0,     tg0, tg1, tu0, tu1);
            storeFusedSwiGLUPair(y, row0 + 2, tg2, tg3, tu2, tu3);
        }
    }
}

// atomic ticket (reuses the exact split-K geometry of mixedGemvColumnVec2SplitKernel
// while reading x once for both projections and eliminating the separate swish_mul launch).
template <typename W, typename X, typename Y, bool HasSkipRms>
static SD_KERNEL void fusedGemvSwiGLUColumnVec2SplitKernel(
    const W* __restrict__ wGate, const W* __restrict__ wUp, const X* __restrict__ x,
    const X* __restrict__ skip, const X* __restrict__ gamma, X* __restrict__ hiddenOut,
    LongType gammaStride, float epsilon,
    float4* __restrict__ splitOut, float* __restrict__ splitSumSq,
    unsigned int* __restrict__ tickets, Y* __restrict__ y,
    LongType K, LongType N, int splitK) {
    extern __shared__ double fusedSwiGLUSplitShared[];
    float* partials = reinterpret_cast<float*>(fusedSwiGLUSplitShared);
    float* sNormX = partials + 4u * kFusedSwiGLUWarpSize * blockDim.y;
    const LongType colPair = static_cast<LongType>(blockIdx.x) * kFusedSwiGLUWarpSize + threadIdx.x;
    const LongType row0 = colPair * 2;
    const LongType depthStridePairs = N / 2;
    const int splitIdx = static_cast<int>(blockIdx.y);
    const LongType perSplit = (K + splitK - 1) / splitK;
    const LongType kStart = static_cast<LongType>(splitIdx) * perSplit;
    const LongType kEnd = (kStart + perSplit < K) ? (kStart + perSplit) : K;
    const LongType sliceLen = kStart < kEnd ? (kEnd - kStart) : 0;

    if constexpr (HasSkipRms) {
        float* sRed = sNormX + perSplit;
        const unsigned int tid = threadIdx.y * blockDim.x + threadIdx.x;
        const unsigned int nThreads = blockDim.x * blockDim.y;
        const bool writeHidden = (blockIdx.x == 0) && (hiddenOut != nullptr);
        float sumSq = 0.0f;
        for (LongType i = tid; i < sliceLen; i += nThreads) {
            const LongType k = kStart + i;
            const float h = static_cast<float>(x[k]) + static_cast<float>(skip[k]);
            if (writeHidden) {
                hiddenOut[k] = static_cast<X>(h);
            }
            sumSq += h * h;
            sNormX[i] = h * static_cast<float>(gamma[k * gammaStride]);
        }
        for (int off = 16; off > 0; off >>= 1) {
            sumSq += __shfl_down_sync(0xffffffffu, sumSq, off);
        }
        if (threadIdx.x == 0) {
            sRed[threadIdx.y] = sumSq;
        }
        __syncthreads();
        if (tid == 0) {
            float total = 0.0f;
            for (unsigned int w = 0; w < blockDim.y; ++w) {
                total += sRed[w];
            }
            splitSumSq[static_cast<LongType>(splitIdx) * gridDim.x + blockIdx.x] = total;
        }
    }

    float g0 = 0.0f, g1 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f;
    if (row0 < N && sliceLen > 0) {
        const uint32_t* __restrict__ gPairs = reinterpret_cast<const uint32_t*>(wGate);
        const uint32_t* __restrict__ uPairs = reinterpret_cast<const uint32_t*>(wUp);
        const LongType step = blockDim.y;
        const LongType stepPairs = step * depthStridePairs;
        const LongType unrollSpan = step * (kFusedSwiGLUStagedLoads - 1);
        LongType localK = threadIdx.y;
        const uint32_t* gPtr = gPairs + (kStart + localK) * depthStridePairs + colPair;
        const uint32_t* uPtr = uPairs + (kStart + localK) * depthStridePairs + colPair;
        for (; localK + unrollSpan < sliceLen; localK += step * kFusedSwiGLUStagedLoads) {
            uint32_t rawG[kFusedSwiGLUStagedLoads];
            uint32_t rawU[kFusedSwiGLUStagedLoads];
            float xVal[kFusedSwiGLUStagedLoads];
#pragma unroll
            for (int j = 0; j < kFusedSwiGLUStagedLoads; ++j) {
                rawG[j] = __ldg(gPtr + j * stepPairs);
                rawU[j] = __ldg(uPtr + j * stepPairs);
                if constexpr (HasSkipRms) {
                    xVal[j] = sNormX[localK + j * step];
                } else {
                    xVal[j] = fusedSwiGLULoadX(x + kStart + localK + j * step);
                }
            }
            gPtr += kFusedSwiGLUStagedLoads * stepPairs;
            uPtr += kFusedSwiGLUStagedLoads * stepPairs;
#pragma unroll
            for (int j = 0; j < kFusedSwiGLUStagedLoads; ++j) {
                const float2 fg = FusedSwiGLUVec2Unpack<W>::unpack(rawG[j]);
                const float2 fu = FusedSwiGLUVec2Unpack<W>::unpack(rawU[j]);
                g0 = fmaf(fg.x, xVal[j], g0);
                g1 = fmaf(fg.y, xVal[j], g1);
                u0 = fmaf(fu.x, xVal[j], u0);
                u1 = fmaf(fu.y, xVal[j], u1);
            }
        }
        for (; localK < sliceLen; localK += step) {
            const float2 fg = FusedSwiGLUVec2Unpack<W>::unpack(__ldg(gPtr));
            const float2 fu = FusedSwiGLUVec2Unpack<W>::unpack(__ldg(uPtr));
            gPtr += stepPairs;
            uPtr += stepPairs;
            const float xv = HasSkipRms ? sNormX[localK] : fusedSwiGLULoadX(x + kStart + localK);
            g0 = fmaf(fg.x, xv, g0);
            g1 = fmaf(fg.y, xv, g1);
            u0 = fmaf(fu.x, xv, u0);
            u1 = fmaf(fu.y, xv, u1);
        }
    }
    if (threadIdx.y > 0) {
        const unsigned int base = (threadIdx.y - 1u) * (4u * kFusedSwiGLUWarpSize) + threadIdx.x;
        partials[base]                            = g0;
        partials[base + kFusedSwiGLUWarpSize]     = g1;
        partials[base + 2u * kFusedSwiGLUWarpSize] = u0;
        partials[base + 3u * kFusedSwiGLUWarpSize] = u1;
    }
    __syncthreads();
    if (threadIdx.y != 0) return;

    if (row0 < N) {
        float tg0 = g0, tg1 = g1, tu0 = u0, tu1 = u1;
        for (unsigned int part = 1; part < blockDim.y; ++part) {
            const unsigned int base = (part - 1u) * (4u * kFusedSwiGLUWarpSize) + threadIdx.x;
            tg0 += partials[base];
            tg1 += partials[base + kFusedSwiGLUWarpSize];
            tu0 += partials[base + 2u * kFusedSwiGLUWarpSize];
            tu1 += partials[base + 3u * kFusedSwiGLUWarpSize];
        }
        splitOut[static_cast<LongType>(splitIdx) * depthStridePairs + colPair] =
            make_float4(tg0, tg1, tu0, tu1);
    }
    if (fusedSwiGLUArriveTicketWarp0(tickets, blockIdx.x, splitK)) {
        float laneSq0 = 0.0f;
        if constexpr (HasSkipRms) {
            if (static_cast<int>(threadIdx.x) < splitK) {
                laneSq0 = fusedSwiGLULoadSplitFloat(
                    splitSumSq + static_cast<LongType>(threadIdx.x) * gridDim.x + blockIdx.x);
            }
        }
        float tg0 = 0.0f, tg1 = 0.0f, tu0 = 0.0f, tu1 = 0.0f;
        if (row0 < N) {
            const float4* splitPtr = splitOut + colPair;
            int s = 0;
            for (; s + 7 < splitK; s += 8) {
                const float4 v0 = fusedSwiGLULoadSplitPartial4(splitPtr);
                const float4 v1 = fusedSwiGLULoadSplitPartial4(splitPtr + depthStridePairs);
                const float4 v2 = fusedSwiGLULoadSplitPartial4(splitPtr + 2 * depthStridePairs);
                const float4 v3 = fusedSwiGLULoadSplitPartial4(splitPtr + 3 * depthStridePairs);
                const float4 v4 = fusedSwiGLULoadSplitPartial4(splitPtr + 4 * depthStridePairs);
                const float4 v5 = fusedSwiGLULoadSplitPartial4(splitPtr + 5 * depthStridePairs);
                const float4 v6 = fusedSwiGLULoadSplitPartial4(splitPtr + 6 * depthStridePairs);
                const float4 v7 = fusedSwiGLULoadSplitPartial4(splitPtr + 7 * depthStridePairs);
                splitPtr += 8 * depthStridePairs;
                tg0 += v0.x; tg0 += v1.x; tg0 += v2.x; tg0 += v3.x;
                tg0 += v4.x; tg0 += v5.x; tg0 += v6.x; tg0 += v7.x;
                tg1 += v0.y; tg1 += v1.y; tg1 += v2.y; tg1 += v3.y;
                tg1 += v4.y; tg1 += v5.y; tg1 += v6.y; tg1 += v7.y;
                tu0 += v0.z; tu0 += v1.z; tu0 += v2.z; tu0 += v3.z;
                tu0 += v4.z; tu0 += v5.z; tu0 += v6.z; tu0 += v7.z;
                tu1 += v0.w; tu1 += v1.w; tu1 += v2.w; tu1 += v3.w;
                tu1 += v4.w; tu1 += v5.w; tu1 += v6.w; tu1 += v7.w;
            }
            if (s + 3 < splitK) {
                const float4 v0 = fusedSwiGLULoadSplitPartial4(splitPtr);
                const float4 v1 = fusedSwiGLULoadSplitPartial4(splitPtr + depthStridePairs);
                const float4 v2 = fusedSwiGLULoadSplitPartial4(splitPtr + 2 * depthStridePairs);
                const float4 v3 = fusedSwiGLULoadSplitPartial4(splitPtr + 3 * depthStridePairs);
                splitPtr += 4 * depthStridePairs;
                s += 4;
                tg0 += v0.x; tg0 += v1.x; tg0 += v2.x; tg0 += v3.x;
                tg1 += v0.y; tg1 += v1.y; tg1 += v2.y; tg1 += v3.y;
                tu0 += v0.z; tu0 += v1.z; tu0 += v2.z; tu0 += v3.z;
                tu1 += v0.w; tu1 += v1.w; tu1 += v2.w; tu1 += v3.w;
            }
            if (s + 1 < splitK) {
                const float4 v0 = fusedSwiGLULoadSplitPartial4(splitPtr);
                const float4 v1 = fusedSwiGLULoadSplitPartial4(splitPtr + depthStridePairs);
                splitPtr += 2 * depthStridePairs;
                s += 2;
                tg0 += v0.x; tg0 += v1.x;
                tg1 += v0.y; tg1 += v1.y;
                tu0 += v0.z; tu0 += v1.z;
                tu1 += v0.w; tu1 += v1.w;
            }
            if (s < splitK) {
                const float4 v = fusedSwiGLULoadSplitPartial4(splitPtr);
                tg0 += v.x;
                tg1 += v.y;
                tu0 += v.z;
                tu1 += v.w;
            }
        }
        float invRms = 1.0f;
        if constexpr (HasSkipRms) {
            float totalSq = 0.0f;
            const int firstChunk = splitK < kFusedSwiGLUWarpSize ? splitK : kFusedSwiGLUWarpSize;
            for (int s = 0; s < firstChunk; ++s) {
                totalSq += __shfl_sync(0xffffffffu, laneSq0, s);
            }
            for (int sBase = kFusedSwiGLUWarpSize; sBase < splitK; sBase += kFusedSwiGLUWarpSize) {
                const int sIdx = sBase + static_cast<int>(threadIdx.x);
                const float laneSq = (sIdx < splitK)
                    ? fusedSwiGLULoadSplitFloat(splitSumSq + static_cast<LongType>(sIdx) * gridDim.x + blockIdx.x)
                    : 0.0f;
                const int chunk = (splitK - sBase) < kFusedSwiGLUWarpSize ? (splitK - sBase) : kFusedSwiGLUWarpSize;
                for (int s = 0; s < chunk; ++s) {
                    totalSq += __shfl_sync(0xffffffffu, laneSq, s);
                }
            }
            invRms = rsqrtf(totalSq / static_cast<float>(K) + epsilon);
        }
        if (row0 < N) {
            if constexpr (HasSkipRms) {
                tg0 *= invRms;
                tg1 *= invRms;
                tu0 *= invRms;
                tu1 *= invRms;
            }
            storeFusedSwiGLUPair(y, row0, tg0, tg1, tu0, tu1);
        }
    }
}

template <typename W, typename X, typename Y, bool HasSkipRms>
static SD_KERNEL void fusedGemvSwiGLUColumnVec2Kernel(
    const W* __restrict__ wGate, const W* __restrict__ wUp, const X* __restrict__ x,
    const X* __restrict__ skip, const X* __restrict__ gamma, X* __restrict__ hiddenOut,
    LongType gammaStride, float epsilon,
    Y* __restrict__ y, LongType K, LongType N) {
    extern __shared__ double fusedSwiGLUShared[];
    float* partials = reinterpret_cast<float*>(fusedSwiGLUShared);
    float* sNormX = partials + 4u * kFusedSwiGLUWarpSize * blockDim.y;
    float invRms = 1.0f;
    if constexpr (HasSkipRms) {
        float* sRed = sNormX + K;
        invRms = fusedSwiGLUSkipRmsPrologue<X>(x, skip, gamma, hiddenOut, sNormX, sRed, K, gammaStride,
                                               epsilon, blockIdx.x == 0);
    }
    const LongType depthStridePairs = N / 2;
    const LongType tiles = (N + 2 * kFusedSwiGLUWarpSize - 1) / (2 * kFusedSwiGLUWarpSize);
    const uint32_t* __restrict__ gPairs = reinterpret_cast<const uint32_t*>(wGate);
    const uint32_t* __restrict__ uPairs = reinterpret_cast<const uint32_t*>(wUp);
    const LongType step = blockDim.y;
    const LongType stepPairs = step * depthStridePairs;
    const LongType unrollSpan = step * (kFusedSwiGLUStagedLoads - 1);

    for (LongType tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const LongType colPair = tile * kFusedSwiGLUWarpSize + threadIdx.x;
        const LongType row0 = colPair * 2;
        float g0 = 0.0f, g1 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f;
        if (row0 < N) {
            LongType first = threadIdx.y;
            const uint32_t* gPtr = gPairs + first * depthStridePairs + colPair;
            const uint32_t* uPtr = uPairs + first * depthStridePairs + colPair;
            for (; first + unrollSpan < K; first += step * kFusedSwiGLUStagedLoads) {
                uint32_t rawG[kFusedSwiGLUStagedLoads];
                uint32_t rawU[kFusedSwiGLUStagedLoads];
                float xVal[kFusedSwiGLUStagedLoads];
#pragma unroll
                for (int j = 0; j < kFusedSwiGLUStagedLoads; ++j) {
                    rawG[j] = __ldg(gPtr + j * stepPairs);
                    rawU[j] = __ldg(uPtr + j * stepPairs);
                    if constexpr (HasSkipRms) {
                        xVal[j] = sNormX[first + j * step];
                    } else {
                        xVal[j] = fusedSwiGLULoadX(x + first + j * step);
                    }
                }
                gPtr += kFusedSwiGLUStagedLoads * stepPairs;
                uPtr += kFusedSwiGLUStagedLoads * stepPairs;
#pragma unroll
                for (int j = 0; j < kFusedSwiGLUStagedLoads; ++j) {
                    const float2 fg = FusedSwiGLUVec2Unpack<W>::unpack(rawG[j]);
                    const float2 fu = FusedSwiGLUVec2Unpack<W>::unpack(rawU[j]);
                    g0 = fmaf(fg.x, xVal[j], g0);
                    g1 = fmaf(fg.y, xVal[j], g1);
                    u0 = fmaf(fu.x, xVal[j], u0);
                    u1 = fmaf(fu.y, xVal[j], u1);
                }
            }
            for (LongType k = first; k < K; k += step) {
                const float2 fg = FusedSwiGLUVec2Unpack<W>::unpack(__ldg(gPtr));
                const float2 fu = FusedSwiGLUVec2Unpack<W>::unpack(__ldg(uPtr));
                gPtr += stepPairs;
                uPtr += stepPairs;
                const float xv = HasSkipRms ? sNormX[k] : fusedSwiGLULoadX(x + k);
                g0 = fmaf(fg.x, xv, g0);
                g1 = fmaf(fg.y, xv, g1);
                u0 = fmaf(fu.x, xv, u0);
                u1 = fmaf(fu.y, xv, u1);
            }
        }
        if (threadIdx.y > 0) {
            const unsigned int base = (threadIdx.y - 1u) * (4u * kFusedSwiGLUWarpSize) + threadIdx.x;
            partials[base]                             = g0;
            partials[base + kFusedSwiGLUWarpSize]      = g1;
            partials[base + 2u * kFusedSwiGLUWarpSize] = u0;
            partials[base + 3u * kFusedSwiGLUWarpSize] = u1;
        }
        __syncthreads();
        if (threadIdx.y == 0 && row0 < N) {
            float tg0 = g0, tg1 = g1, tu0 = u0, tu1 = u1;
            for (unsigned int part = 1; part < blockDim.y; ++part) {
                const unsigned int base = (part - 1u) * (4u * kFusedSwiGLUWarpSize) + threadIdx.x;
                tg0 += partials[base];
                tg1 += partials[base + kFusedSwiGLUWarpSize];
                tu0 += partials[base + 2u * kFusedSwiGLUWarpSize];
                tu1 += partials[base + 3u * kFusedSwiGLUWarpSize];
            }
            if constexpr (HasSkipRms) {
                tg0 *= invRms;
                tg1 *= invRms;
                tu0 *= invRms;
                tu1 *= invRms;
            }
            storeFusedSwiGLUPair(y, row0, tg0, tg1, tu0, tu1);
        }
        if (tile + gridDim.x < tiles) __syncthreads();
    }
}

struct FusedSwiGLUSplitScratchSlot {
    void* ptr = nullptr;
    size_t bytes = 0;
    unsigned int* tickets = nullptr;
    size_t ticketCount = 0;
};

static int fusedSwiGLUDeviceSmCount(int device) {
    static int cached[16] = {};
    if (device < 0 || device >= 16) return 64;
    int sm = cached[device];
    if (sm <= 0) {
        if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, device) != cudaSuccess || sm <= 0) {
            DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "fusedSwiGLUDeviceSmCount");
            sm = 64;
        }
        cached[device] = sm;
    }
    return sm;
}

static bool ensureFusedSwiGLUSplitScratch(int device, size_t neededBytes, size_t neededTiles,
                                          cudaStream_t* stream, void*& outScratch,
                                          unsigned int*& outTickets) {
    static thread_local FusedSwiGLUSplitScratchSlot tl_scratch[16] = {};
    if (device < 0 || device >= 16) return false;
    auto& slot = tl_scratch[device];
    const bool dataOk = slot.ptr != nullptr && slot.bytes >= neededBytes;
    const bool ticketsOk = slot.tickets != nullptr && slot.ticketCount >= neededTiles;
    if (dataOk && ticketsOk) {
        sd::cuda::retainCapturedDeviceScratch(slot.ptr, stream);
        sd::cuda::retainCapturedDeviceScratch(slot.tickets, stream);
        outScratch = slot.ptr;
        outTickets = slot.tickets;
        return true;
    }
    if (DebugHelper::streamIsBeingCaptured(stream)) return false;
    if (!dataOk) {
        if (slot.ptr != nullptr) {
            sd::cuda::retireCapturedDeviceScratch(slot.ptr, stream);
            slot.ptr = nullptr;
            slot.bytes = 0;
        }
        const size_t allocBytes = neededBytes > (512 * 1024) ? neededBytes : (512 * 1024);
        void* p = nullptr;
        if (cudaMalloc(&p, allocBytes) != cudaSuccess || p == nullptr) {
            DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "ensureFusedSwiGLUSplitScratch");
            return false;
        }
        slot.ptr = p;
        slot.bytes = allocBytes;
    }
    if (!ticketsOk) {
        if (slot.tickets != nullptr) {
            sd::cuda::retireCapturedDeviceScratch(slot.tickets, stream);
            slot.tickets = nullptr;
            slot.ticketCount = 0;
        }
        const size_t allocTickets = neededTiles > 4096 ? neededTiles : 4096;
        unsigned int* t = nullptr;
        if (cudaMalloc(&t, allocTickets * sizeof(unsigned int)) != cudaSuccess || t == nullptr) {
            DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "ensureFusedSwiGLUSplitScratch(tickets)");
            return false;
        }
        if (cudaMemset(t, 0, allocTickets * sizeof(unsigned int)) != cudaSuccess) {
            DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "ensureFusedSwiGLUSplitScratch(memset)");
            cudaFree(t);
            return false;
        }
        slot.tickets = t;
        slot.ticketCount = allocTickets;
    }
    outScratch = slot.ptr;
    outTickets = slot.tickets;
    return true;
}

template <typename W, typename X, typename Y>
static bool launchFusedGemvSwiGLUImpl(LaunchContext* context, NDArray* x, NDArray* wGate,
                                      NDArray* wUp, NDArray* output, LongType K, LongType N,
                                      NDArray* skip, NDArray* gamma, NDArray* hiddenOut, double epsilon) {
    const dim3 dims = getLaunchDims("mixed_gemv_columns");
    if (dims.x == 0 || dims.y < kFusedSwiGLUWarpSize) return false;
    const bool hasSkipRms = (skip != nullptr && gamma != nullptr);
    if (hasSkipRms && K > 4096) return false;

    cudaStream_t* stream = context->getCudaStream();
    int dev = 0;
    const bool haveDev = (cudaGetDevice(&dev) == cudaSuccess);
    const int smCount = haveDev ? fusedSwiGLUDeviceSmCount(dev) : 64;
    const unsigned int warps = dims.y / kFusedSwiGLUWarpSize;
    const unsigned int splitWarps = warps >= 4u ? 4u : warps;
    const LongType vec4Tiles = (N + 4 * kFusedSwiGLUWarpSize - 1) / (4 * kFusedSwiGLUWarpSize);
    const LongType vec2Tiles = (N + 2 * kFusedSwiGLUWarpSize - 1) / (2 * kFusedSwiGLUWarpSize);

    void* scratch = nullptr;
    unsigned int* tickets = nullptr;
    size_t splitOutBytes4 = 0u;
    size_t splitOutBytes2 = 0u;
    int splitK4 = 1;
    int splitK2 = 1;
    if (haveDev && (N & 3) == 0 && N >= 128 && vec4Tiles >= 1 && vec4Tiles < smCount &&
        vec4Tiles <= 65535 && K >= 256) {
        const int baseMax4 = static_cast<int>(K / 64 < 16 ? K / 64 : 16);
        const int maxByDepth4 = (vec4Tiles * baseMax4 < (smCount * 3) / 4)
                                    ? static_cast<int>(K / 32 < 16 ? K / 32 : 16)
                                    : baseMax4;
        const int desired4 = static_cast<int>((smCount * 2) / vec4Tiles);
        const int candidateSplitK4 = desired4 < maxByDepth4 ? desired4 : maxByDepth4;
        if (candidateSplitK4 >= 2 && vec4Tiles * candidateSplitK4 >= (smCount * 2) / 3) {
            splitK4 = candidateSplitK4;
            splitOutBytes4 = ((static_cast<size_t>(splitK4) * static_cast<size_t>(N / 4) * 2u * sizeof(float4) + 15u) &
                              ~size_t(15u));
        }
    }
    if (haveDev && vec2Tiles >= 1 && vec2Tiles < smCount && vec2Tiles <= 65535 && K >= 256) {
        const int baseMaxByDepth = static_cast<int>(K / 64 < 16 ? K / 64 : 16);
        const int maxByDepth = (vec2Tiles * baseMaxByDepth < smCount)
                                   ? static_cast<int>(K / 32 < 16 ? K / 32 : 16)
                                   : baseMaxByDepth;
        const int desired = static_cast<int>((smCount * 2) / vec2Tiles);
        const int candidateSplitK = desired < maxByDepth ? desired : maxByDepth;
        if (candidateSplitK >= 2) {
            splitK2 = candidateSplitK;
            splitOutBytes2 = ((static_cast<size_t>(splitK2) * static_cast<size_t>(N / 2) * sizeof(float4) + 15u) &
                              ~size_t(15u));
        }
    }
    if (splitK4 >= 2 || splitK2 >= 2) {
        const size_t sumSqBytes4 = (splitK4 >= 2 && hasSkipRms)
                                       ? static_cast<size_t>(splitK4) * static_cast<size_t>(vec4Tiles) * sizeof(float)
                                       : 0u;
        const size_t sumSqBytes2 = (splitK2 >= 2 && hasSkipRms)
                                       ? static_cast<size_t>(splitK2) * static_cast<size_t>(vec2Tiles) * sizeof(float)
                                       : 0u;
        const size_t scratchBytes =
            std::max<size_t>(splitK4 >= 2 ? (splitOutBytes4 + sumSqBytes4) : 0u,
                             splitK2 >= 2 ? (splitOutBytes2 + sumSqBytes2) : 0u);
        const size_t neededTiles =
            std::max<size_t>(splitK4 >= 2 ? static_cast<size_t>(vec4Tiles) : 0u,
                             splitK2 >= 2 ? static_cast<size_t>(vec2Tiles) : 0u);
        if (!ensureFusedSwiGLUSplitScratch(dev, scratchBytes, neededTiles, stream, scratch, tickets)) {
            splitK4 = 1;
            splitK2 = 1;
        }
    }

    NDArray::prepareSpecialUse({output, hiddenOut}, {x, wGate, wUp, skip, gamma});
    const void* gBuf = wGate->specialBuffer();
    const void* uBuf = wUp->specialBuffer();
    if (gBuf == nullptr || uBuf == nullptr ||
        (reinterpret_cast<uintptr_t>(gBuf) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(uBuf) & 3u) != 0u) {
        return false;
    }

    const auto* wGatePtr  = static_cast<const W*>(gBuf);
    const auto* wUpPtr    = static_cast<const W*>(uBuf);
    const auto* xPtr      = static_cast<const X*>(x->specialBuffer());
    const auto* skipPtr   = hasSkipRms ? static_cast<const X*>(skip->specialBuffer()) : nullptr;
    const auto* gammaPtr  = hasSkipRms ? static_cast<const X*>(gamma->specialBuffer()) : nullptr;
    auto* hiddenOutPtr    = (hasSkipRms && hiddenOut != nullptr) ? static_cast<X*>(hiddenOut->specialBuffer()) : nullptr;
    const LongType gammaStride = hasSkipRms ? gamma->strideAt(0) : 1;
    const float epsF      = static_cast<float>(epsilon);
    auto* yPtr            = static_cast<Y*>(output->specialBuffer());

    const bool useVec4Split = (splitK4 >= 2) &&
                              ((reinterpret_cast<uintptr_t>(gBuf) & 7u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(uBuf) & 7u) == 0u);
    if (useVec4Split) {
        const LongType perSplit = (K + splitK4 - 1) / splitK4;
        const size_t splitSkipExtraShared =
            hasSkipRms ? static_cast<size_t>(perSplit + 32) * sizeof(float) : 0u;
        const size_t splitShared =
            static_cast<size_t>(8u * kFusedSwiGLUWarpSize * splitWarps) * sizeof(float) + splitSkipExtraShared;
        auto* splitSumSq = hasSkipRms
                               ? reinterpret_cast<float*>(reinterpret_cast<char*>(scratch) + splitOutBytes4)
                               : nullptr;
        const dim3 splitGrid(static_cast<unsigned int>(vec4Tiles), static_cast<unsigned int>(splitK4), 1u);
        if (hasSkipRms) {
            fusedGemvSwiGLUColumnVec4SplitKernel<W, X, Y, true>
                <<<splitGrid, dim3(kFusedSwiGLUWarpSize, splitWarps), splitShared, *stream>>>(
                    wGatePtr, wUpPtr, xPtr, skipPtr, gammaPtr, hiddenOutPtr, gammaStride, epsF,
                    reinterpret_cast<float4*>(scratch), splitSumSq, tickets, yPtr, K, N, splitK4);
        } else {
            fusedGemvSwiGLUColumnVec4SplitKernel<W, X, Y, false>
                <<<splitGrid, dim3(kFusedSwiGLUWarpSize, splitWarps), splitShared, *stream>>>(
                    wGatePtr, wUpPtr, xPtr, nullptr, nullptr, nullptr, 1, 0.0f,
                    reinterpret_cast<float4*>(scratch), nullptr, tickets, yPtr, K, N, splitK4);
        }
    } else if (splitK2 >= 2) {
        const LongType perSplit = (K + splitK2 - 1) / splitK2;
        const size_t splitSkipExtraShared =
            hasSkipRms ? static_cast<size_t>(perSplit + 32) * sizeof(float) : 0u;
        const size_t splitShared =
            static_cast<size_t>(4u * kFusedSwiGLUWarpSize * splitWarps) * sizeof(float) + splitSkipExtraShared;
        auto* splitSumSq = hasSkipRms
                               ? reinterpret_cast<float*>(reinterpret_cast<char*>(scratch) + splitOutBytes2)
                               : nullptr;
        const dim3 splitGrid(static_cast<unsigned int>(vec2Tiles), static_cast<unsigned int>(splitK2), 1u);
        if (hasSkipRms) {
            fusedGemvSwiGLUColumnVec2SplitKernel<W, X, Y, true>
                <<<splitGrid, dim3(kFusedSwiGLUWarpSize, splitWarps), splitShared, *stream>>>(
                    wGatePtr, wUpPtr, xPtr, skipPtr, gammaPtr, hiddenOutPtr, gammaStride, epsF,
                    reinterpret_cast<float4*>(scratch), splitSumSq, tickets, yPtr, K, N, splitK2);
        } else {
            fusedGemvSwiGLUColumnVec2SplitKernel<W, X, Y, false>
                <<<splitGrid, dim3(kFusedSwiGLUWarpSize, splitWarps), splitShared, *stream>>>(
                    wGatePtr, wUpPtr, xPtr, nullptr, nullptr, nullptr, 1, 0.0f,
                    reinterpret_cast<float4*>(scratch), nullptr, tickets, yPtr, K, N, splitK2);
        }
    } else {
        const size_t skipExtraShared = hasSkipRms ? static_cast<size_t>(K + 32) * sizeof(float) : 0u;
        const unsigned int vec2Warps = warps >= 8u ? 8u : warps;
        const auto blocks = static_cast<unsigned int>(std::min<LongType>(dims.x, vec2Tiles));
        const size_t shared = std::max<size_t>(
            dims.z, static_cast<size_t>(4u * kFusedSwiGLUWarpSize * vec2Warps) * sizeof(float) + skipExtraShared);
        if (hasSkipRms) {
            fusedGemvSwiGLUColumnVec2Kernel<W, X, Y, true>
                <<<blocks, dim3(kFusedSwiGLUWarpSize, vec2Warps), shared, *stream>>>(
                    wGatePtr, wUpPtr, xPtr, skipPtr, gammaPtr, hiddenOutPtr, gammaStride, epsF,
                    yPtr, K, N);
        } else {
            fusedGemvSwiGLUColumnVec2Kernel<W, X, Y, false>
                <<<blocks, dim3(kFusedSwiGLUWarpSize, vec2Warps), shared, *stream>>>(
                    wGatePtr, wUpPtr, xPtr, nullptr, nullptr, nullptr, 1, 0.0f,
                    yPtr, K, N);
        }
    }
    if (!DebugHelper::streamIsBeingCaptured(stream)) {
        DebugHelper::checkGlobalErrorCode("fusedGemvSwiGLUColumnVec2 failed");
    }
    NDArray::registerSpecialUse({output, hiddenOut}, {x, wGate, wUp, skip, gamma});
    return true;
}

template <typename W>
static bool dispatchFusedGemvSwiGLUAct(LaunchContext* context, NDArray* x, NDArray* wGate,
                                       NDArray* wUp, NDArray* output, LongType K, LongType N,
                                       NDArray* skip, NDArray* gamma, NDArray* hiddenOut, double epsilon) {
    const DataType xDt = x->dataType();
    const DataType yDt = output->dataType();
    if (xDt == DataType::FLOAT32 && yDt == DataType::FLOAT32) {
        return launchFusedGemvSwiGLUImpl<W, float, float>(context, x, wGate, wUp, output, K, N,
                                                          skip, gamma, hiddenOut, epsilon);
    }
#ifdef HAS_FLOAT16
    if (xDt == DataType::HALF && yDt == DataType::HALF) {
        return launchFusedGemvSwiGLUImpl<W, float16, float16>(context, x, wGate, wUp, output, K, N,
                                                              skip, gamma, hiddenOut, epsilon);
    }
#endif
#ifdef HAS_BFLOAT16
    if (xDt == DataType::BFLOAT16 && yDt == DataType::BFLOAT16) {
        return launchFusedGemvSwiGLUImpl<W, bfloat16, bfloat16>(context, x, wGate, wUp, output, K, N,
                                                                skip, gamma, hiddenOut, epsilon);
    }
#endif
    return false;
}

}  // namespace

bool tryFusedGemvSwiGLU(LaunchContext* context, NDArray* x, NDArray* wGate, NDArray* wUp,
                        NDArray* output, NDArray* skip, NDArray* gamma,
                        NDArray* hiddenOut, double epsilon) {
    if (context == nullptr || x == nullptr || wGate == nullptr || wUp == nullptr || output == nullptr) {
        return false;
    }
    if (x->isEmpty() || wGate->isEmpty() || wUp->isEmpty() || output->isEmpty()) return false;
    if (wGate->dataType() != wUp->dataType()) return false;
    if (wGate->rankOf() != 2 || wUp->rankOf() != 2) return false;

    const LongType K = wGate->sizeAt(0);
    const LongType N = wGate->sizeAt(1);
    if (K < 64 || N < 64 || (N & 1) != 0) return false;
    if (wUp->sizeAt(0) != K || wUp->sizeAt(1) != N) return false;
    if (x->lengthOf() != K || output->lengthOf() != N) return false;

    // Require dense C-order contiguous inputs/outputs and non-aliasing output buffer.
    if (x->ordering() != 'c' || !shape::strideDescendingCAscendingF(x->shapeInfo())) return false;
    if (output->ordering() != 'c' || !shape::strideDescendingCAscendingF(output->shapeInfo())) return false;
    if (wGate->ordering() != 'c' || !shape::strideDescendingCAscendingF(wGate->shapeInfo()) ||
        wGate->strideAt(1) != 1 || wGate->strideAt(0) != N) return false;
    if (wUp->ordering() != 'c' || !shape::strideDescendingCAscendingF(wUp->shapeInfo()) ||
        wUp->strideAt(1) != 1 || wUp->strideAt(0) != N) return false;
    if (output->dataBuffer() == x->dataBuffer() || output->dataBuffer() == wGate->dataBuffer() ||
        output->dataBuffer() == wUp->dataBuffer()) return false;

    const bool hasSkipRms = (skip != nullptr || gamma != nullptr);
    if (hasSkipRms) {
        if (skip == nullptr || gamma == nullptr) return false;
        if (K > 4096) return false;
        if (skip->isEmpty() || gamma->isEmpty()) return false;
        if (skip->dataType() != x->dataType() || gamma->dataType() != x->dataType()) return false;
        if (skip->lengthOf() != K || gamma->lengthOf() != K || gamma->rankOf() != 1) return false;
        if (skip->ordering() != 'c' || !shape::strideDescendingCAscendingF(skip->shapeInfo())) return false;
        if (output->dataBuffer() == skip->dataBuffer() || output->dataBuffer() == gamma->dataBuffer()) return false;
        if (hiddenOut != nullptr) {
            if (hiddenOut->isEmpty() || hiddenOut->dataType() != x->dataType() || hiddenOut->lengthOf() != K) return false;
            if (hiddenOut->ordering() != 'c' || !shape::strideDescendingCAscendingF(hiddenOut->shapeInfo())) return false;
            // Disallow aliasing hiddenOut with x/skip/gamma/output so block (0,0) can write safely
            // while other blocks read x/skip/gamma concurrently.
            if (hiddenOut->dataBuffer() == x->dataBuffer() || hiddenOut->dataBuffer() == skip->dataBuffer() ||
                hiddenOut->dataBuffer() == gamma->dataBuffer() || hiddenOut->dataBuffer() == output->dataBuffer()) {
                return false;
            }
        }
    }

#ifdef HAS_FLOAT16
    if (wGate->dataType() == DataType::HALF) {
        return dispatchFusedGemvSwiGLUAct<float16>(context, x, wGate, wUp, output, K, N,
                                                  skip, gamma, hiddenOut, epsilon);
    }
#endif
#ifdef HAS_BFLOAT16
    if (wGate->dataType() == DataType::BFLOAT16) {
        return dispatchFusedGemvSwiGLUAct<bfloat16>(context, x, wGate, wUp, output, K, N,
                                                   skip, gamma, hiddenOut, epsilon);
    }
#endif
    return false;
}

namespace {

// Decode M=1 uses Single-Warp Dual-Acc TileK=256 (0 __syncthreads(), 14 blocks/SM = 14 warps/SM at Cols=2).
// Decode/MTP M=2..8 uses Split-Warp TileK=128 (2 warps/CTA, dual-row 32-lane cp.async, 14 blocks/SM = 28 warps/SM
// at Cols=2 with 4.9 KB SMEM -> 69.9 KB/SM under 100 KB carveout, fitting all 14 blocks/SM in 1 wave).
// Prefill (M > 8, 4-warp 16x8) uses TileK = 256 (32 lanes * 16B cp.async, half as many CTA barriers).
constexpr int kSerialSwiGluDecodeTileK = 128;
constexpr int kSerialSwiGluDecodeShStride = kSerialSwiGluDecodeTileK + 8;   // 136 uint16 = 272B (0 bank conflicts)
constexpr int kSerialSwiGluPrefillTileK = 256;
constexpr int kSerialSwiGluPrefillShStride = kSerialSwiGluPrefillTileK + 8; // 264 uint16 = 528B (0 bank conflicts)

template <typename T>
struct SerialSwiGluPack2 {
    static SD_DEVICE SD_INLINE uint32_t pack(float a, float b) {
        const T lo = static_cast<T>(a);
        const T hi = static_cast<T>(b);
        const uint16_t u0 = *reinterpret_cast<const uint16_t*>(&lo);
        const uint16_t u1 = *reinterpret_cast<const uint16_t*>(&hi);
        return static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16);
    }
};

#ifdef HAS_FLOAT16
template <>
struct SerialSwiGluPack2<float16> {
    static SD_DEVICE SD_INLINE uint32_t pack(float a, float b) {
        const __half2 h2 = __floats2half2_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&h2);
    }
};
#endif

static SD_DEVICE SD_INLINE void serialSwiGluCpAsync16Cg(void* smemPtr, const void* gmemPtr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned int smemAddr = static_cast<unsigned int>(__cvta_generic_to_shared(smemPtr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(smemAddr), "l"(gmemPtr));
#else
    *reinterpret_cast<uint4*>(smemPtr) = *reinterpret_cast<const uint4*>(gmemPtr);
#endif
}

// L1-cached 16-byte async copy for small activation tensor A (2-10 KB, shared across all CTAs).
static SD_DEVICE SD_INLINE void serialSwiGluCpAsync16Ca(void* smemPtr, const void* gmemPtr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned int smemAddr = static_cast<unsigned int>(__cvta_generic_to_shared(smemPtr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" : : "r"(smemAddr), "l"(gmemPtr));
#else
    *reinterpret_cast<uint4*>(smemPtr) = *reinterpret_cast<const uint4*>(gmemPtr);
#endif
}

static SD_DEVICE SD_INLINE void serialSwiGluCpAsyncCommit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
static SD_DEVICE SD_INLINE void serialSwiGluCpAsyncWait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" : : "n"(N) : "memory");
#endif
}

template <typename T, bool CacheL1>
static SD_DEVICE SD_INLINE void serialSwiGluLoadRow128(
    uint16_t* __restrict__ smemRow, const T* __restrict__ gmemRow,
    LongType kBase, int activeK, bool useCpAsync, unsigned int lane) {
    if (useCpAsync && activeK == kSerialSwiGluDecodeTileK) {
        if (lane < 16u) {
            if constexpr (CacheL1) {
                serialSwiGluCpAsync16Ca(smemRow + lane * 8u, gmemRow + kBase + lane * 8u);
            } else {
                serialSwiGluCpAsync16Cg(smemRow + lane * 8u, gmemRow + kBase + lane * 8u);
            }
        }
    } else {
        const uint16_t* gRaw = reinterpret_cast<const uint16_t*>(gmemRow + kBase);
        for (int k = static_cast<int>(lane); k < activeK; k += 32) {
            smemRow[k] = __ldg(gRaw + k);
        }
    }
}

// Dual-row cooperative 128-element load: lanes 0..15 load row 0, lanes 16..31 load row 1
// in one full-warp cp.async instruction (100% lane utilization, 512B/warp).
template <typename T, bool CacheL1>
static SD_DEVICE SD_INLINE void serialSwiGluLoad2Rows128(
    uint16_t* __restrict__ smemRow0, const T* __restrict__ gmemRow0,
    uint16_t* __restrict__ smemRow1, const T* __restrict__ gmemRow1,
    LongType kBase, int activeK, bool useCpAsync, unsigned int lane) {
    if (useCpAsync && activeK == kSerialSwiGluDecodeTileK) {
        const unsigned int subLane = lane & 15u;
        uint16_t* dst = (lane < 16u) ? smemRow0 : smemRow1;
        const T* src = (lane < 16u) ? gmemRow0 : gmemRow1;
        if constexpr (CacheL1) {
            serialSwiGluCpAsync16Ca(dst + subLane * 8u, src + kBase + subLane * 8u);
        } else {
            serialSwiGluCpAsync16Cg(dst + subLane * 8u, src + kBase + subLane * 8u);
        }
    } else {
        serialSwiGluLoadRow128<T, CacheL1>(smemRow0, gmemRow0, kBase, activeK, false, lane);
        serialSwiGluLoadRow128<T, CacheL1>(smemRow1, gmemRow1, kBase, activeK, false, lane);
    }
}

template <typename T, bool CacheL1>
static SD_DEVICE SD_INLINE void serialSwiGluLoadRow256(
    uint16_t* __restrict__ smemRow, const T* __restrict__ gmemRow,
    LongType kBase, int activeK, bool useCpAsync, unsigned int lane) {
    if (useCpAsync && activeK == kSerialSwiGluPrefillTileK) {
        if constexpr (CacheL1) {
            serialSwiGluCpAsync16Ca(smemRow + lane * 8u, gmemRow + kBase + lane * 8u);
        } else {
            serialSwiGluCpAsync16Cg(smemRow + lane * 8u, gmemRow + kBase + lane * 8u);
        }
    } else {
        const uint16_t* gRaw = reinterpret_cast<const uint16_t*>(gmemRow + kBase);
        for (int k = static_cast<int>(lane); k < activeK; k += 32) {
            smemRow[k] = __ldg(gRaw + k);
        }
    }
}

template <typename T, typename G>
static SD_DEVICE SD_INLINE float serialSwiGluSkipRmsRowWarp(
    const T* __restrict__ xRow, const T* __restrict__ skipRow, const G* __restrict__ gamma,
    T* __restrict__ hiddenRow, LongType K, float epsilon, bool vec8Aligned, bool writeHidden,
    unsigned int lane) {
    float sumSq = 0.0f;
    if (vec8Aligned) {
        const uint4* xV = reinterpret_cast<const uint4*>(xRow);
        const uint4* sV = reinterpret_cast<const uint4*>(skipRow);
        uint4* hV = (writeHidden && hiddenRow != nullptr) ? reinterpret_cast<uint4*>(hiddenRow) : nullptr;
        const LongType vecCount = K >> 3;
        for (LongType v = lane; v < vecCount; v += 32) {
            const uint4 xv = __ldg(xV + v);
            const uint4 sv = __ldg(sV + v);
            const float2 x01 = FusedSwiGLUVec2Unpack<T>::unpack(xv.x);
            const float2 x23 = FusedSwiGLUVec2Unpack<T>::unpack(xv.y);
            const float2 x45 = FusedSwiGLUVec2Unpack<T>::unpack(xv.z);
            const float2 x67 = FusedSwiGLUVec2Unpack<T>::unpack(xv.w);
            const float2 s01 = FusedSwiGLUVec2Unpack<T>::unpack(sv.x);
            const float2 s23 = FusedSwiGLUVec2Unpack<T>::unpack(sv.y);
            const float2 s45 = FusedSwiGLUVec2Unpack<T>::unpack(sv.z);
            const float2 s67 = FusedSwiGLUVec2Unpack<T>::unpack(sv.w);
            const float h0 = x01.x + s01.x;
            const float h1 = x01.y + s01.y;
            const float h2 = x23.x + s23.x;
            const float h3 = x23.y + s23.y;
            const float h4 = x45.x + s45.x;
            const float h5 = x45.y + s45.y;
            const float h6 = x67.x + s67.x;
            const float h7 = x67.y + s67.y;
            sumSq += h0 * h0 + h1 * h1 + h2 * h2 + h3 * h3 + h4 * h4 + h5 * h5 + h6 * h6 + h7 * h7;
            if (hV != nullptr) {
                uint4 outH;
                outH.x = SerialSwiGluPack2<T>::pack(h0, h1);
                outH.y = SerialSwiGluPack2<T>::pack(h2, h3);
                outH.z = SerialSwiGluPack2<T>::pack(h4, h5);
                outH.w = SerialSwiGluPack2<T>::pack(h6, h7);
                hV[v] = outH;
            }
        }
    } else {
        for (LongType k = lane; k < K; k += 32) {
            const float h = fusedSwiGLULoadX(xRow + k) + fusedSwiGLULoadX(skipRow + k);
            sumSq += h * h;
            if (writeHidden && hiddenRow != nullptr) hiddenRow[k] = static_cast<T>(h);
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        sumSq += __shfl_down_sync(0xffffffffu, sumSq, off);
    }
    const float total = __shfl_sync(0xffffffffu, sumSq, 0);
    return 1.0f / sqrtf(total / static_cast<float>(K) + epsilon);
}

template <typename T, typename G, int TileK>
static SD_DEVICE SD_INLINE void serialSwiGluFillNormActSlab(
    uint16_t* __restrict__ dst, const T* __restrict__ xm, const T* __restrict__ sm,
    const G* __restrict__ gamma, LongType kBase, LongType gammaStride,
    int activeK, float inv, bool vec8SkipAligned, unsigned int lane) {
    if (vec8SkipAligned && gammaStride == 1 && activeK == TileK) {
        constexpr unsigned int kVecLanes = static_cast<unsigned int>(TileK >> 3);
        if (lane < kVecLanes) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xm) + lane);
            const uint4 sv = __ldg(reinterpret_cast<const uint4*>(sm) + lane);
            const float2 x01 = FusedSwiGLUVec2Unpack<T>::unpack(xv.x);
            const float2 x23 = FusedSwiGLUVec2Unpack<T>::unpack(xv.y);
            const float2 x45 = FusedSwiGLUVec2Unpack<T>::unpack(xv.z);
            const float2 x67 = FusedSwiGLUVec2Unpack<T>::unpack(xv.w);
            const float2 s01 = FusedSwiGLUVec2Unpack<T>::unpack(sv.x);
            const float2 s23 = FusedSwiGLUVec2Unpack<T>::unpack(sv.y);
            const float2 s45 = FusedSwiGLUVec2Unpack<T>::unpack(sv.z);
            const float2 s67 = FusedSwiGLUVec2Unpack<T>::unpack(sv.w);
            float g0, g1, g2, g3, g4, g5, g6, g7;
            const LongType gk = kBase + lane * 8u;
            if constexpr (std::is_same<G, float>::value) {
                const float4 gv0 = __ldg(reinterpret_cast<const float4*>(gamma + gk));
                const float4 gv1 = __ldg(reinterpret_cast<const float4*>(gamma + gk + 4));
                g0 = gv0.x; g1 = gv0.y; g2 = gv0.z; g3 = gv0.w;
                g4 = gv1.x; g5 = gv1.y; g6 = gv1.z; g7 = gv1.w;
            } else {
                const uint4 gv = __ldg(reinterpret_cast<const uint4*>(gamma + gk));
                const float2 g01 = FusedSwiGLUVec2Unpack<G>::unpack(gv.x);
                const float2 g23 = FusedSwiGLUVec2Unpack<G>::unpack(gv.y);
                const float2 g45 = FusedSwiGLUVec2Unpack<G>::unpack(gv.z);
                const float2 g67 = FusedSwiGLUVec2Unpack<G>::unpack(gv.w);
                g0 = g01.x; g1 = g01.y; g2 = g23.x; g3 = g23.y;
                g4 = g45.x; g5 = g45.y; g6 = g67.x; g7 = g67.y;
            }
            uint4 nOut;
            nOut.x = SerialSwiGluPack2<T>::pack((x01.x + s01.x) * inv * g0, (x01.y + s01.y) * inv * g1);
            nOut.y = SerialSwiGluPack2<T>::pack((x23.x + s23.x) * inv * g2, (x23.y + s23.y) * inv * g3);
            nOut.z = SerialSwiGluPack2<T>::pack((x45.x + s45.x) * inv * g4, (x45.y + s45.y) * inv * g5);
            nOut.w = SerialSwiGluPack2<T>::pack((x67.x + s67.x) * inv * g6, (x67.y + s67.y) * inv * g7);
            reinterpret_cast<uint4*>(dst)[lane] = nOut;
        }
    } else {
        for (int k = static_cast<int>(lane); k < activeK; k += 32) {
            const float h = fusedSwiGLULoadX(xm + k) + fusedSwiGLULoadX(sm + k);
            const float g = fusedSwiGLULoadX(gamma + (kBase + k) * gammaStride);
            const T nv = static_cast<T>(h * inv * g);
            dst[k] = *reinterpret_cast<const uint16_t*>(&nv);
        }
    }
}

// Single-projection strictly ascending SERIAL_FMA dot-product slab (used by Split-Warp M=1..8).
// #pragma unroll 4 overlaps LDS.128 loads in flight (35.4 us/layer vs 41.1 us at unroll 2 / REG=64).
template <typename T, int TileK>
static SD_DEVICE SD_INLINE void serialSwiGluAccumSingleSlab(
    const uint16_t* __restrict__ sARow,
    const uint16_t* __restrict__ sBRow,
    int activeK, float& acc) {
    if (activeK == TileK) {
        const uint4* aV = reinterpret_cast<const uint4*>(sARow);
        const uint4* bV = reinterpret_cast<const uint4*>(sBRow);
#pragma unroll 4
        for (int v = 0; v < (TileK >> 3); ++v) {
            const uint4 av = aV[v];
            const uint4 bv = bV[v];

            const float2 a01 = FusedSwiGLUVec2Unpack<T>::unpack(av.x);
            const float2 b01 = FusedSwiGLUVec2Unpack<T>::unpack(bv.x);
            acc = __fmaf_rn(a01.x, b01.x, acc);
            acc = __fmaf_rn(a01.y, b01.y, acc);

            const float2 a23 = FusedSwiGLUVec2Unpack<T>::unpack(av.y);
            const float2 b23 = FusedSwiGLUVec2Unpack<T>::unpack(bv.y);
            acc = __fmaf_rn(a23.x, b23.x, acc);
            acc = __fmaf_rn(a23.y, b23.y, acc);

            const float2 a45 = FusedSwiGLUVec2Unpack<T>::unpack(av.z);
            const float2 b45 = FusedSwiGLUVec2Unpack<T>::unpack(bv.z);
            acc = __fmaf_rn(a45.x, b45.x, acc);
            acc = __fmaf_rn(a45.y, b45.y, acc);

            const float2 a67 = FusedSwiGLUVec2Unpack<T>::unpack(av.w);
            const float2 b67 = FusedSwiGLUVec2Unpack<T>::unpack(bv.w);
            acc = __fmaf_rn(a67.x, b67.x, acc);
            acc = __fmaf_rn(a67.y, b67.y, acc);
        }
    } else {
        int k = 0;
        for (; k + 1 < activeK; k += 2) {
            const uint32_t ap = *reinterpret_cast<const uint32_t*>(sARow + k);
            const uint32_t bp = *reinterpret_cast<const uint32_t*>(sBRow + k);
            const float2 a01 = FusedSwiGLUVec2Unpack<T>::unpack(ap);
            const float2 b01 = FusedSwiGLUVec2Unpack<T>::unpack(bp);
            acc = __fmaf_rn(a01.x, b01.x, acc);
            acc = __fmaf_rn(a01.y, b01.y, acc);
        }
        if (k < activeK) {
            const T aT = *reinterpret_cast<const T*>(sARow + k);
            const T bT = *reinterpret_cast<const T*>(sBRow + k);
            acc = __fmaf_rn(static_cast<float>(aT), static_cast<float>(bT), acc);
        }
    }
}

// Dual-projection strictly ascending SERIAL_FMA slab with software-pipelined LDS.128 prefetch
// (used by both Single-Warp decode/MTP and 4-warp 16x8 prefill).
template <typename T, int TileK>
static SD_DEVICE SD_INLINE void serialSwiGluAccumDualSlab(
    const uint16_t* __restrict__ sARow,
    const uint16_t* __restrict__ sBgRow,
    const uint16_t* __restrict__ sBuRow,
    int activeK, float& accG, float& accU) {
    if (activeK == TileK) {
        constexpr int kVecCount = TileK >> 3;
        const uint4* aV = reinterpret_cast<const uint4*>(sARow);
        const uint4* gV = reinterpret_cast<const uint4*>(sBgRow);
        const uint4* uV = reinterpret_cast<const uint4*>(sBuRow);
        uint4 curA = aV[0];
        uint4 curG = gV[0];
        uint4 curU = uV[0];
#pragma unroll 2
        for (int v = 0; v < kVecCount; ++v) {
            uint4 nxtA, nxtG, nxtU;
            if (v + 1 < kVecCount) {
                nxtA = aV[v + 1];
                nxtG = gV[v + 1];
                nxtU = uV[v + 1];
            }

            const float2 a01 = FusedSwiGLUVec2Unpack<T>::unpack(curA.x);
            const float2 g01 = FusedSwiGLUVec2Unpack<T>::unpack(curG.x);
            const float2 u01 = FusedSwiGLUVec2Unpack<T>::unpack(curU.x);
            accG = __fmaf_rn(a01.x, g01.x, accG);
            accU = __fmaf_rn(a01.x, u01.x, accU);
            accG = __fmaf_rn(a01.y, g01.y, accG);
            accU = __fmaf_rn(a01.y, u01.y, accU);

            const float2 a23 = FusedSwiGLUVec2Unpack<T>::unpack(curA.y);
            const float2 g23 = FusedSwiGLUVec2Unpack<T>::unpack(curG.y);
            const float2 u23 = FusedSwiGLUVec2Unpack<T>::unpack(curU.y);
            accG = __fmaf_rn(a23.x, g23.x, accG);
            accU = __fmaf_rn(a23.x, u23.x, accU);
            accG = __fmaf_rn(a23.y, g23.y, accG);
            accU = __fmaf_rn(a23.y, u23.y, accU);

            const float2 a45 = FusedSwiGLUVec2Unpack<T>::unpack(curA.z);
            const float2 g45 = FusedSwiGLUVec2Unpack<T>::unpack(curG.z);
            const float2 u45 = FusedSwiGLUVec2Unpack<T>::unpack(curU.z);
            accG = __fmaf_rn(a45.x, g45.x, accG);
            accU = __fmaf_rn(a45.x, u45.x, accU);
            accG = __fmaf_rn(a45.y, g45.y, accG);
            accU = __fmaf_rn(a45.y, u45.y, accU);

            const float2 a67 = FusedSwiGLUVec2Unpack<T>::unpack(curA.w);
            const float2 g67 = FusedSwiGLUVec2Unpack<T>::unpack(curG.w);
            const float2 u67 = FusedSwiGLUVec2Unpack<T>::unpack(curU.w);
            accG = __fmaf_rn(a67.x, g67.x, accG);
            accU = __fmaf_rn(a67.x, u67.x, accU);
            accG = __fmaf_rn(a67.y, g67.y, accG);
            accU = __fmaf_rn(a67.y, u67.y, accU);

            curA = nxtA;
            curG = nxtG;
            curU = nxtU;
        }
    } else {
        int k = 0;
        for (; k + 1 < activeK; k += 2) {
            const uint32_t ap = *reinterpret_cast<const uint32_t*>(sARow + k);
            const uint32_t gp = *reinterpret_cast<const uint32_t*>(sBgRow + k);
            const uint32_t up = *reinterpret_cast<const uint32_t*>(sBuRow + k);
            const float2 a01 = FusedSwiGLUVec2Unpack<T>::unpack(ap);
            const float2 g01 = FusedSwiGLUVec2Unpack<T>::unpack(gp);
            const float2 u01 = FusedSwiGLUVec2Unpack<T>::unpack(up);
            accG = __fmaf_rn(a01.x, g01.x, accG);
            accU = __fmaf_rn(a01.x, u01.x, accU);
            accG = __fmaf_rn(a01.y, g01.y, accG);
            accU = __fmaf_rn(a01.y, u01.y, accU);
        }
        if (k < activeK) {
            const T aT = *reinterpret_cast<const T*>(sARow + k);
            const T gT = *reinterpret_cast<const T*>(sBgRow + k);
            const T uT = *reinterpret_cast<const T*>(sBuRow + k);
            const float a = static_cast<float>(aT);
            accG = __fmaf_rn(a, static_cast<float>(gT), accG);
            accU = __fmaf_rn(a, static_cast<float>(uT), accU);
        }
    }
}

// Single-Warp Dual-Acc decode/MTP kernel (M <= 8): 1 warp/CTA (32 threads), TileK = 256.
// Eliminates all 17 __syncthreads() CTA barriers and inter-warp SMEM exchange, keeps 32/32 lanes
// busy on every 512B cp.async.cg/ca load, reuses sA LDS.128 loads across Gate+Up, and interleaves
// accG/accU FMA chains in strictly ascending k order (bit-exact SERIAL_FMA).
template <typename T, typename G, bool HasSkipRms, int RowsM, int Cols>
static SD_KERNEL void fusedGemmSwiGLUSerialFmaSingleWarpKernel(
    const T* __restrict__ x, const T* __restrict__ wGate, const T* __restrict__ wUp,
    const T* __restrict__ skip, const G* __restrict__ gamma, T* __restrict__ hiddenOut,
    T* __restrict__ y, LongType M, LongType K, LongType N, LongType gammaStride,
    float epsilon, int mActiveMax, bool alignedA, bool cpAsyncB, bool vec8SkipAligned) {
    extern __shared__ uint4 serialSwiGluSmem[];
    constexpr int kStageB = Cols * kSerialSwiGluPrefillShStride;
    uint16_t* sBg0 = reinterpret_cast<uint16_t*>(serialSwiGluSmem);
    uint16_t* sBg1 = sBg0 + kStageB;
    uint16_t* sBu0 = sBg1 + kStageB;
    uint16_t* sBu1 = sBu0 + kStageB;
    uint16_t* sA0  = sBu1 + kStageB;

    const unsigned int lane = threadIdx.x;

    const LongType nGroup = static_cast<LongType>(blockIdx.x);
    const LongType mGroup = static_cast<LongType>(blockIdx.y);
    const LongType nBase = nGroup * Cols;
    const LongType mBase = mGroup * RowsM;
    if (nBase >= N || mBase >= M) return;

    const int mCount = static_cast<int>((M - mBase) < RowsM ? (M - mBase) : RowsM);
    const int cCount = static_cast<int>((N - nBase) < Cols ? (N - nBase) : Cols);

    const int stageAStride = mActiveMax * kSerialSwiGluPrefillShStride;
    uint16_t* sA1 = HasSkipRms ? sA0 : (sA0 + stageAStride);
    float* sInvRms = nullptr;
    if constexpr (HasSkipRms) {
        sInvRms = reinterpret_cast<float*>(sA0 + stageAStride);
        const bool writeHidden = (nGroup == 0) && (hiddenOut != nullptr);
        for (int rm = 0; rm < mCount; ++rm) {
            const LongType m = mBase + rm;
            const float inv = serialSwiGluSkipRmsRowWarp<T, G>(
                x + m * K, skip + m * K, gamma,
                writeHidden ? (hiddenOut + m * K) : nullptr,
                K, epsilon, vec8SkipAligned, writeHidden, lane);
            if (lane == 0) sInvRms[rm] = inv;
        }
        __syncwarp();
    }

    const bool useAsyncA = (!HasSkipRms) && alignedA;
    const bool useAsyncAny = cpAsyncB || useAsyncA;

    auto issueStage = [&](int stage, LongType kBase) {
        const int activeK = static_cast<int>(
            (K - kBase) < kSerialSwiGluPrefillTileK ? (K - kBase) : kSerialSwiGluPrefillTileK);
        uint16_t* sBg = (stage == 0) ? sBg0 : sBg1;
        uint16_t* sBu = (stage == 0) ? sBu0 : sBu1;
        for (int c = 0; c < cCount; ++c) {
            const LongType nRow = nBase + c;
            serialSwiGluLoadRow256<T, false>(
                sBg + c * kSerialSwiGluPrefillShStride, wGate + nRow * K, kBase, activeK, cpAsyncB, lane);
            serialSwiGluLoadRow256<T, false>(
                sBu + c * kSerialSwiGluPrefillShStride, wUp + nRow * K, kBase, activeK, cpAsyncB, lane);
        }
        if constexpr (!HasSkipRms) {
            uint16_t* sA = (stage == 0) ? sA0 : sA1;
            for (int rm = 0; rm < mCount; ++rm) {
                const LongType m = mBase + rm;
                serialSwiGluLoadRow256<T, true>(
                    sA + rm * kSerialSwiGluPrefillShStride, x + m * K, kBase, activeK, alignedA, lane);
            }
        }
        if (useAsyncAny) serialSwiGluCpAsyncCommit();
    };

    const int myM = static_cast<int>(lane / Cols);
    const int myC = static_cast<int>(lane % Cols);
    const bool active = (myM < mCount) && (myC < cCount);
    float accG = 0.0f;
    float accU = 0.0f;

    const LongType numTiles = (K + kSerialSwiGluPrefillTileK - 1) / kSerialSwiGluPrefillTileK;
    issueStage(0, 0);

    for (LongType t = 0; t < numTiles; ++t) {
        const LongType kBase = t * kSerialSwiGluPrefillTileK;
        const int activeK = static_cast<int>(
            (K - kBase) < kSerialSwiGluPrefillTileK ? (K - kBase) : kSerialSwiGluPrefillTileK);
        const int curStage = static_cast<int>(t & 1);
        const bool hasNext = (t + 1) < numTiles;

        if (hasNext) {
            issueStage(curStage ^ 1, kBase + kSerialSwiGluPrefillTileK);
        }

        if constexpr (HasSkipRms) {
            for (int rm = 0; rm < mCount; ++rm) {
                const LongType m = mBase + rm;
                serialSwiGluFillNormActSlab<T, G, kSerialSwiGluPrefillTileK>(
                    sA0 + rm * kSerialSwiGluPrefillShStride, x + m * K + kBase, skip + m * K + kBase, gamma,
                    kBase, gammaStride, activeK, sInvRms[rm], vec8SkipAligned, lane);
            }
        }

        if (useAsyncAny) {
            if (hasNext) {
                serialSwiGluCpAsyncWait<1>();
            } else {
                serialSwiGluCpAsyncWait<0>();
            }
        }
        __syncwarp();

        if (active) {
            const uint16_t* sBgRow = ((curStage == 0) ? sBg0 : sBg1) + myC * kSerialSwiGluPrefillShStride;
            const uint16_t* sBuRow = ((curStage == 0) ? sBu0 : sBu1) + myC * kSerialSwiGluPrefillShStride;
            const uint16_t* sARow = (HasSkipRms ? sA0 : ((curStage == 0) ? sA0 : sA1)) + myM * kSerialSwiGluPrefillShStride;
            serialSwiGluAccumDualSlab<T, kSerialSwiGluPrefillTileK>(sARow, sBgRow, sBuRow, activeK, accG, accU);
        }

        if (hasNext) {
            __syncwarp();
        }
    }

    if (active) {
        const T gT = static_cast<T>(accG);
        const T uT = static_cast<T>(accU);
        const T sw = simdOps::Swish<T>::op(gT, nullptr);
        y[(mBase + myM) * N + (nBase + myC)] = static_cast<T>(static_cast<float>(sw) * static_cast<float>(uT));
    }
}

// Split-Warp M=1..8 kernel: 2 warps/CTA (warp 0 = Gate, warp 1 = Up), TileK = 128,
// dual-row cooperative 32-lane cp.async loads. At Cols=2 on N=3584, runs parallel
// Gate/Up warps (half the serial FMA chain per warp vs SingleWarp at M=1) with 4x unrolled LDS.128.
template <typename T, typename G, bool HasSkipRms, int RowsM, int Cols>
static SD_KERNEL void fusedGemmSwiGLUSerialFmaSplitWarpKernel(
    const T* __restrict__ x, const T* __restrict__ wGate, const T* __restrict__ wUp,
    const T* __restrict__ skip, const G* __restrict__ gamma, T* __restrict__ hiddenOut,
    T* __restrict__ y, LongType M, LongType K, LongType N, LongType gammaStride,
    float epsilon, int mActiveMax, bool alignedA, bool cpAsyncB, bool vec8SkipAligned) {
    extern __shared__ uint4 serialSwiGluSmem[];
    constexpr int kStageB = Cols * kSerialSwiGluDecodeShStride;
    uint16_t* sBg0 = reinterpret_cast<uint16_t*>(serialSwiGluSmem);
    uint16_t* sBg1 = sBg0 + kStageB;
    uint16_t* sBu0 = sBg1 + kStageB;
    uint16_t* sBu1 = sBu0 + kStageB;
    uint16_t* sA0  = sBu1 + kStageB;

    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warpId = tid >> 5;  // 0 = Gate, 1 = Up

    const LongType nGroup = static_cast<LongType>(blockIdx.x);
    const LongType mGroup = static_cast<LongType>(blockIdx.y);
    const LongType nBase = nGroup * Cols;
    const LongType mBase = mGroup * RowsM;
    if (nBase >= N || mBase >= M) return;

    const int mCount = static_cast<int>((M - mBase) < RowsM ? (M - mBase) : RowsM);
    const int cCount = static_cast<int>((N - nBase) < Cols ? (N - nBase) : Cols);

    const int stageAStride = mActiveMax * kSerialSwiGluDecodeShStride;
    uint16_t* sA1 = HasSkipRms ? sA0 : (sA0 + stageAStride);
    float* sInvRms = nullptr;
    if constexpr (HasSkipRms) {
        sInvRms = reinterpret_cast<float*>(sA0 + stageAStride);
        const bool writeHidden = (nGroup == 0) && (hiddenOut != nullptr);
        for (int rm = static_cast<int>(warpId); rm < mCount; rm += 2) {
            const LongType m = mBase + rm;
            const float inv = serialSwiGluSkipRmsRowWarp<T, G>(
                x + m * K, skip + m * K, gamma,
                writeHidden ? (hiddenOut + m * K) : nullptr,
                K, epsilon, vec8SkipAligned, writeHidden, lane);
            if (lane == 0) sInvRms[rm] = inv;
        }
        __syncthreads();
    }

    const T* myW = (warpId == 0) ? wGate : wUp;
    uint16_t* mySB0 = (warpId == 0) ? sBg0 : sBu0;
    uint16_t* mySB1 = (warpId == 0) ? sBg1 : sBu1;

    const bool useAsyncA = (!HasSkipRms) && alignedA;
    const bool useAsyncAny = cpAsyncB || useAsyncA;

    auto issueStage = [&](int stage, LongType kBase) {
        const int activeK = static_cast<int>(
            (K - kBase) < kSerialSwiGluDecodeTileK ? (K - kBase) : kSerialSwiGluDecodeTileK);
        uint16_t* sB = (stage == 0) ? mySB0 : mySB1;
        int c = 0;
        for (; c + 1 < cCount; c += 2) {
            serialSwiGluLoad2Rows128<T, false>(
                sB + c * kSerialSwiGluDecodeShStride, myW + (nBase + c) * K,
                sB + (c + 1) * kSerialSwiGluDecodeShStride, myW + (nBase + c + 1) * K,
                kBase, activeK, cpAsyncB, lane);
        }
        if (c < cCount) {
            serialSwiGluLoadRow128<T, false>(
                sB + c * kSerialSwiGluDecodeShStride, myW + (nBase + c) * K, kBase, activeK, cpAsyncB, lane);
        }
        if constexpr (!HasSkipRms) {
            uint16_t* sA = (stage == 0) ? sA0 : sA1;
            for (int rm = static_cast<int>(warpId) * 2; rm < mCount; rm += 4) {
                if (rm + 1 < mCount) {
                    serialSwiGluLoad2Rows128<T, true>(
                        sA + rm * kSerialSwiGluDecodeShStride, x + (mBase + rm) * K,
                        sA + (rm + 1) * kSerialSwiGluDecodeShStride, x + (mBase + rm + 1) * K,
                        kBase, activeK, alignedA, lane);
                } else {
                    serialSwiGluLoadRow128<T, true>(
                        sA + rm * kSerialSwiGluDecodeShStride, x + (mBase + rm) * K,
                        kBase, activeK, alignedA, lane);
                }
            }
        }
        if (useAsyncAny) serialSwiGluCpAsyncCommit();
    };

    const int myM = static_cast<int>(lane / Cols);
    const int myC = static_cast<int>(lane % Cols);
    const bool active = (myM < mCount) && (myC < cCount);
    float acc = 0.0f;

    const LongType numTiles = (K + kSerialSwiGluDecodeTileK - 1) / kSerialSwiGluDecodeTileK;
    issueStage(0, 0);

    for (LongType t = 0; t < numTiles; ++t) {
        const LongType kBase = t * kSerialSwiGluDecodeTileK;
        const int activeK = static_cast<int>(
            (K - kBase) < kSerialSwiGluDecodeTileK ? (K - kBase) : kSerialSwiGluDecodeTileK);
        const int curStage = static_cast<int>(t & 1);
        const bool hasNext = (t + 1) < numTiles;

        if (hasNext) {
            issueStage(curStage ^ 1, kBase + kSerialSwiGluDecodeTileK);
        }

        if constexpr (HasSkipRms) {
            for (int rm = static_cast<int>(warpId); rm < mCount; rm += 2) {
                const LongType m = mBase + rm;
                serialSwiGluFillNormActSlab<T, G, kSerialSwiGluDecodeTileK>(
                    sA0 + rm * kSerialSwiGluDecodeShStride, x + m * K + kBase, skip + m * K + kBase, gamma,
                    kBase, gammaStride, activeK, sInvRms[rm], vec8SkipAligned, lane);
            }
        }

        if (useAsyncAny) {
            if (hasNext) {
                serialSwiGluCpAsyncWait<1>();
            } else {
                serialSwiGluCpAsyncWait<0>();
            }
        }
        __syncthreads();

        if (active) {
            const uint16_t* sBRow = ((curStage == 0) ? mySB0 : mySB1) + myC * kSerialSwiGluDecodeShStride;
            const uint16_t* sARow = (HasSkipRms ? sA0 : ((curStage == 0) ? sA0 : sA1)) + myM * kSerialSwiGluDecodeShStride;
            serialSwiGluAccumSingleSlab<T, kSerialSwiGluDecodeTileK>(sARow, sBRow, activeK, acc);
        }

        if (hasNext) {
            __syncthreads();
        }
    }

    // Exchange Up accumulator from warp 1 to warp 0 via freed sBg0 scratch, then store SwiGLU.
    float* sUpAcc = reinterpret_cast<float*>(sBg0);
    if (warpId == 1 && active) {
        sUpAcc[lane] = acc;
    }
    __syncthreads();
    if (warpId == 0 && active) {
        const T gT = static_cast<T>(acc);
        const T uT = static_cast<T>(sUpAcc[lane]);
        const T sw = simdOps::Swish<T>::op(gT, nullptr);
        y[(mBase + myM) * N + (nBase + myC)] = static_cast<T>(static_cast<float>(sw) * static_cast<float>(uT));
    }
}

// Prefill kernel (M > 8): 4-warp 16x8 tile with TileK = 256 (100% active threads, minimal CTA syncs).
template <typename T, typename G, bool HasSkipRms, int RowsM, int Cols, int Warps>
static SD_KERNEL void fusedGemmSwiGLUSerialFmaPrefillKernel(
    const T* __restrict__ x, const T* __restrict__ wGate, const T* __restrict__ wUp,
    const T* __restrict__ skip, const G* __restrict__ gamma, T* __restrict__ hiddenOut,
    T* __restrict__ y, LongType M, LongType K, LongType N, LongType gammaStride,
    float epsilon, int mActiveMax, bool alignedA, bool cpAsyncB, bool vec8SkipAligned) {
    extern __shared__ uint4 serialSwiGluSmem[];
    constexpr int kStageB = Cols * kSerialSwiGluPrefillShStride;
    uint16_t* sBg0 = reinterpret_cast<uint16_t*>(serialSwiGluSmem);
    uint16_t* sBg1 = sBg0 + kStageB;
    uint16_t* sBu0 = sBg1 + kStageB;
    uint16_t* sBu1 = sBu0 + kStageB;
    uint16_t* sA0  = sBu1 + kStageB;

    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warpId = tid >> 5;

    const LongType nGroup = static_cast<LongType>(blockIdx.x);
    const LongType mGroup = static_cast<LongType>(blockIdx.y);
    const LongType nBase = nGroup * Cols;
    const LongType mBase = mGroup * RowsM;
    if (nBase >= N || mBase >= M) return;

    const int mCount = static_cast<int>((M - mBase) < RowsM ? (M - mBase) : RowsM);
    const int cCount = static_cast<int>((N - nBase) < Cols ? (N - nBase) : Cols);

    const int stageAStride = mActiveMax * kSerialSwiGluPrefillShStride;
    uint16_t* sA1 = HasSkipRms ? sA0 : (sA0 + stageAStride);
    float* sInvRms = nullptr;
    if constexpr (HasSkipRms) {
        sInvRms = reinterpret_cast<float*>(sA0 + stageAStride);
        const bool writeHidden = (nGroup == 0) && (hiddenOut != nullptr);
        for (int rm = static_cast<int>(warpId); rm < mCount; rm += Warps) {
            const LongType m = mBase + rm;
            const float inv = serialSwiGluSkipRmsRowWarp<T, G>(
                x + m * K, skip + m * K, gamma,
                writeHidden ? (hiddenOut + m * K) : nullptr,
                K, epsilon, vec8SkipAligned, writeHidden, lane);
            if (lane == 0) sInvRms[rm] = inv;
        }
        __syncthreads();
    }

    const bool useAsyncA = (!HasSkipRms) && alignedA;
    const bool useAsyncAny = cpAsyncB || useAsyncA;

    auto issueStage = [&](int stage, LongType kBase) {
        const int activeK = static_cast<int>(
            (K - kBase) < kSerialSwiGluPrefillTileK ? (K - kBase) : kSerialSwiGluPrefillTileK);
        uint16_t* sBg = (stage == 0) ? sBg0 : sBg1;
        uint16_t* sBu = (stage == 0) ? sBu0 : sBu1;
        for (int c = static_cast<int>(warpId); c < cCount; c += Warps) {
            const LongType nRow = nBase + c;
            serialSwiGluLoadRow256<T, false>(sBg + c * kSerialSwiGluPrefillShStride, wGate + nRow * K,
                                             kBase, activeK, cpAsyncB, lane);
            serialSwiGluLoadRow256<T, false>(sBu + c * kSerialSwiGluPrefillShStride, wUp + nRow * K,
                                             kBase, activeK, cpAsyncB, lane);
        }
        if constexpr (!HasSkipRms) {
            uint16_t* sA = (stage == 0) ? sA0 : sA1;
            for (int rm = static_cast<int>(warpId); rm < mCount; rm += Warps) {
                const LongType m = mBase + rm;
                serialSwiGluLoadRow256<T, true>(sA + rm * kSerialSwiGluPrefillShStride, x + m * K,
                                                kBase, activeK, alignedA, lane);
            }
        }
        if (useAsyncAny) serialSwiGluCpAsyncCommit();
    };

    const int myM = static_cast<int>(tid / Cols);
    const int myC = static_cast<int>(tid % Cols);
    const bool active = (myM < mCount) && (myC < cCount);
    float accG = 0.0f;
    float accU = 0.0f;

    const LongType numTiles = (K + kSerialSwiGluPrefillTileK - 1) / kSerialSwiGluPrefillTileK;
    issueStage(0, 0);

    for (LongType t = 0; t < numTiles; ++t) {
        const LongType kBase = t * kSerialSwiGluPrefillTileK;
        const int activeK = static_cast<int>(
            (K - kBase) < kSerialSwiGluPrefillTileK ? (K - kBase) : kSerialSwiGluPrefillTileK);
        const int curStage = static_cast<int>(t & 1);
        const bool hasNext = (t + 1) < numTiles;

        if (hasNext) {
            issueStage(curStage ^ 1, kBase + kSerialSwiGluPrefillTileK);
        }

        if constexpr (HasSkipRms) {
            for (int rm = static_cast<int>(warpId); rm < mCount; rm += Warps) {
                const LongType m = mBase + rm;
                serialSwiGluFillNormActSlab<T, G, kSerialSwiGluPrefillTileK>(
                    sA0 + rm * kSerialSwiGluPrefillShStride, x + m * K + kBase, skip + m * K + kBase, gamma,
                    kBase, gammaStride, activeK, sInvRms[rm], vec8SkipAligned, lane);
            }
        }

        if (useAsyncAny) {
            if (hasNext) {
                serialSwiGluCpAsyncWait<1>();
            } else {
                serialSwiGluCpAsyncWait<0>();
            }
        }
        __syncthreads();

        if (active) {
            const uint16_t* sBgRow = ((curStage == 0) ? sBg0 : sBg1) + myC * kSerialSwiGluPrefillShStride;
            const uint16_t* sBuRow = ((curStage == 0) ? sBu0 : sBu1) + myC * kSerialSwiGluPrefillShStride;
            const uint16_t* sARow = (HasSkipRms ? sA0 : ((curStage == 0) ? sA0 : sA1)) + myM * kSerialSwiGluPrefillShStride;
            serialSwiGluAccumDualSlab<T, kSerialSwiGluPrefillTileK>(sARow, sBgRow, sBuRow, activeK, accG, accU);
        }

        if (hasNext) {
            __syncthreads();
        }
    }

    if (active) {
        const T gT = static_cast<T>(accG);
        const T uT = static_cast<T>(accU);
        const T sw = simdOps::Swish<T>::op(gT, nullptr);
        y[(mBase + myM) * N + (nBase + myC)] = static_cast<T>(static_cast<float>(sw) * static_cast<float>(uT));
    }
}

template <typename T, typename G, bool HasSkipRms, int RowsM, int Cols>
static void launchSerialSwiGluSingleWarp(cudaStream_t* stream, const dim3& dims,
                                         const T* xPtr, const T* wGatePtr, const T* wUpPtr,
                                         const T* skipPtr, const G* gammaPtr, T* hiddenOutPtr, T* yPtr,
                                         LongType M, LongType K, LongType N, LongType gammaStride,
                                         float epsF, bool alignedA, bool cpAsyncB, bool vec8SkipAligned) {
    static bool configured = false;
    if (!configured) {
        // Max-shared carveout (100 KB SMEM / 28 KB L1 on Ada) fits all 7/7 blocks/SM at
        // 13.7 KB/block (M=5, Cols=4, TileK=256) while keeping 28 KB L1 for 2-10 KB x.
        cudaFuncSetAttribute(fusedGemmSwiGLUSerialFmaSingleWarpKernel<T, G, HasSkipRms, RowsM, Cols>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        configured = true;
    }
    const LongType nGroups = (N + Cols - 1) / Cols;
    const LongType mGroups = (M + RowsM - 1) / RowsM;
    const int mActiveMax = static_cast<int>(M < RowsM ? M : RowsM);

    const size_t bTotalBytes = static_cast<size_t>(4 * Cols * kSerialSwiGluPrefillShStride) * sizeof(uint16_t);
    const size_t aStages = HasSkipRms ? 1u : 2u;
    size_t aBytes = aStages * static_cast<size_t>(mActiveMax * kSerialSwiGluPrefillShStride) * sizeof(uint16_t);
    if constexpr (HasSkipRms) {
        aBytes += static_cast<size_t>(mActiveMax) * sizeof(float);
    }
    const size_t shmemBytes = std::max<size_t>(dims.z, (bTotalBytes + aBytes + 15u) & ~size_t(15u));
    const dim3 grid(static_cast<unsigned int>(nGroups), static_cast<unsigned int>(mGroups), 1u);
    const dim3 block(kFusedSwiGLUWarpSize, 1u, 1u);
    fusedGemmSwiGLUSerialFmaSingleWarpKernel<T, G, HasSkipRms, RowsM, Cols><<<grid, block, shmemBytes, *stream>>>(
        xPtr, wGatePtr, wUpPtr, skipPtr, gammaPtr, hiddenOutPtr, yPtr,
        M, K, N, gammaStride, epsF, mActiveMax, alignedA, cpAsyncB, vec8SkipAligned);
}

template <typename T, typename G, bool HasSkipRms, int RowsM, int Cols>
static void launchSerialSwiGluSplitWarp(cudaStream_t* stream, const dim3& dims,
                                        const T* xPtr, const T* wGatePtr, const T* wUpPtr,
                                        const T* skipPtr, const G* gammaPtr, T* hiddenOutPtr, T* yPtr,
                                        LongType M, LongType K, LongType N, LongType gammaStride,
                                        float epsF, bool alignedA, bool cpAsyncB, bool vec8SkipAligned) {
    static bool configured = false;
    if (!configured) {
        // Max-shared carveout (100 KB SMEM / 28 KB L1 on Ada) fits all 14/14 blocks/SM (28 warps/SM)
        // at 4.9 KB/block (M=5, Cols=2, TileK=128) while keeping 28 KB L1 for 10 KB x.
        cudaFuncSetAttribute(fusedGemmSwiGLUSerialFmaSplitWarpKernel<T, G, HasSkipRms, RowsM, Cols>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        configured = true;
    }
    const LongType nGroups = (N + Cols - 1) / Cols;
    const LongType mGroups = (M + RowsM - 1) / RowsM;
    const int mActiveMax = static_cast<int>(M < RowsM ? M : RowsM);

    const size_t bTotalBytes = static_cast<size_t>(4 * Cols * kSerialSwiGluDecodeShStride) * sizeof(uint16_t);
    const size_t aStages = HasSkipRms ? 1u : 2u;
    size_t aBytes = aStages * static_cast<size_t>(mActiveMax * kSerialSwiGluDecodeShStride) * sizeof(uint16_t);
    if constexpr (HasSkipRms) {
        aBytes += static_cast<size_t>(mActiveMax) * sizeof(float);
    }
    const size_t shmemBytes = std::max<size_t>(dims.z, (bTotalBytes + aBytes + 15u) & ~size_t(15u));
    const dim3 grid(static_cast<unsigned int>(nGroups), static_cast<unsigned int>(mGroups), 1u);
    const dim3 block(2u * kFusedSwiGLUWarpSize, 1u, 1u);
    fusedGemmSwiGLUSerialFmaSplitWarpKernel<T, G, HasSkipRms, RowsM, Cols><<<grid, block, shmemBytes, *stream>>>(
        xPtr, wGatePtr, wUpPtr, skipPtr, gammaPtr, hiddenOutPtr, yPtr,
        M, K, N, gammaStride, epsF, mActiveMax, alignedA, cpAsyncB, vec8SkipAligned);
}

template <typename T, typename G, bool HasSkipRms, int RowsM, int Cols, int Warps>
static void launchSerialSwiGluPrefill(cudaStream_t* stream, const dim3& dims,
                                      const T* xPtr, const T* wGatePtr, const T* wUpPtr,
                                      const T* skipPtr, const G* gammaPtr, T* hiddenOutPtr, T* yPtr,
                                      LongType M, LongType K, LongType N, LongType gammaStride,
                                      float epsF, bool alignedA, bool cpAsyncB, bool vec8SkipAligned) {
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(fusedGemmSwiGLUSerialFmaPrefillKernel<T, G, HasSkipRms, RowsM, Cols, Warps>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        configured = true;
    }
    const LongType nGroups = (N + Cols - 1) / Cols;
    const LongType mGroups = (M + RowsM - 1) / RowsM;
    const int mActiveMax = static_cast<int>(M < RowsM ? M : RowsM);

    const size_t bTotalBytes = static_cast<size_t>(4 * Cols * kSerialSwiGluPrefillShStride) * sizeof(uint16_t);
    const size_t aStages = HasSkipRms ? 1u : 2u;
    size_t aBytes = aStages * static_cast<size_t>(mActiveMax * kSerialSwiGluPrefillShStride) * sizeof(uint16_t);
    if constexpr (HasSkipRms) {
        aBytes += static_cast<size_t>(mActiveMax) * sizeof(float);
    }
    const size_t shmemBytes = std::max<size_t>(dims.z, (bTotalBytes + aBytes + 15u) & ~size_t(15u));
    const dim3 grid(static_cast<unsigned int>(nGroups), static_cast<unsigned int>(mGroups), 1u);
    const dim3 block(static_cast<unsigned int>(Warps * kFusedSwiGLUWarpSize), 1u, 1u);
    fusedGemmSwiGLUSerialFmaPrefillKernel<T, G, HasSkipRms, RowsM, Cols, Warps><<<grid, block, shmemBytes, *stream>>>(
        xPtr, wGatePtr, wUpPtr, skipPtr, gammaPtr, hiddenOutPtr, yPtr,
        M, K, N, gammaStride, epsF, mActiveMax, alignedA, cpAsyncB, vec8SkipAligned);
}

template <typename T, typename G, bool HasSkipRms>
static bool launchFusedGemmSwiGLUSerialFmaImpl(LaunchContext* context, NDArray* x, NDArray* wGate,
                                               NDArray* wUp, NDArray* output, NDArray* skip,
                                               NDArray* gamma, NDArray* hiddenOut, double epsilon,
                                               LongType M, LongType K, LongType N) {
    const dim3 dims = getLaunchDims("mixed_gemv_columns");
    if (dims.x == 0 || dims.y < 2u * kFusedSwiGLUWarpSize) return false;

    NDArray::prepareSpecialUse({output, hiddenOut}, {x, wGate, wUp, skip, gamma});
    const auto* xPtr = static_cast<const T*>(x->specialBuffer());
    const auto* wGatePtr = static_cast<const T*>(wGate->specialBuffer());
    const auto* wUpPtr = static_cast<const T*>(wUp->specialBuffer());
    const auto* skipPtr = HasSkipRms ? static_cast<const T*>(skip->specialBuffer()) : nullptr;
    const auto* gammaPtr = HasSkipRms ? static_cast<const G*>(gamma->specialBuffer()) : nullptr;
    auto* hiddenOutPtr = (HasSkipRms && hiddenOut != nullptr) ? static_cast<T*>(hiddenOut->specialBuffer()) : nullptr;
    auto* yPtr = static_cast<T*>(output->specialBuffer());
    if (xPtr == nullptr || wGatePtr == nullptr || wUpPtr == nullptr || yPtr == nullptr) return false;

    const LongType gammaStride = HasSkipRms ? gamma->strideAt(0) : 1;
    const float epsF = static_cast<float>(epsilon);
    const bool kMul8 = (K & 7) == 0;
    const bool cpAsyncB = kMul8 && ((reinterpret_cast<uintptr_t>(wGatePtr) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(wUpPtr) & 15u) == 0u);
    const bool alignedA = kMul8 && ((reinterpret_cast<uintptr_t>(xPtr) & 15u) == 0u);
    const bool vec8SkipAligned =
        HasSkipRms && kMul8 && ((reinterpret_cast<uintptr_t>(xPtr) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(skipPtr) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(gammaPtr) & 15u) == 0u) &&
        (hiddenOutPtr == nullptr || ((reinterpret_cast<uintptr_t>(hiddenOutPtr) & 15u) == 0u));

    cudaStream_t* stream = context->getCudaStream();
    if (M > 8 && dims.y >= 4u * kFusedSwiGLUWarpSize) {
        launchSerialSwiGluPrefill<T, G, HasSkipRms, 16, 8, 4>(
            stream, dims, xPtr, wGatePtr, wUpPtr, skipPtr, gammaPtr, hiddenOutPtr, yPtr,
            M, K, N, gammaStride, epsF, alignedA, cpAsyncB, vec8SkipAligned);
    } else if (N > 512) {
        // Cols=2 launches 14.0 blocks/SM at N=3584 with dual-row 32-lane cp.async and
        // parallel Gate/Up warps (halving the serial FMA chain per warp vs SingleWarp at M=1).
        launchSerialSwiGluSplitWarp<T, G, HasSkipRms, 8, 2>(
            stream, dims, xPtr, wGatePtr, wUpPtr, skipPtr, gammaPtr, hiddenOutPtr, yPtr,
            M, K, N, gammaStride, epsF, alignedA, cpAsyncB, vec8SkipAligned);
    } else if (M == 1) {
        launchSerialSwiGluSingleWarp<T, G, HasSkipRms, 8, 1>(
            stream, dims, xPtr, wGatePtr, wUpPtr, skipPtr, gammaPtr, hiddenOutPtr, yPtr,
            M, K, N, gammaStride, epsF, alignedA, cpAsyncB, vec8SkipAligned);
    } else {
        launchSerialSwiGluSplitWarp<T, G, HasSkipRms, 8, 1>(
            stream, dims, xPtr, wGatePtr, wUpPtr, skipPtr, gammaPtr, hiddenOutPtr, yPtr,
            M, K, N, gammaStride, epsF, alignedA, cpAsyncB, vec8SkipAligned);
    }

    if (!DebugHelper::streamIsBeingCaptured(stream)) {
        DebugHelper::checkGlobalErrorCode("fusedGemmSwiGLUSerialFmaKernel failed");
    }
    NDArray::registerSpecialUse({output, hiddenOut}, {x, wGate, wUp, skip, gamma});
    return true;
}

template <typename T>
static bool dispatchFusedGemmSwiGLUSerialFma(LaunchContext* context, NDArray* x, NDArray* wGate,
                                             NDArray* wUp, NDArray* output, NDArray* skip,
                                             NDArray* gamma, NDArray* hiddenOut, double epsilon,
                                             LongType M, LongType K, LongType N) {
    const bool hasSkipRms = (skip != nullptr && gamma != nullptr);
    if (!hasSkipRms) {
        return launchFusedGemmSwiGLUSerialFmaImpl<T, T, false>(
            context, x, wGate, wUp, output, nullptr, nullptr, nullptr, epsilon, M, K, N);
    }
    if (gamma->dataType() == x->dataType()) {
        return launchFusedGemmSwiGLUSerialFmaImpl<T, T, true>(
            context, x, wGate, wUp, output, skip, gamma, hiddenOut, epsilon, M, K, N);
    }
    if (gamma->dataType() == DataType::FLOAT32) {
        return launchFusedGemmSwiGLUSerialFmaImpl<T, float, true>(
            context, x, wGate, wUp, output, skip, gamma, hiddenOut, epsilon, M, K, N);
    }
    return false;
}

}  // namespace

bool tryFusedGemmSwiGLUSerialFma(LaunchContext* context, NDArray* x, NDArray* wGate, NDArray* wUp,
                                 NDArray* output, NDArray* skip, NDArray* gamma,
                                 NDArray* hiddenOut, double epsilon) {
    if (context == nullptr || x == nullptr || wGate == nullptr || wUp == nullptr || output == nullptr) {
        return false;
    }
    if (x->isEmpty() || wGate->isEmpty() || wUp->isEmpty() || output->isEmpty()) return false;
    const DataType dt = x->dataType();
    if (dt != DataType::HALF && dt != DataType::BFLOAT16) return false;
    if (wGate->dataType() != dt || wUp->dataType() != dt || output->dataType() != dt) return false;
    if (wGate->rankOf() != 2 || wUp->rankOf() != 2) return false;

    const LongType N = wGate->sizeAt(0);
    const LongType K = wGate->sizeAt(1);
    if (K <= 0 || N <= 0 || wUp->sizeAt(0) != N || wUp->sizeAt(1) != K || x->sizeAt(-1) != K) return false;
    const LongType M = x->lengthOf() / K;
    if (M <= 0 || output->lengthOf() != M * N) return false;
    if (N > 2147483647LL || M > 65535LL * 16LL) return false;

    if (x->ordering() != 'c' || !shape::strideDescendingCAscendingF(x->shapeInfo())) return false;
    if (output->ordering() != 'c' || !shape::strideDescendingCAscendingF(output->shapeInfo())) return false;
    if (wGate->ordering() != 'c' || !shape::strideDescendingCAscendingF(wGate->shapeInfo()) ||
        wGate->strideAt(1) != 1 || wGate->strideAt(0) != K) return false;
    if (wUp->ordering() != 'c' || !shape::strideDescendingCAscendingF(wUp->shapeInfo()) ||
        wUp->strideAt(1) != 1 || wUp->strideAt(0) != K) return false;
    if (output->dataBuffer() == x->dataBuffer() || output->dataBuffer() == wGate->dataBuffer() ||
        output->dataBuffer() == wUp->dataBuffer()) return false;

    const bool hasSkipRms = (skip != nullptr || gamma != nullptr);
    if (hasSkipRms) {
        if (skip == nullptr || gamma == nullptr) return false;
        if (skip->isEmpty() || gamma->isEmpty()) return false;
        if (skip->dataType() != dt || skip->lengthOf() != M * K) return false;
        if (gamma->rankOf() != 1 || gamma->lengthOf() != K) return false;
        if (gamma->dataType() != dt && gamma->dataType() != DataType::FLOAT32) return false;
        if (skip->ordering() != 'c' || !shape::strideDescendingCAscendingF(skip->shapeInfo())) return false;
        if (output->dataBuffer() == skip->dataBuffer() || output->dataBuffer() == gamma->dataBuffer()) return false;
        if (hiddenOut != nullptr) {
            if (hiddenOut->isEmpty() || hiddenOut->dataType() != dt || hiddenOut->lengthOf() != M * K) return false;
            if (hiddenOut->ordering() != 'c' || !shape::strideDescendingCAscendingF(hiddenOut->shapeInfo())) return false;
            if (hiddenOut->dataBuffer() == x->dataBuffer() || hiddenOut->dataBuffer() == skip->dataBuffer() ||
                hiddenOut->dataBuffer() == gamma->dataBuffer() || hiddenOut->dataBuffer() == output->dataBuffer()) {
                return false;
            }
        }
    }

#ifdef HAS_FLOAT16
    if (dt == DataType::HALF) {
        return dispatchFusedGemmSwiGLUSerialFma<float16>(context, x, wGate, wUp, output,
                                                         skip, gamma, hiddenOut, epsilon, M, K, N);
    }
#endif
#ifdef HAS_BFLOAT16
    if (dt == DataType::BFLOAT16) {
        return dispatchFusedGemmSwiGLUSerialFma<bfloat16>(context, x, wGate, wUp, output,
                                                          skip, gamma, hiddenOut, epsilon, M, K, N);
    }
#endif
    return false;
}
#endif  // NOT_EXCLUDED(OP_fused_gemm_swiglu)

}  // namespace helpers
}  // namespace ops
}  // namespace sd
