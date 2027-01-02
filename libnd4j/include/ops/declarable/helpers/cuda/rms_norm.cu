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

#include <system/op_boilerplate.h>
// fused_rms_norm_swiglu (helpers/impl) and fused_norm_quantize (generic/nn) are two independent
// consumers of this file's rmsNorm/kernels; both guards must stay so either op alone pulls this in.
#if NOT_EXCLUDED(OP_rms_norm) || NOT_EXCLUDED(OP_skip_rms_norm) || NOT_EXCLUDED(OP_rms_norm_linear) || \
    NOT_EXCLUDED(OP_fused_rms_norm_swiglu) || NOT_EXCLUDED(OP_fused_norm_quantize)
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <helpers/DebugHelper.h>
#include <graph/gpu/CapturedDeviceScratch.h>
#include <ops/declarable/helpers/modelopt_linear.h>
#include <array/NDArrayFactory.h>
#include <array/DataTypeUtils.h>
#include <execution/cuda/LaunchDims.h>
#include <graph/kernelspec/ReduceBlock.h>
#include <helpers/MmulHelper.h>
#include <ops/op_types.h>
#include <ops/declarable/helpers/rms_norm.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>
#include <ops/declarable/helpers/cuda/rms_norm_launch.cuh>

namespace sd {
namespace ops {
namespace helpers {

template <typename G, typename AccT>
SD_DEVICE SD_INLINE AccT rmsLoadGamma(const G* __restrict__ ptr) {
    if constexpr (std::is_same<G, float>::value || std::is_same<G, double>::value) {
        return static_cast<AccT>(__ldg(ptr));
#if defined(HAS_FLOAT16)
    } else if constexpr (std::is_same<G, float16>::value) {
        const unsigned short raw = __ldg(reinterpret_cast<const unsigned short*>(ptr));
        return static_cast<AccT>(__half2float(__ushort_as_half(raw)));
#endif
#if defined(HAS_BFLOAT16)
    } else if constexpr (std::is_same<G, bfloat16>::value) {
        const unsigned short raw = __ldg(reinterpret_cast<const unsigned short*>(ptr));
        return static_cast<AccT>(__uint_as_float(static_cast<unsigned int>(raw) << 16));
#endif
    } else {
        return static_cast<AccT>(*ptr);
    }
}

template <typename G, typename AccT>
SD_DEVICE SD_INLINE void rmsLoadGamma4(const G* __restrict__ ptr, AccT (&out)[4]) {
    if constexpr (std::is_same<G, float>::value && std::is_same<AccT, float>::value) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(ptr));
        out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
    } else {
        out[0] = rmsLoadGamma<G, AccT>(ptr + 0);
        out[1] = rmsLoadGamma<G, AccT>(ptr + 1);
        out[2] = rmsLoadGamma<G, AccT>(ptr + 2);
        out[3] = rmsLoadGamma<G, AccT>(ptr + 3);
    }
}

template <typename T>
SD_DEVICE SD_INLINE void rmsUnpack8ToFloat(uint4 raw, float (&out)[8]) {
    static_assert(sizeof(T) == 2, "rmsUnpack8ToFloat requires 2-byte element type");
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
#if defined(HAS_FLOAT16)
        if constexpr (std::is_same<T, float16>::value) {
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&w[p]));
            out[p * 2 + 0] = f2.x;
            out[p * 2 + 1] = f2.y;
            continue;
        }
#endif
#if defined(HAS_BFLOAT16)
        if constexpr (std::is_same<T, bfloat16>::value) {
            out[p * 2 + 0] = __uint_as_float((w[p] & 0xFFFFu) << 16);
            out[p * 2 + 1] = __uint_as_float(w[p] & 0xFFFF0000u);
            continue;
        }
#endif
        const unsigned short lo = static_cast<unsigned short>(w[p] & 0xFFFFu);
        const unsigned short hi = static_cast<unsigned short>(w[p] >> 16);
        T t0, t1;
        memcpy(&t0, &lo, 2);
        memcpy(&t1, &hi, 2);
        out[p * 2 + 0] = static_cast<float>(t0);
        out[p * 2 + 1] = static_cast<float>(t1);
    }
}

template <typename T>
SD_DEVICE SD_INLINE void rmsUnpack4ToFloat(uint2 raw, float (&out)[4]) {
    static_assert(sizeof(T) == 2, "rmsUnpack4ToFloat requires 2-byte element type");
    const uint32_t w[2] = {raw.x, raw.y};
#pragma unroll
    for (int p = 0; p < 2; ++p) {
#if defined(HAS_FLOAT16)
        if constexpr (std::is_same<T, float16>::value) {
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&w[p]));
            out[p * 2 + 0] = f2.x;
            out[p * 2 + 1] = f2.y;
            continue;
        }
#endif
#if defined(HAS_BFLOAT16)
        if constexpr (std::is_same<T, bfloat16>::value) {
            out[p * 2 + 0] = __uint_as_float((w[p] & 0xFFFFu) << 16);
            out[p * 2 + 1] = __uint_as_float(w[p] & 0xFFFF0000u);
            continue;
        }
#endif
        const unsigned short lo = static_cast<unsigned short>(w[p] & 0xFFFFu);
        const unsigned short hi = static_cast<unsigned short>(w[p] >> 16);
        T t0, t1;
        memcpy(&t0, &lo, 2);
        memcpy(&t1, &hi, 2);
        out[p * 2 + 0] = static_cast<float>(t0);
        out[p * 2 + 1] = static_cast<float>(t1);
    }
}

template <typename Z>
SD_DEVICE SD_INLINE uint32_t rmsPackPair16FromFloat(float loF, float hiF) {
    static_assert(sizeof(Z) == 2, "rmsPackPair16FromFloat requires 2-byte element type");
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
    const Z z0 = static_cast<Z>(loF);
    const Z z1 = static_cast<Z>(hiF);
    unsigned short lo = 0, hi = 0;
    memcpy(&lo, &z0, 2);
    memcpy(&hi, &z1, 2);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

template <typename Z>
SD_DEVICE SD_INLINE uint2 rmsPack4FromFloat(float f0, float f1, float f2, float f3) {
    return make_uint2(rmsPackPair16FromFloat<Z>(f0, f1), rmsPackPair16FromFloat<Z>(f2, f3));
}

template <typename Z>
SD_DEVICE SD_INLINE uint4 rmsPack8FromFloat(const float (&in)[8]) {
    static_assert(sizeof(Z) == 2, "rmsPack8FromFloat requires 2-byte element type");
    return make_uint4(
        rmsPackPair16FromFloat<Z>(in[0], in[1]),
        rmsPackPair16FromFloat<Z>(in[2], in[3]),
        rmsPackPair16FromFloat<Z>(in[4], in[5]),
        rmsPackPair16FromFloat<Z>(in[6], in[7]));
}

template <typename Z>
SD_DEVICE SD_INLINE uint32_t rmsFiniteAbsMaxPair16(uint32_t word, uint32_t curMax) {
    constexpr uint32_t kInfBits = std::is_same<Z, bfloat16>::value ? 0x7F80u : 0x7C00u;
    const uint32_t a0 = word & 0x7FFFu;
    const uint32_t a1 = (word >> 16) & 0x7FFFu;
    if (a0 < kInfBits && a0 > curMax) curMax = a0;
    if (a1 < kInfBits && a1 > curMax) curMax = a1;
    return curMax;
}

template <typename Z>
SD_DEVICE SD_INLINE uint32_t rmsFiniteAbsMaxVec8(uint4 packed, uint32_t curMax) {
    curMax = rmsFiniteAbsMaxPair16<Z>(packed.x, curMax);
    curMax = rmsFiniteAbsMaxPair16<Z>(packed.y, curMax);
    curMax = rmsFiniteAbsMaxPair16<Z>(packed.z, curMax);
    curMax = rmsFiniteAbsMaxPair16<Z>(packed.w, curMax);
    return curMax;
}

template <typename Z>
SD_DEVICE SD_INLINE void rmsEmitBlockAmax16(uint32_t localMaxBits, float* scratch, uint32_t* __restrict__ amaxBitsOut) {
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
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int numWarps = static_cast<int>(blockDim.x + 31) >> 5;
    if (lane == 0) scratch[warp] = localMax;
    __syncthreads();
    if (warp == 0) {
        float bMax = (lane < numWarps) ? scratch[lane] : 0.0f;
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

// Dedicated 6-CTA/SM pure dense-C 16-bit vec8 bit-exact RMSNorm kernel (no skip/hidden,
// cols % 8 == 0, 16B aligned x/z). Splitting from monolithic rmsNormDenseBitExactKernel lowers
// registers to <=40 (6 CTAs/SM = 1536 threads/SM on sm_121 with 10-13 KB SMEM/CTA) while preserving
// the exact ascending i = tid + k*256 sumSq order. When kEmitAmax=true, piggybacks the exact finite
// abs-max reduction of the stored 16-bit output into amaxBitsOut once per CTA.
template <typename T, typename G, typename Z, bool kEmitAmax = false>
SD_KERNEL __launch_bounds__(256, kEmitAmax ? 5 : 6) void rmsNormDenseVec8PureKernel(
    const T* x, const G* __restrict__ g, Z* z,
    LongType rows, LongType cols, double epsilon,
    uint32_t* __restrict__ amaxBitsOut = nullptr) {
    static_assert(sizeof(T) == 2 && sizeof(Z) == 2, "rmsNormDenseVec8PureKernel requires 2-byte T/Z");
    extern __shared__ double rmsShared[];
    float* scratch = reinterpret_cast<float*>(rmsShared);
    __shared__ float inv;
    const LongType bd = static_cast<LongType>(blockDim.x);
    const LongType tid = static_cast<LongType>(threadIdx.x);
    const LongType reduceElems = ((bd / RMS_WARP_SIZE) + 3) & ~static_cast<LongType>(3);
    T* sRowT = reinterpret_cast<T*>(scratch + reduceElems);
    uint4* sVec = reinterpret_cast<uint4*>(sRowT);
    const LongType vecCols = cols >> 3;
    const LongType bd2 = bd << 1;
    const LongType step4 = bd << 2;
    uint32_t localMaxBits = 0u;

    for (LongType row = blockIdx.x; row < rows; row += gridDim.x) {
        const LongType off = row * cols;
        const uint4* xVec = reinterpret_cast<const uint4*>(x + off);
        uint4* zVec = reinterpret_cast<uint4*>(z + off);

        LongType v = tid;
        for (; v + bd < vecCols; v += bd2) {
            const uint4 r0 = xVec[v];
            const uint4 r1 = xVec[v + bd];
            sVec[v]      = r0;
            sVec[v + bd] = r1;
        }
        if (v < vecCols) {
            sVec[v] = xVec[v];
        }
        __syncthreads();

        float sumSq = 0.0f;
        LongType i = tid;
        for (; i + bd * 3 < cols; i += step4) {
            const float a0 = static_cast<float>(sRowT[i]);
            const float a1 = static_cast<float>(sRowT[i + bd]);
            const float a2 = static_cast<float>(sRowT[i + bd * 2]);
            const float a3 = static_cast<float>(sRowT[i + bd * 3]);
            sumSq += a0 * a0;
            sumSq += a1 * a1;
            sumSq += a2 * a2;
            sumSq += a3 * a3;
        }
        for (; i < cols; i += bd) {
            const float a = static_cast<float>(sRowT[i]);
            sumSq += a * a;
        }

        const float total = sd::device::blockReduceSum(sumSq, scratch);
        if (threadIdx.x == 0)
            inv = 1.0f / math::sd_sqrt<float, float>(total / static_cast<float>(cols) + static_cast<float>(epsilon));
        __syncthreads();
        const float invVal = inv;

        if (g != nullptr) {
            for (LongType u = tid; u < vecCols; u += bd) {
                float af[8], g0[4], g1[4];
                rmsUnpack8ToFloat<T>(sVec[u], af);
                rmsLoadGamma4<G, float>(g + (u << 3) + 0, g0);
                rmsLoadGamma4<G, float>(g + (u << 3) + 4, g1);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    af[k]     = af[k]     * invVal * g0[k];
                    af[k + 4] = af[k + 4] * invVal * g1[k];
                }
                const uint4 packed = rmsPack8FromFloat<Z>(af);
                zVec[u] = packed;
                if constexpr (kEmitAmax) {
                    localMaxBits = rmsFiniteAbsMaxVec8<Z>(packed, localMaxBits);
                }
            }
        } else {
            for (LongType u = tid; u < vecCols; u += bd) {
                float af[8];
                rmsUnpack8ToFloat<T>(sVec[u], af);
#pragma unroll
                for (int k = 0; k < 8; ++k) af[k] = af[k] * invVal;
                const uint4 packed = rmsPack8FromFloat<Z>(af);
                zVec[u] = packed;
                if constexpr (kEmitAmax) {
                    localMaxBits = rmsFiniteAbsMaxVec8<Z>(packed, localMaxBits);
                }
            }
        }
        if (row + gridDim.x < rows) __syncthreads();
    }
    if constexpr (kEmitAmax) {
        rmsEmitBlockAmax16<Z>(localMaxBits, scratch, amaxBitsOut);
    }
}

// Dedicated zero-spill dense-C 16-bit vec8 bit-exact Skip-RMSNorm kernel (skip != nullptr,
// cols % 8 == 0, 16B aligned x/skip/z/hidden). When kEmitAmax=true, piggybacks the exact finite
// abs-max reduction of the stored 16-bit output into amaxBitsOut once per CTA.
template <typename T, typename G, typename Z, bool kEmitAmax = false>
SD_KERNEL __launch_bounds__(256, 4) void rmsNormDenseVec8SkipKernel(
    const T* x, const G* __restrict__ g, Z* z,
    const T* skip, T* hidden,
    LongType rows, LongType cols, double epsilon, bool streamLoad,
    uint32_t* __restrict__ amaxBitsOut = nullptr) {
    static_assert(sizeof(T) == 2 && sizeof(Z) == 2, "rmsNormDenseVec8SkipKernel requires 2-byte T/Z");
    extern __shared__ double rmsShared[];
    float* scratch = reinterpret_cast<float*>(rmsShared);
    __shared__ float inv;
    const LongType bd = static_cast<LongType>(blockDim.x);
    const LongType tid = static_cast<LongType>(threadIdx.x);
    const LongType reduceElems = ((bd / RMS_WARP_SIZE) + 3) & ~static_cast<LongType>(3);
    float* sRowAcc = scratch + reduceElems;
    float4* sAccVec = reinterpret_cast<float4*>(sRowAcc);
    const LongType vecCols = cols >> 3;
    const LongType step4 = bd << 2;
    uint32_t localMaxBits = 0u;

    for (LongType row = blockIdx.x; row < rows; row += gridDim.x) {
        const LongType off = row * cols;
        const uint4* xVec = reinterpret_cast<const uint4*>(x + off);
        const uint4* sVec = reinterpret_cast<const uint4*>(skip + off);
        uint4* hVec = hidden != nullptr ? reinterpret_cast<uint4*>(hidden + off) : nullptr;
        uint4* zVec = reinterpret_cast<uint4*>(z + off);

        for (LongType v = tid; v < vecCols; v += bd) {
            const uint4 rx = xVec[v];
            const uint4 rs = sVec[v];
            float xf[8], sf[8];
            rmsUnpack8ToFloat<T>(rx, xf);
            rmsUnpack8ToFloat<T>(rs, sf);
#pragma unroll
            for (int k = 0; k < 8; ++k) xf[k] += sf[k];
            sAccVec[(v << 1) + 0] = make_float4(xf[0], xf[1], xf[2], xf[3]);
            sAccVec[(v << 1) + 1] = make_float4(xf[4], xf[5], xf[6], xf[7]);
            if (hVec != nullptr) hVec[v] = rmsPack8FromFloat<T>(xf);
        }
        __syncthreads();

        float sumSq = 0.0f;
        LongType i = tid;
        for (; i + bd * 3 < cols; i += step4) {
            const float a0 = sRowAcc[i];
            const float a1 = sRowAcc[i + bd];
            const float a2 = sRowAcc[i + bd * 2];
            const float a3 = sRowAcc[i + bd * 3];
            sumSq += a0 * a0;
            sumSq += a1 * a1;
            sumSq += a2 * a2;
            sumSq += a3 * a3;
        }
        for (; i < cols; i += bd) {
            const float a = sRowAcc[i];
            sumSq += a * a;
        }

        const float total = sd::device::blockReduceSum(sumSq, scratch);
        if (threadIdx.x == 0)
            inv = 1.0f / math::sd_sqrt<float, float>(total / static_cast<float>(cols) + static_cast<float>(epsilon));
        __syncthreads();
        const float invVal = inv;

        if (g != nullptr) {
            for (LongType u = tid; u < vecCols; u += bd) {
                const float4 a0 = sAccVec[(u << 1) + 0];
                const float4 a1 = sAccVec[(u << 1) + 1];
                float g0[4], g1[4];
                rmsLoadGamma4<G, float>(g + (u << 3) + 0, g0);
                rmsLoadGamma4<G, float>(g + (u << 3) + 4, g1);
                float outF[8] = {
                    a0.x * invVal * g0[0], a0.y * invVal * g0[1],
                    a0.z * invVal * g0[2], a0.w * invVal * g0[3],
                    a1.x * invVal * g1[0], a1.y * invVal * g1[1],
                    a1.z * invVal * g1[2], a1.w * invVal * g1[3]
                };
                const uint4 packed = rmsPack8FromFloat<Z>(outF);
                zVec[u] = packed;
                if constexpr (kEmitAmax) {
                    localMaxBits = rmsFiniteAbsMaxVec8<Z>(packed, localMaxBits);
                }
            }
        } else {
            for (LongType u = tid; u < vecCols; u += bd) {
                const float4 a0 = sAccVec[(u << 1) + 0];
                const float4 a1 = sAccVec[(u << 1) + 1];
                float outF[8] = {
                    a0.x * invVal, a0.y * invVal, a0.z * invVal, a0.w * invVal,
                    a1.x * invVal, a1.y * invVal, a1.z * invVal, a1.w * invVal
                };
                const uint4 packed = rmsPack8FromFloat<Z>(outF);
                zVec[u] = packed;
                if constexpr (kEmitAmax) {
                    localMaxBits = rmsFiniteAbsMaxVec8<Z>(packed, localMaxBits);
                }
            }
        }
        if (row + gridDim.x < rows) __syncthreads();
    }
    if constexpr (kEmitAmax) {
        rmsEmitBlockAmax16<Z>(localMaxBits, scratch, amaxBitsOut);
    }
}

// Lean bit-exact kernel for dense-C or 2-level strided rows with unit gamma stride and no bias
// (covers all LLM hidden-dim rms_norm/skip_rms_norm rows cols=5120/5376/6656 and global-attention
// headDim=512 views). Splitting out of monolithic rmsNormKernel eliminates 4 inlined rmsRowOffset
// calls (which inflated register pressure to 112-120 regs/thread = 2 CTAs/SM), caps registers via
// __launch_bounds__(256, 4), halves shared memory for pure rms_norm on FP16/BF16 by caching raw T
// (exact bit-for-bit promotion), and preserves the exact i = tid + k*256 blockReduceSum tree.
template <typename T, typename G, typename Z>
SD_KERNEL __launch_bounds__(256, 4) void rmsNormDenseBitExactKernel(
    const T* x, const G* __restrict__ g, Z* z,
    const T* skip, T* hidden,
    LongType rows, LongType cols,
    LongType xInnerRows, LongType xOuterStride, bool xDense,
    LongType zInnerRows, LongType zOuterStride, bool zDense,
    double epsilon, bool useSharedRowT, bool useSharedRowAcc) {
    using AccT = typename simdOps::AggregateType<typename math::promote_type3<T, G, Z>::type>::type;
    extern __shared__ double rmsShared[];
    AccT* scratch = reinterpret_cast<AccT*>(rmsShared);
    __shared__ AccT inv;
    const LongType bd = static_cast<LongType>(blockDim.x);
    const LongType tid = static_cast<LongType>(threadIdx.x);
    const LongType reduceElems = ((bd / RMS_WARP_SIZE) + 3) & ~static_cast<LongType>(3);
    AccT* sRowAcc = useSharedRowAcc ? (scratch + reduceElems) : nullptr;
    T* sRowT = useSharedRowT ? reinterpret_cast<T*>(scratch + reduceElems) : nullptr;
    const bool useReg2 = (!useSharedRowT) && (cols <= bd * 2);
    const bool useReg4 = (!useSharedRowT) && (!useReg2) && (cols <= bd * 4);
    constexpr bool kVec8Eligible = (sizeof(T) == 2) && (sizeof(Z) == 2) && std::is_same<AccT, float>::value;
    const bool vec8Cols = kVec8Eligible && ((cols & 7) == 0);
    const bool gVec4 = (g == nullptr) || (!std::is_same<G, float>::value) ||
                       ((reinterpret_cast<uintptr_t>(g) & 15u) == 0u);
    const bool xNoAliasZ = (reinterpret_cast<const void*>(x) != reinterpret_cast<const void*>(z));

    for (LongType row = blockIdx.x; row < rows; row += gridDim.x) {
        const LongType xo = xDense
            ? (row * cols)
            : ((row / xInnerRows) * xOuterStride + (row % xInnerRows) * cols);
        const LongType zo = zDense
            ? (row * cols)
            : ((row / zInnerRows) * zOuterStride + (row % zInnerRows) * cols);
        const LongType so = (skip != nullptr) ? (row * cols) : 0;
        const LongType ho = (hidden != nullptr) ? (row * cols) : 0;
        const bool xRowVec8 = vec8Cols && ((reinterpret_cast<uintptr_t>(x + xo) & 15u) == 0u);
        const bool zRowVec8 = vec8Cols && ((reinterpret_cast<uintptr_t>(z + zo) & 15u) == 0u);
        const bool skipRowVec8 = vec8Cols && (skip == nullptr || ((reinterpret_cast<uintptr_t>(skip + so) & 15u) == 0u));
        const bool hiddenRowVec8 = vec8Cols && (hidden == nullptr || ((reinterpret_cast<uintptr_t>(hidden + ho) & 15u) == 0u));

        auto loadElem = [&](LongType i) -> AccT {
            AccT v = static_cast<AccT>(x[xo + i]);
            if (skip != nullptr) v += static_cast<AccT>(skip[so + i]);
            return v;
        };
        auto storeElem = [&](LongType i, AccT v, AccT invVal) {
            const AccT scale = g != nullptr ? rmsLoadGamma<G, AccT>(g + i) : AccT(1);
            z[zo + i] = static_cast<Z>(v * invVal * scale);
            if (hidden != nullptr) hidden[ho + i] = static_cast<T>(v);
        };

        AccT v0 = 0, v1 = 0, v2 = 0, v3 = 0;
        AccT sumSq = 0;
        const LongType step4 = bd << 2;
        if (useReg2) {
            const LongType i0 = tid;
            const LongType i1 = tid + bd;
            if (i0 < cols) { v0 = loadElem(i0); sumSq += v0 * v0; }
            if (i1 < cols) { v1 = loadElem(i1); sumSq += v1 * v1; }
        } else if (useReg4) {
            const LongType i0 = tid;
            const LongType i1 = tid + bd;
            const LongType i2 = tid + bd * 2;
            const LongType i3 = tid + bd * 3;
            if (i0 < cols) { v0 = loadElem(i0); sumSq += v0 * v0; }
            if (i1 < cols) { v1 = loadElem(i1); sumSq += v1 * v1; }
            if (i2 < cols) { v2 = loadElem(i2); sumSq += v2 * v2; }
            if (i3 < cols) { v3 = loadElem(i3); sumSq += v3 * v3; }
        } else if (useSharedRowT) {
            if constexpr (kVec8Eligible) {
                if (xRowVec8) {
                    const uint4* xVec = reinterpret_cast<const uint4*>(x + xo);
                    uint4* sVec = reinterpret_cast<uint4*>(sRowT);
                    const LongType vecCols = cols >> 3;
                    const LongType bd2 = bd << 1;
                    LongType v = tid;
                    if (xNoAliasZ) {
                        for (; v + bd < vecCols; v += bd2) {
                            const uint4 r0 = __ldcs(xVec + v);
                            const uint4 r1 = __ldcs(xVec + v + bd);
                            sVec[v] = r0;
                            sVec[v + bd] = r1;
                        }
                        for (; v < vecCols; v += bd) {
                            sVec[v] = __ldcs(xVec + v);
                        }
                    } else {
                        for (; v + bd < vecCols; v += bd2) {
                            const uint4 r0 = xVec[v];
                            const uint4 r1 = xVec[v + bd];
                            sVec[v] = r0;
                            sVec[v + bd] = r1;
                        }
                        for (; v < vecCols; v += bd) {
                            sVec[v] = xVec[v];
                        }
                    }
                    __syncthreads();
                    LongType i = tid;
                    for (; i + bd * 3 < cols; i += step4) {
                        const AccT a0 = static_cast<AccT>(sRowT[i]);
                        const AccT a1 = static_cast<AccT>(sRowT[i + bd]);
                        const AccT a2 = static_cast<AccT>(sRowT[i + bd * 2]);
                        const AccT a3 = static_cast<AccT>(sRowT[i + bd * 3]);
                        sumSq += a0 * a0;
                        sumSq += a1 * a1;
                        sumSq += a2 * a2;
                        sumSq += a3 * a3;
                    }
                    for (; i < cols; i += bd) {
                        const AccT v = static_cast<AccT>(sRowT[i]);
                        sumSq += v * v;
                    }
                } else {
                    LongType i = tid;
                    for (; i + bd * 3 < cols; i += step4) {
                        const T r0 = x[xo + i];
                        const T r1 = x[xo + i + bd];
                        const T r2 = x[xo + i + bd * 2];
                        const T r3 = x[xo + i + bd * 3];
                        sRowT[i]          = r0;
                        sRowT[i + bd]     = r1;
                        sRowT[i + bd * 2] = r2;
                        sRowT[i + bd * 3] = r3;
                        const AccT a0 = static_cast<AccT>(r0);
                        const AccT a1 = static_cast<AccT>(r1);
                        const AccT a2 = static_cast<AccT>(r2);
                        const AccT a3 = static_cast<AccT>(r3);
                        sumSq += a0 * a0;
                        sumSq += a1 * a1;
                        sumSq += a2 * a2;
                        sumSq += a3 * a3;
                    }
                    for (; i < cols; i += bd) {
                        const T raw = x[xo + i];
                        sRowT[i] = raw;
                        const AccT v = static_cast<AccT>(raw);
                        sumSq += v * v;
                    }
                }
            } else {
                // 4-deep prefetched loads with strict ascending i = tid + k*bd addition order (bit-exact).
                LongType i = tid;
                for (; i + bd * 3 < cols; i += step4) {
                    const T r0 = x[xo + i];
                    const T r1 = x[xo + i + bd];
                    const T r2 = x[xo + i + bd * 2];
                    const T r3 = x[xo + i + bd * 3];
                    sRowT[i]          = r0;
                    sRowT[i + bd]     = r1;
                    sRowT[i + bd * 2] = r2;
                    sRowT[i + bd * 3] = r3;
                    const AccT a0 = static_cast<AccT>(r0);
                    const AccT a1 = static_cast<AccT>(r1);
                    const AccT a2 = static_cast<AccT>(r2);
                    const AccT a3 = static_cast<AccT>(r3);
                    sumSq += a0 * a0;
                    sumSq += a1 * a1;
                    sumSq += a2 * a2;
                    sumSq += a3 * a3;
                }
                for (; i < cols; i += bd) {
                    const T raw = x[xo + i];
                    sRowT[i] = raw;
                    const AccT v = static_cast<AccT>(raw);
                    sumSq += v * v;
                }
            }
        } else if (useSharedRowAcc) {
            if constexpr (kVec8Eligible) {
                if (skip != nullptr && xRowVec8 && skipRowVec8 && hiddenRowVec8) {
                    const uint4* xVec8 = reinterpret_cast<const uint4*>(x + xo);
                    const uint4* sVec8 = reinterpret_cast<const uint4*>(skip + so);
                    uint4* hVec8 = hidden != nullptr ? reinterpret_cast<uint4*>(hidden + ho) : nullptr;
                    float4* sAccVec = reinterpret_cast<float4*>(sRowAcc);
                    const LongType vec8Cols = cols >> 3;
                    const bool skipNoAliasOut =
                        xNoAliasZ &&
                        (reinterpret_cast<const void*>(skip) != reinterpret_cast<const void*>(z)) &&
                        (hidden == nullptr ||
                         ((reinterpret_cast<const void*>(x) != reinterpret_cast<const void*>(hidden)) &&
                          (reinterpret_cast<const void*>(skip) != reinterpret_cast<const void*>(hidden))));
                    for (LongType v = tid; v < vec8Cols; v += bd) {
                        const uint4 rx = skipNoAliasOut ? __ldcs(xVec8 + v) : xVec8[v];
                        const uint4 rs = skipNoAliasOut ? __ldcs(sVec8 + v) : sVec8[v];
                        float xf[8], sf[8];
                        rmsUnpack8ToFloat<T>(rx, xf);
                        rmsUnpack8ToFloat<T>(rs, sf);
#pragma unroll
                        for (int k = 0; k < 8; ++k) xf[k] += sf[k];
                        sAccVec[(v << 1) + 0] = make_float4(xf[0], xf[1], xf[2], xf[3]);
                        sAccVec[(v << 1) + 1] = make_float4(xf[4], xf[5], xf[6], xf[7]);
                        if (hVec8 != nullptr) __stcs(hVec8 + v, rmsPack8FromFloat<T>(xf));
                    }
                    __syncthreads();
                    LongType i = tid;
                    for (; i + bd * 3 < cols; i += step4) {
                        const AccT a0 = sRowAcc[i];
                        const AccT a1 = sRowAcc[i + bd];
                        const AccT a2 = sRowAcc[i + bd * 2];
                        const AccT a3 = sRowAcc[i + bd * 3];
                        sumSq += a0 * a0;
                        sumSq += a1 * a1;
                        sumSq += a2 * a2;
                        sumSq += a3 * a3;
                    }
                    for (; i < cols; i += bd) {
                        const AccT v = sRowAcc[i];
                        sumSq += v * v;
                    }
                } else {
                    LongType i = tid;
                    if (skip != nullptr) {
                        for (; i + bd * 3 < cols; i += step4) {
                            const T x0 = x[xo + i];
                            const T x1 = x[xo + i + bd];
                            const T x2 = x[xo + i + bd * 2];
                            const T x3 = x[xo + i + bd * 3];
                            const T s0 = skip[so + i];
                            const T s1 = skip[so + i + bd];
                            const T s2 = skip[so + i + bd * 2];
                            const T s3 = skip[so + i + bd * 3];
                            const AccT a0 = static_cast<AccT>(x0) + static_cast<AccT>(s0);
                            const AccT a1 = static_cast<AccT>(x1) + static_cast<AccT>(s1);
                            const AccT a2 = static_cast<AccT>(x2) + static_cast<AccT>(s2);
                            const AccT a3 = static_cast<AccT>(x3) + static_cast<AccT>(s3);
                            sRowAcc[i]          = a0;
                            sRowAcc[i + bd]     = a1;
                            sRowAcc[i + bd * 2] = a2;
                            sRowAcc[i + bd * 3] = a3;
                            if (hidden != nullptr) {
                                hidden[ho + i]          = static_cast<T>(a0);
                                hidden[ho + i + bd]     = static_cast<T>(a1);
                                hidden[ho + i + bd * 2] = static_cast<T>(a2);
                                hidden[ho + i + bd * 3] = static_cast<T>(a3);
                            }
                            sumSq += a0 * a0;
                            sumSq += a1 * a1;
                            sumSq += a2 * a2;
                            sumSq += a3 * a3;
                        }
                        for (; i < cols; i += bd) {
                            const AccT v = static_cast<AccT>(x[xo + i]) + static_cast<AccT>(skip[so + i]);
                            sRowAcc[i] = v;
                            if (hidden != nullptr) hidden[ho + i] = static_cast<T>(v);
                            sumSq += v * v;
                        }
                    } else {
                        for (; i + bd * 3 < cols; i += step4) {
                            const AccT a0 = static_cast<AccT>(x[xo + i]);
                            const AccT a1 = static_cast<AccT>(x[xo + i + bd]);
                            const AccT a2 = static_cast<AccT>(x[xo + i + bd * 2]);
                            const AccT a3 = static_cast<AccT>(x[xo + i + bd * 3]);
                            sRowAcc[i]          = a0;
                            sRowAcc[i + bd]     = a1;
                            sRowAcc[i + bd * 2] = a2;
                            sRowAcc[i + bd * 3] = a3;
                            if (hidden != nullptr) {
                                hidden[ho + i]          = static_cast<T>(a0);
                                hidden[ho + i + bd]     = static_cast<T>(a1);
                                hidden[ho + i + bd * 2] = static_cast<T>(a2);
                                hidden[ho + i + bd * 3] = static_cast<T>(a3);
                            }
                            sumSq += a0 * a0;
                            sumSq += a1 * a1;
                            sumSq += a2 * a2;
                            sumSq += a3 * a3;
                        }
                        for (; i < cols; i += bd) {
                            const AccT v = static_cast<AccT>(x[xo + i]);
                            sRowAcc[i] = v;
                            if (hidden != nullptr) hidden[ho + i] = static_cast<T>(v);
                            sumSq += v * v;
                        }
                    }
                }
            } else if constexpr (std::is_same<T, float>::value && std::is_same<AccT, float>::value) {
                const bool f4Ok = ((cols & 3) == 0) &&
                    ((reinterpret_cast<uintptr_t>(x + xo) & 15u) == 0u) &&
                    (skip == nullptr || ((reinterpret_cast<uintptr_t>(skip + so) & 15u) == 0u)) &&
                    (hidden == nullptr || ((reinterpret_cast<uintptr_t>(hidden + ho) & 15u) == 0u));
                if (f4Ok) {
                    const float4* xVec4 = reinterpret_cast<const float4*>(x + xo);
                    const float4* sVec4 = skip != nullptr ? reinterpret_cast<const float4*>(skip + so) : nullptr;
                    float4* hVec4 = hidden != nullptr ? reinterpret_cast<float4*>(hidden + ho) : nullptr;
                    float4* sAccVec = reinterpret_cast<float4*>(sRowAcc);
                    const LongType vec4Cols = cols >> 2;
                    const bool noAliasOut = xNoAliasZ &&
                        (skip == nullptr || reinterpret_cast<const void*>(skip) != reinterpret_cast<const void*>(z)) &&
                        (hidden == nullptr ||
                         (reinterpret_cast<const void*>(x) != reinterpret_cast<const void*>(hidden) &&
                          (skip == nullptr || reinterpret_cast<const void*>(skip) != reinterpret_cast<const void*>(hidden))));
                    if (sVec4 != nullptr) {
                        for (LongType v = tid; v < vec4Cols; v += bd) {
                            const float4 rx = noAliasOut ? __ldcs(xVec4 + v) : xVec4[v];
                            const float4 rs = noAliasOut ? __ldcs(sVec4 + v) : sVec4[v];
                            const float4 sum = make_float4(rx.x + rs.x, rx.y + rs.y, rx.z + rs.z, rx.w + rs.w);
                            sAccVec[v] = sum;
                            if (hVec4 != nullptr) __stcs(hVec4 + v, sum);
                        }
                    } else {
                        for (LongType v = tid; v < vec4Cols; v += bd) {
                            const float4 rx = noAliasOut ? __ldcs(xVec4 + v) : xVec4[v];
                            sAccVec[v] = rx;
                            if (hVec4 != nullptr) __stcs(hVec4 + v, rx);
                        }
                    }
                    __syncthreads();
                    LongType i = tid;
                    for (; i + bd * 3 < cols; i += step4) {
                        const float a0 = sRowAcc[i];
                        const float a1 = sRowAcc[i + bd];
                        const float a2 = sRowAcc[i + bd * 2];
                        const float a3 = sRowAcc[i + bd * 3];
                        sumSq += a0 * a0;
                        sumSq += a1 * a1;
                        sumSq += a2 * a2;
                        sumSq += a3 * a3;
                    }
                    for (; i < cols; i += bd) {
                        const float v = sRowAcc[i];
                        sumSq += v * v;
                    }
                } else {
                    LongType i = tid;
                    if (skip != nullptr) {
                        for (; i + bd * 3 < cols; i += step4) {
                            const float a0 = x[xo + i] + skip[so + i];
                            const float a1 = x[xo + i + bd] + skip[so + i + bd];
                            const float a2 = x[xo + i + bd * 2] + skip[so + i + bd * 2];
                            const float a3 = x[xo + i + bd * 3] + skip[so + i + bd * 3];
                            sRowAcc[i] = a0; sRowAcc[i + bd] = a1; sRowAcc[i + bd * 2] = a2; sRowAcc[i + bd * 3] = a3;
                            if (hidden != nullptr) {
                                hidden[ho + i] = a0; hidden[ho + i + bd] = a1; hidden[ho + i + bd * 2] = a2; hidden[ho + i + bd * 3] = a3;
                            }
                            sumSq += a0 * a0; sumSq += a1 * a1; sumSq += a2 * a2; sumSq += a3 * a3;
                        }
                        for (; i < cols; i += bd) {
                            const float v = x[xo + i] + skip[so + i];
                            sRowAcc[i] = v;
                            if (hidden != nullptr) hidden[ho + i] = v;
                            sumSq += v * v;
                        }
                    } else {
                        for (; i + bd * 3 < cols; i += step4) {
                            const float a0 = x[xo + i];
                            const float a1 = x[xo + i + bd];
                            const float a2 = x[xo + i + bd * 2];
                            const float a3 = x[xo + i + bd * 3];
                            sRowAcc[i] = a0; sRowAcc[i + bd] = a1; sRowAcc[i + bd * 2] = a2; sRowAcc[i + bd * 3] = a3;
                            if (hidden != nullptr) {
                                hidden[ho + i] = a0; hidden[ho + i + bd] = a1; hidden[ho + i + bd * 2] = a2; hidden[ho + i + bd * 3] = a3;
                            }
                            sumSq += a0 * a0; sumSq += a1 * a1; sumSq += a2 * a2; sumSq += a3 * a3;
                        }
                        for (; i < cols; i += bd) {
                            const float v = x[xo + i];
                            sRowAcc[i] = v;
                            if (hidden != nullptr) hidden[ho + i] = v;
                            sumSq += v * v;
                        }
                    }
                }
            } else {
                LongType i = tid;
                if (skip != nullptr) {
                    for (; i + bd * 3 < cols; i += step4) {
                        const T x0 = x[xo + i];
                        const T x1 = x[xo + i + bd];
                        const T x2 = x[xo + i + bd * 2];
                        const T x3 = x[xo + i + bd * 3];
                        const T s0 = skip[so + i];
                        const T s1 = skip[so + i + bd];
                        const T s2 = skip[so + i + bd * 2];
                        const T s3 = skip[so + i + bd * 3];
                        const AccT a0 = static_cast<AccT>(x0) + static_cast<AccT>(s0);
                        const AccT a1 = static_cast<AccT>(x1) + static_cast<AccT>(s1);
                        const AccT a2 = static_cast<AccT>(x2) + static_cast<AccT>(s2);
                        const AccT a3 = static_cast<AccT>(x3) + static_cast<AccT>(s3);
                        sRowAcc[i]          = a0;
                        sRowAcc[i + bd]     = a1;
                        sRowAcc[i + bd * 2] = a2;
                        sRowAcc[i + bd * 3] = a3;
                        if (hidden != nullptr) {
                            hidden[ho + i]          = static_cast<T>(a0);
                            hidden[ho + i + bd]     = static_cast<T>(a1);
                            hidden[ho + i + bd * 2] = static_cast<T>(a2);
                            hidden[ho + i + bd * 3] = static_cast<T>(a3);
                        }
                        sumSq += a0 * a0;
                        sumSq += a1 * a1;
                        sumSq += a2 * a2;
                        sumSq += a3 * a3;
                    }
                    for (; i < cols; i += bd) {
                        const AccT v = static_cast<AccT>(x[xo + i]) + static_cast<AccT>(skip[so + i]);
                        sRowAcc[i] = v;
                        if (hidden != nullptr) hidden[ho + i] = static_cast<T>(v);
                        sumSq += v * v;
                    }
                } else {
                    for (; i + bd * 3 < cols; i += step4) {
                        const AccT a0 = static_cast<AccT>(x[xo + i]);
                        const AccT a1 = static_cast<AccT>(x[xo + i + bd]);
                        const AccT a2 = static_cast<AccT>(x[xo + i + bd * 2]);
                        const AccT a3 = static_cast<AccT>(x[xo + i + bd * 3]);
                        sRowAcc[i]          = a0;
                        sRowAcc[i + bd]     = a1;
                        sRowAcc[i + bd * 2] = a2;
                        sRowAcc[i + bd * 3] = a3;
                        if (hidden != nullptr) {
                            hidden[ho + i]          = static_cast<T>(a0);
                            hidden[ho + i + bd]     = static_cast<T>(a1);
                            hidden[ho + i + bd * 2] = static_cast<T>(a2);
                            hidden[ho + i + bd * 3] = static_cast<T>(a3);
                        }
                        sumSq += a0 * a0;
                        sumSq += a1 * a1;
                        sumSq += a2 * a2;
                        sumSq += a3 * a3;
                    }
                    for (; i < cols; i += bd) {
                        const AccT v = static_cast<AccT>(x[xo + i]);
                        sRowAcc[i] = v;
                        if (hidden != nullptr) hidden[ho + i] = static_cast<T>(v);
                        sumSq += v * v;
                    }
                }
            }
        } else {
            for (LongType i = tid; i < cols; i += bd) {
                const AccT v = loadElem(i);
                sumSq += v * v;
            }
        }

        const AccT total = sd::device::blockReduceSum(sumSq, scratch);
        if (threadIdx.x == 0)
            inv = AccT(1) / math::sd_sqrt<AccT, AccT>(total / AccT(cols) + AccT(epsilon));
        __syncthreads();
        const AccT invVal = inv;

        if (useReg2) {
            const LongType i0 = tid;
            const LongType i1 = tid + bd;
            if (i0 < cols) storeElem(i0, v0, invVal);
            if (i1 < cols) storeElem(i1, v1, invVal);
        } else if (useReg4) {
            const LongType i0 = tid;
            const LongType i1 = tid + bd;
            const LongType i2 = tid + bd * 2;
            const LongType i3 = tid + bd * 3;
            if (i0 < cols) storeElem(i0, v0, invVal);
            if (i1 < cols) storeElem(i1, v1, invVal);
            if (i2 < cols) storeElem(i2, v2, invVal);
            if (i3 < cols) storeElem(i3, v3, invVal);
        } else if (useSharedRowT) {
            if constexpr (kVec8Eligible) {
                if (zRowVec8 && gVec4) {
                    const uint4* sVec = reinterpret_cast<const uint4*>(sRowT);
                    uint4* zVec = reinterpret_cast<uint4*>(z + zo);
                    const LongType vecCols = cols >> 3;
                    if (g != nullptr) {
                        for (LongType v = tid; v < vecCols; v += bd) {
                            float af[8], g0[4], g1[4];
                            rmsUnpack8ToFloat<T>(sVec[v], af);
                            rmsLoadGamma4<G, float>(g + (v << 3) + 0, g0);
                            rmsLoadGamma4<G, float>(g + (v << 3) + 4, g1);
#pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                af[k]     = af[k]     * invVal * g0[k];
                                af[k + 4] = af[k + 4] * invVal * g1[k];
                            }
                            __stcs(zVec + v, rmsPack8FromFloat<Z>(af));
                        }
                    } else {
                        for (LongType v = tid; v < vecCols; v += bd) {
                            float af[8];
                            rmsUnpack8ToFloat<T>(sVec[v], af);
#pragma unroll
                            for (int k = 0; k < 8; ++k) af[k] = af[k] * invVal;
                            __stcs(zVec + v, rmsPack8FromFloat<Z>(af));
                        }
                    }
                } else {
                    LongType i = tid;
                    if (g != nullptr) {
                        for (; i + bd * 3 < cols; i += step4) {
                            const AccT a0 = static_cast<AccT>(sRowT[i]);
                            const AccT a1 = static_cast<AccT>(sRowT[i + bd]);
                            const AccT a2 = static_cast<AccT>(sRowT[i + bd * 2]);
                            const AccT a3 = static_cast<AccT>(sRowT[i + bd * 3]);
                            const AccT g0 = rmsLoadGamma<G, AccT>(g + i);
                            const AccT g1 = rmsLoadGamma<G, AccT>(g + i + bd);
                            const AccT g2 = rmsLoadGamma<G, AccT>(g + i + bd * 2);
                            const AccT g3 = rmsLoadGamma<G, AccT>(g + i + bd * 3);
                            z[zo + i]          = static_cast<Z>(a0 * invVal * g0);
                            z[zo + i + bd]     = static_cast<Z>(a1 * invVal * g1);
                            z[zo + i + bd * 2] = static_cast<Z>(a2 * invVal * g2);
                            z[zo + i + bd * 3] = static_cast<Z>(a3 * invVal * g3);
                        }
                        for (; i < cols; i += bd) {
                            z[zo + i] = static_cast<Z>(static_cast<AccT>(sRowT[i]) * invVal * rmsLoadGamma<G, AccT>(g + i));
                        }
                    } else {
                        for (; i + bd * 3 < cols; i += step4) {
                            const AccT a0 = static_cast<AccT>(sRowT[i]);
                            const AccT a1 = static_cast<AccT>(sRowT[i + bd]);
                            const AccT a2 = static_cast<AccT>(sRowT[i + bd * 2]);
                            const AccT a3 = static_cast<AccT>(sRowT[i + bd * 3]);
                            z[zo + i]          = static_cast<Z>(a0 * invVal);
                            z[zo + i + bd]     = static_cast<Z>(a1 * invVal);
                            z[zo + i + bd * 2] = static_cast<Z>(a2 * invVal);
                            z[zo + i + bd * 3] = static_cast<Z>(a3 * invVal);
                        }
                        for (; i < cols; i += bd) {
                            z[zo + i] = static_cast<Z>(static_cast<AccT>(sRowT[i]) * invVal);
                        }
                    }
                }
            } else {
                LongType i = tid;
                if (g != nullptr) {
                    for (; i + bd * 3 < cols; i += step4) {
                        const AccT a0 = static_cast<AccT>(sRowT[i]);
                        const AccT a1 = static_cast<AccT>(sRowT[i + bd]);
                        const AccT a2 = static_cast<AccT>(sRowT[i + bd * 2]);
                        const AccT a3 = static_cast<AccT>(sRowT[i + bd * 3]);
                        const AccT g0 = rmsLoadGamma<G, AccT>(g + i);
                        const AccT g1 = rmsLoadGamma<G, AccT>(g + i + bd);
                        const AccT g2 = rmsLoadGamma<G, AccT>(g + i + bd * 2);
                        const AccT g3 = rmsLoadGamma<G, AccT>(g + i + bd * 3);
                        z[zo + i]          = static_cast<Z>(a0 * invVal * g0);
                        z[zo + i + bd]     = static_cast<Z>(a1 * invVal * g1);
                        z[zo + i + bd * 2] = static_cast<Z>(a2 * invVal * g2);
                        z[zo + i + bd * 3] = static_cast<Z>(a3 * invVal * g3);
                    }
                    for (; i < cols; i += bd) {
                        z[zo + i] = static_cast<Z>(static_cast<AccT>(sRowT[i]) * invVal * rmsLoadGamma<G, AccT>(g + i));
                    }
                } else {
                    for (; i + bd * 3 < cols; i += step4) {
                        const AccT a0 = static_cast<AccT>(sRowT[i]);
                        const AccT a1 = static_cast<AccT>(sRowT[i + bd]);
                        const AccT a2 = static_cast<AccT>(sRowT[i + bd * 2]);
                        const AccT a3 = static_cast<AccT>(sRowT[i + bd * 3]);
                        z[zo + i]          = static_cast<Z>(a0 * invVal);
                        z[zo + i + bd]     = static_cast<Z>(a1 * invVal);
                        z[zo + i + bd * 2] = static_cast<Z>(a2 * invVal);
                        z[zo + i + bd * 3] = static_cast<Z>(a3 * invVal);
                    }
                    for (; i < cols; i += bd) {
                        z[zo + i] = static_cast<Z>(static_cast<AccT>(sRowT[i]) * invVal);
                    }
                }
            }
        } else if (useSharedRowAcc) {
            if constexpr (kVec8Eligible) {
                if (zRowVec8 && gVec4) {
                    const float4* sAccVec = reinterpret_cast<const float4*>(sRowAcc);
                    uint4* zVec8 = reinterpret_cast<uint4*>(z + zo);
                    const LongType vec8Cols = cols >> 3;
                    if (g != nullptr) {
                        for (LongType v = tid; v < vec8Cols; v += bd) {
                            const float4 a0 = sAccVec[(v << 1) + 0];
                            const float4 a1 = sAccVec[(v << 1) + 1];
                            float g0[4], g1[4];
                            rmsLoadGamma4<G, float>(g + (v << 3) + 0, g0);
                            rmsLoadGamma4<G, float>(g + (v << 3) + 4, g1);
                            float outF[8] = {
                                a0.x * invVal * g0[0], a0.y * invVal * g0[1],
                                a0.z * invVal * g0[2], a0.w * invVal * g0[3],
                                a1.x * invVal * g1[0], a1.y * invVal * g1[1],
                                a1.z * invVal * g1[2], a1.w * invVal * g1[3]
                            };
                            __stcs(zVec8 + v, rmsPack8FromFloat<Z>(outF));
                        }
                    } else {
                        for (LongType v = tid; v < vec8Cols; v += bd) {
                            const float4 a0 = sAccVec[(v << 1) + 0];
                            const float4 a1 = sAccVec[(v << 1) + 1];
                            float outF[8] = {
                                a0.x * invVal, a0.y * invVal, a0.z * invVal, a0.w * invVal,
                                a1.x * invVal, a1.y * invVal, a1.z * invVal, a1.w * invVal
                            };
                            __stcs(zVec8 + v, rmsPack8FromFloat<Z>(outF));
                        }
                    }
                } else {
                    LongType i = tid;
                    if (g != nullptr) {
                        for (; i + bd * 3 < cols; i += step4) {
                            const AccT a0 = sRowAcc[i];
                            const AccT a1 = sRowAcc[i + bd];
                            const AccT a2 = sRowAcc[i + bd * 2];
                            const AccT a3 = sRowAcc[i + bd * 3];
                            const AccT g0 = rmsLoadGamma<G, AccT>(g + i);
                            const AccT g1 = rmsLoadGamma<G, AccT>(g + i + bd);
                            const AccT g2 = rmsLoadGamma<G, AccT>(g + i + bd * 2);
                            const AccT g3 = rmsLoadGamma<G, AccT>(g + i + bd * 3);
                            z[zo + i]          = static_cast<Z>(a0 * invVal * g0);
                            z[zo + i + bd]     = static_cast<Z>(a1 * invVal * g1);
                            z[zo + i + bd * 2] = static_cast<Z>(a2 * invVal * g2);
                            z[zo + i + bd * 3] = static_cast<Z>(a3 * invVal * g3);
                        }
                        for (; i < cols; i += bd) {
                            z[zo + i] = static_cast<Z>(sRowAcc[i] * invVal * rmsLoadGamma<G, AccT>(g + i));
                        }
                    } else {
                        for (; i + bd * 3 < cols; i += step4) {
                            const AccT a0 = sRowAcc[i];
                            const AccT a1 = sRowAcc[i + bd];
                            const AccT a2 = sRowAcc[i + bd * 2];
                            const AccT a3 = sRowAcc[i + bd * 3];
                            z[zo + i]          = static_cast<Z>(a0 * invVal);
                            z[zo + i + bd]     = static_cast<Z>(a1 * invVal);
                            z[zo + i + bd * 2] = static_cast<Z>(a2 * invVal);
                            z[zo + i + bd * 3] = static_cast<Z>(a3 * invVal);
                        }
                        for (; i < cols; i += bd) {
                            z[zo + i] = static_cast<Z>(sRowAcc[i] * invVal);
                        }
                    }
                }
            } else if constexpr (std::is_same<T, float>::value && std::is_same<AccT, float>::value &&
                                 (std::is_same<Z, float>::value || sizeof(Z) == 2)) {
                const bool zVecOk = ((cols & 3) == 0) && gVec4 &&
                    (std::is_same<Z, float>::value
                         ? ((reinterpret_cast<uintptr_t>(z + zo) & 15u) == 0u)
                         : ((reinterpret_cast<uintptr_t>(z + zo) & 7u) == 0u));
                if (zVecOk) {
                    const float4* sAccVec = reinterpret_cast<const float4*>(sRowAcc);
                    const LongType vec4Cols = cols >> 2;
                    auto storeOut4 = [&](LongType v, float o0, float o1, float o2, float o3) {
                        if constexpr (std::is_same<Z, float>::value) {
                            __stcs(reinterpret_cast<float4*>(z + zo) + v, make_float4(o0, o1, o2, o3));
                        } else if constexpr (std::is_same<Z, bfloat16>::value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                            const __nv_bfloat162 b01 = __floats2bfloat162_rn(o0, o1);
                            const __nv_bfloat162 b23 = __floats2bfloat162_rn(o2, o3);
                            __stcs(reinterpret_cast<uint2*>(z + zo) + v,
                                   make_uint2(*reinterpret_cast<const uint32_t*>(&b01),
                                              *reinterpret_cast<const uint32_t*>(&b23)));
#else
                            Z* dst = z + zo + (v << 2);
                            dst[0] = static_cast<Z>(o0); dst[1] = static_cast<Z>(o1);
                            dst[2] = static_cast<Z>(o2); dst[3] = static_cast<Z>(o3);
#endif
                        } else if constexpr (std::is_same<Z, float16>::value) {
                            const __half2 h01 = __floats2half2_rn(o0, o1);
                            const __half2 h23 = __floats2half2_rn(o2, o3);
                            __stcs(reinterpret_cast<uint2*>(z + zo) + v,
                                   make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                              *reinterpret_cast<const uint32_t*>(&h23)));
                        } else {
                            Z* dst = z + zo + (v << 2);
                            dst[0] = static_cast<Z>(o0); dst[1] = static_cast<Z>(o1);
                            dst[2] = static_cast<Z>(o2); dst[3] = static_cast<Z>(o3);
                        }
                    };
                    if (g != nullptr) {
                        for (LongType v = tid; v < vec4Cols; v += bd) {
                            const float4 a = sAccVec[v];
                            float g0[4];
                            rmsLoadGamma4<G, float>(g + (v << 2), g0);
                            storeOut4(v, a.x * invVal * g0[0], a.y * invVal * g0[1],
                                         a.z * invVal * g0[2], a.w * invVal * g0[3]);
                        }
                    } else {
                        for (LongType v = tid; v < vec4Cols; v += bd) {
                            const float4 a = sAccVec[v];
                            storeOut4(v, a.x * invVal, a.y * invVal, a.z * invVal, a.w * invVal);
                        }
                    }
                } else {
                    LongType i = tid;
                    if (g != nullptr) {
                        for (; i + bd * 3 < cols; i += step4) {
                            z[zo + i]          = static_cast<Z>(sRowAcc[i] * invVal * rmsLoadGamma<G, float>(g + i));
                            z[zo + i + bd]     = static_cast<Z>(sRowAcc[i + bd] * invVal * rmsLoadGamma<G, float>(g + i + bd));
                            z[zo + i + bd * 2] = static_cast<Z>(sRowAcc[i + bd * 2] * invVal * rmsLoadGamma<G, float>(g + i + bd * 2));
                            z[zo + i + bd * 3] = static_cast<Z>(sRowAcc[i + bd * 3] * invVal * rmsLoadGamma<G, float>(g + i + bd * 3));
                        }
                        for (; i < cols; i += bd) {
                            z[zo + i] = static_cast<Z>(sRowAcc[i] * invVal * rmsLoadGamma<G, float>(g + i));
                        }
                    } else {
                        for (; i + bd * 3 < cols; i += step4) {
                            z[zo + i]          = static_cast<Z>(sRowAcc[i] * invVal);
                            z[zo + i + bd]     = static_cast<Z>(sRowAcc[i + bd] * invVal);
                            z[zo + i + bd * 2] = static_cast<Z>(sRowAcc[i + bd * 2] * invVal);
                            z[zo + i + bd * 3] = static_cast<Z>(sRowAcc[i + bd * 3] * invVal);
                        }
                        for (; i < cols; i += bd) {
                            z[zo + i] = static_cast<Z>(sRowAcc[i] * invVal);
                        }
                    }
                }
            } else {
                LongType i = tid;
                if (g != nullptr) {
                    for (; i + bd * 3 < cols; i += step4) {
                        const AccT a0 = sRowAcc[i];
                        const AccT a1 = sRowAcc[i + bd];
                        const AccT a2 = sRowAcc[i + bd * 2];
                        const AccT a3 = sRowAcc[i + bd * 3];
                        const AccT g0 = rmsLoadGamma<G, AccT>(g + i);
                        const AccT g1 = rmsLoadGamma<G, AccT>(g + i + bd);
                        const AccT g2 = rmsLoadGamma<G, AccT>(g + i + bd * 2);
                        const AccT g3 = rmsLoadGamma<G, AccT>(g + i + bd * 3);
                        z[zo + i]          = static_cast<Z>(a0 * invVal * g0);
                        z[zo + i + bd]     = static_cast<Z>(a1 * invVal * g1);
                        z[zo + i + bd * 2] = static_cast<Z>(a2 * invVal * g2);
                        z[zo + i + bd * 3] = static_cast<Z>(a3 * invVal * g3);
                    }
                    for (; i < cols; i += bd) {
                        z[zo + i] = static_cast<Z>(sRowAcc[i] * invVal * rmsLoadGamma<G, AccT>(g + i));
                    }
                } else {
                    for (; i + bd * 3 < cols; i += step4) {
                        const AccT a0 = sRowAcc[i];
                        const AccT a1 = sRowAcc[i + bd];
                        const AccT a2 = sRowAcc[i + bd * 2];
                        const AccT a3 = sRowAcc[i + bd * 3];
                        z[zo + i]          = static_cast<Z>(a0 * invVal);
                        z[zo + i + bd]     = static_cast<Z>(a1 * invVal);
                        z[zo + i + bd * 2] = static_cast<Z>(a2 * invVal);
                        z[zo + i + bd * 3] = static_cast<Z>(a3 * invVal);
                    }
                    for (; i < cols; i += bd) {
                        z[zo + i] = static_cast<Z>(sRowAcc[i] * invVal);
                    }
                }
            }
        } else {
            for (LongType i = tid; i < cols; i += bd) {
                const AccT v = loadElem(i);
                storeElem(i, v, invVal);
            }
        }
        if (row + gridDim.x < rows) __syncthreads();
    }
}

// Optional skip/bias/hidden operands fuse the residual addition without an
// intermediate low-precision store. Each operand keeps its own view strides;
// dense-C operands bypass per-row INDEX2COORDS/COORDS2INDEX completely.
template <typename T, typename G, typename Z>
SD_KERNEL void rmsNormKernel(const T* x, const G* g, Z* z,
                            const T* skip, const T* bias, T* hidden,
                            const LongType* xInfo, const LongType* zInfo,
                            const LongType* sInfo, const LongType* hInfo,
                            LongType gs, LongType bs, LongType rows, LongType cols, double epsilon,
                            bool xDenseC, bool zDenseC, bool sDenseC, bool hDenseC,
                            bool useSharedRow) {
    using AccT = typename simdOps::AggregateType<typename math::promote_type3<T, G, Z>::type>::type;
    extern __shared__ double rmsShared[];
    AccT* scratch = reinterpret_cast<AccT*>(rmsShared);
    __shared__ AccT inv;
    const LongType xs = xDenseC ? 1 : shape::stride(xInfo)[shape::rank(xInfo) - 1];
    const LongType zs = zDenseC ? 1 : shape::stride(zInfo)[shape::rank(zInfo) - 1];
    const LongType ss = skip != nullptr ? (sDenseC ? 1 : shape::stride(sInfo)[shape::rank(sInfo) - 1]) : 0;
    const LongType hs = hidden != nullptr ? (hDenseC ? 1 : shape::stride(hInfo)[shape::rank(hInfo) - 1]) : 0;
    // Cache x (+ skip + bias) in up to 4 explicit scalar registers for cols <= 4*bd, or in
    // bank-conflict-free shared memory (sRow) for wide LLM rows (e.g. 4096..6656) so Pass 2
    // eliminates the second global DRAM read of x/skip while keeping Pass-1 reduction order bit-exact.
    const LongType bd = static_cast<LongType>(blockDim.x);
    const LongType tid = static_cast<LongType>(threadIdx.x);
    const LongType reduceElems = ((bd / RMS_WARP_SIZE) + 3) & ~static_cast<LongType>(3);
    AccT* sRow = useSharedRow ? (scratch + reduceElems) : nullptr;
    const bool useReg1 = cols <= bd;
    const bool useReg4 = (!useReg1) && (cols <= bd * 4);
    for (LongType row = blockIdx.x; row < rows; row += gridDim.x) {
        const LongType xo = row == 0 ? 0 : (xDenseC ? row * cols : rmsRowOffset(row, xInfo));
        const LongType zo = row == 0 ? 0 : (zDenseC ? row * cols : rmsRowOffset(row, zInfo));
        const LongType so =
            (skip != nullptr && row != 0) ? (sDenseC ? row * cols : rmsRowOffset(row, sInfo)) : 0;
        const LongType ho =
            (hidden != nullptr && row != 0) ? (hDenseC ? row * cols : rmsRowOffset(row, hInfo)) : 0;
        auto loadElem = [&](LongType i) -> AccT {
            AccT v = static_cast<AccT>(x[xo + i * xs]);
            if (skip != nullptr) v += static_cast<AccT>(skip[so + i * ss]);
            if (bias != nullptr) v += static_cast<AccT>(bias[i * bs]);
            return v;
        };
        auto storeElem = [&](LongType i, AccT v, AccT invVal) {
            const AccT scale = g != nullptr ? rmsLoadGamma<G, AccT>(g + i * gs) : AccT(1);
            z[zo + i * zs] = static_cast<Z>(v * invVal * scale);
            if (hidden != nullptr) hidden[ho + i * hs] = static_cast<T>(v);
        };
        AccT v0 = 0, v1 = 0, v2 = 0, v3 = 0;
        AccT sumSq = 0;
        if (useReg1) {
            if (tid < cols) {
                v0 = loadElem(tid);
                sumSq = v0 * v0;
            }
        } else if (useReg4) {
            const LongType i0 = tid;
            const LongType i1 = tid + bd;
            const LongType i2 = tid + bd * 2;
            const LongType i3 = tid + bd * 3;
            if (i0 < cols) { v0 = loadElem(i0); sumSq += v0 * v0; }
            if (i1 < cols) { v1 = loadElem(i1); sumSq += v1 * v1; }
            if (i2 < cols) { v2 = loadElem(i2); sumSq += v2 * v2; }
            if (i3 < cols) { v3 = loadElem(i3); sumSq += v3 * v3; }
        } else {
            for (LongType i = tid; i < cols; i += bd) {
                const AccT v = loadElem(i);
                if (useSharedRow) sRow[i] = v;
                sumSq += v * v;
            }
        }
        const AccT total = sd::device::blockReduceSum(sumSq, scratch);
        if (threadIdx.x == 0)
            inv = AccT(1) / math::sd_sqrt<AccT, AccT>(total / AccT(cols) + AccT(epsilon));
        __syncthreads();
        const AccT invVal = inv;
        if (useReg1) {
            if (tid < cols) storeElem(tid, v0, invVal);
        } else if (useReg4) {
            const LongType i0 = tid;
            const LongType i1 = tid + bd;
            const LongType i2 = tid + bd * 2;
            const LongType i3 = tid + bd * 3;
            if (i0 < cols) storeElem(i0, v0, invVal);
            if (i1 < cols) storeElem(i1, v1, invVal);
            if (i2 < cols) storeElem(i2, v2, invVal);
            if (i3 < cols) storeElem(i3, v3, invVal);
        } else {
            for (LongType i = tid; i < cols; i += bd) {
                const AccT v = useSharedRow ? sRow[i] : loadElem(i);
                storeElem(i, v, invVal);
            }
        }
        // Shared inv/scratch/sRow must not be reused until every lane finishes.
        if (row + gridDim.x < rows) __syncthreads();
    }
}

// Bit-exact 0-barrier 1-warp-per-row kernel for dense-C or 2-level strided RMS
// normalization (e.g. Qwen3.6 GDN Q/K views [1, L, 16, 128] sliced from [1, L, 10240])
// when cols <= 256 and dims.y == 256 (matching rmsNormRowBlock() / device::blockReduceSum
// raw bits). Each warp processes one full row using MAX_SLICES coalesced 32-lane
// slices, holds gamma in registers across the warp's grid-stride loop, and folds
// the slice sums in the exact 8-warp tree order of device::blockReduceSum with
// zero shared memory and zero __syncthreads() barriers.
template <typename T, typename G, typename Z, int MAX_SLICES>
SD_KERNEL __launch_bounds__(256, 4) void rmsNormWarpBitExactKernel(const T* x, const G* __restrict__ g, Z* z,
                                         LongType gs, LongType rows, LongType cols,
                                         LongType xInnerRows, LongType xOuterStride, bool xDense,
                                         LongType zInnerRows, LongType zOuterStride, bool zDense,
                                         double epsilon) {
    using AccT = typename simdOps::AggregateType<typename math::promote_type3<T, G, Z>::type>::type;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const unsigned int warpInBlock = threadIdx.x >> 5;
    const unsigned int warpsPerBlock = blockDim.x >> 5;
    const LongType globalWarp = static_cast<LongType>(blockIdx.x) * warpsPerBlock + warpInBlock;
    const LongType totalWarps = static_cast<LongType>(gridDim.x) * warpsPerBlock;
    const bool useLdg = (static_cast<const void*>(x) != static_cast<const void*>(z));
    const bool fitU32 = (rows <= 0xffffffffLL);
    const uint32_t xInnerU32 = static_cast<uint32_t>(xInnerRows);
    const uint32_t zInnerU32 = static_cast<uint32_t>(zInnerRows);

    AccT gReg[MAX_SLICES];
#pragma unroll
    for (int s = 0; s < MAX_SLICES; ++s) {
        const LongType c = static_cast<LongType>(s * 32 + lane);
        gReg[s] = (g != nullptr && c < cols) ? rmsLoadGamma<G, AccT>(g + c * gs) : AccT(1);
    }

    for (LongType row = globalWarp; row < rows; row += totalWarps) {
        LongType xOff;
        if (xDense) {
            xOff = row * cols;
        } else if (fitU32) {
            const uint32_t r32 = static_cast<uint32_t>(row);
            const uint32_t q = r32 / xInnerU32;
            const uint32_t rem = r32 - q * xInnerU32;
            xOff = static_cast<LongType>(q) * xOuterStride + static_cast<LongType>(rem) * cols;
        } else {
            const LongType q = row / xInnerRows;
            xOff = q * xOuterStride + (row - q * xInnerRows) * cols;
        }
        LongType zOff;
        if (zDense) {
            zOff = row * cols;
        } else if (fitU32) {
            const uint32_t r32 = static_cast<uint32_t>(row);
            const uint32_t q = r32 / zInnerU32;
            const uint32_t rem = r32 - q * zInnerU32;
            zOff = static_cast<LongType>(q) * zOuterStride + static_cast<LongType>(rem) * cols;
        } else {
            const LongType q = row / zInnerRows;
            zOff = q * zOuterStride + (row - q * zInnerRows) * cols;
        }
        const T* xRow = x + xOff;
        Z* zRow = z + zOff;
        AccT v[MAX_SLICES];
        AccT w[MAX_SLICES];
        // Issue all MAX_SLICES loads back-to-back for 4x/8x memory-level parallelism
        // before running the bit-exact warp reduction tree.
#pragma unroll
        for (int s = 0; s < MAX_SLICES; ++s) {
            const LongType c = static_cast<LongType>(s * 32 + lane);
            if (c < cols) {
                v[s] = useLdg ? rmsLoadGamma<T, AccT>(xRow + c) : static_cast<AccT>(xRow[c]);
            } else {
                v[s] = AccT(0);
            }
        }
#pragma unroll
        for (int s = 0; s < MAX_SLICES; ++s) {
            w[s] = sd::device::warpReduceSum<AccT>(v[s] * v[s]);
        }
        AccT invVal = AccT(0);
        if (lane == 0) {
            AccT total;
            if constexpr (MAX_SLICES == 4) {
                total = (w[0] + w[2]) + (w[1] + w[3]);
            } else {
                total = ((w[0] + w[4]) + (w[2] + w[6])) + ((w[1] + w[5]) + (w[3] + w[7]));
            }
            invVal = AccT(1) / math::sd_sqrt<AccT, AccT>(total / AccT(cols) + AccT(epsilon));
        }
        invVal = __shfl_sync(0xffffffffu, invVal, 0);
#pragma unroll
        for (int s = 0; s < MAX_SLICES; ++s) {
            const LongType c = static_cast<LongType>(s * 32 + lane);
            if (c < cols) {
                zRow[c] = static_cast<Z>(v[s] * invVal * gReg[s]);
            }
        }
    }
}

static bool rmsDetect2LevelStrided(NDArray* arr, LongType rows, LongType cols, bool denseC,
                                   LongType& innerRowsOut, LongType& outerStrideOut, bool& denseOut) {
    if (denseC) {
        innerRowsOut = rows;
        outerStrideOut = rows * cols;
        denseOut = true;
        return true;
    }
    const int r = arr->rankOf();
    if (r < 2 || arr->strideAt(-1) != 1) return false;
    LongType expected = cols;
    LongType inner = 1;
    int splitDim = r - 2;
    while (splitDim >= 0 && (arr->sizeAt(splitDim) == 1 || arr->strideAt(splitDim) == expected)) {
        inner *= arr->sizeAt(splitDim);
        expected *= arr->sizeAt(splitDim);
        --splitDim;
    }
    if (splitDim < 0) {
        innerRowsOut = rows;
        outerStrideOut = rows * cols;
        denseOut = true;
        return true;
    }
    const LongType outerS = arr->strideAt(splitDim);
    if (outerS <= 0 || inner <= 0) return false;
    LongType expOuter = outerS * arr->sizeAt(splitDim);
    for (int d = splitDim - 1; d >= 0; --d) {
        if (arr->sizeAt(d) != 1 && arr->strideAt(d) != expOuter) return false;
        expOuter *= arr->sizeAt(d);
    }
    innerRowsOut = inner;
    outerStrideOut = outerS;
    denseOut = false;
    return true;
}

template <typename T, typename G, typename Z = T>
static void launchRmsNorm(LaunchContext* context, NDArray* input, NDArray* gamma, NDArray* output,
                          NDArray* skip, NDArray* bias, NDArray* hidden, double epsilon) {
    const LongType cols = input->sizeAt(-1), rows = input->lengthOf() / cols;
    const dim3 dims = rmsLaunchDims(context, cols);
    using AccT = typename simdOps::AggregateType<typename math::promote_type3<T, G, Z>::type>::type;
    const bool xDenseC = kernelspec::VendorTensorLayout::fromShapeInfo(input->shapeInfo()).isDenseC();
    const bool zDenseC = kernelspec::VendorTensorLayout::fromShapeInfo(output->shapeInfo()).isDenseC();
    auto* stream = context->getCudaStream();
    LongType xInnerRows = rows, xOuterStride = rows * cols;
    LongType zInnerRows = rows, zOuterStride = rows * cols;
    bool xDenseEff = xDenseC, zDenseEff = zDenseC;
    if (skip == nullptr && bias == nullptr && hidden == nullptr &&
        dims.y == 256 && cols > 0 && cols <= 256 &&
        rmsDetect2LevelStrided(input, rows, cols, xDenseC, xInnerRows, xOuterStride, xDenseEff) &&
        rmsDetect2LevelStrided(output, rows, cols, zDenseC, zInnerRows, zOuterStride, zDenseEff)) {
        const unsigned int warpsPerBlock = (rows <= 128) ? 1u : 8u;
        const unsigned int threads = warpsPerBlock * 32u;
        const unsigned int neededBlocks =
            static_cast<unsigned int>((rows + warpsPerBlock - 1) / warpsPerBlock);
        const unsigned int blocks = std::min<unsigned int>(dims.x, std::max<unsigned int>(1u, neededBlocks));
        const auto* xPtr = static_cast<const T*>(input->specialBuffer());
        const auto* gPtr = gamma != nullptr ? static_cast<const G*>(gamma->specialBuffer()) : nullptr;
        auto* zPtr = static_cast<Z*>(output->specialBuffer());
        const LongType gs = gamma != nullptr ? gamma->strideAt(0) : 1;
        if (cols <= 128) {
            rmsNormWarpBitExactKernel<T, G, Z, 4><<<blocks, threads, 0, *stream>>>(
                xPtr, gPtr, zPtr, gs, rows, cols,
                xInnerRows, xOuterStride, xDenseEff, zInnerRows, zOuterStride, zDenseEff, epsilon);
        } else {
            rmsNormWarpBitExactKernel<T, G, Z, 8><<<blocks, threads, 0, *stream>>>(
                xPtr, gPtr, zPtr, gs, rows, cols,
                xInnerRows, xOuterStride, xDenseEff, zInnerRows, zOuterStride, zDenseEff, epsilon);
        }
        if (!DebugHelper::streamIsBeingCaptured(stream)) {
            DebugHelper::checkGlobalErrorCode("rmsNormWarpBitExactKernel failed");
        }
        return;
    }
    const size_t reduceElems = ((dims.y / RMS_WARP_SIZE) + 3u) & ~static_cast<size_t>(3u);
    const size_t reduceBytes = reduceElems * sizeof(AccT);
    const size_t maxShared = rmsSharedMemoryPerBlock(context);
    const bool sDenseC =
        skip != nullptr && kernelspec::VendorTensorLayout::fromShapeInfo(skip->shapeInfo()).isDenseC();
    const bool hDenseC =
        hidden != nullptr && kernelspec::VendorTensorLayout::fromShapeInfo(hidden->shapeInfo()).isDenseC();
    const bool gDense = (gamma == nullptr) || (gamma->strideAt(0) == 1);
    const bool sOk = (skip == nullptr) || sDenseC;
    const bool hOk = (hidden == nullptr) || hDenseC;
    const unsigned int blocks = static_cast<unsigned int>(std::min<LongType>(rows, dims.x));

    if (bias == nullptr && dims.y == 256 && gDense && sOk && hOk &&
        rmsDetect2LevelStrided(input, rows, cols, xDenseC, xInnerRows, xOuterStride, xDenseEff) &&
        rmsDetect2LevelStrided(output, rows, cols, zDenseC, zInnerRows, zOuterStride, zDenseEff) &&
        (skip == nullptr || xDenseEff) && (hidden == nullptr || zDenseEff)) {
        const size_t rowTBytes = static_cast<size_t>(cols) * sizeof(T);
        const size_t rowAccBytes = static_cast<size_t>(cols) * sizeof(AccT);
        const bool useSharedRowT = (skip == nullptr) && (hidden == nullptr) && (sizeof(T) < sizeof(AccT)) &&
                                   ((cols > 1024) || ((cols > 256) && ((cols & 7) == 0))) &&
                                   (rowTBytes <= 32768u) && (reduceBytes + rowTBytes <= maxShared);
        const bool useSharedRowAcc = (!useSharedRowT) && (cols > 1024) &&
                                     (rowAccBytes <= 32768u) && (reduceBytes + rowAccBytes <= maxShared);
        const size_t denseShared =
            reduceBytes + (useSharedRowT ? rowTBytes : (useSharedRowAcc ? rowAccBytes : 0u));
        if constexpr (sizeof(T) == 2 && sizeof(Z) == 2 && std::is_same<AccT, float>::value) {
            const auto* xPtr = static_cast<const T*>(input->specialBuffer());
            const auto* gPtr = gamma != nullptr ? static_cast<const G*>(gamma->specialBuffer()) : nullptr;
            auto* zPtr = static_cast<Z*>(output->specialBuffer());
            const auto* sPtr = skip != nullptr ? static_cast<const T*>(skip->specialBuffer()) : nullptr;
            auto* hPtr = hidden != nullptr ? static_cast<T*>(hidden->specialBuffer()) : nullptr;
            const bool gAligned = (gPtr == nullptr) || (!std::is_same<G, float>::value) ||
                                  ((reinterpret_cast<uintptr_t>(gPtr) & 15u) == 0u);
            const bool baseAligned = xDenseEff && zDenseEff && ((cols & 7) == 0) && gAligned &&
                                     ((reinterpret_cast<uintptr_t>(xPtr) & 15u) == 0u) &&
                                     ((reinterpret_cast<uintptr_t>(zPtr) & 15u) == 0u);
            if (baseAligned && useSharedRowT && sPtr == nullptr && hPtr == nullptr) {
                uint32_t* preAmaxPtr = nullptr;
#if NOT_EXCLUDED(OP_modelopt_nvfp4_linear) || NOT_EXCLUDED(OP_modelopt_fp8_linear)
                if constexpr (std::is_same<Z, bfloat16>::value || std::is_same<Z, float16>::value) {
                    preAmaxPtr = modelOptClaimPrecomputedAmaxWriter(output, stream);
                }
#endif
                if (preAmaxPtr != nullptr) {
                    if (denseShared > 8192u) {
                        static bool configuredPureAmaxCarveout[16] = {};
                        const int dev = context->getDeviceID();
                        if (dev >= 0 && dev < 16 && !configuredPureAmaxCarveout[dev]) {
                            cudaFuncSetAttribute(rmsNormDenseVec8PureKernel<T, G, Z, true>,
                                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                                 cudaSharedmemCarveoutMaxShared);
                            configuredPureAmaxCarveout[dev] = true;
                        }
                    }
                    rmsNormDenseVec8PureKernel<T, G, Z, true><<<blocks, dims.y, denseShared, *stream>>>(
                        xPtr, gPtr, zPtr, rows, cols, epsilon, preAmaxPtr);
                } else {
                    if (denseShared > 8192u) {
                        static bool configuredPureCarveout[16] = {};
                        const int dev = context->getDeviceID();
                        if (dev >= 0 && dev < 16 && !configuredPureCarveout[dev]) {
                            cudaFuncSetAttribute(rmsNormDenseVec8PureKernel<T, G, Z, false>,
                                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                                 cudaSharedmemCarveoutMaxShared);
                            configuredPureCarveout[dev] = true;
                        }
                    }
                    rmsNormDenseVec8PureKernel<T, G, Z, false><<<blocks, dims.y, denseShared, *stream>>>(
                        xPtr, gPtr, zPtr, rows, cols, epsilon);
                }
                if (!DebugHelper::streamIsBeingCaptured(stream)) {
                    DebugHelper::checkGlobalErrorCode("rmsNormDenseVec8PureKernel failed");
                }
                return;
            }
            if (baseAligned && useSharedRowAcc && sPtr != nullptr &&
                ((reinterpret_cast<uintptr_t>(sPtr) & 15u) == 0u) &&
                (hPtr == nullptr || ((reinterpret_cast<uintptr_t>(hPtr) & 15u) == 0u))) {
                const uintptr_t xAddr = reinterpret_cast<uintptr_t>(xPtr);
                const uintptr_t sAddr = reinterpret_cast<uintptr_t>(sPtr);
                const uintptr_t hAddr = reinterpret_cast<uintptr_t>(hPtr);
                const size_t totalBytes = static_cast<size_t>(rows) * static_cast<size_t>(cols) * sizeof(T);
                auto exactOrDisjoint = [&](uintptr_t a, uintptr_t b) -> bool {
                    if (a == b) return true;
                    return (a > b) ? ((a - b) >= totalBytes) : ((b - a) >= totalBytes);
                };
                const bool streamLoad = (hPtr == nullptr) ||
                                        (exactOrDisjoint(hAddr, xAddr) && exactOrDisjoint(hAddr, sAddr));
                uint32_t* preAmaxPtr = nullptr;
#if NOT_EXCLUDED(OP_modelopt_nvfp4_linear) || NOT_EXCLUDED(OP_modelopt_fp8_linear)
                if constexpr (std::is_same<Z, bfloat16>::value || std::is_same<Z, float16>::value) {
                    preAmaxPtr = modelOptClaimPrecomputedAmaxWriter(output, stream);
                }
#endif
                if (preAmaxPtr != nullptr) {
                    if (denseShared > 8192u) {
                        static bool configuredSkipAmaxCarveout[16] = {};
                        const int dev = context->getDeviceID();
                        if (dev >= 0 && dev < 16 && !configuredSkipAmaxCarveout[dev]) {
                            cudaFuncSetAttribute(rmsNormDenseVec8SkipKernel<T, G, Z, true>,
                                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                                 cudaSharedmemCarveoutMaxShared);
                            configuredSkipAmaxCarveout[dev] = true;
                        }
                    }
                    rmsNormDenseVec8SkipKernel<T, G, Z, true><<<blocks, dims.y, denseShared, *stream>>>(
                        xPtr, gPtr, zPtr, sPtr, hPtr, rows, cols, epsilon, streamLoad, preAmaxPtr);
                } else {
                    if (denseShared > 8192u) {
                        static bool configuredSkipCarveout[16] = {};
                        const int dev = context->getDeviceID();
                        if (dev >= 0 && dev < 16 && !configuredSkipCarveout[dev]) {
                            cudaFuncSetAttribute(rmsNormDenseVec8SkipKernel<T, G, Z, false>,
                                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                                 cudaSharedmemCarveoutMaxShared);
                            configuredSkipCarveout[dev] = true;
                        }
                    }
                    rmsNormDenseVec8SkipKernel<T, G, Z, false><<<blocks, dims.y, denseShared, *stream>>>(
                        xPtr, gPtr, zPtr, sPtr, hPtr, rows, cols, epsilon, streamLoad);
                }
                if (!DebugHelper::streamIsBeingCaptured(stream)) {
                    DebugHelper::checkGlobalErrorCode("rmsNormDenseVec8SkipKernel failed");
                }
                return;
            }
        }
        if (denseShared > 8192u) {
            static bool configuredCarveout[16] = {};
            const int dev = context->getDeviceID();
            if (dev >= 0 && dev < 16 && !configuredCarveout[dev]) {
                cudaFuncSetAttribute(rmsNormDenseBitExactKernel<T, G, Z>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
                configuredCarveout[dev] = true;
            }
        }
        rmsNormDenseBitExactKernel<T, G, Z><<<blocks, dims.y, denseShared, *stream>>>(
            static_cast<const T*>(input->specialBuffer()),
            gamma != nullptr ? static_cast<const G*>(gamma->specialBuffer()) : nullptr,
            static_cast<Z*>(output->specialBuffer()),
            skip != nullptr ? static_cast<const T*>(skip->specialBuffer()) : nullptr,
            hidden != nullptr ? static_cast<T*>(hidden->specialBuffer()) : nullptr,
            rows, cols, xInnerRows, xOuterStride, xDenseEff, zInnerRows, zOuterStride, zDenseEff,
            epsilon, useSharedRowT, useSharedRowAcc);
        if (!DebugHelper::streamIsBeingCaptured(stream)) {
            DebugHelper::checkGlobalErrorCode("rmsNormDenseBitExactKernel failed");
        }
        return;
    }

    const size_t rowCacheBytes = static_cast<size_t>(cols) * sizeof(AccT);
    const bool useSharedRow = (cols > static_cast<LongType>(dims.y) * 4) &&
                              (rows >= 8) &&
                              (rowCacheBytes <= 32768u) &&
                              (reduceBytes + rowCacheBytes <= maxShared);
    const size_t shared = reduceBytes + (useSharedRow ? rowCacheBytes : 0u);
    const auto* xInfo = input->specialShapeInfo();
    const auto* zInfo = output->specialShapeInfo();
    const auto* sInfo = skip != nullptr ? skip->specialShapeInfo() : nullptr;
    const auto* hInfo = hidden != nullptr ? hidden->specialShapeInfo() : nullptr;
    rmsNormKernel<T, G, Z><<<blocks, dims.y, shared, *stream>>>(
        static_cast<const T*>(input->specialBuffer()), gamma != nullptr ? static_cast<const G*>(gamma->specialBuffer()) : nullptr,
        static_cast<Z*>(output->specialBuffer()), skip != nullptr ? static_cast<const T*>(skip->specialBuffer()) : nullptr,
        bias != nullptr ? static_cast<const T*>(bias->specialBuffer()) : nullptr,
        hidden != nullptr ? static_cast<T*>(hidden->specialBuffer()) : nullptr,
        xInfo, zInfo, sInfo, hInfo, gamma != nullptr ? gamma->strideAt(0) : 1,
        bias != nullptr ? bias->strideAt(0) : 1, rows, cols, epsilon,
        xDenseC, zDenseC, sDenseC, hDenseC, useSharedRow);
    if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode("rmsNormKernel failed");
}

#if NOT_EXCLUDED(OP_rms_norm) || NOT_EXCLUDED(OP_fused_rms_norm_swiglu) || NOT_EXCLUDED(OP_fused_norm_quantize)
void rmsNorm(LaunchContext* context, NDArray* input, NDArray* gamma, NDArray* output, double epsilon) {
    if (input->isEmpty()) return;
    NDArray::prepareSpecialUse({output}, {input, gamma});
    const auto gammaType = gamma != nullptr ? gamma->dataType() : input->dataType();
    BUILD_DOUBLE_SELECTOR(input->dataType(), gammaType, launchRmsNorm,
                          (context, input, gamma, output, nullptr, nullptr, nullptr, epsilon),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({output}, {input, gamma});
}

template <typename AccT>
static SD_DEVICE SD_INLINE AccT rmsGatedAct(AccT z, int gateAct) {
    if constexpr (std::is_same<AccT, float>::value) {
        const float sig = __frcp_rn(1.0f + __expf(-z));
        return gateAct == 1 ? (z * sig) : sig;
    } else {
        const AccT sig = static_cast<AccT>(1) / (static_cast<AccT>(1) + math::sd_exp<AccT, AccT>(-z));
        return gateAct == 1 ? (z * sig) : sig;
    }
}

// 0-barrier 1-warp-per-row vectorized kernel for FLOAT32/HALF/BFLOAT16 input/gamma/gate/output
// (all accumulating in FLOAT32) with dense-C input/output and either dense-C gate or a 2-level
// strided gate view whose inner rows (gateInnerRows x cols) are contiguous with vec4-aligned
// outer stride gateOuterStride (e.g. Qwen3.5 GDN post-norm [B, L, 16, 128] sliced from
// [B, L, 2080] -> 1 float4/uint2 per lane, 5 warp shuffles, 0 __syncthreads, 0 shared memory,
// 0 stack spills, single coalesced store).
template <typename SrcT, bool kStream = false>
static SD_DEVICE SD_INLINE float4 rmsLoadVec4AsFloat(const SrcT* base, LongType v) {
    if constexpr (std::is_same<SrcT, float>::value) {
        const auto* ptr = reinterpret_cast<const float4*>(base) + v;
        return kStream ? __ldcs(ptr) : __ldg(ptr);
    } else if constexpr (sizeof(SrcT) == 2) {
        const auto* ptr = reinterpret_cast<const uint2*>(base) + v;
        const uint2 u = kStream ? __ldcs(ptr) : __ldg(ptr);
        SrcT vals[4];
        memcpy(vals, &u, sizeof(uint2));
        return make_float4(static_cast<float>(vals[0]), static_cast<float>(vals[1]),
                           static_cast<float>(vals[2]), static_cast<float>(vals[3]));
    } else {
        const LongType c = v << 2;
        return make_float4(static_cast<float>(base[c + 0]), static_cast<float>(base[c + 1]),
                           static_cast<float>(base[c + 2]), static_cast<float>(base[c + 3]));
    }
}

template <typename T, typename G, typename OutT, bool kEmitAmax = false>
static SD_KERNEL __launch_bounds__(256, 4) void rmsNormGatedWarpKernel(
    const T* __restrict__ x, const G* __restrict__ gamma, const T* __restrict__ gate,
    OutT* __restrict__ out, LongType rows, LongType cols,
    LongType gateInnerRows, LongType gateOuterStride, bool gateDense,
    float epsilon, int gateAct, uint32_t* __restrict__ amaxBitsOut = nullptr) {
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int warpInBlock = threadIdx.x >> 5;
    const unsigned int warpsPerBlock = blockDim.x >> 5;
    const LongType globalWarp = static_cast<LongType>(blockIdx.x) * warpsPerBlock + warpInBlock;
    const LongType totalWarps = static_cast<LongType>(gridDim.x) * warpsPerBlock;
    const LongType vecCols = cols >> 2;
    uint32_t localMaxBits = 0u;

    auto storeVec4 = [&](OutT* outRow, LongType v, float r0, float r1, float r2, float r3) {
        if constexpr (std::is_same<OutT, float>::value) {
            __stcs(reinterpret_cast<float4*>(outRow) + v, make_float4(r0, r1, r2, r3));
        } else if constexpr (sizeof(OutT) == 2) {
            const uint2 packed = rmsPack4FromFloat<OutT>(r0, r1, r2, r3);
            if constexpr (kEmitAmax) {
                // Keep output warm in L2 for the immediately following NVFP4 activation quantizer.
                reinterpret_cast<uint2*>(outRow)[v] = packed;
                localMaxBits = rmsFiniteAbsMaxPair16<OutT>(packed.x, localMaxBits);
                localMaxBits = rmsFiniteAbsMaxPair16<OutT>(packed.y, localMaxBits);
            } else {
                __stcs(reinterpret_cast<uint2*>(outRow) + v, packed);
            }
        } else {
            const LongType c = v << 2;
            outRow[c + 0] = static_cast<OutT>(r0);
            outRow[c + 1] = static_cast<OutT>(r1);
            outRow[c + 2] = static_cast<OutT>(r2);
            outRow[c + 3] = static_cast<OutT>(r3);
        }
    };

    if (vecCols == 32) {
        const float4 gv = rmsLoadVec4AsFloat<G>(gamma, lane);
        if (gateDense) {
            if (globalWarp < rows) {
                LongType row = globalWarp;
                LongType off = row << 7;
                float4 xvCur = rmsLoadVec4AsFloat<T, true>(x + off, lane);
                float4 zvCur = rmsLoadVec4AsFloat<T, true>(gate + off, lane);
                for (;;) {
                    const LongType nextRow = row + totalWarps;
                    float4 xvNext, zvNext;
                    if (nextRow < rows) {
                        const LongType nextOff = nextRow << 7;
                        xvNext = rmsLoadVec4AsFloat<T, true>(x + nextOff, lane);
                        zvNext = rmsLoadVec4AsFloat<T, true>(gate + nextOff, lane);
                    }
                    float sumSq = xvCur.x * xvCur.x + xvCur.y * xvCur.y + xvCur.z * xvCur.z + xvCur.w * xvCur.w;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        sumSq += __shfl_xor_sync(0xffffffffu, sumSq, o);
                    }
                    const float invRms = rsqrtf(sumSq * (1.0f / 128.0f) + epsilon);
                    const float r0 = (xvCur.x * invRms * gv.x) * rmsGatedAct<float>(zvCur.x, gateAct);
                    const float r1 = (xvCur.y * invRms * gv.y) * rmsGatedAct<float>(zvCur.y, gateAct);
                    const float r2 = (xvCur.z * invRms * gv.z) * rmsGatedAct<float>(zvCur.z, gateAct);
                    const float r3 = (xvCur.w * invRms * gv.w) * rmsGatedAct<float>(zvCur.w, gateAct);
                    storeVec4(out + off, lane, r0, r1, r2, r3);
                    if (nextRow >= rows) break;
                    row = nextRow;
                    off = nextRow << 7;
                    xvCur = xvNext;
                    zvCur = zvNext;
                }
            }
        } else {
            const bool useU32Div = (rows <= 0x7FFFFFFFLL) && (gateInnerRows <= 0x7FFFFFFFLL);
            const uint32_t gir32 = static_cast<uint32_t>(gateInnerRows);
            auto calcGateOff = [&](LongType r) -> LongType {
                if (useU32Div) {
                    const uint32_t ru = static_cast<uint32_t>(r);
                    const uint32_t q = ru / gir32;
                    const uint32_t rem = ru - q * gir32;
                    return static_cast<LongType>(q) * gateOuterStride + (static_cast<LongType>(rem) << 7);
                }
                return (r / gateInnerRows) * gateOuterStride + ((r % gateInnerRows) << 7);
            };
            if (globalWarp < rows) {
                LongType row = globalWarp;
                LongType off = row << 7;
                float4 xvCur = rmsLoadVec4AsFloat<T, true>(x + off, lane);
                float4 zvCur = rmsLoadVec4AsFloat<T, true>(gate + calcGateOff(row), lane);
                for (;;) {
                    const LongType nextRow = row + totalWarps;
                    float4 xvNext, zvNext;
                    if (nextRow < rows) {
                        xvNext = rmsLoadVec4AsFloat<T, true>(x + (nextRow << 7), lane);
                        zvNext = rmsLoadVec4AsFloat<T, true>(gate + calcGateOff(nextRow), lane);
                    }
                    float sumSq = xvCur.x * xvCur.x + xvCur.y * xvCur.y + xvCur.z * xvCur.z + xvCur.w * xvCur.w;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        sumSq += __shfl_xor_sync(0xffffffffu, sumSq, o);
                    }
                    const float invRms = rsqrtf(sumSq * (1.0f / 128.0f) + epsilon);
                    const float r0 = (xvCur.x * invRms * gv.x) * rmsGatedAct<float>(zvCur.x, gateAct);
                    const float r1 = (xvCur.y * invRms * gv.y) * rmsGatedAct<float>(zvCur.y, gateAct);
                    const float r2 = (xvCur.z * invRms * gv.z) * rmsGatedAct<float>(zvCur.z, gateAct);
                    const float r3 = (xvCur.w * invRms * gv.w) * rmsGatedAct<float>(zvCur.w, gateAct);
                    storeVec4(out + off, lane, r0, r1, r2, r3);
                    if (nextRow >= rows) break;
                    row = nextRow;
                    off = nextRow << 7;
                    xvCur = xvNext;
                    zvCur = zvNext;
                }
            }
        }
        if constexpr (kEmitAmax && (std::is_same<OutT, bfloat16>::value || std::is_same<OutT, float16>::value)) {
            __shared__ float amaxScratch[32];
            rmsEmitBlockAmax16<OutT>(localMaxBits, amaxScratch, amaxBitsOut);
        }
        return;
    }

    for (LongType row = globalWarp; row < rows; row += totalWarps) {
        const T* xRow = x + row * cols;
        const LongType gateOff = gateDense
            ? (row * cols)
            : ((row / gateInnerRows) * gateOuterStride + (row % gateInnerRows) * cols);
        const T* zRow = gate + gateOff;
        OutT* outRow = out + row * cols;

        float sumSq = 0.0f;
        for (LongType v = lane; v < vecCols; v += 32) {
            const float4 xv = rmsLoadVec4AsFloat<T>(xRow, v);
            sumSq += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
        }
        for (int off = 16; off > 0; off >>= 1) {
            sumSq += __shfl_xor_sync(0xffffffffu, sumSq, off);
        }
        const float invRms = rsqrtf(sumSq / static_cast<float>(cols) + epsilon);

        for (LongType v = lane; v < vecCols; v += 32) {
            const float4 xv = rmsLoadVec4AsFloat<T>(xRow, v);
            const float4 gv = rmsLoadVec4AsFloat<G>(gamma, v);
            const float4 zv = rmsLoadVec4AsFloat<T>(zRow, v);
            const float r0 = (xv.x * invRms * gv.x) * rmsGatedAct<float>(zv.x, gateAct);
            const float r1 = (xv.y * invRms * gv.y) * rmsGatedAct<float>(zv.y, gateAct);
            const float r2 = (xv.z * invRms * gv.z) * rmsGatedAct<float>(zv.z, gateAct);
            const float r3 = (xv.w * invRms * gv.w) * rmsGatedAct<float>(zv.w, gateAct);
            storeVec4(outRow, v, r0, r1, r2, r3);
        }
    }
    if constexpr (kEmitAmax && (std::is_same<OutT, bfloat16>::value || std::is_same<OutT, float16>::value)) {
        __shared__ float amaxScratch[32];
        rmsEmitBlockAmax16<OutT>(localMaxBits, amaxScratch, amaxBitsOut);
    }
}

template <typename T, typename G, typename OutT>
static SD_KERNEL void rmsNormGatedGenericKernel(
    const T* x, const G* g, const T* gate, OutT* out,
    const LongType* xInfo, const LongType* gateInfo, const LongType* outInfo,
    LongType gs, LongType rows, LongType cols, double epsilon, int gateAct,
    bool xDenseC, bool gateDenseC, bool outDenseC) {
    using AccT = typename simdOps::AggregateType<typename math::promote_type3<T, G, OutT>::type>::type;
    extern __shared__ double rmsGatedShmem[];
    auto* warpSums = reinterpret_cast<AccT*>(rmsGatedShmem);
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int numWarps = blockDim.x >> 5;
    const LongType xs = shape::stride(xInfo)[shape::rank(xInfo) - 1];
    const LongType gates = shape::stride(gateInfo)[shape::rank(gateInfo) - 1];
    const LongType outs = shape::stride(outInfo)[shape::rank(outInfo) - 1];
    const bool singleElem = cols <= static_cast<LongType>(blockDim.x);
    for (LongType row = blockIdx.x; row < rows; row += gridDim.x) {
        const LongType xBase = (row == 0) ? 0 : (xDenseC ? row * cols : rmsRowOffset(row, xInfo));
        const LongType gateBase = (row == 0) ? 0 : (gateDenseC ? row * cols : rmsRowOffset(row, gateInfo));
        const LongType outBase = (row == 0) ? 0 : (outDenseC ? row * cols : rmsRowOffset(row, outInfo));
        AccT cachedX = static_cast<AccT>(0);
        AccT sumSq = static_cast<AccT>(0);
        if (singleElem) {
            if (threadIdx.x < cols) {
                cachedX = static_cast<AccT>(x[xBase + static_cast<LongType>(threadIdx.x) * xs]);
                sumSq = cachedX * cachedX;
            }
        } else {
            for (LongType c = threadIdx.x; c < cols; c += blockDim.x) {
                const AccT xv = static_cast<AccT>(x[xBase + c * xs]);
                sumSq += xv * xv;
            }
        }
        sumSq = sd::device::warpReduceSum<AccT>(sumSq);
        if (lane == 0) warpSums[warp] = sumSq;
        __syncthreads();
        AccT total = static_cast<AccT>(0);
        if (warp == 0) {
            total = (lane < numWarps) ? warpSums[lane] : static_cast<AccT>(0);
            total = sd::device::warpReduceSum<AccT>(total);
            if (lane == 0) {
                warpSums[0] = static_cast<AccT>(1) /
                              math::sd_sqrt<AccT, AccT>(total / static_cast<AccT>(cols) + static_cast<AccT>(epsilon));
            }
        }
        __syncthreads();
        const AccT invRms = warpSums[0];
        if (singleElem) {
            if (threadIdx.x < cols) {
                const LongType c = static_cast<LongType>(threadIdx.x);
                const AccT gv = g != nullptr ? static_cast<AccT>(g[c * gs]) : static_cast<AccT>(1);
                const AccT zv = static_cast<AccT>(gate[gateBase + c * gates]);
                const AccT res = (cachedX * invRms * gv) * rmsGatedAct<AccT>(zv, gateAct);
                out[outBase + c * outs] = static_cast<OutT>(res);
            }
        } else {
            for (LongType c = threadIdx.x; c < cols; c += blockDim.x) {
                const AccT xv = static_cast<AccT>(x[xBase + c * xs]);
                const AccT gv = g != nullptr ? static_cast<AccT>(g[c * gs]) : static_cast<AccT>(1);
                const AccT zv = static_cast<AccT>(gate[gateBase + c * gates]);
                const AccT res = (xv * invRms * gv) * rmsGatedAct<AccT>(zv, gateAct);
                out[outBase + c * outs] = static_cast<OutT>(res);
            }
        }
        if (row + gridDim.x < rows) __syncthreads();
    }
}

template <typename T, typename G, typename OutT>
static void launchRmsNormGated(LaunchContext* context, NDArray* input, NDArray* gamma, NDArray* gate,
                               NDArray* output, double epsilon, int gateAct) {
    const LongType cols = input->sizeAt(-1);
    const LongType rows = input->lengthOf() / cols;
    const bool xDenseC = input->ordering() == 'c' && shape::strideDescendingCAscendingF(input->shapeInfo());
    const bool gateDenseC = gate->ordering() == 'c' && shape::strideDescendingCAscendingF(gate->shapeInfo());
    const bool outDenseC = output->ordering() == 'c' && shape::strideDescendingCAscendingF(output->shapeInfo());
    const bool gContig = gamma != nullptr && gamma->strideAt(0) == 1;
    auto* stream = context->getCudaStream();

    constexpr bool fastT = std::is_same<T, float>::value
#if defined(HAS_FLOAT16)
        || std::is_same<T, float16>::value
#endif
#if defined(HAS_BFLOAT16)
        || std::is_same<T, bfloat16>::value
#endif
        ;
    constexpr bool fastG = std::is_same<G, float>::value
#if defined(HAS_FLOAT16)
        || std::is_same<G, float16>::value
#endif
#if defined(HAS_BFLOAT16)
        || std::is_same<G, bfloat16>::value
#endif
        ;
    constexpr bool fastOut = std::is_same<OutT, float>::value
#if defined(HAS_FLOAT16)
        || std::is_same<OutT, float16>::value
#endif
#if defined(HAS_BFLOAT16)
        || std::is_same<OutT, bfloat16>::value
#endif
        ;
    if constexpr (fastT && fastG && fastOut) {
        const auto* xPtr = static_cast<const T*>(input->specialBuffer());
        const auto* gPtr = gamma != nullptr ? static_cast<const G*>(gamma->specialBuffer()) : nullptr;
        const auto* gatePtr = static_cast<const T*>(gate->specialBuffer());
        auto* outPtr = static_cast<OutT*>(output->specialBuffer());
        constexpr size_t tVecAlign = (sizeof(T) == 2) ? 8u : 16u;
        constexpr size_t gVecAlign = (sizeof(G) == 2) ? 8u : 16u;
        constexpr size_t outVecAlign = (sizeof(OutT) == 2) ? 8u : 16u;
        const bool aligned = (gPtr != nullptr) &&
                             ((reinterpret_cast<uintptr_t>(xPtr) & (tVecAlign - 1u)) == 0u) &&
                             ((reinterpret_cast<uintptr_t>(gPtr) & (gVecAlign - 1u)) == 0u) &&
                             ((reinterpret_cast<uintptr_t>(gatePtr) & (tVecAlign - 1u)) == 0u) &&
                             ((reinterpret_cast<uintptr_t>(outPtr) & (outVecAlign - 1u)) == 0u);
        LongType gateInnerRows = rows;
        LongType gateOuterStride = rows * cols;
        bool gateDenseEffective = gateDenseC;
        bool gateFastStrided = gateDenseC;
        if (!gateFastStrided && gate->rankOf() >= 2 && gate->strideAt(-1) == 1) {
            const int gr = gate->rankOf();
            LongType expected = cols;
            LongType inner = 1;
            int splitDim = gr - 2;
            while (splitDim >= 0 && (gate->sizeAt(splitDim) == 1 || gate->strideAt(splitDim) == expected)) {
                inner *= gate->sizeAt(splitDim);
                expected *= gate->sizeAt(splitDim);
                --splitDim;
            }
            if (splitDim < 0) {
                gateDenseEffective = true;
                gateFastStrided = true;
            } else {
                const LongType outerS = gate->strideAt(splitDim);
                if (outerS > 0 && (outerS & 3) == 0) {
                    LongType expOuter = outerS * gate->sizeAt(splitDim);
                    bool ok = true;
                    for (int d = splitDim - 1; d >= 0; --d) {
                        if (gate->sizeAt(d) != 1 && gate->strideAt(d) != expOuter) {
                            ok = false;
                            break;
                        }
                        expOuter *= gate->sizeAt(d);
                    }
                    if (ok && inner > 0) {
                        gateInnerRows = inner;
                        gateOuterStride = outerS;
                        gateFastStrided = true;
                    }
                }
            }
        }
        if (xDenseC && gateFastStrided && outDenseC && gContig && aligned &&
            cols >= 4 && cols <= 512 && (cols & 3) == 0) {
            const dim3 dims = rmsLaunchDims(context, cols);
            const unsigned int maxWarpsPerBlock = std::max<unsigned int>(1u, dims.y / 32u);
            // For small row counts (e.g. decode M=1 -> 16 rows, MTP M=5 -> 80 rows),
            // 1 warp/CTA spreads every head-row across SMs with zero __syncthreads overhead.
            const unsigned int warpsPerBlock = (rows <= 128) ? 1u : maxWarpsPerBlock;
            const unsigned int threads = warpsPerBlock * 32u;
            const unsigned int neededBlocks = static_cast<unsigned int>((rows + warpsPerBlock - 1) / warpsPerBlock);
            const unsigned int blocks = std::min<unsigned int>(dims.x, std::max<unsigned int>(1u, neededBlocks));
            uint32_t* preAmaxPtr = nullptr;
#if NOT_EXCLUDED(OP_modelopt_nvfp4_linear) || NOT_EXCLUDED(OP_modelopt_fp8_linear)
            if constexpr (std::is_same<OutT, bfloat16>::value || std::is_same<OutT, float16>::value) {
                preAmaxPtr = modelOptClaimPrecomputedAmaxWriter(output, stream);
            }
#endif
            if (preAmaxPtr != nullptr) {
                rmsNormGatedWarpKernel<T, G, OutT, true><<<blocks, threads, 0, *stream>>>(
                    xPtr, gPtr, gatePtr, outPtr, rows, cols,
                    gateInnerRows, gateOuterStride, gateDenseEffective,
                    static_cast<float>(epsilon), gateAct, preAmaxPtr);
            } else {
                rmsNormGatedWarpKernel<T, G, OutT, false><<<blocks, threads, 0, *stream>>>(
                    xPtr, gPtr, gatePtr, outPtr, rows, cols,
                    gateInnerRows, gateOuterStride, gateDenseEffective,
                    static_cast<float>(epsilon), gateAct);
            }
            if (!DebugHelper::streamIsBeingCaptured(stream)) {
                DebugHelper::checkGlobalErrorCode("rmsNormGatedWarpKernel failed");
            }
            return;
        }
    }

    using AccT = typename simdOps::AggregateType<typename math::promote_type3<T, G, OutT>::type>::type;
    const dim3 dims = rmsLaunchDims(context, cols);
    const size_t shared = static_cast<size_t>(dims.y / 32u) * sizeof(AccT);
    const unsigned int blocks = static_cast<unsigned int>(std::min<LongType>(rows, dims.x));
    rmsNormGatedGenericKernel<T, G, OutT><<<blocks, dims.y, shared, *stream>>>(
        static_cast<const T*>(input->specialBuffer()),
        gamma != nullptr ? static_cast<const G*>(gamma->specialBuffer()) : nullptr,
        static_cast<const T*>(gate->specialBuffer()),
        static_cast<OutT*>(output->specialBuffer()),
        input->specialShapeInfo(), gate->specialShapeInfo(), output->specialShapeInfo(),
        gamma != nullptr ? gamma->strideAt(0) : 1,
        rows, cols, epsilon, gateAct, xDenseC, gateDenseC, outDenseC);
    if (!DebugHelper::streamIsBeingCaptured(stream)) {
        DebugHelper::checkGlobalErrorCode("rmsNormGatedGenericKernel failed");
    }
}

void rmsNormGated(LaunchContext* context, NDArray* input, NDArray* gamma, NDArray* gate,
                  NDArray* output, double epsilon, int gateAct) {
    if (input->isEmpty()) return;
    NDArray::prepareSpecialUse({output}, {input, gamma, gate});
    const auto gammaType = gamma != nullptr ? gamma->dataType() : input->dataType();
    BUILD_TRIPLE_SELECTOR(input->dataType(), gammaType, output->dataType(), launchRmsNormGated,
                          (context, input, gamma, gate, output, epsilon, gateAct),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({output}, {input, gamma, gate});
}
#endif

#if NOT_EXCLUDED(OP_skip_rms_norm)
void skipRmsNorm(LaunchContext* context, NDArray* input, NDArray* skip, NDArray* gamma,
                 NDArray* bias, NDArray* output, NDArray* hiddenOut, double epsilon) {
    if (input->isEmpty()) return;
    NDArray::prepareSpecialUse({output, hiddenOut}, {input, skip, gamma, bias});
    BUILD_DOUBLE_SELECTOR(input->dataType(), gamma->dataType(), launchRmsNorm,
                          (context, input, gamma, output, skip, bias, hiddenOut, epsilon),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({output, hiddenOut}, {input, skip, gamma, bias});
}
#endif

#if NOT_EXCLUDED(OP_rms_norm_linear) || NOT_EXCLUDED(OP_fused_rms_norm_swiglu)
template <typename W, typename AccT>
SD_DEVICE SD_INLINE AccT rmsLoadLdgScalar(const W* ptr) {
    if constexpr (std::is_same<W, float>::value || std::is_same<W, double>::value) {
        return static_cast<AccT>(__ldg(ptr));
    } else if constexpr (std::is_same<W, float16>::value) {
        const unsigned short raw = __ldg(reinterpret_cast<const unsigned short*>(ptr));
        return static_cast<AccT>(__half2float(*reinterpret_cast<const __half*>(&raw)));
    } else if constexpr (std::is_same<W, bfloat16>::value) {
        const unsigned short raw = __ldg(reinterpret_cast<const unsigned short*>(ptr));
        return static_cast<AccT>(__uint_as_float(static_cast<unsigned int>(raw) << 16));
    } else {
        return static_cast<AccT>(*ptr);
    }
}

template <typename W, typename AccT>
SD_DEVICE SD_INLINE void rmsLoad4Ldg(const W* ptr, AccT& w0, AccT& w1, AccT& w2, AccT& w3) {
    if constexpr (std::is_same<W, float>::value) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(ptr));
        w0 = static_cast<AccT>(v.x);
        w1 = static_cast<AccT>(v.y);
        w2 = static_cast<AccT>(v.z);
        w3 = static_cast<AccT>(v.w);
    } else if constexpr (std::is_same<W, float16>::value) {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(ptr));
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        w0 = static_cast<AccT>(f01.x);
        w1 = static_cast<AccT>(f01.y);
        w2 = static_cast<AccT>(f23.x);
        w3 = static_cast<AccT>(f23.y);
    } else if constexpr (std::is_same<W, bfloat16>::value) {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(ptr));
        w0 = static_cast<AccT>(__uint_as_float((v.x & 0xFFFFu) << 16));
        w1 = static_cast<AccT>(__uint_as_float(v.x & 0xFFFF0000u));
        w2 = static_cast<AccT>(__uint_as_float((v.y & 0xFFFFu) << 16));
        w3 = static_cast<AccT>(__uint_as_float(v.y & 0xFFFF0000u));
    } else if constexpr (std::is_same<W, double>::value) {
        const double2 v01 = __ldg(reinterpret_cast<const double2*>(ptr));
        const double2 v23 = __ldg(reinterpret_cast<const double2*>(ptr + 2));
        w0 = static_cast<AccT>(v01.x);
        w1 = static_cast<AccT>(v01.y);
        w2 = static_cast<AccT>(v23.x);
        w3 = static_cast<AccT>(v23.y);
    } else {
        w0 = static_cast<AccT>(ptr[0]);
        w1 = static_cast<AccT>(ptr[1]);
        w2 = static_cast<AccT>(ptr[2]);
        w3 = static_cast<AccT>(ptr[3]);
    }
}

template <typename W, typename AccT>
SD_DEVICE SD_INLINE void rmsDot16BLdg(const W* ptr, const AccT* nx, AccT& acc) {
    if constexpr (std::is_same<W, float16>::value) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(ptr));
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        const float2 f45 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
        const float2 f67 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
        acc += nx[0] * static_cast<AccT>(f01.x) + nx[1] * static_cast<AccT>(f01.y) +
               nx[2] * static_cast<AccT>(f23.x) + nx[3] * static_cast<AccT>(f23.y) +
               nx[4] * static_cast<AccT>(f45.x) + nx[5] * static_cast<AccT>(f45.y) +
               nx[6] * static_cast<AccT>(f67.x) + nx[7] * static_cast<AccT>(f67.y);
    } else if constexpr (std::is_same<W, bfloat16>::value) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(ptr));
        acc += nx[0] * static_cast<AccT>(__uint_as_float((v.x & 0xFFFFu) << 16)) +
               nx[1] * static_cast<AccT>(__uint_as_float(v.x & 0xFFFF0000u)) +
               nx[2] * static_cast<AccT>(__uint_as_float((v.y & 0xFFFFu) << 16)) +
               nx[3] * static_cast<AccT>(__uint_as_float(v.y & 0xFFFF0000u)) +
               nx[4] * static_cast<AccT>(__uint_as_float((v.z & 0xFFFFu) << 16)) +
               nx[5] * static_cast<AccT>(__uint_as_float(v.z & 0xFFFF0000u)) +
               nx[6] * static_cast<AccT>(__uint_as_float((v.w & 0xFFFFu) << 16)) +
               nx[7] * static_cast<AccT>(__uint_as_float(v.w & 0xFFFF0000u));
    } else if constexpr (std::is_same<W, float>::value) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(ptr));
        acc += nx[0] * static_cast<AccT>(v.x) + nx[1] * static_cast<AccT>(v.y) +
               nx[2] * static_cast<AccT>(v.z) + nx[3] * static_cast<AccT>(v.w);
    } else if constexpr (std::is_same<W, double>::value) {
        const double2 v = __ldg(reinterpret_cast<const double2*>(ptr));
        acc += nx[0] * static_cast<AccT>(v.x) + nx[1] * static_cast<AccT>(v.y);
    }
}

// Decode: normalized activations remain in AccT shared memory. Weights and
// gamma are read in their native dtypes, with no cast cache or weight copy.
template <typename T, typename G, typename W>
SD_KERNEL void rmsNormLinearFusedKernel(const T* x, const G* gamma, const W* weight, T* output,
                                       const T* skip, T* hiddenOut,
                                       LongType K, LongType N, LongType xs, LongType gs, LongType zs,
                                       LongType skipStride, LongType hiddenStride,
                                       LongType ws0, LongType ws1, double epsilon,
                                       int kSplitMode) {
    using AccT = typename simdOps::AggregateType<typename math::promote_type3<T, G, W>::type>::type;
    extern __shared__ double linearShared[];
    AccT* normX = reinterpret_cast<AccT*>(linearShared);
    AccT* scratch = normX + K;
    AccT sumSq = 0;
    for (LongType i = threadIdx.x; i < K; i += blockDim.x) {
        AccT v = static_cast<AccT>(x[i * xs]);
        if (skip != nullptr) {
            v += static_cast<AccT>(skip[i * skipStride]);
            if (hiddenOut != nullptr && blockIdx.x == 0) {
                hiddenOut[i * hiddenStride] = static_cast<T>(v);
            }
        }
        normX[i] = v;
        sumSq += v * v;
    }
    const AccT total = sd::device::blockReduceSum(sumSq, scratch);
    __shared__ AccT inv;
    if (threadIdx.x == 0)
        inv = AccT(1) / math::sd_sqrt<AccT, AccT>(total / AccT(K) + AccT(epsilon));
    __syncthreads();
    for (LongType i = threadIdx.x; i < K; i += blockDim.x) {
        const AccT scale = gamma != nullptr ? static_cast<AccT>(gamma[i * gs]) : AccT(1);
        const AccT nv = normX[i] * inv * scale;
        normX[i] = (skip != nullptr) ? static_cast<AccT>(static_cast<T>(nv)) : nv;
    }
    __syncthreads();

    // Fast path 1: K-contiguous weight (ws0 == 1, e.g. transposed [N, K] / F-order [K, N]).
    // Each warp cooperatively reduces along K with 100% coalesced 16-byte loads, processing
    // 4 columns per iteration to share normX shared loads and hide HBM/FMA latency.
    if (ws0 == 1) {
        const int numWarps = blockDim.x / RMS_WARP_SIZE;
        const int warpId = threadIdx.x / RMS_WARP_SIZE;
        const int lane = threadIdx.x & (RMS_WARP_SIZE - 1);
        const LongType globalWarp = static_cast<LongType>(blockIdx.x) * numWarps + warpId;
        const LongType totalWarps = static_cast<LongType>(gridDim.x) * numWarps;
        constexpr int kVec = (sizeof(W) == 2) ? 8 : ((sizeof(W) == 4) ? 4 : 2);
        const bool aligned16 = (ws1 > 0) &&
                               ((reinterpret_cast<uintptr_t>(weight) & 15) == 0) &&
                               (((static_cast<size_t>(ws1) * sizeof(W)) & 15) == 0);
        if (aligned16 && K >= 32) {
            const LongType kVecEnd = (K / kVec) * kVec;
            const LongType kStep = static_cast<LongType>(RMS_WARP_SIZE) * kVec;
            for (LongType jBase = globalWarp * 4; jBase < N; jBase += totalWarps * 4) {
                if (jBase + 3 < N) {
                    const W* w0 = weight + (jBase + 0) * ws1;
                    const W* w1 = weight + (jBase + 1) * ws1;
                    const W* w2 = weight + (jBase + 2) * ws1;
                    const W* w3 = weight + (jBase + 3) * ws1;
                    AccT acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
                    for (LongType k = static_cast<LongType>(lane) * kVec; k < kVecEnd; k += kStep) {
                        AccT nx[kVec];
                        #pragma unroll
                        for (int u = 0; u < kVec; ++u) nx[u] = normX[k + u];
                        rmsDot16BLdg<W, AccT>(w0 + k, nx, acc0);
                        rmsDot16BLdg<W, AccT>(w1 + k, nx, acc1);
                        rmsDot16BLdg<W, AccT>(w2 + k, nx, acc2);
                        rmsDot16BLdg<W, AccT>(w3 + k, nx, acc3);
                    }
                    for (LongType k = kVecEnd + lane; k < K; k += RMS_WARP_SIZE) {
                        const AccT nx = normX[k];
                        acc0 += nx * rmsLoadLdgScalar<W, AccT>(w0 + k);
                        acc1 += nx * rmsLoadLdgScalar<W, AccT>(w1 + k);
                        acc2 += nx * rmsLoadLdgScalar<W, AccT>(w2 + k);
                        acc3 += nx * rmsLoadLdgScalar<W, AccT>(w3 + k);
                    }
                    acc0 = sd::device::warpReduceSum<AccT>(acc0);
                    acc1 = sd::device::warpReduceSum<AccT>(acc1);
                    acc2 = sd::device::warpReduceSum<AccT>(acc2);
                    acc3 = sd::device::warpReduceSum<AccT>(acc3);
                    if (lane == 0) {
                        output[(jBase + 0) * zs] = static_cast<T>(acc0);
                        output[(jBase + 1) * zs] = static_cast<T>(acc1);
                        output[(jBase + 2) * zs] = static_cast<T>(acc2);
                        output[(jBase + 3) * zs] = static_cast<T>(acc3);
                    }
                } else {
                    for (LongType j = jBase; j < N; ++j) {
                        const W* wCol = weight + j * ws1;
                        AccT acc = 0;
                        for (LongType k = static_cast<LongType>(lane) * kVec; k < kVecEnd; k += kStep) {
                            AccT nx[kVec];
                            #pragma unroll
                            for (int u = 0; u < kVec; ++u) nx[u] = normX[k + u];
                            rmsDot16BLdg<W, AccT>(wCol + k, nx, acc);
                        }
                        for (LongType k = kVecEnd + lane; k < K; k += RMS_WARP_SIZE) {
                            acc += normX[k] * rmsLoadLdgScalar<W, AccT>(wCol + k);
                        }
                        acc = sd::device::warpReduceSum<AccT>(acc);
                        if (lane == 0) output[j * zs] = static_cast<T>(acc);
                    }
                }
            }
        } else {
            for (LongType j = globalWarp; j < N; j += totalWarps) {
                const W* wCol = weight + j * ws1;
                AccT acc = 0;
                for (LongType k = lane; k < K; k += RMS_WARP_SIZE) {
                    acc += normX[k] * rmsLoadLdgScalar<W, AccT>(wCol + k);
                }
                acc = sd::device::warpReduceSum<AccT>(acc);
                if (lane == 0) output[j * zs] = static_cast<T>(acc);
            }
        }
        return;
    }

    // Fast path 2a: N-contiguous C-order weight (ws1 == 1) with half-warp 16-way K-split
    // (64 output cols/tile, 128B coalesced LDG.64 per half-warp, 4x K unroll, in-warp
    // shuffle fold + bank-conflict-free warp reduction). Eliminates the 1.5-wave tail loss
    // on wide vocab heads (e.g. N=49280 with 256 blocks = 3.008 tiles/block across 128 SMs).
    if (kSplitMode == 2) {
        constexpr unsigned int colThreads = 16u;
        constexpr LongType tileCols = 64;
        const unsigned int numSplits = blockDim.x >> 4;
        const unsigned int kSplit = threadIdx.x >> 4;
        const unsigned int colTid = threadIdx.x & 15u;
        const unsigned int warpId = threadIdx.x >> 5;
        const unsigned int lane = threadIdx.x & 31u;
        const unsigned int numWarps = blockDim.x >> 5;
        const unsigned int numOtherWarps = numWarps - 1u;
        const unsigned int planeStride = numOtherWarps * colThreads;
        const LongType kChunk = (K + static_cast<LongType>(numSplits) - 1) / static_cast<LongType>(numSplits);
        const LongType kStart = static_cast<LongType>(kSplit) * kChunk;
        const LongType kEnd = kStart + kChunk < K ? kStart + kChunk : K;
        const LongType tileStride = static_cast<LongType>(gridDim.x) * tileCols;
        for (LongType jTile = static_cast<LongType>(blockIdx.x) * tileCols; jTile < N; jTile += tileStride) {
            const LongType j = jTile + static_cast<LongType>(colTid) * 4;
            AccT acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
            if (j + 3 < N && kStart < kEnd) {
                const W* wPtr = weight + kStart * ws0 + j;
                LongType k = kStart;
                for (; k + 3 < kEnd; k += 4) {
                    const AccT nx0 = normX[k];
                    const AccT nx1 = normX[k + 1];
                    const AccT nx2 = normX[k + 2];
                    const AccT nx3 = normX[k + 3];
                    AccT a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3;
                    rmsLoad4Ldg<W, AccT>(wPtr, a0, a1, a2, a3);
                    rmsLoad4Ldg<W, AccT>(wPtr + ws0, b0, b1, b2, b3);
                    rmsLoad4Ldg<W, AccT>(wPtr + ws0 * 2, c0, c1, c2, c3);
                    rmsLoad4Ldg<W, AccT>(wPtr + ws0 * 3, d0, d1, d2, d3);
                    acc0 += nx0 * a0 + nx1 * b0 + nx2 * c0 + nx3 * d0;
                    acc1 += nx0 * a1 + nx1 * b1 + nx2 * c1 + nx3 * d1;
                    acc2 += nx0 * a2 + nx1 * b2 + nx2 * c2 + nx3 * d2;
                    acc3 += nx0 * a3 + nx1 * b3 + nx2 * c3 + nx3 * d3;
                    wPtr += ws0 * 4;
                }
                for (; k < kEnd; ++k, wPtr += ws0) {
                    const AccT nx0 = normX[k];
                    AccT a0, a1, a2, a3;
                    rmsLoad4Ldg<W, AccT>(wPtr, a0, a1, a2, a3);
                    acc0 += nx0 * a0;
                    acc1 += nx0 * a1;
                    acc2 += nx0 * a2;
                    acc3 += nx0 * a3;
                }
            } else if (j < N && kStart < kEnd) {
                const int rem = static_cast<int>(N - j);
                for (LongType k = kStart; k < kEnd; ++k) {
                    const AccT nx = normX[k];
                    const W* wPtr = weight + k * ws0 + j;
                    acc0 += nx * rmsLoadLdgScalar<W, AccT>(wPtr);
                    if (rem > 1) acc1 += nx * rmsLoadLdgScalar<W, AccT>(wPtr + 1);
                    if (rem > 2) acc2 += nx * rmsLoadLdgScalar<W, AccT>(wPtr + 2);
                }
            }
            // Fold upper half-warp (odd kSplit) into lower half-warp (even kSplit) in registers.
            acc0 += __shfl_down_sync(0xffffffffu, acc0, 16);
            acc1 += __shfl_down_sync(0xffffffffu, acc1, 16);
            acc2 += __shfl_down_sync(0xffffffffu, acc2, 16);
            acc3 += __shfl_down_sync(0xffffffffu, acc3, 16);
            if (warpId > 0u && lane < colThreads) {
                const unsigned int base = (warpId - 1u) * colThreads + lane;
                scratch[0u * planeStride + base] = acc0;
                scratch[1u * planeStride + base] = acc1;
                scratch[2u * planeStride + base] = acc2;
                scratch[3u * planeStride + base] = acc3;
            }
            __syncthreads();
            if (warpId == 0u && lane < colThreads && j < N) {
                AccT s0 = acc0, s1 = acc1, s2 = acc2, s3 = acc3;
                for (unsigned int w = 0u; w < numOtherWarps; ++w) {
                    const unsigned int base = w * colThreads + lane;
                    s0 += scratch[0u * planeStride + base];
                    s1 += scratch[1u * planeStride + base];
                    s2 += scratch[2u * planeStride + base];
                    s3 += scratch[3u * planeStride + base];
                }
                if constexpr (std::is_same<T, float>::value) {
                    if (zs == 1 && j + 3 < N && ((reinterpret_cast<uintptr_t>(output + j) & 15u) == 0u)) {
                        *reinterpret_cast<float4*>(output + j) = make_float4(
                            static_cast<float>(s0), static_cast<float>(s1),
                            static_cast<float>(s2), static_cast<float>(s3));
                    } else {
                        output[j * zs] = static_cast<T>(s0);
                        if (j + 1 < N) output[(j + 1) * zs] = static_cast<T>(s1);
                        if (j + 2 < N) output[(j + 2) * zs] = static_cast<T>(s2);
                        if (j + 3 < N) output[(j + 3) * zs] = static_cast<T>(s3);
                    }
                } else {
                    output[j * zs] = static_cast<T>(s0);
                    if (j + 1 < N) output[(j + 1) * zs] = static_cast<T>(s1);
                    if (j + 2 < N) output[(j + 2) * zs] = static_cast<T>(s2);
                    if (j + 3 < N) output[(j + 3) * zs] = static_cast<T>(s3);
                }
            }
            if (jTile + tileStride < N) __syncthreads();
        }
        return;
    }

    // Fast path 2b: N-contiguous C-order weight (ws1 == 1) with 4-way K-split and 4-column
    // vectorized loads (uint2 for FP16/BF16, float4 for FP32, double2x2 for FP64).
    // Preserves blockDim.x output columns per block while issuing full-cache-line loads
    // and 4 independent accumulators per thread.
    if (kSplitMode == 1) {
        const unsigned int colThreads = blockDim.x >> 2;
        const unsigned int kSplit = threadIdx.x / colThreads;
        const unsigned int colTid = threadIdx.x - kSplit * colThreads;
        const LongType kChunk = (K + 3) >> 2;
        const LongType kStart = static_cast<LongType>(kSplit) * kChunk;
        const LongType kEnd = kStart + kChunk < K ? kStart + kChunk : K;
        const LongType tileStride = static_cast<LongType>(gridDim.x) * blockDim.x;
        for (LongType jTile = static_cast<LongType>(blockIdx.x) * blockDim.x; jTile < N; jTile += tileStride) {
            const LongType j = jTile + static_cast<LongType>(colTid) * 4;
            AccT acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
            if (j + 3 < N) {
                const W* wPtr = weight + kStart * ws0 + j;
                LongType k = kStart;
                for (; k + 1 < kEnd; k += 2) {
                    const AccT nx0 = normX[k];
                    const AccT nx1 = normX[k + 1];
                    AccT a0, a1, a2, a3, b0, b1, b2, b3;
                    rmsLoad4Ldg<W, AccT>(wPtr, a0, a1, a2, a3);
                    rmsLoad4Ldg<W, AccT>(wPtr + ws0, b0, b1, b2, b3);
                    acc0 += nx0 * a0 + nx1 * b0;
                    acc1 += nx0 * a1 + nx1 * b1;
                    acc2 += nx0 * a2 + nx1 * b2;
                    acc3 += nx0 * a3 + nx1 * b3;
                    wPtr += ws0 * 2;
                }
                if (k < kEnd) {
                    const AccT nx0 = normX[k];
                    AccT a0, a1, a2, a3;
                    rmsLoad4Ldg<W, AccT>(wPtr, a0, a1, a2, a3);
                    acc0 += nx0 * a0;
                    acc1 += nx0 * a1;
                    acc2 += nx0 * a2;
                    acc3 += nx0 * a3;
                }
            } else if (j < N) {
                const int rem = static_cast<int>(N - j);
                for (LongType k = kStart; k < kEnd; ++k) {
                    const AccT nx = normX[k];
                    const W* wPtr = weight + k * ws0 + j;
                    acc0 += nx * rmsLoadLdgScalar<W, AccT>(wPtr);
                    if (rem > 1) acc1 += nx * rmsLoadLdgScalar<W, AccT>(wPtr + 1);
                    if (rem > 2) acc2 += nx * rmsLoadLdgScalar<W, AccT>(wPtr + 2);
                }
            }
            if (kSplit > 0) {
                const unsigned int base = (kSplit - 1) * blockDim.x + colTid * 4;
                scratch[base + 0] = acc0;
                scratch[base + 1] = acc1;
                scratch[base + 2] = acc2;
                scratch[base + 3] = acc3;
            }
            __syncthreads();
            if (kSplit == 0 && j < N) {
                const unsigned int off = colTid * 4;
                const AccT s0 = acc0 + scratch[off + 0] + scratch[blockDim.x + off + 0] + scratch[2 * blockDim.x + off + 0];
                output[j * zs] = static_cast<T>(s0);
                if (j + 1 < N) {
                    const AccT s1 = acc1 + scratch[off + 1] + scratch[blockDim.x + off + 1] + scratch[2 * blockDim.x + off + 1];
                    output[(j + 1) * zs] = static_cast<T>(s1);
                }
                if (j + 2 < N) {
                    const AccT s2 = acc2 + scratch[off + 2] + scratch[blockDim.x + off + 2] + scratch[2 * blockDim.x + off + 2];
                    output[(j + 2) * zs] = static_cast<T>(s2);
                }
                if (j + 3 < N) {
                    const AccT s3 = acc3 + scratch[off + 3] + scratch[blockDim.x + off + 3] + scratch[2 * blockDim.x + off + 3];
                    output[(j + 3) * zs] = static_cast<T>(s3);
                }
            }
            if (jTile + tileStride < N) __syncthreads();
        }
        return;
    }

    // Generic fallback for arbitrary weight strides or small shapes.
    for (LongType j = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
         j < N; j += static_cast<LongType>(gridDim.x) * blockDim.x) {
        AccT acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
        const W* wCol = weight + j * ws1;
        LongType k = 0;
        for (; k + 3 < K; k += 4) {
            acc0 += normX[k] * rmsLoadLdgScalar<W, AccT>(wCol + k * ws0);
            acc1 += normX[k + 1] * rmsLoadLdgScalar<W, AccT>(wCol + (k + 1) * ws0);
            acc2 += normX[k + 2] * rmsLoadLdgScalar<W, AccT>(wCol + (k + 2) * ws0);
            acc3 += normX[k + 3] * rmsLoadLdgScalar<W, AccT>(wCol + (k + 3) * ws0);
        }
        AccT acc = (acc0 + acc1) + (acc2 + acc3);
        for (; k < K; ++k)
            acc += normX[k] * rmsLoadLdgScalar<W, AccT>(wCol + k * ws0);
        output[j * zs] = static_cast<T>(acc);
    }
}

static constexpr unsigned int kRmsLinWarpSize = 32u;
static constexpr int kRmsLinStagedLoads = 4;

template <typename W>
struct RmsLinVec2Unpack;

#ifdef HAS_FLOAT16
template <>
struct RmsLinVec2Unpack<float16> {
    static SD_DEVICE SD_INLINE float2 unpack(uint32_t raw) {
        return __half22float2(*reinterpret_cast<const __half2*>(&raw));
    }
};
#endif

#ifdef HAS_BFLOAT16
template <>
struct RmsLinVec2Unpack<bfloat16> {
    static SD_DEVICE SD_INLINE float2 unpack(uint32_t raw) {
        return make_float2(__uint_as_float((raw & 0xffffu) << 16),
                           __uint_as_float(raw & 0xffff0000u));
    }
};
#endif

static SD_DEVICE SD_INLINE float rmsLinLoadSplitFloat(const float* addr) {
#if defined(__CUDA_ARCH__)
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(addr));
    return v;
#else
    return *addr;
#endif
}

static SD_DEVICE SD_INLINE float2 rmsLinLoadSplitPartial2(const float2* addr) {
#if defined(__CUDA_ARCH__)
    float a, b;
    asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];" : "=f"(a), "=f"(b) : "l"(addr));
    return make_float2(a, b);
#else
    return *addr;
#endif
}

static SD_DEVICE SD_INLINE float4 rmsLinLoadSplitPartial4(const float4* addr) {
#if defined(__CUDA_ARCH__)
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(addr));
    return v;
#else
    return *addr;
#endif
}

static SD_DEVICE SD_INLINE bool rmsLinArriveTicketWarp0(
    unsigned int* tickets, unsigned int tileIdx, int splitK) {
#if defined(__CUDA_ARCH__)
    __syncwarp();
    unsigned int done = 0u;
    if (threadIdx.x == 0) {
        asm volatile("atom.release.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(done)
                     : "l"(tickets + tileIdx)
                     : "memory");
        if (done + 1u == static_cast<unsigned int>(splitK)) {
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
            tickets[tileIdx] = 0u;
        }
    }
    return __shfl_sync(0xffffffffu, done + 1u == static_cast<unsigned int>(splitK), 0);
#else
    (void)tickets;
    (void)tileIdx;
    (void)splitK;
    return false;
#endif
}

// Dedicated wide-vocab M == 1 fused RMSNorm + Linear kernel for C-order [K, N] HALF/BFLOAT16
// weights (e.g. SmolDocling N=49280, Qwen3.5 N=248320): 8 columns/thread via 16-byte LDG.128
// (uint4) loads, 8 threads/tile-row = 64 cols/tile (128B coalesced per quarter-warp, matching
// 256-block wave balance), 32-way K-split, 2-row K-unroll, and vectorized 16-byte STG.128 stores.
template <typename W, typename T, typename G>
static SD_KERNEL void rmsNormLinearWideVocabVec8Kernel(
    const T* __restrict__ x, const G* __restrict__ gamma, const W* __restrict__ weight,
    T* __restrict__ output, const T* __restrict__ skip, T* __restrict__ hiddenOut,
    LongType K, LongType N, LongType xs, LongType gs, LongType zs,
    LongType skipStride, LongType hiddenStride, LongType ws0, double epsilon) {
    extern __shared__ double linearWideVec8Shared[];
    float* normX = reinterpret_cast<float*>(linearWideVec8Shared);
    float* scratch = normX + K;

    float sumSq = 0.0f;
    for (LongType i = threadIdx.x; i < K; i += blockDim.x) {
        float v = static_cast<float>(x[i * xs]);
        if (skip != nullptr) {
            v += static_cast<float>(skip[i * skipStride]);
            if (hiddenOut != nullptr && blockIdx.x == 0) {
                hiddenOut[i * hiddenStride] = static_cast<T>(v);
            }
        }
        normX[i] = v;
        sumSq += v * v;
    }
    const float total = sd::device::blockReduceSum(sumSq, scratch);
    __shared__ float inv;
    if (threadIdx.x == 0) {
        inv = 1.0f / math::sd_sqrt<float, float>(total / static_cast<float>(K) + static_cast<float>(epsilon));
    }
    __syncthreads();
    for (LongType i = threadIdx.x; i < K; i += blockDim.x) {
        const float scale = gamma != nullptr ? static_cast<float>(gamma[i * gs]) : 1.0f;
        const float nv = normX[i] * inv * scale;
        normX[i] = (skip != nullptr) ? static_cast<float>(static_cast<T>(nv)) : nv;
    }
    __syncthreads();

    constexpr unsigned int colThreads = 8u;
    constexpr LongType tileCols = 64;
    const unsigned int numSplits = blockDim.x >> 3;
    const unsigned int kSplit = threadIdx.x >> 3;
    const unsigned int colTid = threadIdx.x & 7u;
    const unsigned int warpId = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int numWarps = blockDim.x >> 5;
    const unsigned int numOtherWarps = numWarps - 1u;
    const unsigned int planeStride = numOtherWarps * colThreads;
    const int kInt = static_cast<int>(K);
    const int kChunk = (kInt + static_cast<int>(numSplits) - 1) / static_cast<int>(numSplits);
    const int kStart = static_cast<int>(kSplit) * kChunk;
    const int kEnd = kStart + kChunk < kInt ? kStart + kChunk : kInt;
    const LongType tileStride = static_cast<LongType>(gridDim.x) * tileCols;

    for (LongType jTile = static_cast<LongType>(blockIdx.x) * tileCols; jTile < N; jTile += tileStride) {
        const LongType j = jTile + static_cast<LongType>(colTid) * 8;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
        if (j + 7 < N && kStart < kEnd) {
            const W* wPtr = weight + static_cast<LongType>(kStart) * ws0 + j;
            int k = kStart;
            for (; k + 1 < kEnd; k += 2) {
                const float nx0 = normX[k];
                const float nx1 = normX[k + 1];
                const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(wPtr));
                const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(wPtr + ws0));
                wPtr += ws0 * 2;
                {
                    float2 f = RmsLinVec2Unpack<W>::unpack(v0.x);
                    acc0 = fmaf(nx0, f.x, acc0);
                    acc1 = fmaf(nx0, f.y, acc1);
                    f = RmsLinVec2Unpack<W>::unpack(v0.y);
                    acc2 = fmaf(nx0, f.x, acc2);
                    acc3 = fmaf(nx0, f.y, acc3);
                    f = RmsLinVec2Unpack<W>::unpack(v0.z);
                    acc4 = fmaf(nx0, f.x, acc4);
                    acc5 = fmaf(nx0, f.y, acc5);
                    f = RmsLinVec2Unpack<W>::unpack(v0.w);
                    acc6 = fmaf(nx0, f.x, acc6);
                    acc7 = fmaf(nx0, f.y, acc7);
                }
                {
                    float2 f = RmsLinVec2Unpack<W>::unpack(v1.x);
                    acc0 = fmaf(nx1, f.x, acc0);
                    acc1 = fmaf(nx1, f.y, acc1);
                    f = RmsLinVec2Unpack<W>::unpack(v1.y);
                    acc2 = fmaf(nx1, f.x, acc2);
                    acc3 = fmaf(nx1, f.y, acc3);
                    f = RmsLinVec2Unpack<W>::unpack(v1.z);
                    acc4 = fmaf(nx1, f.x, acc4);
                    acc5 = fmaf(nx1, f.y, acc5);
                    f = RmsLinVec2Unpack<W>::unpack(v1.w);
                    acc6 = fmaf(nx1, f.x, acc6);
                    acc7 = fmaf(nx1, f.y, acc7);
                }
            }
            if (k < kEnd) {
                const float nx0 = normX[k];
                const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(wPtr));
                float2 f = RmsLinVec2Unpack<W>::unpack(v0.x);
                acc0 = fmaf(nx0, f.x, acc0);
                acc1 = fmaf(nx0, f.y, acc1);
                f = RmsLinVec2Unpack<W>::unpack(v0.y);
                acc2 = fmaf(nx0, f.x, acc2);
                acc3 = fmaf(nx0, f.y, acc3);
                f = RmsLinVec2Unpack<W>::unpack(v0.z);
                acc4 = fmaf(nx0, f.x, acc4);
                acc5 = fmaf(nx0, f.y, acc5);
                f = RmsLinVec2Unpack<W>::unpack(v0.w);
                acc6 = fmaf(nx0, f.x, acc6);
                acc7 = fmaf(nx0, f.y, acc7);
            }
        }
        // Fold all 4 quarter-warps into lanes 0..7 in registers.
        acc0 += __shfl_down_sync(0xffffffffu, acc0, 16);
        acc1 += __shfl_down_sync(0xffffffffu, acc1, 16);
        acc2 += __shfl_down_sync(0xffffffffu, acc2, 16);
        acc3 += __shfl_down_sync(0xffffffffu, acc3, 16);
        acc4 += __shfl_down_sync(0xffffffffu, acc4, 16);
        acc5 += __shfl_down_sync(0xffffffffu, acc5, 16);
        acc6 += __shfl_down_sync(0xffffffffu, acc6, 16);
        acc7 += __shfl_down_sync(0xffffffffu, acc7, 16);
        acc0 += __shfl_down_sync(0xffffffffu, acc0, 8);
        acc1 += __shfl_down_sync(0xffffffffu, acc1, 8);
        acc2 += __shfl_down_sync(0xffffffffu, acc2, 8);
        acc3 += __shfl_down_sync(0xffffffffu, acc3, 8);
        acc4 += __shfl_down_sync(0xffffffffu, acc4, 8);
        acc5 += __shfl_down_sync(0xffffffffu, acc5, 8);
        acc6 += __shfl_down_sync(0xffffffffu, acc6, 8);
        acc7 += __shfl_down_sync(0xffffffffu, acc7, 8);
        if (warpId > 0u && lane < colThreads) {
            const unsigned int base = (warpId - 1u) * colThreads + lane;
            scratch[0u * planeStride + base] = acc0;
            scratch[1u * planeStride + base] = acc1;
            scratch[2u * planeStride + base] = acc2;
            scratch[3u * planeStride + base] = acc3;
            scratch[4u * planeStride + base] = acc4;
            scratch[5u * planeStride + base] = acc5;
            scratch[6u * planeStride + base] = acc6;
            scratch[7u * planeStride + base] = acc7;
        }
        __syncthreads();
        if (warpId == 0u && lane < colThreads && j + 7 < N) {
            for (unsigned int w = 0u; w < numOtherWarps; ++w) {
                const unsigned int base = w * colThreads + lane;
                acc0 += scratch[0u * planeStride + base];
                acc1 += scratch[1u * planeStride + base];
                acc2 += scratch[2u * planeStride + base];
                acc3 += scratch[3u * planeStride + base];
                acc4 += scratch[4u * planeStride + base];
                acc5 += scratch[5u * planeStride + base];
                acc6 += scratch[6u * planeStride + base];
                acc7 += scratch[7u * planeStride + base];
            }
            if constexpr (std::is_same<T, float>::value) {
                if (zs == 1 && ((reinterpret_cast<uintptr_t>(output + j) & 15u) == 0u)) {
                    *reinterpret_cast<float4*>(output + j) = make_float4(acc0, acc1, acc2, acc3);
                    *reinterpret_cast<float4*>(output + j + 4) = make_float4(acc4, acc5, acc6, acc7);
                } else {
                    output[(j + 0) * zs] = acc0;
                    output[(j + 1) * zs] = acc1;
                    output[(j + 2) * zs] = acc2;
                    output[(j + 3) * zs] = acc3;
                    output[(j + 4) * zs] = acc4;
                    output[(j + 5) * zs] = acc5;
                    output[(j + 6) * zs] = acc6;
                    output[(j + 7) * zs] = acc7;
                }
#if defined(__CUDA_ARCH__) && defined(HAS_FLOAT16)
            } else if constexpr (std::is_same<T, float16>::value) {
                if (zs == 1 && ((reinterpret_cast<uintptr_t>(output + j) & 15u) == 0u)) {
                    const __half2 h01 = __float22half2_rn(make_float2(acc0, acc1));
                    const __half2 h23 = __float22half2_rn(make_float2(acc2, acc3));
                    const __half2 h45 = __float22half2_rn(make_float2(acc4, acc5));
                    const __half2 h67 = __float22half2_rn(make_float2(acc6, acc7));
                    uint4 packed;
                    packed.x = *reinterpret_cast<const uint32_t*>(&h01);
                    packed.y = *reinterpret_cast<const uint32_t*>(&h23);
                    packed.z = *reinterpret_cast<const uint32_t*>(&h45);
                    packed.w = *reinterpret_cast<const uint32_t*>(&h67);
                    *reinterpret_cast<uint4*>(output + j) = packed;
                } else {
                    output[(j + 0) * zs] = static_cast<T>(acc0);
                    output[(j + 1) * zs] = static_cast<T>(acc1);
                    output[(j + 2) * zs] = static_cast<T>(acc2);
                    output[(j + 3) * zs] = static_cast<T>(acc3);
                    output[(j + 4) * zs] = static_cast<T>(acc4);
                    output[(j + 5) * zs] = static_cast<T>(acc5);
                    output[(j + 6) * zs] = static_cast<T>(acc6);
                    output[(j + 7) * zs] = static_cast<T>(acc7);
                }
#endif
            } else {
                output[(j + 0) * zs] = static_cast<T>(acc0);
                output[(j + 1) * zs] = static_cast<T>(acc1);
                output[(j + 2) * zs] = static_cast<T>(acc2);
                output[(j + 3) * zs] = static_cast<T>(acc3);
                output[(j + 4) * zs] = static_cast<T>(acc4);
                output[(j + 5) * zs] = static_cast<T>(acc5);
                output[(j + 6) * zs] = static_cast<T>(acc6);
                output[(j + 7) * zs] = static_cast<T>(acc7);
            }
        }
        if (jTile + tileStride < N) __syncthreads();
    }
}

template <typename W, typename T, typename G, bool HasSkip>
static SD_KERNEL void rmsNormLinearColumnVec4SplitKernel(
    const T* __restrict__ x, const T* __restrict__ skip, const G* __restrict__ gamma,
    const W* __restrict__ weight, T* __restrict__ hiddenOut,
    LongType xs, LongType skipStride, LongType gs, LongType hiddenStride,
    float epsilon, float4* __restrict__ splitOut, float* __restrict__ splitSumSq,
    unsigned int* __restrict__ tickets,
    T* __restrict__ output, LongType zs, LongType K, LongType N, int splitK) {
    extern __shared__ double rmsLinVec4SplitShared[];
    float* partials = reinterpret_cast<float*>(rmsLinVec4SplitShared);
    float* sNormX = partials + 4u * kRmsLinWarpSize * blockDim.y;
    const int splitIdx = static_cast<int>(blockIdx.y);
    const LongType perSplit = (K + splitK - 1) / splitK;
    const LongType kStart = static_cast<LongType>(splitIdx) * perSplit;
    const LongType kEnd = (kStart + perSplit < K) ? (kStart + perSplit) : K;
    const LongType sliceLen = kStart < kEnd ? (kEnd - kStart) : 0;
    float* sRed = sNormX + perSplit;

    const unsigned int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const unsigned int nThreads = blockDim.x * blockDim.y;
    const bool writeHidden = HasSkip && (hiddenOut != nullptr) && (blockIdx.x == 0);
    float sumSq = 0.0f;
    for (LongType i = tid; i < sliceLen; i += nThreads) {
        const LongType k = kStart + i;
        float h = static_cast<float>(x[k * xs]);
        if constexpr (HasSkip) {
            h += static_cast<float>(skip[k * skipStride]);
            if (writeHidden) {
                hiddenOut[k * hiddenStride] = static_cast<T>(h);
            }
        }
        sumSq += h * h;
        const float scale = gamma != nullptr ? static_cast<float>(gamma[k * gs]) : 1.0f;
        sNormX[i] = h * scale;
    }
    for (int off = 16; off > 0; off >>= 1) {
        sumSq += __shfl_down_sync(0xffffffffu, sumSq, off);
    }
    if (threadIdx.x == 0) sRed[threadIdx.y] = sumSq;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (unsigned int w = 0; w < blockDim.y; ++w) total += sRed[w];
        splitSumSq[static_cast<LongType>(splitIdx) * gridDim.x + blockIdx.x] = total;
    }

    const LongType colQuad = static_cast<LongType>(blockIdx.x) * kRmsLinWarpSize + threadIdx.x;
    const LongType row0 = colQuad * 4;
    const LongType depthStrideQuads = N / 4;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (row0 < N && sliceLen > 0) {
        const uint2* __restrict__ wQuads = reinterpret_cast<const uint2*>(weight);
        const LongType step = blockDim.y;
        const LongType stepQuads = step * depthStrideQuads;
        const LongType unrollSpan = step * (kRmsLinStagedLoads - 1);
        LongType localK = threadIdx.y;
        const uint2* wPtr = wQuads + (kStart + localK) * depthStrideQuads + colQuad;
        for (; localK + unrollSpan < sliceLen; localK += step * kRmsLinStagedLoads) {
            uint2 rawW[kRmsLinStagedLoads];
            float xVal[kRmsLinStagedLoads];
#pragma unroll
            for (int j = 0; j < kRmsLinStagedLoads; ++j) {
                rawW[j] = __ldg(wPtr + j * stepQuads);
                xVal[j] = sNormX[localK + j * step];
            }
            wPtr += kRmsLinStagedLoads * stepQuads;
#pragma unroll
            for (int j = 0; j < kRmsLinStagedLoads; ++j) {
                const float2 fw01 = RmsLinVec2Unpack<W>::unpack(rawW[j].x);
                const float2 fw23 = RmsLinVec2Unpack<W>::unpack(rawW[j].y);
                const float xv = xVal[j];
                a0 = fmaf(fw01.x, xv, a0);
                a1 = fmaf(fw01.y, xv, a1);
                a2 = fmaf(fw23.x, xv, a2);
                a3 = fmaf(fw23.y, xv, a3);
            }
        }
        for (; localK < sliceLen; localK += step) {
            const uint2 raw = __ldg(wPtr);
            wPtr += stepQuads;
            const float2 fw01 = RmsLinVec2Unpack<W>::unpack(raw.x);
            const float2 fw23 = RmsLinVec2Unpack<W>::unpack(raw.y);
            const float xv = sNormX[localK];
            a0 = fmaf(fw01.x, xv, a0);
            a1 = fmaf(fw01.y, xv, a1);
            a2 = fmaf(fw23.x, xv, a2);
            a3 = fmaf(fw23.y, xv, a3);
        }
    }
    if (threadIdx.y > 0) {
        const unsigned int base = (threadIdx.y - 1u) * (4u * kRmsLinWarpSize) + threadIdx.x;
        partials[base] = a0;
        partials[base + kRmsLinWarpSize] = a1;
        partials[base + 2u * kRmsLinWarpSize] = a2;
        partials[base + 3u * kRmsLinWarpSize] = a3;
    }
    __syncthreads();
    if (threadIdx.y != 0) return;

    if (row0 < N) {
        float t0 = a0, t1 = a1, t2 = a2, t3 = a3;
        for (unsigned int part = 1; part < blockDim.y; ++part) {
            const unsigned int base = (part - 1u) * (4u * kRmsLinWarpSize) + threadIdx.x;
            t0 += partials[base];
            t1 += partials[base + kRmsLinWarpSize];
            t2 += partials[base + 2u * kRmsLinWarpSize];
            t3 += partials[base + 3u * kRmsLinWarpSize];
        }
        splitOut[static_cast<LongType>(splitIdx) * depthStrideQuads + colQuad] = make_float4(t0, t1, t2, t3);
    }
    if (rmsLinArriveTicketWarp0(tickets, blockIdx.x, splitK)) {
        const float laneSq0 = (static_cast<int>(threadIdx.x) < splitK)
            ? rmsLinLoadSplitFloat(splitSumSq + static_cast<LongType>(threadIdx.x) * gridDim.x + blockIdx.x)
            : 0.0f;
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        if (row0 < N) {
            const float4* splitPtr = splitOut + colQuad;
            int s = 0;
            for (; s + 7 < splitK; s += 8) {
                const float4 v0 = rmsLinLoadSplitPartial4(splitPtr);
                const float4 v1 = rmsLinLoadSplitPartial4(splitPtr + depthStrideQuads);
                const float4 v2 = rmsLinLoadSplitPartial4(splitPtr + 2 * depthStrideQuads);
                const float4 v3 = rmsLinLoadSplitPartial4(splitPtr + 3 * depthStrideQuads);
                const float4 v4 = rmsLinLoadSplitPartial4(splitPtr + 4 * depthStrideQuads);
                const float4 v5 = rmsLinLoadSplitPartial4(splitPtr + 5 * depthStrideQuads);
                const float4 v6 = rmsLinLoadSplitPartial4(splitPtr + 6 * depthStrideQuads);
                const float4 v7 = rmsLinLoadSplitPartial4(splitPtr + 7 * depthStrideQuads);
                splitPtr += 8 * depthStrideQuads;
                t0 += v0.x; t0 += v1.x; t0 += v2.x; t0 += v3.x;
                t0 += v4.x; t0 += v5.x; t0 += v6.x; t0 += v7.x;
                t1 += v0.y; t1 += v1.y; t1 += v2.y; t1 += v3.y;
                t1 += v4.y; t1 += v5.y; t1 += v6.y; t1 += v7.y;
                t2 += v0.z; t2 += v1.z; t2 += v2.z; t2 += v3.z;
                t2 += v4.z; t2 += v5.z; t2 += v6.z; t2 += v7.z;
                t3 += v0.w; t3 += v1.w; t3 += v2.w; t3 += v3.w;
                t3 += v4.w; t3 += v5.w; t3 += v6.w; t3 += v7.w;
            }
            if (s + 3 < splitK) {
                const float4 v0 = rmsLinLoadSplitPartial4(splitPtr);
                const float4 v1 = rmsLinLoadSplitPartial4(splitPtr + depthStrideQuads);
                const float4 v2 = rmsLinLoadSplitPartial4(splitPtr + 2 * depthStrideQuads);
                const float4 v3 = rmsLinLoadSplitPartial4(splitPtr + 3 * depthStrideQuads);
                splitPtr += 4 * depthStrideQuads;
                s += 4;
                t0 += v0.x; t0 += v1.x; t0 += v2.x; t0 += v3.x;
                t1 += v0.y; t1 += v1.y; t1 += v2.y; t1 += v3.y;
                t2 += v0.z; t2 += v1.z; t2 += v2.z; t2 += v3.z;
                t3 += v0.w; t3 += v1.w; t3 += v2.w; t3 += v3.w;
            }
            if (s + 1 < splitK) {
                const float4 v0 = rmsLinLoadSplitPartial4(splitPtr);
                const float4 v1 = rmsLinLoadSplitPartial4(splitPtr + depthStrideQuads);
                splitPtr += 2 * depthStrideQuads;
                s += 2;
                t0 += v0.x; t0 += v1.x;
                t1 += v0.y; t1 += v1.y;
                t2 += v0.z; t2 += v1.z;
                t3 += v0.w; t3 += v1.w;
            }
            if (s < splitK) {
                const float4 v = rmsLinLoadSplitPartial4(splitPtr);
                t0 += v.x;
                t1 += v.y;
                t2 += v.z;
                t3 += v.w;
            }
        }
        float totalSq = 0.0f;
        const int firstChunk = splitK < kRmsLinWarpSize ? splitK : kRmsLinWarpSize;
        for (int s = 0; s < firstChunk; ++s) {
            totalSq += __shfl_sync(0xffffffffu, laneSq0, s);
        }
        for (int sBase = kRmsLinWarpSize; sBase < splitK; sBase += kRmsLinWarpSize) {
            const int sIdx = sBase + static_cast<int>(threadIdx.x);
            const float laneSq = (sIdx < splitK)
                ? rmsLinLoadSplitFloat(splitSumSq + static_cast<LongType>(sIdx) * gridDim.x + blockIdx.x)
                : 0.0f;
            const int chunk = (splitK - sBase) < kRmsLinWarpSize ? (splitK - sBase) : kRmsLinWarpSize;
            for (int s = 0; s < chunk; ++s) {
                totalSq += __shfl_sync(0xffffffffu, laneSq, s);
            }
        }
        const float invRms = rsqrtf(totalSq / static_cast<float>(K) + epsilon);
        if (row0 < N) {
            t0 *= invRms;
            t1 *= invRms;
            t2 *= invRms;
            t3 *= invRms;
            if constexpr (std::is_same<T, float>::value) {
                if (zs == 1 && ((reinterpret_cast<uintptr_t>(output + row0) & 15u) == 0u)) {
                    *reinterpret_cast<float4*>(output + row0) = make_float4(t0, t1, t2, t3);
                } else {
                    output[row0 * zs] = t0;
                    output[(row0 + 1) * zs] = t1;
                    output[(row0 + 2) * zs] = t2;
                    output[(row0 + 3) * zs] = t3;
                }
#if defined(__CUDA_ARCH__) && defined(HAS_FLOAT16)
            } else if constexpr (std::is_same<T, float16>::value) {
                if (zs == 1 && ((reinterpret_cast<uintptr_t>(output + row0) & 7u) == 0u)) {
                    const __half2 h01 = __float22half2_rn(make_float2(t0, t1));
                    const __half2 h23 = __float22half2_rn(make_float2(t2, t3));
                    uint2 packed;
                    packed.x = *reinterpret_cast<const uint32_t*>(&h01);
                    packed.y = *reinterpret_cast<const uint32_t*>(&h23);
                    *reinterpret_cast<uint2*>(output + row0) = packed;
                } else {
                    output[row0 * zs] = static_cast<T>(t0);
                    output[(row0 + 1) * zs] = static_cast<T>(t1);
                    output[(row0 + 2) * zs] = static_cast<T>(t2);
                    output[(row0 + 3) * zs] = static_cast<T>(t3);
                }
#endif
            } else {
                output[row0 * zs] = static_cast<T>(t0);
                output[(row0 + 1) * zs] = static_cast<T>(t1);
                output[(row0 + 2) * zs] = static_cast<T>(t2);
                output[(row0 + 3) * zs] = static_cast<T>(t3);
            }
        }
    }
}

template <typename W, typename T, typename G, bool HasSkip>
static SD_KERNEL void rmsNormLinearColumnVec2SplitKernel(
    const T* __restrict__ x, const T* __restrict__ skip, const G* __restrict__ gamma,
    const W* __restrict__ weight, T* __restrict__ hiddenOut,
    LongType xs, LongType skipStride, LongType gs, LongType hiddenStride,
    float epsilon, float2* __restrict__ splitOut, float* __restrict__ splitSumSq,
    unsigned int* __restrict__ tickets,
    T* __restrict__ output, LongType zs, LongType K, LongType N, int splitK) {
    extern __shared__ double rmsLinSplitShared[];
    float* partials = reinterpret_cast<float*>(rmsLinSplitShared);
    float* sNormX = partials + 2u * kRmsLinWarpSize * blockDim.y;
    const int splitIdx = static_cast<int>(blockIdx.y);
    const LongType perSplit = (K + splitK - 1) / splitK;
    const LongType kStart = static_cast<LongType>(splitIdx) * perSplit;
    const LongType kEnd = (kStart + perSplit < K) ? (kStart + perSplit) : K;
    const LongType sliceLen = kStart < kEnd ? (kEnd - kStart) : 0;
    float* sRed = sNormX + perSplit;

    // Each split block only processes its own [kStart, kEnd) slice: computes h = x (+ skip),
    // writes its slice of hiddenOut (for blockIdx.x == 0), stages sNormX[i] = h * gamma[k],
    // and reduces its partial sumSq. Final invRms scaling is applied once by the winning ticket
    // block after summing splitSumSq[0..splitK-1], cutting prologue barriers from 3 to 1 and
    // prologue memory traffic by splitK (e.g. 9x).
    const unsigned int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const unsigned int nThreads = blockDim.x * blockDim.y;
    const bool writeHidden = HasSkip && (hiddenOut != nullptr) && (blockIdx.x == 0);
    float sumSq = 0.0f;
    for (LongType i = tid; i < sliceLen; i += nThreads) {
        const LongType k = kStart + i;
        float h = static_cast<float>(x[k * xs]);
        if constexpr (HasSkip) {
            h += static_cast<float>(skip[k * skipStride]);
            if (writeHidden) {
                hiddenOut[k * hiddenStride] = static_cast<T>(h);
            }
        }
        sumSq += h * h;
        const float scale = gamma != nullptr ? static_cast<float>(gamma[k * gs]) : 1.0f;
        sNormX[i] = h * scale;
    }
    for (int off = 16; off > 0; off >>= 1) {
        sumSq += __shfl_down_sync(0xffffffffu, sumSq, off);
    }
    if (threadIdx.x == 0) sRed[threadIdx.y] = sumSq;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (unsigned int w = 0; w < blockDim.y; ++w) total += sRed[w];
        splitSumSq[static_cast<LongType>(splitIdx) * gridDim.x + blockIdx.x] = total;
    }

    const LongType colPair = static_cast<LongType>(blockIdx.x) * kRmsLinWarpSize + threadIdx.x;
    const LongType row0 = colPair * 2;
    const LongType depthStridePairs = N / 2;

    float a0 = 0.0f, a1 = 0.0f;
    if (row0 < N && sliceLen > 0) {
        const uint32_t* __restrict__ wPairs = reinterpret_cast<const uint32_t*>(weight);
        const LongType step = blockDim.y;
        const LongType stepPairs = step * depthStridePairs;
        const LongType unrollSpan = step * (kRmsLinStagedLoads - 1);
        LongType localK = threadIdx.y;
        const uint32_t* wPtr = wPairs + (kStart + localK) * depthStridePairs + colPair;
        for (; localK + unrollSpan < sliceLen; localK += step * kRmsLinStagedLoads) {
            uint32_t rawW[kRmsLinStagedLoads];
            float xVal[kRmsLinStagedLoads];
#pragma unroll
            for (int j = 0; j < kRmsLinStagedLoads; ++j) {
                rawW[j] = __ldg(wPtr + j * stepPairs);
                xVal[j] = sNormX[localK + j * step];
            }
            wPtr += kRmsLinStagedLoads * stepPairs;
#pragma unroll
            for (int j = 0; j < kRmsLinStagedLoads; ++j) {
                const float2 fw = RmsLinVec2Unpack<W>::unpack(rawW[j]);
                a0 = fmaf(fw.x, xVal[j], a0);
                a1 = fmaf(fw.y, xVal[j], a1);
            }
        }
        for (; localK < sliceLen; localK += step) {
            const float2 fw = RmsLinVec2Unpack<W>::unpack(__ldg(wPtr));
            wPtr += stepPairs;
            const float xv = sNormX[localK];
            a0 = fmaf(fw.x, xv, a0);
            a1 = fmaf(fw.y, xv, a1);
        }
    }
    if (threadIdx.y > 0) {
        const unsigned int base = (threadIdx.y - 1u) * (2u * kRmsLinWarpSize) + threadIdx.x;
        partials[base] = a0;
        partials[base + kRmsLinWarpSize] = a1;
    }
    __syncthreads();
    if (threadIdx.y != 0) return;

    if (row0 < N) {
        float t0 = a0, t1 = a1;
        for (unsigned int part = 1; part < blockDim.y; ++part) {
            const unsigned int base = (part - 1u) * (2u * kRmsLinWarpSize) + threadIdx.x;
            t0 += partials[base];
            t1 += partials[base + kRmsLinWarpSize];
        }
        splitOut[static_cast<LongType>(splitIdx) * depthStridePairs + colPair] = make_float2(t0, t1);
    }
    if (rmsLinArriveTicketWarp0(tickets, blockIdx.x, splitK)) {
        const float laneSq0 = (static_cast<int>(threadIdx.x) < splitK)
            ? rmsLinLoadSplitFloat(splitSumSq + static_cast<LongType>(threadIdx.x) * gridDim.x + blockIdx.x)
            : 0.0f;
        float t0 = 0.0f, t1 = 0.0f;
        if (row0 < N) {
            const float2* splitPtr = splitOut + colPair;
            int s = 0;
            for (; s + 7 < splitK; s += 8) {
                const float2 v0 = rmsLinLoadSplitPartial2(splitPtr);
                const float2 v1 = rmsLinLoadSplitPartial2(splitPtr + depthStridePairs);
                const float2 v2 = rmsLinLoadSplitPartial2(splitPtr + 2 * depthStridePairs);
                const float2 v3 = rmsLinLoadSplitPartial2(splitPtr + 3 * depthStridePairs);
                const float2 v4 = rmsLinLoadSplitPartial2(splitPtr + 4 * depthStridePairs);
                const float2 v5 = rmsLinLoadSplitPartial2(splitPtr + 5 * depthStridePairs);
                const float2 v6 = rmsLinLoadSplitPartial2(splitPtr + 6 * depthStridePairs);
                const float2 v7 = rmsLinLoadSplitPartial2(splitPtr + 7 * depthStridePairs);
                splitPtr += 8 * depthStridePairs;
                t0 += v0.x; t0 += v1.x; t0 += v2.x; t0 += v3.x;
                t0 += v4.x; t0 += v5.x; t0 += v6.x; t0 += v7.x;
                t1 += v0.y; t1 += v1.y; t1 += v2.y; t1 += v3.y;
                t1 += v4.y; t1 += v5.y; t1 += v6.y; t1 += v7.y;
            }
            if (s + 3 < splitK) {
                const float2 v0 = rmsLinLoadSplitPartial2(splitPtr);
                const float2 v1 = rmsLinLoadSplitPartial2(splitPtr + depthStridePairs);
                const float2 v2 = rmsLinLoadSplitPartial2(splitPtr + 2 * depthStridePairs);
                const float2 v3 = rmsLinLoadSplitPartial2(splitPtr + 3 * depthStridePairs);
                splitPtr += 4 * depthStridePairs;
                s += 4;
                t0 += v0.x; t0 += v1.x; t0 += v2.x; t0 += v3.x;
                t1 += v0.y; t1 += v1.y; t1 += v2.y; t1 += v3.y;
            }
            if (s + 1 < splitK) {
                const float2 v0 = rmsLinLoadSplitPartial2(splitPtr);
                const float2 v1 = rmsLinLoadSplitPartial2(splitPtr + depthStridePairs);
                splitPtr += 2 * depthStridePairs;
                s += 2;
                t0 += v0.x; t0 += v1.x;
                t1 += v0.y; t1 += v1.y;
            }
            if (s < splitK) {
                const float2 v = rmsLinLoadSplitPartial2(splitPtr);
                t0 += v.x;
                t1 += v.y;
            }
        }
        float totalSq = 0.0f;
        const int firstChunk = splitK < kRmsLinWarpSize ? splitK : kRmsLinWarpSize;
        for (int s = 0; s < firstChunk; ++s) {
            totalSq += __shfl_sync(0xffffffffu, laneSq0, s);
        }
        for (int sBase = kRmsLinWarpSize; sBase < splitK; sBase += kRmsLinWarpSize) {
            const int sIdx = sBase + static_cast<int>(threadIdx.x);
            const float laneSq = (sIdx < splitK)
                ? rmsLinLoadSplitFloat(splitSumSq + static_cast<LongType>(sIdx) * gridDim.x + blockIdx.x)
                : 0.0f;
            const int chunk = (splitK - sBase) < kRmsLinWarpSize ? (splitK - sBase) : kRmsLinWarpSize;
            for (int s = 0; s < chunk; ++s) {
                totalSq += __shfl_sync(0xffffffffu, laneSq, s);
            }
        }
        const float invRms = rsqrtf(totalSq / static_cast<float>(K) + epsilon);
        if (row0 < N) {
            t0 *= invRms;
            t1 *= invRms;
            if constexpr (std::is_same<T, float>::value) {
                if (zs == 1 && ((reinterpret_cast<uintptr_t>(output + row0) & 7u) == 0u)) {
                    *reinterpret_cast<float2*>(output + row0) = make_float2(t0, t1);
                } else {
                    output[row0 * zs] = t0;
                    output[(row0 + 1) * zs] = t1;
                }
            } else {
                output[row0 * zs] = static_cast<T>(t0);
                output[(row0 + 1) * zs] = static_cast<T>(t1);
            }
        }
    }
}

struct RmsLinSplitScratchSlot {
    void* ptr = nullptr;
    size_t bytes = 0;
    unsigned int* tickets = nullptr;
    size_t ticketCount = 0;
};

static int rmsLinDeviceSmCount(int device) {
    static int cached[16] = {};
    if (device < 0 || device >= 16) return 64;
    int sm = cached[device];
    if (sm <= 0) {
        if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, device) != cudaSuccess || sm <= 0) {
            DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "rmsLinDeviceSmCount");
            sm = 64;
        }
        cached[device] = sm;
    }
    return sm;
}

static bool ensureRmsLinSplitScratch(int device, size_t neededBytes, size_t neededTiles,
                                     cudaStream_t* stream, void*& outScratch,
                                     unsigned int*& outTickets) {
    static thread_local RmsLinSplitScratchSlot tl_scratch[16] = {};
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
        const size_t allocBytes = neededBytes > (256 * 1024) ? neededBytes : (256 * 1024);
        void* p = nullptr;
        if (cudaMalloc(&p, allocBytes) != cudaSuccess || p == nullptr) {
            DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "ensureRmsLinSplitScratch");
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
            DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "ensureRmsLinSplitScratch(tickets)");
            return false;
        }
        if (cudaMemset(t, 0, allocTickets * sizeof(unsigned int)) != cudaSuccess) {
            DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "ensureRmsLinSplitScratch(memset)");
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

template <typename T, typename G, typename W>
static bool tryLaunchRmsNormLinearVec2Split(LaunchContext* context, NDArray* input, NDArray* gamma,
                                            NDArray* weight, NDArray* output, double epsilon,
                                            NDArray* skip, NDArray* hiddenOut) {
    constexpr bool kIsVec2W =
#ifdef HAS_FLOAT16
        std::is_same<W, float16>::value ||
#endif
#ifdef HAS_BFLOAT16
        std::is_same<W, bfloat16>::value ||
#endif
        false;
    constexpr bool kIsVec2T =
        std::is_same<T, float>::value
#ifdef HAS_FLOAT16
        || std::is_same<T, float16>::value
#endif
#ifdef HAS_BFLOAT16
        || std::is_same<T, bfloat16>::value
#endif
        ;
    constexpr bool kIsVec2G =
        std::is_same<G, float>::value
#ifdef HAS_FLOAT16
        || std::is_same<G, float16>::value
#endif
#ifdef HAS_BFLOAT16
        || std::is_same<G, bfloat16>::value
#endif
        ;
    if constexpr (kIsVec2W && kIsVec2T && kIsVec2G) {
        const LongType K = input->sizeAt(1);
        const LongType N = weight->sizeAt(1);
        if (K < 256 || K > 4096 || N < 64 || (N & 1) != 0) return false;
        const LongType ws0 = weight->strideAt(0);
        const LongType ws1 = weight->strideAt(1);
        if (ws1 != 1 || ws0 != N) return false;
        const dim3 dims = getLaunchDims("mixed_gemv_columns");
        if (dims.x == 0 || dims.y < kRmsLinWarpSize) return false;
        cudaStream_t* stream = context->getCudaStream();
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        const int smCount = rmsLinDeviceSmCount(dev);
        const LongType vec4Tiles = (N + 4 * kRmsLinWarpSize - 1) / (4 * kRmsLinWarpSize);
        const LongType vec2Tiles = (N + 2 * kRmsLinWarpSize - 1) / (2 * kRmsLinWarpSize);
        const unsigned int warps = dims.y / kRmsLinWarpSize;
        const unsigned int splitWarps = warps >= 4u ? 4u : warps;
        const size_t maxShared = rmsSharedMemoryPerBlock(context);

        int splitK4 = 1;
        size_t splitShared4 = 0u;
        size_t splitOutBytes4 = 0u;
        size_t sumSqBytes4 = 0u;
        if ((N & 3) == 0 && N >= 128 && vec4Tiles >= 1 && vec4Tiles < smCount && vec4Tiles <= 65535) {
            const int baseMax4 = static_cast<int>(K / 64 < 16 ? K / 64 : 16);
            const int maxByDepth4 = (vec4Tiles * baseMax4 < (smCount * 3) / 4)
                                        ? static_cast<int>(K / 32 < 16 ? K / 32 : 16)
                                        : baseMax4;
            const int desired4 = static_cast<int>((smCount * 2) / vec4Tiles);
            const int cand4 = desired4 < maxByDepth4 ? desired4 : maxByDepth4;
            if (cand4 >= 2 && vec4Tiles * cand4 >= (smCount * 2) / 3) {
                const LongType perSplit4 = (K + cand4 - 1) / cand4;
                const size_t sh4 =
                    static_cast<size_t>(4u * kRmsLinWarpSize * splitWarps + perSplit4 + 32) * sizeof(float);
                if (sh4 <= maxShared) {
                    splitK4 = cand4;
                    splitShared4 = sh4;
                    splitOutBytes4 = ((static_cast<size_t>(splitK4) * static_cast<size_t>(N / 4) * sizeof(float4) + 15u) &
                                      ~size_t(15u));
                    sumSqBytes4 = static_cast<size_t>(splitK4) * static_cast<size_t>(vec4Tiles) * sizeof(float);
                }
            }
        }

        int splitK2 = 1;
        size_t splitShared2 = 0u;
        size_t splitOutBytes2 = 0u;
        size_t sumSqBytes2 = 0u;
        if (vec2Tiles >= 1 && vec2Tiles < smCount && vec2Tiles <= 65535) {
            const int baseMaxByDepth = static_cast<int>(K / 64 < 16 ? K / 64 : 16);
            const int maxByDepth = (vec2Tiles * baseMaxByDepth < smCount)
                                       ? static_cast<int>(K / 32 < 16 ? K / 32 : 16)
                                       : baseMaxByDepth;
            const int desired = static_cast<int>((smCount * 2) / vec2Tiles);
            const int cand2 = desired < maxByDepth ? desired : maxByDepth;
            if (cand2 >= 2) {
                const LongType perSplit2 = (K + cand2 - 1) / cand2;
                const size_t sh2 =
                    static_cast<size_t>(2u * kRmsLinWarpSize * splitWarps + perSplit2 + 32) * sizeof(float);
                if (sh2 <= maxShared) {
                    splitK2 = cand2;
                    splitShared2 = sh2;
                    splitOutBytes2 = ((static_cast<size_t>(splitK2) * static_cast<size_t>(N / 2) * sizeof(float2) + 15u) &
                                      ~size_t(15u));
                    sumSqBytes2 = static_cast<size_t>(splitK2) * static_cast<size_t>(vec2Tiles) * sizeof(float);
                }
            }
        }
        if (splitK4 < 2 && splitK2 < 2) return false;

        void* scratch = nullptr;
        unsigned int* tickets = nullptr;
        const size_t scratchBytes =
            std::max<size_t>(splitK4 >= 2 ? (splitOutBytes4 + sumSqBytes4) : 0u,
                             splitK2 >= 2 ? (splitOutBytes2 + sumSqBytes2) : 0u);
        const size_t neededTiles =
            std::max<size_t>(splitK4 >= 2 ? static_cast<size_t>(vec4Tiles) : 0u,
                             splitK2 >= 2 ? static_cast<size_t>(vec2Tiles) : 0u);
        if (!ensureRmsLinSplitScratch(dev, scratchBytes, neededTiles, stream, scratch, tickets)) {
            return false;
        }

        NDArray::prepareSpecialUse({output, hiddenOut}, {input, gamma, weight, skip});
        const void* wBuf = weight->specialBuffer();
        const bool useVec4 = (splitK4 >= 2) && wBuf != nullptr && ((reinterpret_cast<uintptr_t>(wBuf) & 7u) == 0u);
        const bool useVec2 = !useVec4 && (splitK2 >= 2) && wBuf != nullptr && ((reinterpret_cast<uintptr_t>(wBuf) & 3u) == 0u);
        if (!useVec4 && !useVec2) return false;

        const auto* xPtr = static_cast<const T*>(input->specialBuffer());
        const auto* skipPtr = skip != nullptr ? static_cast<const T*>(skip->specialBuffer()) : nullptr;
        const auto* gPtr = gamma != nullptr ? static_cast<const G*>(gamma->specialBuffer()) : nullptr;
        const auto* wPtr = static_cast<const W*>(wBuf);
        auto* hPtr = (skip != nullptr && hiddenOut != nullptr)
                         ? static_cast<T*>(hiddenOut->specialBuffer())
                         : nullptr;
        auto* outPtr = static_cast<T*>(output->specialBuffer());
        const LongType xs = input->strideAt(-1);
        const LongType skipS = skip != nullptr ? skip->strideAt(-1) : 1;
        const LongType gs = gamma != nullptr ? gamma->strideAt(0) : 1;
        const LongType hs = hiddenOut != nullptr ? hiddenOut->strideAt(-1) : 1;
        const LongType zs = output->strideAt(-1);
        if (useVec4) {
            auto* splitSumSq = reinterpret_cast<float*>(reinterpret_cast<char*>(scratch) + splitOutBytes4);
            const dim3 splitGrid(static_cast<unsigned int>(vec4Tiles), static_cast<unsigned int>(splitK4), 1u);
            if (skip != nullptr) {
                rmsNormLinearColumnVec4SplitKernel<W, T, G, true>
                    <<<splitGrid, dim3(kRmsLinWarpSize, splitWarps), splitShared4, *stream>>>(
                        xPtr, skipPtr, gPtr, wPtr, hPtr, xs, skipS, gs, hs,
                        static_cast<float>(epsilon), reinterpret_cast<float4*>(scratch), splitSumSq, tickets,
                        outPtr, zs, K, N, splitK4);
            } else {
                rmsNormLinearColumnVec4SplitKernel<W, T, G, false>
                    <<<splitGrid, dim3(kRmsLinWarpSize, splitWarps), splitShared4, *stream>>>(
                        xPtr, nullptr, gPtr, wPtr, nullptr, xs, 1, gs, 1,
                        static_cast<float>(epsilon), reinterpret_cast<float4*>(scratch), splitSumSq, tickets,
                        outPtr, zs, K, N, splitK4);
            }
            if (!DebugHelper::streamIsBeingCaptured(stream)) {
                DebugHelper::checkGlobalErrorCode("rmsNormLinearColumnVec4SplitKernel failed");
            }
        } else {
            auto* splitSumSq = reinterpret_cast<float*>(reinterpret_cast<char*>(scratch) + splitOutBytes2);
            const dim3 splitGrid(static_cast<unsigned int>(vec2Tiles), static_cast<unsigned int>(splitK2), 1u);
            if (skip != nullptr) {
                rmsNormLinearColumnVec2SplitKernel<W, T, G, true>
                    <<<splitGrid, dim3(kRmsLinWarpSize, splitWarps), splitShared2, *stream>>>(
                        xPtr, skipPtr, gPtr, wPtr, hPtr, xs, skipS, gs, hs,
                        static_cast<float>(epsilon), reinterpret_cast<float2*>(scratch), splitSumSq, tickets,
                        outPtr, zs, K, N, splitK2);
            } else {
                rmsNormLinearColumnVec2SplitKernel<W, T, G, false>
                    <<<splitGrid, dim3(kRmsLinWarpSize, splitWarps), splitShared2, *stream>>>(
                        xPtr, nullptr, gPtr, wPtr, nullptr, xs, 1, gs, 1,
                        static_cast<float>(epsilon), reinterpret_cast<float2*>(scratch), splitSumSq, tickets,
                        outPtr, zs, K, N, splitK2);
            }
            if (!DebugHelper::streamIsBeingCaptured(stream)) {
                DebugHelper::checkGlobalErrorCode("rmsNormLinearColumnVec2SplitKernel failed");
            }
        }
        NDArray::registerSpecialUse({output, hiddenOut}, {input, gamma, weight, skip});
        return true;
    } else {
        (void)context; (void)input; (void)gamma; (void)weight; (void)output; (void)epsilon; (void)skip; (void)hiddenOut;
        return false;
    }
}

template <typename T, typename G, typename W>
static void rmsNormLinearLauncher(LaunchContext* context, NDArray* input, NDArray* gamma,
                                  NDArray* weight, NDArray* output, double epsilon,
                                  NDArray* skip, NDArray* hiddenOut) {
    using AccT = typename simdOps::AggregateType<typename math::promote_type3<T, G, W>::type>::type;
    const LongType M = input->sizeAt(0), K = input->sizeAt(1), N = weight->sizeAt(1);
    const bool hiddenSafe = (hiddenOut == nullptr) ||
                            (hiddenOut->dataBuffer() != input->dataBuffer() &&
                             (skip == nullptr || hiddenOut->dataBuffer() != skip->dataBuffer()) &&
                             (gamma == nullptr || hiddenOut->dataBuffer() != gamma->dataBuffer()) &&
                             hiddenOut->dataBuffer() != output->dataBuffer());
    if (M == 1 && hiddenSafe &&
        tryLaunchRmsNormLinearVec2Split<T, G, W>(context, input, gamma, weight, output, epsilon, skip, hiddenOut)) {
        return;
    }
    dim3 dims = rmsLaunchDims(context, K);
    const size_t maxShared = rmsSharedMemoryPerBlock(context);
    const size_t baseShared = static_cast<size_t>(K + dims.y / RMS_WARP_SIZE) * sizeof(AccT);
    // Admission, not post-launch recovery: larger rows use the existing
    // normalization + BLAS algorithm without exceeding device shared memory.
    if (M == 1 && K <= 8192 && baseShared <= maxShared && hiddenSafe) {
        NDArray::prepareSpecialUse({output, hiddenOut}, {input, gamma, weight, skip});
        auto* stream = context->getCudaStream();
        const LongType ws0 = weight->strideAt(0);
        const LongType ws1 = weight->strideAt(1);
        const W* weightPtr = static_cast<const W*>(weight->specialBuffer());
        constexpr size_t vec4Align = (sizeof(W) == 2) ? 8 : 16;
        const size_t kSplitShared = static_cast<size_t>(K + 3 * dims.y) * sizeof(AccT);
        const bool useKSplitVec4 = (ws0 != 1) && (ws1 == 1) && (ws0 > 0) &&
                                   (dims.y >= 64) && ((dims.y & 3) == 0) &&
                                   (K >= 32) && (N >= 256) &&
                                   (kSplitShared <= maxShared) &&
                                   ((reinterpret_cast<uintptr_t>(weightPtr) & (vec4Align - 1)) == 0) &&
                                   (((static_cast<size_t>(ws0) * sizeof(W)) & (vec4Align - 1)) == 0);
        const bool useHalfWarpKSplit = useKSplitVec4 &&
                                       (dims.y >= 128) && ((dims.y & 31) == 0) &&
                                       (K >= 64) &&
                                       (N >= static_cast<LongType>(dims.x) * 64);
        const int kSplitMode = useHalfWarpKSplit ? 2 : (useKSplitVec4 ? 1 : 0);
        const size_t halfWarpShared =
            static_cast<size_t>(K + ((dims.y / RMS_WARP_SIZE) > 1 ? ((dims.y / RMS_WARP_SIZE) - 1) * 64 : 0)) * sizeof(AccT);
        const size_t requiredShared =
            (kSplitMode == 2) ? std::max(baseShared, halfWarpShared) : (kSplitMode == 1 ? kSplitShared : baseShared);
        const LongType numWarps = dims.y / RMS_WARP_SIZE;
        const LongType neededBlocks = (ws0 == 1)
                                          ? ((N + numWarps - 1) / numWarps)
                                          : (kSplitMode == 2 ? ((N + 63) / 64) : ((N - 1) / dims.y + 1));
        const unsigned int blocks = static_cast<unsigned int>(std::min<LongType>(dims.x, neededBlocks));
        constexpr bool kWideVec8Types =
            std::is_same<AccT, float>::value && (
#ifdef HAS_FLOAT16
                std::is_same<W, float16>::value ||
#endif
#ifdef HAS_BFLOAT16
                std::is_same<W, bfloat16>::value ||
#endif
                false);
        const bool useWideVec8 =
            kWideVec8Types && useHalfWarpKSplit && ((N & 7) == 0) &&
            (requiredShared <= maxShared) &&
            ((reinterpret_cast<uintptr_t>(weightPtr) & 15u) == 0u) &&
            (((static_cast<size_t>(ws0) * sizeof(W)) & 15u) == 0u);
        if constexpr (kWideVec8Types) {
            if (useWideVec8) {
                const dim3 wideDims = getLaunchDims("mixed_gemv_columns");
                const RmsDeviceLimits& wideLimits = rmsGetDeviceLimits(context->getDeviceID());
                const LongType wideGridCap = std::min<LongType>(
                    std::max<LongType>(static_cast<LongType>(dims.x), static_cast<LongType>(wideDims.x)),
                    static_cast<LongType>(wideLimits.maxGridX));
                const unsigned int wideBlocks = static_cast<unsigned int>(std::min<LongType>(wideGridCap, neededBlocks));
                rmsNormLinearWideVocabVec8Kernel<W, T, G><<<wideBlocks, dims.y, requiredShared, *stream>>>(
                    static_cast<const T*>(input->specialBuffer()),
                    gamma != nullptr ? static_cast<const G*>(gamma->specialBuffer()) : nullptr,
                    weightPtr, static_cast<T*>(output->specialBuffer()),
                    skip != nullptr ? static_cast<const T*>(skip->specialBuffer()) : nullptr,
                    (skip != nullptr && hiddenOut != nullptr) ? static_cast<T*>(hiddenOut->specialBuffer()) : nullptr,
                    K, N, input->strideAt(-1), gamma != nullptr ? gamma->strideAt(0) : 1,
                    output->strideAt(-1),
                    skip != nullptr ? skip->strideAt(-1) : 1,
                    hiddenOut != nullptr ? hiddenOut->strideAt(-1) : 1,
                    ws0, epsilon);
                if (!DebugHelper::streamIsBeingCaptured(stream)) {
                    DebugHelper::checkGlobalErrorCode("rmsNormLinearWideVocabVec8Kernel failed");
                }
                NDArray::registerSpecialUse({output, hiddenOut}, {input, gamma, weight, skip});
                return;
            }
        }
        rmsNormLinearFusedKernel<T, G, W><<<blocks, dims.y, requiredShared, *stream>>>(
            static_cast<const T*>(input->specialBuffer()),
            gamma != nullptr ? static_cast<const G*>(gamma->specialBuffer()) : nullptr,
            weightPtr, static_cast<T*>(output->specialBuffer()),
            skip != nullptr ? static_cast<const T*>(skip->specialBuffer()) : nullptr,
            (skip != nullptr && hiddenOut != nullptr) ? static_cast<T*>(hiddenOut->specialBuffer()) : nullptr,
            K, N, input->strideAt(-1), gamma != nullptr ? gamma->strideAt(0) : 1,
            output->strideAt(-1),
            skip != nullptr ? skip->strideAt(-1) : 1,
            hiddenOut != nullptr ? hiddenOut->strideAt(-1) : 1,
            ws0, ws1, epsilon, kSplitMode);
        if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode("rmsNormLinearFusedKernel failed");
        NDArray::registerSpecialUse({output, hiddenOut}, {input, gamma, weight, skip});
        return;
    }

    // Prefill keeps normalization and GEMM intermediates in AccT, narrowing
    // only at the final output store, just like the fused decode kernel.
    // BLAS requires matching operand dtypes; bound weight conversion to
    // reusable panels rather than materializing a full widened model matrix.
    const auto calcType = DataTypeUtils::fromT<AccT>();
    std::vector<LongType> normalizedShape = {M, K};
    NDArray normalized('c', normalizedShape, calcType, context);
    NDArray::prepareSpecialUse({&normalized, hiddenOut}, {input, gamma, skip});
    launchRmsNorm<T, G, AccT>(context, input, gamma, &normalized, skip, nullptr, hiddenOut, epsilon);
    NDArray::registerSpecialUse({&normalized, hiddenOut}, {input, gamma, skip});
    constexpr LongType directMixedMaxBytes = 256LL * 1024 * 1024;
    const bool directMmulAllowed =
        (weight->dataType() == calcType && output->dataType() == calcType) ||
        (output->dataType() == calcType &&
         weight->lengthOf() * static_cast<LongType>(sizeof(AccT)) <= directMixedMaxBytes);
    if (directMmulAllowed) {
        MmulHelper::mmul(&normalized, weight, output, 1.0, 0.0);
        return;
    }
    constexpr LongType panelBytes = 16LL * 1024 * 1024;
    const LongType columns = std::min(N, std::max<LongType>(1, panelBytes / sizeof(AccT) / (K + M)));
    std::vector<LongType> weightShape = {K, columns}, resultShape = {M, columns};
    NDArray weightPanel('f', weightShape, calcType, context);
    NDArray resultPanel('f', resultShape, calcType, context);
    for (LongType col = 0; col < N; col += columns) {
        const LongType count = std::min(columns, N - col);
        // ResultSet deliberately does not delete views. These wrappers belong
        // to this panel iteration, while their buffers belong to the parents.
        NDArray *source = nullptr, *panel = nullptr, *result = nullptr, *destination = nullptr;
        auto releaseViews = [&]() {
            delete destination;
            delete result;
            delete panel;
            delete source;
        };
        try {
            source = (*weight)({0, K, col, col + count}, true);
            panel = weightPanel({0, K, 0, count}, true);
            result = resultPanel({0, M, 0, count}, true);
            destination = (*output)({0, M, col, col + count}, true);
            panel->assign(source);
            MmulHelper::mmul(&normalized, panel, result, 1.0, 0.0);
            destination->assign(result);
        } catch (...) {
            releaseViews();
            throw;
        }
        releaseViews();
    }
}

void rmsNormLinear(LaunchContext* context, NDArray* input, NDArray* gamma, NDArray* weight,
                   NDArray* output, double epsilon, NDArray* skip, NDArray* hiddenOut) {
    if (output->isEmpty()) return;
    if (input->isEmpty()) THROW_EXCEPTION("rmsNormLinear: nonempty output requires nonempty input");
    const auto gammaType = gamma != nullptr ? gamma->dataType() : input->dataType();
    BUILD_TRIPLE_SELECTOR(input->dataType(), gammaType, weight->dataType(), rmsNormLinearLauncher,
                          (context, input, gamma, weight, output, epsilon, skip, hiddenOut),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);
}
#endif

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
