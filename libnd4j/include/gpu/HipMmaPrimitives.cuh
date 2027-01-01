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

// Wave32 AMD RDNA 2 / RDNA 3 / RDNA 3.5 / RDNA 4 matrix & narrow-type primitives.
//
// Provides:
//   - Register-only E2M1 (FP4) -> FP16/BF16 and E4M3 (FP8) -> FP16 decoders using
//     __builtin_amdgcn_perm (zero shared-memory LUT traffic).
//   - Unified wave32 16x16x16 WMMA primitives across all three RDNA generations:
//       * RDNA 4 (gfx120x): native __builtin_amdgcn_wmma_f32_16x16x16_{fp8_fp8,f16,bf16}_w32_gfx12
//       * RDNA 3 / 3.5 (gfx11xx): native __builtin_amdgcn_wmma_f32_16x16x16_{f16,bf16}_w32 & iu8
//       * RDNA 2 (gfx103x): drop-in wave32 emulation via __builtin_amdgcn_fdot2 / sdot4 / udot4
//   - Wave32 movmatrix_m8n8_trans_b16 transpose helper.
//   - Host arch classification helpers (isGfx103x / isGfx11xx / isGfx120x).
//
// Primitives adapted from yassinsolim/caldera (MIT License, hip_mma.cuh & runtime.hpp).

#ifndef SD_GPU_HIP_MMA_PRIMITIVES_CUH
#define SD_GPU_HIP_MMA_PRIMITIVES_CUH

#include <cstdint>
#include <cstring>
#include <string_view>

namespace sd {
namespace gpu {

// ---- Host-usable AMD RDNA architecture classifiers ---------------------------

inline bool isGfx103xArch(std::string_view arch) {
    const std::string_view id = arch.substr(0, arch.find(':'));
    return id == "gfx1030" || id == "gfx1031" || id == "gfx1032" ||
           id == "gfx1033" || id == "gfx1034" || id == "gfx1035" ||
           id == "gfx1036";
}

inline bool isGfx11xxArch(std::string_view arch) {
    const std::string_view id = arch.substr(0, arch.find(':'));
    return id.size() >= 5 && id.substr(0, 5) == "gfx11";
}

inline bool isGfx120xArch(std::string_view arch) {
    const std::string_view id = arch.substr(0, arch.find(':'));
    return id == "gfx1200" || id == "gfx1201";
}

#if defined(__HIPCC__)

#include <gpu/HipRuntimeCompat.h>

using wmma_v2i32  = int __attribute__((ext_vector_type(2)));
using wmma_v4i32  = int __attribute__((ext_vector_type(4)));
using wmma_v8i32  = int __attribute__((ext_vector_type(8)));
using wmma_v8f32  = float __attribute__((ext_vector_type(8)));
using wmma_v2f16  = _Float16 __attribute__((ext_vector_type(2)));
using wmma_v8f16  = _Float16 __attribute__((ext_vector_type(8)));
using wmma_v16f16 = _Float16 __attribute__((ext_vector_type(16)));
using wmma_v8bf16 = short __attribute__((ext_vector_type(8)));
using wmma_v16bf16 = short __attribute__((ext_vector_type(16)));

// ---- Register-only E2M1 (FP4) & E4M3 (FP8) decoders via v_perm --------------

__device__ __forceinline__ uint16_t e2m1NibbleToF16Bits(uint32_t nib) {
    constexpr uint16_t kLut[8] = {
        0x0000u, 0x3800u, 0x3C00u, 0x3E00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u};
    return static_cast<uint16_t>(kLut[nib & 7u] | ((nib & 8u) << 12));
}

__device__ __forceinline__ uint16_t e2m1NibbleToBf16Bits(uint32_t nib) {
    constexpr uint16_t kLut[8] = {
        0x0000u, 0x3F00u, 0x3F80u, 0x3FC0u, 0x4000u, 0x4040u, 0x4080u, 0x40C0u};
    return static_cast<uint16_t>(kLut[nib & 7u] | ((nib & 8u) << 12));
}

/**
 * Decodes two packed E2M1 nibbles (one byte) into packed FP16x2 bits in a single
 * v_perm ALU instruction (zero LDS / constant-memory lookup).
 */
__device__ __forceinline__ uint32_t e2m1x2ByteToF16x2Bits(uint32_t byte) {
    // Low bytes (0, 2) select 0x0C (constant 0x00); high bytes (1, 3) index the 8-byte magnitude LUT.
    const uint32_t sel = 0x000C000Cu | ((byte & 7u) << 8) | (((byte >> 4) & 7u) << 24);
    const uint32_t mag = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, sel);
    const uint32_t sgn = ((byte & 0x08u) << 12) | ((byte & 0x80u) << 24);
    return mag | sgn;
}

/**
 * Decodes two packed E2M1 nibbles (one byte) into packed BF16x2 bits in two
 * v_perm ALU instructions (zero LDS / constant-memory lookup).
 */
__device__ __forceinline__ uint32_t e2m1x2ByteToBf16x2Bits(uint32_t byte) {
    const uint32_t hiSel = 0x000C000Cu | ((byte & 7u) << 8) | (((byte >> 4) & 7u) << 24);
    const uint32_t mag = __builtin_amdgcn_perm(0x40404040u, 0x3F3F3F00u, hiSel);
    const uint32_t loSel = 0x0C000C00u | (byte & 7u) | (((byte >> 4) & 7u) << 16);
    const uint32_t mant = __builtin_amdgcn_perm(0xC0804000u, 0xC0800000u, loSel);
    const uint32_t sgn = ((byte & 0x08u) << 12) | ((byte & 0x80u) << 24);
    return mag | mant | sgn;
}

/**
 * Converts 16 packed signed INT8 weights (4 x uint32_t) into 8 packed BF16x2 words with
 * 0-ULP exact parity to float(int8_t), using the IEEE-754 magic-number trick (adapted from
 * mavizao/napkin converter_peso_denso_magico).
 *
 * Each byte x -> u = x ^ 0x80 (= x + 128) is placed into 0x4B0000uu (2^23 + u, exact in F32),
 * then subtracting 8388736.0f (2^23 + 128) yields exact F32(x) including +0.0f for x == 0.
 * On RDNA 3/3.5, the F32 subtraction pairs cleanly into VOPD dual-issue slots instead of
 * bottlenecking on v_cvt_f32_i32.
 */
__device__ __forceinline__ void int8x16ToBf16x8Magic(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t (&outBf16x2)[8]) {
    constexpr uint32_t kMagicExp = 0x4B000000u;
    constexpr float kMagicBias = 8388736.0f;
    const uint32_t words[4] = {w0, w1, w2, w3};
    #pragma unroll
    for (int e = 0; e < 16; e += 2) {
        const uint32_t shifted = words[e >> 2] ^ 0x80808080u;
        const uint32_t sel0 = 0x070C0C00u | static_cast<uint32_t>(e & 3);
        const uint32_t sel1 = 0x070C0C00u | static_cast<uint32_t>((e + 1) & 3);
        const float f0 = __builtin_bit_cast(float, __builtin_amdgcn_perm(kMagicExp, shifted, sel0)) - kMagicBias;
        const float f1 = __builtin_bit_cast(float, __builtin_amdgcn_perm(kMagicExp, shifted, sel1)) - kMagicBias;
        outBf16x2[e >> 1] = __builtin_amdgcn_perm(
            __builtin_bit_cast(uint32_t, f1), __builtin_bit_cast(uint32_t, f0), 0x07060302u);
    }
}

/**
 * Converts an MXFP4 E8M0 shared exponent byte into the pre-biased F32 scale (2^(e8m0 - 127 + 14))
 * expected by mxfp4x8ToBf16x4 (compensating for the 2^-14 denormal FP16 nibble placement).
 */
__device__ __forceinline__ float e8m0ToMxfp4Scale(uint8_t e8m0) {
    return __builtin_bit_cast(float, (static_cast<uint32_t>(e8m0) + 14u) << 23);
}

/**
 * Decodes 8 packed MXFP4 E2M1 nibbles (one uint32_t) with their shared E8M0 scale into 4 packed
 * BF16x2 words with 0-ULP exactness (adapted from mavizao/napkin converter_mxfp4_palavra_bf16).
 *
 * Uses an opaque register mask so LLVM emits v_bfi_b32 instead of separate AND+OR, packs FP16
 * pairs via 4 v_perm_b32 ops, promotes via F32 multiply by the power-of-2 E8M0 scale (leaving
 * the low 16 mantissa bits exact zero), and extracts the BF16 high halves via v_perm_b32.
 */
__device__ __forceinline__ void mxfp4x8ToBf16x4(
    uint32_t packed8, float biasedScale, uint32_t (&outBf16x2)[4]) {
    uint32_t magMask = 0x0E0E0E0Eu;
#if defined(__HIP_DEVICE_COMPILE__)
    asm("" : "+v"(magMask));
#endif
    const uint32_t signs = packed8 & 0x88888888u;
    const uint32_t evens = ((packed8 << 1) & magMask) | ((signs << 4) & ~magMask);
    const uint32_t odds  = ((packed8 >> 3) & magMask) | (signs & ~magMask);
    constexpr uint32_t kSels[4] = {0x040C000Cu, 0x050C010Cu, 0x060C020Cu, 0x070C030Cu};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t f16Pair = __builtin_amdgcn_perm(odds, evens, kSels[i]);
        const wmma_v2f16 h2 = __builtin_bit_cast(wmma_v2f16, f16Pair);
        const float f0 = static_cast<float>(h2[0]) * biasedScale;
        const float f1 = static_cast<float>(h2[1]) * biasedScale;
        outBf16x2[i] = __builtin_amdgcn_perm(
            __builtin_bit_cast(uint32_t, f1), __builtin_bit_cast(uint32_t, f0), 0x07060302u);
    }
}

/**
 * Cross-lane register exchange via LDS datapath (ds_swizzle_b32), avoiding VALU shuffle pressure.
 */
template <uint32_t Pattern>
__device__ __forceinline__ uint32_t dsSwizzleB32(uint32_t val) {
    return static_cast<uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(val), Pattern));
}

// ---- RDNA 2 (gfx103x) wave32 WMMA emulation via fdot2 / sdot4 / udot4 -------
#if defined(SD_HIP_GFX103)

namespace rdna2_emu {

__device__ __forceinline__ wmma_v8f32 wmma_f32_16x16x16_f16_w32(
    wmma_v16f16 a, wmma_v16f16 b, wmma_v8f32 c) {
    const int lane = static_cast<int>(__lane_id());
    const int half = lane >> 4;
    wmma_v2f16 av[8];
    wmma_v2f16 bv[8];
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        av[p] = {a[2 * p], a[2 * p + 1]};
        bv[p] = {b[2 * p], b[2 * p + 1]};
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int src = 2 * i + half;
        float acc = c[i];
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            uint32_t aBits = 0;
            __builtin_memcpy(&aBits, &av[p], 4);
            const uint32_t apBits = static_cast<uint32_t>(__shfl(static_cast<int>(aBits), src, 32));
            wmma_v2f16 ap;
            __builtin_memcpy(&ap, &apBits, 4);
            acc = __builtin_amdgcn_fdot2(ap, bv[p], acc, false);
        }
        c[i] = acc;
    }
    return c;
}

__device__ __forceinline__ wmma_v8f32 wmma_f32_16x16x16_bf16_w32(
    wmma_v16bf16 a, wmma_v16bf16 b, wmma_v8f32 c) {
    const int lane = static_cast<int>(__lane_id());
    const int half = lane >> 4;
    float af[16];
    float bf[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        uint32_t ab = static_cast<uint32_t>(static_cast<uint16_t>(a[k])) << 16;
        uint32_t bb = static_cast<uint32_t>(static_cast<uint16_t>(b[k])) << 16;
        __builtin_memcpy(&af[k], &ab, 4);
        __builtin_memcpy(&bf[k], &bb, 4);
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int src = 2 * i + half;
        float acc = c[i];
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            acc = fmaf(__shfl(af[k], src, 32), bf[k], acc);
        }
        c[i] = acc;
    }
    return c;
}

__device__ __forceinline__ wmma_v8i32 wmma_i32_16x16x16_iu8_w32(
    bool signA, wmma_v4i32 a, bool signB, wmma_v4i32 b, wmma_v8i32 c) {
    const int lane = static_cast<int>(__lane_id());
    const int half = lane >> 4;
    if (signA && signB) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int src = 2 * i + half;
            int acc = c[i];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int ap = __shfl(a[p], src, 32);
                acc = __builtin_amdgcn_sdot4(ap, b[p], acc, false);
            }
            c[i] = acc;
        }
    } else if (!signA && !signB) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int src = 2 * i + half;
            unsigned acc = static_cast<unsigned>(c[i]);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const unsigned ap = static_cast<unsigned>(__shfl(a[p], src, 32));
                acc = __builtin_amdgcn_udot4(ap, static_cast<unsigned>(b[p]), acc, false);
            }
            c[i] = static_cast<int>(acc);
        }
    } else if (!signA && signB) {
        int bSum = 0;
        #pragma unroll
        for (int p = 0; p < 4; ++p) bSum = __builtin_amdgcn_sdot4(0x01010101, b[p], bSum, false);
        bSum <<= 7;
        int ax[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) ax[p] = static_cast<int>(static_cast<unsigned>(a[p]) ^ 0x80808080u);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int src = 2 * i + half;
            int acc = c[i] + bSum;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int ap = __shfl(ax[p], src, 32);
                acc = __builtin_amdgcn_sdot4(ap, b[p], acc, false);
            }
            c[i] = acc;
        }
    } else {
        int aSum = 0;
        int bx[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            aSum = __builtin_amdgcn_sdot4(0x01010101, a[p], aSum, false);
            bx[p] = static_cast<int>(static_cast<unsigned>(b[p]) ^ 0x80808080u);
        }
        aSum <<= 7;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int src = 2 * i + half;
            int acc = c[i] + __shfl(aSum, src, 32);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int ap = __shfl(a[p], src, 32);
                acc = __builtin_amdgcn_sdot4(ap, bx[p], acc, false);
            }
            c[i] = acc;
        }
    }
    return c;
}

}  // namespace rdna2_emu

#endif  // SD_HIP_GFX103

// ---- Unified RDNA 2/3/3.5/4 WMMA entry points -------------------------------

#if defined(SD_HIP_GFX12)
__device__ __forceinline__ wmma_v8f32 wmmaF32_16x16x16_fp8(wmma_v2i32 a, wmma_v2i32 b, wmma_v8f32 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
}
__device__ __forceinline__ wmma_v8f32 wmmaF32_16x16x16_f16(wmma_v8f16 a, wmma_v8f16 b, wmma_v8f32 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}
__device__ __forceinline__ wmma_v8f32 wmmaF32_16x16x16_bf16(wmma_v8bf16 a, wmma_v8bf16 b, wmma_v8f32 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}
#elif defined(SD_HIP_GFX11)
__device__ __forceinline__ wmma_v8f32 wmmaF32_16x16x16_f16(wmma_v16f16 a, wmma_v16f16 b, wmma_v8f32 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
__device__ __forceinline__ wmma_v8f32 wmmaF32_16x16x16_bf16(wmma_v16bf16 a, wmma_v16bf16 b, wmma_v8f32 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}
template <bool SignA, bool SignB>
__device__ __forceinline__ wmma_v8i32 wmmaI32_16x16x16_iu8(
    wmma_v4i32 a, wmma_v4i32 b, wmma_v8i32 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(SignA, a, SignB, b, c, false);
}
__device__ __forceinline__ wmma_v8i32 wmmaI32_16x16x16_iu8(
    bool signA, wmma_v4i32 a, bool signB, wmma_v4i32 b, wmma_v8i32 c) {
    if (signA) {
        return signB ? wmmaI32_16x16x16_iu8<true, true>(a, b, c)
                     : wmmaI32_16x16x16_iu8<true, false>(a, b, c);
    }
    return signB ? wmmaI32_16x16x16_iu8<false, true>(a, b, c)
                 : wmmaI32_16x16x16_iu8<false, false>(a, b, c);
}
#elif defined(SD_HIP_GFX103)
__device__ __forceinline__ wmma_v8f32 wmmaF32_16x16x16_f16(wmma_v16f16 a, wmma_v16f16 b, wmma_v8f32 c) {
    return rdna2_emu::wmma_f32_16x16x16_f16_w32(a, b, c);
}
__device__ __forceinline__ wmma_v8f32 wmmaF32_16x16x16_bf16(wmma_v16bf16 a, wmma_v16bf16 b, wmma_v8f32 c) {
    return rdna2_emu::wmma_f32_16x16x16_bf16_w32(a, b, c);
}
template <bool SignA, bool SignB>
__device__ __forceinline__ wmma_v8i32 wmmaI32_16x16x16_iu8(
    wmma_v4i32 a, wmma_v4i32 b, wmma_v8i32 c) {
    return rdna2_emu::wmma_i32_16x16x16_iu8_w32(SignA, a, SignB, b, c);
}
__device__ __forceinline__ wmma_v8i32 wmmaI32_16x16x16_iu8(
    bool signA, wmma_v4i32 a, bool signB, wmma_v4i32 b, wmma_v8i32 c) {
    return rdna2_emu::wmma_i32_16x16x16_iu8_w32(signA, a, signB, b, c);
}
#else
// Host-pass stubs for hipcc two-pass compilation (host pass does not define __gfx103x__/__gfx11xx__/__gfx12xx__).
__device__ __forceinline__ wmma_v8f32 wmmaF32_16x16x16_fp8(wmma_v2i32, wmma_v2i32, wmma_v8f32 c) { return c; }
__device__ __forceinline__ wmma_v8f32 wmmaF32_16x16x16_f16(wmma_v8f16, wmma_v8f16, wmma_v8f32 c) { return c; }
__device__ __forceinline__ wmma_v8f32 wmmaF32_16x16x16_bf16(wmma_v8bf16, wmma_v8bf16, wmma_v8f32 c) { return c; }
__device__ __forceinline__ wmma_v8f32 wmmaF32_16x16x16_f16(wmma_v16f16, wmma_v16f16, wmma_v8f32 c) { return c; }
__device__ __forceinline__ wmma_v8f32 wmmaF32_16x16x16_bf16(wmma_v16bf16, wmma_v16bf16, wmma_v8f32 c) { return c; }
template <bool SignA, bool SignB>
__device__ __forceinline__ wmma_v8i32 wmmaI32_16x16x16_iu8(wmma_v4i32, wmma_v4i32, wmma_v8i32 c) { return c; }
__device__ __forceinline__ wmma_v8i32 wmmaI32_16x16x16_iu8(bool, wmma_v4i32, bool, wmma_v4i32, wmma_v8i32 c) { return c; }
#endif

// ---- Wave32 movmatrix.sync.aligned.m8n8.trans.b16 equivalent ----------------
__device__ __forceinline__ uint32_t movmatrixM8n8TransB16(uint32_t pair) {
    const int lane = static_cast<int>(__lane_id());
    const int r = lane >> 2;
    const int c0 = (lane & 3) << 1;
    const int c1 = c0 | 1;
    const uint32_t v0 = static_cast<uint32_t>(__shfl(static_cast<int>(pair), (c0 << 2) | (r >> 1), 32));
    const uint32_t v1 = static_cast<uint32_t>(__shfl(static_cast<int>(pair), (c1 << 2) | (r >> 1), 32));
    const uint32_t lo = (r & 1) ? (v0 >> 16) : (v0 & 0xFFFFu);
    const uint32_t hi = (r & 1) ? (v1 >> 16) : (v1 & 0xFFFFu);
    return lo | (hi << 16);
}

#endif  // __HIPCC__

}  // namespace gpu
}  // namespace sd

#endif  // SD_GPU_HIP_MMA_PRIMITIVES_CUH
