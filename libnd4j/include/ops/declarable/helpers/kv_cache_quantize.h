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

#ifndef LIBND4J_KV_CACHE_QUANTIZE_H
#define LIBND4J_KV_CACHE_QUANTIZE_H

#include <array/NDArray.h>
#include <execution/LaunchContext.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/per_token_quant.h>
#include <system/common.h>
#if defined(__CUDACC__)
#include <cuda_fp16.h>
#endif

namespace sd {
namespace ops {
namespace helpers {

// Quantization format enum
enum class KVQuantFormat : int {
    INT8 = 0,
    FP8_E4M3 = 1,
    FP8_E5M2 = 2,
    INT4 = 3,
    NVFP4 = 4,
    MXFP8 = 5
};

// What kvResolveFp8Format returns for the formats that are not FP8: the symmetric INT8 codes, INT4's packed
// nibbles, and NVFP4's block-16 E2M1 nibbles + UE4M3 block scales. An FP8 format resolves to its non-negative
// per_token_quant.h FP8_QUANT_FORMAT_* id, so a resolved value is one of KV_RESOLVED_INT8, KV_RESOLVED_INT4,
// KV_RESOLVED_NVFP4, KV_RESOLVED_MXFP8 (dequantize-only OCP MXFP8 / Basalt PR #5574) or an FP8 id (>= 0).
static constexpr int KV_RESOLVED_INT8 = -1;
static constexpr int KV_RESOLVED_INT4 = -2;
static constexpr int KV_RESOLVED_NVFP4 = -3;
static constexpr int KV_RESOLVED_MXFP8 = -4;
static constexpr LongType KV_NVFP4_BLOCK_SIZE = 16;
static constexpr float KV_NVFP4_MAX = 6.0f;
static constexpr float KV_NVFP4_ROW_MAX = 6.0f * 448.0f;
static constexpr LongType KV_MXFP8_BLOCK_SIZE = 32;
static constexpr LongType KV_MXFP8_BLOCK_BYTES = 33;

// The resolved code format (KV_RESOLVED_INT8, KV_RESOLVED_INT4, KV_RESOLVED_NVFP4 or the per_token_quant.h
// FP8_QUANT_FORMAT_* id) that a KV quantFormat stores. An unknown quantFormat throws here instead of being
// read as INT8.
inline int kvResolveFp8Format(int quantFormat, const char* caller) {
    switch (static_cast<KVQuantFormat>(quantFormat)) {
        case KVQuantFormat::INT8:
            return KV_RESOLVED_INT8;
        case KVQuantFormat::FP8_E4M3:
            return FP8_QUANT_FORMAT_E4M3;
        case KVQuantFormat::FP8_E5M2:
            return FP8_QUANT_FORMAT_E5M2;
        case KVQuantFormat::INT4:
            return KV_RESOLVED_INT4;
        case KVQuantFormat::NVFP4:
            return KV_RESOLVED_NVFP4;
        default:
            break;
    }
    THROW_EXCEPTION_FORMATTED(
        "%s: the quantised KV readers decode KV quantization format INT8 (0), FP8_E4M3 (1), FP8_E5M2 (2), INT4 (3) or "
        "NVFP4 (4), got %i",
        caller, quantFormat);
    return KV_RESOLVED_INT8;
}

// Resolved format for kv_cache_dequantize, which also supports OCP MXFP8 (5: 33 B = 1 UE8M0 + 32 signed E4M3FN,
// matching Basalt PR #5574 GGML_TYPE_MXFP8 = 43 for external Engram tables).
inline int kvResolveDequantFormat(int quantFormat, const char* caller) {
    if (static_cast<KVQuantFormat>(quantFormat) == KVQuantFormat::MXFP8) {
        return KV_RESOLVED_MXFP8;
    }
    return kvResolveFp8Format(quantFormat, caller);
}

// INT8 folds a row's FLOAT32 scale into the dot product (K) and the softmax weight (V). FP8, INT4 and NVFP4 decode
// every element against its scale(s) and run the float attention math on those values.
SD_HOST_DEVICE SD_INLINE bool kvFoldsRowScale(const int resolvedFormat) {
    return resolvedFormat == KV_RESOLVED_INT8;
}

// Packed E2M1 nibble bytes and UE4M3 block-scale bytes for an NVFP4 row of rowLen elements.
SD_HOST_DEVICE SD_INLINE LongType kvNvfp4PackedBytes(const LongType rowLen) {
    return (rowLen + 1) / 2;
}

SD_HOST_DEVICE SD_INLINE LongType kvNvfp4NumBlocks(const LongType rowLen) {
    return (rowLen + KV_NVFP4_BLOCK_SIZE - 1) / KV_NVFP4_BLOCK_SIZE;
}

SD_HOST_DEVICE SD_INLINE LongType kvMxfp8NumBlocks(const LongType rowLen) {
    return (rowLen + KV_MXFP8_BLOCK_SIZE - 1) / KV_MXFP8_BLOCK_SIZE;
}

// The code bytes of one quantised row of rowLen elements: one byte per element for INT8 and both FP8 formats,
// ceil(rowLen / 2) packed bytes for INT4, ceil(rowLen / 2) + ceil(rowLen / 16) bytes for NVFP4 (packed E2M1
// nibbles followed immediately by one UE4M3 scale byte per 16-element block), and ceil(rowLen / 32) * 33 bytes
// for MXFP8 (each 32-element block stores 1 UE8M0 scale byte followed by 32 signed E4M3FN element bytes).
SD_HOST_DEVICE SD_INLINE LongType kvRowCodeBytes(const int resolvedFormat, const LongType rowLen) {
    if (resolvedFormat == KV_RESOLVED_INT4) return (rowLen + 1) / 2;
    if (resolvedFormat == KV_RESOLVED_NVFP4) return kvNvfp4PackedBytes(rowLen) + kvNvfp4NumBlocks(rowLen);
    if (resolvedFormat == KV_RESOLVED_MXFP8) return kvMxfp8NumBlocks(rowLen) * KV_MXFP8_BLOCK_BYTES;
    return rowLen;
}

// OCP MXFP8 UE8M0 shared exponent scale: e == 0xFF -> NaN, e == 0 -> 2^-127, 1..254 -> 2^(e - 127).
SD_HOST_DEVICE SD_INLINE float kvDecodeUe8m0Scale(const uint8_t e) {
    const uint32_t bits = (e == 0xFFu)
        ? 0x7FC00000u
        : ((e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23));
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(float));
    return out;
}

// Decode a signed FP8 E4M3FN byte (OCP MXFP8 element) bit-identically across CPU and CUDA (hardware
// cvt.rn.f16x2.e4m3x2 on sm_89+, exact IEEE-754 bit decode elsewhere).
SD_HOST_DEVICE SD_INLINE float kvDecodeSignedE4m3fn(const uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const uint16_t pair = static_cast<uint16_t>(b);
    uint32_t h2Bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2Bits) : "h"(pair));
    const __half2 h2 = *reinterpret_cast<const __half2*>(&h2Bits);
    return __half22float2(h2).x;
#else
    const uint32_t sign = (b & 0x80u) ? 0x80000000u : 0u;
    const uint32_t exp = (b >> 3) & 0x0Fu;
    const uint32_t mant = b & 0x07u;
    if (exp == 15u && mant == 7u) {
        const uint32_t nanBits = 0x7FC00000u;
        float nanVal = 0.0f;
        memcpy(&nanVal, &nanBits, sizeof(float));
        return nanVal;
    }
    if (exp == 0u) {
        if (mant == 0u) {
            float z = 0.0f;
            memcpy(&z, &sign, sizeof(float));
            return z;
        }
        const float mag = static_cast<float>(mant) * (1.0f / 512.0f);
        return (sign != 0u) ? -mag : mag;
    }
    const uint32_t fBits = sign | ((exp + 120u) << 23) | (mant << 20);
    float out = 0.0f;
    memcpy(&out, &fBits, sizeof(float));
    return out;
#endif
}

// NVFP4 global row scale: 1.0f for all normal rows (absMax <= 2688.0f = 6 * 448), else absMax / 2688.0f so extreme
// outlier rows never overflow UE4M3 * E2M1 while normal rows keep exact unit global scale.
SD_HOST_DEVICE SD_INLINE float kvNvfp4RowScaleFromAbsMax(const float absMax) {
    if (sd::math::sd_isnan<float>(absMax)) return absMax;
    return absMax > KV_NVFP4_ROW_MAX ? reproducible::divide<float>(absMax, KV_NVFP4_ROW_MAX) : 1.0f;
}

// Encode a non-negative 16-element block absmax (already divided by rowScale) into an unsigned E4M3 scale byte.
SD_HOST_DEVICE SD_INLINE uint8_t kvNvfp4EncodeBlockScale(const float blockAbsMax) {
    if (sd::math::sd_isnan<float>(blockAbsMax)) return 0x7Fu;
    if (blockAbsMax <= 0.0f) return 0x38u;  // 1.0 in E4M3 for all-zero blocks
    const float rawScale = reproducible::divide<float>(blockAbsMax, KV_NVFP4_MAX);
    uint8_t byte = static_cast<uint8_t>(sd::math::sd_saturate<float, float8_e4m3>(rawScale).data.x) & 0x7Fu;
    if (byte == 0x00u) byte = 0x01u;  // smallest positive E4M3 subnormal (2^-9) avoids division by zero
    return byte;
}

SD_HOST_DEVICE SD_INLINE float kvNvfp4DecodeBlockScale(const uint8_t scaleByte) {
    return static_cast<float>(float8_e4m3(quarter_e4m3{scaleByte}));
}

// Round-to-nearest-even saturating float -> E2M1 4-bit code (matches PTX cvt.rn.satfinite.e2m1x2.f32 bit-for-bit).
SD_HOST_DEVICE SD_INLINE uint8_t kvQuantizeE2m1Nibble(const float value) {
    if (sd::math::sd_isnan<float>(value)) return 0x0u;
    const uint8_t sign = (value < 0.0f) ? 0x8u : 0x0u;
    const float ax = value < 0.0f ? -value : value;
    uint8_t mag;
    if (ax <= 0.25f) {
        mag = 0x0u;
    } else if (ax < 0.75f) {
        mag = 0x1u;
    } else if (ax <= 1.25f) {
        mag = 0x2u;
    } else if (ax < 1.75f) {
        mag = 0x3u;
    } else if (ax <= 2.5f) {
        mag = 0x4u;
    } else if (ax < 3.5f) {
        mag = 0x5u;
    } else if (ax <= 5.0f) {
        mag = 0x6u;
    } else {
        mag = 0x7u;
    }
    return static_cast<uint8_t>(sign | mag);
}

SD_HOST_DEVICE SD_INLINE uint8_t kvPackNvfp4(const uint8_t evenNibble, const uint8_t oddNibble) {
    return static_cast<uint8_t>((evenNibble & 0x0Fu) | ((oddNibble & 0x0Fu) << 4));
}

SD_HOST_DEVICE SD_INLINE float kvDecodeE2m1Nibble(const uint8_t nibble) {
    static constexpr float kE2m1Lut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kE2m1Lut[nibble & 0x0Fu];
}

// Decode a packed NVFP4 byte (2 E2M1 nibbles) multiplied by its E4M3 block scale (Basalt PR #3693).
// Every E2M1 value * non-NaN E4M3 scale is exact in FP16 with zero rounding.
// - Blackwell (sm_100+ arch-specific): hardware cvt.rn.f16x2.e2m1x2 + cvt.rn.f16x2.e4m3x2 + mul.rn.f16x2
// - Ada / plain sm_121 (sm_89+): hardware cvt.rn.f16x2.e4m3x2 (exact e2m1/64 transform) * 64 * scale
// - CPU / pre-sm_89: exact LUT * E4M3 scale (bit-identical across all 65,536 (byte, scale) pairs)
SD_HOST_DEVICE SD_INLINE void kvDecodeNvfp4Pair(const uint8_t packed, const uint8_t scaleByte,
                                                float& outEven, float& outOdd) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
    uint32_t e2m1H2;
    const uint16_t packedU16 = static_cast<uint16_t>(packed);
    asm("{ .reg .b8 __lo, __hi; mov.b16 {__lo, __hi}, %1; cvt.rn.f16x2.e2m1x2 %0, __lo; }"
        : "=r"(e2m1H2)
        : "h"(packedU16));
    uint32_t scaleH2;
    const uint16_t scalePair = static_cast<uint16_t>(scaleByte) | (static_cast<uint16_t>(scaleByte) << 8);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(scaleH2) : "h"(scalePair));
    uint32_t prodH2;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(prodH2) : "r"(e2m1H2), "r"(scaleH2));
    const __half2 h2 = *reinterpret_cast<const __half2*>(&prodH2);
    const float2 f2 = __half22float2(h2);
    outEven = f2.x;
    outOdd = f2.y;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const uint8_t loN = packed & 0x0Fu;
    const uint8_t hiN = (packed >> 4) & 0x0Fu;
    const uint8_t loE4m3 = static_cast<uint8_t>(((loN & 0x8u) << 4) | ((loN & 0x7u) << 2));
    const uint8_t hiE4m3 = static_cast<uint8_t>(((hiN & 0x8u) << 4) | ((hiN & 0x7u) << 2));
    const uint16_t e4m3Pair = static_cast<uint16_t>(loE4m3) | (static_cast<uint16_t>(hiE4m3) << 8);
    uint32_t e2m1Div64H2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(e2m1Div64H2) : "h"(e4m3Pair));
    const __half2 c64 = __float2half2_rn(64.0f);
    uint32_t e2m1H2;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(e2m1H2) : "r"(e2m1Div64H2), "r"(*reinterpret_cast<const uint32_t*>(&c64)));
    uint32_t scaleH2;
    const uint16_t scalePair = static_cast<uint16_t>(scaleByte) | (static_cast<uint16_t>(scaleByte) << 8);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(scaleH2) : "h"(scalePair));
    uint32_t prodH2;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(prodH2) : "r"(e2m1H2), "r"(scaleH2));
    const __half2 h2 = *reinterpret_cast<const __half2*>(&prodH2);
    const float2 f2 = __half22float2(h2);
    outEven = f2.x;
    outOdd = f2.y;
#else
    const float blockScale = kvNvfp4DecodeBlockScale(scaleByte);
    outEven = kvDecodeE2m1Nibble(packed & 0x0Fu) * blockScale;
    outOdd = kvDecodeE2m1Nibble((packed >> 4) & 0x0Fu) * blockScale;
#endif
}

template <typename AccT, typename ByteT>
SD_HOST_DEVICE SD_INLINE AccT kvDequantizeNvfp4Element(const ByteT* row, const LongType byteStride,
                                                       const LongType rowLen, const LongType element,
                                                       const float rowScale) {
    const LongType packedBytes = kvNvfp4PackedBytes(rowLen);
    const uint8_t packed = static_cast<uint8_t>(row[(element >> 1) * byteStride]);
    const uint8_t scaleByte = static_cast<uint8_t>(row[(packedBytes + (element >> 4)) * byteStride]);
    float evenVal = 0.0f;
    float oddVal = 0.0f;
    kvDecodeNvfp4Pair(packed, scaleByte, evenVal, oddVal);
    const float decoded = ((element & 1) != 0) ? oddVal : evenVal;
    return rowScale == 1.0f ? static_cast<AccT>(decoded)
                            : reproducible::multiply<AccT>(static_cast<AccT>(decoded), static_cast<AccT>(rowScale));
}

// The width of one quantised row: its code bytes, plus the 4 bytes of its FLOAT32 scale when the scale is row-inline.
// This is the ONE definition of the last dimension of a quantised KV tensor (kv_cache_quantize's output, the
// dot_product_attention_v2 caches, every reader and writer); a row of an INT4 cache is half as wide as one of an INT8
// cache.
SD_HOST_DEVICE SD_INLINE LongType kvQuantizedRowWidth(const int resolvedFormat, const LongType rowLen,
                                                      const bool inlineScale) {
    return kvRowCodeBytes(resolvedFormat, rowLen) + (inlineScale ? 4 : 0);
}

// kvCacheQuantize/kvCacheDequantize quantize rows that run along the LAST dimension. Every operand
// is addressed through its own shape and strides (any order, any view): row r is TAD r along the
// last dimension, TADs being enumerated in C order over the leading dimensions, and its FLOAT32
// scale is the C-order element r of the scales array. A row of rowLen elements is stored in
// codeBytes = kvRowCodeBytes(...) bytes:
//   INT8/FP8: codeBytes = rowLen, one code byte per element.
//   INT4:     codeBytes = ceil(rowLen / 2), the ONE compact layout of every INT4 cache: element pair (2j, 2j + 1) of a
//             row packs into byte j of the same row (low nibble = even element, high nibble = odd element, each
//             holding its code + 8); an odd rowLen leaves the last byte's high nibble holding code 0 (stored as 8).
//             There is no padding or zero tail, so an INT4 row takes half the bytes of an INT8 row, and every row
//             starts at its own logical row: any slice of the tensor along the leading dimensions is itself a valid
//             INT4 tensor.
//   SEPARATE SCALES (scales != nullptr): quantized is [leading..., codeBytes].
//   ROW-INLINE (scales == nullptr): quantized is [leading..., codeBytes + 4] with a unit last-dimension stride;
//             the 4 bytes [codeBytes, codeBytes + 4) of each row hold its scale, right after the code bytes (an
//             INT4 row's scale is at byte ceil(rowLen / 2)). One code definition serves both scale layouts.
// An INT4 quantised row does not determine its rowLen (ceil(rowLen / 2) is shared by 2k - 1 and 2k), so
// kvCacheDequantize reads rowLen off its output [..., rowLen] and the caller states it.
SD_LIB_HIDDEN void kvCacheQuantize(
    NDArray* input,       // float KV data [..., rowLen]
    NDArray* quantized,   // output quantized data [..., codeBytes] or [..., codeBytes + 4] row-inline
    NDArray* scales,      // output FLOAT32 per-row scales, numRows elements; nullptr = row-inline
    int quantFormat,      // KVQuantFormat
    LaunchContext* context = nullptr);

SD_LIB_HIDDEN void kvCacheDequantize(
    NDArray* quantized,   // quantized data [..., codeBytes] or [..., codeBytes + 4] row-inline
    NDArray* scales,      // FLOAT32 per-row scales, numRows elements; nullptr = row-inline
    NDArray* output,      // float output [..., rowLen]
    int quantFormat,
    LaunchContext* context = nullptr);

// kvCacheDequantize's operand contract, checked identically by the CPU and CUDA helpers for every format: quantized has
// the output's rank and leading dimensions and a last dimension of kvQuantizedRowWidth(format, output rowLen,
// row-inline) - the output's own rowLen for INT8/FP8 and ceil(rowLen / 2) for INT4, plus 4 row-inline - with, row-inline,
// a unit last-dimension stride, so each row's scale bytes follow its code bytes exactly as kvCacheQuantize writes them.
inline void kvValidateDequantizeShapes(NDArray* quantized, NDArray* scales, NDArray* output, const int resolvedFormat) {
    if (quantized->rankOf() != output->rankOf() || output->rankOf() < 1) {
        THROW_EXCEPTION("kvCacheDequantize: the quantized data must have the output's rank (>= 1)");
    }
    for (int dim = 0; dim < output->rankOf() - 1; ++dim) {
        if (quantized->sizeAt(dim) != output->sizeAt(dim)) {
            THROW_EXCEPTION("kvCacheDequantize: the quantized data must share the output's leading dimensions");
        }
    }
    const bool inlineScale = scales == nullptr;
    const LongType expectedWidth = kvQuantizedRowWidth(resolvedFormat, output->sizeAt(-1), inlineScale);
    if (quantized->sizeAt(-1) != expectedWidth) {
        THROW_EXCEPTION_FORMATTED(
            "kvCacheDequantize: %s quantized rows must be %lld bytes wide for an output row of %lld elements, got %lld",
            inlineScale ? "row-inline" : "separate-scale", static_cast<long long>(expectedWidth),
            static_cast<long long>(output->sizeAt(-1)), static_cast<long long>(quantized->sizeAt(-1)));
    }
    if (inlineScale && quantized->lengthOf() > 0 && quantized->strideAt(-1) != 1) {
        THROW_EXCEPTION("kvCacheDequantize: row-inline quantized data must have a unit last-dimension stride");
    }
}

// Offset of row `row`'s scale: the C-order element `row` of the scales array, through its strides.
SD_HOST_DEVICE SD_INLINE LongType kvRowScaleOffset(const LongType* scalesShapeInfo, const LongType row) {
    LongType coords[SD_MAX_RANK];
    const LongType scalesRank = shape::rank(scalesShapeInfo);
    INDEX2COORDS(row, scalesRank, shape::shapeOf(scalesShapeInfo), coords);
    LongType offset;
    COORDS2INDEX(scalesRank, shape::stride(scalesShapeInfo), coords, offset);
    return offset;
}

// INT4 value of an already-scaled element: clamp to the symmetric range [-7, 7] and round half to
// even, as INT8 quantization does. Shared by the CPU and CUDA kernels so both backends pack the
// same nibbles.
template <typename AccT>
SD_HOST_DEVICE SD_INLINE int kvQuantizeInt4Value(AccT val) {
    val = sd::math::sd_max<AccT>(static_cast<AccT>(-7), sd::math::sd_min<AccT>(static_cast<AccT>(7), val));
    return sd::sd_cast<AccT, int>(sd::math::sd_rint<AccT, AccT>(val));
}

// The INT4 scale of a row whose absolute maximum is absMax: absMax / 7, or 1 for an all-zero row. It is stored as
// FLOAT32, so every element is quantized against the stored value. One definition for kvCacheQuantize and the in-place
// quantised write on both backends.
template <typename AccT>
SD_HOST_DEVICE SD_INLINE float kvInt4ScaleFromAbsMax(const AccT absMax) {
    const float scale = static_cast<float>(absMax / static_cast<AccT>(7));
    return scale == 0.0f ? 1.0f : scale;
}

// The packed-nibble INT4 codes (layout above) in ONE place, shared by kvCacheQuantize, kvCacheDequantize, the in-place
// quantised write and the quantised attention readers on CPU and CUDA: element 2j of a row is the low nibble of byte j
// and element 2j + 1 its high nibble, each holding its code + 8 (codes are -7..7 as kvQuantizeInt4Value clamps them).

// The byte of an element pair: the code of the even element in the low nibble, that of the odd element in the high one.
SD_HOST_DEVICE SD_INLINE uint8_t kvPackInt4(const int evenCode, const int oddCode) {
    return static_cast<uint8_t>(((evenCode + 8) & 0x0F) | (((oddCode + 8) & 0x0F) << 4));
}

// The code (-8..7) held by the low (even element) or high (odd element) nibble of a packed byte.
SD_HOST_DEVICE SD_INLINE int kvUnpackInt4(const uint8_t packed, const bool odd) {
    return static_cast<int>((odd ? (packed >> 4) : packed) & 0x0F) - 8;
}

// The code of element `element` of a packed row whose byte j is row[j * byteStride].
template <typename ByteT>
SD_HOST_DEVICE SD_INLINE int kvInt4Code(const ByteT* row, const LongType byteStride, const LongType element) {
    return kvUnpackInt4(static_cast<uint8_t>(row[(element >> 1) * byteStride]), (element & 1) != 0);
}

// decode(code) * scale in AccT: the one product kvCacheDequantize writes for an INT4 element, so the attention readers
// see exactly the values that helper produces (reproducible:: pins the rounding of the product on every backend, as
// dequantizeFp8 does for the FP8 codes).
template <typename AccT>
SD_HOST_DEVICE SD_INLINE AccT kvDequantizeInt4(const int code, const float scale) {
    return reproducible::multiply<AccT>(static_cast<AccT>(code), static_cast<AccT>(scale));
}

/**
 * V2 quantised-on-write helper: append the window of W >= 1 decode-step K or V vectors (W = 1 for a plain decode step,
 * K + 1 for a speculative verify window) into a fixed-allocation INT8 cache buffer and write the per-token-per-head
 * scales.
 *
 * Called once per attention layer per decode step (inside dot_product_attention_v2 on the
 * QUANTIZED path). CUDA-graph safe: all pointer addresses are stable; the scatter position is
 * read from device-side cachePosPtr at kernel runtime (same pattern as kvInPlaceWriteBSHD).
 *
 * Layout contract (codeBytes = headDim for INT8/FP8, ceil(headDim / 2) for INT4):
 *   newKv      : T       [batch, W,        kvHeads, headDim]  — current-window K or V, any float type
 *   quantCache : INT8    [batch, maxKvLen, kvHeads, codeBytes + 4] — row-inline, scale in the last 4 bytes
 *              | INT8    [batch, maxKvLen, kvHeads, codeBytes]     — with a separate scaleCache
 *   scaleCache : FLOAT32 [batch, maxKvLen, kvHeads] or nullptr for row-inline
 *   cachePosPtr: int64 position of the FIRST window row (device-resident on CUDA, host on CPU); window row w is
 *                written at cachePos + w, and a row outside [0, maxKvLen) writes nothing (the other rows of the window
 *                still do)
 *
 * quantFormat (a KVQuantFormat) names the codes of the cache bytes: INT8 (the default) is the symmetric
 * absmax / 127 code; FP8_E4M3 / FP8_E5M2 are the real FP8 bytes of kv_cache_quantize (scale = absmax /
 * FP8_MAX, round-to-nearest-even saturating encode of x / scale, per_token_quant.h); INT4 is the compact packed-nibble
 * code of kv_cache_quantize (scale = absmax / 7, two codes per byte, ceil(headDim / 2) bytes per row), so every row
 * written here is byte-identical to the same row of kv_cache_quantize, whatever W is. The layout (row-inline
 * codeBytes + 4, or separate scales) is the same for all four. Any other format (unknown) throws.
 *
 * Per-row (per KV head, per window row) absmax in AccT (FLOAT32 for FP8) + code scatter + scale scatter. Every operand
 * is addressed through its own strides. Every row owns its bytes: no cross-row atomics → capture-safe.
 */
SD_LIB_HIDDEN void kvInPlaceWriteQuantisedBSHD(
    NDArray* quantCache,     // INT8 [batch, maxKvLen, kvHeads, codeBytes(+4)] — modified in-place
    NDArray* scaleCache,     // FLOAT32 [batch, maxKvLen, kvHeads] or nullptr — modified in-place
    NDArray* newKv,          // T [batch, W, kvHeads, headDim]               — source (current window)
    const void* cachePosPtr, // pointer to the int64 position of the first window row (scalar or [batch])
    LaunchContext* context,
    int quantFormat = static_cast<int>(KVQuantFormat::INT8),
    LongType cachePosBatchStride = 0);

/**
 * CPU GQA decode over INT8 / FP8 / INT4 K/V caches for seqQ >= 1 query rows (a plain decode step is seqQ = 1, a
 * speculative verify window seqQ = K + 1), with the same contract as the CUDA fusedGQADecodeQuantisedCuda (see
 * FlashAttentionHelper.h): the query, bias, current windows and output share the model dtype T; each cache row is
 * dequantized with its FLOAT32 scale; scores and softmax accumulate in AggregateType<T>.
 *
 * quantKeyCache  : INT8    [batch, seqKV, kvHeads, codeBytes] or [.., codeBytes + 4] row-inline
 * keyScaleCache  : FLOAT32 [batch, seqKV, kvHeads] or nullptr (row-inline)
 * quantValCache  : INT8    [batch, seqKV, kvHeads, codeBytes] or [.., codeBytes + 4] row-inline
 * valScaleCache  : FLOAT32 [batch, seqKV, kvHeads] or nullptr (row-inline)
 * query          : T       [batch, seqQ,  qHeads,  headDim]
 * output         : T       [batch, seqQ,  qHeads,  headDim]
 * attentionBias  : T       [batch, 1/qHeads, 1/seqQ, seqKV] (rank 1-4 broadcast) or nullptr
 *
 * (codeBytes = headDim for INT8/FP8, ceil(headDim / 2) for INT4.)
 *
 * quantFormat (a KVQuantFormat) names the cache codes. INT8 (the default) folds the row scale into the dot
 * product (K) and the softmax weight (V). FP8_E4M3 / FP8_E5M2 decode every element as decode(code) * scale
 * (per_token_quant.h's dequantizeFp8, one FLOAT32 product) and INT4 as kvDequantizeInt4 (the code of its packed
 * nibble times the scale, the product kvCacheDequantize writes); both run the float attention math on those
 * values. Any other format (unknown) throws.
 */
// currentKeyWindow/currentValueWindow/currentKvPosition: the pre-quantization current-window K/V
// rows (T [batch, currentSeq, kvHeads, headDim]) plus their host cache position (the position of window row 0).
// When non-null, attention covers only the written prefix [0, currentKvPosition + currentSeq), independent of
// attentionBias. Every row of that prefix is read from the quantised cache EXCEPT query row qi's own window row
// currentKvPosition + qi, which is read from the float window: exactly the key/value a sequential decode of the
// same rows reads (it attends over its own just-computed K/V in float and over the quantised history), so a
// verify window reproduces W sequential decode steps. nullptr attends over the full seqKV and relies on the bias
// alone to mask.
// isCausal: query row qi (absolute position currentKvPosition + qi when the windows are given, else
// qi + max(seqKV - seqQ, 0)) attends to cache rows [0, position + 1) only, so a verify window never sees its own later
// rows; false attends over the whole written prefix. With seqQ = 1 and the window at the end of the written prefix
// both give the same rows.
// attentionScores/attentionLogits: optional T [batch, qHeads, seqQ, seqKV] outputs; null or empty
// means not requested. Logits are the pre-softmax scores, scores the softmax weights applied to V;
// rows past a query row's attended prefix get the masked logit and a zero score.
SD_LIB_HIDDEN void fusedGQADecodeQuantisedCpu(
    NDArray* query,
    NDArray* quantKeyCache,
    NDArray* keyScaleCache,
    NDArray* quantValCache,
    NDArray* valScaleCache,
    NDArray* output,
    double scale,
    NDArray* attentionBias,
    LaunchContext* context,
    NDArray* currentKeyWindow = nullptr,
    NDArray* currentValueWindow = nullptr,
    const void* currentKvPosition = nullptr,
    NDArray* attentionScores = nullptr,
    NDArray* attentionLogits = nullptr,
    int quantFormat = static_cast<int>(KVQuantFormat::INT8),
    bool isCausal = false,
    int windowSize = 0,
    NDArray* sparseBlockIndices = nullptr,
    int sparseBlockSize = 0,
    LongType currentKvPositionBatchStride = 0);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
