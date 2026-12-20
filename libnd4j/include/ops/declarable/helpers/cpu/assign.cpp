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
// CPU implementation of assign helper
//

#include <ops/declarable/helpers/assign.h>
#include <execution/Threads.h>
#include <helpers/ShapeUtils.h>
#include <ops/impl/specials_double.hpp>
#include <system/op_boilerplate.h>
#include <types/saturating_cast.h>
#include <climits>
#include <cstdint>
#include <cstring>
#include <type_traits>
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <helpers/cpu/x86_cpu_features.h>
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace sd {
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}
namespace ops {
namespace helpers {

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static bool assignHasAvx2_() {
    static const bool supported = __builtin_cpu_supports("avx2");
    return supported;
}

static bool assignHasAvx2F16c_() {
    static const bool supported = __builtin_cpu_supports("avx2") && sd::cpuSupportsF16c();
    return supported;
}

// 0-ULP bit-identical to float16.h (ADR-0154 canonical NaN 0x7fff / 0x7fffffff).
static __attribute__((target("avx2,f16c"))) void assignF32ToF16RangeAvx2_(
    const float* src, uint16_t* dst, LongType start, LongType stop) {
    const __m128i vCanonNan16 = _mm_set1_epi16(0x7fff);
    LongType i = start;
    for (; i + 32 <= stop; i += 32) {
        const __m256 vf0 = _mm256_loadu_ps(src + i);
        const __m256 vf1 = _mm256_loadu_ps(src + i + 8);
        const __m256 vf2 = _mm256_loadu_ps(src + i + 16);
        const __m256 vf3 = _mm256_loadu_ps(src + i + 24);
        const __m128i vh0 = _mm256_cvtps_ph(vf0, _MM_FROUND_TO_NEAREST_INT);
        const __m128i vh1 = _mm256_cvtps_ph(vf1, _MM_FROUND_TO_NEAREST_INT);
        const __m128i vh2 = _mm256_cvtps_ph(vf2, _MM_FROUND_TO_NEAREST_INT);
        const __m128i vh3 = _mm256_cvtps_ph(vf3, _MM_FROUND_TO_NEAREST_INT);
        const __m256i n0 = _mm256_castps_si256(_mm256_cmp_ps(vf0, vf0, _CMP_UNORD_Q));
        const __m256i n1 = _mm256_castps_si256(_mm256_cmp_ps(vf1, vf1, _CMP_UNORD_Q));
        const __m256i n2 = _mm256_castps_si256(_mm256_cmp_ps(vf2, vf2, _CMP_UNORD_Q));
        const __m256i n3 = _mm256_castps_si256(_mm256_cmp_ps(vf3, vf3, _CMP_UNORD_Q));
        const __m128i m0 = _mm_packs_epi32(_mm256_castsi256_si128(n0), _mm256_extracti128_si256(n0, 1));
        const __m128i m1 = _mm_packs_epi32(_mm256_castsi256_si128(n1), _mm256_extracti128_si256(n1, 1));
        const __m128i m2 = _mm_packs_epi32(_mm256_castsi256_si128(n2), _mm256_extracti128_si256(n2, 1));
        const __m128i m3 = _mm_packs_epi32(_mm256_castsi256_si128(n3), _mm256_extracti128_si256(n3, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_blendv_epi8(vh0, vCanonNan16, m0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 8), _mm_blendv_epi8(vh1, vCanonNan16, m1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 16), _mm_blendv_epi8(vh2, vCanonNan16, m2));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 24), _mm_blendv_epi8(vh3, vCanonNan16, m3));
    }
    for (; i + 8 <= stop; i += 8) {
        const __m256 vf = _mm256_loadu_ps(src + i);
        const __m128i vh = _mm256_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT);
        const __m256i isNan32 = _mm256_castps_si256(_mm256_cmp_ps(vf, vf, _CMP_UNORD_Q));
        const __m128i isNan16 = _mm_packs_epi32(
            _mm256_castsi256_si128(isNan32), _mm256_extracti128_si256(isNan32, 1));
        const __m128i res = _mm_blendv_epi8(vh, vCanonNan16, isNan16);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), res);
    }
    for (; i < stop; ++i) {
        const float16 h = static_cast<float16>(src[i]);
        dst[i] = h.data.x;
    }
}

static __attribute__((target("avx2,f16c"))) void assignF16ToF32RangeAvx2_(
    const uint16_t* src, float* dst, LongType start, LongType stop) {
    const __m256 vCanonNan32 = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    LongType i = start;
    for (; i + 32 <= stop; i += 32) {
        const __m256 vf0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)));
        const __m256 vf1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 8)));
        const __m256 vf2 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16)));
        const __m256 vf3 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 24)));
        _mm256_storeu_ps(dst + i, _mm256_blendv_ps(vf0, vCanonNan32, _mm256_cmp_ps(vf0, vf0, _CMP_UNORD_Q)));
        _mm256_storeu_ps(dst + i + 8, _mm256_blendv_ps(vf1, vCanonNan32, _mm256_cmp_ps(vf1, vf1, _CMP_UNORD_Q)));
        _mm256_storeu_ps(dst + i + 16, _mm256_blendv_ps(vf2, vCanonNan32, _mm256_cmp_ps(vf2, vf2, _CMP_UNORD_Q)));
        _mm256_storeu_ps(dst + i + 24, _mm256_blendv_ps(vf3, vCanonNan32, _mm256_cmp_ps(vf3, vf3, _CMP_UNORD_Q)));
    }
    for (; i + 8 <= stop; i += 8) {
        const __m128i vh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m256 vf = _mm256_cvtph_ps(vh);
        const __m256 isNan = _mm256_cmp_ps(vf, vf, _CMP_UNORD_Q);
        const __m256 res = _mm256_blendv_ps(vf, vCanonNan32, isNan);
        _mm256_storeu_ps(dst + i, res);
    }
    for (; i < stop; ++i) {
        float16 h;
        h.data.x = src[i];
        dst[i] = static_cast<float>(h);
    }
}

// 0-ULP bit-identical to bfloat16.h (round-to-nearest-even, canonical NaN 0x7FC0).
static __attribute__((target("avx2"))) void assignF32ToBF16RangeAvx2_(
    const float* src, uint16_t* dst, LongType start, LongType stop) {
    const __m256i vOne = _mm256_set1_epi32(1);
    const __m256i vBias = _mm256_set1_epi32(0x7fff);
    const __m256i vCanonNan = _mm256_set1_epi32(0x7FC0);
    LongType i = start;
    for (; i + 16 <= stop; i += 16) {
        const __m256 vf0 = _mm256_loadu_ps(src + i);
        const __m256 vf1 = _mm256_loadu_ps(src + i + 8);
        const __m256i n0 = _mm256_castps_si256(_mm256_cmp_ps(vf0, vf0, _CMP_UNORD_Q));
        const __m256i n1 = _mm256_castps_si256(_mm256_cmp_ps(vf1, vf1, _CMP_UNORD_Q));
        const __m256i u0 = _mm256_castps_si256(vf0);
        const __m256i u1 = _mm256_castps_si256(vf1);
        const __m256i r0 = _mm256_srli_epi32(_mm256_add_epi32(u0, _mm256_add_epi32(vBias, _mm256_and_si256(_mm256_srli_epi32(u0, 16), vOne))), 16);
        const __m256i r1 = _mm256_srli_epi32(_mm256_add_epi32(u1, _mm256_add_epi32(vBias, _mm256_and_si256(_mm256_srli_epi32(u1, 16), vOne))), 16);
        const __m256i res0 = _mm256_blendv_epi8(r0, vCanonNan, n0);
        const __m256i res1 = _mm256_blendv_epi8(r1, vCanonNan, n1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_packus_epi32(_mm256_castsi256_si128(res0), _mm256_extracti128_si256(res0, 1)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 8), _mm_packus_epi32(_mm256_castsi256_si128(res1), _mm256_extracti128_si256(res1, 1)));
    }
    for (; i + 8 <= stop; i += 8) {
        const __m256 vf = _mm256_loadu_ps(src + i);
        const __m256i isNan = _mm256_castps_si256(_mm256_cmp_ps(vf, vf, _CMP_UNORD_Q));
        const __m256i u = _mm256_castps_si256(vf);
        const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), vOne);
        const __m256i rounded = _mm256_srli_epi32(_mm256_add_epi32(u, _mm256_add_epi32(vBias, lsb)), 16);
        const __m256i res32 = _mm256_blendv_epi8(rounded, vCanonNan, isNan);
        const __m128i res16 = _mm_packus_epi32(
            _mm256_castsi256_si128(res32), _mm256_extracti128_si256(res32, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), res16);
    }
    for (; i < stop; ++i) {
        const bfloat16 bf = static_cast<bfloat16>(src[i]);
        dst[i] = bf._data;
    }
}

static __attribute__((target("avx2"))) void assignBF16ToF32RangeAvx2_(
    const uint16_t* src, float* dst, LongType start, LongType stop) {
    LongType i = start;
    for (; i + 32 <= stop; i += 32) {
        const __m256i vf0 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i))), 16);
        const __m256i vf1 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 8))), 16);
        const __m256i vf2 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16))), 16);
        const __m256i vf3 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 24))), 16);
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(vf0));
        _mm256_storeu_ps(dst + i + 8, _mm256_castsi256_ps(vf1));
        _mm256_storeu_ps(dst + i + 16, _mm256_castsi256_ps(vf2));
        _mm256_storeu_ps(dst + i + 24, _mm256_castsi256_ps(vf3));
    }
    for (; i + 8 <= stop; i += 8) {
        const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m256i vf = _mm256_slli_epi32(_mm256_cvtepu16_epi32(vb), 16);
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(vf));
    }
    for (; i < stop; ++i) {
        dst[i] = static_cast<float>(bfloat16::fromBits(src[i]));
    }
}

// 0-ULP bit-identical F16 -> BF16 (via F32 RNE + canonical NaN 0x7FC0).
static __attribute__((target("avx2,f16c"))) void assignF16ToBF16RangeAvx2_(
    const uint16_t* src, uint16_t* dst, LongType start, LongType stop) {
    const __m256i vOne = _mm256_set1_epi32(1);
    const __m256i vBias = _mm256_set1_epi32(0x7fff);
    const __m256i vCanonNan = _mm256_set1_epi32(0x7FC0);
    LongType i = start;
    for (; i + 16 <= stop; i += 16) {
        const __m256 vf0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)));
        const __m256 vf1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 8)));
        const __m256i n0 = _mm256_castps_si256(_mm256_cmp_ps(vf0, vf0, _CMP_UNORD_Q));
        const __m256i n1 = _mm256_castps_si256(_mm256_cmp_ps(vf1, vf1, _CMP_UNORD_Q));
        const __m256i u0 = _mm256_castps_si256(vf0);
        const __m256i u1 = _mm256_castps_si256(vf1);
        const __m256i l0 = _mm256_and_si256(_mm256_srli_epi32(u0, 16), vOne);
        const __m256i l1 = _mm256_and_si256(_mm256_srli_epi32(u1, 16), vOne);
        const __m256i r0 = _mm256_blendv_epi8(_mm256_srli_epi32(_mm256_add_epi32(u0, _mm256_add_epi32(vBias, l0)), 16), vCanonNan, n0);
        const __m256i r1 = _mm256_blendv_epi8(_mm256_srli_epi32(_mm256_add_epi32(u1, _mm256_add_epi32(vBias, l1)), 16), vCanonNan, n1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                         _mm_packus_epi32(_mm256_castsi256_si128(r0), _mm256_extracti128_si256(r0, 1)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 8),
                         _mm_packus_epi32(_mm256_castsi256_si128(r1), _mm256_extracti128_si256(r1, 1)));
    }
    for (; i < stop; ++i) {
        float16 h;
        h.data.x = src[i];
        dst[i] = static_cast<bfloat16>(static_cast<float>(h))._data;
    }
}

// 0-ULP bit-identical BF16 -> F16 (via F32 RNE + canonical NaN 0x7fff).
static __attribute__((target("avx2,f16c"))) void assignBF16ToF16RangeAvx2_(
    const uint16_t* src, uint16_t* dst, LongType start, LongType stop) {
    const __m128i vCanonNan16 = _mm_set1_epi16(0x7fff);
    LongType i = start;
    for (; i + 16 <= stop; i += 16) {
        const __m256 vf0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i))), 16));
        const __m256 vf1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 8))), 16));
        const __m128i vh0 = _mm256_cvtps_ph(vf0, _MM_FROUND_TO_NEAREST_INT);
        const __m128i vh1 = _mm256_cvtps_ph(vf1, _MM_FROUND_TO_NEAREST_INT);
        const __m256i n0 = _mm256_castps_si256(_mm256_cmp_ps(vf0, vf0, _CMP_UNORD_Q));
        const __m256i n1 = _mm256_castps_si256(_mm256_cmp_ps(vf1, vf1, _CMP_UNORD_Q));
        const __m128i m0 = _mm_packs_epi32(_mm256_castsi256_si128(n0), _mm256_extracti128_si256(n0, 1));
        const __m128i m1 = _mm_packs_epi32(_mm256_castsi256_si128(n1), _mm256_extracti128_si256(n1, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_blendv_epi8(vh0, vCanonNan16, m0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 8), _mm_blendv_epi8(vh1, vCanonNan16, m1));
    }
    for (; i < stop; ++i) {
        const float16 h = static_cast<float16>(static_cast<float>(bfloat16::fromBits(src[i])));
        dst[i] = h.data.x;
    }
}

// 0-ULP bit-identical to sd_cast<float, uint8_t>: NaN -> 0, clamp [0, 255], truncate toward zero.
static __attribute__((target("avx2"))) void assignF32ToU8RangeAvx2_(
    const float* src, uint8_t* dst, LongType start, LongType stop) {
    const __m256 vZero = _mm256_setzero_ps();
    const __m256 vMax = _mm256_set1_ps(255.0f);
    LongType i = start;
    for (; i + 16 <= stop; i += 16) {
        const __m256 f0 = _mm256_loadu_ps(src + i);
        const __m256 f1 = _mm256_loadu_ps(src + i + 8);
        const __m256 o0 = _mm256_cmp_ps(f0, f0, _CMP_ORD_Q);
        const __m256 o1 = _mm256_cmp_ps(f1, f1, _CMP_ORD_Q);
        const __m256 c0 = _mm256_min_ps(_mm256_max_ps(_mm256_and_ps(f0, o0), vZero), vMax);
        const __m256 c1 = _mm256_min_ps(_mm256_max_ps(_mm256_and_ps(f1, o1), vZero), vMax);
        const __m256i i0 = _mm256_cvttps_epi32(c0);
        const __m256i i1 = _mm256_cvttps_epi32(c1);
        const __m128i p16_0 = _mm_packus_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
        const __m128i p16_1 = _mm_packus_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_packus_epi16(p16_0, p16_1));
    }
    for (; i < stop; ++i) {
        dst[i] = sd::sd_cast<float, uint8_t>(src[i]);
    }
}

// 0-ULP bit-identical to sd_cast<float, int8_t>: NaN -> 0, clamp [-128, 127], truncate toward zero.
static __attribute__((target("avx2"))) void assignF32ToI8RangeAvx2_(
    const float* src, int8_t* dst, LongType start, LongType stop) {
    const __m256 vMin = _mm256_set1_ps(-128.0f);
    const __m256 vMax = _mm256_set1_ps(127.0f);
    LongType i = start;
    for (; i + 16 <= stop; i += 16) {
        const __m256 f0 = _mm256_loadu_ps(src + i);
        const __m256 f1 = _mm256_loadu_ps(src + i + 8);
        const __m256 o0 = _mm256_cmp_ps(f0, f0, _CMP_ORD_Q);
        const __m256 o1 = _mm256_cmp_ps(f1, f1, _CMP_ORD_Q);
        const __m256 c0 = _mm256_min_ps(_mm256_max_ps(_mm256_and_ps(f0, o0), vMin), vMax);
        const __m256 c1 = _mm256_min_ps(_mm256_max_ps(_mm256_and_ps(f1, o1), vMin), vMax);
        const __m256i i0 = _mm256_cvttps_epi32(c0);
        const __m256i i1 = _mm256_cvttps_epi32(c1);
        const __m128i p16_0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
        const __m128i p16_1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_packs_epi16(p16_0, p16_1));
    }
    for (; i < stop; ++i) {
        dst[i] = sd::sd_cast<float, int8_t>(src[i]);
    }
}

// 0-ULP bit-identical to sd_cast<float, int32_t>: NaN -> 0, saturate [INT32_MIN, INT32_MAX], truncate toward zero.
static __attribute__((target("avx2"))) void assignF32ToI32RangeAvx2_(
    const float* src, int32_t* dst, LongType start, LongType stop) {
    const __m256 vLo = _mm256_set1_ps(-2147483648.0f);
    const __m256 vHi = _mm256_set1_ps(2147483648.0f);
    const __m256 vHiBelow = _mm256_set1_ps(2147483520.0f);
    const __m256i vIntMax = _mm256_set1_epi32(INT32_MAX);
    LongType i = start;
    for (; i + 16 <= stop; i += 16) {
        const __m256 f0 = _mm256_loadu_ps(src + i);
        const __m256 f1 = _mm256_loadu_ps(src + i + 8);
        const __m256 o0 = _mm256_cmp_ps(f0, f0, _CMP_ORD_Q);
        const __m256 o1 = _mm256_cmp_ps(f1, f1, _CMP_ORD_Q);
        const __m256 c0 = _mm256_min_ps(_mm256_max_ps(_mm256_and_ps(f0, o0), vLo), vHiBelow);
        const __m256 c1 = _mm256_min_ps(_mm256_max_ps(_mm256_and_ps(f1, o1), vLo), vHiBelow);
        __m256i t0 = _mm256_cvttps_epi32(c0);
        __m256i t1 = _mm256_cvttps_epi32(c1);
        const __m256i ge0 = _mm256_castps_si256(_mm256_cmp_ps(f0, vHi, _CMP_GE_OQ));
        const __m256i ge1 = _mm256_castps_si256(_mm256_cmp_ps(f1, vHi, _CMP_GE_OQ));
        t0 = _mm256_and_si256(_mm256_blendv_epi8(t0, vIntMax, ge0), _mm256_castps_si256(o0));
        t1 = _mm256_and_si256(_mm256_blendv_epi8(t1, vIntMax, ge1), _mm256_castps_si256(o1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), t0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 8), t1);
    }
    for (; i < stop; ++i) {
        dst[i] = sd::sd_cast<float, int32_t>(src[i]);
    }
}

static __attribute__((target("avx2"))) void assignU8ToF32RangeAvx2_(
    const uint8_t* src, float* dst, LongType start, LongType stop) {
    LongType i = start;
    for (; i + 32 <= stop; i += 32) {
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16));
        _mm256_storeu_ps(dst + i, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b0)));
        _mm256_storeu_ps(dst + i + 8, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(b0, 8))));
        _mm256_storeu_ps(dst + i + 16, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b1)));
        _mm256_storeu_ps(dst + i + 24, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(b1, 8))));
    }
    for (; i + 8 <= stop; i += 8) {
        const __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i));
        _mm256_storeu_ps(dst + i, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b)));
    }
    for (; i < stop; ++i) dst[i] = static_cast<float>(src[i]);
}

static __attribute__((target("avx2"))) void assignI8ToF32RangeAvx2_(
    const int8_t* src, float* dst, LongType start, LongType stop) {
    LongType i = start;
    for (; i + 32 <= stop; i += 32) {
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16));
        _mm256_storeu_ps(dst + i, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b0)));
        _mm256_storeu_ps(dst + i + 8, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b0, 8))));
        _mm256_storeu_ps(dst + i + 16, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b1)));
        _mm256_storeu_ps(dst + i + 24, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b1, 8))));
    }
    for (; i + 8 <= stop; i += 8) {
        const __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i));
        _mm256_storeu_ps(dst + i, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b)));
    }
    for (; i < stop; ++i) dst[i] = static_cast<float>(src[i]);
}

static __attribute__((target("avx2"))) void assignI32ToF32RangeAvx2_(
    const int32_t* src, float* dst, LongType start, LongType stop) {
    LongType i = start;
    for (; i + 32 <= stop; i += 32) {
        _mm256_storeu_ps(dst + i, _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i))));
        _mm256_storeu_ps(dst + i + 8, _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 8))));
        _mm256_storeu_ps(dst + i + 16, _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 16))));
        _mm256_storeu_ps(dst + i + 24, _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 24))));
    }
    for (; i + 8 <= stop; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i))));
    }
    for (; i < stop; ++i) dst[i] = static_cast<float>(src[i]);
}

static __attribute__((target("avx2"))) void assignU8ToI32RangeAvx2_(
    const uint8_t* src, int32_t* dst, LongType start, LongType stop) {
    LongType i = start;
    for (; i + 32 <= stop; i += 32) {
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_cvtepu8_epi32(b0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 8), _mm256_cvtepu8_epi32(_mm_srli_si128(b0, 8)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 16), _mm256_cvtepu8_epi32(b1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 24), _mm256_cvtepu8_epi32(_mm_srli_si128(b1, 8)));
    }
    for (; i + 8 <= stop; i += 8) {
        const __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_cvtepu8_epi32(b));
    }
    for (; i < stop; ++i) dst[i] = static_cast<int32_t>(src[i]);
}

static __attribute__((target("avx2"))) void assignI8ToI32RangeAvx2_(
    const int8_t* src, int32_t* dst, LongType start, LongType stop) {
    LongType i = start;
    for (; i + 32 <= stop; i += 32) {
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_cvtepi8_epi32(b0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 8), _mm256_cvtepi8_epi32(_mm_srli_si128(b0, 8)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 16), _mm256_cvtepi8_epi32(b1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 24), _mm256_cvtepi8_epi32(_mm_srli_si128(b1, 8)));
    }
    for (; i + 8 <= stop; i += 8) {
        const __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_cvtepi8_epi32(b));
    }
    for (; i < stop; ++i) dst[i] = static_cast<int32_t>(src[i]);
}
#elif defined(__aarch64__)
static void assignF32ToU8RangeNeon_(const float* src, uint8_t* dst, LongType start, LongType stop) {
    LongType i = start;
    for (; i + 16 <= stop; i += 16) {
        const uint16x8_t u0 = vcombine_u16(vqmovn_u32(vcvtq_u32_f32(vld1q_f32(src + i))),
                                           vqmovn_u32(vcvtq_u32_f32(vld1q_f32(src + i + 4))));
        const uint16x8_t u1 = vcombine_u16(vqmovn_u32(vcvtq_u32_f32(vld1q_f32(src + i + 8))),
                                           vqmovn_u32(vcvtq_u32_f32(vld1q_f32(src + i + 12))));
        vst1q_u8(dst + i, vcombine_u8(vqmovn_u16(u0), vqmovn_u16(u1)));
    }
    for (; i < stop; ++i) dst[i] = sd::sd_cast<float, uint8_t>(src[i]);
}

static void assignF32ToI8RangeNeon_(const float* src, int8_t* dst, LongType start, LongType stop) {
    LongType i = start;
    for (; i + 16 <= stop; i += 16) {
        const int16x8_t s0 = vcombine_s16(vqmovn_s32(vcvtq_s32_f32(vld1q_f32(src + i))),
                                          vqmovn_s32(vcvtq_s32_f32(vld1q_f32(src + i + 4))));
        const int16x8_t s1 = vcombine_s16(vqmovn_s32(vcvtq_s32_f32(vld1q_f32(src + i + 8))),
                                          vqmovn_s32(vcvtq_s32_f32(vld1q_f32(src + i + 12))));
        vst1q_s8(dst + i, vcombine_s8(vqmovn_s16(s0), vqmovn_s16(s1)));
    }
    for (; i < stop; ++i) dst[i] = sd::sd_cast<float, int8_t>(src[i]);
}

static void assignF32ToI32RangeNeon_(const float* src, int32_t* dst, LongType start, LongType stop) {
    LongType i = start;
    for (; i + 16 <= stop; i += 16) {
        vst1q_s32(dst + i, vcvtq_s32_f32(vld1q_f32(src + i)));
        vst1q_s32(dst + i + 4, vcvtq_s32_f32(vld1q_f32(src + i + 4)));
        vst1q_s32(dst + i + 8, vcvtq_s32_f32(vld1q_f32(src + i + 8)));
        vst1q_s32(dst + i + 12, vcvtq_s32_f32(vld1q_f32(src + i + 12)));
    }
    for (; i < stop; ++i) dst[i] = sd::sd_cast<float, int32_t>(src[i]);
}

static void assignU8ToF32RangeNeon_(const uint8_t* src, float* dst, LongType start, LongType stop) {
    LongType i = start;
    for (; i + 16 <= stop; i += 16) {
        const uint8x16_t b = vld1q_u8(src + i);
        const uint16x8_t lo = vmovl_u8(vget_low_u8(b));
        const uint16x8_t hi = vmovl_u8(vget_high_u8(b));
        vst1q_f32(dst + i, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))));
        vst1q_f32(dst + i + 4, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo))));
        vst1q_f32(dst + i + 8, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))));
        vst1q_f32(dst + i + 12, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi))));
    }
    for (; i < stop; ++i) dst[i] = static_cast<float>(src[i]);
}

static void assignI8ToF32RangeNeon_(const int8_t* src, float* dst, LongType start, LongType stop) {
    LongType i = start;
    for (; i + 16 <= stop; i += 16) {
        const int8x16_t b = vld1q_s8(src + i);
        const int16x8_t lo = vmovl_s8(vget_low_s8(b));
        const int16x8_t hi = vmovl_s8(vget_high_s8(b));
        vst1q_f32(dst + i, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))));
        vst1q_f32(dst + i + 4, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))));
        vst1q_f32(dst + i + 8, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))));
        vst1q_f32(dst + i + 12, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))));
    }
    for (; i < stop; ++i) dst[i] = static_cast<float>(src[i]);
}

static void assignI32ToF32RangeNeon_(const int32_t* src, float* dst, LongType start, LongType stop) {
    LongType i = start;
    for (; i + 16 <= stop; i += 16) {
        vst1q_f32(dst + i, vcvtq_f32_s32(vld1q_s32(src + i)));
        vst1q_f32(dst + i + 4, vcvtq_f32_s32(vld1q_s32(src + i + 4)));
        vst1q_f32(dst + i + 8, vcvtq_f32_s32(vld1q_s32(src + i + 8)));
        vst1q_f32(dst + i + 12, vcvtq_f32_s32(vld1q_s32(src + i + 12)));
    }
    for (; i < stop; ++i) dst[i] = static_cast<float>(src[i]);
}

static void assignU8ToI32RangeNeon_(const uint8_t* src, int32_t* dst, LongType start, LongType stop) {
    LongType i = start;
    for (; i + 16 <= stop; i += 16) {
        const uint8x16_t b = vld1q_u8(src + i);
        const uint16x8_t lo = vmovl_u8(vget_low_u8(b));
        const uint16x8_t hi = vmovl_u8(vget_high_u8(b));
        vst1q_s32(dst + i, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(lo))));
        vst1q_s32(dst + i + 4, vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(lo))));
        vst1q_s32(dst + i + 8, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(hi))));
        vst1q_s32(dst + i + 12, vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(hi))));
    }
    for (; i < stop; ++i) dst[i] = static_cast<int32_t>(src[i]);
}

static void assignI8ToI32RangeNeon_(const int8_t* src, int32_t* dst, LongType start, LongType stop) {
    LongType i = start;
    for (; i + 16 <= stop; i += 16) {
        const int8x16_t b = vld1q_s8(src + i);
        const int16x8_t lo = vmovl_s8(vget_low_s8(b));
        const int16x8_t hi = vmovl_s8(vget_high_s8(b));
        vst1q_s32(dst + i, vmovl_s16(vget_low_s16(lo)));
        vst1q_s32(dst + i + 4, vmovl_s16(vget_high_s16(lo)));
        vst1q_s32(dst + i + 8, vmovl_s16(vget_low_s16(hi)));
        vst1q_s32(dst + i + 12, vmovl_s16(vget_high_s16(hi)));
    }
    for (; i < stop; ++i) dst[i] = static_cast<int32_t>(src[i]);
}
#endif

template <typename X, typename Z>
static inline void assignContiguousChunk_(const X* xBuffer, Z* zBuffer, sd::LongType len) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if constexpr (std::is_same<X, float>::value && std::is_same<Z, float16>::value) {
        if (len >= 8 && assignHasAvx2F16c_()) {
            assignF32ToF16RangeAvx2_(xBuffer, reinterpret_cast<uint16_t*>(zBuffer), 0, len);
            return;
        }
    } else if constexpr (std::is_same<X, float16>::value && std::is_same<Z, float>::value) {
        if (len >= 8 && assignHasAvx2F16c_()) {
            assignF16ToF32RangeAvx2_(reinterpret_cast<const uint16_t*>(xBuffer), zBuffer, 0, len);
            return;
        }
    } else if constexpr (std::is_same<X, float>::value && std::is_same<Z, bfloat16>::value) {
        if (len >= 8 && assignHasAvx2_()) {
            assignF32ToBF16RangeAvx2_(xBuffer, reinterpret_cast<uint16_t*>(zBuffer), 0, len);
            return;
        }
    } else if constexpr (std::is_same<X, bfloat16>::value && std::is_same<Z, float>::value) {
        if (len >= 8 && assignHasAvx2_()) {
            assignBF16ToF32RangeAvx2_(reinterpret_cast<const uint16_t*>(xBuffer), zBuffer, 0, len);
            return;
        }
    } else if constexpr (std::is_same<X, float16>::value && std::is_same<Z, bfloat16>::value) {
        if (len >= 16 && assignHasAvx2F16c_()) {
            assignF16ToBF16RangeAvx2_(reinterpret_cast<const uint16_t*>(xBuffer), reinterpret_cast<uint16_t*>(zBuffer), 0, len);
            return;
        }
    } else if constexpr (std::is_same<X, bfloat16>::value && std::is_same<Z, float16>::value) {
        if (len >= 16 && assignHasAvx2F16c_()) {
            assignBF16ToF16RangeAvx2_(reinterpret_cast<const uint16_t*>(xBuffer), reinterpret_cast<uint16_t*>(zBuffer), 0, len);
            return;
        }
    } else if constexpr (std::is_same<X, float>::value && std::is_same<Z, uint8_t>::value) {
        if (len >= 16 && assignHasAvx2_()) { assignF32ToU8RangeAvx2_(xBuffer, zBuffer, 0, len); return; }
    } else if constexpr (std::is_same<X, float>::value && std::is_same<Z, int8_t>::value) {
        if (len >= 16 && assignHasAvx2_()) { assignF32ToI8RangeAvx2_(xBuffer, zBuffer, 0, len); return; }
    } else if constexpr (std::is_same<X, float>::value && std::is_same<Z, int32_t>::value) {
        if (len >= 16 && assignHasAvx2_()) { assignF32ToI32RangeAvx2_(xBuffer, zBuffer, 0, len); return; }
    } else if constexpr (std::is_same<X, uint8_t>::value && std::is_same<Z, float>::value) {
        if (len >= 8 && assignHasAvx2_()) { assignU8ToF32RangeAvx2_(xBuffer, zBuffer, 0, len); return; }
    } else if constexpr (std::is_same<X, int8_t>::value && std::is_same<Z, float>::value) {
        if (len >= 8 && assignHasAvx2_()) { assignI8ToF32RangeAvx2_(xBuffer, zBuffer, 0, len); return; }
    } else if constexpr (std::is_same<X, int32_t>::value && std::is_same<Z, float>::value) {
        if (len >= 8 && assignHasAvx2_()) { assignI32ToF32RangeAvx2_(xBuffer, zBuffer, 0, len); return; }
    } else if constexpr (std::is_same<X, uint8_t>::value && std::is_same<Z, int32_t>::value) {
        if (len >= 8 && assignHasAvx2_()) { assignU8ToI32RangeAvx2_(xBuffer, zBuffer, 0, len); return; }
    } else if constexpr (std::is_same<X, int8_t>::value && std::is_same<Z, int32_t>::value) {
        if (len >= 8 && assignHasAvx2_()) { assignI8ToI32RangeAvx2_(xBuffer, zBuffer, 0, len); return; }
    }
#elif defined(__aarch64__)
    if constexpr (std::is_same<X, float>::value && std::is_same<Z, uint8_t>::value) {
        if (len >= 16) { assignF32ToU8RangeNeon_(xBuffer, zBuffer, 0, len); return; }
    } else if constexpr (std::is_same<X, float>::value && std::is_same<Z, int8_t>::value) {
        if (len >= 16) { assignF32ToI8RangeNeon_(xBuffer, zBuffer, 0, len); return; }
    } else if constexpr (std::is_same<X, float>::value && std::is_same<Z, int32_t>::value) {
        if (len >= 16) { assignF32ToI32RangeNeon_(xBuffer, zBuffer, 0, len); return; }
    } else if constexpr (std::is_same<X, uint8_t>::value && std::is_same<Z, float>::value) {
        if (len >= 16) { assignU8ToF32RangeNeon_(xBuffer, zBuffer, 0, len); return; }
    } else if constexpr (std::is_same<X, int8_t>::value && std::is_same<Z, float>::value) {
        if (len >= 16) { assignI8ToF32RangeNeon_(xBuffer, zBuffer, 0, len); return; }
    } else if constexpr (std::is_same<X, int32_t>::value && std::is_same<Z, float>::value) {
        if (len >= 16) { assignI32ToF32RangeNeon_(xBuffer, zBuffer, 0, len); return; }
    } else if constexpr (std::is_same<X, uint8_t>::value && std::is_same<Z, int32_t>::value) {
        if (len >= 16) { assignU8ToI32RangeNeon_(xBuffer, zBuffer, 0, len); return; }
    } else if constexpr (std::is_same<X, int8_t>::value && std::is_same<Z, int32_t>::value) {
        if (len >= 16) { assignI8ToI32RangeNeon_(xBuffer, zBuffer, 0, len); return; }
    }
#endif
    for (sd::LongType i = 0; i < len; ++i) {
        zBuffer[i] = sd::sd_cast<X, Z>(xBuffer[i]);
    }
}

static void assignDenseMemcpy_(const void* xBuffer, void* zBuffer, size_t totalBytes) {
    if (xBuffer == zBuffer || totalBytes == 0) return;
    if (totalBytes > 262144) {
        const uint8_t* srcB = static_cast<const uint8_t*>(xBuffer);
        uint8_t* dstB = static_cast<uint8_t*>(zBuffer);
        const bool disjoint = (dstB + totalBytes <= srcB) || (srcB + totalBytes <= dstB);
        if (disjoint) {
            const int maxT = std::max(1, sd::Environment::getInstance().maxMasterThreads());
            const int physMax = std::min(16, maxT);
            const bool useWide = totalBytes > 1048576;
            const int nW = static_cast<int>(std::min<size_t>(
                useWide ? static_cast<size_t>(std::min(physMax, sd::detail::cpuWideSpinPoolMaxThreads()))
                        : static_cast<size_t>(std::min(8, physMax)),
                std::max<size_t>(1, totalBytes / 65536)));
            if (nW >= 2) {
                struct CopyCtx {
                    const uint8_t* src;
                    uint8_t* dst;
                    size_t totalBytes;
                    int workers;
                } cctx{srcB, dstB, totalBytes, nW};
                auto copyFn = +[](int tid, void* raw) {
                    const auto* c = static_cast<const CopyCtx*>(raw);
                    const size_t s0 = ((static_cast<size_t>(tid) * c->totalBytes) / static_cast<size_t>(c->workers)) & ~static_cast<size_t>(63);
                    const size_t s1 = (tid + 1 == c->workers)
                                          ? c->totalBytes
                                          : (((static_cast<size_t>(tid + 1) * c->totalBytes) / static_cast<size_t>(c->workers)) & ~static_cast<size_t>(63));
                    if (s0 < s1) std::memcpy(c->dst + s0, c->src + s0, s1 - s0);
                };
                const bool ran = useWide ? sd::detail::tryRunCpuWideSpinTasks(nW, copyFn, &cctx)
                                         : sd::detail::tryRunCpuDecodeSpinTasks(nW, copyFn, &cctx);
                if (ran) return;
            }
        }
    }
    std::memcpy(zBuffer, xBuffer, totalBytes);
}

#if ((defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))) || defined(__aarch64__)
static void dispatchAssignRangeImpl_(LongType len, void (*rangeFn)(const void*, void*, LongType, LongType),
                                     const void* src, void* dst) {
    if (len <= 16384) {
        rangeFn(src, dst, 0, len);
        return;
    }
    const int maxT = std::max(1, sd::Environment::getInstance().maxMasterThreads());
    const int physMax = std::min(16, maxT);
    struct AssignSpinCtx {
        void (*fn)(const void*, void*, LongType, LongType);
        const void* src;
        void* dst;
        LongType len;
        int numWorkers;
    };
    auto spinFn = +[](int tid, void* raw) {
        const auto* c = static_cast<const AssignSpinCtx*>(raw);
        const LongType blocks = (c->len + 31) / 32;
        const LongType base = blocks / c->numWorkers;
        const LongType rem = blocks % c->numWorkers;
        const LongType b0 = tid * base + (tid < rem ? tid : rem);
        const LongType b1 = b0 + base + (tid < rem ? 1 : 0);
        const LongType s = b0 * 32;
        const LongType e = (b1 * 32 < c->len) ? (b1 * 32) : c->len;
        if (s < e) c->fn(c->src, c->dst, s, e);
    };
    if (len <= 524288) {
        const int spinWorkers = static_cast<int>(
            std::max<LongType>(2, std::min<LongType>(std::min(8, physMax), len / 8192)));
        AssignSpinCtx sctx{rangeFn, src, dst, len, spinWorkers};
        if (sd::detail::tryRunCpuDecodeSpinTasks(spinWorkers, spinFn, &sctx)) {
            return;
        }
        if (len <= 65536) {
            rangeFn(src, dst, 0, len);
            return;
        }
    }
    const LongType numThreads =
        std::max<LongType>(1, std::min<LongType>(physMax, len / 16384));
    if (numThreads >= 2) {
        const int nW = static_cast<int>(numThreads);
        AssignSpinCtx wctx{rangeFn, src, dst, len, nW};
        const bool ranSpin = (nW <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                                 ? sd::detail::tryRunCpuDecodeSpinTasks(nW, spinFn, &wctx)
                                 : (nW <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                                    sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &wctx));
        if (ranSpin) return;
    }
    auto func = PRAGMA_THREADS_FOR { rangeFn(src, dst, start, stop); };
    samediff::Threads::parallel_for(func, 0, len, 1, numThreads);
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static void assignF32ToF16Thunk_(const void* s, void* d, LongType a, LongType b) {
    assignF32ToF16RangeAvx2_(static_cast<const float*>(s), static_cast<uint16_t*>(d), a, b);
}
static void assignF16ToF32Thunk_(const void* s, void* d, LongType a, LongType b) {
    assignF16ToF32RangeAvx2_(static_cast<const uint16_t*>(s), static_cast<float*>(d), a, b);
}
static void assignF32ToBF16Thunk_(const void* s, void* d, LongType a, LongType b) {
    assignF32ToBF16RangeAvx2_(static_cast<const float*>(s), static_cast<uint16_t*>(d), a, b);
}
static void assignBF16ToF32Thunk_(const void* s, void* d, LongType a, LongType b) {
    assignBF16ToF32RangeAvx2_(static_cast<const uint16_t*>(s), static_cast<float*>(d), a, b);
}
static void assignF16ToBF16Thunk_(const void* s, void* d, LongType a, LongType b) {
    assignF16ToBF16RangeAvx2_(static_cast<const uint16_t*>(s), static_cast<uint16_t*>(d), a, b);
}
static void assignBF16ToF16Thunk_(const void* s, void* d, LongType a, LongType b) {
    assignBF16ToF16RangeAvx2_(static_cast<const uint16_t*>(s), static_cast<uint16_t*>(d), a, b);
}
static void assignF32ToU8Thunk_(const void* s, void* d, LongType a, LongType b) {
    assignF32ToU8RangeAvx2_(static_cast<const float*>(s), static_cast<uint8_t*>(d), a, b);
}
static void assignF32ToI8Thunk_(const void* s, void* d, LongType a, LongType b) {
    assignF32ToI8RangeAvx2_(static_cast<const float*>(s), static_cast<int8_t*>(d), a, b);
}
static void assignF32ToI32Thunk_(const void* s, void* d, LongType a, LongType b) {
    assignF32ToI32RangeAvx2_(static_cast<const float*>(s), static_cast<int32_t*>(d), a, b);
}
static void assignU8ToF32Thunk_(const void* s, void* d, LongType a, LongType b) {
    assignU8ToF32RangeAvx2_(static_cast<const uint8_t*>(s), static_cast<float*>(d), a, b);
}
static void assignI8ToF32Thunk_(const void* s, void* d, LongType a, LongType b) {
    assignI8ToF32RangeAvx2_(static_cast<const int8_t*>(s), static_cast<float*>(d), a, b);
}
static void assignI32ToF32Thunk_(const void* s, void* d, LongType a, LongType b) {
    assignI32ToF32RangeAvx2_(static_cast<const int32_t*>(s), static_cast<float*>(d), a, b);
}
static void assignU8ToI32Thunk_(const void* s, void* d, LongType a, LongType b) {
    assignU8ToI32RangeAvx2_(static_cast<const uint8_t*>(s), static_cast<int32_t*>(d), a, b);
}
static void assignI8ToI32Thunk_(const void* s, void* d, LongType a, LongType b) {
    assignI8ToI32RangeAvx2_(static_cast<const int8_t*>(s), static_cast<int32_t*>(d), a, b);
}
#elif defined(__aarch64__)
static void assignF32ToU8Thunk_(const void* s, void* d, LongType a, LongType b) {
    assignF32ToU8RangeNeon_(static_cast<const float*>(s), static_cast<uint8_t*>(d), a, b);
}
static void assignF32ToI8Thunk_(const void* s, void* d, LongType a, LongType b) {
    assignF32ToI8RangeNeon_(static_cast<const float*>(s), static_cast<int8_t*>(d), a, b);
}
static void assignF32ToI32Thunk_(const void* s, void* d, LongType a, LongType b) {
    assignF32ToI32RangeNeon_(static_cast<const float*>(s), static_cast<int32_t*>(d), a, b);
}
static void assignU8ToF32Thunk_(const void* s, void* d, LongType a, LongType b) {
    assignU8ToF32RangeNeon_(static_cast<const uint8_t*>(s), static_cast<float*>(d), a, b);
}
static void assignI8ToF32Thunk_(const void* s, void* d, LongType a, LongType b) {
    assignI8ToF32RangeNeon_(static_cast<const int8_t*>(s), static_cast<float*>(d), a, b);
}
static void assignI32ToF32Thunk_(const void* s, void* d, LongType a, LongType b) {
    assignI32ToF32RangeNeon_(static_cast<const int32_t*>(s), static_cast<float*>(d), a, b);
}
static void assignU8ToI32Thunk_(const void* s, void* d, LongType a, LongType b) {
    assignU8ToI32RangeNeon_(static_cast<const uint8_t*>(s), static_cast<int32_t*>(d), a, b);
}
static void assignI8ToI32Thunk_(const void* s, void* d, LongType a, LongType b) {
    assignI8ToI32RangeNeon_(static_cast<const int8_t*>(s), static_cast<int32_t*>(d), a, b);
}
#endif
#endif

static void assignDispatchWorkImpl_(LongType numItems, LongType len, LongType smallLen, LongType elemDivisor,
                                    LongType fallbackSerialLen, bool useParallelTad,
                                    void (*chunkFn)(void*, LongType, LongType), void* ctx) {
    if (numItems <= 1 || len <= smallLen) {
        if (numItems > 0) chunkFn(ctx, 0, numItems);
        return;
    }
    const sd::LongType envMax = std::max<sd::LongType>(
        1, static_cast<sd::LongType>(sd::Environment::getInstance().maxMasterThreads()));
    const sd::LongType tierCap = (len <= 262144) ? std::min<sd::LongType>(8, envMax) : std::min<sd::LongType>(16, envMax);
    const sd::LongType desired = std::max<sd::LongType>(2, len / elemDivisor);
    const int nW = static_cast<int>(std::min<sd::LongType>(std::min<sd::LongType>(tierCap, desired), numItems));
    bool ranSpin = false;
    if (nW >= 2) {
        struct WorkSpinCtx {
            void (*fn)(void*, LongType, LongType);
            void* ctx;
            sd::LongType total;
            int workers;
        } wctx{chunkFn, ctx, numItems, nW};
        auto spinFn = +[](int tid, void* raw) {
            const auto* c = static_cast<const WorkSpinCtx*>(raw);
            const sd::LongType i0 = (static_cast<sd::LongType>(tid) * c->total) / c->workers;
            const sd::LongType i1 = (static_cast<sd::LongType>(tid + 1) * c->total) / c->workers;
            if (i0 < i1) c->fn(c->ctx, i0, i1);
        };
        ranSpin = (nW <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                      ? sd::detail::tryRunCpuDecodeSpinTasks(nW, spinFn, &wctx)
                      : (nW <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                         sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &wctx));
    }
    if (!ranSpin) {
        if (fallbackSerialLen > 0 && len <= fallbackSerialLen) {
            chunkFn(ctx, 0, numItems);
        } else {
            auto parFn = PRAGMA_THREADS_FOR { chunkFn(ctx, start, stop); };
            if (useParallelTad) {
                samediff::Threads::parallel_tad(parFn, 0, numItems, 1, std::max<sd::LongType>(1, nW));
            } else {
                samediff::Threads::parallel_for(parFn, 0, numItems, 1, std::max<sd::LongType>(1, nW));
            }
        }
    }
}

template <typename X, typename Z>
static void assignImpl_(NDArray* source, NDArray* target) {
    auto xBuffer = source->bufferAsT<X>();
    auto zBuffer = target->bufferAsT<Z>();

    auto xShapeInfo = source->shapeInfo();
    auto zShapeInfo = target->shapeInfo();

    const int xRank = shape::rank(xShapeInfo);
    const int zRank = shape::rank(zShapeInfo);
    const sd::LongType* xShape = shape::shapeOf(xShapeInfo);
    const sd::LongType* zShape = shape::shapeOf(zShapeInfo);
    const sd::LongType* xStride = shape::stride(xShapeInfo);
    const sd::LongType* zStride = shape::stride(zShapeInfo);
    const sd::LongType len = target->lengthOf();

    // Packed C-order (row-major) check using shape::isDenseRowMajor, which ignores
    // size-1 normalized strides (e.g. [1, 7, 1024] with stride [1, 1024, 1]).
    if (shape::isDenseRowMajor(xShapeInfo) && shape::isDenseRowMajor(zShapeInfo)) {
        if constexpr (std::is_same<X, Z>::value) {
            if (len > 0) assignDenseMemcpy_(xBuffer, zBuffer, static_cast<size_t>(len) * sizeof(X));
            return;
        }
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        if constexpr (std::is_same<X, float>::value && std::is_same<Z, float16>::value) {
            if (len >= 8 && assignHasAvx2F16c_()) {
                dispatchAssignRangeImpl_(len, assignF32ToF16Thunk_, xBuffer, zBuffer);
                return;
            }
        } else if constexpr (std::is_same<X, float16>::value && std::is_same<Z, float>::value) {
            if (len >= 8 && assignHasAvx2F16c_()) {
                dispatchAssignRangeImpl_(len, assignF16ToF32Thunk_, xBuffer, zBuffer);
                return;
            }
        } else if constexpr (std::is_same<X, float>::value && std::is_same<Z, bfloat16>::value) {
            if (len >= 8 && assignHasAvx2_()) {
                dispatchAssignRangeImpl_(len, assignF32ToBF16Thunk_, xBuffer, zBuffer);
                return;
            }
        } else if constexpr (std::is_same<X, bfloat16>::value && std::is_same<Z, float>::value) {
            if (len >= 8 && assignHasAvx2_()) {
                dispatchAssignRangeImpl_(len, assignBF16ToF32Thunk_, xBuffer, zBuffer);
                return;
            }
        } else if constexpr (std::is_same<X, float16>::value && std::is_same<Z, bfloat16>::value) {
            if (len >= 16 && assignHasAvx2F16c_()) {
                dispatchAssignRangeImpl_(len, assignF16ToBF16Thunk_, xBuffer, zBuffer);
                return;
            }
        } else if constexpr (std::is_same<X, bfloat16>::value && std::is_same<Z, float16>::value) {
            if (len >= 16 && assignHasAvx2F16c_()) {
                dispatchAssignRangeImpl_(len, assignBF16ToF16Thunk_, xBuffer, zBuffer);
                return;
            }
        } else if constexpr (std::is_same<X, float>::value && std::is_same<Z, uint8_t>::value) {
            if (len >= 16 && assignHasAvx2_() && static_cast<const void*>(xBuffer) != static_cast<const void*>(zBuffer)) {
                dispatchAssignRangeImpl_(len, assignF32ToU8Thunk_, xBuffer, zBuffer);
                return;
            }
        } else if constexpr (std::is_same<X, float>::value && std::is_same<Z, int8_t>::value) {
            if (len >= 16 && assignHasAvx2_() && static_cast<const void*>(xBuffer) != static_cast<const void*>(zBuffer)) {
                dispatchAssignRangeImpl_(len, assignF32ToI8Thunk_, xBuffer, zBuffer);
                return;
            }
        } else if constexpr (std::is_same<X, float>::value && std::is_same<Z, int32_t>::value) {
            if (len >= 16 && assignHasAvx2_() && static_cast<const void*>(xBuffer) != static_cast<const void*>(zBuffer)) {
                dispatchAssignRangeImpl_(len, assignF32ToI32Thunk_, xBuffer, zBuffer);
                return;
            }
        } else if constexpr (std::is_same<X, uint8_t>::value && std::is_same<Z, float>::value) {
            if (len >= 8 && assignHasAvx2_() && static_cast<const void*>(xBuffer) != static_cast<const void*>(zBuffer)) {
                dispatchAssignRangeImpl_(len, assignU8ToF32Thunk_, xBuffer, zBuffer);
                return;
            }
        } else if constexpr (std::is_same<X, int8_t>::value && std::is_same<Z, float>::value) {
            if (len >= 8 && assignHasAvx2_() && static_cast<const void*>(xBuffer) != static_cast<const void*>(zBuffer)) {
                dispatchAssignRangeImpl_(len, assignI8ToF32Thunk_, xBuffer, zBuffer);
                return;
            }
        } else if constexpr (std::is_same<X, int32_t>::value && std::is_same<Z, float>::value) {
            if (len >= 8 && assignHasAvx2_() && static_cast<const void*>(xBuffer) != static_cast<const void*>(zBuffer)) {
                dispatchAssignRangeImpl_(len, assignI32ToF32Thunk_, xBuffer, zBuffer);
                return;
            }
        } else if constexpr (std::is_same<X, uint8_t>::value && std::is_same<Z, int32_t>::value) {
            if (len >= 8 && assignHasAvx2_() && static_cast<const void*>(xBuffer) != static_cast<const void*>(zBuffer)) {
                dispatchAssignRangeImpl_(len, assignU8ToI32Thunk_, xBuffer, zBuffer);
                return;
            }
        } else if constexpr (std::is_same<X, int8_t>::value && std::is_same<Z, int32_t>::value) {
            if (len >= 8 && assignHasAvx2_() && static_cast<const void*>(xBuffer) != static_cast<const void*>(zBuffer)) {
                dispatchAssignRangeImpl_(len, assignI8ToI32Thunk_, xBuffer, zBuffer);
                return;
            }
        }
#elif defined(__aarch64__)
        if constexpr (std::is_same<X, float>::value && std::is_same<Z, uint8_t>::value) {
            if (len >= 16 && static_cast<const void*>(xBuffer) != static_cast<const void*>(zBuffer)) {
                dispatchAssignRangeImpl_(len, assignF32ToU8Thunk_, xBuffer, zBuffer);
                return;
            }
        } else if constexpr (std::is_same<X, float>::value && std::is_same<Z, int8_t>::value) {
            if (len >= 16 && static_cast<const void*>(xBuffer) != static_cast<const void*>(zBuffer)) {
                dispatchAssignRangeImpl_(len, assignF32ToI8Thunk_, xBuffer, zBuffer);
                return;
            }
        } else if constexpr (std::is_same<X, float>::value && std::is_same<Z, int32_t>::value) {
            if (len >= 16 && static_cast<const void*>(xBuffer) != static_cast<const void*>(zBuffer)) {
                dispatchAssignRangeImpl_(len, assignF32ToI32Thunk_, xBuffer, zBuffer);
                return;
            }
        } else if constexpr (std::is_same<X, uint8_t>::value && std::is_same<Z, float>::value) {
            if (len >= 16 && static_cast<const void*>(xBuffer) != static_cast<const void*>(zBuffer)) {
                dispatchAssignRangeImpl_(len, assignU8ToF32Thunk_, xBuffer, zBuffer);
                return;
            }
        } else if constexpr (std::is_same<X, int8_t>::value && std::is_same<Z, float>::value) {
            if (len >= 16 && static_cast<const void*>(xBuffer) != static_cast<const void*>(zBuffer)) {
                dispatchAssignRangeImpl_(len, assignI8ToF32Thunk_, xBuffer, zBuffer);
                return;
            }
        } else if constexpr (std::is_same<X, int32_t>::value && std::is_same<Z, float>::value) {
            if (len >= 16 && static_cast<const void*>(xBuffer) != static_cast<const void*>(zBuffer)) {
                dispatchAssignRangeImpl_(len, assignI32ToF32Thunk_, xBuffer, zBuffer);
                return;
            }
        } else if constexpr (std::is_same<X, uint8_t>::value && std::is_same<Z, int32_t>::value) {
            if (len >= 16 && static_cast<const void*>(xBuffer) != static_cast<const void*>(zBuffer)) {
                dispatchAssignRangeImpl_(len, assignU8ToI32Thunk_, xBuffer, zBuffer);
                return;
            }
        } else if constexpr (std::is_same<X, int8_t>::value && std::is_same<Z, int32_t>::value) {
            if (len >= 16 && static_cast<const void*>(xBuffer) != static_cast<const void*>(zBuffer)) {
                dispatchAssignRangeImpl_(len, assignI8ToI32Thunk_, xBuffer, zBuffer);
                return;
            }
        }
#endif
        if (len <= 16384) {
            for (sd::LongType i = 0; i < len; ++i) {
                zBuffer[i] = sd::sd_cast<X, Z>(xBuffer[i]);
            }
            return;
        }
        // Include the template definition so same-type/FP8 casts do not depend
        // on the narrower generated cross-type instantiation matrix.
        SpecialTypeConverter::convertGeneric<X, Z>(nullptr, xBuffer, len, zBuffer);
        return;
    }

    // Inner-contiguous same-shape views (e.g. cast(strided_slice(...)) with stride[-1] == 1):
    // process entire contiguous trailing rows with AVX2/F16C without per-element INDEX2COORDS.
    if (xRank == zRank && xRank >= 2 && xShape[xRank - 1] >= 8 &&
        xStride[xRank - 1] == 1 && zStride[zRank - 1] == 1) {
        bool sameShape = true;
        for (int d = 0; d < xRank; ++d) {
            if (xShape[d] != zShape[d]) { sameShape = false; break; }
        }
        if (sameShape) {
            const sd::LongType innerLen = xShape[xRank - 1];
            const sd::LongType numRows = len / innerLen;
            const int outerRank = xRank - 1;
            struct RowCtx {
                const X* xBuffer;
                Z* zBuffer;
                const sd::LongType* xShape;
                const sd::LongType* xStride;
                const sd::LongType* zStride;
                sd::LongType innerLen;
                int outerRank;
            } rctx{xBuffer, zBuffer, xShape, xStride, zStride, innerLen, outerRank};
            auto rowChunkFn = +[](void* raw, sd::LongType start, sd::LongType stop) {
                const auto* c = static_cast<const RowCtx*>(raw);
                sd::LongType coords[SD_MAX_RANK];
                for (auto row = start; row < stop; ++row) {
                    INDEX2COORDS(row, c->outerRank, c->xShape, coords);
                    sd::LongType xOff = 0, zOff = 0;
                    for (int d = 0; d < c->outerRank; ++d) {
                        xOff += coords[d] * c->xStride[d];
                        zOff += coords[d] * c->zStride[d];
                    }
                    assignContiguousChunk_<X, Z>(c->xBuffer + xOff, c->zBuffer + zOff, c->innerLen);
                }
            };
            assignDispatchWorkImpl_(numRows, len, 8192, 8192, 32768, true, rowChunkFn, &rctx);
            return;
        }
    }

    struct GenCtx {
        const X* xBuffer;
        Z* zBuffer;
        const sd::LongType* xShape;
        const sd::LongType* zShape;
        const sd::LongType* xStride;
        const sd::LongType* zStride;
        int xRank;
        int zRank;
    } gctx{xBuffer, zBuffer, xShape, zShape, xStride, zStride, xRank, zRank};
    auto genChunkFn = +[](void* raw, sd::LongType start, sd::LongType stop) {
        const auto* c = static_cast<const GenCtx*>(raw);
        for (auto i = start; i < stop; i++) {
            sd::LongType xCoords[SD_MAX_RANK], zCoords[SD_MAX_RANK];
            sd::LongType xOffset, zOffset;

            INDEX2COORDS(i, c->zRank, c->zShape, zCoords);
            INDEX2COORDS(i, c->xRank, c->xShape, xCoords);
            COORDS2INDEX(c->xRank, c->xStride, xCoords, xOffset);
            COORDS2INDEX(c->zRank, c->zStride, zCoords, zOffset);

            c->zBuffer[zOffset] = sd::sd_cast<X, Z>(c->xBuffer[xOffset]);
        }
    };
    assignDispatchWorkImpl_(len, len, 4096, 4096, 0, false, genChunkFn, &gctx);
}

template <typename X>
static void assignToFloat8E4M3_(NDArray* source, NDArray* target) {
    assignImpl_<X, float8>(source, target);
}

template <typename X>
static void assignToFloat8E5M2_(NDArray* source, NDArray* target) {
    assignImpl_<X, float8_e5m2>(source, target);
}

template <typename Z>
static void assignFromFloat8E4M3_(NDArray* source, NDArray* target) {
    assignImpl_<float8, Z>(source, target);
}

template <typename Z>
static void assignFromFloat8E5M2_(NDArray* source, NDArray* target) {
    assignImpl_<float8_e5m2, Z>(source, target);
}

static bool assignFp8_(DataType xType, DataType zType, NDArray* source, NDArray* target) {
    if (zType == DataType::FLOAT8) {
        if (xType == DataType::FLOAT8) {
            assignImpl_<float8, float8>(source, target);
        } else if (xType == DataType::FLOAT8_E5M2) {
            assignImpl_<float8_e5m2, float8>(source, target);
        } else {
            BUILD_SINGLE_SELECTOR(xType, assignToFloat8E4M3_, (source, target), SD_COMMON_TYPES);
        }
        return true;
    }

    if (zType == DataType::FLOAT8_E5M2) {
        if (xType == DataType::FLOAT8) {
            assignImpl_<float8, float8_e5m2>(source, target);
        } else if (xType == DataType::FLOAT8_E5M2) {
            assignImpl_<float8_e5m2, float8_e5m2>(source, target);
        } else {
            BUILD_SINGLE_SELECTOR(xType, assignToFloat8E5M2_, (source, target), SD_COMMON_TYPES);
        }
        return true;
    }

    if (xType == DataType::FLOAT8) {
        BUILD_SINGLE_SELECTOR(zType, assignFromFloat8E4M3_, (source, target), SD_COMMON_TYPES);
        return true;
    }

    if (xType == DataType::FLOAT8_E5M2) {
        BUILD_SINGLE_SELECTOR(zType, assignFromFloat8E5M2_, (source, target), SD_COMMON_TYPES);
        return true;
    }

    return false;
}

void assign(sd::LaunchContext* context, sd::NDArray* target, sd::NDArray* source) {
    if (target->lengthOf() != source->lengthOf()) {
        std::string errorMsg = "assign helper: Source and target arrays must have the same length. ";
        errorMsg += "Source shape: " + ShapeUtils::shapeAsString(source) + ", ";
        errorMsg += "Target shape: " + ShapeUtils::shapeAsString(target) + ", ";
        errorMsg += "Source datatype: " + DataTypeUtils::asString(source->dataType()) + ", ";
        errorMsg += "Target datatype: " + DataTypeUtils::asString(target->dataType());
        THROW_EXCEPTION(errorMsg.c_str());
    }

    NDArray::prepareSpecialUse({target}, {source});

    auto xType = source->dataType();
    auto zType = target->dataType();

    // FP8 conversion is deliberately scoped to cast/assign. Keeping FP8 out of
    // SD_COMMON_TYPES avoids instantiating every operation for both encodings.
    if (!assignFp8_(xType, zType, source, target)) {
        BUILD_DOUBLE_SELECTOR(xType, zType, assignImpl_, (source, target), SD_COMMON_TYPES, SD_COMMON_TYPES);
    }

    NDArray::registerSpecialUse({target}, {source});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
