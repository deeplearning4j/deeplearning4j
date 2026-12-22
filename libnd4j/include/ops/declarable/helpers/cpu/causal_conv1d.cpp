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
#include <execution/Threads.h>
#include <graph/DspDiagnostics.h>
#include <math/templatemath.h>
#include <ops/op_types.h>
#include <ops/declarable/helpers/causal_conv1d.h>
#include <ops/declarable/helpers/reproducible_math.h>
#include <system/Environment.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <type_traits>
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#include <helpers/cpu/x86_cpu_features.h>
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace sd {
namespace detail {
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

// Register-only IEEE-754 non-contracting helpers: bit-for-bit identical to
// reproducible::* without spilling every float op to a volatile stack slot.
template <typename AccT>
static SD_INLINE AccT convMul(AccT a, AccT b) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    if constexpr (std::is_same<AccT, float>::value || std::is_same<AccT, double>::value) {
        AccT r = a * b;
        asm("" : "+x"(r));
        return r;
    }
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__aarch64__)
    if constexpr (std::is_same<AccT, float>::value || std::is_same<AccT, double>::value) {
        AccT r = a * b;
        asm("" : "+w"(r));
        return r;
    }
#endif
    return reproducible::multiply<AccT>(a, b);
}

template <typename AccT>
static SD_INLINE AccT convAdd(AccT a, AccT b) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    if constexpr (std::is_same<AccT, float>::value || std::is_same<AccT, double>::value) {
        AccT r = a + b;
        asm("" : "+x"(r));
        return r;
    }
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__aarch64__)
    if constexpr (std::is_same<AccT, float>::value || std::is_same<AccT, double>::value) {
        AccT r = a + b;
        asm("" : "+w"(r));
        return r;
    }
#endif
    return reproducible::add<AccT>(a, b);
}

template <typename AccT>
static SD_INLINE AccT convSub(AccT a, AccT b) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    if constexpr (std::is_same<AccT, float>::value || std::is_same<AccT, double>::value) {
        AccT r = a - b;
        asm("" : "+x"(r));
        return r;
    }
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__aarch64__)
    if constexpr (std::is_same<AccT, float>::value || std::is_same<AccT, double>::value) {
        AccT r = a - b;
        asm("" : "+w"(r));
        return r;
    }
#endif
    return reproducible::subtract<AccT>(a, b);
}

template <typename AccT>
static SD_INLINE AccT convDiv(AccT a, AccT b) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    if constexpr (std::is_same<AccT, float>::value || std::is_same<AccT, double>::value) {
        AccT r = a / b;
        asm("" : "+x"(r));
        return r;
    }
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__aarch64__)
    if constexpr (std::is_same<AccT, float>::value || std::is_same<AccT, double>::value) {
        AccT r = a / b;
        asm("" : "+w"(r));
        return r;
    }
#endif
    return reproducible::divide<AccT>(a, b);
}

template <typename AccT>
static SD_INLINE AccT convFastExp(AccT value) {
    if (sd::math::sd_isnan<AccT>(value)) return value;
    const AccT maxExp = static_cast<AccT>(88);
    const AccT minExp = static_cast<AccT>(-88);
    const AccT clamped = value > maxExp ? maxExp : (value < minExp ? minExp : value);
    const AccT log2e = static_cast<AccT>(sd::math::kernel::kLog2E);
    const AccT ln2 = static_cast<AccT>(sd::math::kernel::kLn2);
    const AccT scaled = convMul<AccT>(clamped, log2e);
    const AccT bias = scaled >= static_cast<AccT>(0)
        ? static_cast<AccT>(0.5L) : static_cast<AccT>(-0.5L);
    const int exponent = static_cast<int>(convAdd<AccT>(scaled, bias));
    const AccT reduced = convSub<AccT>(
        clamped, convMul<AccT>(static_cast<AccT>(exponent), ln2));

    constexpr auto c = sd::math::kernel::kExpCoefficients;
    AccT polynomial;
    if constexpr (std::is_same<AccT, double>::value) {
        polynomial = static_cast<AccT>(c[18]);
        polynomial = convAdd<AccT>(static_cast<AccT>(c[17]), convMul<AccT>(reduced, polynomial));
        polynomial = convAdd<AccT>(static_cast<AccT>(c[16]), convMul<AccT>(reduced, polynomial));
        polynomial = convAdd<AccT>(static_cast<AccT>(c[15]), convMul<AccT>(reduced, polynomial));
        polynomial = convAdd<AccT>(static_cast<AccT>(c[14]), convMul<AccT>(reduced, polynomial));
        polynomial = convAdd<AccT>(static_cast<AccT>(c[13]), convMul<AccT>(reduced, polynomial));
        polynomial = convAdd<AccT>(static_cast<AccT>(c[12]), convMul<AccT>(reduced, polynomial));
        polynomial = convAdd<AccT>(static_cast<AccT>(c[11]), convMul<AccT>(reduced, polynomial));
        polynomial = convAdd<AccT>(static_cast<AccT>(c[10]), convMul<AccT>(reduced, polynomial));
        polynomial = convAdd<AccT>(static_cast<AccT>(c[9]), convMul<AccT>(reduced, polynomial));
    } else {
        polynomial = static_cast<AccT>(c[9]);
    }
    polynomial = convAdd<AccT>(static_cast<AccT>(c[8]), convMul<AccT>(reduced, polynomial));
    polynomial = convAdd<AccT>(static_cast<AccT>(c[7]), convMul<AccT>(reduced, polynomial));
    polynomial = convAdd<AccT>(static_cast<AccT>(c[6]), convMul<AccT>(reduced, polynomial));
    polynomial = convAdd<AccT>(static_cast<AccT>(c[5]), convMul<AccT>(reduced, polynomial));
    polynomial = convAdd<AccT>(static_cast<AccT>(c[4]), convMul<AccT>(reduced, polynomial));
    polynomial = convAdd<AccT>(static_cast<AccT>(c[3]), convMul<AccT>(reduced, polynomial));
    polynomial = convAdd<AccT>(static_cast<AccT>(c[2]), convMul<AccT>(reduced, polynomial));
    polynomial = convAdd<AccT>(static_cast<AccT>(c[1]), convMul<AccT>(reduced, polynomial));
    polynomial = convAdd<AccT>(static_cast<AccT>(c[0]), convMul<AccT>(reduced, polynomial));
    return convMul<AccT>(polynomial, reproducible::exactPowerOfTwo<AccT>(exponent));
}

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
static constexpr int CONV_AVX2_MAX_K = 8;

__attribute__((target("avx2")))
static SD_INLINE __m256 convFastExpAvx2(__m256 value) {
    const __m256 isNan = _mm256_cmp_ps(value, value, _CMP_UNORD_Q);
    const __m256 maxExp = _mm256_set1_ps(88.0f);
    const __m256 minExp = _mm256_set1_ps(-88.0f);
    const __m256 gtMax = _mm256_cmp_ps(value, maxExp, _CMP_GT_OQ);
    const __m256 ltMin = _mm256_cmp_ps(value, minExp, _CMP_LT_OQ);
    const __m256 clamped = _mm256_blendv_ps(_mm256_blendv_ps(value, minExp, ltMin), maxExp, gtMax);

    const __m256 log2e = _mm256_set1_ps(static_cast<float>(sd::math::kernel::kLog2E));
    const __m256 ln2 = _mm256_set1_ps(static_cast<float>(sd::math::kernel::kLn2));
    __m256 scaled = _mm256_mul_ps(clamped, log2e);
    asm("" : "+x"(scaled));
    const __m256 geZero = _mm256_cmp_ps(scaled, _mm256_setzero_ps(), _CMP_GE_OQ);
    const __m256 bias = _mm256_blendv_ps(_mm256_set1_ps(-0.5f), _mm256_set1_ps(0.5f), geZero);
    __m256 scaledBias = _mm256_add_ps(scaled, bias);
    asm("" : "+x"(scaledBias));
    const __m256i expI = _mm256_cvttps_epi32(scaledBias);
    const __m256 expF = _mm256_cvtepi32_ps(expI);
    __m256 expLn2 = _mm256_mul_ps(expF, ln2);
    asm("" : "+x"(expLn2));
    __m256 reduced = _mm256_sub_ps(clamped, expLn2);
    asm("" : "+x"(reduced));

    constexpr auto c = sd::math::kernel::kExpCoefficients;
    __m256 poly = _mm256_set1_ps(static_cast<float>(c[9]));
    for (int ci = 8; ci >= 0; --ci) {
        __m256 prod = _mm256_mul_ps(reduced, poly);
        asm("" : "+x"(prod));
        poly = _mm256_add_ps(_mm256_set1_ps(static_cast<float>(c[ci])), prod);
        asm("" : "+x"(poly));
    }

    const __m256i normalMask = _mm256_cmpgt_epi32(expI, _mm256_set1_epi32(-127));
    const __m256i normalBits = _mm256_slli_epi32(_mm256_add_epi32(expI, _mm256_set1_epi32(127)), 23);
    const __m256i subBits = _mm256_sllv_epi32(_mm256_set1_epi32(1), _mm256_add_epi32(expI, _mm256_set1_epi32(149)));
    const __m256 pow2 = _mm256_castsi256_ps(_mm256_blendv_epi8(subBits, normalBits, normalMask));

    __m256 res = _mm256_mul_ps(poly, pow2);
    asm("" : "+x"(res));
    return _mm256_blendv_ps(res, value, isNan);
}

// Paired 2-vector 0-ULP bit-exact AVX2 exp (target("avx2") without "fma", so separate mul+add is
// guaranteed by ISA): executes two independent 10-term Horner chains simultaneously on dual FP pipes.
__attribute__((target("avx2")))
static SD_INLINE void convFastExpAvx2Pair_(__m256 v0, __m256 v1, __m256& out0, __m256& out1) {
    const __m256 isNan0 = _mm256_cmp_ps(v0, v0, _CMP_UNORD_Q);
    const __m256 isNan1 = _mm256_cmp_ps(v1, v1, _CMP_UNORD_Q);
    const __m256 maxExp = _mm256_set1_ps(88.0f);
    const __m256 minExp = _mm256_set1_ps(-88.0f);
    const __m256 c0 = _mm256_blendv_ps(_mm256_blendv_ps(v0, minExp, _mm256_cmp_ps(v0, minExp, _CMP_LT_OQ)),
                                       maxExp, _mm256_cmp_ps(v0, maxExp, _CMP_GT_OQ));
    const __m256 c1 = _mm256_blendv_ps(_mm256_blendv_ps(v1, minExp, _mm256_cmp_ps(v1, minExp, _CMP_LT_OQ)),
                                       maxExp, _mm256_cmp_ps(v1, maxExp, _CMP_GT_OQ));

    const __m256 log2e = _mm256_set1_ps(static_cast<float>(sd::math::kernel::kLog2E));
    const __m256 ln2 = _mm256_set1_ps(static_cast<float>(sd::math::kernel::kLn2));
    const __m256 zero = _mm256_setzero_ps();
    const __m256 halfP = _mm256_set1_ps(0.5f);
    const __m256 halfN = _mm256_set1_ps(-0.5f);

    const __m256 scaled0 = _mm256_mul_ps(c0, log2e);
    const __m256 scaled1 = _mm256_mul_ps(c1, log2e);
    const __m256 bias0 = _mm256_blendv_ps(halfN, halfP, _mm256_cmp_ps(scaled0, zero, _CMP_GE_OQ));
    const __m256 bias1 = _mm256_blendv_ps(halfN, halfP, _mm256_cmp_ps(scaled1, zero, _CMP_GE_OQ));
    const __m256i expI0 = _mm256_cvttps_epi32(_mm256_add_ps(scaled0, bias0));
    const __m256i expI1 = _mm256_cvttps_epi32(_mm256_add_ps(scaled1, bias1));
    const __m256 red0 = _mm256_sub_ps(c0, _mm256_mul_ps(_mm256_cvtepi32_ps(expI0), ln2));
    const __m256 red1 = _mm256_sub_ps(c1, _mm256_mul_ps(_mm256_cvtepi32_ps(expI1), ln2));

    constexpr auto c = sd::math::kernel::kExpCoefficients;
    __m256 p0 = _mm256_set1_ps(static_cast<float>(c[9]));
    __m256 p1 = p0;
    for (int ci = 8; ci >= 0; --ci) {
        const __m256 vc = _mm256_set1_ps(static_cast<float>(c[ci]));
        p0 = _mm256_add_ps(vc, _mm256_mul_ps(red0, p0));
        p1 = _mm256_add_ps(vc, _mm256_mul_ps(red1, p1));
    }

    const __m256i iM127 = _mm256_set1_epi32(-127);
    const __m256i i127 = _mm256_set1_epi32(127);
    const __m256i i149 = _mm256_set1_epi32(149);
    const __m256i i1 = _mm256_set1_epi32(1);
    const __m256 pow0 = _mm256_castsi256_ps(_mm256_blendv_epi8(
        _mm256_sllv_epi32(i1, _mm256_add_epi32(expI0, i149)),
        _mm256_slli_epi32(_mm256_add_epi32(expI0, i127), 23),
        _mm256_cmpgt_epi32(expI0, iM127)));
    const __m256 pow1 = _mm256_castsi256_ps(_mm256_blendv_epi8(
        _mm256_sllv_epi32(i1, _mm256_add_epi32(expI1, i149)),
        _mm256_slli_epi32(_mm256_add_epi32(expI1, i127), 23),
        _mm256_cmpgt_epi32(expI1, iM127)));

    out0 = _mm256_blendv_ps(_mm256_mul_ps(p0, pow0), v0, isNan0);
    out1 = _mm256_blendv_ps(_mm256_mul_ps(p1, pow1), v1, isNan1);
}

template <typename T>
static inline __attribute__((always_inline, target("avx2,f16c"))) __m256 convLoad8F16c_(const T* ptr) {
    if constexpr (std::is_same<T, float>::value) {
        return _mm256_loadu_ps(ptr);
    } else if constexpr (std::is_same<T, float16>::value) {
        return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr)));
    } else {
        alignas(32) float tmp[8];
        for (int j = 0; j < 8; ++j) tmp[j] = static_cast<float>(ptr[j]);
        return _mm256_load_ps(tmp);
    }
}

template <typename T>
static inline __attribute__((always_inline, target("avx2,f16c"))) void convStore8F16c_(T* ptr, __m256 v) {
    if constexpr (std::is_same<T, float>::value) {
        _mm256_storeu_ps(ptr, v);
    } else if constexpr (std::is_same<T, float16>::value) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(ptr),
                         _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    } else {
        alignas(32) float tmp[8];
        _mm256_store_ps(tmp, v);
        for (int j = 0; j < 8; ++j) ptr[j] = static_cast<T>(tmp[j]);
    }
}

// In-register 8x4 uint16_t transpose -> 4 F32 AVX2 vectors in reversed tap order (t3, t2, t1, t0).
// Eliminates 32 scalar loads + 32 scalar stack stores + 4 STL-forwarding loads per 8 channels.
__attribute__((target("avx2,f16c")))
static SD_INLINE void convLoadWeights8x4RevF16c_(const uint16_t* wU16,
                                                 __m256& vw0, __m256& vw1, __m256& vw2, __m256& vw3) {
    const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wU16));
    const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wU16 + 16));
    const __m256i shuf = _mm256_setr_epi8(
        6, 7, 14, 15, 4, 5, 12, 13, 2, 3, 10, 11, 0, 1, 8, 9,
        6, 7, 14, 15, 4, 5, 12, 13, 2, 3, 10, 11, 0, 1, 8, 9);
    const __m256i s0 = _mm256_shuffle_epi8(r0, shuf);
    const __m256i s1 = _mm256_shuffle_epi8(r1, shuf);
    const __m256i p0 = _mm256_permute2x128_si256(s0, s1, 0x20);
    const __m256i p1 = _mm256_permute2x128_si256(s0, s1, 0x31);
    const __m256i t32 = _mm256_permute4x64_epi64(_mm256_unpacklo_epi32(p0, p1), 0xD8);
    const __m256i t10 = _mm256_permute4x64_epi64(_mm256_unpackhi_epi32(p0, p1), 0xD8);
    vw0 = _mm256_cvtph_ps(_mm256_castsi256_si128(t32));
    vw1 = _mm256_cvtph_ps(_mm256_extracti128_si256(t32, 1));
    vw2 = _mm256_cvtph_ps(_mm256_castsi256_si128(t10));
    vw3 = _mm256_cvtph_ps(_mm256_extracti128_si256(t10, 1));
}

// In-register 8x3 contiguous uint16_t (48B) de-interleave into s0, s1, s2 (each 8x uint16_t).
__attribute__((target("avx2,f16c")))
static SD_INLINE void convLoadState8x3U16_(const uint16_t* sPtr,
                                           __m128i& s0, __m128i& s1, __m128i& s2) {
    const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sPtr));
    const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sPtr + 8));
    const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sPtr + 16));
    const __m128i m0_0 = _mm_setr_epi8(0, 1, 6, 7, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i m0_1 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, 2, 3, 8, 9, 14, 15, -1, -1, -1, -1);
    const __m128i m0_2 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 4, 5, 10, 11);
    const __m128i m1_0 = _mm_setr_epi8(2, 3, 8, 9, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i m1_1 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, 4, 5, 10, 11, -1, -1, -1, -1, -1, -1);
    const __m128i m1_2 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 6, 7, 12, 13);
    const __m128i m2_0 = _mm_setr_epi8(4, 5, 10, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i m2_1 = _mm_setr_epi8(-1, -1, -1, -1, 0, 1, 6, 7, 12, 13, -1, -1, -1, -1, -1, -1);
    const __m128i m2_2 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 3, 8, 9, 14, 15);
    s0 = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(v0, m0_0), _mm_shuffle_epi8(v1, m0_1)), _mm_shuffle_epi8(v2, m0_2));
    s1 = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(v0, m1_0), _mm_shuffle_epi8(v1, m1_1)), _mm_shuffle_epi8(v2, m1_2));
    s2 = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(v0, m2_0), _mm_shuffle_epi8(v1, m2_1)), _mm_shuffle_epi8(v2, m2_2));
}

// In-register interleave of 3 vectors (a, b, c each 8x uint16_t) into 3x16B contiguous 8x3 state.
__attribute__((target("avx2,f16c")))
static SD_INLINE void convPackState8x3U16_(__m128i a, __m128i b, __m128i c,
                                           __m128i& out0, __m128i& out1, __m128i& out2) {
    const __m128i p0_a = _mm_setr_epi8(0, 1, -1, -1, -1, -1, 2, 3, -1, -1, -1, -1, 4, 5, -1, -1);
    const __m128i p0_b = _mm_setr_epi8(-1, -1, 0, 1, -1, -1, -1, -1, 2, 3, -1, -1, -1, -1, 4, 5);
    const __m128i p0_c = _mm_setr_epi8(-1, -1, -1, -1, 0, 1, -1, -1, -1, -1, 2, 3, -1, -1, -1, -1);
    const __m128i p1_a = _mm_setr_epi8(-1, -1, 6, 7, -1, -1, -1, -1, 8, 9, -1, -1, -1, -1, 10, 11);
    const __m128i p1_b = _mm_setr_epi8(-1, -1, -1, -1, 6, 7, -1, -1, -1, -1, 8, 9, -1, -1, -1, -1);
    const __m128i p1_c = _mm_setr_epi8(4, 5, -1, -1, -1, -1, 6, 7, -1, -1, -1, -1, 8, 9, -1, -1);
    const __m128i p2_a = _mm_setr_epi8(-1, -1, -1, -1, 12, 13, -1, -1, -1, -1, 14, 15, -1, -1, -1, -1);
    const __m128i p2_b = _mm_setr_epi8(10, 11, -1, -1, -1, -1, 12, 13, -1, -1, -1, -1, 14, 15, -1, -1);
    const __m128i p2_c = _mm_setr_epi8(-1, -1, 10, 11, -1, -1, -1, -1, 12, 13, -1, -1, -1, -1, 14, 15);
    out0 = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(a, p0_a), _mm_shuffle_epi8(b, p0_b)), _mm_shuffle_epi8(c, p0_c));
    out1 = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(a, p1_a), _mm_shuffle_epi8(b, p1_b)), _mm_shuffle_epi8(c, p1_c));
    out2 = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(a, p2_a), _mm_shuffle_epi8(b, p2_b)), _mm_shuffle_epi8(c, p2_c));
}

template <typename X, typename W, typename S>
__attribute__((target("avx2,f16c")))
static void causalConv1dAvx2F16cRange_(LongType blkStart, LongType blkStop, LongType numBlocksPerBatch,
                                       LongType L, LongType D, LongType K, LongType effectiveLen,
                                       const X* xBuf, const W* wBuf, const X* bBuf,
                                       const S* sInBuf, X* outBuf, S* sOutBuf,
                                       S* prefixBase, LongType prefixW, int activation,
                                       LongType xS0, LongType xS1,
                                       LongType wChanStride, LongType wDimStride,
                                       LongType oS0, LongType oS1,
                                       LongType soS0, LongType soS1, LongType soS2,
                                       LongType siS0, LongType siS1, LongType siS2,
                                       LongType pS0, LongType pS1, LongType pS2, LongType pS3) {
    const __m256 zero = _mm256_setzero_ps();
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 signMask = _mm256_set1_ps(-0.0f);

    for (LongType blk = blkStart; blk < blkStop; ++blk) {
        const LongType b = blk / numBlocksPerBatch;
        const LongType d0 = (blk % numBlocksPerBatch) * 8;

        if (d0 + 8 <= D) {
            if constexpr (std::is_same<X, float16>::value && std::is_same<W, float16>::value &&
                          std::is_same<S, float16>::value) {
                if (L == 1 && effectiveLen == 1 && K == 4 && sInBuf != nullptr &&
                    wChanStride == 4 && wDimStride == 1 && siS2 == 1 && soS2 == 1 &&
                    (prefixBase == nullptr || pS3 == 1)) {
                    if (activation == 1 && blk + 1 < blkStop && d0 + 16 <= D &&
                        ((blk + 1) / numBlocksPerBatch) == b) {
                        const auto* wU16A = reinterpret_cast<const uint16_t*>(wBuf) + d0 * 4;
                        __m256 vwA0, vwA1, vwA2, vwA3, vwB0, vwB1, vwB2, vwB3;
                        convLoadWeights8x4RevF16c_(wU16A, vwA0, vwA1, vwA2, vwA3);
                        convLoadWeights8x4RevF16c_(wU16A + 32, vwB0, vwB1, vwB2, vwB3);

                        const auto* sInU16 = reinterpret_cast<const uint16_t*>(sInBuf + b * siS0);
                        __m128i sA0, sA1, sA2, sB0, sB1, sB2;
                        if (siS1 == 3) {
                            convLoadState8x3U16_(sInU16 + d0 * 3, sA0, sA1, sA2);
                            convLoadState8x3U16_(sInU16 + (d0 + 8) * 3, sB0, sB1, sB2);
                        } else {
                            alignas(16) uint16_t sPackA[3][8], sPackB[3][8];
                            for (int j = 0; j < 8; ++j) {
                                const uint16_t* srA = sInU16 + (d0 + j) * siS1;
                                const uint16_t* srB = sInU16 + (d0 + 8 + j) * siS1;
                                sPackA[0][j] = srA[0]; sPackA[1][j] = srA[1]; sPackA[2][j] = srA[2];
                                sPackB[0][j] = srB[0]; sPackB[1][j] = srB[1]; sPackB[2][j] = srB[2];
                            }
                            sA0 = _mm_load_si128(reinterpret_cast<const __m128i*>(sPackA[0]));
                            sA1 = _mm_load_si128(reinterpret_cast<const __m128i*>(sPackA[1]));
                            sA2 = _mm_load_si128(reinterpret_cast<const __m128i*>(sPackA[2]));
                            sB0 = _mm_load_si128(reinterpret_cast<const __m128i*>(sPackB[0]));
                            sB1 = _mm_load_si128(reinterpret_cast<const __m128i*>(sPackB[1]));
                            sB2 = _mm_load_si128(reinterpret_cast<const __m128i*>(sPackB[2]));
                        }
                        const __m256 vsA0 = _mm256_cvtph_ps(sA0);
                        const __m256 vsA1 = _mm256_cvtph_ps(sA1);
                        const __m256 vsA2 = _mm256_cvtph_ps(sA2);
                        const __m256 vsB0 = _mm256_cvtph_ps(sB0);
                        const __m256 vsB1 = _mm256_cvtph_ps(sB1);
                        const __m256 vsB2 = _mm256_cvtph_ps(sB2);

                        const auto* xPtrU16 = reinterpret_cast<const uint16_t*>(xBuf + b * xS0 + d0);
                        const __m128i xRawVecA = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xPtrU16));
                        const __m128i xRawVecB = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xPtrU16 + 8));
                        const __m256 vxA = _mm256_cvtph_ps(xRawVecA);
                        const __m256 vxB = _mm256_cvtph_ps(xRawVecB);

                        __m256 sumA = _mm256_add_ps(zero, _mm256_mul_ps(vwA0, vxA));
                        __m256 sumB = _mm256_add_ps(zero, _mm256_mul_ps(vwB0, vxB));
                        sumA = _mm256_add_ps(sumA, _mm256_mul_ps(vwA1, vsA2));
                        sumB = _mm256_add_ps(sumB, _mm256_mul_ps(vwB1, vsB2));
                        sumA = _mm256_add_ps(sumA, _mm256_mul_ps(vwA2, vsA1));
                        sumB = _mm256_add_ps(sumB, _mm256_mul_ps(vwB2, vsB1));
                        sumA = _mm256_add_ps(sumA, _mm256_mul_ps(vwA3, vsA0));
                        sumB = _mm256_add_ps(sumB, _mm256_mul_ps(vwB3, vsB0));
                        if (bBuf != nullptr) {
                            sumA = _mm256_add_ps(sumA, convLoad8F16c_<X>(bBuf + d0));
                            sumB = _mm256_add_ps(sumB, convLoad8F16c_<X>(bBuf + d0 + 8));
                        }
                        __m256 expA, expB;
                        convFastExpAvx2Pair_(_mm256_xor_ps(sumA, signMask), _mm256_xor_ps(sumB, signMask), expA, expB);
                        sumA = _mm256_mul_ps(sumA, _mm256_div_ps(one, _mm256_add_ps(one, expA)));
                        sumB = _mm256_mul_ps(sumB, _mm256_div_ps(one, _mm256_add_ps(one, expB)));
                        convStore8F16c_<X>(outBuf + b * oS0 + d0, sumA);
                        convStore8F16c_<X>(outBuf + b * oS0 + d0 + 8, sumB);

                        auto* sOutU16 = reinterpret_cast<uint16_t*>(sOutBuf + b * soS0);
                        const bool writePref = (prefixBase != nullptr && prefixW >= 1);
                        if (soS1 == 3 && (!writePref || pS2 == 3)) {
                            __m128i outA0, outA1, outA2, outB0, outB1, outB2;
                            convPackState8x3U16_(sA1, sA2, xRawVecA, outA0, outA1, outA2);
                            convPackState8x3U16_(sB1, sB2, xRawVecB, outB0, outB1, outB2);
                            uint16_t* dstA = sOutU16 + d0 * 3;
                            _mm_storeu_si128(reinterpret_cast<__m128i*>(dstA), outA0);
                            _mm_storeu_si128(reinterpret_cast<__m128i*>(dstA + 8), outA1);
                            _mm_storeu_si128(reinterpret_cast<__m128i*>(dstA + 16), outA2);
                            _mm_storeu_si128(reinterpret_cast<__m128i*>(dstA + 24), outB0);
                            _mm_storeu_si128(reinterpret_cast<__m128i*>(dstA + 32), outB1);
                            _mm_storeu_si128(reinterpret_cast<__m128i*>(dstA + 40), outB2);
                            if (writePref) {
                                uint16_t* prefA = reinterpret_cast<uint16_t*>(prefixBase + b * pS1) + d0 * 3;
                                _mm_storeu_si128(reinterpret_cast<__m128i*>(prefA), outA0);
                                _mm_storeu_si128(reinterpret_cast<__m128i*>(prefA + 8), outA1);
                                _mm_storeu_si128(reinterpret_cast<__m128i*>(prefA + 16), outA2);
                                _mm_storeu_si128(reinterpret_cast<__m128i*>(prefA + 24), outB0);
                                _mm_storeu_si128(reinterpret_cast<__m128i*>(prefA + 32), outB1);
                                _mm_storeu_si128(reinterpret_cast<__m128i*>(prefA + 40), outB2);
                            }
                        } else {
                            alignas(16) uint16_t sA1Arr[8], sA2Arr[8], xRawA[8];
                            alignas(16) uint16_t sB1Arr[8], sB2Arr[8], xRawB[8];
                            _mm_store_si128(reinterpret_cast<__m128i*>(sA1Arr), sA1);
                            _mm_store_si128(reinterpret_cast<__m128i*>(sA2Arr), sA2);
                            _mm_store_si128(reinterpret_cast<__m128i*>(xRawA), xRawVecA);
                            _mm_store_si128(reinterpret_cast<__m128i*>(sB1Arr), sB1);
                            _mm_store_si128(reinterpret_cast<__m128i*>(sB2Arr), sB2);
                            _mm_store_si128(reinterpret_cast<__m128i*>(xRawB), xRawVecB);
                            for (int j = 0; j < 8; ++j) {
                                uint16_t* dstA = sOutU16 + (d0 + j) * soS1;
                                uint16_t* dstB = sOutU16 + (d0 + 8 + j) * soS1;
                                dstA[0] = sA1Arr[j]; dstA[1] = sA2Arr[j]; dstA[2] = xRawA[j];
                                dstB[0] = sB1Arr[j]; dstB[1] = sB2Arr[j]; dstB[2] = xRawB[j];
                            }
                            if (writePref) {
                                auto* prefU16 = reinterpret_cast<uint16_t*>(prefixBase + b * pS1);
                                for (int j = 0; j < 8; ++j) {
                                    uint16_t* dstA = prefU16 + (d0 + j) * pS2;
                                    uint16_t* dstB = prefU16 + (d0 + 8 + j) * pS2;
                                    dstA[0] = sA1Arr[j]; dstA[1] = sA2Arr[j]; dstA[2] = xRawA[j];
                                    dstB[0] = sB1Arr[j]; dstB[1] = sB2Arr[j]; dstB[2] = xRawB[j];
                                }
                            }
                        }
                        ++blk;
                        continue;
                    }
                    const auto* wU16 = reinterpret_cast<const uint16_t*>(wBuf) + d0 * 4;
                    __m256 vw0, vw1, vw2, vw3;
                    convLoadWeights8x4RevF16c_(wU16, vw0, vw1, vw2, vw3);

                    const auto* sInU16 = reinterpret_cast<const uint16_t*>(sInBuf + b * siS0);
                    alignas(16) uint16_t sPack[3][8];
                    for (int j = 0; j < 8; ++j) {
                        const uint16_t* sr = sInU16 + (d0 + j) * siS1;
                        sPack[0][j] = sr[0];
                        sPack[1][j] = sr[1];
                        sPack[2][j] = sr[2];
                    }
                    const __m256 vs0 = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(sPack[0])));
                    const __m256 vs1 = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(sPack[1])));
                    const __m256 vs2 = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(sPack[2])));

                    const auto* xPtrU16 = reinterpret_cast<const uint16_t*>(xBuf + b * xS0 + d0);
                    const __m128i xRawVec = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xPtrU16));
                    alignas(16) uint16_t xRaw[8];
                    _mm_store_si128(reinterpret_cast<__m128i*>(xRaw), xRawVec);
                    const __m256 vx0 = _mm256_cvtph_ps(xRawVec);

                    __m256 p0 = _mm256_mul_ps(vw0, vx0);
                    asm("" : "+x"(p0));
                    __m256 sum = _mm256_add_ps(zero, p0);
                    asm("" : "+x"(sum));
                    __m256 p1 = _mm256_mul_ps(vw1, vs2);
                    asm("" : "+x"(p1));
                    sum = _mm256_add_ps(sum, p1);
                    asm("" : "+x"(sum));
                    __m256 p2 = _mm256_mul_ps(vw2, vs1);
                    asm("" : "+x"(p2));
                    sum = _mm256_add_ps(sum, p2);
                    asm("" : "+x"(sum));
                    __m256 p3 = _mm256_mul_ps(vw3, vs0);
                    asm("" : "+x"(p3));
                    sum = _mm256_add_ps(sum, p3);
                    asm("" : "+x"(sum));

                    if (bBuf != nullptr) {
                        sum = _mm256_add_ps(sum, convLoad8F16c_<X>(bBuf + d0));
                        asm("" : "+x"(sum));
                    }
                    if (activation == 1) {
                        const __m256 negSum = _mm256_xor_ps(sum, signMask);
                        const __m256 expVal = convFastExpAvx2(negSum);
                        __m256 denom = _mm256_add_ps(one, expVal);
                        asm("" : "+x"(denom));
                        __m256 sig = _mm256_div_ps(one, denom);
                        asm("" : "+x"(sig));
                        sum = _mm256_mul_ps(sum, sig);
                        asm("" : "+x"(sum));
                    }
                    convStore8F16c_<X>(outBuf + b * oS0 + d0, sum);

                    auto* sOutU16 = reinterpret_cast<uint16_t*>(sOutBuf + b * soS0);
                    for (int j = 0; j < 8; ++j) {
                        uint16_t* dst = sOutU16 + (d0 + j) * soS1;
                        dst[0] = sPack[1][j];
                        dst[1] = sPack[2][j];
                        dst[2] = xRaw[j];
                    }
                    if (prefixBase != nullptr && prefixW >= 1) {
                        auto* prefU16 = reinterpret_cast<uint16_t*>(prefixBase + b * pS1);
                        for (int j = 0; j < 8; ++j) {
                            uint16_t* dst = prefU16 + (d0 + j) * pS2;
                            dst[0] = sPack[1][j];
                            dst[1] = sPack[2][j];
                            dst[2] = xRaw[j];
                        }
                    }
                    continue;
                } else if (L > 1 && effectiveLen >= 1 && effectiveLen <= L && K == 4 &&
                           activation == 1 &&
                           wChanStride == 4 && wDimStride == 1 &&
                           (sInBuf == nullptr || (siS1 == 3 && siS2 == 1)) &&
                           soS1 == 3 && soS2 == 1 && (prefixBase == nullptr || (pS2 == 3 && pS3 == 1)) &&
                           blk + 1 < blkStop && d0 + 16 <= D && ((blk + 1) / numBlocksPerBatch) == b) {
                    // 16-channel AVX2+F16C sliding-window fast path for all L > 1 (prefill, MTP K=4, Greedy M=5):
                    // loads weights & stateIn once, converts each x[t] once, runs paired convFastExpAvx2Pair_,
                    // and packs sOut/prefix states with 6x16B vector stores (0-ULP bit-exact).
                    const auto* wU16A = reinterpret_cast<const uint16_t*>(wBuf) + d0 * 4;
                    __m256 vwA0, vwA1, vwA2, vwA3, vwB0, vwB1, vwB2, vwB3;
                    convLoadWeights8x4RevF16c_(wU16A, vwA0, vwA1, vwA2, vwA3);
                    convLoadWeights8x4RevF16c_(wU16A + 32, vwB0, vwB1, vwB2, vwB3);

                    __m128i rA0, rA1, rA2, rB0, rB1, rB2;
                    if (sInBuf != nullptr) {
                        const auto* sInU16 = reinterpret_cast<const uint16_t*>(sInBuf + b * siS0);
                        convLoadState8x3U16_(sInU16 + d0 * 3, rA0, rA1, rA2);
                        convLoadState8x3U16_(sInU16 + (d0 + 8) * 3, rB0, rB1, rB2);
                    } else {
                        rA0 = _mm_setzero_si128();
                        rA1 = _mm_setzero_si128();
                        rA2 = _mm_setzero_si128();
                        rB0 = _mm_setzero_si128();
                        rB1 = _mm_setzero_si128();
                        rB2 = _mm_setzero_si128();
                    }
                    __m256 hA0 = _mm256_cvtph_ps(rA0);
                    __m256 hA1 = _mm256_cvtph_ps(rA1);
                    __m256 hA2 = _mm256_cvtph_ps(rA2);
                    __m256 hB0 = _mm256_cvtph_ps(rB0);
                    __m256 hB1 = _mm256_cvtph_ps(rB1);
                    __m256 hB2 = _mm256_cvtph_ps(rB2);

                    const __m256 vbA = bBuf != nullptr ? convLoad8F16c_<X>(bBuf + d0) : zero;
                    const __m256 vbB = bBuf != nullptr ? convLoad8F16c_<X>(bBuf + d0 + 8) : zero;
                    const auto* xBaseU16 = reinterpret_cast<const uint16_t*>(xBuf + b * xS0 + d0);
                    X* outBase = outBuf + b * oS0 + d0;
                    auto* sOutBaseU16 = reinterpret_cast<uint16_t*>(sOutBuf + b * soS0) + d0 * 3;

                    for (LongType t = 0; t < L; ++t) {
                        const uint16_t* xPtrU16 = xBaseU16 + t * xS1;
                        const __m128i xRawA = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xPtrU16));
                        const __m128i xRawB = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xPtrU16 + 8));
                        const __m256 vxA = _mm256_cvtph_ps(xRawA);
                        const __m256 vxB = _mm256_cvtph_ps(xRawB);

                        __m256 sumA = _mm256_add_ps(zero, _mm256_mul_ps(vwA0, vxA));
                        __m256 sumB = _mm256_add_ps(zero, _mm256_mul_ps(vwB0, vxB));
                        sumA = _mm256_add_ps(sumA, _mm256_mul_ps(vwA1, hA2));
                        sumB = _mm256_add_ps(sumB, _mm256_mul_ps(vwB1, hB2));
                        sumA = _mm256_add_ps(sumA, _mm256_mul_ps(vwA2, hA1));
                        sumB = _mm256_add_ps(sumB, _mm256_mul_ps(vwB2, hB1));
                        sumA = _mm256_add_ps(sumA, _mm256_mul_ps(vwA3, hA0));
                        sumB = _mm256_add_ps(sumB, _mm256_mul_ps(vwB3, hB0));
                        if (bBuf != nullptr) {
                            sumA = _mm256_add_ps(sumA, vbA);
                            sumB = _mm256_add_ps(sumB, vbB);
                        }
                        __m256 expA, expB;
                        convFastExpAvx2Pair_(_mm256_xor_ps(sumA, signMask), _mm256_xor_ps(sumB, signMask), expA, expB);
                        sumA = _mm256_mul_ps(sumA, _mm256_div_ps(one, _mm256_add_ps(one, expA)));
                        sumB = _mm256_mul_ps(sumB, _mm256_div_ps(one, _mm256_add_ps(one, expB)));
                        convStore8F16c_<X>(outBase + t * oS1, sumA);
                        convStore8F16c_<X>(outBase + t * oS1 + 8, sumB);

                        hA0 = hA1; hA1 = hA2; hA2 = vxA;
                        hB0 = hB1; hB1 = hB2; hB2 = vxB;
                        rA0 = rA1; rA1 = rA2; rA2 = xRawA;
                        rB0 = rB1; rB1 = rB2; rB2 = xRawB;

                        if (t < effectiveLen) {
                            const bool writeOut = (t == effectiveLen - 1);
                            const bool writePref = (prefixBase != nullptr && t < prefixW);
                            if (writeOut || writePref) {
                                __m128i outA0, outA1, outA2, outB0, outB1, outB2;
                                convPackState8x3U16_(rA0, rA1, rA2, outA0, outA1, outA2);
                                convPackState8x3U16_(rB0, rB1, rB2, outB0, outB1, outB2);
                                if (writeOut) {
                                    _mm_storeu_si128(reinterpret_cast<__m128i*>(sOutBaseU16), outA0);
                                    _mm_storeu_si128(reinterpret_cast<__m128i*>(sOutBaseU16 + 8), outA1);
                                    _mm_storeu_si128(reinterpret_cast<__m128i*>(sOutBaseU16 + 16), outA2);
                                    _mm_storeu_si128(reinterpret_cast<__m128i*>(sOutBaseU16 + 24), outB0);
                                    _mm_storeu_si128(reinterpret_cast<__m128i*>(sOutBaseU16 + 32), outB1);
                                    _mm_storeu_si128(reinterpret_cast<__m128i*>(sOutBaseU16 + 40), outB2);
                                }
                                if (writePref) {
                                    uint16_t* prefA = reinterpret_cast<uint16_t*>(prefixBase + t * pS0 + b * pS1) + d0 * 3;
                                    _mm_storeu_si128(reinterpret_cast<__m128i*>(prefA), outA0);
                                    _mm_storeu_si128(reinterpret_cast<__m128i*>(prefA + 8), outA1);
                                    _mm_storeu_si128(reinterpret_cast<__m128i*>(prefA + 16), outA2);
                                    _mm_storeu_si128(reinterpret_cast<__m128i*>(prefA + 24), outB0);
                                    _mm_storeu_si128(reinterpret_cast<__m128i*>(prefA + 32), outB1);
                                    _mm_storeu_si128(reinterpret_cast<__m128i*>(prefA + 40), outB2);
                                }
                            }
                        }
                    }
                    ++blk;
                    continue;
                }
            }
            __m256 vw[CONV_AVX2_MAX_K];
            if (wChanStride == 1) {
                for (LongType kk = 0; kk < K; ++kk) {
                    vw[kk] = convLoad8F16c_<W>(wBuf + d0 + (K - 1 - kk) * wDimStride);
                }
            } else if constexpr (std::is_same<W, float16>::value) {
                const auto* wU16 = reinterpret_cast<const uint16_t*>(wBuf);
                alignas(16) uint16_t wPack[CONV_AVX2_MAX_K][8];
                for (int j = 0; j < 8; ++j) {
                    const uint16_t* wRow = wU16 + (d0 + j) * wChanStride;
                    for (LongType kk = 0; kk < K; ++kk) {
                        wPack[kk][j] = wRow[(K - 1 - kk) * wDimStride];
                    }
                }
                for (LongType kk = 0; kk < K; ++kk) {
                    vw[kk] = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(wPack[kk])));
                }
            } else {
                alignas(32) float wTmp[CONV_AVX2_MAX_K][8];
                for (int j = 0; j < 8; ++j) {
                    const W* wRow = wBuf + (d0 + j) * wChanStride;
                    for (LongType kk = 0; kk < K; ++kk) {
                        wTmp[kk][j] = static_cast<float>(wRow[(K - 1 - kk) * wDimStride]);
                    }
                }
                for (LongType kk = 0; kk < K; ++kk) vw[kk] = _mm256_load_ps(wTmp[kk]);
            }

            // Cache stateIn[b, d0..d0+7, 0..K-2] before any stateOut writes (in-place safe).
            S sInRaw[CONV_AVX2_MAX_K][8];
            __m256 vStateIn[CONV_AVX2_MAX_K];
            if (sInBuf != nullptr && K > 1) {
                const S* sInBatch = sInBuf + b * siS0;
                if constexpr (std::is_same<S, float16>::value) {
                    const auto* sU16 = reinterpret_cast<const uint16_t*>(sInBatch);
                    alignas(16) uint16_t sPack[CONV_AVX2_MAX_K][8];
                    for (int j = 0; j < 8; ++j) {
                        const uint16_t* sRow = sU16 + (d0 + j) * siS1;
                        for (LongType s = 0; s < K - 1; ++s) {
                            const uint16_t bits = sRow[s * siS2];
                            sPack[s][j] = bits;
                            std::memcpy(&sInRaw[s][j], &bits, sizeof(uint16_t));
                        }
                    }
                    for (LongType s = 0; s < K - 1; ++s) {
                        vStateIn[s] = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(sPack[s])));
                    }
                } else {
                    alignas(32) float sInF[CONV_AVX2_MAX_K][8];
                    for (int j = 0; j < 8; ++j) {
                        const S* sRow = sInBatch + (d0 + j) * siS1;
                        for (LongType s = 0; s < K - 1; ++s) {
                            const S sv = sRow[s * siS2];
                            sInRaw[s][j] = sv;
                            sInF[s][j] = static_cast<float>(sv);
                        }
                    }
                    for (LongType s = 0; s < K - 1; ++s) vStateIn[s] = _mm256_load_ps(sInF[s]);
                }
            }

            const __m256 vBias = bBuf != nullptr ? convLoad8F16c_<X>(bBuf + d0) : zero;
            const X* xBatch = xBuf + b * xS0 + d0;
            X* outBatch = outBuf + b * oS0 + d0;

            for (LongType t = 0; t < L; ++t) {
                __m256 sum = zero;
                for (LongType kk = 0; kk < K; ++kk) {
                    const LongType srcT = t - kk;
                    __m256 xVal;
                    if (srcT >= 0) {
                        xVal = convLoad8F16c_<X>(xBatch + srcT * xS1);
                    } else if (sInBuf != nullptr) {
                        const LongType stateIdx = (K - 1) + srcT;
                        xVal = stateIdx >= 0 ? vStateIn[stateIdx] : zero;
                    } else {
                        xVal = zero;
                    }
                    __m256 prod = _mm256_mul_ps(vw[kk], xVal);
                    asm("" : "+x"(prod));
                    sum = _mm256_add_ps(sum, prod);
                    asm("" : "+x"(sum));
                }
                if (bBuf != nullptr) {
                    sum = _mm256_add_ps(sum, vBias);
                    asm("" : "+x"(sum));
                }
                if (activation == 1) {
                    const __m256 negSum = _mm256_xor_ps(sum, signMask);
                    const __m256 expVal = convFastExpAvx2(negSum);
                    __m256 denom = _mm256_add_ps(one, expVal);
                    asm("" : "+x"(denom));
                    __m256 sig = _mm256_div_ps(one, denom);
                    asm("" : "+x"(sig));
                    sum = _mm256_mul_ps(sum, sig);
                    asm("" : "+x"(sum));
                }
                convStore8F16c_<X>(outBatch + t * oS1, sum);
            }

            const LongType sOutBatchBase = b * soS0;
            for (LongType kk = 0; kk < K - 1; ++kk) {
                const LongType srcT = effectiveLen - (K - 1) + kk;
                if (srcT >= 0) {
                    const X* srcPtr = xBatch + srcT * xS1;
                    if constexpr (std::is_same<X, S>::value) {
                        for (int j = 0; j < 8; ++j) {
                            sOutBuf[sOutBatchBase + (d0 + j) * soS1 + kk * soS2] = srcPtr[j];
                        }
                    } else {
                        for (int j = 0; j < 8; ++j) {
                            sOutBuf[sOutBatchBase + (d0 + j) * soS1 + kk * soS2] = static_cast<S>(srcPtr[j]);
                        }
                    }
                } else if (sInBuf != nullptr && (K - 1) + srcT >= 0) {
                    const S* srcPtr = sInRaw[(K - 1) + srcT];
                    for (int j = 0; j < 8; ++j) {
                        sOutBuf[sOutBatchBase + (d0 + j) * soS1 + kk * soS2] = srcPtr[j];
                    }
                } else {
                    for (int j = 0; j < 8; ++j) {
                        sOutBuf[sOutBatchBase + (d0 + j) * soS1 + kk * soS2] = static_cast<S>(0);
                    }
                }
                if (prefixBase != nullptr) {
                    for (LongType m = 1; m <= effectiveLen && m - 1 < prefixW; ++m) {
                        const LongType pSrcT = m - (K - 1) + kk;
                        const LongType pBase = (m - 1) * pS0 + b * pS1 + kk * pS3;
                        if (pSrcT >= 0) {
                            const X* pSrcPtr = xBatch + pSrcT * xS1;
                            if constexpr (std::is_same<X, S>::value) {
                                for (int j = 0; j < 8; ++j) {
                                    prefixBase[pBase + (d0 + j) * pS2] = pSrcPtr[j];
                                }
                            } else {
                                for (int j = 0; j < 8; ++j) {
                                    prefixBase[pBase + (d0 + j) * pS2] = static_cast<S>(pSrcPtr[j]);
                                }
                            }
                        } else if (sInBuf != nullptr && (K - 1) + pSrcT >= 0) {
                            const S* pSrcPtr = sInRaw[(K - 1) + pSrcT];
                            for (int j = 0; j < 8; ++j) {
                                prefixBase[pBase + (d0 + j) * pS2] = pSrcPtr[j];
                            }
                        } else {
                            for (int j = 0; j < 8; ++j) {
                                prefixBase[pBase + (d0 + j) * pS2] = static_cast<S>(0);
                            }
                        }
                    }
                }
            }
        } else {
            for (LongType d = d0; d < D; ++d) {
                for (LongType t = 0; t < L; ++t) {
                    float sum = 0.0f;
                    for (LongType kk = 0; kk < K; ++kk) {
                        const LongType srcT = t - kk;
                        float xVal = 0.0f;
                        if (srcT >= 0) {
                            xVal = static_cast<float>(xBuf[b * xS0 + srcT * xS1 + d]);
                        } else if (sInBuf != nullptr) {
                            const LongType stateIdx = (K - 1) + srcT;
                            if (stateIdx >= 0) xVal = static_cast<float>(sInBuf[b * siS0 + d * siS1 + stateIdx * siS2]);
                        }
                        const float wVal = static_cast<float>(wBuf[d * wChanStride + (K - 1 - kk) * wDimStride]);
                        sum = convAdd<float>(sum, convMul<float>(wVal, xVal));
                    }
                    if (bBuf != nullptr) sum = convAdd<float>(sum, static_cast<float>(bBuf[d]));
                    if (activation == 1) {
                        const float sig = convDiv<float>(1.0f, convAdd<float>(1.0f, convFastExp<float>(-sum)));
                        sum = convMul<float>(sum, sig);
                    }
                    outBuf[b * oS0 + t * oS1 + d] = static_cast<X>(sum);
                }
                for (LongType kk = 0; kk < K - 1; ++kk) {
                    const LongType srcT = effectiveLen - (K - 1) + kk;
                    S val = static_cast<S>(0);
                    if (srcT >= 0) {
                        val = static_cast<S>(xBuf[b * xS0 + srcT * xS1 + d]);
                    } else if (sInBuf != nullptr && (K - 1) + srcT >= 0) {
                        val = sInBuf[b * siS0 + d * siS1 + ((K - 1) + srcT) * siS2];
                    }
                    sOutBuf[b * soS0 + d * soS1 + kk * soS2] = val;
                    if (prefixBase != nullptr) {
                        for (LongType m = 1; m <= effectiveLen && m - 1 < prefixW; ++m) {
                            const LongType pSrcT = m - (K - 1) + kk;
                            S pVal = static_cast<S>(0);
                            if (pSrcT >= 0) {
                                pVal = static_cast<S>(xBuf[b * xS0 + pSrcT * xS1 + d]);
                            } else if (sInBuf != nullptr && (K - 1) + pSrcT >= 0) {
                                pVal = sInBuf[b * siS0 + d * siS1 + ((K - 1) + pSrcT) * siS2];
                            }
                            prefixBase[(m - 1) * pS0 + b * pS1 + d * pS2 + kk * pS3] = pVal;
                        }
                    }
                }
            }
        }
    }
}

template <typename X, typename W, typename S>
__attribute__((target("avx2")))
static void causalConv1dAvx2Range_(LongType blkStart, LongType blkStop, LongType numBlocksPerBatch,
                                   LongType L, LongType D, LongType K, LongType effectiveLen,
                                   const X* xBuf, const W* wBuf, const X* bBuf,
                                   const S* sInBuf, X* outBuf, S* sOutBuf,
                                   S* prefixBase, LongType prefixW, int activation,
                                   LongType xS0, LongType xS1,
                                   LongType wChanStride, LongType wDimStride,
                                   LongType oS0, LongType oS1,
                                   LongType soS0, LongType soS1, LongType soS2,
                                   LongType siS0, LongType siS1, LongType siS2,
                                   LongType pS0, LongType pS1, LongType pS2, LongType pS3) {
    const __m256 zero = _mm256_setzero_ps();
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 signMask = _mm256_set1_ps(-0.0f);

    for (LongType blk = blkStart; blk < blkStop; ++blk) {
        const LongType b = blk / numBlocksPerBatch;
        const LongType d0 = (blk % numBlocksPerBatch) * 8;

        if (d0 + 8 <= D) {
            __m256 vw[CONV_AVX2_MAX_K];
            if constexpr (std::is_same<W, float>::value) {
                if (wChanStride == 1) {
                    for (LongType kk = 0; kk < K; ++kk) {
                        vw[kk] = _mm256_loadu_ps(wBuf + d0 + (K - 1 - kk) * wDimStride);
                    }
                } else {
                    alignas(32) float wTmp[CONV_AVX2_MAX_K][8];
                    for (int j = 0; j < 8; ++j) {
                        const W* wRow = wBuf + (d0 + j) * wChanStride;
                        for (LongType kk = 0; kk < K; ++kk) {
                            wTmp[kk][j] = wRow[(K - 1 - kk) * wDimStride];
                        }
                    }
                    for (LongType kk = 0; kk < K; ++kk) vw[kk] = _mm256_load_ps(wTmp[kk]);
                }
            } else {
                alignas(32) float wTmp[CONV_AVX2_MAX_K][8];
                for (int j = 0; j < 8; ++j) {
                    const W* wRow = wBuf + (d0 + j) * wChanStride;
                    for (LongType kk = 0; kk < K; ++kk) {
                        wTmp[kk][j] = static_cast<float>(wRow[(K - 1 - kk) * wDimStride]);
                    }
                }
                for (LongType kk = 0; kk < K; ++kk) vw[kk] = _mm256_load_ps(wTmp[kk]);
            }

            // Cache stateIn[b, d0..d0+7, 0..K-2] before any stateOut writes (in-place safe).
            S sInRaw[CONV_AVX2_MAX_K][8];
            __m256 vStateIn[CONV_AVX2_MAX_K];
            if (sInBuf != nullptr && K > 1) {
                const S* sInBatch = sInBuf + b * siS0;
                alignas(32) float sInF[CONV_AVX2_MAX_K][8];
                for (int j = 0; j < 8; ++j) {
                    const S* sRow = sInBatch + (d0 + j) * siS1;
                    for (LongType s = 0; s < K - 1; ++s) {
                        const S sv = sRow[s * siS2];
                        sInRaw[s][j] = sv;
                        sInF[s][j] = static_cast<float>(sv);
                    }
                }
                for (LongType s = 0; s < K - 1; ++s) vStateIn[s] = _mm256_load_ps(sInF[s]);
            }

            __m256 vBias = zero;
            if (bBuf != nullptr) {
                if constexpr (std::is_same<X, float>::value) {
                    vBias = _mm256_loadu_ps(bBuf + d0);
                } else {
                    alignas(32) float bTmp[8];
                    for (int j = 0; j < 8; ++j) bTmp[j] = static_cast<float>(bBuf[d0 + j]);
                    vBias = _mm256_load_ps(bTmp);
                }
            }
            const X* xBatch = xBuf + b * xS0 + d0;
            X* outBatch = outBuf + b * oS0 + d0;

            for (LongType t = 0; t < L; ++t) {
                __m256 sum = zero;
                for (LongType kk = 0; kk < K; ++kk) {
                    const LongType srcT = t - kk;
                    __m256 xVal;
                    if (srcT >= 0) {
                        if constexpr (std::is_same<X, float>::value) {
                            xVal = _mm256_loadu_ps(xBatch + srcT * xS1);
                        } else {
                            alignas(32) float xTmp[8];
                            const X* xp = xBatch + srcT * xS1;
                            for (int j = 0; j < 8; ++j) xTmp[j] = static_cast<float>(xp[j]);
                            xVal = _mm256_load_ps(xTmp);
                        }
                    } else if (sInBuf != nullptr) {
                        const LongType stateIdx = (K - 1) + srcT;
                        xVal = stateIdx >= 0 ? vStateIn[stateIdx] : zero;
                    } else {
                        xVal = zero;
                    }
                    __m256 prod = _mm256_mul_ps(vw[kk], xVal);
                    asm("" : "+x"(prod));
                    sum = _mm256_add_ps(sum, prod);
                    asm("" : "+x"(sum));
                }
                if (bBuf != nullptr) {
                    sum = _mm256_add_ps(sum, vBias);
                    asm("" : "+x"(sum));
                }
                if (activation == 1) {
                    const __m256 negSum = _mm256_xor_ps(sum, signMask);
                    const __m256 expVal = convFastExpAvx2(negSum);
                    __m256 denom = _mm256_add_ps(one, expVal);
                    asm("" : "+x"(denom));
                    __m256 sig = _mm256_div_ps(one, denom);
                    asm("" : "+x"(sig));
                    sum = _mm256_mul_ps(sum, sig);
                    asm("" : "+x"(sum));
                }
                if constexpr (std::is_same<X, float>::value) {
                    _mm256_storeu_ps(outBatch + t * oS1, sum);
                } else {
                    alignas(32) float oTmp[8];
                    _mm256_store_ps(oTmp, sum);
                    X* op = outBatch + t * oS1;
                    for (int j = 0; j < 8; ++j) op[j] = static_cast<X>(oTmp[j]);
                }
            }

            const LongType sOutBatchBase = b * soS0;
            for (LongType kk = 0; kk < K - 1; ++kk) {
                const LongType srcT = effectiveLen - (K - 1) + kk;
                if (srcT >= 0) {
                    const X* srcPtr = xBatch + srcT * xS1;
                    for (int j = 0; j < 8; ++j) {
                        sOutBuf[sOutBatchBase + (d0 + j) * soS1 + kk * soS2] = static_cast<S>(srcPtr[j]);
                    }
                } else if (sInBuf != nullptr && (K - 1) + srcT >= 0) {
                    const S* srcPtr = sInRaw[(K - 1) + srcT];
                    for (int j = 0; j < 8; ++j) {
                        sOutBuf[sOutBatchBase + (d0 + j) * soS1 + kk * soS2] = srcPtr[j];
                    }
                } else {
                    for (int j = 0; j < 8; ++j) {
                        sOutBuf[sOutBatchBase + (d0 + j) * soS1 + kk * soS2] = static_cast<S>(0);
                    }
                }
                if (prefixBase != nullptr) {
                    for (LongType m = 1; m <= effectiveLen && m - 1 < prefixW; ++m) {
                        const LongType pSrcT = m - (K - 1) + kk;
                        const LongType pBase = (m - 1) * pS0 + b * pS1 + kk * pS3;
                        if (pSrcT >= 0) {
                            const X* pSrcPtr = xBatch + pSrcT * xS1;
                            for (int j = 0; j < 8; ++j) {
                                prefixBase[pBase + (d0 + j) * pS2] = static_cast<S>(pSrcPtr[j]);
                            }
                        } else if (sInBuf != nullptr && (K - 1) + pSrcT >= 0) {
                            const S* pSrcPtr = sInRaw[(K - 1) + pSrcT];
                            for (int j = 0; j < 8; ++j) {
                                prefixBase[pBase + (d0 + j) * pS2] = pSrcPtr[j];
                            }
                        } else {
                            for (int j = 0; j < 8; ++j) {
                                prefixBase[pBase + (d0 + j) * pS2] = static_cast<S>(0);
                            }
                        }
                    }
                }
            }
        } else {
            for (LongType d = d0; d < D; ++d) {
                for (LongType t = 0; t < L; ++t) {
                    float sum = 0.0f;
                    for (LongType kk = 0; kk < K; ++kk) {
                        const LongType srcT = t - kk;
                        float xVal = 0.0f;
                        if (srcT >= 0) {
                            xVal = static_cast<float>(xBuf[b * xS0 + srcT * xS1 + d]);
                        } else if (sInBuf != nullptr) {
                            const LongType stateIdx = (K - 1) + srcT;
                            if (stateIdx >= 0) xVal = static_cast<float>(sInBuf[b * siS0 + d * siS1 + stateIdx * siS2]);
                        }
                        const float wVal = static_cast<float>(wBuf[d * wChanStride + (K - 1 - kk) * wDimStride]);
                        sum = convAdd<float>(sum, convMul<float>(wVal, xVal));
                    }
                    if (bBuf != nullptr) sum = convAdd<float>(sum, static_cast<float>(bBuf[d]));
                    if (activation == 1) {
                        const float sig = convDiv<float>(1.0f, convAdd<float>(1.0f, convFastExp<float>(-sum)));
                        sum = convMul<float>(sum, sig);
                    }
                    outBuf[b * oS0 + t * oS1 + d] = static_cast<X>(sum);
                }
                for (LongType kk = 0; kk < K - 1; ++kk) {
                    const LongType srcT = effectiveLen - (K - 1) + kk;
                    S val = static_cast<S>(0);
                    if (srcT >= 0) {
                        val = static_cast<S>(xBuf[b * xS0 + srcT * xS1 + d]);
                    } else if (sInBuf != nullptr && (K - 1) + srcT >= 0) {
                        val = sInBuf[b * siS0 + d * siS1 + ((K - 1) + srcT) * siS2];
                    }
                    sOutBuf[b * soS0 + d * soS1 + kk * soS2] = val;
                    if (prefixBase != nullptr) {
                        for (LongType m = 1; m <= effectiveLen && m - 1 < prefixW; ++m) {
                            const LongType pSrcT = m - (K - 1) + kk;
                            S pVal = static_cast<S>(0);
                            if (pSrcT >= 0) {
                                pVal = static_cast<S>(xBuf[b * xS0 + pSrcT * xS1 + d]);
                            } else if (sInBuf != nullptr && (K - 1) + pSrcT >= 0) {
                                pVal = sInBuf[b * siS0 + d * siS1 + ((K - 1) + pSrcT) * siS2];
                            }
                            prefixBase[(m - 1) * pS0 + b * pS1 + d * pS2 + kk * pS3] = pVal;
                        }
                    }
                }
            }
        }
    }
}

template <typename X, typename W, typename S>
static void causalConv1dAvx2_(LongType B, LongType L, LongType D, LongType K, LongType effectiveLen,
                              const X* xBuf, const W* wBuf, const X* bBuf,
                              const S* sInBuf, X* outBuf, S* sOutBuf,
                              S* prefixBase, LongType prefixW, int activation,
                              LongType xS0, LongType xS1,
                              LongType wChanStride, LongType wDimStride,
                              LongType oS0, LongType oS1,
                              LongType soS0, LongType soS1, LongType soS2,
                              LongType siS0, LongType siS1, LongType siS2,
                              LongType pS0, LongType pS1, LongType pS2, LongType pS3) {
    const LongType numBlocksPerBatch = (D + 7) / 8;
    const LongType totalBlocks = B * numBlocksPerBatch;
    const LongType totalElems = B * L * D;

    static const bool hasF16c = cpuSupportsF16c();
    constexpr bool anyF16 = std::is_same<X, float16>::value || std::is_same<W, float16>::value ||
                            std::is_same<S, float16>::value;
    const bool useF16c = anyF16 && hasF16c;

    const LongType maxThreads = std::min<LongType>(
        16, std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));

    // Decode / MTP / short prefill (L <= 64): dispatch via the shared spin pool
    // (~0.5us atomic wake vs ~30us ThreadPool CV wake). Keeps L <= 8 decode/MTP inside the
    // 8-core decode tier while letting L > 8 prefill scale across up to 16 physical cores.
    if (L <= 64 && totalElems >= 2048 && totalBlocks >= 8 && maxThreads >= 2) {
        const LongType coreCap = (L <= 8) ? 8 : 16;
        const LongType desiredSpin = std::max<LongType>(2, totalElems / 1024);
        const int numTasks = static_cast<int>(
            std::min<LongType>(std::min<LongType>(desiredSpin, std::min<LongType>(coreCap, maxThreads)), totalBlocks));
        struct Conv1dSpinCtx {
            LongType totalBlocks, numBlocksPerBatch, L, D, K, effectiveLen;
            const X* xBuf;
            const W* wBuf;
            const X* bBuf;
            const S* sInBuf;
            X* outBuf;
            S* sOutBuf;
            S* prefixBase;
            LongType prefixW;
            int activation;
            LongType xS0, xS1, wChanStride, wDimStride, oS0, oS1;
            LongType soS0, soS1, soS2, siS0, siS1, siS2, pS0, pS1, pS2, pS3;
            bool useF16c;
            int numTasks;
        };
        Conv1dSpinCtx ctx{totalBlocks, numBlocksPerBatch, L, D, K, effectiveLen,
                          xBuf, wBuf, bBuf, sInBuf, outBuf, sOutBuf, prefixBase, prefixW, activation,
                          xS0, xS1, wChanStride, wDimStride, oS0, oS1,
                          soS0, soS1, soS2, siS0, siS1, siS2, pS0, pS1, pS2, pS3,
                          useF16c, numTasks};
        auto spinFn = +[](int taskId, void* raw) {
            const auto* c = static_cast<const Conv1dSpinCtx*>(raw);
            const LongType base = c->totalBlocks / c->numTasks;
            const LongType rem = c->totalBlocks % c->numTasks;
            const LongType b0 = taskId * base + (taskId < rem ? taskId : rem);
            const LongType b1 = b0 + base + (taskId < rem ? 1 : 0);
            if (b0 < b1) {
                if (c->useF16c) {
                    causalConv1dAvx2F16cRange_<X, W, S>(b0, b1, c->numBlocksPerBatch, c->L, c->D, c->K, c->effectiveLen,
                                                        c->xBuf, c->wBuf, c->bBuf, c->sInBuf, c->outBuf, c->sOutBuf,
                                                        c->prefixBase, c->prefixW, c->activation,
                                                        c->xS0, c->xS1, c->wChanStride, c->wDimStride, c->oS0, c->oS1,
                                                        c->soS0, c->soS1, c->soS2, c->siS0, c->siS1, c->siS2,
                                                        c->pS0, c->pS1, c->pS2, c->pS3);
                } else {
                    causalConv1dAvx2Range_<X, W, S>(b0, b1, c->numBlocksPerBatch, c->L, c->D, c->K, c->effectiveLen,
                                                    c->xBuf, c->wBuf, c->bBuf, c->sInBuf, c->outBuf, c->sOutBuf,
                                                    c->prefixBase, c->prefixW, c->activation,
                                                    c->xS0, c->xS1, c->wChanStride, c->wDimStride, c->oS0, c->oS1,
                                                    c->soS0, c->soS1, c->soS2, c->siS0, c->siS1, c->siS2,
                                                    c->pS0, c->pS1, c->pS2, c->pS3);
                }
            }
        };
        const bool ranSpin = (L <= 8 || numTasks <= 8)
                                 ? sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)
                                 : (numTasks <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                                    sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx));
        if (ranSpin) {
            return;
        }
    }

    if (totalElems <= 8192 || totalBlocks <= 1) {
        if (useF16c) {
            causalConv1dAvx2F16cRange_<X, W, S>(0, totalBlocks, numBlocksPerBatch, L, D, K, effectiveLen,
                                                xBuf, wBuf, bBuf, sInBuf, outBuf, sOutBuf, prefixBase, prefixW, activation,
                                                xS0, xS1, wChanStride, wDimStride, oS0, oS1,
                                                soS0, soS1, soS2, siS0, siS1, siS2, pS0, pS1, pS2, pS3);
        } else {
            causalConv1dAvx2Range_<X, W, S>(0, totalBlocks, numBlocksPerBatch, L, D, K, effectiveLen,
                                            xBuf, wBuf, bBuf, sInBuf, outBuf, sOutBuf, prefixBase, prefixW, activation,
                                            xS0, xS1, wChanStride, wDimStride, oS0, oS1,
                                            soS0, soS1, soS2, siS0, siS1, siS2, pS0, pS1, pS2, pS3);
        }
    } else {
        const LongType desiredThreads = std::max<LongType>(1, totalElems / 8192);
        const LongType numThreads = std::min<LongType>(std::min<LongType>(desiredThreads, maxThreads), totalBlocks);
        auto func = PRAGMA_THREADS_FOR {
            if (useF16c) {
                causalConv1dAvx2F16cRange_<X, W, S>(start, stop, numBlocksPerBatch, L, D, K, effectiveLen,
                                                    xBuf, wBuf, bBuf, sInBuf, outBuf, sOutBuf, prefixBase, prefixW, activation,
                                                    xS0, xS1, wChanStride, wDimStride, oS0, oS1,
                                                    soS0, soS1, soS2, siS0, siS1, siS2, pS0, pS1, pS2, pS3);
            } else {
                causalConv1dAvx2Range_<X, W, S>(start, stop, numBlocksPerBatch, L, D, K, effectiveLen,
                                                xBuf, wBuf, bBuf, sInBuf, outBuf, sOutBuf, prefixBase, prefixW, activation,
                                                xS0, xS1, wChanStride, wDimStride, oS0, oS1,
                                                soS0, soS1, soS2, siS0, siS1, siS2, pS0, pS1, pS2, pS3);
            }
        };
        const int nW = static_cast<int>(numThreads);
        bool ranSpin = false;
        if (nW >= 2 && nW <= sd::detail::cpuWideSpinPoolMaxThreads()) {
            struct ConvWideCtx {
                decltype(&func) fn;
                LongType totalBlocks;
                int workers;
            } wctx{&func, totalBlocks, nW};
            auto wideFn = +[](int tid, void* raw) {
                auto* c = static_cast<ConvWideCtx*>(raw);
                const LongType b0 = (static_cast<LongType>(tid) * c->totalBlocks) / c->workers;
                const LongType b1 = (static_cast<LongType>(tid + 1) * c->totalBlocks) / c->workers;
                if (b0 < b1) (*c->fn)(static_cast<uint64_t>(tid), b0, b1, 1);
            };
            ranSpin = sd::detail::tryRunCpuWideSpinTasks(nW, wideFn, &wctx);
        }
        if (!ranSpin) {
            samediff::Threads::parallel_tad(func, 0, totalBlocks, 1, numThreads);
        }
    }
}
#elif defined(__aarch64__) || defined(_M_ARM64)
static constexpr LongType CONV_NEON_MAX_K = 16;

static SD_INLINE float32x4_t convMulNeon_(float32x4_t a, float32x4_t b) {
    float32x4_t r = vmulq_f32(a, b);
    asm("" : "+w"(r));
    return r;
}

static SD_INLINE float32x4_t convAddNeon_(float32x4_t a, float32x4_t b) {
    float32x4_t r = vaddq_f32(a, b);
    asm("" : "+w"(r));
    return r;
}

static SD_INLINE float32x4_t convSubNeon_(float32x4_t a, float32x4_t b) {
    float32x4_t r = vsubq_f32(a, b);
    asm("" : "+w"(r));
    return r;
}

static SD_INLINE float32x4_t convFastExpNeon_(float32x4_t x) {
    const float32x4_t vMax = vdupq_n_f32(88.0f);
    const float32x4_t vMin = vdupq_n_f32(-88.0f);
    const float32x4_t clamped = vmaxq_f32(vMin, vminq_f32(vMax, x));
    const float32x4_t log2e = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t scaled = convMulNeon_(clamped, log2e);
    const float32x4_t kf = vrndnq_f32(scaled);
    const int32x4_t ki = vcvtq_s32_f32(kf);
    const float32x4_t ln2Hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2Lo = vdupq_n_f32(-2.12194440e-4f);
    const float32x4_t r = convSubNeon_(convSubNeon_(clamped, convMulNeon_(kf, ln2Hi)), convMulNeon_(kf, ln2Lo));
    float32x4_t poly = vdupq_n_f32(1.0f / 120.0f);
    poly = convAddNeon_(convMulNeon_(poly, r), vdupq_n_f32(1.0f / 24.0f));
    poly = convAddNeon_(convMulNeon_(poly, r), vdupq_n_f32(1.0f / 6.0f));
    poly = convAddNeon_(convMulNeon_(poly, r), vdupq_n_f32(0.5f));
    poly = convAddNeon_(convMulNeon_(poly, r), vdupq_n_f32(1.0f));
    poly = convAddNeon_(convMulNeon_(poly, r), vdupq_n_f32(1.0f));
    const int32x4_t expBits = vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23);
    const float32x4_t result = convMulNeon_(poly, vreinterpretq_f32_s32(expBits));
    const uint32x4_t notNan = vceqq_f32(x, x);
    return vbslq_f32(notNan, result, x);
}

template <typename T>
static SD_INLINE float32x4_t convLoad4Neon_(const T* ptr) {
    if constexpr (std::is_same<T, float>::value) {
        return vld1q_f32(ptr);
    } else if constexpr (std::is_same<T, float16>::value) {
        return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(reinterpret_cast<const uint16_t*>(ptr))));
    } else if constexpr (std::is_same<T, bfloat16>::value) {
        return vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(reinterpret_cast<const uint16_t*>(ptr)), 16));
    } else {
        alignas(16) float tmp[4] = {
            static_cast<float>(ptr[0]), static_cast<float>(ptr[1]),
            static_cast<float>(ptr[2]), static_cast<float>(ptr[3])};
        return vld1q_f32(tmp);
    }
}

template <typename T>
static SD_INLINE void convStore4Neon_(T* ptr, float32x4_t v) {
    if constexpr (std::is_same<T, float>::value) {
        vst1q_f32(ptr, v);
    } else if constexpr (std::is_same<T, float16>::value) {
        vst1_u16(reinterpret_cast<uint16_t*>(ptr), vreinterpret_u16_f16(vcvt_f16_f32(v)));
    } else {
        alignas(16) float tmp[4];
        vst1q_f32(tmp, v);
        for (int j = 0; j < 4; ++j) ptr[j] = static_cast<T>(tmp[j]);
    }
}

template <typename X, typename W, typename S>
static void causalConv1dNeonSingleStepRange_(
    LongType startBlock, LongType stopBlock, LongType numBlocksPerBatch,
    LongType D, LongType K,
    const X* xBuf, const W* wBuf, const X* bBuf,
    const S* sInBuf, X* outBuf, S* sOutBuf,
    int activation,
    LongType xS0, LongType wChanStride, LongType wDimStride,
    LongType oS0, LongType soS0, LongType soS1, LongType soS2,
    LongType siS0, LongType siS1, LongType siS2) {
    const float32x4_t vZero = vdupq_n_f32(0.0f);
    const float32x4_t vOne = vdupq_n_f32(1.0f);
    const bool packedK4F32 = (K == 4) && std::is_same<W, float>::value && std::is_same<S, float>::value &&
                             wChanStride == 4 && wDimStride == 1 &&
                             soS1 == 3 && soS2 == 1 &&
                             (sInBuf == nullptr || (siS1 == 3 && siS2 == 1));

    for (LongType blk = startBlock; blk < stopBlock; ++blk) {
        const LongType b = blk / numBlocksPerBatch;
        const LongType d0 = (blk % numBlocksPerBatch) * 4;
        if (d0 + 4 <= D) {
            const float32x4_t vx = convLoad4Neon_<X>(xBuf + b * xS0 + d0);
            float32x4_t sum = vZero;
            if (packedK4F32) {
                if constexpr (std::is_same<W, float>::value && std::is_same<S, float>::value) {
                    const float32x4x4_t vw = vld4q_f32(wBuf + d0 * 4);
                    float32x4_t s0 = vZero, s1 = vZero, s2 = vZero;
                    if (sInBuf != nullptr) {
                        const float32x4x3_t vs = vld3q_f32(sInBuf + b * siS0 + d0 * 3);
                        s0 = vs.val[0];
                        s1 = vs.val[1];
                        s2 = vs.val[2];
                    }
                    sum = convAddNeon_(sum, convMulNeon_(vw.val[3], vx));
                    sum = convAddNeon_(sum, convMulNeon_(vw.val[2], s2));
                    sum = convAddNeon_(sum, convMulNeon_(vw.val[1], s1));
                    sum = convAddNeon_(sum, convMulNeon_(vw.val[0], s0));
                    float32x4x3_t nextState;
                    nextState.val[0] = s1;
                    nextState.val[1] = s2;
                    nextState.val[2] = vx;
                    vst3q_f32(sOutBuf + b * soS0 + d0 * 3, nextState);
                }
            } else {
                // General K <= 16 single-step NEON path
                S sInRaw[CONV_NEON_MAX_K][4];
                float32x4_t vState[CONV_NEON_MAX_K];
                if (sInBuf != nullptr) {
                    for (LongType s = 0; s < K - 1; ++s) {
                        alignas(16) float sTmp[4];
                        for (int j = 0; j < 4; ++j) {
                            const S sv = sInBuf[b * siS0 + (d0 + j) * siS1 + s * siS2];
                            sInRaw[s][j] = sv;
                            sTmp[j] = static_cast<float>(sv);
                        }
                        vState[s] = vld1q_f32(sTmp);
                    }
                }
                for (LongType kk = 0; kk < K; ++kk) {
                    alignas(16) float wTmp[4];
                    const LongType wIdx = (K - 1 - kk) * wDimStride;
                    for (int j = 0; j < 4; ++j) {
                        wTmp[j] = static_cast<float>(wBuf[(d0 + j) * wChanStride + wIdx]);
                    }
                    const float32x4_t vw = vld1q_f32(wTmp);
                    const float32x4_t xVal = (kk == 0)
                                                 ? vx
                                                 : ((sInBuf != nullptr && (K - 1 - kk) >= 0) ? vState[K - 1 - kk] : vZero);
                    sum = convAddNeon_(sum, convMulNeon_(vw, xVal));
                }
                for (LongType kk = 0; kk < K - 1; ++kk) {
                    const LongType srcT = 1 - (K - 1) + kk;
                    if (srcT >= 0) {
                        const X* xp = xBuf + b * xS0 + d0;
                        for (int j = 0; j < 4; ++j) {
                            sOutBuf[b * soS0 + (d0 + j) * soS1 + kk * soS2] = static_cast<S>(xp[j]);
                        }
                    } else if (sInBuf != nullptr && (K - 1) + srcT >= 0) {
                        const LongType sIdx = (K - 1) + srcT;
                        for (int j = 0; j < 4; ++j) {
                            sOutBuf[b * soS0 + (d0 + j) * soS1 + kk * soS2] = sInRaw[sIdx][j];
                        }
                    } else {
                        for (int j = 0; j < 4; ++j) {
                            sOutBuf[b * soS0 + (d0 + j) * soS1 + kk * soS2] = static_cast<S>(0);
                        }
                    }
                }
            }

            if (bBuf != nullptr) {
                sum = convAddNeon_(sum, convLoad4Neon_<X>(bBuf + d0));
            }
            if (activation == 1) {
                const float32x4_t expVal = convFastExpNeon_(vnegq_f32(sum));
                float32x4_t denom = convAddNeon_(vOne, expVal);
                float32x4_t sig = vdivq_f32(vOne, denom);
                asm("" : "+w"(sig));
                sum = convMulNeon_(sum, sig);
            }
            convStore4Neon_<X>(outBuf + b * oS0 + d0, sum);
        } else {
            for (LongType d = d0; d < D; ++d) {
                float sum = 0.0f;
                for (LongType kk = 0; kk < K; ++kk) {
                    float xVal = 0.0f;
                    if (kk == 0) {
                        xVal = static_cast<float>(xBuf[b * xS0 + d]);
                    } else if (sInBuf != nullptr && (K - 1 - kk) >= 0) {
                        xVal = static_cast<float>(sInBuf[b * siS0 + d * siS1 + (K - 1 - kk) * siS2]);
                    }
                    const float wVal = static_cast<float>(wBuf[d * wChanStride + (K - 1 - kk) * wDimStride]);
                    sum = convAdd<float>(sum, convMul<float>(wVal, xVal));
                }
                if (bBuf != nullptr) sum = convAdd<float>(sum, static_cast<float>(bBuf[d]));
                if (activation == 1) {
                    const float sig = convDiv<float>(1.0f, convAdd<float>(1.0f, convFastExp<float>(-sum)));
                    sum = convMul<float>(sum, sig);
                }
                outBuf[b * oS0 + d] = static_cast<X>(sum);
                for (LongType kk = 0; kk < K - 1; ++kk) {
                    const LongType srcT = 1 - (K - 1) + kk;
                    S val = static_cast<S>(0);
                    if (srcT >= 0) {
                        val = static_cast<S>(xBuf[b * xS0 + d]);
                    } else if (sInBuf != nullptr && (K - 1) + srcT >= 0) {
                        val = sInBuf[b * siS0 + d * siS1 + ((K - 1) + srcT) * siS2];
                    }
                    sOutBuf[b * soS0 + d * soS1 + kk * soS2] = val;
                }
            }
        }
    }
}

template <typename X, typename W, typename S>
static void causalConv1dNeonSingleStep_(
    LongType B, LongType D, LongType K,
    const X* xBuf, const W* wBuf, const X* bBuf,
    const S* sInBuf, X* outBuf, S* sOutBuf,
    int activation,
    LongType xS0, LongType wChanStride, LongType wDimStride,
    LongType oS0, LongType soS0, LongType soS1, LongType soS2,
    LongType siS0, LongType siS1, LongType siS2) {
    const LongType numBlocksPerBatch = (D + 3) / 4;
    const LongType totalBlocks = B * numBlocksPerBatch;
    const LongType totalElems = B * D;
    const LongType maxThreads = std::min<LongType>(
        4, std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));

    if (totalElems >= 2048 && totalBlocks >= 8 && maxThreads >= 2) {
        const int numTasks = static_cast<int>(std::min<LongType>(maxThreads, totalBlocks));
        struct ConvNeonCtx {
            LongType totalBlocks, numBlocksPerBatch, D, K;
            const X* xBuf;
            const W* wBuf;
            const X* bBuf;
            const S* sInBuf;
            X* outBuf;
            S* sOutBuf;
            int activation;
            LongType xS0, wChanStride, wDimStride, oS0, soS0, soS1, soS2, siS0, siS1, siS2;
            int workers;
        } ctx{totalBlocks, numBlocksPerBatch, D, K, xBuf, wBuf, bBuf, sInBuf, outBuf, sOutBuf,
              activation, xS0, wChanStride, wDimStride, oS0, soS0, soS1, soS2, siS0, siS1, siS2, numTasks};
        auto spinFn = +[](int taskId, void* raw) {
            auto* c = static_cast<ConvNeonCtx*>(raw);
            const LongType b0 = (static_cast<LongType>(taskId) * c->totalBlocks) / c->workers;
            const LongType b1 = (static_cast<LongType>(taskId + 1) * c->totalBlocks) / c->workers;
            if (b0 < b1) {
                causalConv1dNeonSingleStepRange_<X, W, S>(
                    b0, b1, c->numBlocksPerBatch, c->D, c->K,
                    c->xBuf, c->wBuf, c->bBuf, c->sInBuf, c->outBuf, c->sOutBuf,
                    c->activation, c->xS0, c->wChanStride, c->wDimStride,
                    c->oS0, c->soS0, c->soS1, c->soS2, c->siS0, c->siS1, c->siS2);
            }
        };
        if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) {
            return;
        }
    }
    causalConv1dNeonSingleStepRange_<X, W, S>(
        0, totalBlocks, numBlocksPerBatch, D, K,
        xBuf, wBuf, bBuf, sInBuf, outBuf, sOutBuf,
        activation, xS0, wChanStride, wDimStride,
        oS0, soS0, soS1, soS2, siS0, siS1, siS2);
}
#endif

template <typename S>
static inline void zeroPrefixTailCpu_(NDArray* prefixOut, LongType effectiveLen,
                                      LongType B, LongType D, LongType stateLen,
                                      LongType pS0, LongType pS1, LongType pS2, LongType pS3) {
    if (prefixOut == nullptr || stateLen <= 0 || B <= 0 || D <= 0) return;
    const LongType prefixW = prefixOut->sizeAt(0);
    if (effectiveLen >= prefixW) return;
    S* prefixBase = prefixOut->bufferAsT<S>();
    const S zeroS = static_cast<S>(0);
    for (LongType mIdx = effectiveLen; mIdx < prefixW; ++mIdx) {
        const LongType mBase = mIdx * pS0;
        for (LongType b = 0; b < B; ++b) {
            const LongType mbBase = mBase + b * pS1;
            for (LongType d = 0; d < D; ++d) {
                const LongType mbdBase = mbBase + d * pS2;
                for (LongType kk = 0; kk < stateLen; ++kk) {
                    prefixBase[mbdBase + kk * pS3] = zeroS;
                }
            }
        }
    }
}

template <typename X, typename W, typename S>
static void causalConv1d_(LaunchContext* context, NDArray* x, NDArray* weight, NDArray* bias,
                           NDArray* stateIn, NDArray* actualLen, NDArray* output, NDArray* stateOut,
                           NDArray* prefixOut, int activation, int wFormat, LongType dilation) {
    using PromotedT = typename sd::math::promote_type3<X, W, S>::type;
    using AccT = typename simdOps::AggregateType<PromotedT>::type;

    const auto B = x->sizeAt(0);
    const auto L = x->sizeAt(1);
    const auto D = x->sizeAt(2);
    const auto K = (wFormat == 0) ? weight->sizeAt(1) : weight->sizeAt(0);
    const LongType stateLen = (K - 1) * dilation;
    LongType effectiveLen = L;
    if (actualLen != nullptr) {
        if (actualLen->dataType() == DataType::INT64 && actualLen->buffer() != nullptr) {
            effectiveLen = *actualLen->bufferAsT<LongType>();
        } else {
            effectiveLen = actualLen->e<LongType>(0);
        }
        if (effectiveLen < 0) effectiveLen = 0;
        if (effectiveLen > L) effectiveLen = L;
    }

    const X* xBuf = x->bufferAsT<X>();
    const W* wBuf = weight->bufferAsT<W>();
    const X* bBuf = bias != nullptr ? bias->bufferAsT<X>() : nullptr;
    const S* sInBuf = stateIn != nullptr ? stateIn->bufferAsT<S>() : nullptr;
    const bool emitFloat32Out = (output->dataType() == DataType::FLOAT32 && x->dataType() != DataType::FLOAT32);
    if (!emitFloat32Out && output->dataType() != x->dataType()) {
        THROW_EXCEPTION("causalConv1d: output dtype must match activation dtype (or FLOAT32 for HALF/BFLOAT16)");
    }
    X* outBuf = emitFloat32Out ? nullptr : output->bufferAsT<X>();
    float* outF32Buf = emitFloat32Out ? output->bufferAsT<float>() : nullptr;
    S* sOutBuf = stateOut->bufferAsT<S>();

    const auto xS0 = x->strideAt(0), xS1 = x->strideAt(1), xS2 = x->strideAt(2);
    // wFormat=0 [D,K]: wChanStride=strideAt(0), wDimStride=strideAt(1)
    // wFormat=1 [K,D]: wDimStride=strideAt(0), wChanStride=strideAt(1)
    const LongType wChanStride = (wFormat == 0) ? weight->strideAt(0) : weight->strideAt(1);
    const LongType wDimStride  = (wFormat == 0) ? weight->strideAt(1) : weight->strideAt(0);
    const LongType bS0 = bias != nullptr ? bias->strideAt(0) : 0;
    const auto oS0 = output->strideAt(0), oS1 = output->strideAt(1), oS2 = output->strideAt(2);
    const auto soS0 = stateOut->strideAt(0), soS1 = stateOut->strideAt(1), soS2 = stateOut->strideAt(2);

    LongType siS0 = 0, siS1 = 0, siS2 = 0;
    if (stateIn != nullptr) {
        siS0 = stateIn->strideAt(0);
        siS1 = stateIn->strideAt(1);
        siS2 = stateIn->strideAt(2);
    }
    // prefixOut [W, B, D, K-1] through its own strides: a caller's view (a slice of a wider checkpoint buffer, a
    // permuted layout) is written where its coordinates are, never at a dense row-major offset.
    LongType pS0 = 0, pS1 = 0, pS2 = 0, pS3 = 0;
    if (prefixOut != nullptr) {
        pS0 = prefixOut->strideAt(0);
        pS1 = prefixOut->strideAt(1);
        pS2 = prefixOut->strideAt(2);
        pS3 = prefixOut->strideAt(3);
    }

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
    if constexpr (std::is_same<AccT, float>::value) {
        static const bool hasAvx2 = __builtin_cpu_supports("avx2");
        if (!emitFloat32Out && hasAvx2 && dilation == 1 && K >= 1 && K <= CONV_AVX2_MAX_K && L >= 1 && xS2 == 1 && oS2 == 1 &&
            (bBuf == nullptr || bS0 == 1)) {
            S* prefixBase = prefixOut != nullptr ? prefixOut->bufferAsT<S>() : nullptr;
            const LongType prefixW = prefixOut != nullptr ? prefixOut->sizeAt(0) : 0;
            const bool logTiming = DSP_DIAG_ENABLED(TIMING);
            const auto t0 = logTiming ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            causalConv1dAvx2_<X, W, S>(B, L, D, K, effectiveLen, xBuf, wBuf, bBuf, sInBuf, outBuf, sOutBuf,
                                       prefixBase, prefixW, activation,
                                       xS0, xS1, wChanStride, wDimStride, oS0, oS1,
                                       soS0, soS1, soS2, siS0, siS1, siS2, pS0, pS1, pS2, pS3);
            zeroPrefixTailCpu_<S>(prefixOut, effectiveLen, B, D, stateLen, pS0, pS1, pS2, pS3);
            if (logTiming) {
                static std::atomic<int> loggedAvx2{0};
                static std::atomic<int> loggedDecode{0};
                if ((L == 1 && loggedDecode.fetch_add(1, std::memory_order_relaxed) < 2) ||
                    (L > 1 && loggedAvx2.fetch_add(1, std::memory_order_relaxed) < 2)) {
                    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                    DSP_DIAG(TIMING, "causal_conv1d_cpu AVX2 B=%lld L=%lld D=%lld K=%lld effL=%lld dt=(%d,%d,%d) xS2=%lld oS2=%lld us=%.1f",
                             (long long)B, (long long)L, (long long)D, (long long)K, (long long)effectiveLen,
                             (int)x->dataType(), (int)weight->dataType(), (int)(stateIn ? stateIn->dataType() : x->dataType()),
                             (long long)xS2, (long long)oS2, us);
                }
            }
            return;
        }
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    if constexpr (std::is_same<AccT, float>::value) {
        if (!emitFloat32Out && dilation == 1 && L == 1 && effectiveLen == 1 && prefixOut == nullptr &&
            K >= 1 && K <= CONV_NEON_MAX_K && xS2 == 1 && oS2 == 1 && (bBuf == nullptr || bS0 == 1)) {
            causalConv1dNeonSingleStep_<X, W, S>(
                B, D, K, xBuf, wBuf, bBuf, sInBuf, outBuf, sOutBuf,
                activation, xS0, wChanStride, wDimStride,
                oS0, soS0, soS1, soS2, siS0, siS1, siS2);
            return;
        }
    }
#endif
    const bool logScalarTiming = DSP_DIAG_ENABLED(TIMING);
    const auto tScalar0 = logScalarTiming ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    // Parallel over batch * channels
    auto func = PRAGMA_THREADS_FOR {
        for (auto bd = start; bd < stop; ++bd) {
            const LongType b = bd / D;
            const LongType d = bd % D;

            // Causal convolution matching PyTorch F.conv1d with left-padding:
            //   F.conv1d(x, w.unsqueeze(1), padding=K-1)[:, :, :L]
            // With left-padding + truncation, weight[K-1] multiplies x[t] (current),
            // weight[0] multiplies x[t-K+1] (oldest). We iterate lag kk from 0..K-1
            // where srcT = t - kk, so kk=0 is current timestep. Map to weight index
            // K-1-kk so weight[K-1] hits current input.
            for (LongType t = 0; t < L; ++t) {
                AccT sum = static_cast<AccT>(0);
                for (LongType kk = 0; kk < K; ++kk) {
                    LongType srcT = t - kk * dilation;
                    AccT xVal;
                    if (srcT >= 0) {
                        xVal = static_cast<AccT>(xBuf[b * xS0 + srcT * xS1 + d * xS2]);
                    } else if (sInBuf != nullptr) {
                        LongType stateIdx = stateLen + srcT;
                        xVal = stateIdx >= 0
                            ? static_cast<AccT>(sInBuf[b * siS0 + d * siS1 + stateIdx * siS2])
                            : static_cast<AccT>(0);
                    } else {
                        xVal = static_cast<AccT>(0);
                    }
                    const AccT weightValue = static_cast<AccT>(
                        wBuf[d * wChanStride + (K - 1 - kk) * wDimStride]);
                    const AccT product = convMul<AccT>(weightValue, xVal);
                    sum = convAdd<AccT>(sum, product);
                }

                if (bBuf != nullptr) {
                    sum = convAdd<AccT>(sum, static_cast<AccT>(bBuf[d * bS0]));
                }

                if (activation == 1) {
                    const AccT one = static_cast<AccT>(1);
                    const AccT sigmoid = convDiv<AccT>(
                        one, convAdd<AccT>(
                            one, convFastExp<AccT>(-sum)));
                    sum = convMul<AccT>(sum, sigmoid);
                }

                const LongType outIdx = b * oS0 + t * oS1 + d * oS2;
                if (outF32Buf != nullptr) {
                    outF32Buf[outIdx] = static_cast<float>(static_cast<X>(sum));
                } else {
                    outBuf[outIdx] = static_cast<X>(sum);
                }
            }

            // Update conv state from the last (K-1)*dilation real timesteps, not fixed-buffer padding.
            // The slots are walked in ascending order, and slot kk reads stateIn slots effectiveLen + kk and m + kk
            // (m >= 1), both >= kk, which no earlier step of this row has written: stateIn and stateOut may be the
            // same view (ArrayByteOverlap::IN_PLACE).
            // The same srcT resolution evaluated at prefix boundaries m = 1..effectiveLen
            // yields the per-prefix history slots the decoder selects after partial commits.
            S* prefixBase = nullptr;
            if (prefixOut != nullptr) {
                prefixBase = prefixOut->bufferAsT<S>();
            }
            const LongType prefixW =
                prefixOut != nullptr ? prefixOut->sizeAt(0) : 0;
            for (LongType kk = 0; kk < stateLen; ++kk) {
                LongType srcT = effectiveLen - stateLen + kk;
                S val = static_cast<S>(0);
                if (srcT >= 0) {
                    val = static_cast<S>(xBuf[b * xS0 + srcT * xS1 + d * xS2]);
                } else if (sInBuf != nullptr) {
                    LongType stateIdx = stateLen + srcT;
                    if (stateIdx >= 0) {
                        val = sInBuf[b * siS0 + d * siS1 + stateIdx * siS2];
                    }
                }
                sOutBuf[b * soS0 + d * soS1 + kk * soS2] = val;

                if (prefixBase != nullptr) {
                    for (LongType m = 1; m <= effectiveLen && m - 1 < prefixW; ++m) {
                        // history_m: slot kk stores concat(stateIn, x)[m - stateLen + kk].
                        LongType pSrcT = m - stateLen + kk;
                        S pVal = static_cast<S>(0);
                        if (pSrcT >= 0) {
                            pVal = static_cast<S>(xBuf[b * xS0 + pSrcT * xS1 + d * xS2]);
                        } else if (sInBuf != nullptr) {
                            LongType pStateIdx = stateLen + pSrcT;
                            if (pStateIdx >= 0) {
                                pVal = sInBuf[b * siS0 + d * siS1 + pStateIdx * siS2];
                            }
                        }
                        prefixBase[(m - 1) * pS0 + b * pS1 + d * pS2 + kk * pS3] = pVal;
                    }
                }
            }
        }
    };
    samediff::Threads::parallel_tad(func, 0, B * D);
    zeroPrefixTailCpu_<S>(prefixOut, effectiveLen, B, D, stateLen, pS0, pS1, pS2, pS3);
    if (logScalarTiming) {
        static std::atomic<int> loggedScalar{0};
        if (loggedScalar.fetch_add(1, std::memory_order_relaxed) < 3) {
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tScalar0).count();
            DSP_DIAG(TIMING, "causal_conv1d_cpu SCALAR B=%lld L=%lld D=%lld K=%lld effL=%lld dt=(%d,%d,%d) xS2=%lld oS2=%lld bS0=%lld us=%.1f",
                     (long long)B, (long long)L, (long long)D, (long long)K, (long long)effectiveLen,
                     (int)x->dataType(), (int)weight->dataType(), (int)(stateIn ? stateIn->dataType() : x->dataType()),
                     (long long)xS2, (long long)oS2, (long long)bS0, us);
        }
    }
}

void causalConv1d(LaunchContext* context, NDArray* x, NDArray* weight, NDArray* bias,
                   NDArray* stateIn, NDArray* actualLen, NDArray* output, NDArray* stateOut,
                   int activation, int wFormat, LongType dilation) {
    causalConv1dWithPrefix(context, x, weight, bias, stateIn, actualLen,
                           output, stateOut, nullptr, activation, wFormat, dilation);
}

void causalConv1dWithPrefix(LaunchContext* context, NDArray* x, NDArray* weight, NDArray* bias,
                            NDArray* stateIn, NDArray* actualLen, NDArray* output, NDArray* stateOut,
                            NDArray* prefixOut, int activation, int wFormat, LongType dilation) {
    if (prefixOut != nullptr && actualLen == nullptr) {
        THROW_EXCEPTION("causalConv1dWithPrefix: prefix capture requires an actualLen input");
    }
    if (dilation < 1) {
        THROW_EXCEPTION("causalConv1d: dilation must be >= 1");
    }
    const auto K = (wFormat == 0) ? weight->sizeAt(1) : weight->sizeAt(0);
    const LongType stateLen = (K - 1) * dilation;
    // The storage contract, on the bytes each view addresses (array/ArrayByteOverlap.h, ADR-0141). Every operand is
    // read and written through its own strides, so two views of one buffer that share no byte -- disjoint
    // interleavings included -- are independent. The former flat [buffer(), buffer() + length * width) test refused
    // those, admitted two different views starting at one address, and was skipped for stateIn / stateOut whenever a
    // prefix output was present.
    if (prefixOut != nullptr) {
        // Prefix snapshots share no byte with the retained history, the incoming history or the activations.
        if (prefixOut->rankOf() != 4 || prefixOut->sizeAt(1) != x->sizeAt(0)
                || prefixOut->sizeAt(2) != x->sizeAt(2) || prefixOut->sizeAt(3) != stateLen
                || prefixOut->sizeAt(0) < x->sizeAt(1)) {
            THROW_EXCEPTION("causalConv1dWithPrefix: prefixOut capacity/layout mismatch for [W,B,D,(K-1)*dilation]");
        }
        const bool aliasesStateIn =
            stateIn != nullptr && classifyArrayByteOverlap(stateIn, prefixOut) != ArrayByteOverlap::DISJOINT;
        const bool aliasesStateOut = classifyArrayByteOverlap(stateOut, prefixOut) != ArrayByteOverlap::DISJOINT;
        const bool aliasesOutput = classifyArrayByteOverlap(output, prefixOut) != ArrayByteOverlap::DISJOINT;
        if (aliasesStateIn || aliasesStateOut || aliasesOutput) {
            THROW_EXCEPTION("causalConv1dWithPrefix: prefixOut must not overlap stateIn, stateOut, or output");
        }
    }
    // stateIn / stateOut, with or without a prefix output: the SAME view is in-place history reuse (each row's state
    // update walks its slots in ascending order, reading before it writes; causalConv1d_); any other sharing has no
    // defined result.
    if (stateIn != nullptr && classifyArrayByteOverlap(stateIn, stateOut) == ArrayByteOverlap::MAY_OVERLAP) {
        THROW_EXCEPTION("causalConv1d: stateIn partially overlaps stateOut");
    }
#if defined(SD_CUDA) || defined(SD_VULKAN)
    NDArray::preparePrimaryUse({output, stateOut}, {x, weight, bias, actualLen});
    if (stateIn != nullptr) NDArray::preparePrimaryUse({}, {stateIn});
    // prefixOut is fully written (live slots < effectiveLen hold history, tail slots [effectiveLen, W) are zero-filled).
    if (prefixOut != nullptr) NDArray::preparePrimaryUse({prefixOut}, {});
#endif

    const auto stateType = stateIn != nullptr ? stateIn->dataType() : x->dataType();
    BUILD_TRIPLE_SELECTOR(x->dataType(), weight->dataType(), stateType, causalConv1d_,
        (context, x, weight, bias, stateIn, actualLen, output, stateOut, prefixOut, activation, wFormat, dilation),
        SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);

#if defined(SD_CUDA) || defined(SD_VULKAN)
    NDArray::registerPrimaryUse({output, stateOut}, {x, weight, bias, actualLen});
    if (stateIn != nullptr) NDArray::registerPrimaryUse({}, {stateIn});
    if (prefixOut != nullptr) NDArray::registerPrimaryUse({prefixOut}, {});
#endif
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
