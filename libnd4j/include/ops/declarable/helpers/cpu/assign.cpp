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
#include <cstdint>
#include <cstring>
#include <type_traits>
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <helpers/cpu/x86_cpu_features.h>
#include <immintrin.h>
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
    }
#endif
    for (sd::LongType i = 0; i < len; ++i) {
        zBuffer[i] = sd::sd_cast<X, Z>(xBuffer[i]);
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
            if (xBuffer != zBuffer && len > 0) {
                const size_t totalBytes = static_cast<size_t>(len) * sizeof(X);
                if (totalBytes > 262144) {
                    const uint8_t* srcB = reinterpret_cast<const uint8_t*>(xBuffer);
                    uint8_t* dstB = reinterpret_cast<uint8_t*>(zBuffer);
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
            return;
        }
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        auto dispatchAssignRange = [&](auto rangeFn) {
            if (len <= 16384) {
                rangeFn(0, len);
                return;
            }
            const int maxT = std::max(1, sd::Environment::getInstance().maxMasterThreads());
            const int physMax = std::min(16, maxT);
            if (len <= 524288) {
                const int spinWorkers = static_cast<int>(
                    std::max<LongType>(2, std::min<LongType>(std::min(8, physMax), len / 8192)));
                struct AssignSpinCtx {
                    decltype(&rangeFn) fn;
                    LongType len;
                    int numWorkers;
                };
                AssignSpinCtx sctx{&rangeFn, len, spinWorkers};
                auto spinFn = [](int tid, void* raw) {
                    const auto* c = static_cast<const AssignSpinCtx*>(raw);
                    const LongType blocks = (c->len + 31) / 32;
                    const LongType base = blocks / c->numWorkers;
                    const LongType rem = blocks % c->numWorkers;
                    const LongType b0 = tid * base + (tid < rem ? tid : rem);
                    const LongType b1 = b0 + base + (tid < rem ? 1 : 0);
                    const LongType s = b0 * 32;
                    const LongType e = (b1 * 32 < c->len) ? (b1 * 32) : c->len;
                    if (s < e) (*c->fn)(s, e);
                };
                if (sd::detail::tryRunCpuDecodeSpinTasks(spinWorkers, spinFn, &sctx)) {
                    return;
                }
                if (len <= 65536) {
                    rangeFn(0, len);
                    return;
                }
            }
            const LongType numThreads =
                std::max<LongType>(1, std::min<LongType>(physMax, len / 16384));
            if (numThreads >= 2) {
                const int nW = static_cast<int>(numThreads);
                struct AssignWideCtx {
                    decltype(&rangeFn) fn;
                    LongType len;
                    int numWorkers;
                } wctx{&rangeFn, len, nW};
                auto wideFn = +[](int tid, void* raw) {
                    const auto* c = static_cast<const AssignWideCtx*>(raw);
                    const LongType blocks = (c->len + 31) / 32;
                    const LongType base = blocks / c->numWorkers;
                    const LongType rem = blocks % c->numWorkers;
                    const LongType b0 = tid * base + (tid < rem ? tid : rem);
                    const LongType b1 = b0 + base + (tid < rem ? 1 : 0);
                    const LongType s = b0 * 32;
                    const LongType e = (b1 * 32 < c->len) ? (b1 * 32) : c->len;
                    if (s < e) (*c->fn)(s, e);
                };
                const bool ranSpin = (nW <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                                         ? sd::detail::tryRunCpuDecodeSpinTasks(nW, wideFn, &wctx)
                                         : (nW <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                                            sd::detail::tryRunCpuWideSpinTasks(nW, wideFn, &wctx));
                if (ranSpin) return;
            }
            auto func = PRAGMA_THREADS_FOR { rangeFn(start, stop); };
            samediff::Threads::parallel_for(func, 0, len, 1, numThreads);
        };
        if constexpr (std::is_same<X, float>::value && std::is_same<Z, float16>::value) {
            if (len >= 8 && assignHasAvx2F16c_()) {
                auto* dstBits = reinterpret_cast<uint16_t*>(zBuffer);
                dispatchAssignRange([&](LongType s, LongType e) { assignF32ToF16RangeAvx2_(xBuffer, dstBits, s, e); });
                return;
            }
        } else if constexpr (std::is_same<X, float16>::value && std::is_same<Z, float>::value) {
            if (len >= 8 && assignHasAvx2F16c_()) {
                const auto* srcBits = reinterpret_cast<const uint16_t*>(xBuffer);
                dispatchAssignRange([&](LongType s, LongType e) { assignF16ToF32RangeAvx2_(srcBits, zBuffer, s, e); });
                return;
            }
        } else if constexpr (std::is_same<X, float>::value && std::is_same<Z, bfloat16>::value) {
            if (len >= 8 && assignHasAvx2_()) {
                auto* dstBits = reinterpret_cast<uint16_t*>(zBuffer);
                dispatchAssignRange([&](LongType s, LongType e) { assignF32ToBF16RangeAvx2_(xBuffer, dstBits, s, e); });
                return;
            }
        } else if constexpr (std::is_same<X, bfloat16>::value && std::is_same<Z, float>::value) {
            if (len >= 8 && assignHasAvx2_()) {
                const auto* srcBits = reinterpret_cast<const uint16_t*>(xBuffer);
                dispatchAssignRange([&](LongType s, LongType e) { assignBF16ToF32RangeAvx2_(srcBits, zBuffer, s, e); });
                return;
            }
        } else if constexpr (std::is_same<X, float16>::value && std::is_same<Z, bfloat16>::value) {
            if (len >= 16 && assignHasAvx2F16c_()) {
                const auto* srcBits = reinterpret_cast<const uint16_t*>(xBuffer);
                auto* dstBits = reinterpret_cast<uint16_t*>(zBuffer);
                dispatchAssignRange([&](LongType s, LongType e) { assignF16ToBF16RangeAvx2_(srcBits, dstBits, s, e); });
                return;
            }
        } else if constexpr (std::is_same<X, bfloat16>::value && std::is_same<Z, float16>::value) {
            if (len >= 16 && assignHasAvx2F16c_()) {
                const auto* srcBits = reinterpret_cast<const uint16_t*>(xBuffer);
                auto* dstBits = reinterpret_cast<uint16_t*>(zBuffer);
                dispatchAssignRange([&](LongType s, LongType e) { assignBF16ToF16RangeAvx2_(srcBits, dstBits, s, e); });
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
            auto rowFunc = PRAGMA_THREADS_FOR {
                sd::LongType coords[SD_MAX_RANK];
                for (auto row = start; row < stop; ++row) {
                    INDEX2COORDS(row, outerRank, xShape, coords);
                    sd::LongType xOff = 0, zOff = 0;
                    for (int d = 0; d < outerRank; ++d) {
                        xOff += coords[d] * xStride[d];
                        zOff += coords[d] * zStride[d];
                    }
                    assignContiguousChunk_<X, Z>(xBuffer + xOff, zBuffer + zOff, innerLen);
                }
            };
            if (numRows <= 1 || len <= 8192) {
                rowFunc(0, 0, numRows, 1);
            } else {
                const sd::LongType envMax = std::max<sd::LongType>(
                    1, static_cast<sd::LongType>(sd::Environment::getInstance().maxMasterThreads()));
                const sd::LongType tierCap = (len <= 262144) ? std::min<sd::LongType>(8, envMax) : std::min<sd::LongType>(16, envMax);
                const sd::LongType desired = std::max<sd::LongType>(2, len / 8192);
                const int nW = static_cast<int>(std::min<sd::LongType>(std::min<sd::LongType>(tierCap, desired), numRows));
                bool ranSpin = false;
                if (nW >= 2) {
                    struct RowAssignSpinCtx {
                        decltype(&rowFunc) fn;
                        sd::LongType numRows;
                        int workers;
                    } rctx{&rowFunc, numRows, nW};
                    auto rowSpinFn = +[](int tid, void* raw) {
                        const auto* c = static_cast<const RowAssignSpinCtx*>(raw);
                        const sd::LongType r0 = (static_cast<sd::LongType>(tid) * c->numRows) / c->workers;
                        const sd::LongType r1 = (static_cast<sd::LongType>(tid + 1) * c->numRows) / c->workers;
                        if (r0 < r1) (*c->fn)(static_cast<uint64_t>(tid), r0, r1, 1);
                    };
                    ranSpin = (nW <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                                  ? sd::detail::tryRunCpuDecodeSpinTasks(nW, rowSpinFn, &rctx)
                                  : (nW <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                                     sd::detail::tryRunCpuWideSpinTasks(nW, rowSpinFn, &rctx));
                }
                if (!ranSpin) {
                    if (len <= 32768) {
                        rowFunc(0, 0, numRows, 1);
                    } else {
                        samediff::Threads::parallel_tad(rowFunc, 0, numRows, 1, std::max<sd::LongType>(1, nW));
                    }
                }
            }
            return;
        }
    }

    auto func = PRAGMA_THREADS_FOR {
        for (auto i = start; i < stop; i++) {
            sd::LongType xCoords[SD_MAX_RANK], zCoords[SD_MAX_RANK];
            sd::LongType xOffset, zOffset;

            INDEX2COORDS(i, zRank, zShape, zCoords);
            INDEX2COORDS(i, xRank, xShape, xCoords);
            COORDS2INDEX(xRank, xStride, xCoords, xOffset);
            COORDS2INDEX(zRank, zStride, zCoords, zOffset);

            zBuffer[zOffset] = sd::sd_cast<X, Z>(xBuffer[xOffset]);
        }
    };

    if (len <= 4096) {
        func(0, 0, len, 1);
    } else {
        const sd::LongType envMax = std::max<sd::LongType>(
            1, static_cast<sd::LongType>(sd::Environment::getInstance().maxMasterThreads()));
        const sd::LongType tierCap = (len <= 262144) ? std::min<sd::LongType>(8, envMax) : std::min<sd::LongType>(16, envMax);
        const sd::LongType desired = std::max<sd::LongType>(2, len / 4096);
        const int nW = static_cast<int>(std::min<sd::LongType>(tierCap, desired));
        bool ranSpin = false;
        if (nW >= 2) {
            struct GenAssignSpinCtx {
                decltype(&func) fn;
                sd::LongType len;
                int workers;
            } gctx{&func, len, nW};
            auto genSpinFn = +[](int tid, void* raw) {
                const auto* c = static_cast<const GenAssignSpinCtx*>(raw);
                const sd::LongType i0 = (static_cast<sd::LongType>(tid) * c->len) / c->workers;
                const sd::LongType i1 = (static_cast<sd::LongType>(tid + 1) * c->len) / c->workers;
                if (i0 < i1) (*c->fn)(static_cast<uint64_t>(tid), i0, i1, 1);
            };
            ranSpin = (nW <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                          ? sd::detail::tryRunCpuDecodeSpinTasks(nW, genSpinFn, &gctx)
                          : (nW <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                             sd::detail::tryRunCpuWideSpinTasks(nW, genSpinFn, &gctx));
        }
        if (!ranSpin) {
            samediff::Threads::parallel_for(func, 0, len, 1, std::max<sd::LongType>(1, nW));
        }
    }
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
