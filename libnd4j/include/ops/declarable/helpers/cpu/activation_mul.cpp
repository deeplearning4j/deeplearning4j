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
#include <execution/Threads.h>
#include <math/KernelMathConstants.h>
#include <math/templatemath.h>
#include <ops/ops.h>
#include <system/Environment.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <helpers/cpu/x86_cpu_features.h>
#include <immintrin.h>
#endif

namespace sd {
namespace detail {
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
}  // namespace sd

namespace sd {
namespace ops {
namespace helpers {

// ─── SiLU and Mul (SwiGLU) ──────────────────────────────────────────────────

#if NOT_EXCLUDED(OP_swish_mul) || NOT_EXCLUDED(OP_silu_and_mul) || NOT_EXCLUDED(OP_fused_rms_norm_swiglu) || \
    NOT_EXCLUDED(OP_fused_gemm_swiglu)
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static bool actMulHasAvx2_() {
    static const bool supported = __builtin_cpu_supports("avx2");
    return supported;
}

static bool actMulHasAvx2F16c_() {
    static const bool supported = __builtin_cpu_supports("avx2") && sd::cpuSupportsF16c();
    return supported;
}

// 8-wide AVX2 binary32 exp(x) implementing the exact non-FMA operation sequence of ADR-0196
// 8-wide AVX2 binary32 exp(x) for inputs ALREADY clamped to [-88.0f, 88.0f] (plus NaN).
// Implements the EXACT non-FMA operation sequence of ADR-0196 sd::math::kernel::composeExpF32
// (0-ULP bit-identical to sd_expf_raw across [-88.0f, 88.0f] and NaN, eliminating 14 dead
// overflow/underflow/sign-mask vector instructions per 8 elements).
static SD_INLINE __attribute__((target("avx2"))) __m256 actMulExp8F32Avx2_(__m256 x) {
    const __m256 isNan = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
    const __m256 xc = _mm256_andnot_ps(isNan, x);

    const __m256 z = _mm256_mul_ps(xc, _mm256_set1_ps(static_cast<float>(1.44269504088896340736)));
    const __m256 magic = _mm256_set1_ps(12582912.0f);
    const __m256 u = _mm256_add_ps(z, magic);
    const __m256i ki = _mm256_sub_epi32(_mm256_castps_si256(u), _mm256_set1_epi32(0x4b400000));
    const __m256 kf = _mm256_sub_ps(u, magic);

    const __m256 ln2_0 = _mm256_castsi256_ps(_mm256_set1_epi32(0x3f317000));
    const __m256 ln2_1 = _mm256_castsi256_ps(_mm256_set1_epi32(0x3805fc00));
    const __m256 ln2_2 = _mm256_set1_ps(static_cast<float>(1.820635998504146182e-9));
    const __m256 r = _mm256_sub_ps(
        _mm256_sub_ps(_mm256_sub_ps(xc, _mm256_mul_ps(kf, ln2_0)), _mm256_mul_ps(kf, ln2_1)),
        _mm256_mul_ps(kf, ln2_2));

    const __m256 r2 = _mm256_mul_ps(r, r);
    __m256 q = _mm256_set1_ps(static_cast<float>(1.0 / 5040.0));
    q = _mm256_add_ps(_mm256_mul_ps(q, r), _mm256_set1_ps(static_cast<float>(1.0 / 720.0)));
    q = _mm256_add_ps(_mm256_mul_ps(q, r), _mm256_set1_ps(static_cast<float>(1.0 / 120.0)));
    q = _mm256_add_ps(_mm256_mul_ps(q, r), _mm256_set1_ps(static_cast<float>(1.0 / 24.0)));
    q = _mm256_add_ps(_mm256_mul_ps(q, r), _mm256_set1_ps(static_cast<float>(1.0 / 6.0)));
    q = _mm256_add_ps(_mm256_mul_ps(q, r), _mm256_set1_ps(0.5f));
    const __m256 p = _mm256_add_ps(_mm256_set1_ps(1.0f), _mm256_add_ps(r, _mm256_mul_ps(r2, q)));

    const __m256i k1 = _mm256_srai_epi32(ki, 1);
    const __m256i k2 = _mm256_sub_epi32(ki, k1);
    const __m256i bias127 = _mm256_set1_epi32(127);
    const __m256 s1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k1, bias127), 23));
    const __m256 s2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k2, bias127), 23));
    const __m256 res = _mm256_mul_ps(_mm256_mul_ps(p, s1), s2);

    return _mm256_blendv_ps(res, x, isNan);
}

static __attribute__((target("avx2"))) void siluAndMulRangeAvx2F32_(
    const float* gatePtr, const float* upPtr, float* outPtr, LongType start, LongType stop) {
    const __m256 vSign = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int32_t>(0x80000000u)));
    const __m256 vOne = _mm256_set1_ps(1.0f);
    const __m256 vMax88 = _mm256_set1_ps(88.0f);
    const __m256 vMin88 = _mm256_set1_ps(-88.0f);
    LongType i = start;
    for (; i + 16 <= stop; i += 16) {
        const __m256 vx0 = _mm256_loadu_ps(gatePtr + i);
        const __m256 vx1 = _mm256_loadu_ps(gatePtr + i + 8);
        const __m256 vu0 = _mm256_loadu_ps(upPtr + i);
        const __m256 vu1 = _mm256_loadu_ps(upPtr + i + 8);
        // Match sd_exp<float, float>'s [-88, 88] clamp (NaN stays NaN via ordered comparisons).
        __m256 negX0 = _mm256_xor_ps(vx0, vSign);
        __m256 negX1 = _mm256_xor_ps(vx1, vSign);
        negX0 = _mm256_blendv_ps(negX0, vMax88, _mm256_cmp_ps(negX0, vMax88, _CMP_GT_OQ));
        negX1 = _mm256_blendv_ps(negX1, vMax88, _mm256_cmp_ps(negX1, vMax88, _CMP_GT_OQ));
        negX0 = _mm256_blendv_ps(negX0, vMin88, _mm256_cmp_ps(negX0, vMin88, _CMP_LT_OQ));
        negX1 = _mm256_blendv_ps(negX1, vMin88, _mm256_cmp_ps(negX1, vMin88, _CMP_LT_OQ));
        const __m256 expNegX0 = actMulExp8F32Avx2_(negX0);
        const __m256 expNegX1 = actMulExp8F32Avx2_(negX1);
        const __m256 sig0 = _mm256_div_ps(vOne, _mm256_add_ps(vOne, expNegX0));
        const __m256 sig1 = _mm256_div_ps(vOne, _mm256_add_ps(vOne, expNegX1));
        const __m256 silu0 = _mm256_mul_ps(vx0, sig0);
        const __m256 silu1 = _mm256_mul_ps(vx1, sig1);
        _mm256_storeu_ps(outPtr + i, _mm256_mul_ps(silu0, vu0));
        _mm256_storeu_ps(outPtr + i + 8, _mm256_mul_ps(silu1, vu1));
    }
    for (; i + 8 <= stop; i += 8) {
        const __m256 vx = _mm256_loadu_ps(gatePtr + i);
        const __m256 vu = _mm256_loadu_ps(upPtr + i);
        // Match sd_exp<float, float>'s [-88, 88] clamp (NaN stays NaN via ordered comparisons).
        __m256 negX = _mm256_xor_ps(vx, vSign);
        negX = _mm256_blendv_ps(negX, vMax88, _mm256_cmp_ps(negX, vMax88, _CMP_GT_OQ));
        negX = _mm256_blendv_ps(negX, vMin88, _mm256_cmp_ps(negX, vMin88, _CMP_LT_OQ));
        const __m256 expNegX = actMulExp8F32Avx2_(negX);
        const __m256 sig = _mm256_div_ps(vOne, _mm256_add_ps(vOne, expNegX));
        const __m256 silu = _mm256_mul_ps(vx, sig);
        _mm256_storeu_ps(outPtr + i, _mm256_mul_ps(silu, vu));
    }
    for (; i < stop; ++i) {
        const float silu = simdOps::Swish<float>::op(gatePtr[i], nullptr);
        outPtr[i] = silu * upPtr[i];
    }
}

// Non-temporal streaming-store variant for large non-aliasing F32 ranges (>= 4 MiB output):
// avoids write-allocate DRAM reads on the output tensor while keeping 0-ULP bit-identical math.
static __attribute__((target("avx2"))) void siluAndMulRangeAvx2F32Stream_(
    const float* gatePtr, const float* upPtr, float* outPtr, LongType start, LongType stop) {
    const __m256 vSign = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int32_t>(0x80000000u)));
    const __m256 vOne = _mm256_set1_ps(1.0f);
    const __m256 vMax88 = _mm256_set1_ps(88.0f);
    const __m256 vMin88 = _mm256_set1_ps(-88.0f);
    LongType i = start;
    while (i < stop && (reinterpret_cast<uintptr_t>(outPtr + i) & 31u) != 0u) {
        const float silu = simdOps::Swish<float>::op(gatePtr[i], nullptr);
        outPtr[i] = silu * upPtr[i];
        ++i;
    }
    bool didStream = false;
    for (; i + 16 <= stop; i += 16) {
        const __m256 vx0 = _mm256_loadu_ps(gatePtr + i);
        const __m256 vx1 = _mm256_loadu_ps(gatePtr + i + 8);
        const __m256 vu0 = _mm256_loadu_ps(upPtr + i);
        const __m256 vu1 = _mm256_loadu_ps(upPtr + i + 8);
        __m256 negX0 = _mm256_xor_ps(vx0, vSign);
        __m256 negX1 = _mm256_xor_ps(vx1, vSign);
        negX0 = _mm256_blendv_ps(negX0, vMax88, _mm256_cmp_ps(negX0, vMax88, _CMP_GT_OQ));
        negX1 = _mm256_blendv_ps(negX1, vMax88, _mm256_cmp_ps(negX1, vMax88, _CMP_GT_OQ));
        negX0 = _mm256_blendv_ps(negX0, vMin88, _mm256_cmp_ps(negX0, vMin88, _CMP_LT_OQ));
        negX1 = _mm256_blendv_ps(negX1, vMin88, _mm256_cmp_ps(negX1, vMin88, _CMP_LT_OQ));
        const __m256 expNegX0 = actMulExp8F32Avx2_(negX0);
        const __m256 expNegX1 = actMulExp8F32Avx2_(negX1);
        const __m256 sig0 = _mm256_div_ps(vOne, _mm256_add_ps(vOne, expNegX0));
        const __m256 sig1 = _mm256_div_ps(vOne, _mm256_add_ps(vOne, expNegX1));
        const __m256 silu0 = _mm256_mul_ps(vx0, sig0);
        const __m256 silu1 = _mm256_mul_ps(vx1, sig1);
        _mm256_stream_ps(outPtr + i, _mm256_mul_ps(silu0, vu0));
        _mm256_stream_ps(outPtr + i + 8, _mm256_mul_ps(silu1, vu1));
        didStream = true;
    }
    for (; i + 8 <= stop; i += 8) {
        const __m256 vx = _mm256_loadu_ps(gatePtr + i);
        const __m256 vu = _mm256_loadu_ps(upPtr + i);
        __m256 negX = _mm256_xor_ps(vx, vSign);
        negX = _mm256_blendv_ps(negX, vMax88, _mm256_cmp_ps(negX, vMax88, _CMP_GT_OQ));
        negX = _mm256_blendv_ps(negX, vMin88, _mm256_cmp_ps(negX, vMin88, _CMP_LT_OQ));
        const __m256 expNegX = actMulExp8F32Avx2_(negX);
        const __m256 sig = _mm256_div_ps(vOne, _mm256_add_ps(vOne, expNegX));
        const __m256 silu = _mm256_mul_ps(vx, sig);
        _mm256_stream_ps(outPtr + i, _mm256_mul_ps(silu, vu));
        didStream = true;
    }
    for (; i < stop; ++i) {
        const float silu = simdOps::Swish<float>::op(gatePtr[i], nullptr);
        outPtr[i] = silu * upPtr[i];
    }
    if (didStream) _mm_sfence();
}

static __attribute__((target("avx2,f16c"))) void siluAndMulRangeAvx2F16_(
    const uint16_t* gatePtr, const uint16_t* upPtr, uint16_t* outPtr, LongType start, LongType stop) {
    const __m256 vSign = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int32_t>(0x80000000u)));
    const __m256 vOne = _mm256_set1_ps(1.0f);
    const __m256 vMax88 = _mm256_set1_ps(88.0f);
    const __m256 vMin88 = _mm256_set1_ps(-88.0f);
    const __m256 vCanonNan32 = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m128i vCanonNan16 = _mm_set1_epi16(0x7fff);
    LongType i = start;
    for (; i + 8 <= stop; i += 8) {
        const __m128i vg16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(gatePtr + i));
        const __m128i vu16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(upPtr + i));
        __m256 vx = _mm256_cvtph_ps(vg16);
        vx = _mm256_blendv_ps(vx, vCanonNan32, _mm256_cmp_ps(vx, vx, _CMP_UNORD_Q));
        __m256 vu = _mm256_cvtph_ps(vu16);
        vu = _mm256_blendv_ps(vu, vCanonNan32, _mm256_cmp_ps(vu, vu, _CMP_UNORD_Q));

        __m256 negX = _mm256_xor_ps(vx, vSign);
        negX = _mm256_blendv_ps(negX, vMax88, _mm256_cmp_ps(negX, vMax88, _CMP_GT_OQ));
        negX = _mm256_blendv_ps(negX, vMin88, _mm256_cmp_ps(negX, vMin88, _CMP_LT_OQ));
        const __m256 expNegX = actMulExp8F32Avx2_(negX);
        const __m256 sig = _mm256_div_ps(vOne, _mm256_add_ps(vOne, expNegX));
        const __m256 siluF = _mm256_mul_ps(vx, sig);

        // Preserve Swish<float16>'s storage boundary before multiplying by up.
        const __m128i siluH0 = _mm256_cvtps_ph(siluF, _MM_FROUND_TO_NEAREST_INT);
        const __m256i siluNan32 = _mm256_castps_si256(_mm256_cmp_ps(siluF, siluF, _CMP_UNORD_Q));
        const __m128i siluNan16 = _mm_packs_epi32(
            _mm256_castsi256_si128(siluNan32), _mm256_extracti128_si256(siluNan32, 1));
        const __m128i siluH = _mm_blendv_epi8(siluH0, vCanonNan16, siluNan16);
        __m256 siluW = _mm256_cvtph_ps(siluH);
        siluW = _mm256_blendv_ps(siluW, vCanonNan32, _mm256_cmp_ps(siluW, siluW, _CMP_UNORD_Q));

        const __m256 prod = _mm256_mul_ps(siluW, vu);
        const __m128i outH0 = _mm256_cvtps_ph(prod, _MM_FROUND_TO_NEAREST_INT);
        const __m256i prodNan32 = _mm256_castps_si256(_mm256_cmp_ps(prod, prod, _CMP_UNORD_Q));
        const __m128i prodNan16 = _mm_packs_epi32(
            _mm256_castsi256_si128(prodNan32), _mm256_extracti128_si256(prodNan32, 1));
        const __m128i outH = _mm_blendv_epi8(outH0, vCanonNan16, prodNan16);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(outPtr + i), outH);
    }
    for (; i < stop; ++i) {
        float16 gH, uH;
        gH.data.x = gatePtr[i];
        uH.data.x = upPtr[i];
        const float16 silu = simdOps::Swish<float16>::op(gH, nullptr);
        const float16 outH = static_cast<float16>(static_cast<float>(silu) * static_cast<float>(uH));
        outPtr[i] = outH.data.x;
    }
}

static __attribute__((target("avx2"))) void siluAndMulRangeAvx2BF16_(
    const uint16_t* gatePtr, const uint16_t* upPtr, uint16_t* outPtr, LongType start, LongType stop) {
    const __m256 vSign = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int32_t>(0x80000000u)));
    const __m256 vOne = _mm256_set1_ps(1.0f);
    const __m256 vMax88 = _mm256_set1_ps(88.0f);
    const __m256 vMin88 = _mm256_set1_ps(-88.0f);
    const __m256i vOneI = _mm256_set1_epi32(1);
    const __m256i vBias = _mm256_set1_epi32(0x7fff);
    const __m256i vCanonNan = _mm256_set1_epi32(0x7FC0);
    LongType i = start;
    for (; i + 8 <= stop; i += 8) {
        const __m128i vg16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(gatePtr + i));
        const __m128i vu16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(upPtr + i));
        const __m256 vx = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(vg16), 16));
        const __m256 vu = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(vu16), 16));

        __m256 negX = _mm256_xor_ps(vx, vSign);
        negX = _mm256_blendv_ps(negX, vMax88, _mm256_cmp_ps(negX, vMax88, _CMP_GT_OQ));
        negX = _mm256_blendv_ps(negX, vMin88, _mm256_cmp_ps(negX, vMin88, _CMP_LT_OQ));
        const __m256 expNegX = actMulExp8F32Avx2_(negX);
        const __m256 sig = _mm256_div_ps(vOne, _mm256_add_ps(vOne, expNegX));
        const __m256 siluF = _mm256_mul_ps(vx, sig);

        // Preserve Swish<bfloat16>'s storage boundary before multiplying by up.
        const __m256i siluNan = _mm256_castps_si256(_mm256_cmp_ps(siluF, siluF, _CMP_UNORD_Q));
        const __m256i su = _mm256_castps_si256(siluF);
        const __m256i slsb = _mm256_and_si256(_mm256_srli_epi32(su, 16), vOneI);
        const __m256i sRnd = _mm256_srli_epi32(_mm256_add_epi32(su, _mm256_add_epi32(vBias, slsb)), 16);
        const __m256i sBf32 = _mm256_blendv_epi8(sRnd, vCanonNan, siluNan);
        const __m256 siluW = _mm256_castsi256_ps(_mm256_slli_epi32(sBf32, 16));

        const __m256 prod = _mm256_mul_ps(siluW, vu);
        const __m256i prodNan = _mm256_castps_si256(_mm256_cmp_ps(prod, prod, _CMP_UNORD_Q));
        const __m256i pu = _mm256_castps_si256(prod);
        const __m256i plsb = _mm256_and_si256(_mm256_srli_epi32(pu, 16), vOneI);
        const __m256i pRnd = _mm256_srli_epi32(_mm256_add_epi32(pu, _mm256_add_epi32(vBias, plsb)), 16);
        const __m256i pBf32 = _mm256_blendv_epi8(pRnd, vCanonNan, prodNan);
        const __m128i out16 = _mm_packus_epi32(
            _mm256_castsi256_si128(pBf32), _mm256_extracti128_si256(pBf32, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(outPtr + i), out16);
    }
    for (; i < stop; ++i) {
        const bfloat16 gB = bfloat16::fromBits(gatePtr[i]);
        const bfloat16 uB = bfloat16::fromBits(upPtr[i]);
        const bfloat16 silu = simdOps::Swish<bfloat16>::op(gB, nullptr);
        const bfloat16 outB = static_cast<bfloat16>(static_cast<float>(silu) * static_cast<float>(uB));
        outPtr[i] = outB._data;
    }
}
#endif

template <typename X, typename Y, typename Z>
static void siluAndMulImpl(NDArray* gate, NDArray* up, NDArray* output) {
    using ComputeT = typename sd::math::promote_type3<X, Y, Z>::type;
    using AccT = typename simdOps::AggregateType<ComputeT>::type;
    const auto len = output->lengthOf();
    const auto* gatePtr = gate->bufferAsT<X>();
    const auto* upPtr = up->bufferAsT<Y>();
    auto* outPtr = output->bufferAsT<Z>();
    const auto* gateShape = gate->shapeInfo();
    const auto* upShape = up->shapeInfo();
    const auto* outShape = output->shapeInfo();
    const bool contiguous = gate->isSameShape(output) && up->isSameShape(output) &&
        shape::isDenseRowMajor(gate->shapeInfo()) &&
        shape::isDenseRowMajor(up->shapeInfo()) &&
        shape::isDenseRowMajor(output->shapeInfo());

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    const LongType physThreads = std::min<LongType>(
        16, std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));
    if constexpr (std::is_same<X, float>::value && std::is_same<Y, float>::value && std::is_same<Z, float>::value) {
        if (contiguous && len >= 8 && actMulHasAvx2_()) {
            const bool streamOut = (len >= 1048576) &&
                                   (output->dataBuffer() != gate->dataBuffer()) &&
                                   (output->dataBuffer() != up->dataBuffer());
            if (len <= 4096) {
                siluAndMulRangeAvx2F32_(gatePtr, upPtr, outPtr, 0, len);
            } else if (len <= 65536) {
                const int numTasks = static_cast<int>(std::min<LongType>(8, std::max<LongType>(2, len / 2048)));
                struct SpinCtx {
                    const float* g;
                    const float* u;
                    float* o;
                    LongType len;
                    int numTasks;
                } ctx{gatePtr, upPtr, outPtr, len, numTasks};
                auto spinFn = +[](int taskId, void* raw) {
                    auto* c = static_cast<SpinCtx*>(raw);
                    const LongType blocks = (c->len + 15) / 16;
                    const LongType b0 = (static_cast<LongType>(taskId) * blocks) / c->numTasks;
                    const LongType b1 = (static_cast<LongType>(taskId + 1) * blocks) / c->numTasks;
                    const LongType s0 = std::min(c->len, b0 * 16);
                    const LongType s1 = std::min(c->len, b1 * 16);
                    if (s0 < s1) siluAndMulRangeAvx2F32_(c->g, c->u, c->o, s0, s1);
                };
                if (!sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) {
                    auto func = PRAGMA_THREADS_FOR { siluAndMulRangeAvx2F32_(gatePtr, upPtr, outPtr, start, stop); };
                    samediff::Threads::parallel_for(func, 0, len, 1, physThreads);
                }
            } else {
                const int nW = static_cast<int>(std::min<LongType>(physThreads, (len + 15) / 16));
                struct WideCtx {
                    const float* g;
                    const float* u;
                    float* o;
                    LongType len;
                    int numTasks;
                    bool streamOut;
                } wctx{gatePtr, upPtr, outPtr, len, nW, streamOut};
                auto wideFn = +[](int taskId, void* raw) {
                    auto* c = static_cast<WideCtx*>(raw);
                    const LongType blocks = (c->len + 15) / 16;
                    const LongType b0 = (static_cast<LongType>(taskId) * blocks) / c->numTasks;
                    const LongType b1 = (static_cast<LongType>(taskId + 1) * blocks) / c->numTasks;
                    const LongType s0 = std::min(c->len, b0 * 16);
                    const LongType s1 = std::min(c->len, b1 * 16);
                    if (s0 < s1) {
                        if (c->streamOut) siluAndMulRangeAvx2F32Stream_(c->g, c->u, c->o, s0, s1);
                        else siluAndMulRangeAvx2F32_(c->g, c->u, c->o, s0, s1);
                    }
                };
                if (!(nW >= 2 && nW <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                      sd::detail::tryRunCpuWideSpinTasks(nW, wideFn, &wctx))) {
                    if (streamOut) {
                        auto func = PRAGMA_THREADS_FOR {
                            siluAndMulRangeAvx2F32Stream_(gatePtr, upPtr, outPtr, start, stop);
                        };
                        samediff::Threads::parallel_for(func, 0, len, 1, physThreads);
                    } else {
                        auto func = PRAGMA_THREADS_FOR {
                            siluAndMulRangeAvx2F32_(gatePtr, upPtr, outPtr, start, stop);
                        };
                        samediff::Threads::parallel_for(func, 0, len, 1, physThreads);
                    }
                }
            }
            return;
        }
    } else if constexpr (std::is_same<X, float16>::value && std::is_same<Y, float16>::value &&
                         std::is_same<Z, float16>::value) {
        if (contiguous && len >= 8 && actMulHasAvx2F16c_()) {
            const auto* gBits = reinterpret_cast<const uint16_t*>(gatePtr);
            const auto* uBits = reinterpret_cast<const uint16_t*>(upPtr);
            auto* oBits = reinterpret_cast<uint16_t*>(outPtr);
            if (len <= 4096) {
                siluAndMulRangeAvx2F16_(gBits, uBits, oBits, 0, len);
            } else if (len <= 65536) {
                const int numTasks = static_cast<int>(std::min<LongType>(8, std::max<LongType>(2, len / 2048)));
                struct SpinCtx {
                    const uint16_t* g;
                    const uint16_t* u;
                    uint16_t* o;
                    LongType len;
                    int numTasks;
                } ctx{gBits, uBits, oBits, len, numTasks};
                auto spinFn = +[](int taskId, void* raw) {
                    auto* c = static_cast<SpinCtx*>(raw);
                    const LongType blocks = (c->len + 7) / 8;
                    const LongType b0 = (static_cast<LongType>(taskId) * blocks) / c->numTasks;
                    const LongType b1 = (static_cast<LongType>(taskId + 1) * blocks) / c->numTasks;
                    const LongType s0 = std::min(c->len, b0 * 8);
                    const LongType s1 = std::min(c->len, b1 * 8);
                    if (s0 < s1) siluAndMulRangeAvx2F16_(c->g, c->u, c->o, s0, s1);
                };
                if (!sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) {
                    auto func = PRAGMA_THREADS_FOR { siluAndMulRangeAvx2F16_(gBits, uBits, oBits, start, stop); };
                    samediff::Threads::parallel_for(func, 0, len, 1, physThreads);
                }
            } else {
                const int nW = static_cast<int>(std::min<LongType>(physThreads, (len + 7) / 8));
                struct WideCtx {
                    const uint16_t* g;
                    const uint16_t* u;
                    uint16_t* o;
                    LongType len;
                    int numTasks;
                } wctx{gBits, uBits, oBits, len, nW};
                auto wideFn = +[](int taskId, void* raw) {
                    auto* c = static_cast<WideCtx*>(raw);
                    const LongType blocks = (c->len + 7) / 8;
                    const LongType b0 = (static_cast<LongType>(taskId) * blocks) / c->numTasks;
                    const LongType b1 = (static_cast<LongType>(taskId + 1) * blocks) / c->numTasks;
                    const LongType s0 = std::min(c->len, b0 * 8);
                    const LongType s1 = std::min(c->len, b1 * 8);
                    if (s0 < s1) siluAndMulRangeAvx2F16_(c->g, c->u, c->o, s0, s1);
                };
                if (!(nW >= 2 && nW <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                      sd::detail::tryRunCpuWideSpinTasks(nW, wideFn, &wctx))) {
                    auto func = PRAGMA_THREADS_FOR {
                        siluAndMulRangeAvx2F16_(gBits, uBits, oBits, start, stop);
                    };
                    samediff::Threads::parallel_for(func, 0, len, 1, physThreads);
                }
            }
            return;
        }
    } else if constexpr (std::is_same<X, bfloat16>::value && std::is_same<Y, bfloat16>::value &&
                         std::is_same<Z, bfloat16>::value) {
        if (contiguous && len >= 8 && actMulHasAvx2_()) {
            const auto* gBits = reinterpret_cast<const uint16_t*>(gatePtr);
            const auto* uBits = reinterpret_cast<const uint16_t*>(upPtr);
            auto* oBits = reinterpret_cast<uint16_t*>(outPtr);
            if (len <= 4096) {
                siluAndMulRangeAvx2BF16_(gBits, uBits, oBits, 0, len);
            } else if (len <= 65536) {
                const int numTasks = static_cast<int>(std::min<LongType>(8, std::max<LongType>(2, len / 2048)));
                struct SpinCtx {
                    const uint16_t* g;
                    const uint16_t* u;
                    uint16_t* o;
                    LongType len;
                    int numTasks;
                } ctx{gBits, uBits, oBits, len, numTasks};
                auto spinFn = +[](int taskId, void* raw) {
                    auto* c = static_cast<SpinCtx*>(raw);
                    const LongType blocks = (c->len + 7) / 8;
                    const LongType b0 = (static_cast<LongType>(taskId) * blocks) / c->numTasks;
                    const LongType b1 = (static_cast<LongType>(taskId + 1) * blocks) / c->numTasks;
                    const LongType s0 = std::min(c->len, b0 * 8);
                    const LongType s1 = std::min(c->len, b1 * 8);
                    if (s0 < s1) siluAndMulRangeAvx2BF16_(c->g, c->u, c->o, s0, s1);
                };
                if (!sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) {
                    auto func = PRAGMA_THREADS_FOR { siluAndMulRangeAvx2BF16_(gBits, uBits, oBits, start, stop); };
                    samediff::Threads::parallel_for(func, 0, len, 1, physThreads);
                }
            } else {
                const int nW = static_cast<int>(std::min<LongType>(physThreads, (len + 7) / 8));
                struct WideCtx {
                    const uint16_t* g;
                    const uint16_t* u;
                    uint16_t* o;
                    LongType len;
                    int numTasks;
                } wctx{gBits, uBits, oBits, len, nW};
                auto wideFn = +[](int taskId, void* raw) {
                    auto* c = static_cast<WideCtx*>(raw);
                    const LongType blocks = (c->len + 7) / 8;
                    const LongType b0 = (static_cast<LongType>(taskId) * blocks) / c->numTasks;
                    const LongType b1 = (static_cast<LongType>(taskId + 1) * blocks) / c->numTasks;
                    const LongType s0 = std::min(c->len, b0 * 8);
                    const LongType s1 = std::min(c->len, b1 * 8);
                    if (s0 < s1) siluAndMulRangeAvx2BF16_(c->g, c->u, c->o, s0, s1);
                };
                if (!(nW >= 2 && nW <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                      sd::detail::tryRunCpuWideSpinTasks(nW, wideFn, &wctx))) {
                    auto func = PRAGMA_THREADS_FOR {
                        siluAndMulRangeAvx2BF16_(gBits, uBits, oBits, start, stop);
                    };
                    samediff::Threads::parallel_for(func, 0, len, 1, physThreads);
                }
            }
            return;
        }
    }
#endif

    auto runScalar = [&](LongType sStart, LongType sStop, LongType sInc) {
        for (LongType i = sStart; i < sStop; i += sInc) {
            const auto gOffset = contiguous ? i : shape::subArrayIndex(i, outShape, gateShape);
            const auto uOffset = contiguous ? i : shape::subArrayIndex(i, outShape, upShape);
            const auto zOffset = contiguous ? i : shape::subArrayIndex(i, outShape, outShape);
            // Read both operands before storing, including gate == up == output.
            const X silu = simdOps::Swish<X>::op(gatePtr[gOffset], nullptr);
            const AccT u = static_cast<AccT>(upPtr[uOffset]);
            outPtr[zOffset] = static_cast<Z>(static_cast<AccT>(silu) * u);
        }
    };
    if (len <= 4096) {
        runScalar(0, len, 1);
    } else {
        auto func = PRAGMA_THREADS_FOR { runScalar(start, stop, increment); };
        samediff::Threads::parallel_for(func, 0, len);
    }
}

void siluAndMul(LaunchContext* context, NDArray* gate, NDArray* up, NDArray* output) {
    if (output->isEmpty()) return;
    NDArray::preparePrimaryUse({output}, {gate, up});
    BUILD_TRIPLE_SELECTOR(gate->dataType(), up->dataType(), output->dataType(),
                          siluAndMulImpl, (gate, up, output),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    NDArray::registerPrimaryUse({output}, {gate, up});
}
#endif

#if NOT_EXCLUDED(OP_swish_mul) || NOT_EXCLUDED(OP_fused_rms_norm_swiglu) || NOT_EXCLUDED(OP_fused_gemm_swiglu)
static bool siluAndMulBackwardDense(NDArray* array) {
    return shape::isDenseRowMajor(array->shapeInfo());
}

template <typename X, typename D>
static void siluAndMulBackwardImpl(NDArray* gate, NDArray* up, NDArray* gradOut, NDArray* gradGate, NDArray* gradUp) {
    using AccT = typename simdOps::AggregateType<typename sd::math::promote_type<X, D>::type>::type;
    const auto len = gradOut->lengthOf();
    const int rank = gradOut->rankOf();
    const auto* gatePtr = gate->bufferAsT<X>();
    const auto* upPtr = up->bufferAsT<X>();
    const auto* dyPtr = gradOut->bufferAsT<D>();
    auto* dGatePtr = gradGate->bufferAsT<X>();
    auto* dUpPtr = gradUp->bufferAsT<X>();
    const auto* shapeOf = shape::shapeOf(gradOut->shapeInfo());
    const auto* gateStrides = shape::stride(gate->shapeInfo());
    const auto* upStrides = shape::stride(up->shapeInfo());
    const auto* dyStrides = shape::stride(gradOut->shapeInfo());
    const auto* dGateStrides = shape::stride(gradGate->shapeInfo());
    const auto* dUpStrides = shape::stride(gradUp->shapeInfo());
    const bool contiguous = siluAndMulBackwardDense(gate) && siluAndMulBackwardDense(up) &&
                            siluAndMulBackwardDense(gradOut) && siluAndMulBackwardDense(gradGate) &&
                            siluAndMulBackwardDense(gradUp);

    auto func = PRAGMA_THREADS_FOR {
        LongType coords[SD_MAX_RANK];
        for (auto i = start; i < stop; i += increment) {
            LongType gOffset = i, uOffset = i, dyOffset = i, dgOffset = i, duOffset = i;
            if (!contiguous) {
                // Every operand has gradOut's shape: one coordinate set, each operand's own strides.
                INDEX2COORDS(i, rank, shapeOf, coords);
                COORDS2INDEX(rank, gateStrides, coords, gOffset);
                COORDS2INDEX(rank, upStrides, coords, uOffset);
                COORDS2INDEX(rank, dyStrides, coords, dyOffset);
                COORDS2INDEX(rank, dGateStrides, coords, dgOffset);
                COORDS2INDEX(rank, dUpStrides, coords, duOffset);
            }
            // Read all three operands before storing; the gradients may alias them.
            AccT dGate, dUp;
            siluAndMulBackwardElement<AccT>(static_cast<AccT>(gatePtr[gOffset]), static_cast<AccT>(upPtr[uOffset]),
                                            static_cast<AccT>(dyPtr[dyOffset]), dGate, dUp);
            dGatePtr[dgOffset] = static_cast<X>(dGate);
            dUpPtr[duOffset] = static_cast<X>(dUp);
        }
    };
    samediff::Threads::parallel_for(func, 0, len);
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
    NDArray::preparePrimaryUse({gradGate, gradUp}, {gate, up, gradOut});
    BUILD_DOUBLE_SELECTOR(type, gradOut->dataType(), siluAndMulBackwardImpl, (gate, up, gradOut, gradGate, gradUp),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    NDArray::registerPrimaryUse({gradGate, gradUp}, {gate, up, gradOut});
}
#endif

// ─── GELU and Mul (GEGLU) ───────────────────────────────────────────────────

// Both GELU variants follow the siluAndMul contract (helpers/activation_mul.h): gate, up and output keep their own
// floating types and layouts (any strides, exact elementwise aliasing), the activation runs in AggregateType<gate type>
// and is rounded to the gate's storage, and the product with up runs at the promoted accumulation type and rounds once
// at the store. Every operand is read before the output is stored.

// gelu(g) = 0.5 * g * (1 + erf(g / sqrt(2)))
template <typename X>
static X geluGateValue(const X gate) {
    using AccX = typename simdOps::AggregateType<X>::type;
    const AccX g = static_cast<AccX>(gate);
    return static_cast<X>(static_cast<AccX>(0.5) * g *
                          (static_cast<AccX>(1) +
                           sd::math::sd_erf<AccX, AccX>(g * static_cast<AccX>(0.7071067811865476))));
}

template <typename X, typename Y, typename Z>
static void geluAndMulImpl(NDArray* gate, NDArray* up, NDArray* output) {
    using ComputeT = typename sd::math::promote_type3<X, Y, Z>::type;
    using AccT = typename simdOps::AggregateType<ComputeT>::type;
    const auto len = output->lengthOf();
    const auto* gatePtr = gate->bufferAsT<X>();
    const auto* upPtr = up->bufferAsT<Y>();
    auto* outPtr = output->bufferAsT<Z>();
    const auto* gateShape = gate->shapeInfo();
    const auto* upShape = up->shapeInfo();
    const auto* outShape = output->shapeInfo();
    const bool contiguous = gate->isSameShape(output) && up->isSameShape(output) &&
        shape::isDenseRowMajor(gate->shapeInfo()) &&
        shape::isDenseRowMajor(up->shapeInfo()) &&
        shape::isDenseRowMajor(output->shapeInfo());

    auto func = PRAGMA_THREADS_FOR {
        for (auto i = start; i < stop; i += increment) {
            const auto gOffset = contiguous ? i : shape::subArrayIndex(i, outShape, gateShape);
            const auto uOffset = contiguous ? i : shape::subArrayIndex(i, outShape, upShape);
            const auto zOffset = contiguous ? i : shape::subArrayIndex(i, outShape, outShape);
            // Read both operands before storing, including gate == up == output.
            const X gelu = geluGateValue<X>(gatePtr[gOffset]);
            const AccT u = static_cast<AccT>(upPtr[uOffset]);
            outPtr[zOffset] = static_cast<Z>(static_cast<AccT>(gelu) * u);
        }
    };
    samediff::Threads::parallel_for(func, 0, len);
}

void geluAndMul(LaunchContext* context, NDArray* gate, NDArray* up, NDArray* output) {
    if (output->isEmpty()) return;
    NDArray::preparePrimaryUse({output}, {gate, up});
    BUILD_TRIPLE_SELECTOR(gate->dataType(), up->dataType(), output->dataType(),
                          geluAndMulImpl, (gate, up, output),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    NDArray::registerPrimaryUse({output}, {gate, up});
}

// ─── GELU (tanh approx) and Mul ─────────────────────────────────────────────

// gelu_tanh(g) = 0.5 * g * (1 + tanh(sqrt(2/pi) * (g + 0.044715 * g^3))). Computed at AggregateType<gate type>, never
// narrowed below it: a DOUBLE gate stays double end to end (the SameDiff VJP differentiates in the graph's own dtype, so
// a float-narrowed forward fails a DOUBLE gradient check against its own finite differences). The constants are the
// double values of KernelMathConstants.h converted once to the accumulation type, as the CUDA kernel does.
template <typename X>
static X geluTanhGateValue(const X gate) {
    using AccX = typename simdOps::AggregateType<X>::type;
    const AccX g = static_cast<AccX>(gate);
    const AccX inner = static_cast<AccX>(math::kernel::kSqrtTwoOverPi) *
                       (g + static_cast<AccX>(math::kernel::kTanhGeluCubic) * g * g * g);
    return static_cast<X>(static_cast<AccX>(0.5) * g *
                          (static_cast<AccX>(1) + sd::math::sd_tanh<AccX, AccX>(inner)));
}

template <typename X, typename Y, typename Z>
static void geluTanhAndMulImpl(NDArray* gate, NDArray* up, NDArray* output) {
    using ComputeT = typename sd::math::promote_type3<X, Y, Z>::type;
    using AccT = typename simdOps::AggregateType<ComputeT>::type;
    const auto len = output->lengthOf();
    const auto* gatePtr = gate->bufferAsT<X>();
    const auto* upPtr = up->bufferAsT<Y>();
    auto* outPtr = output->bufferAsT<Z>();
    const auto* gateShape = gate->shapeInfo();
    const auto* upShape = up->shapeInfo();
    const auto* outShape = output->shapeInfo();
    const bool contiguous = gate->isSameShape(output) && up->isSameShape(output) &&
        shape::isDenseRowMajor(gate->shapeInfo()) &&
        shape::isDenseRowMajor(up->shapeInfo()) &&
        shape::isDenseRowMajor(output->shapeInfo());

    auto func = PRAGMA_THREADS_FOR {
        for (auto i = start; i < stop; i += increment) {
            const auto gOffset = contiguous ? i : shape::subArrayIndex(i, outShape, gateShape);
            const auto uOffset = contiguous ? i : shape::subArrayIndex(i, outShape, upShape);
            const auto zOffset = contiguous ? i : shape::subArrayIndex(i, outShape, outShape);
            // Read both operands before storing, including gate == up == output.
            const X gelu = geluTanhGateValue<X>(gatePtr[gOffset]);
            const AccT u = static_cast<AccT>(upPtr[uOffset]);
            outPtr[zOffset] = static_cast<Z>(static_cast<AccT>(gelu) * u);
        }
    };
    samediff::Threads::parallel_for(func, 0, len);
}

void geluTanhAndMul(LaunchContext* context, NDArray* gate, NDArray* up, NDArray* output) {
    if (output->isEmpty()) return;
    NDArray::preparePrimaryUse({output}, {gate, up});
    BUILD_TRIPLE_SELECTOR(gate->dataType(), up->dataType(), output->dataType(),
                          geluTanhAndMulImpl, (gate, up, output),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    NDArray::registerPrimaryUse({output}, {gate, up});
}

#if NOT_EXCLUDED(OP_fused_gemm_swiglu)
bool tryFusedGemvSwiGLU(LaunchContext*, NDArray*, NDArray*, NDArray*, NDArray*,
                        NDArray*, NDArray*, NDArray*, double) {
    return false;
}

namespace {

template <typename T, typename G>
void fusedGemmSwiGLUSerialFmaCpuImpl(NDArray* x, NDArray* wGate, NDArray* wUp, NDArray* output,
                                     NDArray* skip, NDArray* gamma, NDArray* hiddenOut, double epsilon,
                                     LongType M, LongType K, LongType N) {
    const bool hasSkipRms = (skip != nullptr && gamma != nullptr);
    NDArray::preparePrimaryUse({output, hiddenOut}, {x, wGate, wUp, skip, gamma});
    const auto* xPtr = x->bufferAsT<T>();
    const auto* gPtr = wGate->bufferAsT<T>();
    const auto* uPtr = wUp->bufferAsT<T>();
    auto* outPtr = output->bufferAsT<T>();
    const auto* skipPtr = hasSkipRms ? skip->bufferAsT<T>() : nullptr;
    const auto* gammaPtr = hasSkipRms ? gamma->bufferAsT<G>() : nullptr;
    const LongType gammaStride = hasSkipRms ? gamma->strideAt(0) : 1;
    auto* hiddenPtr = (hasSkipRms && hiddenOut != nullptr) ? hiddenOut->bufferAsT<T>() : nullptr;
    const float epsF = static_cast<float>(epsilon);

    std::vector<T> normRows;
    const T* xEffBase = xPtr;
    if (hasSkipRms) {
        normRows.resize(static_cast<size_t>(M) * static_cast<size_t>(K));
        for (LongType m = 0; m < M; ++m) {
            const T* xm = xPtr + m * K;
            const T* sm = skipPtr + m * K;
            T* hm = hiddenPtr != nullptr ? hiddenPtr + m * K : nullptr;
            T* nm = normRows.data() + m * K;
            float sumSq = 0.0f;
            for (LongType k = 0; k < K; ++k) {
                const float h = static_cast<float>(xm[k]) + static_cast<float>(sm[k]);
                sumSq += h * h;
                if (hm != nullptr) hm[k] = static_cast<T>(h);
            }
            const float invRms = 1.0f / std::sqrt(sumSq / static_cast<float>(K) + epsF);
            for (LongType k = 0; k < K; ++k) {
                const float h = static_cast<float>(xm[k]) + static_cast<float>(sm[k]);
                nm[k] = static_cast<T>(h * invRms * static_cast<float>(gammaPtr[k * gammaStride]));
            }
        }
        xEffBase = normRows.data();
    }

    auto func = PRAGMA_THREADS_FOR {
        for (auto mn = start; mn < stop; ++mn) {
            const LongType m = mn / N;
            const LongType n = mn % N;
            const T* aRow = xEffBase + m * K;
            const T* wgRow = gPtr + n * K;
            const T* wuRow = uPtr + n * K;
            float accG = 0.0f;
            float accU = 0.0f;
            for (LongType k = 0; k < K; ++k) {
                const float a = static_cast<float>(aRow[k]);
                accG = std::fmaf(a, static_cast<float>(wgRow[k]), accG);
                accU = std::fmaf(a, static_cast<float>(wuRow[k]), accU);
            }
            const T gT = static_cast<T>(accG);
            const T uT = static_cast<T>(accU);
            const T sw = simdOps::Swish<T>::op(gT, nullptr);
            outPtr[mn] = static_cast<T>(static_cast<float>(sw) * static_cast<float>(uT));
        }
    };
    samediff::Threads::parallel_for(func, 0, M * N);
    NDArray::registerPrimaryUse({output, hiddenOut}, {x, wGate, wUp, skip, gamma});
}

template <typename T>
bool dispatchFusedGemmSwiGLUSerialFmaCpu(NDArray* x, NDArray* wGate, NDArray* wUp, NDArray* output,
                                         NDArray* skip, NDArray* gamma, NDArray* hiddenOut, double epsilon,
                                         LongType M, LongType K, LongType N) {
    if (gamma == nullptr || gamma->dataType() == x->dataType()) {
        fusedGemmSwiGLUSerialFmaCpuImpl<T, T>(x, wGate, wUp, output, skip, gamma, hiddenOut, epsilon, M, K, N);
        return true;
    }
    if (gamma->dataType() == DataType::FLOAT32) {
        fusedGemmSwiGLUSerialFmaCpuImpl<T, float>(x, wGate, wUp, output, skip, gamma, hiddenOut, epsilon, M, K, N);
        return true;
    }
    return false;
}

}  // namespace

bool tryFusedGemmSwiGLUSerialFma(LaunchContext*, NDArray* x, NDArray* wGate, NDArray* wUp, NDArray* output,
                                 NDArray* skip, NDArray* gamma, NDArray* hiddenOut, double epsilon) {
    if (x == nullptr || wGate == nullptr || wUp == nullptr || output == nullptr) return false;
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
        return dispatchFusedGemmSwiGLUSerialFmaCpu<float16>(x, wGate, wUp, output, skip, gamma, hiddenOut, epsilon, M, K, N);
    }
#endif
#ifdef HAS_BFLOAT16
    if (dt == DataType::BFLOAT16) {
        return dispatchFusedGemmSwiGLUSerialFmaCpu<bfloat16>(x, wGate, wUp, output, skip, gamma, hiddenOut, epsilon, M, K, N);
    }
#endif
    return false;
}
#endif

}  // namespace helpers
}  // namespace ops
}  // namespace sd
