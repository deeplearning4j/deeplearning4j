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
#include <ops/declarable/helpers/gated_delta_rule.h>
#include <ops/declarable/helpers/reproducible_math.h>
#include <system/Environment.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#include <immintrin.h>
#endif
#if defined(__aarch64__) || defined(__ARM_NEON)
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

static constexpr int GDR_MAX_HEAD_DIM = 512;

template <typename T, typename AccT>
static SD_INLINE AccT gatedDeltaLoadBetaCpu(const T* betaBuf, LongType offset, bool fuseRawGates) {
    const T raw = betaBuf[offset];
    if (!fuseRawGates) {
        return static_cast<AccT>(raw);
    }
    return static_cast<AccT>(sd::math::sd_sigmoid<T, T>(raw));
}

template <typename T, typename AccT>
static SD_INLINE AccT gatedDeltaLoadGateCpu(const T* gateBuf, LongType offset,
                                            const T* dtBiasBuf, LongType dtBiasS0,
                                            const T* ssmABuf, LongType ssmAS0, LongType h) {
    const T raw = gateBuf[offset];
    if (ssmABuf == nullptr) {
        return static_cast<AccT>(raw);
    }
    AccT x = static_cast<AccT>(raw);
    if (dtBiasBuf != nullptr) {
        x = reproducible::add<AccT>(x, static_cast<AccT>(dtBiasBuf[h * dtBiasS0]));
        x = static_cast<AccT>(static_cast<T>(x));
    }
    const AccT sp = static_cast<AccT>(static_cast<T>(sd::math::sd_softplus<AccT, AccT>(x)));
    const AccT decay = reproducible::multiply<AccT>(sp, static_cast<AccT>(ssmABuf[h * ssmAS0]));
    return static_cast<AccT>(static_cast<T>(decay));
}

// Register-only IEEE-754 non-contracting arithmetic: prevents FMA contraction
// identically to reproducible::* without spilling every op to a volatile stack slot.
template <typename AccT>
static SD_INLINE AccT gdrMul(AccT a, AccT b) {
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
static SD_INLINE AccT gdrAdd(AccT a, AccT b) {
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
static SD_INLINE AccT gdrSub(AccT a, AccT b) {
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

/**
 * Materialize products, then reduce them through one fixed pairwise tree. This keeps
 * recurrent GDR rounding independent of host SIMD width and FMA contraction while
 * retaining the framework's promoted aggregate type and portable math operations.
 */
template <typename AccT>
static SD_INLINE AccT gatedDeltaReproducibleDot(
    const AccT* left, const AccT* right, int length) {
    alignas(16) AccT partials[GDR_MAX_HEAD_DIM];
#if defined(__SSE2__)
    if constexpr (std::is_same<AccT, float>::value) {
        int index = 0;
        for (; index + 4 <= length; index += 4) {
            __m128 p = _mm_mul_ps(_mm_loadu_ps(left + index), _mm_loadu_ps(right + index));
            asm("" : "+x"(p));
            _mm_store_ps(partials + index, p);
        }
        for (; index < length; ++index) {
            partials[index] = gdrMul<float>(left[index], right[index]);
        }
        int active = length;
        while (active > 1) {
            const int pairs = active / 2;
            int i = 0;
            for (; i + 4 <= pairs; i += 4) {
                __m128 v0 = _mm_load_ps(partials + i * 2);
                __m128 v1 = _mm_load_ps(partials + i * 2 + 4);
                __m128 evens = _mm_shuffle_ps(v0, v1, _MM_SHUFFLE(2, 0, 2, 0));
                __m128 odds = _mm_shuffle_ps(v0, v1, _MM_SHUFFLE(3, 1, 3, 1));
                __m128 s = _mm_add_ps(evens, odds);
                asm("" : "+x"(s));
                _mm_store_ps(partials + i, s);
            }
            for (; i < pairs; ++i) {
                partials[i] = gdrAdd<float>(partials[i * 2], partials[i * 2 + 1]);
            }
            if ((active & 1) != 0) {
                partials[pairs] = partials[active - 1];
            }
            active = pairs + (active & 1);
        }
        return active == 0 ? 0.0f : partials[0];
    }
#elif defined(__aarch64__)
    if constexpr (std::is_same<AccT, float>::value) {
        int index = 0;
        for (; index + 4 <= length; index += 4) {
            float32x4_t p = vmulq_f32(vld1q_f32(left + index), vld1q_f32(right + index));
            asm("" : "+w"(p));
            vst1q_f32(partials + index, p);
        }
        for (; index < length; ++index) {
            partials[index] = gdrMul<float>(left[index], right[index]);
        }
        int active = length;
        while (active > 1) {
            const int pairs = active / 2;
            int i = 0;
            for (; i + 4 <= pairs; i += 4) {
                float32x4x2_t v = vld2q_f32(partials + i * 2);
                float32x4_t s = vaddq_f32(v.val[0], v.val[1]);
                asm("" : "+w"(s));
                vst1q_f32(partials + i, s);
            }
            for (; i < pairs; ++i) {
                partials[i] = gdrAdd<float>(partials[i * 2], partials[i * 2 + 1]);
            }
            if ((active & 1) != 0) {
                partials[pairs] = partials[active - 1];
            }
            active = pairs + (active & 1);
        }
        return active == 0 ? 0.0f : partials[0];
    }
#endif
    for (int index = 0; index < length; ++index) {
        partials[index] = gdrMul<AccT>(left[index], right[index]);
    }

    int active = length;
    while (active > 1) {
        const int pairs = active / 2;
        for (int index = 0; index < pairs; ++index) {
            partials[index] = gdrAdd<AccT>(
                partials[index * 2], partials[index * 2 + 1]);
        }
        if ((active & 1) != 0) {
            partials[pairs] = partials[active - 1];
        }
        active = pairs + (active & 1);
    }
    return active == 0 ? static_cast<AccT>(0) : partials[0];
}

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
static constexpr int GDR_TILED_MAX_L = 8;

__attribute__((target("avx2")))
static SD_INLINE __m256 gdrAvx2PairwiseDot(const __m256* sTile, const float* vec, LongType D_k) {
    alignas(32) __m256 partials[(GDR_MAX_HEAD_DIM + 1) / 2];
    const int pairs0 = static_cast<int>(D_k / 2);
    for (int i = 0; i < pairs0; ++i) {
        __m256 p0 = _mm256_mul_ps(sTile[i * 2], _mm256_set1_ps(vec[i * 2]));
        __m256 p1 = _mm256_mul_ps(sTile[i * 2 + 1], _mm256_set1_ps(vec[i * 2 + 1]));
        asm("" : "+x"(p0), "+x"(p1));
        __m256 s = _mm256_add_ps(p0, p1);
        asm("" : "+x"(s));
        partials[i] = s;
    }
    if ((D_k & 1) != 0) {
        __m256 plast = _mm256_mul_ps(sTile[D_k - 1], _mm256_set1_ps(vec[D_k - 1]));
        asm("" : "+x"(plast));
        partials[pairs0] = plast;
    }
    int active = pairs0 + static_cast<int>(D_k & 1);
    while (active > 1) {
        const int pairs = active / 2;
        for (int i = 0; i < pairs; ++i) {
            __m256 s = _mm256_add_ps(partials[i * 2], partials[i * 2 + 1]);
            asm("" : "+x"(s));
            partials[i] = s;
        }
        if ((active & 1) != 0) {
            partials[pairs] = partials[active - 1];
        }
        active = pairs + (active & 1);
    }
    return active == 0 ? _mm256_setzero_ps() : partials[0];
}

__attribute__((target("avx2")))
static SD_INLINE void gdrAvx2PairwiseDot2(const __m256* sTileA, const __m256* sTileB,
                                          const float* vec, LongType D_k,
                                          __m256& outA, __m256& outB) {
    alignas(32) __m256 partialsA[(GDR_MAX_HEAD_DIM + 1) / 2];
    alignas(32) __m256 partialsB[(GDR_MAX_HEAD_DIM + 1) / 2];
    const int pairs0 = static_cast<int>(D_k / 2);
    for (int i = 0; i < pairs0; ++i) {
        const __m256 v0 = _mm256_set1_ps(vec[i * 2]);
        const __m256 v1 = _mm256_set1_ps(vec[i * 2 + 1]);
        __m256 p0a = _mm256_mul_ps(sTileA[i * 2], v0);
        __m256 p1a = _mm256_mul_ps(sTileA[i * 2 + 1], v1);
        __m256 p0b = _mm256_mul_ps(sTileB[i * 2], v0);
        __m256 p1b = _mm256_mul_ps(sTileB[i * 2 + 1], v1);
        asm("" : "+x"(p0a), "+x"(p1a), "+x"(p0b), "+x"(p1b));
        __m256 sa = _mm256_add_ps(p0a, p1a);
        __m256 sb = _mm256_add_ps(p0b, p1b);
        asm("" : "+x"(sa), "+x"(sb));
        partialsA[i] = sa;
        partialsB[i] = sb;
    }
    if ((D_k & 1) != 0) {
        const __m256 vL = _mm256_set1_ps(vec[D_k - 1]);
        __m256 pa = _mm256_mul_ps(sTileA[D_k - 1], vL);
        __m256 pb = _mm256_mul_ps(sTileB[D_k - 1], vL);
        asm("" : "+x"(pa), "+x"(pb));
        partialsA[pairs0] = pa;
        partialsB[pairs0] = pb;
    }
    int active = pairs0 + static_cast<int>(D_k & 1);
    while (active > 1) {
        const int pairs = active / 2;
        for (int i = 0; i < pairs; ++i) {
            __m256 sa = _mm256_add_ps(partialsA[i * 2], partialsA[i * 2 + 1]);
            __m256 sb = _mm256_add_ps(partialsB[i * 2], partialsB[i * 2 + 1]);
            asm("" : "+x"(sa), "+x"(sb));
            partialsA[i] = sa;
            partialsB[i] = sb;
        }
        if ((active & 1) != 0) {
            partialsA[pairs] = partialsA[active - 1];
            partialsB[pairs] = partialsB[active - 1];
        }
        active = pairs + (active & 1);
    }
    outA = active == 0 ? _mm256_setzero_ps() : partialsA[0];
    outB = active == 0 ? _mm256_setzero_ps() : partialsB[0];
}

// Zero-transpose 16-column AVX2 tiled fast path for float32 gated_delta_rule[_with_prefix].
// Keeps each [D_k, 16] state tile (8 KB for D_k=128) in L1 cache across all L >= 1 timesteps,
// reads stateIn once contiguously and writes prefixOut/stateOut once contiguously with zero
// [D_k, D_v] <-> [D_v, D_k] transposes and 0-ULP bit-identical pairwise-tree IEEE-754 math.
__attribute__((target("avx2")))
static void gatedDeltaRuleAvx2Range_(LongType start, LongType stop,
                                     LongType B, LongType L, LongType H, LongType qkGroup,
                                     LongType D_k, LongType D_v, LongType effectiveLen,
                                     const float* qBuf, const float* kBuf, const float* vBuf,
                                     const float* betaBuf, const float* gateBuf,
                                     const float* dtBiasBuf, LongType dtBiasS0,
                                     const float* ssmABuf, LongType ssmAS0,
                                     const float* sInBuf, float* outBuf, float* stateOutBuf,
                                     float* prefixBuf, LongType prefixW,
                                     LongType qS0, LongType qS1, LongType qS2, LongType qS3,
                                     LongType kS0, LongType kS1, LongType kS2, LongType kS3,
                                     LongType vS0, LongType vS1, LongType vS2,
                                     LongType bS0, LongType bS1, LongType bS2,
                                     LongType gS0, LongType gS1, LongType gS2,
                                     LongType oS0, LongType oS1, LongType oS2,
                                     LongType sS0, LongType sS1, LongType sS2,
                                     LongType siS0, LongType siS1, LongType siS2,
                                     LongType pS0, LongType pS1, LongType pS2, LongType pS3) {
    alignas(32) float kLocalStack[GDR_TILED_MAX_L * GDR_MAX_HEAD_DIM];
    alignas(32) float qLocalStack[GDR_TILED_MAX_L * GDR_MAX_HEAD_DIM];
    float expGateStack[GDR_TILED_MAX_L];
    float betaStack[GDR_TILED_MAX_L];
    thread_local std::vector<float> tlKLocal;
    thread_local std::vector<float> tlQLocal;
    thread_local std::vector<float> tlExpGate;
    thread_local std::vector<float> tlBeta;
    float* kLocalBase = kLocalStack;
    float* qLocalBase = qLocalStack;
    float* expGateArr = expGateStack;
    float* betaArr = betaStack;
    if (L > GDR_TILED_MAX_L) {
        const size_t needLDk = static_cast<size_t>(L) * static_cast<size_t>(D_k);
        if (tlKLocal.size() < needLDk) tlKLocal.resize(needLDk);
        if (tlQLocal.size() < needLDk) tlQLocal.resize(needLDk);
        if (tlExpGate.size() < static_cast<size_t>(L)) tlExpGate.resize(static_cast<size_t>(L));
        if (tlBeta.size() < static_cast<size_t>(L)) tlBeta.resize(static_cast<size_t>(L));
        kLocalBase = tlKLocal.data();
        qLocalBase = tlQLocal.data();
        expGateArr = tlExpGate.data();
        betaArr = tlBeta.data();
    }
    alignas(32) __m256 sTile[GDR_MAX_HEAD_DIM];
    alignas(32) __m256 partials[(GDR_MAX_HEAD_DIM + 1) / 2];
    alignas(32) __m256 sTileB[GDR_MAX_HEAD_DIM];
    alignas(32) __m256 partialsB[(GDR_MAX_HEAD_DIM + 1) / 2];
    bool usedStreamStore = false;

    for (auto bh = start; bh < stop; ++bh) {
        const LongType b = bh / H;
        const LongType h = bh % H;
        const LongType hq = h / qkGroup;

        for (LongType t = 0; t < L; ++t) {
            if (t < effectiveLen) {
                expGateArr[t] = reproducible::exp<float>(gatedDeltaLoadGateCpu<float, float>(
                    gateBuf, b * gS0 + t * gS1 + h * gS2, dtBiasBuf, dtBiasS0, ssmABuf, ssmAS0, h));
                betaArr[t] = gatedDeltaLoadBetaCpu<float, float>(
                    betaBuf, b * bS0 + t * bS1 + h * bS2, ssmABuf != nullptr);
                const LongType kBase = b * kS0 + t * kS1 + hq * kS2;
                float* kDst = kLocalBase + t * D_k;
                if (kS3 == 1) {
                    std::memcpy(kDst, kBuf + kBase, static_cast<size_t>(D_k) * sizeof(float));
                } else {
                    for (LongType dk = 0; dk < D_k; ++dk) kDst[dk] = kBuf[kBase + dk * kS3];
                }
            }
            const LongType qBase = b * qS0 + t * qS1 + hq * qS2;
            float* qDst = qLocalBase + t * D_k;
            if (qS3 == 1) {
                std::memcpy(qDst, qBuf + qBase, static_cast<size_t>(D_k) * sizeof(float));
            } else {
                for (LongType dk = 0; dk < D_k; ++dk) qDst[dk] = qBuf[qBase + dk * qS3];
            }
        }

        const LongType inHeadBase = b * siS0 + h * siS1;
        const LongType outHeadBase = b * sS0 + h * sS1;
        const int pairs0 = static_cast<int>(D_k / 2);

        LongType dv = 0;
        if (L == 1 && effectiveLen == 1 && sInBuf != nullptr) {
            // Single-step decode fast path: stream 16 floats (64B = 1 full cache line) per dk row
            // directly from sInBuf -> L1D -> stateOutBuf with zero sTile stack copy and 0-ULP
            // identical pairwise-tree IEEE-754 math (in-place safe: Pass 1 reads all dk before Pass 2 writes).
            const float* kPtr = kLocalBase;
            const float* qPtr = qLocalBase;
            const __m256 vExp = _mm256_set1_ps(expGateArr[0]);
            const __m256 vBeta = _mm256_set1_ps(betaArr[0]);
            const float* vRow = vBuf + b * vS0 + h * vS2;
            float* oRow = outBuf + b * oS0 + h * oS2;
            const float* sInHead = sInBuf + inHeadBase;
            float* sOutHead = stateOutBuf + outHeadBase;
            alignas(32) __m256 partials1[(GDR_MAX_HEAD_DIM + 1) / 2];

            for (; dv + 16 <= D_v; dv += 16) {
                const float* sInCol = sInHead + dv;
                float* sOutCol = sOutHead + dv;
                const bool streamStateOut = (stateOutBuf != sInBuf) &&
                                            ((reinterpret_cast<uintptr_t>(sOutCol) & 31u) == 0) &&
                                            ((sS2 & 7) == 0);
                if (streamStateOut) usedStreamStore = true;
                // Pass 1: pairwise dot pred = S^T k for 16 dv lanes (2 x 8-float YMMs).
                for (int i = 0; i < pairs0; ++i) {
                    const LongType dk0 = static_cast<LongType>(i * 2);
                    const LongType dk1 = dk0 + 1;
                    const __m256 vk0 = _mm256_set1_ps(kPtr[dk0]);
                    const __m256 vk1 = _mm256_set1_ps(kPtr[dk1]);
                    const float* r0 = sInCol + dk0 * siS2;
                    const float* r1 = sInCol + dk1 * siS2;
                    __m256 p0a = _mm256_mul_ps(_mm256_loadu_ps(r0), vk0);
                    __m256 p1a = _mm256_mul_ps(_mm256_loadu_ps(r1), vk1);
                    __m256 p0b = _mm256_mul_ps(_mm256_loadu_ps(r0 + 8), vk0);
                    __m256 p1b = _mm256_mul_ps(_mm256_loadu_ps(r1 + 8), vk1);
                    asm("" : "+x"(p0a), "+x"(p1a), "+x"(p0b), "+x"(p1b));
                    __m256 sa = _mm256_add_ps(p0a, p1a);
                    __m256 sb = _mm256_add_ps(p0b, p1b);
                    asm("" : "+x"(sa), "+x"(sb));
                    partials[i] = sa;
                    partials1[i] = sb;
                }
                if ((D_k & 1) != 0) {
                    const LongType dkL = D_k - 1;
                    const __m256 vkL = _mm256_set1_ps(kPtr[dkL]);
                    const float* rL = sInCol + dkL * siS2;
                    __m256 pa = _mm256_mul_ps(_mm256_loadu_ps(rL), vkL);
                    __m256 pb = _mm256_mul_ps(_mm256_loadu_ps(rL + 8), vkL);
                    asm("" : "+x"(pa), "+x"(pb));
                    partials[pairs0] = pa;
                    partials1[pairs0] = pb;
                }
                int active = pairs0 + static_cast<int>(D_k & 1);
                while (active > 1) {
                    const int pairs = active / 2;
                    for (int i = 0; i < pairs; ++i) {
                        __m256 sa = _mm256_add_ps(partials[i * 2], partials[i * 2 + 1]);
                        __m256 sb = _mm256_add_ps(partials1[i * 2], partials1[i * 2 + 1]);
                        asm("" : "+x"(sa), "+x"(sb));
                        partials[i] = sa;
                        partials1[i] = sb;
                    }
                    if ((active & 1) != 0) {
                        partials[pairs] = partials[active - 1];
                        partials1[pairs] = partials1[active - 1];
                    }
                    active = pairs + (active & 1);
                }
                const __m256 predA = active == 0 ? _mm256_setzero_ps() : partials[0];
                const __m256 predB = active == 0 ? _mm256_setzero_ps() : partials1[0];

                __m256 decA = _mm256_mul_ps(vExp, predA);
                __m256 decB = _mm256_mul_ps(vExp, predB);
                asm("" : "+x"(decA), "+x"(decB));
                __m256 delA = _mm256_sub_ps(_mm256_loadu_ps(vRow + dv), decA);
                __m256 delB = _mm256_sub_ps(_mm256_loadu_ps(vRow + dv + 8), decB);
                asm("" : "+x"(delA), "+x"(delB));
                __m256 bdA = _mm256_mul_ps(vBeta, delA);
                __m256 bdB = _mm256_mul_ps(vBeta, delB);
                asm("" : "+x"(bdA), "+x"(bdB));

                // Pass 2: state update + direct 64B store + output pairwise dot.
                for (int i = 0; i < pairs0; ++i) {
                    const LongType dk0 = static_cast<LongType>(i * 2);
                    const LongType dk1 = dk0 + 1;
                    const __m256 vk0 = _mm256_set1_ps(kPtr[dk0]);
                    const __m256 vk1 = _mm256_set1_ps(kPtr[dk1]);
                    const __m256 vq0 = _mm256_set1_ps(qPtr[dk0]);
                    const __m256 vq1 = _mm256_set1_ps(qPtr[dk1]);
                    const float* r0 = sInCol + dk0 * siS2;
                    const float* r1 = sInCol + dk1 * siS2;
                    float* w0 = sOutCol + dk0 * sS2;
                    float* w1 = sOutCol + dk1 * sS2;

                    __m256 d0a = _mm256_mul_ps(vExp, _mm256_loadu_ps(r0));
                    __m256 u0a = _mm256_mul_ps(bdA, vk0);
                    __m256 d1a = _mm256_mul_ps(vExp, _mm256_loadu_ps(r1));
                    __m256 u1a = _mm256_mul_ps(bdA, vk1);
                    asm("" : "+x"(d0a), "+x"(u0a), "+x"(d1a), "+x"(u1a));
                    __m256 ns0a = _mm256_add_ps(d0a, u0a);
                    __m256 ns1a = _mm256_add_ps(d1a, u1a);
                    asm("" : "+x"(ns0a), "+x"(ns1a));

                    __m256 d0b = _mm256_mul_ps(vExp, _mm256_loadu_ps(r0 + 8));
                    __m256 u0b = _mm256_mul_ps(bdB, vk0);
                    __m256 d1b = _mm256_mul_ps(vExp, _mm256_loadu_ps(r1 + 8));
                    __m256 u1b = _mm256_mul_ps(bdB, vk1);
                    asm("" : "+x"(d0b), "+x"(u0b), "+x"(d1b), "+x"(u1b));
                    __m256 ns0b = _mm256_add_ps(d0b, u0b);
                    __m256 ns1b = _mm256_add_ps(d1b, u1b);
                    asm("" : "+x"(ns0b), "+x"(ns1b));
                    if (streamStateOut) {
                        _mm256_stream_ps(w0, ns0a);
                        _mm256_stream_ps(w0 + 8, ns0b);
                        _mm256_stream_ps(w1, ns1a);
                        _mm256_stream_ps(w1 + 8, ns1b);
                    } else {
                        _mm256_storeu_ps(w0, ns0a);
                        _mm256_storeu_ps(w0 + 8, ns0b);
                        _mm256_storeu_ps(w1, ns1a);
                        _mm256_storeu_ps(w1 + 8, ns1b);
                    }

                    __m256 qp0a = _mm256_mul_ps(ns0a, vq0);
                    __m256 qp1a = _mm256_mul_ps(ns1a, vq1);
                    __m256 qp0b = _mm256_mul_ps(ns0b, vq0);
                    __m256 qp1b = _mm256_mul_ps(ns1b, vq1);
                    asm("" : "+x"(qp0a), "+x"(qp1a), "+x"(qp0b), "+x"(qp1b));
                    __m256 qsa = _mm256_add_ps(qp0a, qp1a);
                    __m256 qsb = _mm256_add_ps(qp0b, qp1b);
                    asm("" : "+x"(qsa), "+x"(qsb));
                    partials[i] = qsa;
                    partials1[i] = qsb;
                }
                if ((D_k & 1) != 0) {
                    const LongType dkL = D_k - 1;
                    const __m256 vkL = _mm256_set1_ps(kPtr[dkL]);
                    const __m256 vqL = _mm256_set1_ps(qPtr[dkL]);
                    const float* rL = sInCol + dkL * siS2;
                    float* wL = sOutCol + dkL * sS2;
                    __m256 dLa = _mm256_mul_ps(vExp, _mm256_loadu_ps(rL));
                    __m256 uLa = _mm256_mul_ps(bdA, vkL);
                    __m256 dLb = _mm256_mul_ps(vExp, _mm256_loadu_ps(rL + 8));
                    __m256 uLb = _mm256_mul_ps(bdB, vkL);
                    asm("" : "+x"(dLa), "+x"(uLa), "+x"(dLb), "+x"(uLb));
                    __m256 nsLa = _mm256_add_ps(dLa, uLa);
                    __m256 nsLb = _mm256_add_ps(dLb, uLb);
                    asm("" : "+x"(nsLa), "+x"(nsLb));
                    if (streamStateOut) {
                        _mm256_stream_ps(wL, nsLa);
                        _mm256_stream_ps(wL + 8, nsLb);
                    } else {
                        _mm256_storeu_ps(wL, nsLa);
                        _mm256_storeu_ps(wL + 8, nsLb);
                    }
                    __m256 qpLa = _mm256_mul_ps(nsLa, vqL);
                    __m256 qpLb = _mm256_mul_ps(nsLb, vqL);
                    asm("" : "+x"(qpLa), "+x"(qpLb));
                    partials[pairs0] = qpLa;
                    partials1[pairs0] = qpLb;
                }
                active = pairs0 + static_cast<int>(D_k & 1);
                while (active > 1) {
                    const int pairs = active / 2;
                    for (int i = 0; i < pairs; ++i) {
                        __m256 sa = _mm256_add_ps(partials[i * 2], partials[i * 2 + 1]);
                        __m256 sb = _mm256_add_ps(partials1[i * 2], partials1[i * 2 + 1]);
                        asm("" : "+x"(sa), "+x"(sb));
                        partials[i] = sa;
                        partials1[i] = sb;
                    }
                    if ((active & 1) != 0) {
                        partials[pairs] = partials[active - 1];
                        partials1[pairs] = partials1[active - 1];
                    }
                    active = pairs + (active & 1);
                }
                _mm256_storeu_ps(oRow + dv, active == 0 ? _mm256_setzero_ps() : partials[0]);
                _mm256_storeu_ps(oRow + dv + 8, active == 0 ? _mm256_setzero_ps() : partials1[0]);
            }
        } else if (L > 1 && effectiveLen > 1 &&
                   D_k >= 2 && D_k <= 128 && (D_k & (D_k - 1)) == 0 &&
                   D_v >= 16 && D_v <= 128 && (D_v & 15) == 0) {
            // L2-resident linear-streaming fast path for multi-step decode / MTP verification
            // (e.g. Qwen3.5 M=5 D_k=128 D_v=128 -> 64 KiB head state = 1/8 of Zen 3's 512 KiB L2):
            // reads stateIn ONCE linearly, keeps the head state hot in L2 across t = 0..L-1,
            // writes each prefixBuf[t][h] and stateOutBuf[h] as a SINGLE 100%-contiguous 64 KiB
            // non-temporal stream (eliminating 8x strided-512B WC passes & TLB/DRAM row thrashing),
            // and uses an exact bottom-up power-of-2 pairwise carry tree (4 KiB L1D) for 0-ULP
            // bit-identical IEEE-754 parenthesization to gdrAvx2PairwiseDot2.
            alignas(64) thread_local float tlSCur[128 * 128];
            alignas(32) float tree[8][128];
            alignas(32) float accRow[128];
            alignas(32) float predTree[8][128];
            alignas(32) float predAccRow[128];
            alignas(32) float bdRow[128];

            int topLvl = 0;
            for (int p = pairs0; p > 1; p >>= 1) ++topLvl;
            const float* sInHead = (sInBuf != nullptr) ? (sInBuf + inHeadBase) : nullptr;
            bool havePredNext = false;

            for (LongType t = 0; t < L; ++t) {
                const bool updateState = (t < effectiveLen);
                const bool writePrefix = (prefixBuf != nullptr && t < prefixW && t + 1 < effectiveLen);
                const bool isLastStep = (t == L - 1);
                float* pHead = writePrefix ? (prefixBuf + t * pS0 + b * pS1 + h * pS2) : nullptr;
                const bool streamPrefix = writePrefix &&
                                          ((reinterpret_cast<uintptr_t>(pHead) & 31u) == 0) &&
                                          ((pS3 & 7) == 0);
                if (streamPrefix) usedStreamStore = true;
                float* sOutHead = isLastStep ? (stateOutBuf + outHeadBase) : nullptr;
                const bool streamStateOut = isLastStep && (stateOutBuf != sInBuf) &&
                                            ((reinterpret_cast<uintptr_t>(sOutHead) & 31u) == 0) &&
                                            ((sS2 & 7) == 0);
                if (streamStateOut) usedStreamStore = true;
                const float* qPtr = qLocalBase + t * D_k;
                float* oRow = outBuf + b * oS0 + t * oS1 + h * oS2;

                if (updateState) {
                    const float* kPtr = kLocalBase + t * D_k;
                    const bool readFromInit = (t == 0 && sInHead != nullptr);
                    const bool readFromZero = (t == 0 && sInHead == nullptr);
                    const float* srcBase = readFromInit ? sInHead : tlSCur;
                    const LongType srcStride = readFromInit ? siS2 : D_v;
                    const float* vRow = vBuf + b * vS0 + t * vS1 + h * vS2;
                    const __m256 vExp = _mm256_set1_ps(expGateArr[t]);
                    const __m256 vBeta = _mm256_set1_ps(betaArr[t]);

                    if (readFromZero) {
                        // Initial state is identically zero: pred = 0.0f for every v (preserve IEEE-754
                        // vExp * 0.0f so non-finite gate/expGate matches exact reference).
                        const __m256 vZero = _mm256_setzero_ps();
                        for (LongType c = 0; c < D_v; c += 16) {
                            __m256 decA = _mm256_mul_ps(vExp, vZero);
                            __m256 decB = _mm256_mul_ps(vExp, vZero);
                            asm("" : "+x"(decA), "+x"(decB));
                            __m256 delA = _mm256_sub_ps(_mm256_loadu_ps(vRow + c), decA);
                            __m256 delB = _mm256_sub_ps(_mm256_loadu_ps(vRow + c + 8), decB);
                            asm("" : "+x"(delA), "+x"(delB));
                            __m256 bdA = _mm256_mul_ps(vBeta, delA);
                            __m256 bdB = _mm256_mul_ps(vBeta, delB);
                            asm("" : "+x"(bdA), "+x"(bdB));
                            _mm256_store_ps(bdRow + c, bdA);
                            _mm256_store_ps(bdRow + c + 8, bdB);
                        }
                    } else {
                        const float* predRow = nullptr;
                        if (havePredNext) {
                            // Fused from step t-1 Pass 2: pred_t = S_{t-1}^T k_t is already in predTree[topLvl],
                            // eliminating a full 64 KiB L2 Pass-1 read + pairwise tree reduction for every t >= 1.
                            predRow = predTree[topLvl];
                        } else {
                            // Pass 1 (t == 0 only): linear read of sInHead -> exact bottom-up pairwise pred = S^T k.
                            for (int i = 0; i < pairs0; ++i) {
                                const LongType dk0 = static_cast<LongType>(i * 2);
                                const LongType dk1 = dk0 + 1;
                                const __m256 vk0 = _mm256_set1_ps(kPtr[dk0]);
                                const __m256 vk1 = _mm256_set1_ps(kPtr[dk1]);
                                const float* r0 = srcBase + dk0 * srcStride;
                                const float* r1 = srcBase + dk1 * srcStride;
                                float* dst = ((i & 1) == 0) ? tree[0] : accRow;
                                for (LongType c = 0; c < D_v; c += 16) {
                                    __m256 p0a = _mm256_mul_ps(_mm256_loadu_ps(r0 + c), vk0);
                                    __m256 p1a = _mm256_mul_ps(_mm256_loadu_ps(r1 + c), vk1);
                                    __m256 p0b = _mm256_mul_ps(_mm256_loadu_ps(r0 + c + 8), vk0);
                                    __m256 p1b = _mm256_mul_ps(_mm256_loadu_ps(r1 + c + 8), vk1);
                                    asm("" : "+x"(p0a), "+x"(p1a), "+x"(p0b), "+x"(p1b));
                                    __m256 sa = _mm256_add_ps(p0a, p1a);
                                    __m256 sb = _mm256_add_ps(p0b, p1b);
                                    asm("" : "+x"(sa), "+x"(sb));
                                    _mm256_store_ps(dst + c, sa);
                                    _mm256_store_ps(dst + c + 8, sb);
                                }
                                if ((i & 1) != 0) {
                                    int lvl = 0;
                                    for (int m = i; (m & 1) != 0; m >>= 1, ++lvl) {
                                        const float* leftRow = tree[lvl];
                                        float* mergeDst = ((m >> 1) & 1) != 0 ? accRow : tree[lvl + 1];
                                        for (LongType c = 0; c < D_v; c += 16) {
                                            __m256 sa = _mm256_add_ps(_mm256_load_ps(leftRow + c), _mm256_load_ps(accRow + c));
                                            __m256 sb = _mm256_add_ps(_mm256_load_ps(leftRow + c + 8), _mm256_load_ps(accRow + c + 8));
                                            asm("" : "+x"(sa), "+x"(sb));
                                            _mm256_store_ps(mergeDst + c, sa);
                                            _mm256_store_ps(mergeDst + c + 8, sb);
                                        }
                                    }
                                }
                            }
                            predRow = tree[topLvl];
                        }
                        for (LongType c = 0; c < D_v; c += 16) {
                            __m256 decA = _mm256_mul_ps(vExp, _mm256_load_ps(predRow + c));
                            __m256 decB = _mm256_mul_ps(vExp, _mm256_load_ps(predRow + c + 8));
                            asm("" : "+x"(decA), "+x"(decB));
                            __m256 delA = _mm256_sub_ps(_mm256_loadu_ps(vRow + c), decA);
                            __m256 delB = _mm256_sub_ps(_mm256_loadu_ps(vRow + c + 8), decB);
                            asm("" : "+x"(delA), "+x"(delB));
                            __m256 bdA = _mm256_mul_ps(vBeta, delA);
                            __m256 bdB = _mm256_mul_ps(vBeta, delB);
                            asm("" : "+x"(bdA), "+x"(bdB));
                            _mm256_store_ps(bdRow + c, bdA);
                            _mm256_store_ps(bdRow + c + 8, bdB);
                        }
                    }

                    // Pass 2: fused linear state update + full 64B contiguous NT streaming to prefixOut/stateOut
                    // + pairwise out_t = S_t^T q_t + fused lookahead pred_{t+1} = S_t^T k_{t+1} while S_t is in YMMs.
                    // Because L > 1, isLastStep (t == L - 1) and writePrefix (t + 1 < effectiveLen <= L) are mutually exclusive.
                    const bool needNextPred = (t + 1 < effectiveLen);
                    const float* kNextPtr = needNextPred ? (kLocalBase + (t + 1) * D_k) : nullptr;
                    const __m256 vZero = _mm256_setzero_ps();
                    for (int i = 0; i < pairs0; ++i) {
                        const LongType dk0 = static_cast<LongType>(i * 2);
                        const LongType dk1 = dk0 + 1;
                        const __m256 vk0 = _mm256_set1_ps(kPtr[dk0]);
                        const __m256 vk1 = _mm256_set1_ps(kPtr[dk1]);
                        const __m256 vq0 = _mm256_set1_ps(qPtr[dk0]);
                        const __m256 vq1 = _mm256_set1_ps(qPtr[dk1]);
                        const __m256 vkN0 = needNextPred ? _mm256_set1_ps(kNextPtr[dk0]) : vZero;
                        const __m256 vkN1 = needNextPred ? _mm256_set1_ps(kNextPtr[dk1]) : vZero;
                        const float* s0 = readFromZero ? nullptr : (srcBase + dk0 * srcStride);
                        const float* s1 = readFromZero ? nullptr : (srcBase + dk1 * srcStride);
                        float* cur0 = tlSCur + dk0 * D_v;
                        float* cur1 = tlSCur + dk1 * D_v;
                        float* p0 = writePrefix ? (pHead + dk0 * pS3) : nullptr;
                        float* p1 = writePrefix ? (pHead + dk1 * pS3) : nullptr;
                        float* w0 = isLastStep ? (sOutHead + dk0 * sS2) : nullptr;
                        float* w1 = isLastStep ? (sOutHead + dk1 * sS2) : nullptr;

                        float* outDst = ((i & 1) == 0) ? tree[0] : accRow;
                        float* predDst = ((i & 1) == 0) ? predTree[0] : predAccRow;

                        for (LongType c = 0; c < D_v; c += 16) {
                            const __m256 bdA = _mm256_load_ps(bdRow + c);
                            const __m256 bdB = _mm256_load_ps(bdRow + c + 8);

                            // Row dk0: full 64B cache-line update + store/stream
                            const __m256 x0a = readFromZero ? vZero : _mm256_loadu_ps(s0 + c);
                            const __m256 x0b = readFromZero ? vZero : _mm256_loadu_ps(s0 + c + 8);
                            __m256 d0a = _mm256_mul_ps(vExp, x0a);
                            __m256 u0a = _mm256_mul_ps(bdA, vk0);
                            __m256 d0b = _mm256_mul_ps(vExp, x0b);
                            __m256 u0b = _mm256_mul_ps(bdB, vk0);
                            asm("" : "+x"(d0a), "+x"(u0a), "+x"(d0b), "+x"(u0b));
                            __m256 ns0a = _mm256_add_ps(d0a, u0a);
                            __m256 ns0b = _mm256_add_ps(d0b, u0b);
                            asm("" : "+x"(ns0a), "+x"(ns0b));
                            if (!isLastStep) {
                                _mm256_store_ps(cur0 + c, ns0a);
                                _mm256_store_ps(cur0 + c + 8, ns0b);
                                if (streamPrefix) {
                                    _mm256_stream_ps(p0 + c, ns0a);
                                    _mm256_stream_ps(p0 + c + 8, ns0b);
                                } else if (writePrefix) {
                                    _mm256_storeu_ps(p0 + c, ns0a);
                                    _mm256_storeu_ps(p0 + c + 8, ns0b);
                                }
                            } else if (streamStateOut) {
                                _mm256_stream_ps(w0 + c, ns0a);
                                _mm256_stream_ps(w0 + c + 8, ns0b);
                            } else {
                                _mm256_storeu_ps(w0 + c, ns0a);
                                _mm256_storeu_ps(w0 + c + 8, ns0b);
                            }
                            __m256 qp0a = _mm256_mul_ps(ns0a, vq0);
                            __m256 qp0b = _mm256_mul_ps(ns0b, vq0);
                            asm("" : "+x"(qp0a), "+x"(qp0b));
                            __m256 kp0a = vZero;
                            __m256 kp0b = vZero;
                            if (needNextPred) {
                                kp0a = _mm256_mul_ps(ns0a, vkN0);
                                kp0b = _mm256_mul_ps(ns0b, vkN0);
                                asm("" : "+x"(kp0a), "+x"(kp0b));
                            }

                            // Row dk1: full 64B cache-line update + store/stream + register pair merge
                            const __m256 x1a = readFromZero ? vZero : _mm256_loadu_ps(s1 + c);
                            const __m256 x1b = readFromZero ? vZero : _mm256_loadu_ps(s1 + c + 8);
                            __m256 d1a = _mm256_mul_ps(vExp, x1a);
                            __m256 u1a = _mm256_mul_ps(bdA, vk1);
                            __m256 d1b = _mm256_mul_ps(vExp, x1b);
                            __m256 u1b = _mm256_mul_ps(bdB, vk1);
                            asm("" : "+x"(d1a), "+x"(u1a), "+x"(d1b), "+x"(u1b));
                            __m256 ns1a = _mm256_add_ps(d1a, u1a);
                            __m256 ns1b = _mm256_add_ps(d1b, u1b);
                            asm("" : "+x"(ns1a), "+x"(ns1b));
                            if (!isLastStep) {
                                _mm256_store_ps(cur1 + c, ns1a);
                                _mm256_store_ps(cur1 + c + 8, ns1b);
                                if (streamPrefix) {
                                    _mm256_stream_ps(p1 + c, ns1a);
                                    _mm256_stream_ps(p1 + c + 8, ns1b);
                                } else if (writePrefix) {
                                    _mm256_storeu_ps(p1 + c, ns1a);
                                    _mm256_storeu_ps(p1 + c + 8, ns1b);
                                }
                            } else if (streamStateOut) {
                                _mm256_stream_ps(w1 + c, ns1a);
                                _mm256_stream_ps(w1 + c + 8, ns1b);
                            } else {
                                _mm256_storeu_ps(w1 + c, ns1a);
                                _mm256_storeu_ps(w1 + c + 8, ns1b);
                            }
                            __m256 qp1a = _mm256_mul_ps(ns1a, vq1);
                            __m256 qp1b = _mm256_mul_ps(ns1b, vq1);
                            asm("" : "+x"(qp1a), "+x"(qp1b));
                            __m256 qsa = _mm256_add_ps(qp0a, qp1a);
                            __m256 qsb = _mm256_add_ps(qp0b, qp1b);
                            asm("" : "+x"(qsa), "+x"(qsb));
                            _mm256_store_ps(outDst + c, qsa);
                            _mm256_store_ps(outDst + c + 8, qsb);

                            if (needNextPred) {
                                __m256 kp1a = _mm256_mul_ps(ns1a, vkN1);
                                __m256 kp1b = _mm256_mul_ps(ns1b, vkN1);
                                asm("" : "+x"(kp1a), "+x"(kp1b));
                                __m256 ksa = _mm256_add_ps(kp0a, kp1a);
                                __m256 ksb = _mm256_add_ps(kp0b, kp1b);
                                asm("" : "+x"(ksa), "+x"(ksb));
                                _mm256_store_ps(predDst + c, ksa);
                                _mm256_store_ps(predDst + c + 8, ksb);
                            }
                        }

                        if ((i & 1) != 0) {
                            int lvl = 0;
                            for (int m = i; (m & 1) != 0; m >>= 1, ++lvl) {
                                const float* leftRow = tree[lvl];
                                float* mergeOutDst = ((m >> 1) & 1) != 0 ? accRow : tree[lvl + 1];
                                if (needNextPred) {
                                    const float* predLeft = predTree[lvl];
                                    float* mergePredDst = ((m >> 1) & 1) != 0 ? predAccRow : predTree[lvl + 1];
                                    for (LongType c = 0; c < D_v; c += 16) {
                                        __m256 sa = _mm256_add_ps(_mm256_load_ps(leftRow + c), _mm256_load_ps(accRow + c));
                                        __m256 sb = _mm256_add_ps(_mm256_load_ps(leftRow + c + 8), _mm256_load_ps(accRow + c + 8));
                                        __m256 pa = _mm256_add_ps(_mm256_load_ps(predLeft + c), _mm256_load_ps(predAccRow + c));
                                        __m256 pb = _mm256_add_ps(_mm256_load_ps(predLeft + c + 8), _mm256_load_ps(predAccRow + c + 8));
                                        asm("" : "+x"(sa), "+x"(sb), "+x"(pa), "+x"(pb));
                                        _mm256_store_ps(mergeOutDst + c, sa);
                                        _mm256_store_ps(mergeOutDst + c + 8, sb);
                                        _mm256_store_ps(mergePredDst + c, pa);
                                        _mm256_store_ps(mergePredDst + c + 8, pb);
                                    }
                                } else {
                                    for (LongType c = 0; c < D_v; c += 16) {
                                        __m256 sa = _mm256_add_ps(_mm256_load_ps(leftRow + c), _mm256_load_ps(accRow + c));
                                        __m256 sb = _mm256_add_ps(_mm256_load_ps(leftRow + c + 8), _mm256_load_ps(accRow + c + 8));
                                        asm("" : "+x"(sa), "+x"(sb));
                                        _mm256_store_ps(mergeOutDst + c, sa);
                                        _mm256_store_ps(mergeOutDst + c + 8, sb);
                                    }
                                }
                            }
                        }
                    }

                    havePredNext = needNextPred;
                    const float* outRes = tree[topLvl];
                    for (LongType c = 0; c < D_v; c += 16) {
                        _mm256_storeu_ps(oRow + c, _mm256_load_ps(outRes + c));
                        _mm256_storeu_ps(oRow + c + 8, _mm256_load_ps(outRes + c + 8));
                    }
                } else {
                    // Padded timestep (t >= effectiveLen): read-only S^T q + optional final stateOut flush.
                    for (int i = 0; i < pairs0; ++i) {
                        const LongType dk0 = static_cast<LongType>(i * 2);
                        const LongType dk1 = dk0 + 1;
                        const __m256 vq0 = _mm256_set1_ps(qPtr[dk0]);
                        const __m256 vq1 = _mm256_set1_ps(qPtr[dk1]);
                        const float* r0 = tlSCur + dk0 * D_v;
                        const float* r1 = tlSCur + dk1 * D_v;
                        float* dst = ((i & 1) == 0) ? tree[0] : accRow;
                        for (LongType c = 0; c < D_v; c += 16) {
                            __m256 p0a = _mm256_mul_ps(_mm256_load_ps(r0 + c), vq0);
                            __m256 p1a = _mm256_mul_ps(_mm256_load_ps(r1 + c), vq1);
                            __m256 p0b = _mm256_mul_ps(_mm256_load_ps(r0 + c + 8), vq0);
                            __m256 p1b = _mm256_mul_ps(_mm256_load_ps(r1 + c + 8), vq1);
                            asm("" : "+x"(p0a), "+x"(p1a), "+x"(p0b), "+x"(p1b));
                            __m256 sa = _mm256_add_ps(p0a, p1a);
                            __m256 sb = _mm256_add_ps(p0b, p1b);
                            asm("" : "+x"(sa), "+x"(sb));
                            _mm256_store_ps(dst + c, sa);
                            _mm256_store_ps(dst + c + 8, sb);
                        }
                        if ((i & 1) != 0) {
                            int lvl = 0;
                            for (int m = i; (m & 1) != 0; m >>= 1, ++lvl) {
                                const float* leftRow = tree[lvl];
                                for (LongType c = 0; c < D_v; c += 16) {
                                    __m256 sa = _mm256_add_ps(_mm256_load_ps(leftRow + c), _mm256_load_ps(accRow + c));
                                    __m256 sb = _mm256_add_ps(_mm256_load_ps(leftRow + c + 8), _mm256_load_ps(accRow + c + 8));
                                    asm("" : "+x"(sa), "+x"(sb));
                                    _mm256_store_ps(accRow + c, sa);
                                    _mm256_store_ps(accRow + c + 8, sb);
                                }
                            }
                            std::memcpy(tree[lvl], accRow, static_cast<size_t>(D_v) * sizeof(float));
                        }
                    }
                    const float* outRes = tree[topLvl];
                    for (LongType c = 0; c < D_v; c += 16) {
                        _mm256_storeu_ps(oRow + c, _mm256_load_ps(outRes + c));
                        _mm256_storeu_ps(oRow + c + 8, _mm256_load_ps(outRes + c + 8));
                    }
                    if (isLastStep) {
                        if (streamStateOut) {
                            for (LongType dk = 0; dk < D_k; ++dk) {
                                const float* r = tlSCur + dk * D_v;
                                float* w = sOutHead + dk * sS2;
                                for (LongType c = 0; c < D_v; c += 16) {
                                    _mm256_stream_ps(w + c, _mm256_load_ps(r + c));
                                    _mm256_stream_ps(w + c + 8, _mm256_load_ps(r + c + 8));
                                }
                            }
                        } else {
                            for (LongType dk = 0; dk < D_k; ++dk) {
                                std::memcpy(sOutHead + dk * sS2, tlSCur + dk * D_v,
                                            static_cast<size_t>(D_v) * sizeof(float));
                            }
                        }
                    }
                }
            }
            dv = D_v;
        }
        // Multi-step decode / MTP verification (L > 1): stream 16 floats (64B = 1 full cache line)
        // per dk row so L1D loads, stateOut writes, and non-temporal prefixBuf writes (_mm256_stream_ps)
        // complete full 64B cache lines without partial write-combining splits or L3 RFO thrashing.
        for (; dv + 16 <= D_v; dv += 16) {
            if (sInBuf != nullptr) {
                for (LongType dk = 0; dk < D_k; ++dk) {
                    const float* r = sInBuf + inHeadBase + dk * siS2 + dv;
                    sTile[dk] = _mm256_loadu_ps(r);
                    sTileB[dk] = _mm256_loadu_ps(r + 8);
                }
            } else {
                const __m256 zero = _mm256_setzero_ps();
                for (LongType dk = 0; dk < D_k; ++dk) {
                    sTile[dk] = zero;
                    sTileB[dk] = zero;
                }
            }

            for (LongType t = 0; t < L; ++t) {
                const bool updateState = t < effectiveLen;
                const bool writePrefix = (prefixBuf != nullptr && t < prefixW && t + 1 < effectiveLen);
                const bool isLastStep = (t == L - 1);
                float* pBase = writePrefix ? (prefixBuf + t * pS0 + b * pS1 + h * pS2 + dv) : nullptr;
                const bool streamPrefix = writePrefix &&
                                          ((reinterpret_cast<uintptr_t>(pBase) & 31u) == 0) &&
                                          ((pS3 & 7) == 0);
                if (streamPrefix) usedStreamStore = true;
                float* sOutCol = isLastStep ? (stateOutBuf + outHeadBase + dv) : nullptr;
                const bool streamStateOut = isLastStep && (stateOutBuf != sInBuf) &&
                                            ((reinterpret_cast<uintptr_t>(sOutCol) & 31u) == 0) &&
                                            ((sS2 & 7) == 0);
                if (streamStateOut) usedStreamStore = true;
                const float* qPtr = qLocalBase + t * D_k;

                if (updateState) {
                    const float* kPtr = kLocalBase + t * D_k;
                    __m256 predA, predB;
                    gdrAvx2PairwiseDot2(sTile, sTileB, kPtr, D_k, predA, predB);
                    const float* vRow = vBuf + b * vS0 + t * vS1 + h * vS2 + dv;
                    const __m256 vValA = _mm256_loadu_ps(vRow);
                    const __m256 vValB = _mm256_loadu_ps(vRow + 8);
                    const __m256 vExp = _mm256_set1_ps(expGateArr[t]);
                    const __m256 vBeta = _mm256_set1_ps(betaArr[t]);
                    __m256 decA = _mm256_mul_ps(vExp, predA);
                    __m256 decB = _mm256_mul_ps(vExp, predB);
                    asm("" : "+x"(decA), "+x"(decB));
                    __m256 delA = _mm256_sub_ps(vValA, decA);
                    __m256 delB = _mm256_sub_ps(vValB, decB);
                    asm("" : "+x"(delA), "+x"(delB));
                    __m256 bdA = _mm256_mul_ps(vBeta, delA);
                    __m256 bdB = _mm256_mul_ps(vBeta, delB);
                    asm("" : "+x"(bdA), "+x"(bdB));

                    for (int i = 0; i < pairs0; ++i) {
                        const LongType dk0 = static_cast<LongType>(i * 2);
                        const LongType dk1 = dk0 + 1;
                        const __m256 vk0 = _mm256_set1_ps(kPtr[dk0]);
                        const __m256 vk1 = _mm256_set1_ps(kPtr[dk1]);
                        const __m256 vq0 = _mm256_set1_ps(qPtr[dk0]);
                        const __m256 vq1 = _mm256_set1_ps(qPtr[dk1]);

                        __m256 d0a = _mm256_mul_ps(vExp, sTile[dk0]);
                        __m256 u0a = _mm256_mul_ps(bdA, vk0);
                        __m256 d1a = _mm256_mul_ps(vExp, sTile[dk1]);
                        __m256 u1a = _mm256_mul_ps(bdA, vk1);
                        asm("" : "+x"(d0a), "+x"(u0a), "+x"(d1a), "+x"(u1a));
                        __m256 ns0a = _mm256_add_ps(d0a, u0a);
                        __m256 ns1a = _mm256_add_ps(d1a, u1a);
                        asm("" : "+x"(ns0a), "+x"(ns1a));

                        __m256 d0b = _mm256_mul_ps(vExp, sTileB[dk0]);
                        __m256 u0b = _mm256_mul_ps(bdB, vk0);
                        __m256 d1b = _mm256_mul_ps(vExp, sTileB[dk1]);
                        __m256 u1b = _mm256_mul_ps(bdB, vk1);
                        asm("" : "+x"(d0b), "+x"(u0b), "+x"(d1b), "+x"(u1b));
                        __m256 ns0b = _mm256_add_ps(d0b, u0b);
                        __m256 ns1b = _mm256_add_ps(d1b, u1b);
                        asm("" : "+x"(ns0b), "+x"(ns1b));

                        if (!isLastStep) {
                            sTile[dk0] = ns0a;
                            sTile[dk1] = ns1a;
                            sTileB[dk0] = ns0b;
                            sTileB[dk1] = ns1b;
                        } else if (streamStateOut) {
                            float* w0 = sOutCol + dk0 * sS2;
                            float* w1 = sOutCol + dk1 * sS2;
                            _mm256_stream_ps(w0, ns0a);
                            _mm256_stream_ps(w0 + 8, ns0b);
                            _mm256_stream_ps(w1, ns1a);
                            _mm256_stream_ps(w1 + 8, ns1b);
                        } else {
                            float* w0 = sOutCol + dk0 * sS2;
                            float* w1 = sOutCol + dk1 * sS2;
                            _mm256_storeu_ps(w0, ns0a);
                            _mm256_storeu_ps(w0 + 8, ns0b);
                            _mm256_storeu_ps(w1, ns1a);
                            _mm256_storeu_ps(w1 + 8, ns1b);
                        }
                        if (streamPrefix) {
                            float* p0 = pBase + dk0 * pS3;
                            float* p1 = pBase + dk1 * pS3;
                            _mm256_stream_ps(p0, ns0a);
                            _mm256_stream_ps(p0 + 8, ns0b);
                            _mm256_stream_ps(p1, ns1a);
                            _mm256_stream_ps(p1 + 8, ns1b);
                        } else if (writePrefix) {
                            float* p0 = pBase + dk0 * pS3;
                            float* p1 = pBase + dk1 * pS3;
                            _mm256_storeu_ps(p0, ns0a);
                            _mm256_storeu_ps(p0 + 8, ns0b);
                            _mm256_storeu_ps(p1, ns1a);
                            _mm256_storeu_ps(p1 + 8, ns1b);
                        }
                        __m256 qp0a = _mm256_mul_ps(ns0a, vq0);
                        __m256 qp1a = _mm256_mul_ps(ns1a, vq1);
                        __m256 qp0b = _mm256_mul_ps(ns0b, vq0);
                        __m256 qp1b = _mm256_mul_ps(ns1b, vq1);
                        asm("" : "+x"(qp0a), "+x"(qp1a), "+x"(qp0b), "+x"(qp1b));
                        __m256 qsa = _mm256_add_ps(qp0a, qp1a);
                        __m256 qsb = _mm256_add_ps(qp0b, qp1b);
                        asm("" : "+x"(qsa), "+x"(qsb));
                        partials[i] = qsa;
                        partialsB[i] = qsb;
                    }
                    if ((D_k & 1) != 0) {
                        const LongType dkLast = D_k - 1;
                        const __m256 vkL = _mm256_set1_ps(kPtr[dkLast]);
                        const __m256 vqL = _mm256_set1_ps(qPtr[dkLast]);
                        __m256 dLa = _mm256_mul_ps(vExp, sTile[dkLast]);
                        __m256 uLa = _mm256_mul_ps(bdA, vkL);
                        __m256 dLb = _mm256_mul_ps(vExp, sTileB[dkLast]);
                        __m256 uLb = _mm256_mul_ps(bdB, vkL);
                        asm("" : "+x"(dLa), "+x"(uLa), "+x"(dLb), "+x"(uLb));
                        __m256 nsLa = _mm256_add_ps(dLa, uLa);
                        __m256 nsLb = _mm256_add_ps(dLb, uLb);
                        asm("" : "+x"(nsLa), "+x"(nsLb));
                        if (!isLastStep) {
                            sTile[dkLast] = nsLa;
                            sTileB[dkLast] = nsLb;
                        } else if (streamStateOut) {
                            float* wL = sOutCol + dkLast * sS2;
                            _mm256_stream_ps(wL, nsLa);
                            _mm256_stream_ps(wL + 8, nsLb);
                        } else {
                            float* wL = sOutCol + dkLast * sS2;
                            _mm256_storeu_ps(wL, nsLa);
                            _mm256_storeu_ps(wL + 8, nsLb);
                        }
                        if (streamPrefix) {
                            float* pL = pBase + dkLast * pS3;
                            _mm256_stream_ps(pL, nsLa);
                            _mm256_stream_ps(pL + 8, nsLb);
                        } else if (writePrefix) {
                            float* pL = pBase + dkLast * pS3;
                            _mm256_storeu_ps(pL, nsLa);
                            _mm256_storeu_ps(pL + 8, nsLb);
                        }
                        __m256 qpLa = _mm256_mul_ps(nsLa, vqL);
                        __m256 qpLb = _mm256_mul_ps(nsLb, vqL);
                        asm("" : "+x"(qpLa), "+x"(qpLb));
                        partials[pairs0] = qpLa;
                        partialsB[pairs0] = qpLb;
                    }
                    int active = pairs0 + static_cast<int>(D_k & 1);
                    while (active > 1) {
                        const int pairs = active / 2;
                        for (int i = 0; i < pairs; ++i) {
                            __m256 sa = _mm256_add_ps(partials[i * 2], partials[i * 2 + 1]);
                            __m256 sb = _mm256_add_ps(partialsB[i * 2], partialsB[i * 2 + 1]);
                            asm("" : "+x"(sa), "+x"(sb));
                            partials[i] = sa;
                            partialsB[i] = sb;
                        }
                        if ((active & 1) != 0) {
                            partials[pairs] = partials[active - 1];
                            partialsB[pairs] = partialsB[active - 1];
                        }
                        active = pairs + (active & 1);
                    }
                    float* oPtr = outBuf + b * oS0 + t * oS1 + h * oS2 + dv;
                    _mm256_storeu_ps(oPtr, active == 0 ? _mm256_setzero_ps() : partials[0]);
                    _mm256_storeu_ps(oPtr + 8, active == 0 ? _mm256_setzero_ps() : partialsB[0]);
                } else {
                    float* oPtr = outBuf + b * oS0 + t * oS1 + h * oS2 + dv;
                    __m256 oA, oB;
                    gdrAvx2PairwiseDot2(sTile, sTileB, qPtr, D_k, oA, oB);
                    _mm256_storeu_ps(oPtr, oA);
                    _mm256_storeu_ps(oPtr + 8, oB);
                    if (isLastStep) {
                        if (streamStateOut) {
                            for (LongType dk = 0; dk < D_k; ++dk) {
                                float* w = sOutCol + dk * sS2;
                                _mm256_stream_ps(w, sTile[dk]);
                                _mm256_stream_ps(w + 8, sTileB[dk]);
                            }
                        } else {
                            for (LongType dk = 0; dk < D_k; ++dk) {
                                float* w = sOutCol + dk * sS2;
                                _mm256_storeu_ps(w, sTile[dk]);
                                _mm256_storeu_ps(w + 8, sTileB[dk]);
                            }
                        }
                    }
                }
            }
        }
        for (; dv + 8 <= D_v; dv += 8) {
            if (sInBuf != nullptr) {
                for (LongType dk = 0; dk < D_k; ++dk) {
                    sTile[dk] = _mm256_loadu_ps(sInBuf + inHeadBase + dk * siS2 + dv);
                }
            } else {
                const __m256 zero = _mm256_setzero_ps();
                for (LongType dk = 0; dk < D_k; ++dk) sTile[dk] = zero;
            }

            for (LongType t = 0; t < L; ++t) {
                const bool updateState = t < effectiveLen;
                const bool writePrefix = (prefixBuf != nullptr && t < prefixW && t + 1 < effectiveLen);
                const bool isLastStep = (t == L - 1);
                float* pBase = writePrefix ? (prefixBuf + t * pS0 + b * pS1 + h * pS2 + dv) : nullptr;
                float* sOutCol = isLastStep ? (stateOutBuf + outHeadBase + dv) : nullptr;
                const float* qPtr = qLocalBase + t * D_k;

                if (updateState) {
                    const float* kPtr = kLocalBase + t * D_k;
                    const __m256 pred = gdrAvx2PairwiseDot(sTile, kPtr, D_k);
                    const __m256 vVal = _mm256_loadu_ps(vBuf + b * vS0 + t * vS1 + h * vS2 + dv);
                    const __m256 vExp = _mm256_set1_ps(expGateArr[t]);
                    const __m256 vBeta = _mm256_set1_ps(betaArr[t]);
                    __m256 decPred = _mm256_mul_ps(vExp, pred);
                    asm("" : "+x"(decPred));
                    __m256 delta = _mm256_sub_ps(vVal, decPred);
                    asm("" : "+x"(delta));
                    __m256 betaDelta = _mm256_mul_ps(vBeta, delta);
                    asm("" : "+x"(betaDelta));

                    for (int i = 0; i < pairs0; ++i) {
                        const LongType dk0 = static_cast<LongType>(i * 2);
                        const LongType dk1 = dk0 + 1;
                        __m256 d0 = _mm256_mul_ps(vExp, sTile[dk0]);
                        __m256 u0 = _mm256_mul_ps(betaDelta, _mm256_set1_ps(kPtr[dk0]));
                        __m256 d1 = _mm256_mul_ps(vExp, sTile[dk1]);
                        __m256 u1 = _mm256_mul_ps(betaDelta, _mm256_set1_ps(kPtr[dk1]));
                        asm("" : "+x"(d0), "+x"(u0), "+x"(d1), "+x"(u1));
                        __m256 ns0 = _mm256_add_ps(d0, u0);
                        __m256 ns1 = _mm256_add_ps(d1, u1);
                        asm("" : "+x"(ns0), "+x"(ns1));
                        if (!isLastStep) {
                            sTile[dk0] = ns0;
                            sTile[dk1] = ns1;
                        } else {
                            _mm256_storeu_ps(sOutCol + dk0 * sS2, ns0);
                            _mm256_storeu_ps(sOutCol + dk1 * sS2, ns1);
                        }
                        if (writePrefix) {
                            _mm256_storeu_ps(pBase + dk0 * pS3, ns0);
                            _mm256_storeu_ps(pBase + dk1 * pS3, ns1);
                        }
                        __m256 qp0 = _mm256_mul_ps(ns0, _mm256_set1_ps(qPtr[dk0]));
                        __m256 qp1 = _mm256_mul_ps(ns1, _mm256_set1_ps(qPtr[dk1]));
                        asm("" : "+x"(qp0), "+x"(qp1));
                        __m256 qs = _mm256_add_ps(qp0, qp1);
                        asm("" : "+x"(qs));
                        partials[i] = qs;
                    }
                    if ((D_k & 1) != 0) {
                        const LongType dkLast = D_k - 1;
                        __m256 dL = _mm256_mul_ps(vExp, sTile[dkLast]);
                        __m256 uL = _mm256_mul_ps(betaDelta, _mm256_set1_ps(kPtr[dkLast]));
                        asm("" : "+x"(dL), "+x"(uL));
                        __m256 nsL = _mm256_add_ps(dL, uL);
                        asm("" : "+x"(nsL));
                        if (!isLastStep) {
                            sTile[dkLast] = nsL;
                        } else {
                            _mm256_storeu_ps(sOutCol + dkLast * sS2, nsL);
                        }
                        if (writePrefix) {
                            _mm256_storeu_ps(pBase + dkLast * pS3, nsL);
                        }
                        __m256 qpL = _mm256_mul_ps(nsL, _mm256_set1_ps(qPtr[dkLast]));
                        asm("" : "+x"(qpL));
                        partials[pairs0] = qpL;
                    }
                    int active = pairs0 + static_cast<int>(D_k & 1);
                    while (active > 1) {
                        const int pairs = active / 2;
                        for (int i = 0; i < pairs; ++i) {
                            __m256 s = _mm256_add_ps(partials[i * 2], partials[i * 2 + 1]);
                            asm("" : "+x"(s));
                            partials[i] = s;
                        }
                        if ((active & 1) != 0) partials[pairs] = partials[active - 1];
                        active = pairs + (active & 1);
                    }
                    const __m256 outVec = active == 0 ? _mm256_setzero_ps() : partials[0];
                    _mm256_storeu_ps(outBuf + b * oS0 + t * oS1 + h * oS2 + dv, outVec);
                } else {
                    const __m256 outVec = gdrAvx2PairwiseDot(sTile, qPtr, D_k);
                    _mm256_storeu_ps(outBuf + b * oS0 + t * oS1 + h * oS2 + dv, outVec);
                    if (isLastStep) {
                        for (LongType dk = 0; dk < D_k; ++dk) {
                            _mm256_storeu_ps(sOutCol + dk * sS2, sTile[dk]);
                        }
                    }
                }
            }
        }

        for (; dv < D_v; ++dv) {
            float sCol[GDR_MAX_HEAD_DIM];
            if (sInBuf != nullptr) {
                for (LongType dk = 0; dk < D_k; ++dk) sCol[dk] = sInBuf[inHeadBase + dk * siS2 + dv];
            } else {
                std::memset(sCol, 0, static_cast<size_t>(D_k) * sizeof(float));
            }
            for (LongType t = 0; t < L; ++t) {
                if (t < effectiveLen) {
                    const float* kPtr = kLocalBase + t * D_k;
                    const float pred = gatedDeltaReproducibleDot<float>(sCol, kPtr, static_cast<int>(D_k));
                    const float vVal = vBuf[b * vS0 + t * vS1 + h * vS2 + dv];
                    const float betaDelta = gdrMul<float>(betaArr[t], gdrSub<float>(vVal, gdrMul<float>(expGateArr[t], pred)));
                    for (LongType dk = 0; dk < D_k; ++dk) {
                        sCol[dk] = gdrAdd<float>(gdrMul<float>(expGateArr[t], sCol[dk]),
                                                 gdrMul<float>(betaDelta, kPtr[dk]));
                    }
                    if (prefixBuf != nullptr && t < prefixW && t + 1 < effectiveLen) {
                        float* pBase = prefixBuf + t * pS0 + b * pS1 + h * pS2 + dv;
                        for (LongType dk = 0; dk < D_k; ++dk) pBase[dk * pS3] = sCol[dk];
                    }
                }
                outBuf[b * oS0 + t * oS1 + h * oS2 + dv] =
                    gatedDeltaReproducibleDot<float>(sCol, qLocalBase + t * D_k, static_cast<int>(D_k));
            }
            for (LongType dk = 0; dk < D_k; ++dk) {
                stateOutBuf[outHeadBase + dk * sS2 + dv] = sCol[dk];
            }
        }
    }
    if (usedStreamStore) {
        _mm_sfence();
    }
}

static void gatedDeltaRuleAvx2Tiled_(LongType B, LongType L, LongType H, LongType qkGroup,
                                     LongType D_k, LongType D_v, LongType effectiveLen,
                                     const float* qBuf, const float* kBuf, const float* vBuf,
                                     const float* betaBuf, const float* gateBuf,
                                     const float* dtBiasBuf, LongType dtBiasS0,
                                     const float* ssmABuf, LongType ssmAS0,
                                     const float* sInBuf, float* outBuf, float* stateOutBuf,
                                     float* prefixBuf, LongType prefixW,
                                     LongType qS0, LongType qS1, LongType qS2, LongType qS3,
                                     LongType kS0, LongType kS1, LongType kS2, LongType kS3,
                                     LongType vS0, LongType vS1, LongType vS2,
                                     LongType bS0, LongType bS1, LongType bS2,
                                     LongType gS0, LongType gS1, LongType gS2,
                                     LongType oS0, LongType oS1, LongType oS2,
                                     LongType sS0, LongType sS1, LongType sS2,
                                     LongType siS0, LongType siS1, LongType siS2,
                                     LongType pS0, LongType pS1, LongType pS2, LongType pS3) {
    const LongType totalHeads = B * H;
    const LongType maxThreads = static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads());
    if (L <= 64 && totalHeads >= 2 && maxThreads >= 2) {
        struct GdrSpinCtx {
            LongType B, L, H, qkGroup, D_k, D_v, effectiveLen;
            const float* qBuf;
            const float* kBuf;
            const float* vBuf;
            const float* betaBuf;
            const float* gateBuf;
            const float* dtBiasBuf;
            LongType dtBiasS0;
            const float* ssmABuf;
            LongType ssmAS0;
            const float* sInBuf;
            float* outBuf;
            float* stateOutBuf;
            float* prefixBuf;
            LongType prefixW;
            LongType qS0, qS1, qS2, qS3, kS0, kS1, kS2, kS3, vS0, vS1, vS2;
            LongType bS0, bS1, bS2, gS0, gS1, gS2, oS0, oS1, oS2;
            LongType sS0, sS1, sS2, siS0, siS1, siS2, pS0, pS1, pS2, pS3;
            LongType totalHeads;
            int numTasks;
        };
        // L <= 8 (decode L=1, MTP L=5): memory-bound, keep on 8-core cross-CCD decode spin pool.
        // L > 8 (prefill L=19/64): compute-bound, scale across up to 16 physical cores (1 head/core for H=16).
        const LongType coreCap = (L <= 8) ? 8 : 16;
        const int numTasks = static_cast<int>(std::min<LongType>(std::min<LongType>(coreCap, maxThreads), totalHeads));
        GdrSpinCtx ctx{B, L, H, qkGroup, D_k, D_v, effectiveLen,
                       qBuf, kBuf, vBuf, betaBuf, gateBuf, dtBiasBuf, dtBiasS0, ssmABuf, ssmAS0,
                       sInBuf, outBuf, stateOutBuf,
                       prefixBuf, prefixW,
                       qS0, qS1, qS2, qS3, kS0, kS1, kS2, kS3, vS0, vS1, vS2,
                       bS0, bS1, bS2, gS0, gS1, gS2, oS0, oS1, oS2,
                       sS0, sS1, sS2, siS0, siS1, siS2, pS0, pS1, pS2, pS3,
                       totalHeads, numTasks};
        auto spinFn = +[](int taskId, void* raw) {
            const auto* c = static_cast<const GdrSpinCtx*>(raw);
            const LongType base = c->totalHeads / c->numTasks;
            const LongType rem = c->totalHeads % c->numTasks;
            const LongType h0 = taskId * base + (taskId < rem ? taskId : rem);
            const LongType h1 = h0 + base + (taskId < rem ? 1 : 0);
            if (h0 < h1) {
                gatedDeltaRuleAvx2Range_(h0, h1, c->B, c->L, c->H, c->qkGroup, c->D_k, c->D_v, c->effectiveLen,
                                         c->qBuf, c->kBuf, c->vBuf, c->betaBuf, c->gateBuf,
                                         c->dtBiasBuf, c->dtBiasS0, c->ssmABuf, c->ssmAS0, c->sInBuf,
                                         c->outBuf, c->stateOutBuf, c->prefixBuf, c->prefixW,
                                         c->qS0, c->qS1, c->qS2, c->qS3, c->kS0, c->kS1, c->kS2, c->kS3,
                                         c->vS0, c->vS1, c->vS2, c->bS0, c->bS1, c->bS2, c->gS0, c->gS1, c->gS2,
                                         c->oS0, c->oS1, c->oS2, c->sS0, c->sS1, c->sS2,
                                         c->siS0, c->siS1, c->siS2, c->pS0, c->pS1, c->pS2, c->pS3);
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
    auto func = PRAGMA_THREADS_FOR {
        gatedDeltaRuleAvx2Range_(start, stop, B, L, H, qkGroup, D_k, D_v, effectiveLen,
                                 qBuf, kBuf, vBuf, betaBuf, gateBuf, dtBiasBuf, dtBiasS0, ssmABuf, ssmAS0,
                                 sInBuf, outBuf, stateOutBuf,
                                 prefixBuf, prefixW,
                                 qS0, qS1, qS2, qS3, kS0, kS1, kS2, kS3,
                                 vS0, vS1, vS2, bS0, bS1, bS2, gS0, gS1, gS2,
                                 oS0, oS1, oS2, sS0, sS1, sS2, siS0, siS1, siS2,
                                 pS0, pS1, pS2, pS3);
    };
    const LongType targetThreads = (L == 1 && B * H * D_k * D_v <= 524288)
        ? std::min<LongType>(std::min<LongType>(8, maxThreads), totalHeads)
        : std::min<LongType>(maxThreads, totalHeads);
    const int nW = static_cast<int>(std::max<LongType>(1, targetThreads));
    if (nW >= 2 && nW <= sd::detail::cpuWideSpinPoolMaxThreads()) {
        struct GdrWideCtx {
            decltype(&func) fn;
            LongType totalHeads;
            int workers;
        } wctx{&func, totalHeads, nW};
        auto wideFn = +[](int tid, void* raw) {
            auto* c = static_cast<GdrWideCtx*>(raw);
            const LongType h0 = (static_cast<LongType>(tid) * c->totalHeads) / c->workers;
            const LongType h1 = (static_cast<LongType>(tid + 1) * c->totalHeads) / c->workers;
            if (h0 < h1) (*c->fn)(static_cast<uint64_t>(tid), h0, h1, 1);
        };
        if (sd::detail::tryRunCpuWideSpinTasks(nW, wideFn, &wctx)) {
            return;
        }
    }
    samediff::Threads::parallel_tad(func, 0, totalHeads, 1, std::max<LongType>(1, targetThreads));
}
#endif

#if (defined(__GNUC__) || defined(__clang__)) && defined(__aarch64__)
static SD_INLINE float32x4_t gdrNeonPairwiseDot1(const float32x4_t* sTile, const float* vec, LongType D_k) {
    alignas(16) float32x4_t partials[(GDR_MAX_HEAD_DIM + 1) / 2];
    const int pairs0 = static_cast<int>(D_k / 2);
    for (int i = 0; i < pairs0; ++i) {
        float32x4_t p0 = vmulq_f32(sTile[i * 2], vdupq_n_f32(vec[i * 2]));
        float32x4_t p1 = vmulq_f32(sTile[i * 2 + 1], vdupq_n_f32(vec[i * 2 + 1]));
        asm("" : "+w"(p0), "+w"(p1));
        float32x4_t s = vaddq_f32(p0, p1);
        asm("" : "+w"(s));
        partials[i] = s;
    }
    if ((D_k & 1) != 0) {
        float32x4_t plast = vmulq_f32(sTile[D_k - 1], vdupq_n_f32(vec[D_k - 1]));
        asm("" : "+w"(plast));
        partials[pairs0] = plast;
    }
    int active = pairs0 + static_cast<int>(D_k & 1);
    while (active > 1) {
        const int pairs = active / 2;
        for (int i = 0; i < pairs; ++i) {
            float32x4_t s = vaddq_f32(partials[i * 2], partials[i * 2 + 1]);
            asm("" : "+w"(s));
            partials[i] = s;
        }
        if ((active & 1) != 0) {
            partials[pairs] = partials[active - 1];
        }
        active = pairs + (active & 1);
    }
    return active == 0 ? vdupq_n_f32(0.0f) : partials[0];
}

static SD_INLINE void gdrNeonPairwiseDot4(const float32x4_t* s0, const float32x4_t* s1,
                                          const float32x4_t* s2, const float32x4_t* s3,
                                          const float* vec, LongType D_k,
                                          float32x4_t& out0, float32x4_t& out1,
                                          float32x4_t& out2, float32x4_t& out3) {
    alignas(16) float32x4_t pA[(GDR_MAX_HEAD_DIM + 1) / 2];
    alignas(16) float32x4_t pB[(GDR_MAX_HEAD_DIM + 1) / 2];
    alignas(16) float32x4_t pC[(GDR_MAX_HEAD_DIM + 1) / 2];
    alignas(16) float32x4_t pD[(GDR_MAX_HEAD_DIM + 1) / 2];
    const int pairs0 = static_cast<int>(D_k / 2);
    for (int i = 0; i < pairs0; ++i) {
        const float32x4_t v0 = vdupq_n_f32(vec[i * 2]);
        const float32x4_t v1 = vdupq_n_f32(vec[i * 2 + 1]);
        float32x4_t a0 = vmulq_f32(s0[i * 2], v0), a1 = vmulq_f32(s0[i * 2 + 1], v1);
        float32x4_t b0 = vmulq_f32(s1[i * 2], v0), b1 = vmulq_f32(s1[i * 2 + 1], v1);
        float32x4_t c0 = vmulq_f32(s2[i * 2], v0), c1 = vmulq_f32(s2[i * 2 + 1], v1);
        float32x4_t d0 = vmulq_f32(s3[i * 2], v0), d1 = vmulq_f32(s3[i * 2 + 1], v1);
        asm("" : "+w"(a0), "+w"(a1), "+w"(b0), "+w"(b1), "+w"(c0), "+w"(c1), "+w"(d0), "+w"(d1));
        float32x4_t sa = vaddq_f32(a0, a1);
        float32x4_t sb = vaddq_f32(b0, b1);
        float32x4_t sc = vaddq_f32(c0, c1);
        float32x4_t sd = vaddq_f32(d0, d1);
        asm("" : "+w"(sa), "+w"(sb), "+w"(sc), "+w"(sd));
        pA[i] = sa;
        pB[i] = sb;
        pC[i] = sc;
        pD[i] = sd;
    }
    if ((D_k & 1) != 0) {
        const float32x4_t vl = vdupq_n_f32(vec[D_k - 1]);
        float32x4_t al = vmulq_f32(s0[D_k - 1], vl);
        float32x4_t bl = vmulq_f32(s1[D_k - 1], vl);
        float32x4_t cl = vmulq_f32(s2[D_k - 1], vl);
        float32x4_t dl = vmulq_f32(s3[D_k - 1], vl);
        asm("" : "+w"(al), "+w"(bl), "+w"(cl), "+w"(dl));
        pA[pairs0] = al;
        pB[pairs0] = bl;
        pC[pairs0] = cl;
        pD[pairs0] = dl;
    }
    int active = pairs0 + static_cast<int>(D_k & 1);
    while (active > 1) {
        const int pairs = active / 2;
        for (int i = 0; i < pairs; ++i) {
            float32x4_t sa = vaddq_f32(pA[i * 2], pA[i * 2 + 1]);
            float32x4_t sb = vaddq_f32(pB[i * 2], pB[i * 2 + 1]);
            float32x4_t sc = vaddq_f32(pC[i * 2], pC[i * 2 + 1]);
            float32x4_t sd = vaddq_f32(pD[i * 2], pD[i * 2 + 1]);
            asm("" : "+w"(sa), "+w"(sb), "+w"(sc), "+w"(sd));
            pA[i] = sa;
            pB[i] = sb;
            pC[i] = sc;
            pD[i] = sd;
        }
        if ((active & 1) != 0) {
            pA[pairs] = pA[active - 1];
            pB[pairs] = pB[active - 1];
            pC[pairs] = pC[active - 1];
            pD[pairs] = pD[active - 1];
        }
        active = pairs + (active & 1);
    }
    if (active == 0) {
        out0 = out1 = out2 = out3 = vdupq_n_f32(0.0f);
    } else {
        out0 = pA[0];
        out1 = pB[0];
        out2 = pC[0];
        out3 = pD[0];
    }
}

static void gatedDeltaRuleNeonSingleStepRange_(
    LongType startHead, LongType stopHead,
    LongType H, LongType qkGroup, LongType D_k, LongType D_v, LongType effectiveLen,
    const float* qBuf, const float* kBuf, const float* vBuf,
    const float* betaBuf, const float* gateBuf,
    const float* dtBiasBuf, LongType dtBiasS0,
    const float* ssmABuf, LongType ssmAS0,
    const float* sInBuf, float* outBuf, float* stateOutBuf,
    LongType qS0, LongType qS2, LongType qS3,
    LongType kS0, LongType kS2, LongType kS3,
    LongType vS0, LongType vS2,
    LongType bS0, LongType bS2,
    LongType gS0, LongType gS2,
    LongType oS0, LongType oS2,
    LongType sS0, LongType sS1, LongType sS2,
    LongType siS0, LongType siS1, LongType siS2) {
    const bool updateState = effectiveLen > 0;
    const bool inPlaceSameLayout =
        (sInBuf == stateOutBuf) && (siS0 == sS0) && (siS1 == sS1) && (siS2 == sS2);

    alignas(16) float32x4_t sTile0[GDR_MAX_HEAD_DIM];
    alignas(16) float32x4_t sTile1[GDR_MAX_HEAD_DIM];
    alignas(16) float32x4_t sTile2[GDR_MAX_HEAD_DIM];
    alignas(16) float32x4_t sTile3[GDR_MAX_HEAD_DIM];
    alignas(16) float kLocal[GDR_MAX_HEAD_DIM];
    alignas(16) float qLocal[GDR_MAX_HEAD_DIM];
    alignas(16) float sCol[GDR_MAX_HEAD_DIM];

    for (LongType bh = startHead; bh < stopHead; ++bh) {
        const LongType b = bh / H;
        const LongType h = bh % H;
        const LongType qkHead = h / qkGroup;

        const float* inHead = sInBuf != nullptr ? (sInBuf + b * siS0 + h * siS1) : nullptr;
        float* outHead = stateOutBuf + b * sS0 + h * sS1;
        const float* vRow = vBuf + b * vS0 + h * vS2;
        float* outRow = outBuf + b * oS0 + h * oS2;

        const LongType qBase = b * qS0 + qkHead * qS2;
        if (qS3 == 1) {
            std::memcpy(qLocal, qBuf + qBase, static_cast<size_t>(D_k) * sizeof(float));
        } else {
            for (LongType dk = 0; dk < D_k; ++dk) qLocal[dk] = qBuf[qBase + dk * qS3];
        }

        float expGate = 1.0f;
        float betaValue = 0.0f;
        if (updateState) {
            expGate = reproducible::exp<float>(gatedDeltaLoadGateCpu<float, float>(
                gateBuf, b * gS0 + h * gS2, dtBiasBuf, dtBiasS0, ssmABuf, ssmAS0, h));
            betaValue = gatedDeltaLoadBetaCpu<float, float>(
                betaBuf, b * bS0 + h * bS2, ssmABuf != nullptr);
            const LongType kBase = b * kS0 + qkHead * kS2;
            if (kS3 == 1) {
                std::memcpy(kLocal, kBuf + kBase, static_cast<size_t>(D_k) * sizeof(float));
            } else {
                for (LongType dk = 0; dk < D_k; ++dk) kLocal[dk] = kBuf[kBase + dk * kS3];
            }
        }
        const float32x4_t vExp = vdupq_n_f32(expGate);
        const float32x4_t vBeta = vdupq_n_f32(betaValue);

        LongType dv0 = 0;
        for (; dv0 + 16 <= D_v; dv0 += 16) {
            if (inHead != nullptr) {
                for (LongType dk = 0; dk < D_k; ++dk) {
                    if (dk + 2 < D_k) {
                        __builtin_prefetch(inHead + (dk + 2) * siS2 + dv0, 0, 1);
                    }
                    const float* row = inHead + dk * siS2 + dv0;
                    sTile0[dk] = vld1q_f32(row);
                    sTile1[dk] = vld1q_f32(row + 4);
                    sTile2[dk] = vld1q_f32(row + 8);
                    sTile3[dk] = vld1q_f32(row + 12);
                }
            } else {
                const float32x4_t zero = vdupq_n_f32(0.0f);
                for (LongType dk = 0; dk < D_k; ++dk) {
                    sTile0[dk] = zero;
                    sTile1[dk] = zero;
                    sTile2[dk] = zero;
                    sTile3[dk] = zero;
                }
            }

            if (updateState) {
                float32x4_t p0, p1, p2, p3;
                gdrNeonPairwiseDot4(sTile0, sTile1, sTile2, sTile3, kLocal, D_k, p0, p1, p2, p3);
                float32x4_t dp0 = vmulq_f32(vExp, p0), dp1 = vmulq_f32(vExp, p1);
                float32x4_t dp2 = vmulq_f32(vExp, p2), dp3 = vmulq_f32(vExp, p3);
                asm("" : "+w"(dp0), "+w"(dp1), "+w"(dp2), "+w"(dp3));
                float32x4_t dl0 = vsubq_f32(vld1q_f32(vRow + dv0), dp0);
                float32x4_t dl1 = vsubq_f32(vld1q_f32(vRow + dv0 + 4), dp1);
                float32x4_t dl2 = vsubq_f32(vld1q_f32(vRow + dv0 + 8), dp2);
                float32x4_t dl3 = vsubq_f32(vld1q_f32(vRow + dv0 + 12), dp3);
                asm("" : "+w"(dl0), "+w"(dl1), "+w"(dl2), "+w"(dl3));
                float32x4_t bd0 = vmulq_f32(vBeta, dl0), bd1 = vmulq_f32(vBeta, dl1);
                float32x4_t bd2 = vmulq_f32(vBeta, dl2), bd3 = vmulq_f32(vBeta, dl3);
                asm("" : "+w"(bd0), "+w"(bd1), "+w"(bd2), "+w"(bd3));

                for (LongType dk = 0; dk < D_k; ++dk) {
                    const float32x4_t vk = vdupq_n_f32(kLocal[dk]);
                    float32x4_t ds0 = vmulq_f32(vExp, sTile0[dk]), us0 = vmulq_f32(bd0, vk);
                    float32x4_t ds1 = vmulq_f32(vExp, sTile1[dk]), us1 = vmulq_f32(bd1, vk);
                    float32x4_t ds2 = vmulq_f32(vExp, sTile2[dk]), us2 = vmulq_f32(bd2, vk);
                    float32x4_t ds3 = vmulq_f32(vExp, sTile3[dk]), us3 = vmulq_f32(bd3, vk);
                    asm("" : "+w"(ds0), "+w"(us0), "+w"(ds1), "+w"(us1),
                             "+w"(ds2), "+w"(us2), "+w"(ds3), "+w"(us3));
                    float32x4_t ns0 = vaddq_f32(ds0, us0);
                    float32x4_t ns1 = vaddq_f32(ds1, us1);
                    float32x4_t ns2 = vaddq_f32(ds2, us2);
                    float32x4_t ns3 = vaddq_f32(ds3, us3);
                    asm("" : "+w"(ns0), "+w"(ns1), "+w"(ns2), "+w"(ns3));
                    sTile0[dk] = ns0;
                    sTile1[dk] = ns1;
                    sTile2[dk] = ns2;
                    sTile3[dk] = ns3;
                    float* dst = outHead + dk * sS2 + dv0;
                    vst1q_f32(dst, ns0);
                    vst1q_f32(dst + 4, ns1);
                    vst1q_f32(dst + 8, ns2);
                    vst1q_f32(dst + 12, ns3);
                }
            } else if (!inPlaceSameLayout) {
                for (LongType dk = 0; dk < D_k; ++dk) {
                    float* dst = outHead + dk * sS2 + dv0;
                    vst1q_f32(dst, sTile0[dk]);
                    vst1q_f32(dst + 4, sTile1[dk]);
                    vst1q_f32(dst + 8, sTile2[dk]);
                    vst1q_f32(dst + 12, sTile3[dk]);
                }
            }

            float32x4_t o0, o1, o2, o3;
            gdrNeonPairwiseDot4(sTile0, sTile1, sTile2, sTile3, qLocal, D_k, o0, o1, o2, o3);
            vst1q_f32(outRow + dv0, o0);
            vst1q_f32(outRow + dv0 + 4, o1);
            vst1q_f32(outRow + dv0 + 8, o2);
            vst1q_f32(outRow + dv0 + 12, o3);
        }

        for (; dv0 + 4 <= D_v; dv0 += 4) {
            if (inHead != nullptr) {
                for (LongType dk = 0; dk < D_k; ++dk) {
                    sTile0[dk] = vld1q_f32(inHead + dk * siS2 + dv0);
                }
            } else {
                const float32x4_t zero = vdupq_n_f32(0.0f);
                for (LongType dk = 0; dk < D_k; ++dk) sTile0[dk] = zero;
            }
            if (updateState) {
                float32x4_t p0 = gdrNeonPairwiseDot1(sTile0, kLocal, D_k);
                float32x4_t dp0 = vmulq_f32(vExp, p0);
                asm("" : "+w"(dp0));
                float32x4_t dl0 = vsubq_f32(vld1q_f32(vRow + dv0), dp0);
                asm("" : "+w"(dl0));
                float32x4_t bd0 = vmulq_f32(vBeta, dl0);
                asm("" : "+w"(bd0));
                for (LongType dk = 0; dk < D_k; ++dk) {
                    const float32x4_t vk = vdupq_n_f32(kLocal[dk]);
                    float32x4_t ds0 = vmulq_f32(vExp, sTile0[dk]);
                    float32x4_t us0 = vmulq_f32(bd0, vk);
                    asm("" : "+w"(ds0), "+w"(us0));
                    float32x4_t ns0 = vaddq_f32(ds0, us0);
                    asm("" : "+w"(ns0));
                    sTile0[dk] = ns0;
                    vst1q_f32(outHead + dk * sS2 + dv0, ns0);
                }
            } else if (!inPlaceSameLayout) {
                for (LongType dk = 0; dk < D_k; ++dk) {
                    vst1q_f32(outHead + dk * sS2 + dv0, sTile0[dk]);
                }
            }
            vst1q_f32(outRow + dv0, gdrNeonPairwiseDot1(sTile0, qLocal, D_k));
        }

        for (; dv0 < D_v; ++dv0) {
            if (inHead != nullptr) {
                for (LongType dk = 0; dk < D_k; ++dk) sCol[dk] = inHead[dk * siS2 + dv0];
            } else {
                std::memset(sCol, 0, static_cast<size_t>(D_k) * sizeof(float));
            }
            if (updateState) {
                const float pred = gatedDeltaReproducibleDot<float>(sCol, kLocal, static_cast<int>(D_k));
                const float bd = gdrMul<float>(betaValue, gdrSub<float>(vRow[dv0], gdrMul<float>(expGate, pred)));
                for (LongType dk = 0; dk < D_k; ++dk) {
                    sCol[dk] = gdrAdd<float>(gdrMul<float>(expGate, sCol[dk]), gdrMul<float>(bd, kLocal[dk]));
                    outHead[dk * sS2 + dv0] = sCol[dk];
                }
            } else if (!inPlaceSameLayout) {
                for (LongType dk = 0; dk < D_k; ++dk) {
                    outHead[dk * sS2 + dv0] = sCol[dk];
                }
            }
            outRow[dv0] = gatedDeltaReproducibleDot<float>(sCol, qLocal, static_cast<int>(D_k));
        }
    }
}

static void gatedDeltaRuleNeonSingleStep_(
    LongType B, LongType H, LongType qkGroup, LongType D_k, LongType D_v, LongType effectiveLen,
    const float* qBuf, const float* kBuf, const float* vBuf,
    const float* betaBuf, const float* gateBuf,
    const float* dtBiasBuf, LongType dtBiasS0,
    const float* ssmABuf, LongType ssmAS0,
    const float* sInBuf, float* outBuf, float* stateOutBuf,
    LongType qS0, LongType qS2, LongType qS3,
    LongType kS0, LongType kS2, LongType kS3,
    LongType vS0, LongType vS2,
    LongType bS0, LongType bS2,
    LongType gS0, LongType gS2,
    LongType oS0, LongType oS2,
    LongType sS0, LongType sS1, LongType sS2,
    LongType siS0, LongType siS1, LongType siS2) {
    const LongType totalHeads = B * H;
    const LongType maxThreads = static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads());
    if (totalHeads >= 2 && maxThreads >= 2) {
        struct GdrNeonSpinCtx {
            LongType H, qkGroup, D_k, D_v, effectiveLen;
            const float* qBuf;
            const float* kBuf;
            const float* vBuf;
            const float* betaBuf;
            const float* gateBuf;
            const float* dtBiasBuf;
            LongType dtBiasS0;
            const float* ssmABuf;
            LongType ssmAS0;
            const float* sInBuf;
            float* outBuf;
            float* stateOutBuf;
            LongType qS0, qS2, qS3, kS0, kS2, kS3, vS0, vS2;
            LongType bS0, bS2, gS0, gS2, oS0, oS2;
            LongType sS0, sS1, sS2, siS0, siS1, siS2;
            LongType totalHeads;
            int numTasks;
        };
        const int numTasks = static_cast<int>(std::min<LongType>(std::min<LongType>(8, maxThreads), totalHeads));
        GdrNeonSpinCtx ctx{H, qkGroup, D_k, D_v, effectiveLen,
                           qBuf, kBuf, vBuf, betaBuf, gateBuf,
                           dtBiasBuf, dtBiasS0, ssmABuf, ssmAS0,
                           sInBuf, outBuf, stateOutBuf,
                           qS0, qS2, qS3, kS0, kS2, kS3, vS0, vS2,
                           bS0, bS2, gS0, gS2, oS0, oS2,
                           sS0, sS1, sS2, siS0, siS1, siS2,
                           totalHeads, numTasks};
        auto spinFn = +[](int taskId, void* raw) {
            const auto* c = static_cast<const GdrNeonSpinCtx*>(raw);
            const LongType base = c->totalHeads / c->numTasks;
            const LongType rem = c->totalHeads % c->numTasks;
            const LongType h0 = taskId * base + (taskId < rem ? taskId : rem);
            const LongType h1 = h0 + base + (taskId < rem ? 1 : 0);
            if (h0 < h1) {
                gatedDeltaRuleNeonSingleStepRange_(
                    h0, h1, c->H, c->qkGroup, c->D_k, c->D_v, c->effectiveLen,
                    c->qBuf, c->kBuf, c->vBuf, c->betaBuf, c->gateBuf,
                    c->dtBiasBuf, c->dtBiasS0, c->ssmABuf, c->ssmAS0,
                    c->sInBuf, c->outBuf, c->stateOutBuf,
                    c->qS0, c->qS2, c->qS3, c->kS0, c->kS2, c->kS3,
                    c->vS0, c->vS2, c->bS0, c->bS2, c->gS0, c->gS2,
                    c->oS0, c->oS2, c->sS0, c->sS1, c->sS2,
                    c->siS0, c->siS1, c->siS2);
            }
        };
        if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) {
            return;
        }
    }
    auto func = PRAGMA_THREADS_FOR {
        gatedDeltaRuleNeonSingleStepRange_(
            start, stop, H, qkGroup, D_k, D_v, effectiveLen,
            qBuf, kBuf, vBuf, betaBuf, gateBuf,
            dtBiasBuf, dtBiasS0, ssmABuf, ssmAS0,
            sInBuf, outBuf, stateOutBuf,
            qS0, qS2, qS3, kS0, kS2, kS3, vS0, vS2,
            bS0, bS2, gS0, gS2, oS0, oS2,
            sS0, sS1, sS2, siS0, siS1, siS2);
    };
    const LongType targetThreads = std::max<LongType>(1, std::min<LongType>(std::min<LongType>(8, maxThreads), totalHeads));
    samediff::Threads::parallel_tad(func, 0, totalHeads, 1, targetThreads);
}
#endif

template <typename T>
static void gatedDeltaRule_(LaunchContext* context, NDArray* Q, NDArray* K, NDArray* V,
                             NDArray* beta, NDArray* gate, NDArray* stateIn,
                             NDArray* actualLen, NDArray* output, NDArray* stateOut,
                             NDArray* prefixOut, NDArray* dtBias, NDArray* ssmA) {
    using AccT = typename simdOps::AggregateType<T>::type;

    const auto B = Q->sizeAt(0);
    const auto L = Q->sizeAt(1);
    const auto H = V->sizeAt(2);
    // Q/K may carry fewer heads, each shared by qkGroup consecutive value heads.
    const LongType qkGroup = H / Q->sizeAt(2);
    const auto D_k = Q->sizeAt(3);
    const auto D_v = V->sizeAt(3);
    LongType effectiveLen = L;
    if (actualLen != nullptr) {
        effectiveLen = actualLen->e<LongType>(0);
        if (effectiveLen < 0) effectiveLen = 0;
        if (effectiveLen > L) effectiveLen = L;
    }
    T* prefixBuf = prefixOut != nullptr ? prefixOut->bufferAsT<T>() : nullptr;
    const LongType prefixW = prefixOut != nullptr ? prefixOut->sizeAt(0) : 0;

    const T* qBuf = Q->bufferAsT<T>();
    const T* kBuf = K->bufferAsT<T>();
    const T* vBuf = V->bufferAsT<T>();
    const T* betaBuf = beta->bufferAsT<T>();
    const T* gateBuf = gate->bufferAsT<T>();
    const T* dtBiasBuf = dtBias != nullptr ? dtBias->bufferAsT<T>() : nullptr;
    const LongType dtBiasS0 = dtBias != nullptr ? dtBias->strideAt(0) : 0;
    const T* ssmABuf = ssmA != nullptr ? ssmA->bufferAsT<T>() : nullptr;
    const LongType ssmAS0 = ssmA != nullptr ? ssmA->strideAt(0) : 0;
    T* outBuf = output->bufferAsT<T>();
    T* stateOutBuf = stateOut->bufferAsT<T>();

    const auto qS0 = Q->strideAt(0), qS1 = Q->strideAt(1), qS2 = Q->strideAt(2), qS3 = Q->strideAt(3);
    const auto kS0 = K->strideAt(0), kS1 = K->strideAt(1), kS2 = K->strideAt(2), kS3 = K->strideAt(3);
    const auto vS0 = V->strideAt(0), vS1 = V->strideAt(1), vS2 = V->strideAt(2), vS3 = V->strideAt(3);
    const auto bS0 = beta->strideAt(0), bS1 = beta->strideAt(1), bS2 = beta->strideAt(2);
    const auto gS0 = gate->strideAt(0), gS1 = gate->strideAt(1), gS2 = gate->strideAt(2);
    const auto oS0 = output->strideAt(0), oS1 = output->strideAt(1), oS2 = output->strideAt(2), oS3 = output->strideAt(3);
    const auto sS0 = stateOut->strideAt(0), sS1 = stateOut->strideAt(1), sS2 = stateOut->strideAt(2), sS3 = stateOut->strideAt(3);

    const T* sInBuf = stateIn != nullptr ? stateIn->bufferAsT<T>() : nullptr;
    const LongType siS0 = stateIn != nullptr ? stateIn->strideAt(0) : 0;
    const LongType siS1 = stateIn != nullptr ? stateIn->strideAt(1) : 0;
    const LongType siS2 = stateIn != nullptr ? stateIn->strideAt(2) : 0;
    const LongType siS3 = stateIn != nullptr ? stateIn->strideAt(3) : 0;

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
    if constexpr (std::is_same<T, float>::value) {
        static const bool hasAvx2 = __builtin_cpu_supports("avx2");
        const bool prefixOk =
            effectiveLen <= 1 || prefixBuf == nullptr || prefixOut->strideAt(4) == 1;
        if (hasAvx2 && L >= 1 && D_k <= GDR_MAX_HEAD_DIM &&
            vS3 == 1 && oS3 == 1 && sS3 == 1 && (sInBuf == nullptr || siS3 == 1) && prefixOk) {
            const LongType pS0 = prefixBuf != nullptr ? prefixOut->strideAt(0) : 0;
            const LongType pS1 = prefixBuf != nullptr ? prefixOut->strideAt(1) : 0;
            const LongType pS2 = prefixBuf != nullptr ? prefixOut->strideAt(2) : 0;
            const LongType pS3 = prefixBuf != nullptr ? prefixOut->strideAt(3) : 0;
            gatedDeltaRuleAvx2Tiled_(B, L, H, qkGroup, D_k, D_v, effectiveLen,
                                     qBuf, kBuf, vBuf, betaBuf, gateBuf,
                                     dtBiasBuf, dtBiasS0, ssmABuf, ssmAS0,
                                     sInBuf, outBuf, stateOutBuf,
                                     prefixBuf, prefixW,
                                     qS0, qS1, qS2, qS3, kS0, kS1, kS2, kS3,
                                     vS0, vS1, vS2, bS0, bS1, bS2, gS0, gS1, gS2,
                                     oS0, oS1, oS2, sS0, sS1, sS2, siS0, siS1, siS2,
                                     pS0, pS1, pS2, pS3);
            return;
        }
    }
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__aarch64__)
    if constexpr (std::is_same<T, float>::value) {
        if (L == 1 && prefixBuf == nullptr && D_k <= GDR_MAX_HEAD_DIM &&
            vS3 == 1 && oS3 == 1 && sS3 == 1 && (sInBuf == nullptr || siS3 == 1)) {
            gatedDeltaRuleNeonSingleStep_(B, H, qkGroup, D_k, D_v, effectiveLen,
                                          qBuf, kBuf, vBuf, betaBuf, gateBuf,
                                          dtBiasBuf, dtBiasS0, ssmABuf, ssmAS0,
                                          sInBuf, outBuf, stateOutBuf,
                                          qS0, qS2, qS3, kS0, kS2, kS3,
                                          vS0, vS2, bS0, bS2, gS0, gS2,
                                          oS0, oS2, sS0, sS1, sS2,
                                          siS0, siS1, siS2);
            return;
        }
    }
#endif

    // Working state in TRANSPOSED layout: [B, H, D_v, D_k] instead of [B, H, D_k, D_v].
    // This makes the inner dk loops access contiguous memory (stride 1 instead of D_v),
    // enabling vectorization and eliminating cache thrashing.
    // AggregateType promotes HALF/BFLOAT16 to FLOAT and preserves wider input types.
    // Thread-local storage is reused across layers/tokens without fixing its dtype.
    const LongType stateSize = B * H * D_v * D_k;
    static thread_local std::vector<AccT> tlStateBuf;
    if (static_cast<LongType>(tlStateBuf.size()) < stateSize) {
        tlStateBuf.resize(stateSize);
    }
    AccT* stateBuf = tlStateBuf.data();

    // Each (b, h) head is completely independent across all timesteps t = 0..L-1.
    // Fuse stateIn transpose, all L recurrent steps, and stateOut writeback into ONE
    // parallel_tad over B*H so every head stays L2-cache-resident with zero single-threaded
    // transposes and zero cross-timestep thread barriers.

    auto func = PRAGMA_THREADS_FOR {
        for (auto bh = start; bh < stop; ++bh) {
            const LongType b = bh / H;
            const LongType h = bh % H;
            AccT* sBase = stateBuf + bh * D_v * D_k;

            // Initialize head slice from stateIn — transpose [D_k, D_v] -> [D_v, D_k]
            if (sInBuf != nullptr) {
                const LongType inHeadBase = b * siS0 + h * siS1;
                for (LongType dk = 0; dk < D_k; ++dk) {
                    const LongType inRowBase = inHeadBase + dk * siS2;
                    for (LongType dv = 0; dv < D_v; ++dv) {
                        sBase[dv * D_k + dk] = static_cast<AccT>(sInBuf[inRowBase + dv * siS3]);
                    }
                }
            } else {
                std::memset(sBase, 0, static_cast<size_t>(D_v * D_k) * sizeof(AccT));
            }

            // Sequential over timesteps inside each parallel head
            for (LongType t = 0; t < L; ++t) {
                const bool updateState = t < effectiveLen;

                if (updateState) {
                    const AccT expGate = reproducible::exp<AccT>(gatedDeltaLoadGateCpu<T, AccT>(
                        gateBuf, b * gS0 + t * gS1 + h * gS2, dtBiasBuf, dtBiasS0, ssmABuf, ssmAS0, h));
                    const AccT betaValue = gatedDeltaLoadBetaCpu<T, AccT>(
                        betaBuf, b * bS0 + t * bS1 + h * bS2, ssmABuf != nullptr);

                    // Pre-load k vector in the promoted aggregate type.
                    // D_k is typically 64-128; GDR_MAX_HEAD_DIM covers all known models.
                    AccT kLocal[GDR_MAX_HEAD_DIM];
                    const LongType kBase = b * kS0 + t * kS1 + (h / qkGroup) * kS2;
                    for (LongType dk = 0; dk < D_k; ++dk)
                        kLocal[dk] = static_cast<AccT>(kBuf[kBase + dk * kS3]);

                    for (LongType dv = 0; dv < D_v; ++dv) {
                        AccT* sRow = sBase + dv * D_k;
                        const AccT prediction = gatedDeltaReproducibleDot<AccT>(
                            sRow, kLocal, static_cast<int>(D_k));
                        const AccT vValue = static_cast<AccT>(
                            vBuf[b * vS0 + t * vS1 + h * vS2 + dv * vS3]);
                        const AccT decayedPrediction = gdrMul<AccT>(
                            expGate, prediction);
                        const AccT delta = gdrSub<AccT>(
                            vValue, decayedPrediction);
                        const AccT betaDelta = gdrMul<AccT>(
                            betaValue, delta);
#if defined(__SSE2__)
                        if constexpr (std::is_same<AccT, float>::value) {
                            const __m128 vExp = _mm_set1_ps(expGate);
                            const __m128 vBd = _mm_set1_ps(betaDelta);
                            LongType dk = 0;
                            for (; dk + 4 <= D_k; dk += 4) {
                                __m128 dS = _mm_mul_ps(vExp, _mm_loadu_ps(sRow + dk));
                                __m128 uS = _mm_mul_ps(vBd, _mm_loadu_ps(kLocal + dk));
                                asm("" : "+x"(dS), "+x"(uS));
                                __m128 nextS = _mm_add_ps(dS, uS);
                                asm("" : "+x"(nextS));
                                _mm_storeu_ps(sRow + dk, nextS);
                            }
                            for (; dk < D_k; ++dk) {
                                sRow[dk] = gdrAdd<float>(gdrMul<float>(expGate, sRow[dk]),
                                                         gdrMul<float>(betaDelta, kLocal[dk]));
                            }
                        } else
#elif defined(__aarch64__)
                        if constexpr (std::is_same<AccT, float>::value) {
                            const float32x4_t vExp = vdupq_n_f32(expGate);
                            const float32x4_t vBd = vdupq_n_f32(betaDelta);
                            LongType dk = 0;
                            for (; dk + 4 <= D_k; dk += 4) {
                                float32x4_t dS = vmulq_f32(vExp, vld1q_f32(sRow + dk));
                                float32x4_t uS = vmulq_f32(vBd, vld1q_f32(kLocal + dk));
                                asm("" : "+w"(dS), "+w"(uS));
                                float32x4_t nextS = vaddq_f32(dS, uS);
                                asm("" : "+w"(nextS));
                                vst1q_f32(sRow + dk, nextS);
                            }
                            for (; dk < D_k; ++dk) {
                                sRow[dk] = gdrAdd<float>(gdrMul<float>(expGate, sRow[dk]),
                                                         gdrMul<float>(betaDelta, kLocal[dk]));
                            }
                        } else
#endif
                        for (LongType dk = 0; dk < D_k; ++dk) {
                            const AccT decayedState = gdrMul<AccT>(
                                expGate, sRow[dk]);
                            const AccT stateUpdate = gdrMul<AccT>(
                                betaDelta, kLocal[dk]);
                            sRow[dk] = gdrAdd<AccT>(decayedState, stateUpdate);
                        }
                    }
                }

                AccT qLocal[GDR_MAX_HEAD_DIM];
                const LongType qBase = b * qS0 + t * qS1 + (h / qkGroup) * qS2;
                for (LongType dk = 0; dk < D_k; ++dk)
                    qLocal[dk] = static_cast<AccT>(qBuf[qBase + dk * qS3]);

                // Checkpoint the unrounded working state AFTER consuming input t. The
                // state after the last consumed input is stateOut, so its slot is
                // not written (a commit of every consumed row never selects it).
                if (prefixBuf != nullptr && t < prefixW && t + 1 < effectiveLen) {
                    // sBase is transposed [D_v, D_k]; prefixOut is [W, B, H, D_k, D_v].
                    T* pBase = prefixBuf + ((t * B + b) * H + h) * D_k * D_v;
                    for (LongType dk = 0; dk < D_k; ++dk)
                        for (LongType dv = 0; dv < D_v; ++dv)
                            pBase[dk * D_v + dv] = static_cast<T>(sBase[dv * D_k + dk]);
                }

                for (LongType dv = 0; dv < D_v; ++dv) {
                    AccT* sRow = sBase + dv * D_k;
                    const AccT outputValue = gatedDeltaReproducibleDot<AccT>(
                        sRow, qLocal, static_cast<int>(D_k));
                    outBuf[b * oS0 + t * oS1 + h * oS2 + dv * oS3] =
                        static_cast<T>(outputValue);
                }
            }

            // Write back head slice: transpose [D_v, D_k] -> [D_k, D_v] into stateOut
            const LongType outHeadBase = b * sS0 + h * sS1;
            for (LongType dv = 0; dv < D_v; ++dv) {
                const AccT* sRow = sBase + dv * D_k;
                for (LongType dk = 0; dk < D_k; ++dk) {
                    stateOutBuf[outHeadBase + dk * sS2 + dv * sS3] = static_cast<T>(sRow[dk]);
                }
            }
        }
    };
    samediff::Threads::parallel_tad(func, 0, B * H);
}

// ============================================================================
// Chunked WY-representation prefill (CPU version)
// Matches the CUDA chunked kernel math exactly.
// Parallelizes over (b, h); processes chunks sequentially within each worker.
// Chunk size C=64 to match CUDA path and enable exact parity tests.
// ============================================================================

static constexpr int GDN_CHUNK_CPU = 64;

template <typename T>
static void gatedDeltaRuleChunked_(LaunchContext* context, NDArray* Q, NDArray* K, NDArray* V,
                                    NDArray* beta, NDArray* gate, NDArray* stateIn,
                                    NDArray* output, NDArray* stateOut,
                                    NDArray* dtBias, NDArray* ssmA) {
    using AccT = typename simdOps::AggregateType<T>::type;

    const auto B   = Q->sizeAt(0);
    const auto L   = Q->sizeAt(1);
    const auto H   = V->sizeAt(2);
    // Q/K may carry fewer heads, each shared by qkGroup consecutive value heads.
    const LongType qkGroup = H / Q->sizeAt(2);
    const auto D_k = Q->sizeAt(3);
    const auto D_v = V->sizeAt(3);

    const T* qBuf    = Q->bufferAsT<T>();
    const T* kBuf    = K->bufferAsT<T>();
    const T* vBuf    = V->bufferAsT<T>();
    const T* betaBuf = beta->bufferAsT<T>();
    const T* gateBuf = gate->bufferAsT<T>();
    const T* dtBiasBuf = dtBias != nullptr ? dtBias->bufferAsT<T>() : nullptr;
    const LongType dtBiasS0 = dtBias != nullptr ? dtBias->strideAt(0) : 0;
    const T* ssmABuf = ssmA != nullptr ? ssmA->bufferAsT<T>() : nullptr;
    const LongType ssmAS0 = ssmA != nullptr ? ssmA->strideAt(0) : 0;
    T*       outBuf  = output->bufferAsT<T>();
    T*       soBuf   = stateOut->bufferAsT<T>();

    const auto qS0 = Q->strideAt(0), qS1 = Q->strideAt(1), qS2 = Q->strideAt(2), qS3 = Q->strideAt(3);
    const auto kS0 = K->strideAt(0), kS1 = K->strideAt(1), kS2 = K->strideAt(2), kS3 = K->strideAt(3);
    const auto vS0 = V->strideAt(0), vS1 = V->strideAt(1), vS2 = V->strideAt(2), vS3 = V->strideAt(3);
    const auto bS0 = beta->strideAt(0), bS1 = beta->strideAt(1), bS2 = beta->strideAt(2);
    const auto gS0 = gate->strideAt(0), gS1 = gate->strideAt(1), gS2 = gate->strideAt(2);
    const auto oS0 = output->strideAt(0), oS1 = output->strideAt(1), oS2 = output->strideAt(2), oS3 = output->strideAt(3);
    const auto ssS0 = stateOut->strideAt(0), ssS1 = stateOut->strideAt(1), ssS2 = stateOut->strideAt(2), ssS3 = stateOut->strideAt(3);

    const LongType C   = GDN_CHUNK_CPU;
    const LongType nC  = (L + C - 1) / C;

    // State uses the framework aggregate type and a transposed [B, H, D_v, D_k] layout.
    const LongType stateSize = B * H * D_v * D_k;
    static thread_local std::vector<AccT> tlStateBuf;
    if ((LongType)tlStateBuf.size() < stateSize)
        tlStateBuf.resize(stateSize);
    AccT* stateBuf = tlStateBuf.data();

    // Initialize state from stateIn (transpose [B,H,Dk,Dv] -> [B,H,Dv,Dk])
    if (stateIn != nullptr) {
        const T* siBuf = stateIn->bufferAsT<T>();
        const auto siS0 = stateIn->strideAt(0), siS1 = stateIn->strideAt(1);
        const auto siS2 = stateIn->strideAt(2), siS3 = stateIn->strideAt(3);
        for (LongType b = 0; b < B; ++b)
            for (LongType h = 0; h < H; ++h)
                for (LongType dk = 0; dk < D_k; ++dk)
                    for (LongType dv = 0; dv < D_v; ++dv)
                        stateBuf[((b * H + h) * D_v + dv) * D_k + dk] =
                            static_cast<AccT>(siBuf[b * siS0 + h * siS1 + dk * siS2 + dv * siS3]);
    } else {
        std::memset(stateBuf, 0, stateSize * sizeof(AccT));
    }

    // Per-bh scratch buffers — allocated once per parallel_tad worker, reused across chunks.
    // Each parallel thread gets its own scratch by allocating inside the lambda.
    // Sizes: A,M=[C*C], Kt,Qeff=[C*Dk], U0,MU0,U=[C*Dv], lcg,bet,eg,bg=[C]
    const LongType s_cc = C * C;
    const LongType s_dk = C * D_k;
    const LongType s_dv = C * D_v;

    auto func = PRAGMA_THREADS_FOR {
        // Per-worker heap scratch (allocated once per thread, reused across bh iterations
        // that this thread processes and across chunks within each bh).
        std::vector<AccT> wA(s_cc), wM(s_cc);
        std::vector<AccT> wKt(s_dk), wQeff(s_dk);
        std::vector<AccT> wU0(s_dv), wMU0(s_dv), wU(s_dv);
        std::vector<AccT> wLcg(C), wBet(C), wEg(C), wBg(C);

        AccT* A    = wA.data();
        AccT* M    = wM.data();
        AccT* Kt   = wKt.data();
        AccT* Qeff = wQeff.data();
        AccT* U0   = wU0.data();
        AccT* MU0  = wMU0.data();
        AccT* U    = wU.data();
        AccT* lcg  = wLcg.data();
        AccT* bet  = wBet.data();
        AccT* eg   = wEg.data();
        AccT* bg   = wBg.data();

        for (auto bh = start; bh < stop; ++bh) {
            const LongType b = bh / H;
            const LongType h = bh % H;
            AccT* sBase = stateBuf + bh * D_v * D_k;  // [D_v, D_k] transposed state

            for (LongType c = 0; c < nC; ++c) {
                const LongType t0 = c * C;
                const LongType tt = std::min(C, L - t0);  // valid tokens in this chunk

                // ---- Compute lcg, bet, eg, bg ----
                {
                    AccT acc = static_cast<AccT>(0);
                    for (LongType i = 0; i < C; ++i) {
                        AccT gi = (i < tt)
                            ? gatedDeltaLoadGateCpu<T, AccT>(
                                  gateBuf, b * gS0 + (t0 + i) * gS1 + h * gS2,
                                  dtBiasBuf, dtBiasS0, ssmABuf, ssmAS0, h)
                            : static_cast<AccT>(0);
                        acc = reproducible::add<AccT>(acc, gi);
                        lcg[i] = acc;
                        bet[i] = (i < tt)
                            ? gatedDeltaLoadBetaCpu<T, AccT>(
                                  betaBuf, b * bS0 + (t0 + i) * bS1 + h * bS2, ssmABuf != nullptr)
                            : static_cast<AccT>(0);
                        eg[i]  = reproducible::exp<AccT>(lcg[i]);
                        bg[i]  = reproducible::multiply<AccT>(bet[i], eg[i]);
                    }
                }

                // ---- Compute A[i,j] = k[i].k[j] (raw dot, accumulate) then scale ----
                // Also compute M[i,j] = q[i].k[j] (lower inclusive)
                for (LongType i = 0; i < C; ++i) {
                    for (LongType j = 0; j < C; ++j) {
                        A[i * C + j] = static_cast<AccT>(0);
                        M[i * C + j] = static_cast<AccT>(0);
                    }
                }
                for (LongType i = 0; i < tt; ++i) {
                    const LongType kBase_i = b * kS0 + (t0 + i) * kS1 + (h / qkGroup) * kS2;
                    const LongType qBase_i = b * qS0 + (t0 + i) * qS1 + (h / qkGroup) * qS2;
                    for (LongType j = 0; j <= i; ++j) {
                        const LongType kBase_j = b * kS0 + (t0 + j) * kS1 + (h / qkGroup) * kS2;
                        AccT dotKK = static_cast<AccT>(0);
                        AccT dotQK = static_cast<AccT>(0);
                        // Match CUDA's staged 32-value tile topology exactly:
                        // left-fold within each tile, then merge tile totals.
                        for (LongType tile = 0; tile < D_k; tile += 32) {
                            const LongType tileEnd = std::min(tile + 32, D_k);
                            AccT tileKK = static_cast<AccT>(0);
                            AccT tileQK = static_cast<AccT>(0);
                            for (LongType dk = tile; dk < tileEnd; ++dk) {
                                const AccT ki = static_cast<AccT>(kBuf[kBase_i + dk * kS3]);
                                const AccT kj = static_cast<AccT>(kBuf[kBase_j + dk * kS3]);
                                const AccT qi = static_cast<AccT>(qBuf[qBase_i + dk * qS3]);
                                tileKK = reproducible::add<AccT>(
                                    tileKK, reproducible::multiply<AccT>(ki, kj));
                                tileQK = reproducible::add<AccT>(
                                    tileQK, reproducible::multiply<AccT>(qi, kj));
                            }
                            dotKK = reproducible::add<AccT>(dotKK, tileKK);
                            dotQK = reproducible::add<AccT>(dotQK, tileQK);
                        }
                        const AccT decay = reproducible::exp<AccT>(
                            reproducible::subtract<AccT>(lcg[i], lcg[j]));
                        // A[i,j] (strict lower): scale by beta[i] * exp(lcg[i]-lcg[j])
                        if (j < i)
                            A[i * C + j] = reproducible::multiply<AccT>(
                                bet[i], reproducible::multiply<AccT>(
                                    decay, dotKK));
                        // M[i,j] (lower inclusive): scale by exp(lcg[i]-lcg[j])
                        M[i * C + j] = reproducible::multiply<AccT>(decay, dotQK);
                    }
                }

                // ---- X = (I + A)^{-1} via forward substitution ----
                // Overwrites A with X in-place.
                // Row i: X[i,j] = delta_{ij} - sum_{k<i} A[i,k]*X[k,j]
                for (LongType i = 0; i < C; ++i) {
                    for (LongType j = 0; j < C; ++j) {
                        AccT x = (i == j) ? static_cast<AccT>(1) : static_cast<AccT>(0);
                        for (LongType kk = 0; kk < i; ++kk) {
                            x = reproducible::subtract<AccT>(
                                x, reproducible::multiply<AccT>(
                                    A[i * C + kk], A[kk * C + j]));
                        }
                        A[i * C + j] = x;  // now A[i,:] = X[i,:]
                    }
                }
                // A is now X.

                // ---- Kt[i,dk] = sum_j X[i,j] * bg[j] * k[j,dk] ----
                // ---- U0[i,dv] = sum_j X[i,j] * bet[j] * v[j,dv] ----
                for (LongType i = 0; i < C; ++i) {
                    for (LongType dk = 0; dk < D_k; ++dk)
                        Kt[i * D_k + dk] = static_cast<AccT>(0);
                    for (LongType dv = 0; dv < D_v; ++dv)
                        U0[i * D_v + dv] = static_cast<AccT>(0);
                    for (LongType j = 0; j < tt; ++j) {
                        const AccT x_ij  = A[i * C + j];
                        const AccT bg_j  = bg[j];
                        const AccT bet_j = bet[j];
                        const LongType kBase_j = b * kS0 + (t0 + j) * kS1 + (h / qkGroup) * kS2;
                        const LongType vBase_j = b * vS0 + (t0 + j) * vS1 + h * vS2;
                        for (LongType dk = 0; dk < D_k; ++dk) {
                            Kt[i * D_k + dk] = reproducible::add<AccT>(
                                Kt[i * D_k + dk], reproducible::multiply<AccT>(
                                    x_ij, reproducible::multiply<AccT>(
                                        bg_j, static_cast<AccT>(kBuf[kBase_j + dk * kS3]))));
                        }
                        for (LongType dv = 0; dv < D_v; ++dv) {
                            U0[i * D_v + dv] = reproducible::add<AccT>(
                                U0[i * D_v + dv], reproducible::multiply<AccT>(
                                    x_ij, reproducible::multiply<AccT>(
                                        bet_j, static_cast<AccT>(vBuf[vBase_j + dv * vS3]))));
                        }
                    }
                }

                // ---- MU0[i,dv] = sum_j M[i,j] * U0[j,dv] ----
                // ---- Qeff[i,dk] = eg[i]*q[i,dk] - sum_j M[i,j]*Kt[j,dk] ----
                for (LongType i = 0; i < C; ++i) {
                    for (LongType dv = 0; dv < D_v; ++dv)
                        MU0[i * D_v + dv] = static_cast<AccT>(0);
                    for (LongType dk = 0; dk < D_k; ++dk)
                        Qeff[i * D_k + dk] = static_cast<AccT>(0);
                    for (LongType j = 0; j <= i && j < C; ++j) {
                        const AccT m_ij = M[i * C + j];
                        for (LongType dv = 0; dv < D_v; ++dv) {
                            MU0[i * D_v + dv] = reproducible::add<AccT>(
                                MU0[i * D_v + dv], reproducible::multiply<AccT>(
                                    m_ij, U0[j * D_v + dv]));
                        }
                        for (LongType dk = 0; dk < D_k; ++dk) {
                            Qeff[i * D_k + dk] = reproducible::subtract<AccT>(
                                Qeff[i * D_k + dk], reproducible::multiply<AccT>(
                                    m_ij, Kt[j * D_k + dk]));
                        }
                    }
                    if (i < tt) {
                        const LongType qBase_i = b * qS0 + (t0 + i) * qS1 + (h / qkGroup) * qS2;
                        for (LongType dk = 0; dk < D_k; ++dk) {
                            Qeff[i * D_k + dk] = reproducible::add<AccT>(
                                Qeff[i * D_k + dk], reproducible::multiply<AccT>(
                                    eg[i], static_cast<AccT>(qBuf[qBase_i + dk * qS3])));
                        }
                    }
                }

                // ---- Inter-chunk state update: sequential over i within chunk ----
                // U[i,dv]  = U0[i,dv] - dot(Kt[i,:], S[dv,:])
                // y[i,dv]  = MU0[i,dv] + dot(Qeff[i,:], S[dv,:])
                // S[dv,dk] = exp(lcg_last)*S[dv,dk] + sum_i r[i]*U[i,dv]*k[i,dk]
                const AccT lcg_last = lcg[C - 1];
                const AccT gl = reproducible::exp<AccT>(lcg_last);

                // Compute U[i,dv] and write y[i,dv] before state update
                for (LongType i = 0; i < tt; ++i) {
                    for (LongType dv = 0; dv < D_v; ++dv) {
                        AccT* sRow = sBase + dv * D_k;
                        AccT accU = static_cast<AccT>(0);
                        AccT accY = static_cast<AccT>(0);
                        for (LongType dk = 0; dk < D_k; ++dk) {
                            accU = reproducible::add<AccT>(
                                accU, reproducible::multiply<AccT>(
                                    Kt[i * D_k + dk], sRow[dk]));
                            accY = reproducible::add<AccT>(
                                accY, reproducible::multiply<AccT>(
                                    Qeff[i * D_k + dk], sRow[dk]));
                        }
                        U[i * D_v + dv] = reproducible::subtract<AccT>(
                            U0[i * D_v + dv], accU);
                        outBuf[b * oS0 + (t0 + i) * oS1 + h * oS2 + dv * oS3] =
                            static_cast<T>(reproducible::add<AccT>(
                                MU0[i * D_v + dv], accY));
                    }
                }

                // State update: S[dv,dk] = gl*S[dv,dk] + sum_i r[i]*U[i,dv]*k[i,dk]
                for (LongType dv = 0; dv < D_v; ++dv) {
                    AccT* sRow = sBase + dv * D_k;
                    for (LongType dk = 0; dk < D_k; ++dk) {
                        sRow[dk] = reproducible::multiply<AccT>(sRow[dk], gl);
                    }
                    for (LongType i = 0; i < tt; ++i) {
                        const AccT r_i = reproducible::exp<AccT>(
                            reproducible::subtract<AccT>(lcg_last, lcg[i]));
                        const AccT u_iv = U[i * D_v + dv];
                        const LongType kBase_i = b * kS0 + (t0 + i) * kS1 + (h / qkGroup) * kS2;
                        for (LongType dk = 0; dk < D_k; ++dk) {
                            sRow[dk] = reproducible::add<AccT>(
                                sRow[dk], reproducible::multiply<AccT>(
                                    r_i, reproducible::multiply<AccT>(
                                        u_iv, static_cast<AccT>(kBuf[kBase_i + dk * kS3]))));
                        }
                    }
                }
            }  // chunk loop

            // Write back state: transpose [B,H,Dv,Dk] -> [B,H,Dk,Dv]
            for (LongType dv = 0; dv < D_v; ++dv)
                for (LongType dk = 0; dk < D_k; ++dk)
                    soBuf[b * ssS0 + h * ssS1 + dk * ssS2 + dv * ssS3] =
                        static_cast<T>(sBase[dv * D_k + dk]);
        }  // bh loop
    };
    samediff::Threads::parallel_tad(func, 0, B * H);
}

template <typename T>
static void normalizeQkTensorCpu_(NDArray* src, NDArray* dst, double eps, double scale) {
    using AccT = typename simdOps::AggregateType<T>::type;
    const LongType B = src->sizeAt(0);
    const LongType L = src->sizeAt(1);
    const LongType H = src->sizeAt(2);
    const LongType D = src->sizeAt(3);
    const LongType s0 = src->strideAt(0), s1 = src->strideAt(1), s2 = src->strideAt(2), s3 = src->strideAt(3);
    const T* srcBuf = src->bufferAsT<T>();
    T* dstBuf = dst->bufferAsT<T>();
    const LongType totalRows = B * L * H;
    const AccT epsAcc = static_cast<AccT>(eps);
    const AccT scaleAcc = static_cast<AccT>(scale);
    const AccT invD = static_cast<AccT>(1) / static_cast<AccT>(D);
    for (LongType r = 0; r < totalRows; ++r) {
        const LongType h = r % H;
        const LongType t = (r / H) % L;
        const LongType b = r / (L * H);
        const LongType base = b * s0 + t * s1 + h * s2;
        AccT sumSq = static_cast<AccT>(0);
        for (LongType d = 0; d < D; ++d) {
            const AccT v = static_cast<AccT>(srcBuf[base + d * s3]);
            sumSq += v * v;
        }
        const AccT inv = scaleAcc / sd::math::sd_sqrt<AccT, AccT>(sumSq * invD + epsAcc);
        T* outRow = dstBuf + r * D;
        for (LongType d = 0; d < D; ++d) {
            outRow[d] = static_cast<T>(static_cast<AccT>(srcBuf[base + d * s3]) * inv);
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

void gatedDeltaRuleWithPrefix(LaunchContext* context, NDArray* Q, NDArray* K, NDArray* V,
                              NDArray* beta, NDArray* gate, NDArray* stateIn,
                              NDArray* actualLen, NDArray* output, NDArray* stateOut,
                              NDArray* prefixOut, NDArray* commitFlag,
                              NDArray* dtBias, NDArray* ssmA,
                              double qkNormEps, double qNormScale, double kNormScale) {
    if (Q->sizeAt(3) > GDR_MAX_HEAD_DIM) {
        THROW_EXCEPTION("gatedDeltaRule: key head dimension exceeds supported maximum");
    }
#if defined(SD_CUDA) || defined(SD_VULKAN)
    if (commitFlag != nullptr) NDArray::preparePrimaryUse({}, {commitFlag});
#endif
    bool didCommit = false;
    if (commitFlag != nullptr && stateIn != nullptr) {
        if (commitFlag->dataType() == DataType::INT32 && commitFlag->buffer() != nullptr) {
            didCommit = (*commitFlag->bufferAsT<int32_t>() != 0);
        } else {
            didCommit = (commitFlag->e<int>(0) != 0);
        }
    }
    NDArray* targetState = didCommit ? stateIn : stateOut;

#if defined(SD_CUDA) || defined(SD_VULKAN)
    NDArray::preparePrimaryUse({output, targetState}, {Q, K, V, beta, gate, actualLen, dtBias, ssmA});
    if (!didCommit && stateIn != nullptr) NDArray::preparePrimaryUse({}, {stateIn});
    if (prefixOut != nullptr) NDArray::preparePrimaryUse({prefixOut}, {});
#endif

    // Range-overlap check for two byte intervals [aStart, aStart+aBytes) and
    // [bStart, bStart+bBytes). Equal start pointers are a special case.
    auto rangesOverlap = [](const void* aStart, size_t aBytes,
                            const void* bStart, size_t bBytes) {
        const auto a = reinterpret_cast<std::uintptr_t>(aStart);
        const auto b = reinterpret_cast<std::uintptr_t>(bStart);
        return a < b + bBytes && b < a + aBytes;
    };
    const size_t stateBytes =
        static_cast<size_t>(Q->sizeAt(0)) * V->sizeAt(2) * Q->sizeAt(3) * V->sizeAt(3)
            * stateOut->sizeOfT();
    const size_t outputBytes = static_cast<size_t>(output->lengthOf()) * output->sizeOfT();
    // Prefix layout: time-leading flat [W, B, H, D_k, D_v] C-order; slot t is the
    // state after consuming inputs 0..t, so capacity W >= L is required.
    if (prefixOut != nullptr) {
        if (prefixOut->rankOf() != 5) {
            THROW_EXCEPTION("gatedDeltaRuleWithPrefix: prefixOut must have rank 5 [W,B,H,D_k,D_v]");
        }
        const size_t slotBytes = static_cast<size_t>(stateOut->lengthOf()) * stateOut->sizeOfT();
        if (prefixOut->sizeAt(1) != Q->sizeAt(0) || prefixOut->sizeAt(2) != V->sizeAt(2)
                || prefixOut->sizeAt(3) != Q->sizeAt(3) || prefixOut->sizeAt(4) != V->sizeAt(3)
                || prefixOut->sizeAt(0) < Q->sizeAt(1)
                || static_cast<size_t>(prefixOut->lengthOf()) * prefixOut->sizeOfT()
                    < slotBytes * static_cast<size_t>(Q->sizeAt(1))) {
            THROW_EXCEPTION("gatedDeltaRuleWithPrefix: prefixOut capacity/layout mismatch for [W,B,H,D_k,D_v]");
        }
        const size_t prefixBytes = static_cast<size_t>(prefixOut->lengthOf()) * prefixOut->sizeOfT();
        // Companion storage contract (range-aware): the prefix snapshot must not
        // overlap the committed state, the committed stateIn, or the activations
        // when capture is enabled.
        const bool aliasesStateIn = stateIn != nullptr
            && rangesOverlap(stateIn->buffer(), stateBytes, prefixOut->buffer(), prefixBytes);
        const bool aliasesStateOut =
            rangesOverlap(stateOut->buffer(), stateBytes, prefixOut->buffer(), prefixBytes);
        const bool aliasesOutput =
            rangesOverlap(output->buffer(), outputBytes, prefixOut->buffer(), prefixBytes);
        if (aliasesStateIn || aliasesStateOut || aliasesOutput) {
            THROW_EXCEPTION("gatedDeltaRuleWithPrefix: prefixOut must not overlap stateIn, stateOut, or output");
        }
    }
    // stateIn / stateOut, on the bytes each view addresses (array/ArrayByteOverlap.h, ADR-0141), with or without a
    // prefix output: the SAME view is equal-buffer reuse (the commit's assign is then a no-op); a view sharing no byte
    // -- two disjoint interleavings of one buffer included -- is independent, since both paths read stateIn and write
    // stateOut through each view's own strides (siS*, ssS*); any other sharing has no defined result. The former flat
    // [buffer(), buffer() + length * width) test refused a disjoint interleaving and admitted two different views that
    // start at one address.
    if (stateIn != nullptr && classifyArrayByteOverlap(stateIn, stateOut) == ArrayByteOverlap::MAY_OVERLAP) {
        THROW_EXCEPTION("gatedDeltaRule: stateIn partially overlaps stateOut");
    }

    const auto L   = Q->sizeAt(1);
    // Chunked path: L >= C=64, no actualLen masking (chunked doesn't support partial masking)
    const bool useChunked = (L >= GDN_CHUNK_CPU) && (actualLen == nullptr);
    if (prefixOut != nullptr && useChunked) {
        THROW_EXCEPTION("gatedDeltaRuleWithPrefix: prefix capture requires the sequential path; pass actualLen");
    }

    NDArray* qOwned = nullptr;
    NDArray* kOwned = nullptr;
    NDArray* qEff = Q;
    NDArray* kEff = K;
    if (qkNormEps >= 0.0) {
        std::vector<LongType> qkShape = {Q->sizeAt(0), Q->sizeAt(1), Q->sizeAt(2), Q->sizeAt(3)};
        qOwned = new NDArray('c', qkShape, Q->dataType(), context);
        kOwned = new NDArray('c', qkShape, K->dataType(), context);
        BUILD_SINGLE_SELECTOR(Q->dataType(), normalizeQkTensorCpu_, (Q, qOwned, qkNormEps, qNormScale), SD_FLOAT_TYPES);
        BUILD_SINGLE_SELECTOR(K->dataType(), normalizeQkTensorCpu_, (K, kOwned, qkNormEps, kNormScale), SD_FLOAT_TYPES);
        qEff = qOwned;
        kEff = kOwned;
    }

    const bool logTiming = DSP_DIAG_ENABLED(TIMING);
    const auto tK0 = logTiming ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (useChunked) {
        BUILD_SINGLE_SELECTOR(Q->dataType(), gatedDeltaRuleChunked_,
            (context, qEff, kEff, V, beta, gate, stateIn, output, targetState, dtBias, ssmA), SD_FLOAT_TYPES);
    } else {
        BUILD_SINGLE_SELECTOR(Q->dataType(), gatedDeltaRule_,
            (context, qEff, kEff, V, beta, gate, stateIn, actualLen, output, targetState, prefixOut, dtBias, ssmA),
            SD_FLOAT_TYPES);
    }
    delete qOwned;
    delete kOwned;
    const auto tK1 = logTiming ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

#if defined(SD_CUDA) || defined(SD_VULKAN)
    NDArray::registerPrimaryUse({output, targetState}, {Q, K, V, beta, gate, actualLen, dtBias, ssmA});
    if (!didCommit && stateIn != nullptr) NDArray::registerPrimaryUse({}, {stateIn});
    if (prefixOut != nullptr) NDArray::registerPrimaryUse({prefixOut}, {});
    if (commitFlag != nullptr) NDArray::registerPrimaryUse({}, {commitFlag});
#endif

    // In-place commit (see gated_delta_rule.h): when didCommit is nonzero, the kernel wrote
    // directly into stateIn (zero extra RFO reads and zero stateIn->assign(stateOut) copy).
    if (logTiming) {
        static std::atomic<int> loggedPrefill{0};
        static std::atomic<int> loggedDecode{0};
        if ((L == 1 && loggedDecode.fetch_add(1, std::memory_order_relaxed) < 2) ||
            (L > 1 && loggedPrefill.fetch_add(1, std::memory_order_relaxed) < 2)) {
            const auto tK2 = std::chrono::steady_clock::now();
            const double kernelUs = std::chrono::duration<double, std::micro>(tK1 - tK0).count();
            const double commitUs = std::chrono::duration<double, std::micro>(tK2 - tK1).count();
            DSP_DIAG(TIMING, "gdr_cpu B=%lld L=%lld H=%lld Dk=%lld Dv=%lld dt=%d chunk=%d commit=%d kernel_us=%.1f commit_us=%.1f",
                     (long long)Q->sizeAt(0), (long long)L, (long long)V->sizeAt(2),
                     (long long)Q->sizeAt(3), (long long)V->sizeAt(3), (int)Q->dataType(),
                     useChunked ? 1 : 0, didCommit ? 1 : 0, kernelUs, commitUs);
        }
    }
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
