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
// consumers of this file's rmsNorm/rmsNorm_; both guards must stay so either op alone still pulls
// this file in.
#if NOT_EXCLUDED(OP_rms_norm) || NOT_EXCLUDED(OP_skip_rms_norm) || NOT_EXCLUDED(OP_rms_norm_linear) || \
    NOT_EXCLUDED(OP_fused_rms_norm_swiglu) || NOT_EXCLUDED(OP_fused_norm_quantize)
#include <algorithm>
#include <cstdint>
#include <execution/Threads.h>
#include <math/templatemath.h>
#include <ops/op_types.h>
#include <array/NDArrayFactory.h>
#include <array/DataTypeUtils.h>
#include <helpers/MmulHelper.h>
#include <graph/kernelspec/ReduceBlock.h>
#include <ops/declarable/helpers/cpu/RowBlockFold.h>
#include <ops/declarable/helpers/rms_norm.h>
#include <system/Environment.h>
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
}  // namespace sd

namespace sd {
namespace ops {
namespace helpers {

// Rows are logical C-order leading coordinates, not row * strideAt(-2).
// Buffer pointers already include the view base offset.
static LongType rmsRowOffset(LongType row, const LongType* info) {
    const int leadingRank = shape::rank(info) - 1;
    LongType coords[SD_MAX_RANK];
    LongType offset;
    INDEX2COORDS(row, leadingRank, shape::shapeOf(info), coords);
    COORDS2INDEX(leadingRank, shape::stride(info), coords, offset);
    return offset;
}

// The row's fold order is stated once (ReduceBlock.h / ADR-0141): native CUDA
// (helpers/cuda/rms_norm.cu's rmsNormKernel, device::blockReduceSum) and every
// compiled lane resolve rmsNormRowBlock() into the same (lanes, group) tree,
// so native CPU folds a row the identical way instead of its own ad hoc
// association -- otherwise the two bit-exact-equal-magnitude sums a 1-ULP
// different association produces disagree with every other backend at the
// last bit. rowBlockFold/rowBlockTreeMerge are the shared primitive
// (RowBlockFold.h), not a local copy -- every other row kernel that declares
// a reduceBlock (layer_norm.cpp, and the softmax/log_softmax family) folds
// through the identical shared tree.

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
static SD_INLINE float rmsNormAddF32_(float a, float b) { return a + b; }

// 0-ULP bit-exact AVX2 tree merge for a single 32-lane group: exact binary pairing
// p[0..15]+p[16..31] -> p[0..7]+p[8..15] -> p[0..3]+p[4..7] -> p[0..1]+p[2..3] -> p[0]+p[1].
static __attribute__((target("avx2,f16c"))) SD_INLINE float rmsNormTreeMerge32Avx2_(const float* p) {
    const __m256 a0 = _mm256_add_ps(_mm256_load_ps(p + 0), _mm256_load_ps(p + 16));
    const __m256 a1 = _mm256_add_ps(_mm256_load_ps(p + 8), _mm256_load_ps(p + 24));
    const __m256 b = _mm256_add_ps(a0, a1);
    const __m128 c = _mm_add_ps(_mm256_castps256_ps128(b), _mm256_extractf128_ps(b, 1));
    const __m128 d = _mm_add_ps(c, _mm_movehl_ps(c, c));
    return _mm_cvtss_f32(_mm_add_ss(d, _mm_shuffle_ps(d, d, 1)));
}

static __attribute__((target("avx2,f16c"))) SD_INLINE float rmsNormFinishPartialsAvx2_(
    float* partials, int lanes, int group) {
    const int groups = lanes / group;
    if (group == 32) {
        alignas(32) float groupTotals[32];
        const __m256 zero = _mm256_setzero_ps();
        for (int g = 0; g < 32; g += 8) _mm256_store_ps(groupTotals + g, zero);
        for (int g = 0; g < groups; ++g) groupTotals[g] = rmsNormTreeMerge32Avx2_(partials + g * 32);
        return rmsNormTreeMerge32Avx2_(groupTotals);
    }
    for (int g = 0; g < groups; ++g) rowBlockTreeMerge(partials + g * group, group / 2, rmsNormAddF32_);
    float groupTotals[kRowBlockFoldMaxLanes];
    for (int g = 0; g < group; ++g) groupTotals[g] = 0.0f;
    for (int g = 0; g < groups; ++g) groupTotals[g] = partials[g * group];
    rowBlockTreeMerge(groupTotals, group / 2, rmsNormAddF32_);
    return groupTotals[0];
}

// 0-ULP bit-exact AVX2 rowBlockFold sum-of-squares for F32 rows: each lane l in [0, lanes)
// accumulates xF32[l + k*lanes]^2 in strictly ascending k order using separate IEEE-754 mul+add
// (target("avx2,f16c") without "fma"), then merges via the exact shared rowBlockTreeMerge tree.
static __attribute__((target("avx2,f16c"))) float rmsNormRowBlockSumSqAvx2_(
    const float* xF32, LongType rowLen, int lanes, int group) {
    alignas(32) float partials[kRowBlockFoldMaxLanes];
    LongType base = 0;
    if (rowLen >= lanes) {
        // First full chunk initializes partials directly: v*v is always +0.0f or positive/NaN,
        // so 0.0f + (v*v) is bit-identical to v*v while skipping zero-init + 0-loads + 0-adds.
        for (int l = 0; l < lanes; l += 8) {
            const __m256 v = _mm256_loadu_ps(xF32 + l);
            _mm256_store_ps(partials + l, _mm256_mul_ps(v, v));
        }
        base = lanes;
    } else {
        const __m256 zero = _mm256_setzero_ps();
        for (int l = 0; l < lanes; l += 8) _mm256_store_ps(partials + l, zero);
    }
    for (; base + lanes <= rowLen; base += lanes) {
        const float* rowChunk = xF32 + base;
        for (int l = 0; l < lanes; l += 8) {
            const __m256 v = _mm256_loadu_ps(rowChunk + l);
            const __m256 sq = _mm256_mul_ps(v, v);
            const __m256 p = _mm256_load_ps(partials + l);
            _mm256_store_ps(partials + l, _mm256_add_ps(p, sq));
        }
    }
    const int rem = static_cast<int>(rowLen - base);
    if (rem > 0) {
        const float* rowChunk = xF32 + base;
        int l = 0;
        for (; l + 8 <= rem; l += 8) {
            const __m256 v = _mm256_loadu_ps(rowChunk + l);
            const __m256 sq = _mm256_mul_ps(v, v);
            const __m256 p = _mm256_load_ps(partials + l);
            _mm256_store_ps(partials + l, _mm256_add_ps(p, sq));
        }
        for (; l < rem; ++l) {
            const float v = rowChunk[l];
            partials[l] = partials[l] + (v * v);
        }
    }
    return rmsNormFinishPartialsAvx2_(partials, lanes, group);
}

template <typename T>
static __attribute__((target("avx2,f16c"))) void rmsNormConvertToF32Avx2_(
    const T* src, float* dst, LongType rowLen) {
    LongType i = 0;
    if constexpr (std::is_same<T, float16>::value) {
        const auto* u16 = reinterpret_cast<const uint16_t*>(src);
        for (; i + 8 <= rowLen; i += 8) {
            _mm256_store_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(u16 + i))));
        }
        for (; i < rowLen; ++i) {
            dst[i] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(u16[i]))));
        }
    } else if constexpr (std::is_same<T, bfloat16>::value) {
        const auto* u16 = reinterpret_cast<const uint16_t*>(src);
        for (; i + 8 <= rowLen; i += 8) {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(u16 + i));
            _mm256_store_ps(dst + i, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16)));
        }
        for (; i < rowLen; ++i) dst[i] = static_cast<float>(src[i]);
    } else {
        for (; i < rowLen; ++i) dst[i] = static_cast<float>(src[i]);
    }
}

template <typename G, typename Z>
static __attribute__((target("avx2,f16c"))) void rmsNormScaleStoreAvx2_(
    const float* xF32, const G* g, Z* z, LongType rowLen, float inv) {
    const __m256 vInv = _mm256_set1_ps(inv);
    LongType i = 0;
    for (; i + 8 <= rowLen; i += 8) {
        __m256 vx = _mm256_loadu_ps(xF32 + i);
        __m256 prod = _mm256_mul_ps(vx, vInv);
        asm("" : "+x"(prod));
        if (g != nullptr) {
            __m256 vg;
            if constexpr (std::is_same<G, float>::value) {
                vg = _mm256_loadu_ps(g + i);
            } else if constexpr (std::is_same<G, float16>::value) {
                vg = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(g + i)));
            } else if constexpr (std::is_same<G, bfloat16>::value) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(g + i));
                vg = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
            } else {
                alignas(32) float gTmp[8];
                for (int j = 0; j < 8; ++j) gTmp[j] = static_cast<float>(g[i + j]);
                vg = _mm256_load_ps(gTmp);
            }
            prod = _mm256_mul_ps(prod, vg);
            asm("" : "+x"(prod));
        }
        if constexpr (std::is_same<Z, float>::value) {
            _mm256_storeu_ps(z + i, prod);
        } else if constexpr (std::is_same<Z, float16>::value) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(z + i),
                             _mm256_cvtps_ph(prod, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        } else {
            alignas(32) float outTmp[8];
            _mm256_store_ps(outTmp, prod);
            for (int j = 0; j < 8; ++j) z[i + j] = static_cast<Z>(outTmp[j]);
        }
    }
    for (; i < rowLen; ++i) {
        float val = xF32[i] * inv;
        asm("" : "+x"(val));
        if (g != nullptr) {
            val = val * static_cast<float>(g[i]);
            asm("" : "+x"(val));
        }
        if constexpr (std::is_same<Z, float16>::value) {
            *reinterpret_cast<uint16_t*>(z + i) = static_cast<uint16_t>(
                _mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(val), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
        } else {
            z[i] = static_cast<Z>(val);
        }
    }
}
#elif defined(__aarch64__) || defined(_M_ARM64)
static SD_INLINE float rmsNormAddF32Neon_(float a, float b) { return a + b; }

// 0-ULP bit-exact NEON tree merge for a single 32-lane group matching rmsNormTreeMerge32Avx2_:
// p[0..15]+p[16..31] -> p[0..7]+p[8..15] -> p[0..3]+p[4..7] -> (p[0]+p[2])+(p[1]+p[3]).
static SD_INLINE float rmsNormTreeMerge32Neon_(const float* p) {
    const float32x4_t a0 = vaddq_f32(vld1q_f32(p + 0), vld1q_f32(p + 16));
    const float32x4_t a1 = vaddq_f32(vld1q_f32(p + 4), vld1q_f32(p + 20));
    const float32x4_t a2 = vaddq_f32(vld1q_f32(p + 8), vld1q_f32(p + 24));
    const float32x4_t a3 = vaddq_f32(vld1q_f32(p + 12), vld1q_f32(p + 28));
    const float32x4_t b0 = vaddq_f32(a0, a2);
    const float32x4_t b1 = vaddq_f32(a1, a3);
    const float32x4_t c = vaddq_f32(b0, b1);
    const float32x2_t d = vadd_f32(vget_low_f32(c), vget_high_f32(c));
    return vget_lane_f32(d, 0) + vget_lane_f32(d, 1);
}

static SD_INLINE float rmsNormFinishPartialsNeon_(float* partials, int lanes, int group) {
    const int groups = lanes / group;
    if (group == 32) {
        alignas(16) float groupTotals[32];
        const float32x4_t zero = vdupq_n_f32(0.0f);
        for (int g = 0; g < 32; g += 4) vst1q_f32(groupTotals + g, zero);
        for (int g = 0; g < groups; ++g) groupTotals[g] = rmsNormTreeMerge32Neon_(partials + g * 32);
        return rmsNormTreeMerge32Neon_(groupTotals);
    }
    for (int g = 0; g < groups; ++g) rowBlockTreeMerge(partials + g * group, group / 2, rmsNormAddF32Neon_);
    float groupTotals[kRowBlockFoldMaxLanes];
    for (int g = 0; g < group; ++g) groupTotals[g] = 0.0f;
    for (int g = 0; g < groups; ++g) groupTotals[g] = partials[g * group];
    rowBlockTreeMerge(groupTotals, group / 2, rmsNormAddF32Neon_);
    return groupTotals[0];
}

// 0-ULP bit-exact NEON rowBlockFold sum-of-squares for F32 rows using non-contracting mul+add.
static float rmsNormRowBlockSumSqNeon_(const float* xF32, LongType rowLen, int lanes, int group) {
    alignas(16) float partials[kRowBlockFoldMaxLanes];
    LongType base = 0;
    if (rowLen >= lanes) {
        for (int l = 0; l < lanes; l += 4) {
            const float32x4_t v = vld1q_f32(xF32 + l);
            float32x4_t sq = vmulq_f32(v, v);
            asm("" : "+w"(sq));
            vst1q_f32(partials + l, sq);
        }
        base = lanes;
    } else {
        const float32x4_t zero = vdupq_n_f32(0.0f);
        for (int l = 0; l < lanes; l += 4) vst1q_f32(partials + l, zero);
    }
    for (; base + lanes <= rowLen; base += lanes) {
        const float* rowChunk = xF32 + base;
        for (int l = 0; l < lanes; l += 4) {
            const float32x4_t v = vld1q_f32(rowChunk + l);
            float32x4_t sq = vmulq_f32(v, v);
            asm("" : "+w"(sq));
            float32x4_t acc = vaddq_f32(vld1q_f32(partials + l), sq);
            asm("" : "+w"(acc));
            vst1q_f32(partials + l, acc);
        }
    }
    const int rem = static_cast<int>(rowLen - base);
    if (rem > 0) {
        const float* rowChunk = xF32 + base;
        int l = 0;
        for (; l + 4 <= rem; l += 4) {
            const float32x4_t v = vld1q_f32(rowChunk + l);
            float32x4_t sq = vmulq_f32(v, v);
            asm("" : "+w"(sq));
            float32x4_t acc = vaddq_f32(vld1q_f32(partials + l), sq);
            asm("" : "+w"(acc));
            vst1q_f32(partials + l, acc);
        }
        for (; l < rem; ++l) {
            const float v = rowChunk[l];
            float sq = v * v;
            asm("" : "+w"(sq));
            float acc = partials[l] + sq;
            asm("" : "+w"(acc));
            partials[l] = acc;
        }
    }
    return rmsNormFinishPartialsNeon_(partials, lanes, group);
}

static float skipRmsNormAddSumSqF32Neon_(
    const float* x, const float* s, const float* b, float* vDst, LongType rowLen, int lanes, int group) {
    alignas(16) float partials[kRowBlockFoldMaxLanes];
    LongType base = 0;
    if (rowLen >= lanes) {
        for (int l = 0; l < lanes; l += 4) {
            float32x4_t vv = vaddq_f32(vld1q_f32(x + l), vld1q_f32(s + l));
            asm("" : "+w"(vv));
            if (b != nullptr) {
                vv = vaddq_f32(vv, vld1q_f32(b + l));
                asm("" : "+w"(vv));
            }
            vst1q_f32(vDst + l, vv);
            float32x4_t sq = vmulq_f32(vv, vv);
            asm("" : "+w"(sq));
            vst1q_f32(partials + l, sq);
        }
        base = lanes;
    } else {
        const float32x4_t zero = vdupq_n_f32(0.0f);
        for (int l = 0; l < lanes; l += 4) vst1q_f32(partials + l, zero);
    }
    for (; base + lanes <= rowLen; base += lanes) {
        for (int l = 0; l < lanes; l += 4) {
            const LongType idx = base + l;
            float32x4_t vv = vaddq_f32(vld1q_f32(x + idx), vld1q_f32(s + idx));
            asm("" : "+w"(vv));
            if (b != nullptr) {
                vv = vaddq_f32(vv, vld1q_f32(b + idx));
                asm("" : "+w"(vv));
            }
            vst1q_f32(vDst + idx, vv);
            float32x4_t sq = vmulq_f32(vv, vv);
            asm("" : "+w"(sq));
            float32x4_t acc = vaddq_f32(vld1q_f32(partials + l), sq);
            asm("" : "+w"(acc));
            vst1q_f32(partials + l, acc);
        }
    }
    const int rem = static_cast<int>(rowLen - base);
    if (rem > 0) {
        int l = 0;
        for (; l + 4 <= rem; l += 4) {
            const LongType idx = base + l;
            float32x4_t vv = vaddq_f32(vld1q_f32(x + idx), vld1q_f32(s + idx));
            asm("" : "+w"(vv));
            if (b != nullptr) {
                vv = vaddq_f32(vv, vld1q_f32(b + idx));
                asm("" : "+w"(vv));
            }
            vst1q_f32(vDst + idx, vv);
            float32x4_t sq = vmulq_f32(vv, vv);
            asm("" : "+w"(sq));
            float32x4_t acc = vaddq_f32(vld1q_f32(partials + l), sq);
            asm("" : "+w"(acc));
            vst1q_f32(partials + l, acc);
        }
        for (; l < rem; ++l) {
            const LongType idx = base + l;
            float vv = x[idx] + s[idx];
            asm("" : "+w"(vv));
            if (b != nullptr) {
                vv = vv + b[idx];
                asm("" : "+w"(vv));
            }
            vDst[idx] = vv;
            float sq = vv * vv;
            asm("" : "+w"(sq));
            float acc = partials[l] + sq;
            asm("" : "+w"(acc));
            partials[l] = acc;
        }
    }
    return rmsNormFinishPartialsNeon_(partials, lanes, group);
}

template <typename T>
static void rmsNormConvertToF32Neon_(const T* src, float* dst, LongType rowLen) {
    LongType i = 0;
    if constexpr (std::is_same<T, float16>::value) {
        const auto* u16 = reinterpret_cast<const uint16_t*>(src);
        for (; i + 4 <= rowLen; i += 4) {
            vst1q_f32(dst + i, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(u16 + i))));
        }
        for (; i < rowLen; ++i) dst[i] = static_cast<float>(src[i]);
    } else if constexpr (std::is_same<T, bfloat16>::value) {
        const auto* u16 = reinterpret_cast<const uint16_t*>(src);
        for (; i + 4 <= rowLen; i += 4) {
            vst1q_f32(dst + i, vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(u16 + i), 16)));
        }
        for (; i < rowLen; ++i) dst[i] = static_cast<float>(src[i]);
    } else {
        for (; i < rowLen; ++i) dst[i] = static_cast<float>(src[i]);
    }
}

template <typename G, typename Z>
static void rmsNormScaleStoreNeon_(const float* xF32, const G* g, Z* z, LongType rowLen, float inv) {
    const float32x4_t vInv = vdupq_n_f32(inv);
    LongType i = 0;
    for (; i + 4 <= rowLen; i += 4) {
        const float32x4_t vx = vld1q_f32(xF32 + i);
        float32x4_t prod = vmulq_f32(vx, vInv);
        asm("" : "+w"(prod));
        if (g != nullptr) {
            float32x4_t vg;
            if constexpr (std::is_same<G, float>::value) {
                vg = vld1q_f32(g + i);
            } else if constexpr (std::is_same<G, float16>::value) {
                vg = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(reinterpret_cast<const uint16_t*>(g + i))));
            } else if constexpr (std::is_same<G, bfloat16>::value) {
                vg = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(reinterpret_cast<const uint16_t*>(g + i)), 16));
            } else {
                alignas(16) float gTmp[4] = {
                    static_cast<float>(g[i + 0]), static_cast<float>(g[i + 1]),
                    static_cast<float>(g[i + 2]), static_cast<float>(g[i + 3])};
                vg = vld1q_f32(gTmp);
            }
            prod = vmulq_f32(prod, vg);
            asm("" : "+w"(prod));
        }
        if constexpr (std::is_same<Z, float>::value) {
            vst1q_f32(z + i, prod);
        } else if constexpr (std::is_same<Z, float16>::value) {
            vst1_u16(reinterpret_cast<uint16_t*>(z + i), vreinterpret_u16_f16(vcvt_f16_f32(prod)));
        } else {
            alignas(16) float outTmp[4];
            vst1q_f32(outTmp, prod);
            for (int j = 0; j < 4; ++j) z[i + j] = static_cast<Z>(outTmp[j]);
        }
    }
    for (; i < rowLen; ++i) {
        float val = xF32[i] * inv;
        asm("" : "+w"(val));
        if (g != nullptr) {
            val = val * static_cast<float>(g[i]);
            asm("" : "+w"(val));
        }
        z[i] = static_cast<Z>(val);
    }
}
#endif

template <typename T, typename G, typename Z = T>
static void rmsNorm_(NDArray* input, NDArray* gamma, NDArray* output, double epsilon) {
    if (input->isEmpty()) return;
    const LongType rowLen = input->sizeAt(-1);
    const LongType numRows = input->lengthOf() / rowLen;
    const LongType xs = input->strideAt(-1), zs = output->strideAt(-1);
    const LongType gs = gamma != nullptr ? gamma->strideAt(0) : 1;
    const T* x = input->bufferAsT<T>();
    const G* g = gamma != nullptr ? gamma->bufferAsT<G>() : nullptr;
    Z* z = output->bufferAsT<Z>();
    // The same accumulator promote_type3<T, G, Z> gives the native CUDA kernel
    // (helpers/cuda/rms_norm.cu's rmsNormKernel) and NormContract.cpp's central
    // program declares (accumulatorType): FLOAT32 unless T or the gamma
    // operand is DOUBLE.
    using AccT = typename simdOps::AggregateType<typename math::promote_type3<T, G, Z>::type>::type;
    const kernelspec::ReduceBlock block = kernelspec::resolveReduceBlock(kernelspec::rmsNormRowBlock(), rowLen);
    const LongType* inShape = input->shapeInfo();
    const LongType* outShape = output->shapeInfo();
    auto isPackedC = [](const LongType* info) -> bool {
        const int r = shape::rank(info);
        LongType expected = 1;
        for (int d = r - 1; d >= 0; --d) {
            const LongType sz = shape::shapeOf(info)[d];
            if (sz > 1 && shape::stride(info)[d] != expected) return false;
            expected *= sz;
        }
        return true;
    };
    const bool simpleContigRows = (numRows == 1) || (isPackedC(inShape) && isPackedC(outShape));
    const LongType rowStrideX = simpleContigRows ? rowLen : 0;
    const LongType rowStrideZ = simpleContigRows ? rowLen : 0;

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
    static const bool hasAvx2F16c = __builtin_cpu_supports("avx2") && cpuSupportsF16c();
    const bool useAvx2 = std::is_same<AccT, float>::value && hasAvx2F16c &&
                         xs == 1 && zs == 1 && (g == nullptr || gs == 1) && rowLen <= 8192;
#elif defined(__aarch64__) || defined(_M_ARM64)
    const bool useNeon = std::is_same<AccT, float>::value &&
                         xs == 1 && zs == 1 && (g == nullptr || gs == 1) && rowLen <= 8192;
#else
    const bool useAvx2 = false;
#endif

    auto runRange = [&](LongType start, LongType stop, LongType increment) {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
        [[maybe_unused]] alignas(32) float xBufStack[std::is_same<T, float>::value ? 1 : 8192];
#elif defined(__aarch64__) || defined(_M_ARM64)
        [[maybe_unused]] alignas(16) float xBufStack[std::is_same<T, float>::value ? 1 : 8192];
#endif
        for (LongType row = start; row < stop; row += increment) {
            const LongType xo = simpleContigRows ? (row * rowStrideX) : rmsRowOffset(row, inShape);
            const LongType zo = simpleContigRows ? (row * rowStrideZ) : rmsRowOffset(row, outShape);
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
            if constexpr (std::is_same<AccT, float>::value) {
                if (useAvx2) {
                    const float* xF32 = nullptr;
                    if constexpr (std::is_same<T, float>::value) {
                        xF32 = x + xo;
                    } else {
                        rmsNormConvertToF32Avx2_<T>(x + xo, xBufStack, rowLen);
                        xF32 = xBufStack;
                    }
                    const int blockLanes = block.lanes > 0 ? block.lanes : 1;
                    const int blockGroup = block.group > 0 ? block.group : blockLanes;
                    const float sumSq = (blockLanes >= 8 && (blockLanes & 7) == 0 && blockLanes <= kRowBlockFoldMaxLanes)
                        ? rmsNormRowBlockSumSqAvx2_(xF32, rowLen, blockLanes, blockGroup)
                        : rowBlockFold<float>(rowLen, block, [&](LongType i) {
                              const float v = xF32[i];
                              return v * v;
                          });
                    const float inv = 1.0f / math::sd_sqrt<float, float>(sumSq / static_cast<float>(rowLen) + static_cast<float>(epsilon));
                    rmsNormScaleStoreAvx2_<G, Z>(xF32, g, z + zo, rowLen, inv);
                    continue;
                }
            }
#elif defined(__aarch64__) || defined(_M_ARM64)
            if constexpr (std::is_same<AccT, float>::value) {
                if (useNeon) {
                    const float* xF32 = nullptr;
                    if constexpr (std::is_same<T, float>::value) {
                        xF32 = x + xo;
                    } else {
                        rmsNormConvertToF32Neon_<T>(x + xo, xBufStack, rowLen);
                        xF32 = xBufStack;
                    }
                    const int blockLanes = block.lanes > 0 ? block.lanes : 1;
                    const int blockGroup = block.group > 0 ? block.group : blockLanes;
                    const float sumSq = (blockLanes >= 4 && (blockLanes & 3) == 0 && blockLanes <= kRowBlockFoldMaxLanes)
                        ? rmsNormRowBlockSumSqNeon_(xF32, rowLen, blockLanes, blockGroup)
                        : rowBlockFold<float>(rowLen, block, [&](LongType i) {
                              const float v = xF32[i];
                              return v * v;
                          });
                    const float inv = 1.0f / math::sd_sqrt<float, float>(sumSq / static_cast<float>(rowLen) + static_cast<float>(epsilon));
                    rmsNormScaleStoreNeon_<G, Z>(xF32, g, z + zo, rowLen, inv);
                    continue;
                }
            }
#endif
            const AccT sumSq = rowBlockFold<AccT>(rowLen, block, [&](LongType i) {
                const AccT v = static_cast<AccT>(x[xo + i * xs]);
                return v * v;
            });
            const AccT inv = AccT(1) / math::sd_sqrt<AccT, AccT>(sumSq / AccT(rowLen) + AccT(epsilon));
            for (LongType i = 0; i < rowLen; ++i) {
                const AccT scale = g != nullptr ? static_cast<AccT>(g[i * gs]) : AccT(1);
                z[zo + i * zs] = static_cast<Z>(static_cast<AccT>(x[xo + i * xs]) * inv * scale);
            }
        }
    };

    if (numRows <= 1 || numRows * rowLen < 2048) {
        runRange(0, numRows, 1);
    } else if (numRows * rowLen <= 65536) {
        const int numTasks = static_cast<int>(std::min<LongType>(8, numRows));
        struct SpinCtx {
            decltype(runRange)* fn;
            LongType numRows;
            int numTasks;
        } ctx{&runRange, numRows, numTasks};
        auto spinFn = +[](int taskId, void* raw) {
            auto* c = static_cast<SpinCtx*>(raw);
            const LongType r0 = (static_cast<LongType>(taskId) * c->numRows) / c->numTasks;
            const LongType r1 = (static_cast<LongType>(taskId + 1) * c->numRows) / c->numTasks;
            if (r0 < r1) (*c->fn)(r0, r1, 1);
        };
        if (!sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) {
            if (numRows * rowLen <= 16384) {
                runRange(0, numRows, 1);
            } else {
                auto func = PRAGMA_THREADS_FOR { runRange(start, stop, increment); };
                samediff::Threads::parallel_tad(func, 0, numRows);
            }
        }
    } else {
        const LongType physThreads = std::min<LongType>(
            16, std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));
        const int nW = static_cast<int>(std::min<LongType>(physThreads, numRows));
        bool ranSpin = false;
        if (nW >= 2 && nW <= sd::detail::cpuWideSpinPoolMaxThreads()) {
            struct RmsWideCtx {
                decltype(&runRange) fn;
                LongType numRows;
                int workers;
            } sctx{&runRange, numRows, nW};
            auto spinFn = +[](int tid, void* raw) {
                auto* c = static_cast<RmsWideCtx*>(raw);
                const LongType r0 = (static_cast<LongType>(tid) * c->numRows) / c->workers;
                const LongType r1 = (static_cast<LongType>(tid + 1) * c->numRows) / c->workers;
                if (r0 < r1) (*c->fn)(r0, r1, 1);
            };
            ranSpin = sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &sctx);
        }
        if (!ranSpin) {
            auto func = PRAGMA_THREADS_FOR {
                runRange(start, stop, increment);
            };
            samediff::Threads::parallel_tad(func, 0, numRows, 1, physThreads);
        }
    }
}

#if NOT_EXCLUDED(OP_rms_norm) || NOT_EXCLUDED(OP_fused_rms_norm_swiglu) || NOT_EXCLUDED(OP_fused_norm_quantize)
void rmsNorm(LaunchContext* context, NDArray* input, NDArray* gamma, NDArray* output, double epsilon) {
    if (input->isEmpty()) return;
#if defined(SD_CUDA) || defined(SD_VULKAN)
    NDArray::preparePrimaryUse({output}, {input, gamma});
#endif
    const auto gammaType = gamma != nullptr ? gamma->dataType() : input->dataType();
    BUILD_DOUBLE_SELECTOR(input->dataType(), gammaType, rmsNorm_, (input, gamma, output, epsilon),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES);
#if defined(SD_CUDA) || defined(SD_VULKAN)
    NDArray::registerPrimaryUse({output}, {input, gamma});
#endif
}
#endif

#if NOT_EXCLUDED(OP_rms_norm_linear) || NOT_EXCLUDED(OP_fused_rms_norm_swiglu)
template <typename T, typename G, typename W>
static void rmsNormLinear_(LaunchContext* context, NDArray* input, NDArray* gamma, NDArray* weight,
                           NDArray* output, double epsilon, NDArray* skip, NDArray* hiddenOut) {
    using AccT = typename simdOps::AggregateType<typename math::promote_type3<T, G, W>::type>::type;
    const auto calcType = DataTypeUtils::fromT<AccT>();
    const LongType M = input->sizeAt(0), K = input->sizeAt(1), N = weight->sizeAt(1);
    std::vector<LongType> normalizedShape = {M, K};
    NDArray normalized('c', normalizedShape, calcType, context);
    if (skip != nullptr) {
        if (input->dataType() == calcType) {
            skipRmsNorm(context, input, skip, gamma, nullptr, &normalized, hiddenOut, epsilon);
        } else {
            NDArray normInputDt('c', normalizedShape, input->dataType(), context);
            skipRmsNorm(context, input, skip, gamma, nullptr, &normInputDt, hiddenOut, epsilon);
            normalized.assign(&normInputDt);
        }
    } else {
        NDArray::preparePrimaryUse({&normalized}, {input, gamma});
        rmsNorm_<T, G, AccT>(input, gamma, &normalized, epsilon);
        NDArray::registerPrimaryUse({&normalized}, {input, gamma});
    }
    if (weight->dataType() == calcType && output->dataType() == calcType) {
        MmulHelper::mmul(&normalized, weight, output, 1.0, 0.0);
        return;
    }

    // BLAS consumes matching dtypes. Bound conversion workspace to a panel;
    // never materialize a full widened model weight matrix.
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

void rmsNormLinear(LaunchContext* context, NDArray* input, NDArray* gamma,
                   NDArray* weight, NDArray* output, double epsilon,
                   NDArray* skip, NDArray* hiddenOut) {
    if (output->isEmpty()) return;
    if (input->isEmpty()) THROW_EXCEPTION("rmsNormLinear: nonempty output requires nonempty input");
    const auto gammaType = gamma != nullptr ? gamma->dataType() : input->dataType();
    BUILD_TRIPLE_SELECTOR(input->dataType(), gammaType, weight->dataType(), rmsNormLinear_,
                          (context, input, gamma, weight, output, epsilon, skip, hiddenOut),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);
}
#endif

#if NOT_EXCLUDED(OP_skip_rms_norm)
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
template <typename T>
static __attribute__((target("avx2,f16c"))) void skipRmsNormAddAvx2_(
    const T* x, const T* s, const T* b, float* vOut, T* hOut, LongType rowLen) {
    LongType i = 0;
    for (; i + 8 <= rowLen; i += 8) {
        __m256 vx, vs;
        if constexpr (std::is_same<T, float>::value) {
            vx = _mm256_loadu_ps(x + i);
            vs = _mm256_loadu_ps(s + i);
        } else if constexpr (std::is_same<T, float16>::value) {
            vx = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i)));
            vs = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i)));
        } else {
            alignas(32) float tx[8], ts[8];
            for (int j = 0; j < 8; ++j) {
                tx[j] = static_cast<float>(x[i + j]);
                ts[j] = static_cast<float>(s[i + j]);
            }
            vx = _mm256_load_ps(tx);
            vs = _mm256_load_ps(ts);
        }
        __m256 vv = _mm256_add_ps(vx, vs);
        asm("" : "+x"(vv));
        if (b != nullptr) {
            __m256 vb;
            if constexpr (std::is_same<T, float>::value) {
                vb = _mm256_loadu_ps(b + i);
            } else if constexpr (std::is_same<T, float16>::value) {
                vb = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
            } else {
                alignas(32) float tb[8];
                for (int j = 0; j < 8; ++j) tb[j] = static_cast<float>(b[i + j]);
                vb = _mm256_load_ps(tb);
            }
            vv = _mm256_add_ps(vv, vb);
            asm("" : "+x"(vv));
        }
        _mm256_storeu_ps(vOut + i, vv);
        if (hOut != nullptr) {
            if constexpr (std::is_same<T, float>::value) {
                _mm256_storeu_ps(hOut + i, vv);
            } else if constexpr (std::is_same<T, float16>::value) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(hOut + i),
                                 _mm256_cvtps_ph(vv, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            } else {
                alignas(32) float th[8];
                _mm256_store_ps(th, vv);
                for (int j = 0; j < 8; ++j) hOut[i + j] = static_cast<T>(th[j]);
            }
        }
    }
    for (; i < rowLen; ++i) {
        float vv = static_cast<float>(x[i]) + static_cast<float>(s[i]);
        asm("" : "+x"(vv));
        if (b != nullptr) {
            vv = vv + static_cast<float>(b[i]);
            asm("" : "+x"(vv));
        }
        vOut[i] = vv;
        if (hOut != nullptr) {
            if constexpr (std::is_same<T, float16>::value) {
                *reinterpret_cast<uint16_t*>(hOut + i) = static_cast<uint16_t>(
                    _mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(vv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
            } else {
                hOut[i] = static_cast<T>(vv);
            }
        }
    }
}

// 0-ULP bit-exact fused F32 skip-add + rowBlockFold sum-of-squares in one pass: writes
// v = x + s (+ b) directly to `vDst` (which may be `hiddenOut` itself, avoiding any 32 KB
// temporary buffer!) and accumulates v*v into `partials[0..lanes)` in strictly ascending order.
static __attribute__((target("avx2,f16c"))) float skipRmsNormAddSumSqF32Avx2_(
    const float* x, const float* s, const float* b, float* vDst, LongType rowLen, int lanes, int group) {
    alignas(32) float partials[kRowBlockFoldMaxLanes];
    LongType base = 0;
    if (rowLen >= lanes) {
        for (int l = 0; l < lanes; l += 8) {
            __m256 vv = _mm256_add_ps(_mm256_loadu_ps(x + l), _mm256_loadu_ps(s + l));
            asm("" : "+x"(vv));
            if (b != nullptr) {
                vv = _mm256_add_ps(vv, _mm256_loadu_ps(b + l));
                asm("" : "+x"(vv));
            }
            _mm256_storeu_ps(vDst + l, vv);
            _mm256_store_ps(partials + l, _mm256_mul_ps(vv, vv));
        }
        base = lanes;
    } else {
        const __m256 zero = _mm256_setzero_ps();
        for (int l = 0; l < lanes; l += 8) _mm256_store_ps(partials + l, zero);
    }
    for (; base + lanes <= rowLen; base += lanes) {
        for (int l = 0; l < lanes; l += 8) {
            const LongType idx = base + l;
            __m256 vv = _mm256_add_ps(_mm256_loadu_ps(x + idx), _mm256_loadu_ps(s + idx));
            asm("" : "+x"(vv));
            if (b != nullptr) {
                vv = _mm256_add_ps(vv, _mm256_loadu_ps(b + idx));
                asm("" : "+x"(vv));
            }
            _mm256_storeu_ps(vDst + idx, vv);
            const __m256 sq = _mm256_mul_ps(vv, vv);
            _mm256_store_ps(partials + l, _mm256_add_ps(_mm256_load_ps(partials + l), sq));
        }
    }
    const int rem = static_cast<int>(rowLen - base);
    if (rem > 0) {
        int l = 0;
        for (; l + 8 <= rem; l += 8) {
            const LongType idx = base + l;
            __m256 vv = _mm256_add_ps(_mm256_loadu_ps(x + idx), _mm256_loadu_ps(s + idx));
            asm("" : "+x"(vv));
            if (b != nullptr) {
                vv = _mm256_add_ps(vv, _mm256_loadu_ps(b + idx));
                asm("" : "+x"(vv));
            }
            _mm256_storeu_ps(vDst + idx, vv);
            const __m256 sq = _mm256_mul_ps(vv, vv);
            _mm256_store_ps(partials + l, _mm256_add_ps(_mm256_load_ps(partials + l), sq));
        }
        for (; l < rem; ++l) {
            const LongType idx = base + l;
            float vv = x[idx] + s[idx];
            asm("" : "+x"(vv));
            if (b != nullptr) {
                vv = vv + b[idx];
                asm("" : "+x"(vv));
            }
            vDst[idx] = vv;
            partials[l] = partials[l] + (vv * vv);
        }
    }
    return rmsNormFinishPartialsAvx2_(partials, lanes, group);
}

// Non-temporal hiddenOut streaming variant for large prefill tensors: writes v = x + s (+ b) into
// the hot L1d row buffer `vTmp` (immediately consumed by rmsNormScaleStoreAvx2_) while streaming v
// directly to `hDst` via _mm256_stream_ps (avoiding write-allocate DRAM reads on hiddenOut).
// Caller must issue _mm_sfence() after finishing its row range.
static __attribute__((target("avx2,f16c"))) float skipRmsNormAddSumSqF32StreamHAvx2_(
    const float* x, const float* s, const float* b, float* vTmp, float* hDst, LongType rowLen, int lanes, int group) {
    alignas(32) float partials[kRowBlockFoldMaxLanes];
    const bool alignedH = ((reinterpret_cast<uintptr_t>(hDst) & 31u) == 0u);
    LongType base = 0;
    if (rowLen >= lanes) {
        for (int l = 0; l < lanes; l += 8) {
            __m256 vv = _mm256_add_ps(_mm256_loadu_ps(x + l), _mm256_loadu_ps(s + l));
            asm("" : "+x"(vv));
            if (b != nullptr) {
                vv = _mm256_add_ps(vv, _mm256_loadu_ps(b + l));
                asm("" : "+x"(vv));
            }
            _mm256_storeu_ps(vTmp + l, vv);
            if (alignedH) _mm256_stream_ps(hDst + l, vv);
            else _mm256_storeu_ps(hDst + l, vv);
            _mm256_store_ps(partials + l, _mm256_mul_ps(vv, vv));
        }
        base = lanes;
    } else {
        const __m256 zero = _mm256_setzero_ps();
        for (int l = 0; l < lanes; l += 8) _mm256_store_ps(partials + l, zero);
    }
    for (; base + lanes <= rowLen; base += lanes) {
        for (int l = 0; l < lanes; l += 8) {
            const LongType idx = base + l;
            __m256 vv = _mm256_add_ps(_mm256_loadu_ps(x + idx), _mm256_loadu_ps(s + idx));
            asm("" : "+x"(vv));
            if (b != nullptr) {
                vv = _mm256_add_ps(vv, _mm256_loadu_ps(b + idx));
                asm("" : "+x"(vv));
            }
            _mm256_storeu_ps(vTmp + idx, vv);
            if (alignedH) _mm256_stream_ps(hDst + idx, vv);
            else _mm256_storeu_ps(hDst + idx, vv);
            const __m256 sq = _mm256_mul_ps(vv, vv);
            _mm256_store_ps(partials + l, _mm256_add_ps(_mm256_load_ps(partials + l), sq));
        }
    }
    const int rem = static_cast<int>(rowLen - base);
    if (rem > 0) {
        int l = 0;
        for (; l + 8 <= rem; l += 8) {
            const LongType idx = base + l;
            __m256 vv = _mm256_add_ps(_mm256_loadu_ps(x + idx), _mm256_loadu_ps(s + idx));
            asm("" : "+x"(vv));
            if (b != nullptr) {
                vv = _mm256_add_ps(vv, _mm256_loadu_ps(b + idx));
                asm("" : "+x"(vv));
            }
            _mm256_storeu_ps(vTmp + idx, vv);
            if (alignedH) _mm256_stream_ps(hDst + idx, vv);
            else _mm256_storeu_ps(hDst + idx, vv);
            const __m256 sq = _mm256_mul_ps(vv, vv);
            _mm256_store_ps(partials + l, _mm256_add_ps(_mm256_load_ps(partials + l), sq));
        }
        for (; l < rem; ++l) {
            const LongType idx = base + l;
            float vv = x[idx] + s[idx];
            asm("" : "+x"(vv));
            if (b != nullptr) {
                vv = vv + b[idx];
                asm("" : "+x"(vv));
            }
            vTmp[idx] = vv;
            hDst[idx] = vv;
            partials[l] = partials[l] + (vv * vv);
        }
    }
    return rmsNormFinishPartialsAvx2_(partials, lanes, group);
}
#endif

template <typename T, typename G>
static void skipRmsNorm_(NDArray* input, NDArray* skip, NDArray* gamma, NDArray* bias,
                         NDArray* output, NDArray* hiddenOut, double epsilon) {
    const LongType rowLen = input->sizeAt(-1);
    const LongType numRows = input->lengthOf() / rowLen;
    const LongType xs = input->strideAt(-1), ss = skip->strideAt(-1), zs = output->strideAt(-1);
    const LongType hs = hiddenOut != nullptr ? hiddenOut->strideAt(-1) : 1;
    const LongType gs = gamma->strideAt(0), bs = bias != nullptr ? bias->strideAt(0) : 1;
    const T* x = input->bufferAsT<T>();
    const T* s = skip->bufferAsT<T>();
    const T* b = bias != nullptr ? bias->bufferAsT<T>() : nullptr;
    const G* g = gamma->bufferAsT<G>();
    T* z = output->bufferAsT<T>();
    T* h = hiddenOut != nullptr ? hiddenOut->bufferAsT<T>() : nullptr;
    // promote_type3<T, G, T>: skip_rms_norm's gamma is param 1 (NormContract.cpp).
    using AccT = typename simdOps::AggregateType<typename math::promote_type3<T, G, T>::type>::type;
    const kernelspec::ReduceBlock block = kernelspec::resolveReduceBlock(kernelspec::rmsNormRowBlock(), rowLen);
    const LongType* inShape = input->shapeInfo();
    const LongType* skipShape = skip->shapeInfo();
    const LongType* outShape = output->shapeInfo();
    const LongType* hidShape = hiddenOut != nullptr ? hiddenOut->shapeInfo() : nullptr;
    auto isPackedC = [](const LongType* info) -> bool {
        if (info == nullptr) return true;
        const int r = shape::rank(info);
        LongType expected = 1;
        for (int d = r - 1; d >= 0; --d) {
            const LongType sz = shape::shapeOf(info)[d];
            if (sz > 1 && shape::stride(info)[d] != expected) return false;
            expected *= sz;
        }
        return true;
    };
    const bool simpleContigRows =
        (numRows == 1) || (isPackedC(inShape) && isPackedC(skipShape) && isPackedC(outShape) && isPackedC(hidShape));
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
    static const bool hasAvx2F16c = __builtin_cpu_supports("avx2") && cpuSupportsF16c();
    const bool useAvx2 = std::is_same<AccT, float>::value && hasAvx2F16c &&
                         xs == 1 && ss == 1 && zs == 1 && gs == 1 &&
                         (b == nullptr || bs == 1) && (h == nullptr || hs == 1) && rowLen <= 8192;
#elif defined(__aarch64__) || defined(_M_ARM64)
    const bool useNeon = std::is_same<AccT, float>::value && std::is_same<T, float>::value &&
                         xs == 1 && ss == 1 && zs == 1 && gs == 1 &&
                         (b == nullptr || bs == 1) && (h == nullptr || hs == 1) && rowLen <= 8192;
#else
    const bool useAvx2 = false;
#endif
    const bool hiddenNoAlias =
        h != nullptr &&
        hiddenOut->dataBuffer() != input->dataBuffer() &&
        hiddenOut->dataBuffer() != skip->dataBuffer() &&
        (bias == nullptr || hiddenOut->dataBuffer() != bias->dataBuffer());
    const bool streamHidden =
        std::is_same<T, float>::value && hiddenNoAlias &&
        hiddenOut->dataBuffer() != output->dataBuffer() &&
        (numRows * rowLen >= 524288);
    auto runRange = [&](LongType start, LongType stop, LongType increment) {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
        // Avoid probing a 32 KB stack frame on every single-row decode skip_rms_norm call:
        // when T == float and non-aliasing hiddenOut is bound (the LLM decode fast path), write v
        // directly into hiddenOut and fuse add + sum-of-squares in one pass (zero temp buffer).
        // For large prefill tensors (streamHidden), stream hiddenOut via NT stores while keeping v
        // hot in L1d (tlVBuf) for the immediate scale-store pass.
        const int blockLanes = block.lanes > 0 ? block.lanes : 1;
        const int blockGroup = block.group > 0 ? block.group : blockLanes;
        const bool blockAvx2 = (blockLanes >= 8 && (blockLanes & 7) == 0 && blockLanes <= kRowBlockFoldMaxLanes);
        thread_local std::vector<float> tlVBuf;
        float* vTmp = nullptr;
        if constexpr (std::is_same<AccT, float>::value) {
            if (useAvx2 && (streamHidden || !(std::is_same<T, float>::value && hiddenNoAlias && blockAvx2))) {
                if (tlVBuf.size() < static_cast<size_t>(rowLen)) tlVBuf.resize(static_cast<size_t>(rowLen));
                vTmp = tlVBuf.data();
            }
        }
        bool didStreamH = false;
#elif defined(__aarch64__) || defined(_M_ARM64)
        const int blockLanes = block.lanes > 0 ? block.lanes : 1;
        const int blockGroup = block.group > 0 ? block.group : blockLanes;
        const bool blockNeon = (blockLanes >= 4 && (blockLanes & 3) == 0 && blockLanes <= kRowBlockFoldMaxLanes);
        thread_local std::vector<float> tlVBuf;
        float* vTmp = nullptr;
        if constexpr (std::is_same<AccT, float>::value && std::is_same<T, float>::value) {
            if (useNeon && blockNeon && !hiddenNoAlias) {
                if (tlVBuf.size() < static_cast<size_t>(rowLen)) tlVBuf.resize(static_cast<size_t>(rowLen));
                vTmp = tlVBuf.data();
            }
        }
#endif
        for (LongType row = start; row < stop; row += increment) {
            const LongType xo = simpleContigRows ? (row * rowLen) : rmsRowOffset(row, inShape);
            const LongType so = simpleContigRows ? (row * rowLen) : rmsRowOffset(row, skipShape);
            const LongType zo = simpleContigRows ? (row * rowLen) : rmsRowOffset(row, outShape);
            const LongType ho = h != nullptr ? (simpleContigRows ? (row * rowLen) : rmsRowOffset(row, hidShape)) : 0;
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
            if constexpr (std::is_same<AccT, float>::value) {
                if (useAvx2) {
                    if constexpr (std::is_same<T, float>::value) {
                        if (blockAvx2) {
                            if (streamHidden) {
                                const float sumSq = skipRmsNormAddSumSqF32StreamHAvx2_(
                                    x + xo, s + so, b, vTmp, h + ho, rowLen, blockLanes, blockGroup);
                                didStreamH = true;
                                const float inv = 1.0f / math::sd_sqrt<float, float>(
                                    sumSq / static_cast<float>(rowLen) + static_cast<float>(epsilon));
                                rmsNormScaleStoreAvx2_<G, T>(vTmp, g, z + zo, rowLen, inv);
                                continue;
                            }
                            float* vDst = hiddenNoAlias ? (h + ho) : vTmp;
                            const float sumSq =
                                skipRmsNormAddSumSqF32Avx2_(x + xo, s + so, b, vDst, rowLen, blockLanes, blockGroup);
                            if (h != nullptr && !hiddenNoAlias) {
                                std::memcpy(h + ho, vDst, static_cast<size_t>(rowLen) * sizeof(float));
                            }
                            const float inv = 1.0f / math::sd_sqrt<float, float>(sumSq / static_cast<float>(rowLen) +
                                                                                 static_cast<float>(epsilon));
                            rmsNormScaleStoreAvx2_<G, T>(vDst, g, z + zo, rowLen, inv);
                            continue;
                        }
                    }
                    skipRmsNormAddAvx2_<T>(x + xo, s + so, b, vTmp, h != nullptr ? (h + ho) : nullptr, rowLen);
                    const float sumSq = blockAvx2
                        ? rmsNormRowBlockSumSqAvx2_(vTmp, rowLen, blockLanes, blockGroup)
                        : rowBlockFold<float>(rowLen, block, [&](LongType i) {
                              const float v = vTmp[i];
                              return v * v;
                          });
                    const float inv = 1.0f / math::sd_sqrt<float, float>(sumSq / static_cast<float>(rowLen) +
                                                                         static_cast<float>(epsilon));
                    rmsNormScaleStoreAvx2_<G, T>(vTmp, g, z + zo, rowLen, inv);
                    continue;
                }
            }
#elif defined(__aarch64__) || defined(_M_ARM64)
            if constexpr (std::is_same<AccT, float>::value && std::is_same<T, float>::value) {
                if (useNeon && blockNeon) {
                    float* vDst = hiddenNoAlias ? (h + ho) : vTmp;
                    const float sumSq =
                        skipRmsNormAddSumSqF32Neon_(x + xo, s + so, b, vDst, rowLen, blockLanes, blockGroup);
                    if (h != nullptr && !hiddenNoAlias) {
                        std::memcpy(h + ho, vDst, static_cast<size_t>(rowLen) * sizeof(float));
                    }
                    const float inv = 1.0f / math::sd_sqrt<float, float>(sumSq / static_cast<float>(rowLen) +
                                                                         static_cast<float>(epsilon));
                    rmsNormScaleStoreNeon_<G, T>(vDst, g, z + zo, rowLen, inv);
                    continue;
                }
            }
#endif
            const AccT sumSq = rowBlockFold<AccT>(rowLen, block, [&](LongType i) {
                AccT v = static_cast<AccT>(x[xo + i * xs]) + static_cast<AccT>(s[so + i * ss]);
                if (b != nullptr) v += static_cast<AccT>(b[i * bs]);
                return v * v;
            });
            const AccT inv = AccT(1) / math::sd_sqrt<AccT, AccT>(sumSq / AccT(rowLen) + AccT(epsilon));
            for (LongType i = 0; i < rowLen; ++i) {
                AccT v = static_cast<AccT>(x[xo + i * xs]) + static_cast<AccT>(s[so + i * ss]);
                if (b != nullptr) v += static_cast<AccT>(b[i * bs]);
                z[zo + i * zs] = static_cast<T>(v * inv * static_cast<AccT>(g[i * gs]));
                if (h != nullptr) h[ho + i * hs] = static_cast<T>(v);
            }
        }
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
        if (didStreamH) _mm_sfence();
#endif
    };
    if (numRows <= 1 || numRows * rowLen < 2048) {
        runRange(0, numRows, 1);
    } else if (numRows * rowLen <= 65536) {
        const int numTasks = static_cast<int>(std::min<LongType>(8, numRows));
        struct SpinCtx {
            decltype(runRange)* fn;
            LongType numRows;
            int numTasks;
        } ctx{&runRange, numRows, numTasks};
        auto spinFn = +[](int taskId, void* raw) {
            auto* c = static_cast<SpinCtx*>(raw);
            const LongType r0 = (static_cast<LongType>(taskId) * c->numRows) / c->numTasks;
            const LongType r1 = (static_cast<LongType>(taskId + 1) * c->numRows) / c->numTasks;
            if (r0 < r1) (*c->fn)(r0, r1, 1);
        };
        if (!sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) {
            if (numRows * rowLen <= 16384) {
                runRange(0, numRows, 1);
            } else {
                auto func = PRAGMA_THREADS_FOR { runRange(start, stop, increment); };
                samediff::Threads::parallel_tad(func, 0, numRows);
            }
        }
    } else {
        const LongType physThreads = std::min<LongType>(
            16, std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));
        const int nW = static_cast<int>(std::min<LongType>(physThreads, numRows));
        bool ranSpin = false;
        if (nW >= 2 && nW <= sd::detail::cpuWideSpinPoolMaxThreads()) {
            struct SkipRmsWideCtx {
                decltype(&runRange) fn;
                LongType numRows;
                int workers;
            } sctx{&runRange, numRows, nW};
            auto spinFn = +[](int tid, void* raw) {
                auto* c = static_cast<SkipRmsWideCtx*>(raw);
                const LongType r0 = (static_cast<LongType>(tid) * c->numRows) / c->workers;
                const LongType r1 = (static_cast<LongType>(tid + 1) * c->numRows) / c->workers;
                if (r0 < r1) (*c->fn)(r0, r1, 1);
            };
            ranSpin = sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &sctx);
        }
        if (!ranSpin) {
            auto func = PRAGMA_THREADS_FOR { runRange(start, stop, increment); };
            samediff::Threads::parallel_tad(func, 0, numRows, 1, physThreads);
        }
    }
}

void skipRmsNorm(LaunchContext* context, NDArray* input, NDArray* skip, NDArray* gamma,
                 NDArray* bias, NDArray* output, NDArray* hiddenOut, double epsilon) {
    if (input->isEmpty()) return;
#if defined(SD_CUDA) || defined(SD_VULKAN)
    NDArray::preparePrimaryUse({output, hiddenOut}, {input, skip, gamma, bias});
#endif
    BUILD_DOUBLE_SELECTOR(input->dataType(), gamma->dataType(), skipRmsNorm_,
                          (input, skip, gamma, bias, output, hiddenOut, epsilon),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES);
#if defined(SD_CUDA) || defined(SD_VULKAN)
    NDArray::registerPrimaryUse({output, hiddenOut}, {input, skip, gamma, bias});
#endif
}
#endif

#if NOT_EXCLUDED(OP_rms_norm)
template <typename T, typename G, typename OutT>
static void rmsNormGated_(NDArray* input, NDArray* gamma, NDArray* gate, NDArray* output,
                          double epsilon, int gateAct) {
    if (input->isEmpty()) return;
    const LongType rowLen = input->sizeAt(-1);
    const LongType numRows = input->lengthOf() / rowLen;
    const LongType xs = input->strideAt(-1);
    const LongType gates = gate->strideAt(-1);
    const LongType outs = output->strideAt(-1);
    const LongType gs = gamma != nullptr ? gamma->strideAt(0) : 1;
    const T* x = input->bufferAsT<T>();
    const G* g = gamma != nullptr ? gamma->bufferAsT<G>() : nullptr;
    const T* z = gate->bufferAsT<T>();
    OutT* out = output->bufferAsT<OutT>();
    using AccT = typename simdOps::AggregateType<typename math::promote_type3<T, G, OutT>::type>::type;
    const LongType* xShape = input->shapeInfo();
    const LongType* zShape = gate->shapeInfo();
    const LongType* oShape = output->shapeInfo();
    const bool simpleRows = (numRows == 1) ||
                            (input->ordering() == 'c' && gate->ordering() == 'c' && output->ordering() == 'c' &&
                             shape::strideDescendingCAscendingF(const_cast<LongType*>(xShape)) &&
                             shape::strideDescendingCAscendingF(const_cast<LongType*>(zShape)) &&
                             shape::strideDescendingCAscendingF(const_cast<LongType*>(oShape)));
    auto func = PRAGMA_THREADS_FOR {
        for (auto row = start; row < stop; row += increment) {
            const LongType xo = simpleRows ? (row * rowLen) : rmsRowOffset(row, xShape);
            const LongType zo = simpleRows ? (row * rowLen) : rmsRowOffset(row, zShape);
            const LongType oo = simpleRows ? (row * rowLen) : rmsRowOffset(row, oShape);
            AccT sumSq = static_cast<AccT>(0);
            for (LongType i = 0; i < rowLen; ++i) {
                const AccT v = static_cast<AccT>(x[xo + i * xs]);
                sumSq += v * v;
            }
            const AccT invRms = static_cast<AccT>(1) /
                                math::sd_sqrt<AccT, AccT>(sumSq / static_cast<AccT>(rowLen) +
                                                          static_cast<AccT>(epsilon));
            for (LongType i = 0; i < rowLen; ++i) {
                const AccT xv = static_cast<AccT>(x[xo + i * xs]);
                const AccT gv = g != nullptr ? static_cast<AccT>(g[i * gs]) : static_cast<AccT>(1);
                const AccT zv = static_cast<AccT>(z[zo + i * gates]);
                const AccT sig = static_cast<AccT>(1) / (static_cast<AccT>(1) + math::sd_exp<AccT, AccT>(-zv));
                const AccT act = gateAct == 1 ? (zv * sig) : sig;
                out[oo + i * outs] = static_cast<OutT>((xv * invRms * gv) * act);
            }
        }
    };
    if (numRows <= 1 || numRows * rowLen < 2048) {
        func(0, 0, numRows, 1);
    } else {
        samediff::Threads::parallel_tad(func, 0, numRows);
    }
}

void rmsNormGated(LaunchContext* context, NDArray* input, NDArray* gamma, NDArray* gate,
                  NDArray* output, double epsilon, int gateAct) {
    if (input->isEmpty()) return;
    (void)context;
#if defined(SD_CUDA) || defined(SD_VULKAN)
    NDArray::preparePrimaryUse({output}, {input, gamma, gate});
#endif
    const auto gammaType = gamma != nullptr ? gamma->dataType() : input->dataType();
    BUILD_TRIPLE_SELECTOR(input->dataType(), gammaType, output->dataType(), rmsNormGated_,
                          (input, gamma, gate, output, epsilon, gateAct),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);
#if defined(SD_CUDA) || defined(SD_VULKAN)
    NDArray::registerPrimaryUse({output}, {input, gamma, gate});
#endif
}
#endif

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
