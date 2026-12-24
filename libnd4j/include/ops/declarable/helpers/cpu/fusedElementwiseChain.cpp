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

//
// @author Adam Gibson
//
// CPU implementation of the fused element-wise chain kernel.
//

#include <execution/Threads.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/fusedElementwiseChain.h>
#include <ops/declarable/helpers/fusedElementwiseChainMath.h>
#include <system/Environment.h>
#include <algorithm>
#include <cstdint>
#include <thread>
#include <type_traits>
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

#if NOT_EXCLUDED(OP_fused_elementwise_chain)
namespace sd {
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {
template <typename Fn>
static void fusedChainRunSpinOrParallel_(LongType length, Fn&& fn) {
  if (length <= 0) return;
#if defined(__aarch64__)
  constexpr LongType kInlineThreshold = 32768;
#else
  constexpr LongType kInlineThreshold = 4096;
#endif
  if (length <= kInlineThreshold) {
    fn(0, length);
    return;
  }
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  int physMax = std::min(16, envMax);
#if defined(__aarch64__)
  // On <=4-core single-cluster ARM64 (e.g. Raspberry Pi 4B), memory-bandwidth-bound elementwise
  // chains saturate LPDDR4 at 2 threads; 4 threads only add barrier & CFS preemption contention.
  static const bool kSmallArmCluster = (std::thread::hardware_concurrency() <= 4);
  if (kSmallArmCluster) {
    physMax = std::min(physMax, 2);
  }
#endif
  if (physMax <= 1) {
    fn(0, length);
    return;
  }
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    LongType total;
    int workers;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->total / c->workers;
    const LongType rem = c->total % c->workers;
    const LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (length <= 131072) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {length, static_cast<LongType>(cap), std::max<LongType>(2, length / 4096)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, length, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {length, static_cast<LongType>(cap), std::max<LongType>(2, length / 16384)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, length, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, length, 1, std::min<LongType>(length, physMax));
}

static SD_INLINE bool fusedChainHasTranscendental_(const int* codes, int numOps) {
  for (int m = 0; m < numOps; ++m) {
    switch (codes[m]) {
      case FUSED_ERF:
      case FUSED_ERFC:
      case FUSED_SIN:
      case FUSED_COS:
      case FUSED_EXP:
      case FUSED_LOG:
      case FUSED_LOG1P:
      case FUSED_TANH:
      case FUSED_SIGMOID:
      case FUSED_GELU:
      case FUSED_SWISH:
      case FUSED_SILU:
      case FUSED_MISH:
      case FUSED_ELU:
      case FUSED_SELU:
      case FUSED_SOFTPLUS:
      case FUSED_ATAN2:
        return true;
      default:
        break;
    }
  }
  return false;
}

template <typename Fn>
static void fusedChainRunRowRange_(LongType numRows, LongType totalElems, bool hasTranscendental, Fn&& runRows,
                                   LongType minElemsOverride = 0) {
  const LongType inlineThresh = minElemsOverride > 0 ? minElemsOverride : (hasTranscendental ? 4096 : 16384);
  if (totalElems <= inlineThresh || numRows <= 1) {
    runRows(0, numRows);
    return;
  }
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  int physMax = std::min(16, envMax);
#if defined(__aarch64__)
  static const bool kSmallArmCluster = (std::thread::hardware_concurrency() <= 4);
  if (kSmallArmCluster) physMax = std::min(physMax, 2);
#endif
  const bool useWide = (totalElems > 131072) || (hasTranscendental && totalElems >= 16384);
  const int cap = useWide
                      ? std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()))
                      : std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
  const LongType minElemsPerWorker =
      minElemsOverride > 0 ? minElemsOverride : (hasTranscendental ? 2048 : 16384);
  const int workers = static_cast<int>(std::min<LongType>(
      {numRows, static_cast<LongType>(cap), std::max<LongType>(2, totalElems / minElemsPerWorker)}));
  using FnT = typename std::remove_reference<Fn>::type;
  struct RowSpinCtx {
    FnT* fn;
    LongType total;
    int workers;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const RowSpinCtx*>(raw);
    const LongType base = c->total / c->workers;
    const LongType rem = c->total % c->workers;
    const LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  bool ranSpin = false;
  if (workers > 1) {
    RowSpinCtx ctx{&runRows, numRows, workers};
    ranSpin = useWide
                  ? sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)
                  : sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx);
  }
  if (!ranSpin) {
    auto work = PRAGMA_THREADS_FOR { runRows(start, stop); };
    samediff::Threads::parallel_for(work, 0, numRows, 1, std::min<LongType>(numRows, physMax));
  }
}

enum FusedChainSecKind : uint8_t {
  SEC_NONE = 0,
  SEC_FULL_DENSE,
  SEC_SAME_STRIDE,
  SEC_ROW_BCAST,
  SEC_OUTER_BCAST
};

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static SD_INLINE __attribute__((target("avx2"))) void fusedChainTranspose8x8RegsAvx2F32_(
    const float* src, LongType colStride, __m256 out[8]) {
  const __m256 r0 = _mm256_loadu_ps(src + 0 * colStride);
  const __m256 r1 = _mm256_loadu_ps(src + 1 * colStride);
  const __m256 r2 = _mm256_loadu_ps(src + 2 * colStride);
  const __m256 r3 = _mm256_loadu_ps(src + 3 * colStride);
  const __m256 r4 = _mm256_loadu_ps(src + 4 * colStride);
  const __m256 r5 = _mm256_loadu_ps(src + 5 * colStride);
  const __m256 r6 = _mm256_loadu_ps(src + 6 * colStride);
  const __m256 r7 = _mm256_loadu_ps(src + 7 * colStride);
  const __m256 t0 = _mm256_unpacklo_ps(r0, r1);
  const __m256 t1 = _mm256_unpackhi_ps(r0, r1);
  const __m256 t2 = _mm256_unpacklo_ps(r2, r3);
  const __m256 t3 = _mm256_unpackhi_ps(r2, r3);
  const __m256 t4 = _mm256_unpacklo_ps(r4, r5);
  const __m256 t5 = _mm256_unpackhi_ps(r4, r5);
  const __m256 t6 = _mm256_unpacklo_ps(r6, r7);
  const __m256 t7 = _mm256_unpackhi_ps(r6, r7);
  const __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
  const __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
  const __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
  const __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
  const __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
  const __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
  const __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
  const __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));
  out[0] = _mm256_permute2f128_ps(s0, s4, 0x20);
  out[1] = _mm256_permute2f128_ps(s1, s5, 0x20);
  out[2] = _mm256_permute2f128_ps(s2, s6, 0x20);
  out[3] = _mm256_permute2f128_ps(s3, s7, 0x20);
  out[4] = _mm256_permute2f128_ps(s0, s4, 0x31);
  out[5] = _mm256_permute2f128_ps(s1, s5, 0x31);
  out[6] = _mm256_permute2f128_ps(s2, s6, 0x31);
  out[7] = _mm256_permute2f128_ps(s3, s7, 0x31);
}

static SD_INLINE __attribute__((target("avx2"))) void fusedChainTranspose8x8LoadAvx2F32_(
    const float* src, LongType colStride, float dst[8][8]) {
  __m256 out[8];
  fusedChainTranspose8x8RegsAvx2F32_(src, colStride, out);
  for (int kr = 0; kr < 8; ++kr) _mm256_store_ps(dst[kr], out[kr]);
}
#elif defined(__aarch64__)
static SD_INLINE void fusedChainTranspose4x4RegsNeonF32_(const float* src, LongType colStride, float32x4_t out[4]) {
  const float32x4_t r0 = vld1q_f32(src + 0 * colStride);
  const float32x4_t r1 = vld1q_f32(src + 1 * colStride);
  const float32x4_t r2 = vld1q_f32(src + 2 * colStride);
  const float32x4_t r3 = vld1q_f32(src + 3 * colStride);
  const float32x4_t t0 = vtrn1q_f32(r0, r1);
  const float32x4_t t1 = vtrn2q_f32(r0, r1);
  const float32x4_t t2 = vtrn1q_f32(r2, r3);
  const float32x4_t t3 = vtrn2q_f32(r2, r3);
  out[0] = vcombine_f32(vget_low_f32(t0), vget_low_f32(t2));
  out[1] = vcombine_f32(vget_low_f32(t1), vget_low_f32(t3));
  out[2] = vcombine_f32(vget_high_f32(t0), vget_high_f32(t2));
  out[3] = vcombine_f32(vget_high_f32(t1), vget_high_f32(t3));
}

static SD_INLINE void fusedChainTranspose4x4LoadNeonF32_(const float* src, LongType colStride, float dst[4][4]) {
  float32x4_t out[4];
  fusedChainTranspose4x4RegsNeonF32_(src, colStride, out);
  for (int kr = 0; kr < 4; ++kr) vst1q_f32(dst[kr], out[kr]);
}
#endif
}  // namespace

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static bool fusedChainHasAvx2_() {
  static const bool supported = __builtin_cpu_supports("avx2");
  return supported;
}

static bool fusedChainHasAvx2Fma_() {
  static const bool supported = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  return supported;
}

static bool fusedChainOpSupportedAvx2F32_(int code) {
  switch (code) {
    case FUSED_ADD:
    case FUSED_SUB:
    case FUSED_MUL:
    case FUSED_DIV:
    case FUSED_REVERSE_SUB:
    case FUSED_REVERSE_DIV:
    case FUSED_SQUARED_SUB:
    case FUSED_NEG:
    case FUSED_ABS:
    case FUSED_SQUARE:
    case FUSED_SQRT:
    case FUSED_RECIPROCAL:
    case FUSED_RELU:
    case FUSED_RELU6:
    case FUSED_LEAKY_RELU:
    case FUSED_CLIP:
    case FUSED_EXP:
    case FUSED_TANH:
    case FUSED_SIGMOID:
    case FUSED_GELU:
    case FUSED_SILU:
    case FUSED_SWISH:
    case FUSED_RSQRT:
    case FUSED_ERF:
    case FUSED_ERFC:
    case FUSED_SIN:
    case FUSED_COS:
    case FUSED_CEIL:
    case FUSED_FLOOR:
    case FUSED_ROUND:
      return true;
    default:
      return false;
  }
}

template <bool IsCos, bool ReturnSquare>
static __attribute__((noinline, target("avx2"))) __m256 fusedChainSinCosHuge8Avx2F32_(__m256 x) {
  alignas(32) float inArr[8];
  alignas(32) float outArr[8];
  _mm256_store_ps(inArr, x);
  for (int k = 0; k < 8; ++k) {
    const float v = IsCos ? std::cos(inArr[k]) : std::sin(inArr[k]);
    outArr[k] = ReturnSquare ? (v * v) : v;
  }
  return _mm256_load_ps(outArr);
}

template <bool IsCos, bool ReturnSquare>
static __attribute__((noinline, target("avx2"))) __m256 fusedChainSinCosSlow8Avx2F32_(__m256 x) {
  const __m256 vSignMask = _mm256_set1_ps(-0.0f);
  const __m256 absX = _mm256_andnot_ps(vSignMask, x);
  if (__builtin_expect(_mm256_movemask_ps(_mm256_cmp_ps(absX, _mm256_set1_ps(1.0e7f), _CMP_NLE_UQ)) != 0, 0)) {
    return fusedChainSinCosHuge8Avx2F32_<IsCos, ReturnSquare>(x);
  }
  const __m256d xLo = _mm256_cvtps_pd(_mm256_castps256_ps128(x));
  const __m256d xHi = _mm256_cvtps_pd(_mm256_extractf128_ps(x, 1));
  const __m256d v2OverPiD = _mm256_set1_pd(0.636619772367581343075535053490057448);
  const __m256d yLo = _mm256_round_pd(_mm256_mul_pd(xLo, v2OverPiD), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256d yHi = _mm256_round_pd(_mm256_mul_pd(xHi, v2OverPiD), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  // 29-bit hi constant makes y*pi2HiD exact without FMA for |y| < 2^23 (|x| <= 1e7).
  const __m256d pi2HiD = _mm256_set1_pd(1.57079632580280303955078125);
  const __m256d pi2LoD = _mm256_set1_pd(9.9209357968054044e-10);
  const __m256d rLo = _mm256_sub_pd(_mm256_sub_pd(xLo, _mm256_mul_pd(yLo, pi2HiD)), _mm256_mul_pd(yLo, pi2LoD));
  const __m256d rHi = _mm256_sub_pd(_mm256_sub_pd(xHi, _mm256_mul_pd(yHi, pi2HiD)), _mm256_mul_pd(yHi, pi2LoD));
  const __m256 r = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(rLo)), _mm256_cvtpd_ps(rHi), 1);
  __m256i q = _mm256_insertf128_si256(_mm256_castsi128_si256(_mm256_cvtpd_epi32(yLo)), _mm256_cvtpd_epi32(yHi), 1);
  if constexpr (IsCos) {
    q = _mm256_add_epi32(q, _mm256_set1_epi32(1));
  }
  const __m256 r2 = _mm256_mul_ps(r, r);
  __m256 sp = _mm256_set1_ps(-1.9515295891e-4f);
  sp = _mm256_add_ps(_mm256_mul_ps(sp, r2), _mm256_set1_ps(8.3321608736e-3f));
  sp = _mm256_add_ps(_mm256_mul_ps(sp, r2), _mm256_set1_ps(-1.6666654611e-1f));
  const __m256 sinR = _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(r, r2), sp), r);
  __m256 cp = _mm256_set1_ps(2.443315711809948e-5f);
  cp = _mm256_add_ps(_mm256_mul_ps(cp, r2), _mm256_set1_ps(-1.388731625493765e-3f));
  cp = _mm256_add_ps(_mm256_mul_ps(cp, r2), _mm256_set1_ps(4.166664568298827e-2f));
  const __m256 r4 = _mm256_mul_ps(r2, r2);
  const __m256 cosR = _mm256_add_ps(_mm256_mul_ps(r4, cp),
                                    _mm256_sub_ps(_mm256_set1_ps(1.0f), _mm256_mul_ps(_mm256_set1_ps(0.5f), r2)));
  const __m256 res = _mm256_blendv_ps(sinR, cosR, _mm256_castsi256_ps(_mm256_slli_epi32(q, 31)));
  if constexpr (ReturnSquare) {
    return _mm256_mul_ps(res, res);
  }
  const __m256i negBit = _mm256_slli_epi32(_mm256_and_si256(q, _mm256_set1_epi32(2)), 30);
  return _mm256_xor_ps(res, _mm256_castsi256_ps(negBit));
}

template <bool IsCos, bool ReturnSquare>
static SD_INLINE __attribute__((target("avx2"))) __m256 fusedChainSinCos8F32Avx2_(__m256 x) {
  const __m256 vSignMask = _mm256_set1_ps(-0.0f);
  const __m256 absX = _mm256_andnot_ps(vSignMask, x);
  // 4096.0f keeps |y| <= 2608 < 4096 so 11-bit dp1/dp2 products are exact without FMA.
  if (__builtin_expect(_mm256_movemask_ps(_mm256_cmp_ps(absX, _mm256_set1_ps(4096.0f), _CMP_NLE_UQ)) != 0, 0)) {
    return fusedChainSinCosSlow8Avx2F32_<IsCos, ReturnSquare>(x);
  }
  const __m256 v2OverPi = _mm256_set1_ps(0.636619772367581343075535f);
  const __m256 y = _mm256_round_ps(_mm256_mul_ps(x, v2OverPi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256i q = _mm256_cvtps_epi32(y);
  if constexpr (IsCos) {
    q = _mm256_add_epi32(q, _mm256_set1_epi32(1));
  }
  const __m256 dp1 = _mm256_set1_ps(1.5703125f);
  const __m256 dp2 = _mm256_set1_ps(4.837512969970703125e-4f);
  const __m256 dp3 = _mm256_set1_ps(7.549789948768648e-8f);
  __m256 r = _mm256_sub_ps(x, _mm256_mul_ps(y, dp1));
  r = _mm256_sub_ps(r, _mm256_mul_ps(y, dp2));
  r = _mm256_sub_ps(r, _mm256_mul_ps(y, dp3));
  const __m256 r2 = _mm256_mul_ps(r, r);
  __m256 sp = _mm256_set1_ps(-1.9515295891e-4f);
  sp = _mm256_add_ps(_mm256_mul_ps(sp, r2), _mm256_set1_ps(8.3321608736e-3f));
  sp = _mm256_add_ps(_mm256_mul_ps(sp, r2), _mm256_set1_ps(-1.6666654611e-1f));
  const __m256 sinR = _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(r, r2), sp), r);
  __m256 cp = _mm256_set1_ps(2.443315711809948e-5f);
  cp = _mm256_add_ps(_mm256_mul_ps(cp, r2), _mm256_set1_ps(-1.388731625493765e-3f));
  cp = _mm256_add_ps(_mm256_mul_ps(cp, r2), _mm256_set1_ps(4.166664568298827e-2f));
  const __m256 r4 = _mm256_mul_ps(r2, r2);
  const __m256 cosR = _mm256_add_ps(_mm256_mul_ps(r4, cp),
                                    _mm256_sub_ps(_mm256_set1_ps(1.0f), _mm256_mul_ps(_mm256_set1_ps(0.5f), r2)));
  const __m256 res = _mm256_blendv_ps(sinR, cosR, _mm256_castsi256_ps(_mm256_slli_epi32(q, 31)));
  if constexpr (ReturnSquare) {
    return _mm256_mul_ps(res, res);
  }
  const __m256i negBit = _mm256_slli_epi32(_mm256_and_si256(q, _mm256_set1_epi32(2)), 30);
  return _mm256_xor_ps(res, _mm256_castsi256_ps(negBit));
}

static SD_INLINE __attribute__((target("avx2"))) __m256 fusedChainSin8F32Avx2_(__m256 x) {
  return fusedChainSinCos8F32Avx2_<false, false>(x);
}

static SD_INLINE __attribute__((target("avx2"))) __m256 fusedChainCos8F32Avx2_(__m256 x) {
  return fusedChainSinCos8F32Avx2_<true, false>(x);
}

template <bool ReturnSquare>
static __attribute__((noinline, target("avx2,fma"))) void fusedChainSinLarge2x8Avx2Fma_(
    __m256 x0, __m256 x1, __m256& out0, __m256& out1) {
  const __m256 vSignMask = _mm256_set1_ps(-0.0f);
  const __m256 vHuge = _mm256_set1_ps(1.0e7f);
  const __m256 vBad = _mm256_or_ps(_mm256_cmp_ps(_mm256_andnot_ps(vSignMask, x0), vHuge, _CMP_NLE_UQ),
                                   _mm256_cmp_ps(_mm256_andnot_ps(vSignMask, x1), vHuge, _CMP_NLE_UQ));
  if (__builtin_expect(_mm256_movemask_ps(vBad) != 0, 0)) {
    out0 = fusedChainSinCosHuge8Avx2F32_<false, ReturnSquare>(x0);
    out1 = fusedChainSinCosHuge8Avx2F32_<false, ReturnSquare>(x1);
    return;
  }
  const __m256d v2OverPiD = _mm256_set1_pd(0.636619772367581343075535053490057448);
  const __m256d pi2HiD = _mm256_set1_pd(1.570796326734125614166259765625);
  const __m256d pi2LoD = _mm256_set1_pd(6.07710050650619224932e-11);
  const __m256d x0Lo = _mm256_cvtps_pd(_mm256_castps256_ps128(x0));
  const __m256d x0Hi = _mm256_cvtps_pd(_mm256_extractf128_ps(x0, 1));
  const __m256d x1Lo = _mm256_cvtps_pd(_mm256_castps256_ps128(x1));
  const __m256d x1Hi = _mm256_cvtps_pd(_mm256_extractf128_ps(x1, 1));
  const __m256d y0Lo = _mm256_round_pd(_mm256_mul_pd(x0Lo, v2OverPiD), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256d y0Hi = _mm256_round_pd(_mm256_mul_pd(x0Hi, v2OverPiD), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256d y1Lo = _mm256_round_pd(_mm256_mul_pd(x1Lo, v2OverPiD), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256d y1Hi = _mm256_round_pd(_mm256_mul_pd(x1Hi, v2OverPiD), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256d r0Lo = _mm256_fnmadd_pd(y0Lo, pi2LoD, _mm256_fnmadd_pd(y0Lo, pi2HiD, x0Lo));
  const __m256d r0Hi = _mm256_fnmadd_pd(y0Hi, pi2LoD, _mm256_fnmadd_pd(y0Hi, pi2HiD, x0Hi));
  const __m256d r1Lo = _mm256_fnmadd_pd(y1Lo, pi2LoD, _mm256_fnmadd_pd(y1Lo, pi2HiD, x1Lo));
  const __m256d r1Hi = _mm256_fnmadd_pd(y1Hi, pi2LoD, _mm256_fnmadd_pd(y1Hi, pi2HiD, x1Hi));
  const __m256 r0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(r0Lo)), _mm256_cvtpd_ps(r0Hi), 1);
  const __m256 r1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(r1Lo)), _mm256_cvtpd_ps(r1Hi), 1);
  const __m256i q0 =
      _mm256_insertf128_si256(_mm256_castsi128_si256(_mm256_cvtpd_epi32(y0Lo)), _mm256_cvtpd_epi32(y0Hi), 1);
  const __m256i q1 =
      _mm256_insertf128_si256(_mm256_castsi128_si256(_mm256_cvtpd_epi32(y1Lo)), _mm256_cvtpd_epi32(y1Hi), 1);
  const __m256 r2_0 = _mm256_mul_ps(r0, r0);
  const __m256 r2_1 = _mm256_mul_ps(r1, r1);
  const __m256 r4_0 = _mm256_mul_ps(r2_0, r2_0);
  const __m256 r4_1 = _mm256_mul_ps(r2_1, r2_1);
  const __m256 sc1 = _mm256_set1_ps(-1.6666654611e-1f);
  const __m256 sc2 = _mm256_set1_ps(8.3321608736e-3f);
  const __m256 sc3 = _mm256_set1_ps(-1.9515295891e-4f);
  const __m256 sp0 = _mm256_fmadd_ps(r4_0, sc3, _mm256_fmadd_ps(r2_0, sc2, sc1));
  const __m256 sp1 = _mm256_fmadd_ps(r4_1, sc3, _mm256_fmadd_ps(r2_1, sc2, sc1));
  const __m256 sinR0 = _mm256_fmadd_ps(_mm256_mul_ps(r0, r2_0), sp0, r0);
  const __m256 sinR1 = _mm256_fmadd_ps(_mm256_mul_ps(r1, r2_1), sp1, r1);
  const __m256 cc1 = _mm256_set1_ps(4.166664568298827e-2f);
  const __m256 cc2 = _mm256_set1_ps(-1.388731625493765e-3f);
  const __m256 cc3 = _mm256_set1_ps(2.443315711809948e-5f);
  const __m256 vHalf = _mm256_set1_ps(0.5f);
  const __m256 vOne = _mm256_set1_ps(1.0f);
  const __m256 cp0 = _mm256_fmadd_ps(r4_0, cc3, _mm256_fmadd_ps(r2_0, cc2, cc1));
  const __m256 cp1 = _mm256_fmadd_ps(r4_1, cc3, _mm256_fmadd_ps(r2_1, cc2, cc1));
  const __m256 cosR0 = _mm256_fmadd_ps(r4_0, cp0, _mm256_fnmadd_ps(vHalf, r2_0, vOne));
  const __m256 cosR1 = _mm256_fmadd_ps(r4_1, cp1, _mm256_fnmadd_ps(vHalf, r2_1, vOne));
  const __m256 res0 = _mm256_blendv_ps(sinR0, cosR0, _mm256_castsi256_ps(_mm256_slli_epi32(q0, 31)));
  const __m256 res1 = _mm256_blendv_ps(sinR1, cosR1, _mm256_castsi256_ps(_mm256_slli_epi32(q1, 31)));
  if constexpr (ReturnSquare) {
    out0 = _mm256_mul_ps(res0, res0);
    out1 = _mm256_mul_ps(res1, res1);
    return;
  }
  const __m256i vTwo = _mm256_set1_epi32(2);
  out0 = _mm256_xor_ps(res0, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(q0, vTwo), 30)));
  out1 = _mm256_xor_ps(res1, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(q1, vTwo), 30)));
}

template <bool ReturnSquare>
static SD_INLINE __attribute__((always_inline, target("avx2,fma"))) void fusedChainSinCore2x8Avx2Fma_(
    __m256 x0, __m256 x1, __m256& out0, __m256& out1) {
  const __m256 vSignMask = _mm256_set1_ps(-0.0f);
  const __m256 vLimit = _mm256_set1_ps(8192.0f);
  const __m256 vBad = _mm256_or_ps(_mm256_cmp_ps(_mm256_andnot_ps(vSignMask, x0), vLimit, _CMP_NLE_UQ),
                                   _mm256_cmp_ps(_mm256_andnot_ps(vSignMask, x1), vLimit, _CMP_NLE_UQ));
  if (__builtin_expect(_mm256_movemask_ps(vBad) != 0, 0)) {
    fusedChainSinLarge2x8Avx2Fma_<ReturnSquare>(x0, x1, out0, out1);
    return;
  }
  const __m256 v2OverPi = _mm256_set1_ps(0.636619772367581343075535f);
  const __m256 y0 = _mm256_round_ps(_mm256_mul_ps(x0, v2OverPi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256 y1 = _mm256_round_ps(_mm256_mul_ps(x1, v2OverPi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256i q0 = _mm256_cvtps_epi32(y0);
  const __m256i q1 = _mm256_cvtps_epi32(y1);
  const __m256 dp1 = _mm256_set1_ps(1.5703125f);
  const __m256 dp2 = _mm256_set1_ps(4.837512969970703125e-4f);
  const __m256 dp3 = _mm256_set1_ps(7.549789948768648e-8f);
  __m256 r0 = _mm256_fnmadd_ps(y0, dp1, x0);
  __m256 r1 = _mm256_fnmadd_ps(y1, dp1, x1);
  r0 = _mm256_fnmadd_ps(y0, dp2, r0);
  r1 = _mm256_fnmadd_ps(y1, dp2, r1);
  r0 = _mm256_fnmadd_ps(y0, dp3, r0);
  r1 = _mm256_fnmadd_ps(y1, dp3, r1);
  const __m256 r2_0 = _mm256_mul_ps(r0, r0);
  const __m256 r2_1 = _mm256_mul_ps(r1, r1);
  const __m256 r4_0 = _mm256_mul_ps(r2_0, r2_0);
  const __m256 r4_1 = _mm256_mul_ps(r2_1, r2_1);
  const __m256 sc1 = _mm256_set1_ps(-1.6666654611e-1f);
  const __m256 sc2 = _mm256_set1_ps(8.3321608736e-3f);
  const __m256 sc3 = _mm256_set1_ps(-1.9515295891e-4f);
  const __m256 sp0 = _mm256_fmadd_ps(r4_0, sc3, _mm256_fmadd_ps(r2_0, sc2, sc1));
  const __m256 sp1 = _mm256_fmadd_ps(r4_1, sc3, _mm256_fmadd_ps(r2_1, sc2, sc1));
  const __m256 sinR0 = _mm256_fmadd_ps(_mm256_mul_ps(r0, r2_0), sp0, r0);
  const __m256 sinR1 = _mm256_fmadd_ps(_mm256_mul_ps(r1, r2_1), sp1, r1);
  const __m256 cc1 = _mm256_set1_ps(4.166664568298827e-2f);
  const __m256 cc2 = _mm256_set1_ps(-1.388731625493765e-3f);
  const __m256 cc3 = _mm256_set1_ps(2.443315711809948e-5f);
  const __m256 vHalf = _mm256_set1_ps(0.5f);
  const __m256 vOne = _mm256_set1_ps(1.0f);
  const __m256 cp0 = _mm256_fmadd_ps(r4_0, cc3, _mm256_fmadd_ps(r2_0, cc2, cc1));
  const __m256 cp1 = _mm256_fmadd_ps(r4_1, cc3, _mm256_fmadd_ps(r2_1, cc2, cc1));
  const __m256 cosR0 = _mm256_fmadd_ps(r4_0, cp0, _mm256_fnmadd_ps(vHalf, r2_0, vOne));
  const __m256 cosR1 = _mm256_fmadd_ps(r4_1, cp1, _mm256_fnmadd_ps(vHalf, r2_1, vOne));
  const __m256 res0 = _mm256_blendv_ps(sinR0, cosR0, _mm256_castsi256_ps(_mm256_slli_epi32(q0, 31)));
  const __m256 res1 = _mm256_blendv_ps(sinR1, cosR1, _mm256_castsi256_ps(_mm256_slli_epi32(q1, 31)));
  if constexpr (ReturnSquare) {
    out0 = _mm256_mul_ps(res0, res0);
    out1 = _mm256_mul_ps(res1, res1);
    return;
  }
  const __m256i vTwo = _mm256_set1_epi32(2);
  out0 = _mm256_xor_ps(res0, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(q0, vTwo), 30)));
  out1 = _mm256_xor_ps(res1, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(q1, vTwo), 30)));
}

// Specialized zero-branch 2x8 AVX2+FMA Snake1D kernels:
//   mode 0: sin^2(alpha * x)
//   mode 1: sin^2(alpha * x) * scale
//   mode 2: sin^2(alpha * x) / scale
//   mode 3: sin^2(alpha * x) * scale + addSrc
//   mode 4: sin^2(alpha * x) / scale + addSrc
//   mode 5: sin^2(x)
static __attribute__((target("avx2,fma"))) void fusedChainSnakeRangeAvx2Fma_(
    const float* x, float* z, const float* addSrc, float alpha, float scale, int mode,
    LongType start, LongType stop) {
  const __m256 vAlpha = _mm256_set1_ps(alpha);
  const __m256 vScale = _mm256_set1_ps(scale);
  LongType i = start;
  if (mode == 0) {
    for (; i + 16 <= stop; i += 16) {
      __m256 r0, r1;
      fusedChainSinCore2x8Avx2Fma_<true>(
          _mm256_mul_ps(_mm256_loadu_ps(x + i), vAlpha),
          _mm256_mul_ps(_mm256_loadu_ps(x + i + 8), vAlpha), r0, r1);
      _mm256_storeu_ps(z + i, r0);
      _mm256_storeu_ps(z + i + 8, r1);
    }
    for (; i + 8 <= stop; i += 8) {
      _mm256_storeu_ps(z + i, fusedChainSinCos8F32Avx2_<false, true>(_mm256_mul_ps(_mm256_loadu_ps(x + i), vAlpha)));
    }
    for (; i < stop; ++i) {
      const float s = std::sin(x[i] * alpha);
      z[i] = s * s;
    }
    return;
  }
  if (mode == 1) {
    for (; i + 16 <= stop; i += 16) {
      __m256 r0, r1;
      fusedChainSinCore2x8Avx2Fma_<true>(
          _mm256_mul_ps(_mm256_loadu_ps(x + i), vAlpha),
          _mm256_mul_ps(_mm256_loadu_ps(x + i + 8), vAlpha), r0, r1);
      _mm256_storeu_ps(z + i, _mm256_mul_ps(r0, vScale));
      _mm256_storeu_ps(z + i + 8, _mm256_mul_ps(r1, vScale));
    }
    for (; i + 8 <= stop; i += 8) {
      const __m256 sq = fusedChainSinCos8F32Avx2_<false, true>(_mm256_mul_ps(_mm256_loadu_ps(x + i), vAlpha));
      _mm256_storeu_ps(z + i, _mm256_mul_ps(sq, vScale));
    }
    for (; i < stop; ++i) {
      const float s = std::sin(x[i] * alpha);
      z[i] = (s * s) * scale;
    }
    return;
  }
  if (mode == 2) {
    for (; i + 16 <= stop; i += 16) {
      __m256 r0, r1;
      fusedChainSinCore2x8Avx2Fma_<true>(
          _mm256_mul_ps(_mm256_loadu_ps(x + i), vAlpha),
          _mm256_mul_ps(_mm256_loadu_ps(x + i + 8), vAlpha), r0, r1);
      _mm256_storeu_ps(z + i, _mm256_div_ps(r0, vScale));
      _mm256_storeu_ps(z + i + 8, _mm256_div_ps(r1, vScale));
    }
    for (; i + 8 <= stop; i += 8) {
      const __m256 sq = fusedChainSinCos8F32Avx2_<false, true>(_mm256_mul_ps(_mm256_loadu_ps(x + i), vAlpha));
      _mm256_storeu_ps(z + i, _mm256_div_ps(sq, vScale));
    }
    for (; i < stop; ++i) {
      const float s = std::sin(x[i] * alpha);
      z[i] = (s * s) / scale;
    }
    return;
  }
  if (mode == 3) {
    for (; i + 16 <= stop; i += 16) {
      __m256 r0, r1;
      fusedChainSinCore2x8Avx2Fma_<true>(
          _mm256_mul_ps(_mm256_loadu_ps(x + i), vAlpha),
          _mm256_mul_ps(_mm256_loadu_ps(x + i + 8), vAlpha), r0, r1);
      _mm256_storeu_ps(z + i, _mm256_add_ps(_mm256_mul_ps(r0, vScale), _mm256_loadu_ps(addSrc + i)));
      _mm256_storeu_ps(z + i + 8, _mm256_add_ps(_mm256_mul_ps(r1, vScale), _mm256_loadu_ps(addSrc + i + 8)));
    }
    for (; i + 8 <= stop; i += 8) {
      const __m256 sq = fusedChainSinCos8F32Avx2_<false, true>(_mm256_mul_ps(_mm256_loadu_ps(x + i), vAlpha));
      _mm256_storeu_ps(z + i, _mm256_add_ps(_mm256_mul_ps(sq, vScale), _mm256_loadu_ps(addSrc + i)));
    }
    for (; i < stop; ++i) {
      const float s = std::sin(x[i] * alpha);
      z[i] = (s * s) * scale + addSrc[i];
    }
    return;
  }
  if (mode == 4) {
    for (; i + 16 <= stop; i += 16) {
      __m256 r0, r1;
      fusedChainSinCore2x8Avx2Fma_<true>(
          _mm256_mul_ps(_mm256_loadu_ps(x + i), vAlpha),
          _mm256_mul_ps(_mm256_loadu_ps(x + i + 8), vAlpha), r0, r1);
      _mm256_storeu_ps(z + i, _mm256_add_ps(_mm256_div_ps(r0, vScale), _mm256_loadu_ps(addSrc + i)));
      _mm256_storeu_ps(z + i + 8, _mm256_add_ps(_mm256_div_ps(r1, vScale), _mm256_loadu_ps(addSrc + i + 8)));
    }
    for (; i + 8 <= stop; i += 8) {
      const __m256 sq = fusedChainSinCos8F32Avx2_<false, true>(_mm256_mul_ps(_mm256_loadu_ps(x + i), vAlpha));
      _mm256_storeu_ps(z + i, _mm256_add_ps(_mm256_div_ps(sq, vScale), _mm256_loadu_ps(addSrc + i)));
    }
    for (; i < stop; ++i) {
      const float s = std::sin(x[i] * alpha);
      z[i] = (s * s) / scale + addSrc[i];
    }
    return;
  }
  for (; i + 16 <= stop; i += 16) {
    __m256 r0, r1;
    fusedChainSinCore2x8Avx2Fma_<true>(_mm256_loadu_ps(x + i), _mm256_loadu_ps(x + i + 8), r0, r1);
    _mm256_storeu_ps(z + i, r0);
    _mm256_storeu_ps(z + i + 8, r1);
  }
  for (; i + 8 <= stop; i += 8) {
    _mm256_storeu_ps(z + i, fusedChainSinCos8F32Avx2_<false, true>(_mm256_loadu_ps(x + i)));
  }
  for (; i < stop; ++i) {
    const float s = std::sin(x[i]);
    z[i] = s * s;
  }
}

// 0-ULP bit-exact 8-wide AVX2 roundf (ties away from zero, matching std::roundf / p_round<float>).
static SD_INLINE __attribute__((target("avx2"))) __m256 fusedChainRound8F32Avx2_(__m256 x) {
  const __m256 signMask = _mm256_set1_ps(-0.0f);
  const __m256 absMask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  const __m256 bigLimit = _mm256_set1_ps(8388608.0f);
  const __m256 half = _mm256_set1_ps(0.5f);
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 ax = _mm256_and_ps(x, absMask);
  const __m256 inRange = _mm256_cmp_ps(ax, bigLimit, _CMP_LT_OQ);
  const __m256 t = _mm256_round_ps(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
  const __m256 frac = _mm256_and_ps(_mm256_sub_ps(x, t), absMask);
  const __m256 geHalf = _mm256_cmp_ps(frac, half, _CMP_GE_OQ);
  const __m256 signedOne = _mm256_or_ps(one, _mm256_and_ps(x, signMask));
  const __m256 bumped = _mm256_add_ps(t, signedOne);
  const __m256 rounded = _mm256_blendv_ps(t, bumped, geHalf);
  return _mm256_blendv_ps(x, rounded, inRange);
}

// 0-ULP bit-exact 8-wide AVX2 erf/erfc wrappers (keeps surrounding chain ops + transpose in YMM registers).
static SD_INLINE __attribute__((target("avx2"))) __m256 fusedChainErf8F32Avx2_(__m256 x) {
  alignas(32) float buf[8];
  _mm256_store_ps(buf, x);
  for (int k = 0; k < 8; ++k) buf[k] = std::erff(buf[k]);
  return _mm256_load_ps(buf);
}

static SD_INLINE __attribute__((target("avx2"))) __m256 fusedChainErfc8F32Avx2_(__m256 x) {
  alignas(32) float buf[8];
  _mm256_store_ps(buf, x);
  for (int k = 0; k < 8; ++k) buf[k] = std::erfcf(buf[k]);
  return _mm256_load_ps(buf);
}

// 0-ULP bit-exact 8-wide AVX2 binary32 exp(x) matching ADR-0196 composeExpF32 (no FMA).
static SD_INLINE __attribute__((target("avx2"))) __m256 fusedChainExp8F32Avx2_(__m256 x) {
  const __m256i xb = _mm256_castps_si256(x);
  const __m256i signMask = _mm256_set1_epi32(static_cast<int32_t>(0x80000000u));
  const __m256i absMask = _mm256_set1_epi32(0x7fffffff);
  const __m256i infBits = _mm256_set1_epi32(0x7f800000);
  const __m256i absBits = _mm256_and_si256(xb, absMask);
  const __m256i signBits = _mm256_and_si256(xb, signMask);
  const __m256i absBias = _mm256_xor_si256(absBits, signMask);
  const __m256i isNan = _mm256_cmpgt_epi32(absBias, _mm256_xor_si256(infBits, signMask));
  const __m256i isNeg = _mm256_cmpeq_epi32(signBits, signMask);
  const __m256i isPos = _mm256_cmpeq_epi32(signBits, _mm256_setzero_si256());
  const __m256i isOverflow = _mm256_and_si256(
      isPos, _mm256_cmpgt_epi32(absBias, _mm256_set1_epi32(static_cast<int32_t>(0x42b17217u ^ 0x80000000u))));
  const __m256i isUnderflow = _mm256_and_si256(
      isNeg, _mm256_cmpgt_epi32(absBias, _mm256_set1_epi32(static_cast<int32_t>(0x42cff1b4u ^ 0x80000000u))));
  const __m256i isSpecial = _mm256_or_si256(isNan, _mm256_or_si256(isOverflow, isUnderflow));
  const __m256 xc = _mm256_blendv_ps(x, _mm256_setzero_ps(), _mm256_castsi256_ps(isSpecial));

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
  __m256 res = _mm256_mul_ps(_mm256_mul_ps(p, s1), s2);

  res = _mm256_blendv_ps(res, _mm256_setzero_ps(), _mm256_castsi256_ps(isUnderflow));
  res = _mm256_blendv_ps(res, _mm256_castsi256_ps(infBits), _mm256_castsi256_ps(isOverflow));
  res = _mm256_blendv_ps(res, x, _mm256_castsi256_ps(isNan));
  return res;
}

// 0-ULP bit-exact 8-wide AVX2 sd_exp<float, float>(x): clamps to [-88, 88] preserving NaN,
// then evaluates ADR-0196 composeExpF32 (no FMA).
static SD_INLINE __attribute__((target("avx2"))) __m256 fusedChainClampedExp8F32Avx2_(__m256 x) {
  const __m256 vMax = _mm256_set1_ps(88.0f);
  const __m256 vMin = _mm256_set1_ps(-88.0f);
  __m256 xc = _mm256_blendv_ps(x, vMax, _mm256_cmp_ps(x, vMax, _CMP_GT_OQ));
  xc = _mm256_blendv_ps(xc, vMin, _mm256_cmp_ps(xc, vMin, _CMP_LT_OQ));
  return fusedChainExp8F32Avx2_(xc);
}

// 0-ULP bit-exact 8-wide AVX2 sd_sigmoid<float, float>(x) = 1.0f / (1.0f + sd_exp<float, float>(-x)).
static SD_INLINE __attribute__((target("avx2"))) __m256 fusedChainSigmoid8F32Avx2_(__m256 x) {
  const __m256 vSignMask = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int32_t>(0x80000000u)));
  const __m256 vOne = _mm256_set1_ps(1.0f);
  const __m256 negX = _mm256_xor_ps(x, vSignMask);
  const __m256 e = fusedChainClampedExp8F32Avx2_(negX);
  return _mm256_div_ps(vOne, _mm256_add_ps(vOne, e));
}

// 0-ULP bit-exact 8-wide AVX2 binary32 tanh(x) matching ADR-0196 composeTanhF32 (LogarithmCompositions.h:592).
static SD_INLINE __attribute__((target("avx2"))) __m256 fusedChainTanh8F32Avx2_(__m256 x) {
  const __m256i xb = _mm256_castps_si256(x);
  const __m256i signMask = _mm256_set1_epi32(static_cast<int32_t>(0x80000000u));
  const __m256i absMask = _mm256_set1_epi32(0x7fffffff);
  const __m256i signBits = _mm256_and_si256(xb, signMask);
  const __m256i absBits = _mm256_and_si256(xb, absMask);
  const __m256 ax = _mm256_castsi256_ps(absBits);
  const __m256i absBias = _mm256_xor_si256(absBits, signMask);

  const __m256i isNan = _mm256_cmpgt_epi32(absBias, _mm256_set1_epi32(static_cast<int32_t>(0x7f800000u ^ 0x80000000u)));
  const __m256i isTiny = _mm256_cmpgt_epi32(_mm256_set1_epi32(static_cast<int32_t>(0x39800000u ^ 0x80000000u)), absBias);
  const __m256i isSmall = _mm256_cmpgt_epi32(_mm256_set1_epi32(static_cast<int32_t>(0x3f200000u ^ 0x80000000u)), absBias);
  const __m256i isLarge = _mm256_cmpgt_epi32(absBias, _mm256_set1_epi32(static_cast<int32_t>(0x41102cb3u ^ 0x80000000u)));

  __m256 tSmall = _mm256_setzero_ps();
  if (!_mm256_testz_si256(isSmall, isSmall)) {
    const __m256 axSmall = _mm256_blendv_ps(_mm256_setzero_ps(), ax, _mm256_castsi256_ps(isSmall));
    const __m256 x2 = _mm256_mul_ps(axSmall, axSmall);
    __m256 poly = _mm256_set1_ps(static_cast<float>(-443861162.0 / 1856156927625.0));
    poly = _mm256_add_ps(_mm256_mul_ps(poly, x2), _mm256_set1_ps(static_cast<float>(6404582.0 / 10854718875.0)));
    poly = _mm256_add_ps(_mm256_mul_ps(poly, x2), _mm256_set1_ps(static_cast<float>(-929569.0 / 638512875.0)));
    poly = _mm256_add_ps(_mm256_mul_ps(poly, x2), _mm256_set1_ps(static_cast<float>(21844.0 / 6081075.0)));
    poly = _mm256_add_ps(_mm256_mul_ps(poly, x2), _mm256_set1_ps(static_cast<float>(-1382.0 / 155925.0)));
    poly = _mm256_add_ps(_mm256_mul_ps(poly, x2), _mm256_set1_ps(static_cast<float>(62.0 / 2835.0)));
    poly = _mm256_add_ps(_mm256_mul_ps(poly, x2), _mm256_set1_ps(static_cast<float>(-17.0 / 315.0)));
    poly = _mm256_add_ps(_mm256_mul_ps(poly, x2), _mm256_set1_ps(static_cast<float>(2.0 / 15.0)));
    poly = _mm256_add_ps(_mm256_mul_ps(poly, x2), _mm256_set1_ps(static_cast<float>(-1.0 / 3.0)));
    tSmall = _mm256_add_ps(axSmall, _mm256_mul_ps(axSmall, _mm256_mul_ps(x2, poly)));
  }

  const __m256i isMid = _mm256_and_si256(
      _mm256_cmpgt_epi32(absBias, _mm256_set1_epi32(static_cast<int32_t>(0x3f1fffffu ^ 0x80000000u))),
      _mm256_cmpgt_epi32(_mm256_set1_epi32(static_cast<int32_t>(0x41102cb4u ^ 0x80000000u)), absBias));
  __m256 tMid = _mm256_setzero_ps();
  if (!_mm256_testz_si256(isMid, isMid)) {
    const __m256 vNeg2 = _mm256_set1_ps(-2.0f);
    const __m256 eArg = _mm256_blendv_ps(vNeg2, _mm256_mul_ps(vNeg2, ax), _mm256_castsi256_ps(isMid));
    const __m256 e = fusedChainExp8F32Avx2_(eArg);
    const __m256 vOne = _mm256_set1_ps(1.0f);
    tMid = _mm256_sub_ps(vOne, _mm256_div_ps(_mm256_add_ps(e, e), _mm256_add_ps(vOne, e)));
  }

  __m256 mag = _mm256_blendv_ps(_mm256_blendv_ps(tMid, _mm256_set1_ps(1.0f), _mm256_castsi256_ps(isLarge)),
                                tSmall, _mm256_castsi256_ps(isSmall));
  mag = _mm256_blendv_ps(mag, ax, _mm256_castsi256_ps(isTiny));
  const __m256 signedRes = _mm256_castsi256_ps(_mm256_or_si256(_mm256_castps_si256(mag), signBits));
  return _mm256_blendv_ps(signedRes, x, _mm256_castsi256_ps(isNan));
}

static __attribute__((target("avx2"))) void fusedChainLinearRangeAvx2F32_(
    const float* x, float* z, const int* codes, int numOps,
    const float* const* secondary, const bool* secondaryScalar,
    const bool* secondaryIsConst, const float* secondaryConstVal,
    float clipLow, float clipHigh, LongType start, LongType stop) {
  const __m256 vSignMask = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int32_t>(0x80000000u)));
  const __m256 vZero = _mm256_setzero_ps();
  const __m256 vOne = _mm256_set1_ps(1.0f);
  const __m256 vSix = _mm256_set1_ps(6.0f);
  const __m256 vClipLow = _mm256_set1_ps(clipLow);
  const __m256 vClipHigh = _mm256_set1_ps(clipHigh);
  __m256 scalarVec[FUSED_CHAIN_MAX_OPS];
  bool isScalarOp[FUSED_CHAIN_MAX_OPS];
  for (int m = 0; m < numOps; ++m) {
    if (secondary[m] != nullptr && secondaryScalar[m]) {
      scalarVec[m] = _mm256_set1_ps(secondary[m][0]);
      isScalarOp[m] = true;
    } else if (secondaryIsConst[m]) {
      scalarVec[m] = _mm256_set1_ps(secondaryConstVal[m]);
      isScalarOp[m] = true;
    } else {
      scalarVec[m] = _mm256_setzero_ps();
      isScalarOp[m] = false;
    }
  }

  // Specialized zero-branch loop for DynamicQuantizeLinear's hot divide(x, scalar) -> round chain.
  if (numOps == 2 && codes[0] == FUSED_DIV && isScalarOp[0] && codes[1] == FUSED_ROUND) {
    const __m256 vDiv = scalarVec[0];
    const float sDiv = (secondary[0] != nullptr) ? secondary[0][0] : secondaryConstVal[0];
    LongType i = start;
    for (; i + 16 <= stop; i += 16) {
      const __m256 r0 = fusedChainRound8F32Avx2_(_mm256_div_ps(_mm256_loadu_ps(x + i), vDiv));
      const __m256 r1 = fusedChainRound8F32Avx2_(_mm256_div_ps(_mm256_loadu_ps(x + i + 8), vDiv));
      _mm256_storeu_ps(z + i, r0);
      _mm256_storeu_ps(z + i + 8, r1);
    }
    for (; i + 8 <= stop; i += 8) {
      _mm256_storeu_ps(z + i, fusedChainRound8F32Avx2_(_mm256_div_ps(_mm256_loadu_ps(x + i), vDiv)));
    }
    for (; i < stop; ++i) z[i] = std::roundf(x[i] / sDiv);
    return;
  }

  // Specialized zero-branch AVX2+FMA Snake1D chains (Kokoro/BigVGAN hot path:
  // multiply(x, alpha) -> sin -> square [-> mul|div(scale) [-> add(y)]], or sin -> square).
  if (fusedChainHasAvx2Fma_()) {
    if (numOps == 3 && codes[0] == FUSED_MUL && isScalarOp[0] && codes[1] == FUSED_SIN && codes[2] == FUSED_SQUARE) {
      const float alpha = (secondary[0] != nullptr) ? secondary[0][0] : secondaryConstVal[0];
      fusedChainSnakeRangeAvx2Fma_(x, z, nullptr, alpha, 1.0f, 0, start, stop);
      return;
    }
    if (numOps == 4 && codes[0] == FUSED_MUL && isScalarOp[0] && codes[1] == FUSED_SIN && codes[2] == FUSED_SQUARE &&
        (codes[3] == FUSED_MUL || codes[3] == FUSED_DIV) && isScalarOp[3]) {
      const float alpha = (secondary[0] != nullptr) ? secondary[0][0] : secondaryConstVal[0];
      const float scale = (secondary[3] != nullptr) ? secondary[3][0] : secondaryConstVal[3];
      fusedChainSnakeRangeAvx2Fma_(x, z, nullptr, alpha, scale, codes[3] == FUSED_MUL ? 1 : 2, start, stop);
      return;
    }
    if (numOps == 5 && codes[0] == FUSED_MUL && isScalarOp[0] && codes[1] == FUSED_SIN && codes[2] == FUSED_SQUARE &&
        (codes[3] == FUSED_MUL || codes[3] == FUSED_DIV) && isScalarOp[3] &&
        codes[4] == FUSED_ADD && !isScalarOp[4] && secondary[4] != nullptr) {
      const float alpha = (secondary[0] != nullptr) ? secondary[0][0] : secondaryConstVal[0];
      const float scale = (secondary[3] != nullptr) ? secondary[3][0] : secondaryConstVal[3];
      fusedChainSnakeRangeAvx2Fma_(x, z, secondary[4], alpha, scale, codes[3] == FUSED_MUL ? 3 : 4, start, stop);
      return;
    }
    if (numOps == 2 && codes[0] == FUSED_SIN && codes[1] == FUSED_SQUARE) {
      fusedChainSnakeRangeAvx2Fma_(x, z, nullptr, 1.0f, 1.0f, 5, start, stop);
      return;
    }
  }

  LongType i = start;
  for (; i + 16 <= stop; i += 16) {
    __m256 v0 = _mm256_loadu_ps(x + i);
    __m256 v1 = _mm256_loadu_ps(x + i + 8);
    for (int m = 0; m < numOps; ++m) {
      __m256 s0, s1;
      if (isScalarOp[m]) {
        s0 = scalarVec[m];
        s1 = scalarVec[m];
      } else if (secondary[m] != nullptr) {
        s0 = _mm256_loadu_ps(secondary[m] + i);
        s1 = _mm256_loadu_ps(secondary[m] + i + 8);
      } else {
        s0 = vZero;
        s1 = vZero;
      }
      switch (codes[m]) {
        case FUSED_ADD:
          v0 = _mm256_add_ps(v0, s0);
          v1 = _mm256_add_ps(v1, s1);
          break;
        case FUSED_SUB:
          v0 = _mm256_sub_ps(v0, s0);
          v1 = _mm256_sub_ps(v1, s1);
          break;
        case FUSED_MUL:
          v0 = _mm256_mul_ps(v0, s0);
          v1 = _mm256_mul_ps(v1, s1);
          break;
        case FUSED_DIV:
          v0 = _mm256_div_ps(v0, s0);
          v1 = _mm256_div_ps(v1, s1);
          break;
        case FUSED_REVERSE_SUB:
          v0 = _mm256_sub_ps(s0, v0);
          v1 = _mm256_sub_ps(s1, v1);
          break;
        case FUSED_REVERSE_DIV:
          v0 = _mm256_div_ps(s0, v0);
          v1 = _mm256_div_ps(s1, v1);
          break;
        case FUSED_SQUARED_SUB: {
          __m256 d0 = _mm256_sub_ps(v0, s0);
          __m256 d1 = _mm256_sub_ps(v1, s1);
          v0 = _mm256_mul_ps(d0, d0);
          v1 = _mm256_mul_ps(d1, d1);
          break;
        }
        case FUSED_NEG:
          v0 = _mm256_xor_ps(v0, vSignMask);
          v1 = _mm256_xor_ps(v1, vSignMask);
          break;
        case FUSED_ABS:
          v0 = _mm256_andnot_ps(vSignMask, v0);
          v1 = _mm256_andnot_ps(vSignMask, v1);
          break;
        case FUSED_SQUARE:
          v0 = _mm256_mul_ps(v0, v0);
          v1 = _mm256_mul_ps(v1, v1);
          break;
        case FUSED_SQRT:
          v0 = _mm256_sqrt_ps(v0);
          v1 = _mm256_sqrt_ps(v1);
          break;
        case FUSED_RECIPROCAL:
          v0 = _mm256_div_ps(vOne, v0);
          v1 = _mm256_div_ps(vOne, v1);
          break;
        case FUSED_RELU:
          v0 = _mm256_blendv_ps(v0, vZero, _mm256_cmp_ps(v0, vZero, _CMP_LT_OQ));
          v1 = _mm256_blendv_ps(v1, vZero, _mm256_cmp_ps(v1, vZero, _CMP_LT_OQ));
          break;
        case FUSED_RELU6: {
          v0 = _mm256_blendv_ps(v0, s0, _mm256_cmp_ps(v0, s0, _CMP_LT_OQ));
          v1 = _mm256_blendv_ps(v1, s1, _mm256_cmp_ps(v1, s1, _CMP_LT_OQ));
          v0 = _mm256_blendv_ps(vSix, v0, _mm256_cmp_ps(v0, vSix, _CMP_LT_OQ));
          v1 = _mm256_blendv_ps(vSix, v1, _mm256_cmp_ps(v1, vSix, _CMP_LT_OQ));
          break;
        }
        case FUSED_LEAKY_RELU:
          v0 = _mm256_blendv_ps(v0, _mm256_mul_ps(v0, s0), _mm256_cmp_ps(v0, vZero, _CMP_LT_OQ));
          v1 = _mm256_blendv_ps(v1, _mm256_mul_ps(v1, s1), _mm256_cmp_ps(v1, vZero, _CMP_LT_OQ));
          break;
        case FUSED_CLIP: {
          __m256 r0 = _mm256_blendv_ps(v0, vClipLow, _mm256_cmp_ps(v0, vClipLow, _CMP_LT_OQ));
          __m256 r1 = _mm256_blendv_ps(v1, vClipLow, _mm256_cmp_ps(v1, vClipLow, _CMP_LT_OQ));
          v0 = _mm256_blendv_ps(r0, vClipHigh, _mm256_cmp_ps(v0, vClipHigh, _CMP_GT_OQ));
          v1 = _mm256_blendv_ps(r1, vClipHigh, _mm256_cmp_ps(v1, vClipHigh, _CMP_GT_OQ));
          break;
        }
        case FUSED_CEIL:
          v0 = _mm256_round_ps(v0, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
          v1 = _mm256_round_ps(v1, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
          break;
        case FUSED_FLOOR:
          v0 = _mm256_round_ps(v0, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
          v1 = _mm256_round_ps(v1, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
          break;
        case FUSED_ROUND:
          v0 = fusedChainRound8F32Avx2_(v0);
          v1 = fusedChainRound8F32Avx2_(v1);
          break;
        case FUSED_EXP:
          v0 = fusedChainClampedExp8F32Avx2_(v0);
          v1 = fusedChainClampedExp8F32Avx2_(v1);
          break;
        case FUSED_TANH:
          v0 = fusedChainTanh8F32Avx2_(v0);
          v1 = fusedChainTanh8F32Avx2_(v1);
          break;
        case FUSED_SIGMOID:
          v0 = fusedChainSigmoid8F32Avx2_(v0);
          v1 = fusedChainSigmoid8F32Avx2_(v1);
          break;
        case FUSED_GELU: {
          const __m256 vScale = _mm256_set1_ps(sd::math::kernel::kFastGeluScaleF32);
          v0 = _mm256_mul_ps(v0, fusedChainSigmoid8F32Avx2_(_mm256_mul_ps(vScale, v0)));
          v1 = _mm256_mul_ps(v1, fusedChainSigmoid8F32Avx2_(_mm256_mul_ps(vScale, v1)));
          break;
        }
        case FUSED_SILU:
          v0 = _mm256_mul_ps(fusedChainSigmoid8F32Avx2_(v0), v0);
          v1 = _mm256_mul_ps(fusedChainSigmoid8F32Avx2_(v1), v1);
          break;
        case FUSED_SWISH:
          v0 = _mm256_mul_ps(v0, fusedChainSigmoid8F32Avx2_(v0));
          v1 = _mm256_mul_ps(v1, fusedChainSigmoid8F32Avx2_(v1));
          break;
        case FUSED_RSQRT:
          v0 = _mm256_div_ps(vOne, _mm256_sqrt_ps(v0));
          v1 = _mm256_div_ps(vOne, _mm256_sqrt_ps(v1));
          break;
        case FUSED_ERF:
          v0 = fusedChainErf8F32Avx2_(v0);
          v1 = fusedChainErf8F32Avx2_(v1);
          break;
        case FUSED_ERFC:
          v0 = fusedChainErfc8F32Avx2_(v0);
          v1 = fusedChainErfc8F32Avx2_(v1);
          break;
        case FUSED_SIN:
          v0 = fusedChainSin8F32Avx2_(v0);
          v1 = fusedChainSin8F32Avx2_(v1);
          break;
        case FUSED_COS:
          v0 = fusedChainCos8F32Avx2_(v0);
          v1 = fusedChainCos8F32Avx2_(v1);
          break;
        default:
          break;
      }
    }
    _mm256_storeu_ps(z + i, v0);
    _mm256_storeu_ps(z + i + 8, v1);
  }
  for (; i + 8 <= stop; i += 8) {
    __m256 v = _mm256_loadu_ps(x + i);
    for (int m = 0; m < numOps; ++m) {
      __m256 s = isScalarOp[m] ? scalarVec[m] : (secondary[m] != nullptr ? _mm256_loadu_ps(secondary[m] + i) : vZero);
      switch (codes[m]) {
        case FUSED_ADD:         v = _mm256_add_ps(v, s); break;
        case FUSED_SUB:         v = _mm256_sub_ps(v, s); break;
        case FUSED_MUL:         v = _mm256_mul_ps(v, s); break;
        case FUSED_DIV:         v = _mm256_div_ps(v, s); break;
        case FUSED_REVERSE_SUB: v = _mm256_sub_ps(s, v); break;
        case FUSED_REVERSE_DIV: v = _mm256_div_ps(s, v); break;
        case FUSED_SQUARED_SUB: { __m256 d = _mm256_sub_ps(v, s); v = _mm256_mul_ps(d, d); break; }
        case FUSED_NEG:         v = _mm256_xor_ps(v, vSignMask); break;
        case FUSED_ABS:         v = _mm256_andnot_ps(vSignMask, v); break;
        case FUSED_SQUARE:      v = _mm256_mul_ps(v, v); break;
        case FUSED_SQRT:        v = _mm256_sqrt_ps(v); break;
        case FUSED_RECIPROCAL:  v = _mm256_div_ps(vOne, v); break;
        case FUSED_RELU:        v = _mm256_blendv_ps(v, vZero, _mm256_cmp_ps(v, vZero, _CMP_LT_OQ)); break;
        case FUSED_RELU6:
          v = _mm256_blendv_ps(v, s, _mm256_cmp_ps(v, s, _CMP_LT_OQ));
          v = _mm256_blendv_ps(vSix, v, _mm256_cmp_ps(v, vSix, _CMP_LT_OQ));
          break;
        case FUSED_LEAKY_RELU:
          v = _mm256_blendv_ps(v, _mm256_mul_ps(v, s), _mm256_cmp_ps(v, vZero, _CMP_LT_OQ));
          break;
        case FUSED_CLIP: {
          __m256 r = _mm256_blendv_ps(v, vClipLow, _mm256_cmp_ps(v, vClipLow, _CMP_LT_OQ));
          v = _mm256_blendv_ps(r, vClipHigh, _mm256_cmp_ps(v, vClipHigh, _CMP_GT_OQ));
          break;
        }
        case FUSED_EXP:         v = fusedChainClampedExp8F32Avx2_(v); break;
        case FUSED_TANH:        v = fusedChainTanh8F32Avx2_(v); break;
        case FUSED_SIGMOID:     v = fusedChainSigmoid8F32Avx2_(v); break;
        case FUSED_GELU:
          v = _mm256_mul_ps(v, fusedChainSigmoid8F32Avx2_(_mm256_mul_ps(_mm256_set1_ps(sd::math::kernel::kFastGeluScaleF32), v)));
          break;
        case FUSED_SILU:        v = _mm256_mul_ps(fusedChainSigmoid8F32Avx2_(v), v); break;
        case FUSED_SWISH:       v = _mm256_mul_ps(v, fusedChainSigmoid8F32Avx2_(v)); break;
        case FUSED_RSQRT:       v = _mm256_div_ps(vOne, _mm256_sqrt_ps(v)); break;
        case FUSED_ERF:         v = fusedChainErf8F32Avx2_(v); break;
        case FUSED_ERFC:        v = fusedChainErfc8F32Avx2_(v); break;
        case FUSED_SIN:         v = fusedChainSin8F32Avx2_(v); break;
        case FUSED_COS:         v = fusedChainCos8F32Avx2_(v); break;
        case FUSED_CEIL:        v = _mm256_round_ps(v, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC); break;
        case FUSED_FLOOR:       v = _mm256_round_ps(v, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC); break;
        case FUSED_ROUND:       v = fusedChainRound8F32Avx2_(v); break;
        default: break;
      }
    }
    _mm256_storeu_ps(z + i, v);
  }
  for (; i < stop; ++i) {
    float value = x[i];
    for (int m = 0; m < numOps; ++m) {
      float operand = 0.0f;
      if (secondary[m] != nullptr) {
        operand = secondaryScalar[m] ? secondary[m][0] : secondary[m][i];
      } else if (secondaryIsConst[m]) {
        operand = secondaryConstVal[m];
      }
      value = fusedChainStep<float>(codes[m], value, operand, clipLow, clipHigh);
    }
    z[i] = value;
  }
}

static SD_INLINE __attribute__((target("avx2"))) __m256 fusedChainApplyOp8Avx2F32_(
    int code, __m256 v, __m256 s, __m256 vSignMask, __m256 vZero, __m256 vOne, __m256 vSix,
    __m256 vClipLow, __m256 vClipHigh) {
  switch (code) {
    case FUSED_ADD:         return _mm256_add_ps(v, s);
    case FUSED_SUB:         return _mm256_sub_ps(v, s);
    case FUSED_MUL:         return _mm256_mul_ps(v, s);
    case FUSED_DIV:         return _mm256_div_ps(v, s);
    case FUSED_REVERSE_SUB: return _mm256_sub_ps(s, v);
    case FUSED_REVERSE_DIV: return _mm256_div_ps(s, v);
    case FUSED_SQUARED_SUB: { __m256 d = _mm256_sub_ps(v, s); return _mm256_mul_ps(d, d); }
    case FUSED_NEG:         return _mm256_xor_ps(v, vSignMask);
    case FUSED_ABS:         return _mm256_andnot_ps(vSignMask, v);
    case FUSED_SQUARE:      return _mm256_mul_ps(v, v);
    case FUSED_SQRT:        return _mm256_sqrt_ps(v);
    case FUSED_RECIPROCAL:  return _mm256_div_ps(vOne, v);
    case FUSED_RELU:        return _mm256_blendv_ps(v, vZero, _mm256_cmp_ps(v, vZero, _CMP_LT_OQ));
    case FUSED_RELU6:
      v = _mm256_blendv_ps(v, s, _mm256_cmp_ps(v, s, _CMP_LT_OQ));
      return _mm256_blendv_ps(vSix, v, _mm256_cmp_ps(v, vSix, _CMP_LT_OQ));
    case FUSED_LEAKY_RELU:
      return _mm256_blendv_ps(v, _mm256_mul_ps(v, s), _mm256_cmp_ps(v, vZero, _CMP_LT_OQ));
    case FUSED_CLIP: {
      __m256 r = _mm256_blendv_ps(v, vClipLow, _mm256_cmp_ps(v, vClipLow, _CMP_LT_OQ));
      return _mm256_blendv_ps(r, vClipHigh, _mm256_cmp_ps(v, vClipHigh, _CMP_GT_OQ));
    }
    case FUSED_EXP:         return fusedChainClampedExp8F32Avx2_(v);
    case FUSED_TANH:        return fusedChainTanh8F32Avx2_(v);
    case FUSED_SIGMOID:     return fusedChainSigmoid8F32Avx2_(v);
    case FUSED_GELU:        return _mm256_mul_ps(v, fusedChainSigmoid8F32Avx2_(_mm256_mul_ps(_mm256_set1_ps(sd::math::kernel::kFastGeluScaleF32), v)));
    case FUSED_SILU:        return _mm256_mul_ps(fusedChainSigmoid8F32Avx2_(v), v);
    case FUSED_SWISH:       return _mm256_mul_ps(v, fusedChainSigmoid8F32Avx2_(v));
    case FUSED_RSQRT:       return _mm256_div_ps(vOne, _mm256_sqrt_ps(v));
    case FUSED_ERF:         return fusedChainErf8F32Avx2_(v);
    case FUSED_ERFC:        return fusedChainErfc8F32Avx2_(v);
    case FUSED_SIN:         return fusedChainSin8F32Avx2_(v);
    case FUSED_COS:         return fusedChainCos8F32Avx2_(v);
    case FUSED_CEIL:        return _mm256_round_ps(v, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
    case FUSED_FLOOR:       return _mm256_round_ps(v, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    case FUSED_ROUND:       return fusedChainRound8F32Avx2_(v);
    default:                return v;
  }
}

// Hoisted in-register 8x8 AVX2 transposed-strip kernel: preloads scalar/const vectors once per worker
// and avoids per-8-float function call and stack tile store/reload overhead.
static __attribute__((target("avx2"))) void fusedChainTransposeStripsAvx2F32_(
    const float* x, bool xIsDenseC, float* z, LongType numRows, LongType rowLen, LongType refInnerStride,
    const int* codes, int numOps, const FusedChainSecKind* secKind, const float* const* secondary,
    const bool* secondaryScalar, const bool* secondaryIsConst, const float* secondaryConstVal,
    float clipLow, float clipHigh, LongType tStart, LongType tStop, LongType colBlocks) {
  const __m256 vSignMask = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int32_t>(0x80000000u)));
  const __m256 vZero = _mm256_setzero_ps();
  const __m256 vOne = _mm256_set1_ps(1.0f);
  const __m256 vSix = _mm256_set1_ps(6.0f);
  const __m256 vClipLow = _mm256_set1_ps(clipLow);
  const __m256 vClipHigh = _mm256_set1_ps(clipHigh);
  __m256 scalarVec[FUSED_CHAIN_MAX_OPS];
  for (int m = 0; m < numOps; ++m) {
    if (secKind[m] == SEC_NONE) {
      if (secondary[m] != nullptr && secondaryScalar[m]) {
        scalarVec[m] = _mm256_set1_ps(secondary[m][0]);
      } else if (secondaryIsConst[m]) {
        scalarVec[m] = _mm256_set1_ps(secondaryConstVal[m]);
      } else {
        scalarVec[m] = vZero;
      }
    } else {
      scalarVec[m] = vZero;
    }
  }

  bool anySecIsPrimary = false;
  for (int m = 0; m < numOps; ++m) {
    if (secKind[m] == SEC_SAME_STRIDE && secondary[m] == x) {
      anySecIsPrimary = true;
      break;
    }
  }

  const LongType colMid = (colBlocks == 2) ? (((rowLen / 2) / 8) * 8) : rowLen;

  for (LongType task = tStart; task < tStop; ++task) {
    const LongType st = (colBlocks == 1) ? task : (task / colBlocks);
    const LongType cb = (colBlocks == 1) ? 0 : (task % colBlocks);
    const LongType colBegin = (cb == 0) ? 0 : colMid;
    const LongType colEnd = (colBlocks == 1 || cb + 1 == colBlocks) ? rowLen : colMid;
    const LongType r0 = st * 8;
    const LongType rEnd = std::min(r0 + 8, numRows);
    if (rEnd - r0 == 8) {
      __m256 rowBcast[FUSED_CHAIN_MAX_OPS][8];
      for (int m = 0; m < numOps; ++m) {
        if (secKind[m] == SEC_ROW_BCAST) {
          for (int kr = 0; kr < 8; ++kr) rowBcast[m][kr] = _mm256_set1_ps(secondary[m][r0 + kr]);
        }
      }
      LongType c = colBegin;
      for (; c + 8 <= colEnd; c += 8) {
        __m256 v[8];
        __m256 xOrig[8];
        if (xIsDenseC) {
          for (int kr = 0; kr < 8; ++kr) v[kr] = _mm256_loadu_ps(x + (r0 + kr) * rowLen + c);
        } else {
          fusedChainTranspose8x8RegsAvx2F32_(x + r0 + c * refInnerStride, refInnerStride, v);
        }
        if (anySecIsPrimary) {
          for (int kr = 0; kr < 8; ++kr) xOrig[kr] = v[kr];
        }
        for (int m = 0; m < numOps; ++m) {
          const int code = codes[m];
          switch (secKind[m]) {
            case SEC_NONE: {
              const __m256 s = scalarVec[m];
              for (int kr = 0; kr < 8; ++kr) {
                v[kr] = fusedChainApplyOp8Avx2F32_(code, v[kr], s, vSignMask, vZero, vOne, vSix, vClipLow, vClipHigh);
              }
              break;
            }
            case SEC_FULL_DENSE: {
              const float* secBase = secondary[m] + r0 * rowLen + c;
              for (int kr = 0; kr < 8; ++kr) {
                const __m256 s = _mm256_loadu_ps(secBase + kr * rowLen);
                v[kr] = fusedChainApplyOp8Avx2F32_(code, v[kr], s, vSignMask, vZero, vOne, vSix, vClipLow, vClipHigh);
              }
              break;
            }
            case SEC_SAME_STRIDE: {
              if (secondary[m] == x) {
                for (int kr = 0; kr < 8; ++kr) {
                  v[kr] = fusedChainApplyOp8Avx2F32_(code, v[kr], xOrig[kr], vSignMask, vZero, vOne, vSix, vClipLow, vClipHigh);
                }
              } else {
                __m256 s[8];
                fusedChainTranspose8x8RegsAvx2F32_(secondary[m] + r0 + c * refInnerStride, refInnerStride, s);
                for (int kr = 0; kr < 8; ++kr) {
                  v[kr] = fusedChainApplyOp8Avx2F32_(code, v[kr], s[kr], vSignMask, vZero, vOne, vSix, vClipLow, vClipHigh);
                }
              }
              break;
            }
            case SEC_ROW_BCAST: {
              for (int kr = 0; kr < 8; ++kr) {
                v[kr] = fusedChainApplyOp8Avx2F32_(code, v[kr], rowBcast[m][kr], vSignMask, vZero, vOne, vSix, vClipLow, vClipHigh);
              }
              break;
            }
            case SEC_OUTER_BCAST: {
              const __m256 s = _mm256_loadu_ps(secondary[m] + c);
              for (int kr = 0; kr < 8; ++kr) {
                v[kr] = fusedChainApplyOp8Avx2F32_(code, v[kr], s, vSignMask, vZero, vOne, vSix, vClipLow, vClipHigh);
              }
              break;
            }
          }
        }
        float* zBase = z + r0 * rowLen + c;
        for (int kr = 0; kr < 8; ++kr) _mm256_storeu_ps(zBase + kr * rowLen, v[kr]);
      }
      // Tail columns for full 8-row strip
      for (LongType r = r0; r < rEnd; ++r) {
        float* zRow = z + r * rowLen;
        for (LongType j = c; j < colEnd; ++j) {
          const LongType stridedOff = r + j * refInnerStride;
          float value = xIsDenseC ? x[r * rowLen + j] : x[stridedOff];
          for (int m = 0; m < numOps; ++m) {
            float operand = 0.0f;
            switch (secKind[m]) {
              case SEC_FULL_DENSE: operand = secondary[m][r * rowLen + j]; break;
              case SEC_SAME_STRIDE: operand = secondary[m][stridedOff]; break;
              case SEC_ROW_BCAST: operand = secondary[m][r]; break;
              case SEC_OUTER_BCAST: operand = secondary[m][j]; break;
              default:
                if (secondary[m] != nullptr) operand = secondary[m][0];
                else if (secondaryIsConst[m]) operand = secondaryConstVal[m];
                break;
            }
            value = fusedChainStep<float>(codes[m], value, operand, clipLow, clipHigh);
          }
          zRow[j] = value;
        }
      }
    } else {
      for (LongType r = r0; r < rEnd; ++r) {
        float* zRow = z + r * rowLen;
        for (LongType j = colBegin; j < colEnd; ++j) {
          const LongType stridedOff = r + j * refInnerStride;
          float value = xIsDenseC ? x[r * rowLen + j] : x[stridedOff];
          for (int m = 0; m < numOps; ++m) {
            float operand = 0.0f;
            switch (secKind[m]) {
              case SEC_FULL_DENSE: operand = secondary[m][r * rowLen + j]; break;
              case SEC_SAME_STRIDE: operand = secondary[m][stridedOff]; break;
              case SEC_ROW_BCAST: operand = secondary[m][r]; break;
              case SEC_OUTER_BCAST: operand = secondary[m][j]; break;
              default:
                if (secondary[m] != nullptr) operand = secondary[m][0];
                else if (secondaryIsConst[m]) operand = secondaryConstVal[m];
                break;
            }
            value = fusedChainStep<float>(codes[m], value, operand, clipLow, clipHigh);
          }
          zRow[j] = value;
        }
      }
    }
  }
}
#elif defined(__aarch64__)
static bool fusedChainOpSupportedNeonF32_(int code) {
  switch (code) {
    case FUSED_ADD:
    case FUSED_SUB:
    case FUSED_MUL:
    case FUSED_DIV:
    case FUSED_REVERSE_SUB:
    case FUSED_REVERSE_DIV:
    case FUSED_SQUARED_SUB:
    case FUSED_NEG:
    case FUSED_ABS:
    case FUSED_SQUARE:
    case FUSED_SQRT:
    case FUSED_RECIPROCAL:
    case FUSED_RELU:
    case FUSED_RELU6:
    case FUSED_LEAKY_RELU:
    case FUSED_CLIP:
    case FUSED_EXP:
    case FUSED_TANH:
    case FUSED_SIGMOID:
    case FUSED_GELU:
    case FUSED_SILU:
    case FUSED_SWISH:
    case FUSED_RSQRT:
    case FUSED_ERF:
    case FUSED_ERFC:
    case FUSED_SIN:
    case FUSED_COS:
    case FUSED_CEIL:
    case FUSED_FLOOR:
    case FUSED_ROUND:
      return true;
    default:
      return false;
  }
}

template <bool IsCos, bool ReturnSquare>
static SD_INLINE float32x4_t fusedChainSinCos4F32Neon_(float32x4_t x) {
  const float32x4_t vAbs = vabsq_f32(x);
  const uint32x4_t vBad = vorrq_u32(vcgtq_f32(vAbs, vdupq_n_f32(8192.0f)), vmvnq_u32(vceqq_f32(x, x)));
  int32x4_t qInt;
  float32x4_t r;
  if (__builtin_expect(vmaxvq_u32(vBad) != 0, 0)) {
    const uint32x4_t vBadBig = vorrq_u32(vcgtq_f32(vAbs, vdupq_n_f32(1.0e7f)), vmvnq_u32(vceqq_f32(x, x)));
    if (__builtin_expect(vmaxvq_u32(vBadBig) != 0, 0)) {
      alignas(16) float in[4], out[4];
      vst1q_f32(in, x);
      for (int i = 0; i < 4; ++i) {
        const float v = IsCos ? std::cos(in[i]) : std::sin(in[i]);
        out[i] = ReturnSquare ? (v * v) : v;
      }
      return vld1q_f32(out);
    }
    const float64x2_t xLo = vcvt_f64_f32(vget_low_f32(vAbs));
    const float64x2_t xHi = vcvt_f64_f32(vget_high_f32(vAbs));
    const float64x2_t vInvPi2D = vdupq_n_f64(0.636619772367581343075535053490057448);
    const float64x2_t yLo = vrndnq_f64(vmulq_f64(xLo, vInvPi2D));
    const float64x2_t yHi = vrndnq_f64(vmulq_f64(xHi, vInvPi2D));
    const float64x2_t pi2HiD = vdupq_n_f64(1.570796326734125614166259765625);
    const float64x2_t pi2LoD = vdupq_n_f64(6.07710050650619224932e-11);
    const float64x2_t rLo = vfmsq_f64(vfmsq_f64(xLo, yLo, pi2HiD), yLo, pi2LoD);
    const float64x2_t rHi = vfmsq_f64(vfmsq_f64(xHi, yHi, pi2HiD), yHi, pi2LoD);
    r = vcombine_f32(vcvt_f32_f64(rLo), vcvt_f32_f64(rHi));
    qInt = vcombine_s32(vmovn_s64(vcvtnq_s64_f64(yLo)), vmovn_s64(vcvtnq_s64_f64(yHi)));
  } else {
    const float32x4_t vInvPi2 = vdupq_n_f32(0.63661977236758134308f);
    const float32x4_t vPi2Hi = vdupq_n_f32(1.57079637050628662109f);
    const float32x4_t vPi2Lo = vdupq_n_f32(-4.37113900018624283e-8f);
    const float32x4_t vPi2Lo2 = vdupq_n_f32(1.99795946498322e-15f);
    qInt = vcvtnq_s32_f32(vmulq_f32(vAbs, vInvPi2));
    const float32x4_t qf = vcvtq_f32_s32(qInt);
    r = vfmsq_f32(vAbs, qf, vPi2Hi);
    r = vfmsq_f32(r, qf, vPi2Lo);
    r = vfmsq_f32(r, qf, vPi2Lo2);
  }
  if constexpr (IsCos) {
    qInt = vaddq_s32(qInt, vdupq_n_s32(1));
  }
  const float32x4_t r2 = vmulq_f32(r, r);
  float32x4_t ps = vfmaq_f32(vdupq_n_f32(8.3321608736e-3f), r2, vdupq_n_f32(-1.9515295891e-4f));
  ps = vfmaq_f32(vdupq_n_f32(-1.6666654611e-1f), r2, ps);
  const float32x4_t sinPoly = vfmaq_f32(r, vmulq_f32(r, r2), ps);
  float32x4_t pc = vfmaq_f32(vdupq_n_f32(-1.388731625493765e-3f), r2, vdupq_n_f32(2.443315711809948e-5f));
  pc = vfmaq_f32(vdupq_n_f32(4.166664568298827e-2f), r2, pc);
  const float32x4_t cosPoly = vfmaq_f32(vfmsq_f32(vdupq_n_f32(1.0f), r2, vdupq_n_f32(0.5f)), vmulq_f32(r2, r2), pc);
  const uint32x4_t useCos = vtstq_u32(vreinterpretq_u32_s32(qInt), vdupq_n_u32(1U));
  const float32x4_t mag = vbslq_f32(useCos, cosPoly, sinPoly);
  if constexpr (ReturnSquare) {
    return vmulq_f32(mag, mag);
  }
  const uint32x4_t negMask = vshlq_n_u32(vandq_u32(vreinterpretq_u32_s32(qInt), vdupq_n_u32(2U)), 30);
  if constexpr (IsCos) {
    return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(mag), negMask));
  }
  const uint32x4_t vSign = vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x80000000U));
  return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(mag), veorq_u32(vSign, negMask)));
}

static SD_INLINE float32x4_t fusedChainSin4F32Neon_(float32x4_t x) {
  return fusedChainSinCos4F32Neon_<false, false>(x);
}

static SD_INLINE float32x4_t fusedChainCos4F32Neon_(float32x4_t x) {
  return fusedChainSinCos4F32Neon_<true, false>(x);
}

template <bool ReturnSquare>
static SD_INLINE void fusedChainSinCore2x4Neon_(float32x4_t x0, float32x4_t x1, float32x4_t& out0, float32x4_t& out1) {
  const float32x4_t vAbs0 = vabsq_f32(x0);
  const float32x4_t vAbs1 = vabsq_f32(x1);
  const float32x4_t vLim = vdupq_n_f32(8192.0f);
  const uint32x4_t vBad0 = vorrq_u32(vcgtq_f32(vAbs0, vLim), vmvnq_u32(vceqq_f32(x0, x0)));
  const uint32x4_t vBad1 = vorrq_u32(vcgtq_f32(vAbs1, vLim), vmvnq_u32(vceqq_f32(x1, x1)));
  if (__builtin_expect(vmaxvq_u32(vorrq_u32(vBad0, vBad1)) != 0, 0)) {
    out0 = fusedChainSinCos4F32Neon_<false, ReturnSquare>(x0);
    out1 = fusedChainSinCos4F32Neon_<false, ReturnSquare>(x1);
    return;
  }
  const float32x4_t vInvPi2 = vdupq_n_f32(0.63661977236758134308f);
  const float32x4_t vPi2Hi = vdupq_n_f32(1.57079637050628662109f);
  const float32x4_t vPi2Lo = vdupq_n_f32(-4.37113900018624283e-8f);
  const float32x4_t vPi2Lo2 = vdupq_n_f32(1.99795946498322e-15f);
  const int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vAbs0, vInvPi2));
  const int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vAbs1, vInvPi2));
  const float32x4_t qf0 = vcvtq_f32_s32(q0);
  const float32x4_t qf1 = vcvtq_f32_s32(q1);
  float32x4_t r0 = vfmsq_f32(vAbs0, qf0, vPi2Hi);
  float32x4_t r1 = vfmsq_f32(vAbs1, qf1, vPi2Hi);
  r0 = vfmsq_f32(r0, qf0, vPi2Lo);
  r1 = vfmsq_f32(r1, qf1, vPi2Lo);
  r0 = vfmsq_f32(r0, qf0, vPi2Lo2);
  r1 = vfmsq_f32(r1, qf1, vPi2Lo2);
  const float32x4_t r2_0 = vmulq_f32(r0, r0);
  const float32x4_t r2_1 = vmulq_f32(r1, r1);
  const float32x4_t r4_0 = vmulq_f32(r2_0, r2_0);
  const float32x4_t r4_1 = vmulq_f32(r2_1, r2_1);
  const float32x4_t sc1 = vdupq_n_f32(-1.6666654611e-1f);
  const float32x4_t sc2 = vdupq_n_f32(8.3321608736e-3f);
  const float32x4_t sc3 = vdupq_n_f32(-1.9515295891e-4f);
  const float32x4_t ps0 = vfmaq_f32(vfmaq_f32(sc1, r2_0, sc2), r4_0, sc3);
  const float32x4_t ps1 = vfmaq_f32(vfmaq_f32(sc1, r2_1, sc2), r4_1, sc3);
  const float32x4_t sin0 = vfmaq_f32(r0, vmulq_f32(r0, r2_0), ps0);
  const float32x4_t sin1 = vfmaq_f32(r1, vmulq_f32(r1, r2_1), ps1);
  const float32x4_t cc1 = vdupq_n_f32(4.166664568298827e-2f);
  const float32x4_t cc2 = vdupq_n_f32(-1.388731625493765e-3f);
  const float32x4_t cc3 = vdupq_n_f32(2.443315711809948e-5f);
  const float32x4_t vOne = vdupq_n_f32(1.0f);
  const float32x4_t vHalf = vdupq_n_f32(0.5f);
  const float32x4_t pc0 = vfmaq_f32(vfmaq_f32(cc1, r2_0, cc2), r4_0, cc3);
  const float32x4_t pc1 = vfmaq_f32(vfmaq_f32(cc1, r2_1, cc2), r4_1, cc3);
  const float32x4_t cos0 = vfmaq_f32(vfmsq_f32(vOne, r2_0, vHalf), r4_0, pc0);
  const float32x4_t cos1 = vfmaq_f32(vfmsq_f32(vOne, r2_1, vHalf), r4_1, pc1);
  const uint32x4_t uOne = vdupq_n_u32(1U);
  const float32x4_t mag0 = vbslq_f32(vtstq_u32(vreinterpretq_u32_s32(q0), uOne), cos0, sin0);
  const float32x4_t mag1 = vbslq_f32(vtstq_u32(vreinterpretq_u32_s32(q1), uOne), cos1, sin1);
  if constexpr (ReturnSquare) {
    out0 = vmulq_f32(mag0, mag0);
    out1 = vmulq_f32(mag1, mag1);
    return;
  }
  const uint32x4_t uSign = vdupq_n_u32(0x80000000U);
  const uint32x4_t uTwo = vdupq_n_u32(2U);
  const uint32x4_t neg0 = veorq_u32(vandq_u32(vreinterpretq_u32_f32(x0), uSign),
                                    vshlq_n_u32(vandq_u32(vreinterpretq_u32_s32(q0), uTwo), 30));
  const uint32x4_t neg1 = veorq_u32(vandq_u32(vreinterpretq_u32_f32(x1), uSign),
                                    vshlq_n_u32(vandq_u32(vreinterpretq_u32_s32(q1), uTwo), 30));
  out0 = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(mag0), neg0));
  out1 = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(mag1), neg1));
}

// 0-ULP bit-exact 4-wide ARM64 NEON erf/erfc wrappers (keeps surrounding chain ops + transpose in NEON registers).
static SD_INLINE float32x4_t fusedChainErf4F32Neon_(float32x4_t x) {
  alignas(16) float buf[4];
  vst1q_f32(buf, x);
  for (int k = 0; k < 4; ++k) buf[k] = std::erff(buf[k]);
  return vld1q_f32(buf);
}

static SD_INLINE float32x4_t fusedChainErfc4F32Neon_(float32x4_t x) {
  alignas(16) float buf[4];
  vst1q_f32(buf, x);
  for (int k = 0; k < 4; ++k) buf[k] = std::erfcf(buf[k]);
  return vld1q_f32(buf);
}

// 0-ULP bit-exact 4-wide ARM64 NEON binary32 exp(x) matching ADR-0196 composeExpF32 (no FMA; compiled with -ffp-contract=off).
static SD_INLINE float32x4_t fusedChainExp4F32Neon_(float32x4_t x) {
  const uint32x4_t xb = vreinterpretq_u32_f32(x);
  const uint32x4_t signMask = vdupq_n_u32(0x80000000u);
  const uint32x4_t absMask = vdupq_n_u32(0x7fffffffu);
  const uint32x4_t infBits = vdupq_n_u32(0x7f800000u);
  const uint32x4_t absBits = vandq_u32(xb, absMask);
  const uint32x4_t signBits = vandq_u32(xb, signMask);
  const uint32x4_t isNan = vcgtq_u32(absBits, infBits);
  const uint32x4_t isNeg = vceqq_u32(signBits, signMask);
  const uint32x4_t isPos = vceqq_u32(signBits, vdupq_n_u32(0u));
  const uint32x4_t isOverflow = vandq_u32(isPos, vcgtq_u32(absBits, vdupq_n_u32(0x42b17217u)));
  const uint32x4_t isUnderflow = vandq_u32(isNeg, vcgtq_u32(absBits, vdupq_n_u32(0x42cff1b4u)));
  const uint32x4_t isSpecial = vorrq_u32(isNan, vorrq_u32(isOverflow, isUnderflow));
  const float32x4_t xc = vbslq_f32(isSpecial, vdupq_n_f32(0.0f), x);

  const float32x4_t z = vmulq_f32(xc, vdupq_n_f32(static_cast<float>(1.44269504088896340736)));
  const float32x4_t magic = vdupq_n_f32(12582912.0f);
  const float32x4_t u = vaddq_f32(z, magic);
  const int32x4_t ki = vsubq_s32(vreinterpretq_s32_f32(u), vdupq_n_s32(0x4b400000));
  const float32x4_t kf = vsubq_f32(u, magic);

  const float32x4_t ln2_0 = vreinterpretq_f32_u32(vdupq_n_u32(0x3f317000u));
  const float32x4_t ln2_1 = vreinterpretq_f32_u32(vdupq_n_u32(0x3805fc00u));
  const float32x4_t ln2_2 = vdupq_n_f32(static_cast<float>(1.820635998504146182e-9));
  const float32x4_t r = vsubq_f32(
      vsubq_f32(vsubq_f32(xc, vmulq_f32(kf, ln2_0)), vmulq_f32(kf, ln2_1)),
      vmulq_f32(kf, ln2_2));

  const float32x4_t r2 = vmulq_f32(r, r);
  float32x4_t q = vdupq_n_f32(static_cast<float>(1.0 / 5040.0));
  q = vaddq_f32(vmulq_f32(q, r), vdupq_n_f32(static_cast<float>(1.0 / 720.0)));
  q = vaddq_f32(vmulq_f32(q, r), vdupq_n_f32(static_cast<float>(1.0 / 120.0)));
  q = vaddq_f32(vmulq_f32(q, r), vdupq_n_f32(static_cast<float>(1.0 / 24.0)));
  q = vaddq_f32(vmulq_f32(q, r), vdupq_n_f32(static_cast<float>(1.0 / 6.0)));
  q = vaddq_f32(vmulq_f32(q, r), vdupq_n_f32(0.5f));
  const float32x4_t p = vaddq_f32(vdupq_n_f32(1.0f), vaddq_f32(r, vmulq_f32(r2, q)));

  const int32x4_t k1 = vshrq_n_s32(ki, 1);
  const int32x4_t k2 = vsubq_s32(ki, k1);
  const int32x4_t bias127 = vdupq_n_s32(127);
  const float32x4_t s1 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(k1, bias127), 23));
  const float32x4_t s2 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(k2, bias127), 23));
  float32x4_t res = vmulq_f32(vmulq_f32(p, s1), s2);

  res = vbslq_f32(isUnderflow, vdupq_n_f32(0.0f), res);
  res = vbslq_f32(isOverflow, vreinterpretq_f32_u32(infBits), res);
  res = vbslq_f32(isNan, x, res);
  return res;
}

static SD_INLINE float32x4_t fusedChainClampedExp4F32Neon_(float32x4_t x) {
  const float32x4_t vMax = vdupq_n_f32(88.0f);
  const float32x4_t vMin = vdupq_n_f32(-88.0f);
  float32x4_t xc = vbslq_f32(vcgtq_f32(x, vMax), vMax, x);
  xc = vbslq_f32(vcltq_f32(xc, vMin), vMin, xc);
  return fusedChainExp4F32Neon_(xc);
}

static SD_INLINE float32x4_t fusedChainSigmoid4F32Neon_(float32x4_t x) {
  const float32x4_t vOne = vdupq_n_f32(1.0f);
  const float32x4_t e = fusedChainClampedExp4F32Neon_(vnegq_f32(x));
  return vdivq_f32(vOne, vaddq_f32(vOne, e));
}

// 0-ULP bit-exact 4-wide ARM64 NEON binary32 tanh(x) matching ADR-0196 composeTanhF32.
static SD_INLINE float32x4_t fusedChainTanh4F32Neon_(float32x4_t x) {
  const uint32x4_t xb = vreinterpretq_u32_f32(x);
  const uint32x4_t signMask = vdupq_n_u32(0x80000000u);
  const uint32x4_t absMask = vdupq_n_u32(0x7fffffffu);
  const uint32x4_t signBits = vandq_u32(xb, signMask);
  const uint32x4_t absBits = vandq_u32(xb, absMask);
  const float32x4_t ax = vreinterpretq_f32_u32(absBits);

  const uint32x4_t isNan = vcgtq_u32(absBits, vdupq_n_u32(0x7f800000u));
  const uint32x4_t isTiny = vcltq_u32(absBits, vdupq_n_u32(0x39800000u));
  const uint32x4_t isSmall = vcltq_u32(absBits, vdupq_n_u32(0x3f200000u));
  const uint32x4_t isLarge = vcgtq_u32(absBits, vdupq_n_u32(0x41102cb3u));

  float32x4_t tSmall = vdupq_n_f32(0.0f);
  if (vmaxvq_u32(isSmall) != 0) {
    const float32x4_t axSmall = vbslq_f32(isSmall, ax, vdupq_n_f32(0.0f));
    const float32x4_t x2 = vmulq_f32(axSmall, axSmall);
    float32x4_t poly = vdupq_n_f32(static_cast<float>(-443861162.0 / 1856156927625.0));
    poly = vaddq_f32(vmulq_f32(poly, x2), vdupq_n_f32(static_cast<float>(6404582.0 / 10854718875.0)));
    poly = vaddq_f32(vmulq_f32(poly, x2), vdupq_n_f32(static_cast<float>(-929569.0 / 638512875.0)));
    poly = vaddq_f32(vmulq_f32(poly, x2), vdupq_n_f32(static_cast<float>(21844.0 / 6081075.0)));
    poly = vaddq_f32(vmulq_f32(poly, x2), vdupq_n_f32(static_cast<float>(-1382.0 / 155925.0)));
    poly = vaddq_f32(vmulq_f32(poly, x2), vdupq_n_f32(static_cast<float>(62.0 / 2835.0)));
    poly = vaddq_f32(vmulq_f32(poly, x2), vdupq_n_f32(static_cast<float>(-17.0 / 315.0)));
    poly = vaddq_f32(vmulq_f32(poly, x2), vdupq_n_f32(static_cast<float>(2.0 / 15.0)));
    poly = vaddq_f32(vmulq_f32(poly, x2), vdupq_n_f32(static_cast<float>(-1.0 / 3.0)));
    tSmall = vaddq_f32(axSmall, vmulq_f32(axSmall, vmulq_f32(x2, poly)));
  }

  const uint32x4_t isMid = vandq_u32(vcgtq_u32(absBits, vdupq_n_u32(0x3f1fffffu)),
                                     vcltq_u32(absBits, vdupq_n_u32(0x41102cb4u)));
  float32x4_t tMid = vdupq_n_f32(0.0f);
  if (vmaxvq_u32(isMid) != 0) {
    const float32x4_t vNeg2 = vdupq_n_f32(-2.0f);
    const float32x4_t eArg = vbslq_f32(isMid, vmulq_f32(vNeg2, ax), vNeg2);
    const float32x4_t e = fusedChainExp4F32Neon_(eArg);
    const float32x4_t vOne = vdupq_n_f32(1.0f);
    tMid = vsubq_f32(vOne, vdivq_f32(vaddq_f32(e, e), vaddq_f32(vOne, e)));
  }

  float32x4_t mag = vbslq_f32(isSmall, tSmall, vbslq_f32(isLarge, vdupq_n_f32(1.0f), tMid));
  mag = vbslq_f32(isTiny, ax, mag);
  const float32x4_t signedRes = vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(mag), signBits));
  return vbslq_f32(isNan, x, signedRes);
}

static void fusedChainLinearRangeNeonF32_(
    const float* x, float* z, const int* codes, int numOps,
    const float* const* secondary, const bool* secondaryScalar,
    const bool* secondaryIsConst, const float* secondaryConstVal,
    float clipLow, float clipHigh, LongType start, LongType stop) {
  const float32x4_t vZero = vdupq_n_f32(0.0f);
  const float32x4_t vOne = vdupq_n_f32(1.0f);
  const float32x4_t vSix = vdupq_n_f32(6.0f);
  const float32x4_t vClipLow = vdupq_n_f32(clipLow);
  const float32x4_t vClipHigh = vdupq_n_f32(clipHigh);
  float32x4_t scalarVec[FUSED_CHAIN_MAX_OPS];
  bool isScalarOp[FUSED_CHAIN_MAX_OPS];
  for (int m = 0; m < numOps; ++m) {
    if (secondary[m] != nullptr && secondaryScalar[m]) {
      scalarVec[m] = vdupq_n_f32(secondary[m][0]);
      isScalarOp[m] = true;
    } else if (secondaryIsConst[m]) {
      scalarVec[m] = vdupq_n_f32(secondaryConstVal[m]);
      isScalarOp[m] = true;
    } else {
      scalarVec[m] = vZero;
      isScalarOp[m] = false;
    }
  }

  // Specialized zero-branch loop for DynamicQuantizeLinear's hot divide(x, scalar) -> round chain.
  if (numOps == 2 && codes[0] == FUSED_DIV && isScalarOp[0] && codes[1] == FUSED_ROUND) {
    const float32x4_t vDiv = scalarVec[0];
    const float sDiv = (secondary[0] != nullptr) ? secondary[0][0] : secondaryConstVal[0];
    LongType i = start;
    for (; i + 8 <= stop; i += 8) {
      __builtin_prefetch(x + i + 64, 0, 0);
      vst1q_f32(z + i, vrndaq_f32(vdivq_f32(vld1q_f32(x + i), vDiv)));
      vst1q_f32(z + i + 4, vrndaq_f32(vdivq_f32(vld1q_f32(x + i + 4), vDiv)));
    }
    for (; i + 4 <= stop; i += 4) {
      vst1q_f32(z + i, vrndaq_f32(vdivq_f32(vld1q_f32(x + i), vDiv)));
    }
    for (; i < stop; ++i) z[i] = std::roundf(x[i] / sDiv);
    return;
  }

  // Specialized zero-branch 2x4 ARM64 NEON Snake1D chains (Kokoro/BigVGAN hot path on Pi 4B / ARM64).
  if (numOps == 3 && codes[0] == FUSED_MUL && isScalarOp[0] && codes[1] == FUSED_SIN && codes[2] == FUSED_SQUARE) {
    const float32x4_t vAlpha = scalarVec[0];
    const float alpha = (secondary[0] != nullptr) ? secondary[0][0] : secondaryConstVal[0];
    LongType i = start;
    for (; i + 8 <= stop; i += 8) {
      __builtin_prefetch(x + i + 64, 0, 0);
      float32x4_t r0, r1;
      fusedChainSinCore2x4Neon_<true>(vmulq_f32(vld1q_f32(x + i), vAlpha),
                                      vmulq_f32(vld1q_f32(x + i + 4), vAlpha), r0, r1);
      vst1q_f32(z + i, r0);
      vst1q_f32(z + i + 4, r1);
    }
    for (; i + 4 <= stop; i += 4) {
      const float32x4_t sq = fusedChainSinCos4F32Neon_<false, true>(vmulq_f32(vld1q_f32(x + i), vAlpha));
      vst1q_f32(z + i, sq);
    }
    for (; i < stop; ++i) {
      const float s = std::sin(x[i] * alpha);
      z[i] = s * s;
    }
    return;
  }
  if (numOps == 4 && codes[0] == FUSED_MUL && isScalarOp[0] && codes[1] == FUSED_SIN && codes[2] == FUSED_SQUARE &&
      (codes[3] == FUSED_MUL || codes[3] == FUSED_DIV) && isScalarOp[3]) {
    const float32x4_t vAlpha = scalarVec[0];
    const float32x4_t vScale = scalarVec[3];
    const float alpha = (secondary[0] != nullptr) ? secondary[0][0] : secondaryConstVal[0];
    const float scale = (secondary[3] != nullptr) ? secondary[3][0] : secondaryConstVal[3];
    const bool isMul = (codes[3] == FUSED_MUL);
    LongType i = start;
    for (; i + 8 <= stop; i += 8) {
      __builtin_prefetch(x + i + 64, 0, 0);
      float32x4_t r0, r1;
      fusedChainSinCore2x4Neon_<true>(vmulq_f32(vld1q_f32(x + i), vAlpha),
                                      vmulq_f32(vld1q_f32(x + i + 4), vAlpha), r0, r1);
      vst1q_f32(z + i, isMul ? vmulq_f32(r0, vScale) : vdivq_f32(r0, vScale));
      vst1q_f32(z + i + 4, isMul ? vmulq_f32(r1, vScale) : vdivq_f32(r1, vScale));
    }
    for (; i + 4 <= stop; i += 4) {
      const float32x4_t sq = fusedChainSinCos4F32Neon_<false, true>(vmulq_f32(vld1q_f32(x + i), vAlpha));
      vst1q_f32(z + i, isMul ? vmulq_f32(sq, vScale) : vdivq_f32(sq, vScale));
    }
    for (; i < stop; ++i) {
      const float s = std::sin(x[i] * alpha);
      z[i] = isMul ? ((s * s) * scale) : ((s * s) / scale);
    }
    return;
  }
  if (numOps == 5 && codes[0] == FUSED_MUL && isScalarOp[0] && codes[1] == FUSED_SIN && codes[2] == FUSED_SQUARE &&
      (codes[3] == FUSED_MUL || codes[3] == FUSED_DIV) && isScalarOp[3] &&
      codes[4] == FUSED_ADD && !isScalarOp[4] && secondary[4] != nullptr) {
    const float32x4_t vAlpha = scalarVec[0];
    const float32x4_t vScale = scalarVec[3];
    const float alpha = (secondary[0] != nullptr) ? secondary[0][0] : secondaryConstVal[0];
    const float scale = (secondary[3] != nullptr) ? secondary[3][0] : secondaryConstVal[3];
    const float* addSrc = secondary[4];
    const bool isMul = (codes[3] == FUSED_MUL);
    LongType i = start;
    for (; i + 8 <= stop; i += 8) {
      __builtin_prefetch(x + i + 64, 0, 0);
      float32x4_t r0, r1;
      fusedChainSinCore2x4Neon_<true>(vmulq_f32(vld1q_f32(x + i), vAlpha),
                                      vmulq_f32(vld1q_f32(x + i + 4), vAlpha), r0, r1);
      r0 = isMul ? vmulq_f32(r0, vScale) : vdivq_f32(r0, vScale);
      r1 = isMul ? vmulq_f32(r1, vScale) : vdivq_f32(r1, vScale);
      vst1q_f32(z + i, vaddq_f32(r0, vld1q_f32(addSrc + i)));
      vst1q_f32(z + i + 4, vaddq_f32(r1, vld1q_f32(addSrc + i + 4)));
    }
    for (; i + 4 <= stop; i += 4) {
      float32x4_t sq = fusedChainSinCos4F32Neon_<false, true>(vmulq_f32(vld1q_f32(x + i), vAlpha));
      sq = isMul ? vmulq_f32(sq, vScale) : vdivq_f32(sq, vScale);
      vst1q_f32(z + i, vaddq_f32(sq, vld1q_f32(addSrc + i)));
    }
    for (; i < stop; ++i) {
      const float s = std::sin(x[i] * alpha);
      z[i] = (isMul ? ((s * s) * scale) : ((s * s) / scale)) + addSrc[i];
    }
    return;
  }
  if (numOps == 2 && codes[0] == FUSED_SIN && codes[1] == FUSED_SQUARE) {
    LongType i = start;
    for (; i + 8 <= stop; i += 8) {
      __builtin_prefetch(x + i + 64, 0, 0);
      float32x4_t r0, r1;
      fusedChainSinCore2x4Neon_<true>(vld1q_f32(x + i), vld1q_f32(x + i + 4), r0, r1);
      vst1q_f32(z + i, r0);
      vst1q_f32(z + i + 4, r1);
    }
    for (; i + 4 <= stop; i += 4) {
      const float32x4_t sq = fusedChainSinCos4F32Neon_<false, true>(vld1q_f32(x + i));
      vst1q_f32(z + i, sq);
    }
    for (; i < stop; ++i) {
      const float s = std::sin(x[i]);
      z[i] = s * s;
    }
    return;
  }

  LongType i = start;
  for (; i + 8 <= stop; i += 8) {
    __builtin_prefetch(x + i + 64, 0, 0);
    float32x4_t v0 = vld1q_f32(x + i);
    float32x4_t v1 = vld1q_f32(x + i + 4);
    for (int m = 0; m < numOps; ++m) {
      float32x4_t s0, s1;
      if (isScalarOp[m]) {
        s0 = scalarVec[m];
        s1 = scalarVec[m];
      } else if (secondary[m] != nullptr) {
        s0 = vld1q_f32(secondary[m] + i);
        s1 = vld1q_f32(secondary[m] + i + 4);
      } else {
        s0 = vZero;
        s1 = vZero;
      }
      switch (codes[m]) {
        case FUSED_ADD:
          v0 = vaddq_f32(v0, s0);
          v1 = vaddq_f32(v1, s1);
          break;
        case FUSED_SUB:
          v0 = vsubq_f32(v0, s0);
          v1 = vsubq_f32(v1, s1);
          break;
        case FUSED_MUL:
          v0 = vmulq_f32(v0, s0);
          v1 = vmulq_f32(v1, s1);
          break;
        case FUSED_DIV:
          v0 = vdivq_f32(v0, s0);
          v1 = vdivq_f32(v1, s1);
          break;
        case FUSED_REVERSE_SUB:
          v0 = vsubq_f32(s0, v0);
          v1 = vsubq_f32(s1, v1);
          break;
        case FUSED_REVERSE_DIV:
          v0 = vdivq_f32(s0, v0);
          v1 = vdivq_f32(s1, v1);
          break;
        case FUSED_SQUARED_SUB: {
          float32x4_t d0 = vsubq_f32(v0, s0);
          float32x4_t d1 = vsubq_f32(v1, s1);
          v0 = vmulq_f32(d0, d0);
          v1 = vmulq_f32(d1, d1);
          break;
        }
        case FUSED_NEG:
          v0 = vnegq_f32(v0);
          v1 = vnegq_f32(v1);
          break;
        case FUSED_ABS:
          v0 = vabsq_f32(v0);
          v1 = vabsq_f32(v1);
          break;
        case FUSED_SQUARE:
          v0 = vmulq_f32(v0, v0);
          v1 = vmulq_f32(v1, v1);
          break;
        case FUSED_SQRT:
          v0 = vsqrtq_f32(v0);
          v1 = vsqrtq_f32(v1);
          break;
        case FUSED_RECIPROCAL:
          v0 = vdivq_f32(vOne, v0);
          v1 = vdivq_f32(vOne, v1);
          break;
        case FUSED_RELU:
          v0 = vbslq_f32(vcltq_f32(v0, vZero), vZero, v0);
          v1 = vbslq_f32(vcltq_f32(v1, vZero), vZero, v1);
          break;
        case FUSED_RELU6:
          v0 = vbslq_f32(vcltq_f32(v0, s0), s0, v0);
          v1 = vbslq_f32(vcltq_f32(v1, s1), s1, v1);
          v0 = vbslq_f32(vcltq_f32(v0, vSix), v0, vSix);
          v1 = vbslq_f32(vcltq_f32(v1, vSix), v1, vSix);
          break;
        case FUSED_LEAKY_RELU:
          v0 = vbslq_f32(vcltq_f32(v0, vZero), vmulq_f32(v0, s0), v0);
          v1 = vbslq_f32(vcltq_f32(v1, vZero), vmulq_f32(v1, s1), v1);
          break;
        case FUSED_CLIP: {
          float32x4_t r0 = vbslq_f32(vcltq_f32(v0, vClipLow), vClipLow, v0);
          float32x4_t r1 = vbslq_f32(vcltq_f32(v1, vClipLow), vClipLow, v1);
          v0 = vbslq_f32(vcgtq_f32(v0, vClipHigh), vClipHigh, r0);
          v1 = vbslq_f32(vcgtq_f32(v1, vClipHigh), vClipHigh, r1);
          break;
        }
        case FUSED_CEIL:
          v0 = vrndpq_f32(v0);
          v1 = vrndpq_f32(v1);
          break;
        case FUSED_FLOOR:
          v0 = vrndmq_f32(v0);
          v1 = vrndmq_f32(v1);
          break;
        case FUSED_ROUND:
          v0 = vrndaq_f32(v0);
          v1 = vrndaq_f32(v1);
          break;
        case FUSED_EXP:
          v0 = fusedChainClampedExp4F32Neon_(v0);
          v1 = fusedChainClampedExp4F32Neon_(v1);
          break;
        case FUSED_TANH:
          v0 = fusedChainTanh4F32Neon_(v0);
          v1 = fusedChainTanh4F32Neon_(v1);
          break;
        case FUSED_SIGMOID:
          v0 = fusedChainSigmoid4F32Neon_(v0);
          v1 = fusedChainSigmoid4F32Neon_(v1);
          break;
        case FUSED_GELU: {
          const float32x4_t vScale = vdupq_n_f32(sd::math::kernel::kFastGeluScaleF32);
          v0 = vmulq_f32(v0, fusedChainSigmoid4F32Neon_(vmulq_f32(vScale, v0)));
          v1 = vmulq_f32(v1, fusedChainSigmoid4F32Neon_(vmulq_f32(vScale, v1)));
          break;
        }
        case FUSED_SILU:
          v0 = vmulq_f32(fusedChainSigmoid4F32Neon_(v0), v0);
          v1 = vmulq_f32(fusedChainSigmoid4F32Neon_(v1), v1);
          break;
        case FUSED_SWISH:
          v0 = vmulq_f32(v0, fusedChainSigmoid4F32Neon_(v0));
          v1 = vmulq_f32(v1, fusedChainSigmoid4F32Neon_(v1));
          break;
        case FUSED_RSQRT:
          v0 = vdivq_f32(vOne, vsqrtq_f32(v0));
          v1 = vdivq_f32(vOne, vsqrtq_f32(v1));
          break;
        case FUSED_ERF:
          v0 = fusedChainErf4F32Neon_(v0);
          v1 = fusedChainErf4F32Neon_(v1);
          break;
        case FUSED_ERFC:
          v0 = fusedChainErfc4F32Neon_(v0);
          v1 = fusedChainErfc4F32Neon_(v1);
          break;
        case FUSED_SIN:
          fusedChainSinCore2x4Neon_<false>(v0, v1, v0, v1);
          break;
        case FUSED_COS:
          v0 = fusedChainCos4F32Neon_(v0);
          v1 = fusedChainCos4F32Neon_(v1);
          break;
        default:
          break;
      }
    }
    vst1q_f32(z + i, v0);
    vst1q_f32(z + i + 4, v1);
  }
  for (; i + 4 <= stop; i += 4) {
    float32x4_t v = vld1q_f32(x + i);
    for (int m = 0; m < numOps; ++m) {
      float32x4_t s = isScalarOp[m] ? scalarVec[m] : (secondary[m] != nullptr ? vld1q_f32(secondary[m] + i) : vZero);
      switch (codes[m]) {
        case FUSED_ADD:         v = vaddq_f32(v, s); break;
        case FUSED_SUB:         v = vsubq_f32(v, s); break;
        case FUSED_MUL:         v = vmulq_f32(v, s); break;
        case FUSED_DIV:         v = vdivq_f32(v, s); break;
        case FUSED_REVERSE_SUB: v = vsubq_f32(s, v); break;
        case FUSED_REVERSE_DIV: v = vdivq_f32(s, v); break;
        case FUSED_SQUARED_SUB: { float32x4_t d = vsubq_f32(v, s); v = vmulq_f32(d, d); break; }
        case FUSED_NEG:         v = vnegq_f32(v); break;
        case FUSED_ABS:         v = vabsq_f32(v); break;
        case FUSED_SQUARE:      v = vmulq_f32(v, v); break;
        case FUSED_SQRT:        v = vsqrtq_f32(v); break;
        case FUSED_RECIPROCAL:  v = vdivq_f32(vOne, v); break;
        case FUSED_RELU:        v = vbslq_f32(vcltq_f32(v, vZero), vZero, v); break;
        case FUSED_RELU6:
          v = vbslq_f32(vcltq_f32(v, s), s, v);
          v = vbslq_f32(vcltq_f32(v, vSix), v, vSix);
          break;
        case FUSED_LEAKY_RELU:
          v = vbslq_f32(vcltq_f32(v, vZero), vmulq_f32(v, s), v);
          break;
        case FUSED_CLIP: {
          float32x4_t r = vbslq_f32(vcltq_f32(v, vClipLow), vClipLow, v);
          v = vbslq_f32(vcgtq_f32(v, vClipHigh), vClipHigh, r);
          break;
        }
        case FUSED_EXP:         v = fusedChainClampedExp4F32Neon_(v); break;
        case FUSED_TANH:        v = fusedChainTanh4F32Neon_(v); break;
        case FUSED_SIGMOID:     v = fusedChainSigmoid4F32Neon_(v); break;
        case FUSED_GELU:
          v = vmulq_f32(v, fusedChainSigmoid4F32Neon_(vmulq_f32(vdupq_n_f32(sd::math::kernel::kFastGeluScaleF32), v)));
          break;
        case FUSED_SILU:        v = vmulq_f32(fusedChainSigmoid4F32Neon_(v), v); break;
        case FUSED_SWISH:       v = vmulq_f32(v, fusedChainSigmoid4F32Neon_(v)); break;
        case FUSED_RSQRT:       v = vdivq_f32(vOne, vsqrtq_f32(v)); break;
        case FUSED_ERF:         v = fusedChainErf4F32Neon_(v); break;
        case FUSED_ERFC:        v = fusedChainErfc4F32Neon_(v); break;
        case FUSED_SIN:         v = fusedChainSin4F32Neon_(v); break;
        case FUSED_COS:         v = fusedChainCos4F32Neon_(v); break;
        case FUSED_CEIL:        v = vrndpq_f32(v); break;
        case FUSED_FLOOR:       v = vrndmq_f32(v); break;
        case FUSED_ROUND:       v = vrndaq_f32(v); break;
        default: break;
      }
    }
    vst1q_f32(z + i, v);
  }
  for (; i < stop; ++i) {
    float value = x[i];
    for (int m = 0; m < numOps; ++m) {
      float operand = 0.0f;
      if (secondary[m] != nullptr) {
        operand = secondaryScalar[m] ? secondary[m][0] : secondary[m][i];
      } else if (secondaryIsConst[m]) {
        operand = secondaryConstVal[m];
      }
      value = fusedChainStep<float>(codes[m], value, operand, clipLow, clipHigh);
    }
    z[i] = value;
  }
}

static SD_INLINE float32x4_t fusedChainApplyOp4NeonF32_(
    int code, float32x4_t v, float32x4_t s, float32x4_t vZero, float32x4_t vOne, float32x4_t vSix,
    float32x4_t vClipLow, float32x4_t vClipHigh) {
  switch (code) {
    case FUSED_ADD:         return vaddq_f32(v, s);
    case FUSED_SUB:         return vsubq_f32(v, s);
    case FUSED_MUL:         return vmulq_f32(v, s);
    case FUSED_DIV:         return vdivq_f32(v, s);
    case FUSED_REVERSE_SUB: return vsubq_f32(s, v);
    case FUSED_REVERSE_DIV: return vdivq_f32(s, v);
    case FUSED_SQUARED_SUB: { float32x4_t d = vsubq_f32(v, s); return vmulq_f32(d, d); }
    case FUSED_NEG:         return vnegq_f32(v);
    case FUSED_ABS:         return vabsq_f32(v);
    case FUSED_SQUARE:      return vmulq_f32(v, v);
    case FUSED_SQRT:        return vsqrtq_f32(v);
    case FUSED_RECIPROCAL:  return vdivq_f32(vOne, v);
    case FUSED_RELU:        return vbslq_f32(vcltq_f32(v, vZero), vZero, v);
    case FUSED_RELU6:
      v = vbslq_f32(vcltq_f32(v, s), s, v);
      return vbslq_f32(vcltq_f32(v, vSix), v, vSix);
    case FUSED_LEAKY_RELU:
      return vbslq_f32(vcltq_f32(v, vZero), vmulq_f32(v, s), v);
    case FUSED_CLIP: {
      float32x4_t r = vbslq_f32(vcltq_f32(v, vClipLow), vClipLow, v);
      return vbslq_f32(vcgtq_f32(v, vClipHigh), vClipHigh, r);
    }
    case FUSED_EXP:         return fusedChainClampedExp4F32Neon_(v);
    case FUSED_TANH:        return fusedChainTanh4F32Neon_(v);
    case FUSED_SIGMOID:     return fusedChainSigmoid4F32Neon_(v);
    case FUSED_GELU:        return vmulq_f32(v, fusedChainSigmoid4F32Neon_(vmulq_f32(vdupq_n_f32(sd::math::kernel::kFastGeluScaleF32), v)));
    case FUSED_SILU:        return vmulq_f32(fusedChainSigmoid4F32Neon_(v), v);
    case FUSED_SWISH:       return vmulq_f32(v, fusedChainSigmoid4F32Neon_(v));
    case FUSED_RSQRT:       return vdivq_f32(vOne, vsqrtq_f32(v));
    case FUSED_ERF:         return fusedChainErf4F32Neon_(v);
    case FUSED_ERFC:        return fusedChainErfc4F32Neon_(v);
    case FUSED_SIN:         return fusedChainSin4F32Neon_(v);
    case FUSED_COS:         return fusedChainCos4F32Neon_(v);
    case FUSED_CEIL:        return vrndpq_f32(v);
    case FUSED_FLOOR:       return vrndmq_f32(v);
    case FUSED_ROUND:       return vrndaq_f32(v);
    default:                return v;
  }
}

static void fusedChainTransposeStripsNeonF32_(
    const float* x, bool xIsDenseC, float* z, LongType numRows, LongType rowLen, LongType refInnerStride,
    const int* codes, int numOps, const FusedChainSecKind* secKind, const float* const* secondary,
    const bool* secondaryScalar, const bool* secondaryIsConst, const float* secondaryConstVal,
    float clipLow, float clipHigh, LongType tStart, LongType tStop, LongType colBlocks) {
  const float32x4_t vZero = vdupq_n_f32(0.0f);
  const float32x4_t vOne = vdupq_n_f32(1.0f);
  const float32x4_t vSix = vdupq_n_f32(6.0f);
  const float32x4_t vClipLow = vdupq_n_f32(clipLow);
  const float32x4_t vClipHigh = vdupq_n_f32(clipHigh);
  float32x4_t scalarVec[FUSED_CHAIN_MAX_OPS];
  for (int m = 0; m < numOps; ++m) {
    if (secKind[m] == SEC_NONE) {
      if (secondary[m] != nullptr && secondaryScalar[m]) {
        scalarVec[m] = vdupq_n_f32(secondary[m][0]);
      } else if (secondaryIsConst[m]) {
        scalarVec[m] = vdupq_n_f32(secondaryConstVal[m]);
      } else {
        scalarVec[m] = vZero;
      }
    } else {
      scalarVec[m] = vZero;
    }
  }

  bool anySecIsPrimary = false;
  for (int m = 0; m < numOps; ++m) {
    if (secKind[m] == SEC_SAME_STRIDE && secondary[m] == x) {
      anySecIsPrimary = true;
      break;
    }
  }

  const LongType colMid = (colBlocks == 2) ? (((rowLen / 2) / 4) * 4) : rowLen;

  for (LongType task = tStart; task < tStop; ++task) {
    const LongType st = (colBlocks == 1) ? task : (task / colBlocks);
    const LongType cb = (colBlocks == 1) ? 0 : (task % colBlocks);
    const LongType colBegin = (cb == 0) ? 0 : colMid;
    const LongType colEnd = (colBlocks == 1 || cb + 1 == colBlocks) ? rowLen : colMid;
    const LongType r0 = st * 4;
    const LongType rEnd = std::min(r0 + 4, numRows);
    if (rEnd - r0 == 4) {
      float32x4_t rowBcast[FUSED_CHAIN_MAX_OPS][4];
      for (int m = 0; m < numOps; ++m) {
        if (secKind[m] == SEC_ROW_BCAST) {
          for (int kr = 0; kr < 4; ++kr) rowBcast[m][kr] = vdupq_n_f32(secondary[m][r0 + kr]);
        }
      }
      LongType c = colBegin;
      for (; c + 4 <= colEnd; c += 4) {
        float32x4_t v[4];
        float32x4_t xOrig[4];
        if (xIsDenseC) {
          for (int kr = 0; kr < 4; ++kr) v[kr] = vld1q_f32(x + (r0 + kr) * rowLen + c);
        } else {
          fusedChainTranspose4x4RegsNeonF32_(x + r0 + c * refInnerStride, refInnerStride, v);
        }
        if (anySecIsPrimary) {
          for (int kr = 0; kr < 4; ++kr) xOrig[kr] = v[kr];
        }
        for (int m = 0; m < numOps; ++m) {
          const int code = codes[m];
          switch (secKind[m]) {
            case SEC_NONE: {
              const float32x4_t s = scalarVec[m];
              for (int kr = 0; kr < 4; ++kr) {
                v[kr] = fusedChainApplyOp4NeonF32_(code, v[kr], s, vZero, vOne, vSix, vClipLow, vClipHigh);
              }
              break;
            }
            case SEC_FULL_DENSE: {
              const float* secBase = secondary[m] + r0 * rowLen + c;
              for (int kr = 0; kr < 4; ++kr) {
                const float32x4_t s = vld1q_f32(secBase + kr * rowLen);
                v[kr] = fusedChainApplyOp4NeonF32_(code, v[kr], s, vZero, vOne, vSix, vClipLow, vClipHigh);
              }
              break;
            }
            case SEC_SAME_STRIDE: {
              if (secondary[m] == x) {
                for (int kr = 0; kr < 4; ++kr) {
                  v[kr] = fusedChainApplyOp4NeonF32_(code, v[kr], xOrig[kr], vZero, vOne, vSix, vClipLow, vClipHigh);
                }
              } else {
                float32x4_t s[4];
                fusedChainTranspose4x4RegsNeonF32_(secondary[m] + r0 + c * refInnerStride, refInnerStride, s);
                for (int kr = 0; kr < 4; ++kr) {
                  v[kr] = fusedChainApplyOp4NeonF32_(code, v[kr], s[kr], vZero, vOne, vSix, vClipLow, vClipHigh);
                }
              }
              break;
            }
            case SEC_ROW_BCAST: {
              for (int kr = 0; kr < 4; ++kr) {
                v[kr] = fusedChainApplyOp4NeonF32_(code, v[kr], rowBcast[m][kr], vZero, vOne, vSix, vClipLow, vClipHigh);
              }
              break;
            }
            case SEC_OUTER_BCAST: {
              const float32x4_t s = vld1q_f32(secondary[m] + c);
              for (int kr = 0; kr < 4; ++kr) {
                v[kr] = fusedChainApplyOp4NeonF32_(code, v[kr], s, vZero, vOne, vSix, vClipLow, vClipHigh);
              }
              break;
            }
          }
        }
        float* zBase = z + r0 * rowLen + c;
        for (int kr = 0; kr < 4; ++kr) vst1q_f32(zBase + kr * rowLen, v[kr]);
      }
      for (LongType r = r0; r < rEnd; ++r) {
        float* zRow = z + r * rowLen;
        for (LongType j = c; j < colEnd; ++j) {
          const LongType stridedOff = r + j * refInnerStride;
          float value = xIsDenseC ? x[r * rowLen + j] : x[stridedOff];
          for (int m = 0; m < numOps; ++m) {
            float operand = 0.0f;
            switch (secKind[m]) {
              case SEC_FULL_DENSE: operand = secondary[m][r * rowLen + j]; break;
              case SEC_SAME_STRIDE: operand = secondary[m][stridedOff]; break;
              case SEC_ROW_BCAST: operand = secondary[m][r]; break;
              case SEC_OUTER_BCAST: operand = secondary[m][j]; break;
              default:
                if (secondary[m] != nullptr) operand = secondary[m][0];
                else if (secondaryIsConst[m]) operand = secondaryConstVal[m];
                break;
            }
            value = fusedChainStep<float>(codes[m], value, operand, clipLow, clipHigh);
          }
          zRow[j] = value;
        }
      }
    } else {
      for (LongType r = r0; r < rEnd; ++r) {
        float* zRow = z + r * rowLen;
        for (LongType j = colBegin; j < colEnd; ++j) {
          const LongType stridedOff = r + j * refInnerStride;
          float value = xIsDenseC ? x[r * rowLen + j] : x[stridedOff];
          for (int m = 0; m < numOps; ++m) {
            float operand = 0.0f;
            switch (secKind[m]) {
              case SEC_FULL_DENSE: operand = secondary[m][r * rowLen + j]; break;
              case SEC_SAME_STRIDE: operand = secondary[m][stridedOff]; break;
              case SEC_ROW_BCAST: operand = secondary[m][r]; break;
              case SEC_OUTER_BCAST: operand = secondary[m][j]; break;
              default:
                if (secondary[m] != nullptr) operand = secondary[m][0];
                else if (secondaryIsConst[m]) operand = secondaryConstVal[m];
                break;
            }
            value = fusedChainStep<float>(codes[m], value, operand, clipLow, clipHigh);
          }
          zRow[j] = value;
        }
      }
    }
  }
}
#endif

template <typename T>
static void fusedElementwiseChain_(NDArray* input, NDArray* output, const FusedElemOp* ops, int numOps,
                                   NDArray** secondaryInputs, const double* clipMin, const double* clipMax,
                                   const bool* secondaryIsConstant, const double* secondaryConstants) {
  const LongType length = output->lengthOf();
  const int rank = output->rankOf();
  const LongType* zShape = output->shapeOf();
  const LongType* xStrides = input->stridesOf();
  const LongType* zStrides = output->stridesOf();
  const T* x = input->bufferAsT<T>();
  T* z = output->bufferAsT<T>();

  // Same conversion eager clipbyvalue applies to its double bounds.
  const T clipLow = clipMin != nullptr ? static_cast<T>(*clipMin) : static_cast<T>(0);
  const T clipHigh = clipMax != nullptr ? static_cast<T>(*clipMax) : static_cast<T>(0);

  int codes[FUSED_CHAIN_MAX_OPS] = {};
  const T* secondary[FUSED_CHAIN_MAX_OPS] = {};
  bool secondaryScalar[FUSED_CHAIN_MAX_OPS] = {};
  const LongType* secondaryShape[FUSED_CHAIN_MAX_OPS] = {};
  const LongType* secondaryStrides[FUSED_CHAIN_MAX_OPS] = {};
  int secondaryRank[FUSED_CHAIN_MAX_OPS] = {};
  // Per-member secondary with no wired array at all (e.g. relu6's threshold,
  // FusedChainSecondaryPolicy::FUSED_SECONDARY_CONSTANT) -- rounded to T once
  // here, read directly in the hot loop instead of through secondary[m].
  bool secondaryIsConst[FUSED_CHAIN_MAX_OPS] = {};
  T secondaryConstVal[FUSED_CHAIN_MAX_OPS] = {};

  // Linear mode: every operand holds the element of output index i at offset i (or is a scalar).
  bool linear = isFusedChainDenseC(input) && isFusedChainDenseC(output);
  for (int m = 0; m < numOps; m++) {
    codes[m] = static_cast<int>(ops[m]);
    if (!isBinaryFusedOp(ops[m])) continue;
    if (secondaryIsConstant != nullptr && secondaryIsConstant[m]) {
      secondaryIsConst[m] = true;
      secondaryConstVal[m] = static_cast<T>(secondaryConstants[m]);
      continue;
    }
    NDArray* operand = secondaryInputs[m];
    secondary[m] = operand->bufferAsT<T>();
    secondaryScalar[m] = operand->lengthOf() == 1;
    secondaryShape[m] = operand->shapeOf();
    secondaryStrides[m] = operand->stridesOf();
    secondaryRank[m] = operand->rankOf();
    if (!secondaryScalar[m] && !(operand->isSameShape(output) && isFusedChainDenseC(operand))) linear = false;
  }

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if constexpr (std::is_same<T, float>::value) {
    if (linear && length >= 8 && fusedChainHasAvx2_()) {
      bool allAvx2 = true;
      for (int m = 0; m < numOps; ++m) {
        if (!fusedChainOpSupportedAvx2F32_(codes[m])) {
          allAvx2 = false;
          break;
        }
      }
      if (allAvx2) {
        fusedChainRunSpinOrParallel_(length, [&](LongType start, LongType stop) {
          fusedChainLinearRangeAvx2F32_(x, z, codes, numOps, secondary, secondaryScalar,
                                        secondaryIsConst, secondaryConstVal, clipLow, clipHigh, start, stop);
        });
        return;
      }
    }
  }
#elif defined(__aarch64__)
  if constexpr (std::is_same<T, float>::value) {
    if (linear && length >= 4) {
      bool allNeon = true;
      for (int m = 0; m < numOps; ++m) {
        if (!fusedChainOpSupportedNeonF32_(codes[m])) {
          allNeon = false;
          break;
        }
      }
      if (allNeon) {
        fusedChainRunSpinOrParallel_(length, [&](LongType start, LongType stop) {
          fusedChainLinearRangeNeonF32_(x, z, codes, numOps, secondary, secondaryScalar,
                                        secondaryIsConst, secondaryConstVal, clipLow, clipHigh, start, stop);
        });
        return;
      }
    }
  }
#endif

  if (linear) {
    fusedChainRunSpinOrParallel_(length, [&](LongType start, LongType stop) {
      for (LongType i = start; i < stop; ++i) {
        T value = x[i];
        for (int m = 0; m < numOps; ++m) {
          T operand = static_cast<T>(0);
          if (secondary[m] != nullptr) {
            operand = secondaryScalar[m] ? secondary[m][0] : secondary[m][i];
          } else if (secondaryIsConst[m]) {
            operand = secondaryConstVal[m];
          }
          value = fusedChainStep<T>(codes[m], value, operand, clipLow, clipHigh);
        }
        z[i] = value;
      }
    });
    return;
  }

  const bool hasTranscendental = fusedChainHasTranscendental_(codes, numOps);

  // Row/outer-broadcast fast path (e.g. Kokoro/Piper Snake1D [1, C, T] with [1, C, 1] alpha/invAlpha
  // and Piper mask broadcast [1, 1, T]): when input & output are dense C-order [..., rowLen] and every
  // non-scalar secondary is same-shape dense C, tightly-packed row-broadcast [..., numRows, 1], or
  // tightly-packed outer-broadcast [1, ..., 1, rowLen], each row reduces to a contiguous linear
  // AVX2/NEON/portable pass — avoiding per-element INDEX2COORDS + fusedChainBroadcastOffset.
  if (rank >= 2 && isFusedChainDenseC(input) && isFusedChainDenseC(output)) {
    const LongType rowLen = zShape[rank - 1];
    const LongType numRows = rowLen > 0 ? (length / rowLen) : 0;
    if (rowLen >= 1 && numRows >= 1 && numRows * rowLen == length) {
      bool rowBroadcastOk = true;
      bool secondaryRowBcast[FUSED_CHAIN_MAX_OPS] = {};
      bool secondaryOuterBcast[FUSED_CHAIN_MAX_OPS] = {};
      bool secondaryFullSame[FUSED_CHAIN_MAX_OPS] = {};
      for (int m = 0; m < numOps; ++m) {
        if (secondary[m] == nullptr || secondaryScalar[m]) continue;
        NDArray* operand = secondaryInputs[m];
        if (operand->isSameShape(output) && isFusedChainDenseC(operand)) {
          secondaryFullSame[m] = true;
          continue;
        }
        const int oRank = operand->rankOf();
        bool packedC = isFusedChainDenseC(operand);
        if (!packedC) {
          packedC = true;
          LongType expStride = 1;
          for (int d = oRank - 1; d >= 0; --d) {
            const LongType sz = operand->sizeAt(d);
            if (sz <= 1) continue;
            if (operand->strideAt(d) != expStride) { packedC = false; break; }
            expStride *= sz;
          }
        }
        if (packedC && operand->lengthOf() == numRows && oRank >= 2 && oRank <= rank && operand->sizeAt(-1) == 1 &&
            operand->dataBuffer() != output->dataBuffer()) {
          const int shift = rank - oRank;
          bool leadMatch = true;
          for (int d = 0; d < shift; ++d) {
            if (zShape[d] != 1) { leadMatch = false; break; }
          }
          for (int d = 0; leadMatch && d < oRank - 1; ++d) {
            if (operand->sizeAt(d) != zShape[shift + d]) leadMatch = false;
          }
          if (leadMatch) {
            secondaryRowBcast[m] = true;
            continue;
          }
        }
        if (packedC && operand->lengthOf() == rowLen && oRank >= 1 && oRank <= rank && operand->sizeAt(-1) == rowLen &&
            operand->dataBuffer() != output->dataBuffer()) {
          secondaryOuterBcast[m] = true;
          continue;
        }
        rowBroadcastOk = false;
        break;
      }
      if (rowBroadcastOk) {
        auto runRows = [&](LongType rStart, LongType rStop) {
          const T* rowSec[FUSED_CHAIN_MAX_OPS];
          bool rowSecScalar[FUSED_CHAIN_MAX_OPS];
          bool rowSecIsConst[FUSED_CHAIN_MAX_OPS];
          T rowSecConstVal[FUSED_CHAIN_MAX_OPS];
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
          bool useAvx2 = false;
          if constexpr (std::is_same<T, float>::value) {
            if (rowLen >= 8 && fusedChainHasAvx2_()) {
              useAvx2 = true;
              for (int m = 0; m < numOps; ++m) {
                if (!fusedChainOpSupportedAvx2F32_(codes[m])) { useAvx2 = false; break; }
              }
            }
          }
#elif defined(__aarch64__)
          bool useNeon = false;
          if constexpr (std::is_same<T, float>::value) {
            if (rowLen >= 4) {
              useNeon = true;
              for (int m = 0; m < numOps; ++m) {
                if (!fusedChainOpSupportedNeonF32_(codes[m])) { useNeon = false; break; }
              }
            }
          }
#endif
          for (LongType r = rStart; r < rStop; ++r) {
            const LongType rowOff = r * rowLen;
            for (int m = 0; m < numOps; ++m) {
              if (secondaryRowBcast[m]) {
                rowSec[m] = nullptr;
                rowSecScalar[m] = false;
                rowSecIsConst[m] = true;
                rowSecConstVal[m] = secondary[m][r];
              } else if (secondaryOuterBcast[m]) {
                rowSec[m] = secondary[m];
                rowSecScalar[m] = false;
                rowSecIsConst[m] = false;
                rowSecConstVal[m] = static_cast<T>(0);
              } else if (secondaryFullSame[m]) {
                rowSec[m] = secondary[m] + rowOff;
                rowSecScalar[m] = false;
                rowSecIsConst[m] = false;
                rowSecConstVal[m] = static_cast<T>(0);
              } else {
                rowSec[m] = secondary[m];
                rowSecScalar[m] = secondaryScalar[m];
                rowSecIsConst[m] = secondaryIsConst[m];
                rowSecConstVal[m] = secondaryConstVal[m];
              }
            }
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
            if constexpr (std::is_same<T, float>::value) {
              if (useAvx2) {
                fusedChainLinearRangeAvx2F32_(x + rowOff, z + rowOff, codes, numOps, rowSec, rowSecScalar,
                                              rowSecIsConst, rowSecConstVal, clipLow, clipHigh, 0, rowLen);
                continue;
              }
            }
#elif defined(__aarch64__)
            if constexpr (std::is_same<T, float>::value) {
              if (useNeon) {
                fusedChainLinearRangeNeonF32_(x + rowOff, z + rowOff, codes, numOps, rowSec, rowSecScalar,
                                              rowSecIsConst, rowSecConstVal, clipLow, clipHigh, 0, rowLen);
                continue;
              }
            }
#endif
            const T* xRow = x + rowOff;
            T* zRow = z + rowOff;
            for (LongType j = 0; j < rowLen; ++j) {
              T value = xRow[j];
              for (int m = 0; m < numOps; ++m) {
                T operand = static_cast<T>(0);
                if (rowSec[m] != nullptr) {
                  operand = rowSecScalar[m] ? rowSec[m][0] : rowSec[m][j];
                } else if (rowSecIsConst[m]) {
                  operand = rowSecConstVal[m];
                }
                value = fusedChainStep<T>(codes[m], value, operand, clipLow, clipHigh);
              }
              zRow[j] = value;
            }
          }
        };
        fusedChainRunRowRange_(numRows, length, hasTranscendental, runRows);
        return;
      }
    }
  }

  // Strided-operand fast path (e.g. Piper DDSConv permute(0,2,1) [1, 192, 256] views feeding GELU/mask chains):
  // when output is dense C-order [..., numRows, rowLen], input is same-shape (non-aliasing with output),
  // either input or at least one same-shape secondary is strided, and every non-scalar secondary is same-shape
  // (dense C or matching the single strided layout refStrides), row-broadcast [..., numRows, 1], or outer-broadcast
  // [1, ..., 1, rowLen], avoid per-element INDEX2COORDS/COORDS2INDEX.
  // When refStrides is a transposed 2D matrix (refRowStride == 1 && refInnerStride > 1), use 8x8 AVX2 / 4x4 NEON
  // L1-tiled contiguous transpose loads so both SIMD and exact scalar transcendental ops avoid strided cache misses.
  const bool xIsDenseC = isFusedChainDenseC(input);
  if (rank >= 2 && isFusedChainDenseC(output) &&
      input->isSameShape(output) && input->dataBuffer() != output->dataBuffer()) {
    const LongType rowLen = zShape[rank - 1];
    const LongType numRows = rowLen > 0 ? (length / rowLen) : 0;
    if (rowLen >= 1 && numRows >= 1 && numRows * rowLen == length) {
      FusedChainSecKind secKind[FUSED_CHAIN_MAX_OPS] = {};
      const LongType* refStrides = xIsDenseC ? nullptr : xStrides;
      bool stridedFastOk = true;
      for (int m = 0; m < numOps; ++m) {
        if (secondary[m] == nullptr || secondaryScalar[m]) continue;
        NDArray* operand = secondaryInputs[m];
        if (operand->dataBuffer() == output->dataBuffer()) {
          stridedFastOk = false;
          break;
        }
        if (operand->isSameShape(output)) {
          if (isFusedChainDenseC(operand)) {
            secKind[m] = SEC_FULL_DENSE;
            continue;
          }
          if (refStrides == nullptr) {
            refStrides = secondaryStrides[m];
            secKind[m] = SEC_SAME_STRIDE;
            continue;
          }
          bool sameStrides = true;
          for (int d = 0; d < rank; ++d) {
            if (secondaryStrides[m][d] != refStrides[d]) { sameStrides = false; break; }
          }
          if (sameStrides) {
            secKind[m] = SEC_SAME_STRIDE;
            continue;
          }
        }
        const int oRank = operand->rankOf();
        bool packedC = isFusedChainDenseC(operand);
        if (!packedC) {
          packedC = true;
          LongType expStride = 1;
          for (int d = oRank - 1; d >= 0; --d) {
            const LongType sz = operand->sizeAt(d);
            if (sz <= 1) continue;
            if (operand->strideAt(d) != expStride) { packedC = false; break; }
            expStride *= sz;
          }
        }
        if (packedC && operand->lengthOf() == numRows && oRank >= 2 && oRank <= rank && operand->sizeAt(-1) == 1) {
          const int shift = rank - oRank;
          bool leadMatch = true;
          for (int d = 0; d < shift; ++d) {
            if (zShape[d] != 1) { leadMatch = false; break; }
          }
          for (int d = 0; leadMatch && d < oRank - 1; ++d) {
            if (operand->sizeAt(d) != zShape[shift + d]) leadMatch = false;
          }
          if (leadMatch) {
            secKind[m] = SEC_ROW_BCAST;
            continue;
          }
        }
        if (packedC && operand->lengthOf() == rowLen && oRank >= 1 && oRank <= rank && operand->sizeAt(-1) == rowLen) {
          secKind[m] = SEC_OUTER_BCAST;
          continue;
        }
        stridedFastOk = false;
        break;
      }

      if (stridedFastOk && refStrides != nullptr) {
        const LongType refInnerStride = refStrides[rank - 1];
        const LongType refRowStride = refStrides[rank - 2];
        bool leadingOnes = true;
        for (int d = 0; d < rank - 2; ++d) {
          if (zShape[d] != 1) { leadingOnes = false; break; }
        }
        // Transposed 2D matrix sub-case: strided(r, c) == ptr[r + c * refInnerStride].
        if constexpr (std::is_same<T, float>::value) {
          if (leadingOnes && refRowStride == 1 && refInnerStride > 1 && numRows >= 8 && rowLen >= 8) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
            const bool hasAvx2 = fusedChainHasAvx2_();
            if (hasAvx2) {
              bool allAvx2 = true;
              for (int m = 0; m < numOps; ++m) {
                if (!fusedChainOpSupportedAvx2F32_(codes[m])) { allAvx2 = false; break; }
              }
              const LongType numStrips = (numRows + 7) / 8;
              const LongType stripMinElems = hasTranscendental ? 2048 : 4096;
              if (allAvx2) {
                const LongType colBlocks = (hasTranscendental && numStrips >= 8 && numStrips < 32 && rowLen >= 64) ? 2 : 1;
                const LongType totalTasks = numStrips * colBlocks;
                auto runStripsAvx2 = [&](LongType tStart, LongType tStop) {
                  fusedChainTransposeStripsAvx2F32_(
                      x, xIsDenseC, z, numRows, rowLen, refInnerStride,
                      codes, numOps, secKind, secondary, secondaryScalar, secondaryIsConst, secondaryConstVal,
                      clipLow, clipHigh, tStart, tStop, colBlocks);
                };
                fusedChainRunRowRange_(totalTasks, length, hasTranscendental, runStripsAvx2, stripMinElems);
                return;
              }
              auto runStrips = [&](LongType sStart, LongType sStop) {
                alignas(32) float xTile[8][8];
                alignas(32) float sTile[FUSED_CHAIN_MAX_OPS][8][8];
                const float* rowSec[FUSED_CHAIN_MAX_OPS];
                bool rowSecScalar[FUSED_CHAIN_MAX_OPS];
                bool rowSecIsConst[FUSED_CHAIN_MAX_OPS];
                float rowSecConstVal[FUSED_CHAIN_MAX_OPS];
                for (LongType st = sStart; st < sStop; ++st) {
                  const LongType r0 = st * 8;
                  const LongType rEnd = std::min(r0 + 8, numRows);
                  if (rEnd - r0 == 8) {
                    LongType c = 0;
                    for (; c + 8 <= rowLen; c += 8) {
                      if (!xIsDenseC) {
                        fusedChainTranspose8x8LoadAvx2F32_(x + r0 + c * refInnerStride, refInnerStride, xTile);
                      }
                      for (int m = 0; m < numOps; ++m) {
                        if (secKind[m] == SEC_SAME_STRIDE) {
                          fusedChainTranspose8x8LoadAvx2F32_(secondary[m] + r0 + c * refInnerStride, refInnerStride,
                                                             sTile[m]);
                        }
                      }
                      for (int kr = 0; kr < 8; ++kr) {
                        const LongType r = r0 + kr;
                        const LongType zOff = r * rowLen + c;
                        const float* xSrc = xIsDenseC ? (x + zOff) : xTile[kr];
                        for (int m = 0; m < numOps; ++m) {
                          switch (secKind[m]) {
                            case SEC_FULL_DENSE:
                              rowSec[m] = secondary[m] + zOff;
                              rowSecScalar[m] = false;
                              rowSecIsConst[m] = false;
                              rowSecConstVal[m] = 0.0f;
                              break;
                            case SEC_SAME_STRIDE:
                              rowSec[m] = sTile[m][kr];
                              rowSecScalar[m] = false;
                              rowSecIsConst[m] = false;
                              rowSecConstVal[m] = 0.0f;
                              break;
                            case SEC_ROW_BCAST:
                              rowSec[m] = nullptr;
                              rowSecScalar[m] = false;
                              rowSecIsConst[m] = true;
                              rowSecConstVal[m] = secondary[m][r];
                              break;
                            case SEC_OUTER_BCAST:
                              rowSec[m] = secondary[m] + c;
                              rowSecScalar[m] = false;
                              rowSecIsConst[m] = false;
                              rowSecConstVal[m] = 0.0f;
                              break;
                            default:
                              rowSec[m] = secondary[m];
                              rowSecScalar[m] = secondaryScalar[m];
                              rowSecIsConst[m] = secondaryIsConst[m];
                              rowSecConstVal[m] = secondaryConstVal[m];
                              break;
                          }
                        }
                        if (allAvx2) {
                          fusedChainLinearRangeAvx2F32_(xSrc, z + zOff, codes, numOps, rowSec, rowSecScalar,
                                                        rowSecIsConst, rowSecConstVal, clipLow, clipHigh, 0, 8);
                        } else {
                          float* zDst = z + zOff;
                          for (int kc = 0; kc < 8; ++kc) {
                            float value = xSrc[kc];
                            for (int m = 0; m < numOps; ++m) {
                              float operand = 0.0f;
                              if (rowSec[m] != nullptr) {
                                operand = rowSecScalar[m] ? rowSec[m][0] : rowSec[m][kc];
                              } else if (rowSecIsConst[m]) {
                                operand = rowSecConstVal[m];
                              }
                              value = fusedChainStep<float>(codes[m], value, operand, clipLow, clipHigh);
                            }
                            zDst[kc] = value;
                          }
                        }
                      }
                    }
                    // Tail columns for full 8-row strip
                    for (LongType r = r0; r < rEnd; ++r) {
                      float* zRow = z + r * rowLen;
                      for (LongType j = c; j < rowLen; ++j) {
                        const LongType stridedOff = r + j * refInnerStride;
                        float value = xIsDenseC ? x[r * rowLen + j] : x[stridedOff];
                        for (int m = 0; m < numOps; ++m) {
                          float operand = 0.0f;
                          switch (secKind[m]) {
                            case SEC_FULL_DENSE: operand = secondary[m][r * rowLen + j]; break;
                            case SEC_SAME_STRIDE: operand = secondary[m][stridedOff]; break;
                            case SEC_ROW_BCAST: operand = secondary[m][r]; break;
                            case SEC_OUTER_BCAST: operand = secondary[m][j]; break;
                            default:
                              if (secondary[m] != nullptr) operand = secondary[m][0];
                              else if (secondaryIsConst[m]) operand = secondaryConstVal[m];
                              break;
                          }
                          value = fusedChainStep<float>(codes[m], value, operand, clipLow, clipHigh);
                        }
                        zRow[j] = value;
                      }
                    }
                  } else {
                    for (LongType r = r0; r < rEnd; ++r) {
                      float* zRow = z + r * rowLen;
                      for (LongType j = 0; j < rowLen; ++j) {
                        const LongType stridedOff = r + j * refInnerStride;
                        float value = xIsDenseC ? x[r * rowLen + j] : x[stridedOff];
                        for (int m = 0; m < numOps; ++m) {
                          float operand = 0.0f;
                          switch (secKind[m]) {
                            case SEC_FULL_DENSE: operand = secondary[m][r * rowLen + j]; break;
                            case SEC_SAME_STRIDE: operand = secondary[m][stridedOff]; break;
                            case SEC_ROW_BCAST: operand = secondary[m][r]; break;
                            case SEC_OUTER_BCAST: operand = secondary[m][j]; break;
                            default:
                              if (secondary[m] != nullptr) operand = secondary[m][0];
                              else if (secondaryIsConst[m]) operand = secondaryConstVal[m];
                              break;
                          }
                          value = fusedChainStep<float>(codes[m], value, operand, clipLow, clipHigh);
                        }
                        zRow[j] = value;
                      }
                    }
                  }
                }
              };
              fusedChainRunRowRange_(numStrips, length, hasTranscendental, runStrips, stripMinElems);
              return;
            }
#elif defined(__aarch64__)
            bool allNeon = true;
            for (int m = 0; m < numOps; ++m) {
              if (!fusedChainOpSupportedNeonF32_(codes[m])) { allNeon = false; break; }
            }
            const LongType numStrips = (numRows + 3) / 4;
            const LongType stripMinElems = hasTranscendental ? 2048 : 4096;
            if (allNeon) {
              const LongType colBlocks = (hasTranscendental && numStrips >= 8 && numStrips < 32 && rowLen >= 64) ? 2 : 1;
              const LongType totalTasks = numStrips * colBlocks;
              auto runStripsNeon = [&](LongType tStart, LongType tStop) {
                fusedChainTransposeStripsNeonF32_(
                    x, xIsDenseC, z, numRows, rowLen, refInnerStride,
                    codes, numOps, secKind, secondary, secondaryScalar, secondaryIsConst, secondaryConstVal,
                    clipLow, clipHigh, tStart, tStop, colBlocks);
              };
              fusedChainRunRowRange_(totalTasks, length, hasTranscendental, runStripsNeon, stripMinElems);
              return;
            }
            auto runStrips = [&](LongType sStart, LongType sStop) {
              alignas(16) float xTile[4][4];
              alignas(16) float sTile[FUSED_CHAIN_MAX_OPS][4][4];
              const float* rowSec[FUSED_CHAIN_MAX_OPS];
              bool rowSecScalar[FUSED_CHAIN_MAX_OPS];
              bool rowSecIsConst[FUSED_CHAIN_MAX_OPS];
              float rowSecConstVal[FUSED_CHAIN_MAX_OPS];
              for (LongType st = sStart; st < sStop; ++st) {
                const LongType r0 = st * 4;
                const LongType rEnd = std::min(r0 + 4, numRows);
                if (rEnd - r0 == 4) {
                  LongType c = 0;
                  for (; c + 4 <= rowLen; c += 4) {
                    if (!xIsDenseC) {
                      fusedChainTranspose4x4LoadNeonF32_(x + r0 + c * refInnerStride, refInnerStride, xTile);
                    }
                    for (int m = 0; m < numOps; ++m) {
                      if (secKind[m] == SEC_SAME_STRIDE) {
                        fusedChainTranspose4x4LoadNeonF32_(secondary[m] + r0 + c * refInnerStride, refInnerStride,
                                                           sTile[m]);
                      }
                    }
                    for (int kr = 0; kr < 4; ++kr) {
                      const LongType r = r0 + kr;
                      const LongType zOff = r * rowLen + c;
                      const float* xSrc = xIsDenseC ? (x + zOff) : xTile[kr];
                      for (int m = 0; m < numOps; ++m) {
                        switch (secKind[m]) {
                          case SEC_FULL_DENSE:
                            rowSec[m] = secondary[m] + zOff;
                            rowSecScalar[m] = false;
                            rowSecIsConst[m] = false;
                            rowSecConstVal[m] = 0.0f;
                            break;
                          case SEC_SAME_STRIDE:
                            rowSec[m] = sTile[m][kr];
                            rowSecScalar[m] = false;
                            rowSecIsConst[m] = false;
                            rowSecConstVal[m] = 0.0f;
                            break;
                          case SEC_ROW_BCAST:
                            rowSec[m] = nullptr;
                            rowSecScalar[m] = false;
                            rowSecIsConst[m] = true;
                            rowSecConstVal[m] = secondary[m][r];
                            break;
                          case SEC_OUTER_BCAST:
                            rowSec[m] = secondary[m] + c;
                            rowSecScalar[m] = false;
                            rowSecIsConst[m] = false;
                            rowSecConstVal[m] = 0.0f;
                            break;
                          default:
                            rowSec[m] = secondary[m];
                            rowSecScalar[m] = secondaryScalar[m];
                            rowSecIsConst[m] = secondaryIsConst[m];
                            rowSecConstVal[m] = secondaryConstVal[m];
                            break;
                        }
                      }
                      if (allNeon) {
                        fusedChainLinearRangeNeonF32_(xSrc, z + zOff, codes, numOps, rowSec, rowSecScalar,
                                                      rowSecIsConst, rowSecConstVal, clipLow, clipHigh, 0, 4);
                      } else {
                        float* zDst = z + zOff;
                        for (int kc = 0; kc < 4; ++kc) {
                          float value = xSrc[kc];
                          for (int m = 0; m < numOps; ++m) {
                            float operand = 0.0f;
                            if (rowSec[m] != nullptr) {
                              operand = rowSecScalar[m] ? rowSec[m][0] : rowSec[m][kc];
                            } else if (rowSecIsConst[m]) {
                              operand = rowSecConstVal[m];
                            }
                            value = fusedChainStep<float>(codes[m], value, operand, clipLow, clipHigh);
                          }
                          zDst[kc] = value;
                        }
                      }
                    }
                  }
                  for (LongType r = r0; r < rEnd; ++r) {
                    float* zRow = z + r * rowLen;
                    for (LongType j = c; j < rowLen; ++j) {
                      const LongType stridedOff = r + j * refInnerStride;
                      float value = xIsDenseC ? x[r * rowLen + j] : x[stridedOff];
                      for (int m = 0; m < numOps; ++m) {
                        float operand = 0.0f;
                        switch (secKind[m]) {
                          case SEC_FULL_DENSE: operand = secondary[m][r * rowLen + j]; break;
                          case SEC_SAME_STRIDE: operand = secondary[m][stridedOff]; break;
                          case SEC_ROW_BCAST: operand = secondary[m][r]; break;
                          case SEC_OUTER_BCAST: operand = secondary[m][j]; break;
                          default:
                            if (secondary[m] != nullptr) operand = secondary[m][0];
                            else if (secondaryIsConst[m]) operand = secondaryConstVal[m];
                            break;
                        }
                        value = fusedChainStep<float>(codes[m], value, operand, clipLow, clipHigh);
                      }
                      zRow[j] = value;
                    }
                  }
                } else {
                  for (LongType r = r0; r < rEnd; ++r) {
                    float* zRow = z + r * rowLen;
                    for (LongType j = 0; j < rowLen; ++j) {
                      const LongType stridedOff = r + j * refInnerStride;
                      float value = xIsDenseC ? x[r * rowLen + j] : x[stridedOff];
                      for (int m = 0; m < numOps; ++m) {
                        float operand = 0.0f;
                        switch (secKind[m]) {
                          case SEC_FULL_DENSE: operand = secondary[m][r * rowLen + j]; break;
                          case SEC_SAME_STRIDE: operand = secondary[m][stridedOff]; break;
                          case SEC_ROW_BCAST: operand = secondary[m][r]; break;
                          case SEC_OUTER_BCAST: operand = secondary[m][j]; break;
                          default:
                            if (secondary[m] != nullptr) operand = secondary[m][0];
                            else if (secondaryIsConst[m]) operand = secondaryConstVal[m];
                            break;
                        }
                        value = fusedChainStep<float>(codes[m], value, operand, clipLow, clipHigh);
                      }
                      zRow[j] = value;
                    }
                  }
                }
              }
            };
            fusedChainRunRowRange_(numStrips, length, hasTranscendental, runStrips, stripMinElems);
            return;
#endif
          }
        }

        // General strided-row fast path: compute refRowOff once per row (0 INDEX2COORDS in inner loop).
        const int outerRank = rank - 1;
        auto runStridedRows = [&](LongType rStart, LongType rStop) {
          LongType coords[SD_MAX_RANK] = {};
          for (LongType r = rStart; r < rStop; ++r) {
            INDEX2COORDS(r, outerRank, zShape, coords);
            LongType refRowOff = 0;
            for (int d = 0; d < outerRank; ++d) refRowOff += coords[d] * refStrides[d];
            const T* xRow = xIsDenseC ? (x + r * rowLen) : (x + refRowOff);
            T* zRow = z + r * rowLen;
            for (LongType j = 0; j < rowLen; ++j) {
              const LongType refOffJ = j * refInnerStride;
              T value = xIsDenseC ? xRow[j] : xRow[refOffJ];
              for (int m = 0; m < numOps; ++m) {
                T operand = static_cast<T>(0);
                switch (secKind[m]) {
                  case SEC_FULL_DENSE: operand = secondary[m][r * rowLen + j]; break;
                  case SEC_SAME_STRIDE: operand = secondary[m][refRowOff + refOffJ]; break;
                  case SEC_ROW_BCAST: operand = secondary[m][r]; break;
                  case SEC_OUTER_BCAST: operand = secondary[m][j]; break;
                  default:
                    if (secondary[m] != nullptr) operand = secondary[m][0];
                    else if (secondaryIsConst[m]) operand = secondaryConstVal[m];
                    break;
                }
                value = fusedChainStep<T>(codes[m], value, operand, clipLow, clipHigh);
              }
              zRow[j] = value;
            }
          }
        };
        fusedChainRunRowRange_(numRows, length, hasTranscendental, runStridedRows);
        return;
      }
    }
  }

  fusedChainRunSpinOrParallel_(length, [&](LongType start, LongType stop) {
    LongType coords[SD_MAX_RANK] = {};
    for (LongType i = start; i < stop; ++i) {
      INDEX2COORDS(i, rank, zShape, coords);
      LongType xOffset = 0;
      LongType zOffset = 0;
      COORDS2INDEX(rank, xStrides, coords, xOffset);
      COORDS2INDEX(rank, zStrides, coords, zOffset);

      T value = x[xOffset];
      for (int m = 0; m < numOps; ++m) {
        T operand = static_cast<T>(0);
        if (secondary[m] != nullptr) {
          const LongType sOffset = secondaryScalar[m]
                                       ? 0
                                       : fusedChainBroadcastOffset(coords, rank, secondaryShape[m],
                                                                   secondaryStrides[m], secondaryRank[m]);
          operand = secondary[m][sOffset];
        } else if (secondaryIsConst[m]) {
          operand = secondaryConstVal[m];
        }
        value = fusedChainStep<T>(codes[m], value, operand, clipLow, clipHigh);
      }
      z[zOffset] = value;
    }
  });
}

void fusedElementwiseChain(NDArray* input, NDArray* output, const FusedElemOp* ops, int numOps,
                           NDArray** secondaryInputs, const double* clipMin, const double* clipMax,
                           LaunchContext* context, const bool* secondaryIsConstant,
                           const double* secondaryConstants, const int8_t* /*operandSourceTypes*/) {
  // The CPU kernel compiles no per-call program, so the operand source classes describe nothing here.
  const std::string reason = fusedChainUnsupportedReason(input, output, ops, numOps, secondaryInputs, clipMin,
                                                         clipMax, secondaryIsConstant, secondaryConstants);
  if (!reason.empty()) {
    THROW_EXCEPTION(("fused_elementwise_chain: " + reason).c_str());
  }
  if (output->isEmpty()) return;

  std::vector<NDArray*> reads = {input};
  for (int m = 0; m < numOps; m++) {
    if (!isBinaryFusedOp(ops[m])) continue;
    if (secondaryIsConstant != nullptr && secondaryIsConstant[m]) continue;  // no array backs this member.
    reads.push_back(secondaryInputs[m]);
  }

  NDArray::preparePrimaryUse({output}, reads);
  BUILD_SINGLE_SELECTOR(input->dataType(), fusedElementwiseChain_,
                        (input, output, ops, numOps, secondaryInputs, clipMin, clipMax, secondaryIsConstant,
                         secondaryConstants),
                        SD_FLOAT_TYPES);
  NDArray::registerPrimaryUse({output}, reads);
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static __attribute__((target("avx2"))) void fusedUnaryTanhRangeAvx2F32_(const float* x, float* z, LongType start,
                                                                        LongType stop) {
  LongType i = start;
  for (; i + 16 <= stop; i += 16) {
    _mm256_storeu_ps(z + i, fusedChainTanh8F32Avx2_(_mm256_loadu_ps(x + i)));
    _mm256_storeu_ps(z + i + 8, fusedChainTanh8F32Avx2_(_mm256_loadu_ps(x + i + 8)));
  }
  for (; i + 8 <= stop; i += 8) {
    _mm256_storeu_ps(z + i, fusedChainTanh8F32Avx2_(_mm256_loadu_ps(x + i)));
  }
  for (; i < stop; ++i) z[i] = sd::math::sd_tanh<float, float>(x[i]);
}

static __attribute__((target("avx2"))) void fusedUnarySigmoidRangeAvx2F32_(const float* x, float* z, LongType start,
                                                                           LongType stop) {
  LongType i = start;
  for (; i + 16 <= stop; i += 16) {
    _mm256_storeu_ps(z + i, fusedChainSigmoid8F32Avx2_(_mm256_loadu_ps(x + i)));
    _mm256_storeu_ps(z + i + 8, fusedChainSigmoid8F32Avx2_(_mm256_loadu_ps(x + i + 8)));
  }
  for (; i + 8 <= stop; i += 8) {
    _mm256_storeu_ps(z + i, fusedChainSigmoid8F32Avx2_(_mm256_loadu_ps(x + i)));
  }
  for (; i < stop; ++i) z[i] = sd::math::sd_sigmoid<float, float>(x[i]);
}

static __attribute__((target("avx2"))) void fusedGatedTanhSigmoidRangeAvx2F32_(
    const float* a, const float* b, float* z, LongType start, LongType stop) {
  LongType i = start;
  for (; i + 16 <= stop; i += 16) {
    const __m256 t0 = fusedChainTanh8F32Avx2_(_mm256_loadu_ps(a + i));
    const __m256 s0 = fusedChainSigmoid8F32Avx2_(_mm256_loadu_ps(b + i));
    const __m256 t1 = fusedChainTanh8F32Avx2_(_mm256_loadu_ps(a + i + 8));
    const __m256 s1 = fusedChainSigmoid8F32Avx2_(_mm256_loadu_ps(b + i + 8));
    _mm256_storeu_ps(z + i, _mm256_mul_ps(t0, s0));
    _mm256_storeu_ps(z + i + 8, _mm256_mul_ps(t1, s1));
  }
  for (; i + 8 <= stop; i += 8) {
    const __m256 t0 = fusedChainTanh8F32Avx2_(_mm256_loadu_ps(a + i));
    const __m256 s0 = fusedChainSigmoid8F32Avx2_(_mm256_loadu_ps(b + i));
    _mm256_storeu_ps(z + i, _mm256_mul_ps(t0, s0));
  }
  for (; i < stop; ++i) {
    z[i] = sd::math::sd_tanh<float, float>(a[i]) * sd::math::sd_sigmoid<float, float>(b[i]);
  }
}

static __attribute__((target("avx2"))) void fusedUnaryExpRangeAvx2F32_(const float* x, float* z, LongType start,
                                                                       LongType stop) {
  LongType i = start;
  for (; i + 16 <= stop; i += 16) {
    _mm256_storeu_ps(z + i, fusedChainClampedExp8F32Avx2_(_mm256_loadu_ps(x + i)));
    _mm256_storeu_ps(z + i + 8, fusedChainClampedExp8F32Avx2_(_mm256_loadu_ps(x + i + 8)));
  }
  for (; i + 8 <= stop; i += 8) {
    _mm256_storeu_ps(z + i, fusedChainClampedExp8F32Avx2_(_mm256_loadu_ps(x + i)));
  }
  for (; i < stop; ++i) z[i] = sd::math::sd_exp<float, float>(x[i]);
}

static __attribute__((target("avx2"))) void fusedUnaryNegRangeAvx2F32_(const float* x, float* z, LongType start,
                                                                       LongType stop) {
  const __m256 vSignMask = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int32_t>(0x80000000u)));
  LongType i = start;
  for (; i + 16 <= stop; i += 16) {
    _mm256_storeu_ps(z + i, _mm256_xor_ps(_mm256_loadu_ps(x + i), vSignMask));
    _mm256_storeu_ps(z + i + 8, _mm256_xor_ps(_mm256_loadu_ps(x + i + 8), vSignMask));
  }
  for (; i + 8 <= stop; i += 8) {
    _mm256_storeu_ps(z + i, _mm256_xor_ps(_mm256_loadu_ps(x + i), vSignMask));
  }
  for (; i < stop; ++i) z[i] = -x[i];
}

static __attribute__((target("avx2"))) void fusedUnarySqrtRangeAvx2F32_(const float* x, float* z, LongType start,
                                                                        LongType stop) {
  LongType i = start;
  for (; i + 16 <= stop; i += 16) {
    _mm256_storeu_ps(z + i, _mm256_sqrt_ps(_mm256_loadu_ps(x + i)));
    _mm256_storeu_ps(z + i + 8, _mm256_sqrt_ps(_mm256_loadu_ps(x + i + 8)));
  }
  for (; i + 8 <= stop; i += 8) {
    _mm256_storeu_ps(z + i, _mm256_sqrt_ps(_mm256_loadu_ps(x + i)));
  }
  for (; i < stop; ++i) z[i] = std::sqrt(x[i]);
}

static __attribute__((target("avx2"))) void fusedUnaryRsqrtRangeAvx2F32_(const float* x, float* z, LongType start,
                                                                         LongType stop) {
  const __m256 vOne = _mm256_set1_ps(1.0f);
  LongType i = start;
  for (; i + 16 <= stop; i += 16) {
    _mm256_storeu_ps(z + i, _mm256_div_ps(vOne, _mm256_sqrt_ps(_mm256_loadu_ps(x + i))));
    _mm256_storeu_ps(z + i + 8, _mm256_div_ps(vOne, _mm256_sqrt_ps(_mm256_loadu_ps(x + i + 8))));
  }
  for (; i + 8 <= stop; i += 8) {
    _mm256_storeu_ps(z + i, _mm256_div_ps(vOne, _mm256_sqrt_ps(_mm256_loadu_ps(x + i))));
  }
  for (; i < stop; ++i) z[i] = 1.0f / std::sqrt(x[i]);
}

static __attribute__((target("avx2"))) void fusedUnarySquareRangeAvx2F32_(const float* x, float* z, LongType start,
                                                                          LongType stop) {
  LongType i = start;
  for (; i + 16 <= stop; i += 16) {
    const __m256 v0 = _mm256_loadu_ps(x + i);
    const __m256 v1 = _mm256_loadu_ps(x + i + 8);
    _mm256_storeu_ps(z + i, _mm256_mul_ps(v0, v0));
    _mm256_storeu_ps(z + i + 8, _mm256_mul_ps(v1, v1));
  }
  for (; i + 8 <= stop; i += 8) {
    const __m256 v = _mm256_loadu_ps(x + i);
    _mm256_storeu_ps(z + i, _mm256_mul_ps(v, v));
  }
  for (; i < stop; ++i) {
    const float v = x[i];
    z[i] = v * v;
  }
}

// 0-ULP bit-exact 8-wide AVX2 binary32 PreciseGELU matching simdOps::PreciseGELU (ops.h:1088):
//   cube(x) = float(double(x) * double(x) * double(x)) == powf(x, 3.0f) for all 2^32 binary32 values
//   result  = (x * 0.5f) * (1.0f + tanh(sqrt(2/pi) * (x + 0.044715f * cube(x))))  (no FMA)
static SD_INLINE __attribute__((target("avx2"))) __m256 fusedChainPreciseGelu8F32Avx2_(
    __m256 x, __m256 vHalf, __m256 vOne, __m256 vSp, __m256 vCubic) {
  const __m256d dLo = _mm256_cvtps_pd(_mm256_castps256_ps128(x));
  const __m256d dHi = _mm256_cvtps_pd(_mm256_extractf128_ps(x, 1));
  const __m128 cLo = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_mul_pd(dLo, dLo), dLo));
  const __m128 cHi = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_mul_pd(dHi, dHi), dHi));
  const __m256 cube = _mm256_insertf128_ps(_mm256_castps128_ps256(cLo), cHi, 1);
  const __m256 xp = _mm256_add_ps(x, _mm256_mul_ps(vCubic, cube));
  const __m256 t = fusedChainTanh8F32Avx2_(_mm256_mul_ps(vSp, xp));
  return _mm256_mul_ps(_mm256_mul_ps(x, vHalf), _mm256_add_ps(vOne, t));
}

static __attribute__((target("avx2"))) void fusedUnaryPreciseGeluRangeAvx2F32_(const float* x, float* z,
                                                                               LongType start, LongType stop) {
  const float sp = sd::math::sd_sqrt<float, float>(2.0f / static_cast<float>(sd::math::kernel::kPi));
  constexpr float kCubic = static_cast<float>(sd::math::kernel::kTanhGeluCubic);
  const __m256 vHalf = _mm256_set1_ps(0.5f);
  const __m256 vOne = _mm256_set1_ps(1.0f);
  const __m256 vSp = _mm256_set1_ps(sp);
  const __m256 vCubic = _mm256_set1_ps(kCubic);
  LongType i = start;
  for (; i + 16 <= stop; i += 16) {
    _mm256_storeu_ps(z + i, fusedChainPreciseGelu8F32Avx2_(_mm256_loadu_ps(x + i), vHalf, vOne, vSp, vCubic));
    _mm256_storeu_ps(z + i + 8, fusedChainPreciseGelu8F32Avx2_(_mm256_loadu_ps(x + i + 8), vHalf, vOne, vSp, vCubic));
  }
  for (; i + 8 <= stop; i += 8) {
    _mm256_storeu_ps(z + i, fusedChainPreciseGelu8F32Avx2_(_mm256_loadu_ps(x + i), vHalf, vOne, vSp, vCubic));
  }
  for (; i < stop; ++i) {
    const float d1 = x[i];
    const float xpVal = d1 + kCubic * sd::math::sd_pow<float, float, float>(d1, 3.0f);
    z[i] = (d1 / 2.0f) * (1.0f + sd::math::sd_tanh<float, float>(sp * xpVal));
  }
}
#elif defined(__aarch64__)
static SD_INLINE float32x4_t fusedChainPreciseGelu4F32Neon_(
    float32x4_t x, float32x4_t vHalf, float32x4_t vOne, float32x4_t vSp, float32x4_t vCubic) {
  const float64x2_t dLo = vcvt_f64_f32(vget_low_f32(x));
  const float64x2_t dHi = vcvt_f64_f32(vget_high_f32(x));
  const float32x2_t cLo = vcvt_f32_f64(vmulq_f64(vmulq_f64(dLo, dLo), dLo));
  const float32x2_t cHi = vcvt_f32_f64(vmulq_f64(vmulq_f64(dHi, dHi), dHi));
  const float32x4_t cube = vcombine_f32(cLo, cHi);
  const float32x4_t xp = vaddq_f32(x, vmulq_f32(vCubic, cube));
  const float32x4_t t = fusedChainTanh4F32Neon_(vmulq_f32(vSp, xp));
  return vmulq_f32(vmulq_f32(x, vHalf), vaddq_f32(vOne, t));
}
#endif

SD_LIB_HIDDEN void fusedUnaryPreciseGeluRangeF32(const float* x, float* z, LongType start, LongType stop) {
  if (start >= stop) return;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if (stop - start >= 8 && fusedChainHasAvx2_()) {
    fusedUnaryPreciseGeluRangeAvx2F32_(x, z, start, stop);
    return;
  }
#elif defined(__aarch64__)
  const float sp = sd::math::sd_sqrt<float, float>(2.0f / static_cast<float>(sd::math::kernel::kPi));
  constexpr float kCubic = static_cast<float>(sd::math::kernel::kTanhGeluCubic);
  const float32x4_t vHalf = vdupq_n_f32(0.5f);
  const float32x4_t vOne = vdupq_n_f32(1.0f);
  const float32x4_t vSp = vdupq_n_f32(sp);
  const float32x4_t vCubic = vdupq_n_f32(kCubic);
  LongType i = start;
  for (; i + 8 <= stop; i += 8) {
    vst1q_f32(z + i, fusedChainPreciseGelu4F32Neon_(vld1q_f32(x + i), vHalf, vOne, vSp, vCubic));
    vst1q_f32(z + i + 4, fusedChainPreciseGelu4F32Neon_(vld1q_f32(x + i + 4), vHalf, vOne, vSp, vCubic));
  }
  for (; i + 4 <= stop; i += 4) {
    vst1q_f32(z + i, fusedChainPreciseGelu4F32Neon_(vld1q_f32(x + i), vHalf, vOne, vSp, vCubic));
  }
  for (; i < stop; ++i) {
    const float d1 = x[i];
    const float xpVal = d1 + kCubic * sd::math::sd_pow<float, float, float>(d1, 3.0f);
    z[i] = (d1 / 2.0f) * (1.0f + sd::math::sd_tanh<float, float>(sp * xpVal));
  }
  return;
#endif
#if !defined(__aarch64__)
  const float sp = sd::math::sd_sqrt<float, float>(2.0f / static_cast<float>(sd::math::kernel::kPi));
  constexpr float kCubic = static_cast<float>(sd::math::kernel::kTanhGeluCubic);
  for (LongType i = start; i < stop; ++i) {
    const float d1 = x[i];
    const float xpVal = d1 + kCubic * sd::math::sd_pow<float, float, float>(d1, 3.0f);
    z[i] = (d1 / 2.0f) * (1.0f + sd::math::sd_tanh<float, float>(sp * xpVal));
  }
#endif
}

template <typename Fn>
static void fusedUnaryRunTranscendentalSpin_(LongType length, Fn&& fn, LongType wideThreshold = 131072) {
  if (length <= 0) return;
#if defined(__aarch64__)
  constexpr LongType kInlineThreshold = 4096;
#else
  constexpr LongType kInlineThreshold = 2048;
#endif
  if (length <= kInlineThreshold) {
    fn(0, length);
    return;
  }
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  int physMax = std::min(16, envMax);
  if (physMax <= 1) {
    fn(0, length);
    return;
  }
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    LongType total;
    int workers;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->total / c->workers;
    const LongType rem = c->total % c->workers;
    const LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  const bool useDecode = (length <= wideThreshold);
  const int cap = useDecode ? std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()))
                            : std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
  const LongType chunkDiv = useDecode ? 2048 : 4096;
  const int workers =
      static_cast<int>(std::min<LongType>({length, static_cast<LongType>(cap), std::max<LongType>(2, length / chunkDiv)}));
  if (workers > 1) {
    SpinCtx ctx{&fn, length, workers};
    const bool ranSpin = useDecode ? sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)
                                   : sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx);
    if (ranSpin) return;
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, length, 1, std::min<LongType>(length, physMax));
}

SD_LIB_HIDDEN void fusedUnaryTanhRangeF32(const float* x, float* z, LongType start, LongType stop) {
  if (start >= stop) return;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if (stop - start >= 8 && fusedChainHasAvx2_()) {
    fusedUnaryTanhRangeAvx2F32_(x, z, start, stop);
    return;
  }
#elif defined(__aarch64__)
  LongType i = start;
  for (; i + 8 <= stop; i += 8) {
    vst1q_f32(z + i, fusedChainTanh4F32Neon_(vld1q_f32(x + i)));
    vst1q_f32(z + i + 4, fusedChainTanh4F32Neon_(vld1q_f32(x + i + 4)));
  }
  for (; i + 4 <= stop; i += 4) vst1q_f32(z + i, fusedChainTanh4F32Neon_(vld1q_f32(x + i)));
  for (; i < stop; ++i) z[i] = sd::math::sd_tanh<float, float>(x[i]);
  return;
#endif
  for (LongType i = start; i < stop; ++i) z[i] = sd::math::sd_tanh<float, float>(x[i]);
}

SD_LIB_HIDDEN void fusedUnarySigmoidRangeF32(const float* x, float* z, LongType start, LongType stop) {
  if (start >= stop) return;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if (stop - start >= 8 && fusedChainHasAvx2_()) {
    fusedUnarySigmoidRangeAvx2F32_(x, z, start, stop);
    return;
  }
#elif defined(__aarch64__)
  LongType i = start;
  for (; i + 8 <= stop; i += 8) {
    vst1q_f32(z + i, fusedChainSigmoid4F32Neon_(vld1q_f32(x + i)));
    vst1q_f32(z + i + 4, fusedChainSigmoid4F32Neon_(vld1q_f32(x + i + 4)));
  }
  for (; i + 4 <= stop; i += 4) vst1q_f32(z + i, fusedChainSigmoid4F32Neon_(vld1q_f32(x + i)));
  for (; i < stop; ++i) z[i] = sd::math::sd_sigmoid<float, float>(x[i]);
  return;
#endif
  for (LongType i = start; i < stop; ++i) z[i] = sd::math::sd_sigmoid<float, float>(x[i]);
}

SD_LIB_HIDDEN void fusedUnaryExpRangeF32(const float* x, float* z, LongType start, LongType stop) {
  if (start >= stop) return;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if (stop - start >= 8 && fusedChainHasAvx2_()) {
    fusedUnaryExpRangeAvx2F32_(x, z, start, stop);
    return;
  }
#elif defined(__aarch64__)
  LongType i = start;
  for (; i + 8 <= stop; i += 8) {
    vst1q_f32(z + i, fusedChainClampedExp4F32Neon_(vld1q_f32(x + i)));
    vst1q_f32(z + i + 4, fusedChainClampedExp4F32Neon_(vld1q_f32(x + i + 4)));
  }
  for (; i + 4 <= stop; i += 4) vst1q_f32(z + i, fusedChainClampedExp4F32Neon_(vld1q_f32(x + i)));
  for (; i < stop; ++i) z[i] = sd::math::sd_exp<float, float>(x[i]);
  return;
#endif
  for (LongType i = start; i < stop; ++i) z[i] = sd::math::sd_exp<float, float>(x[i]);
}

SD_LIB_HIDDEN void fusedUnaryTanhF32(const float* x, float* z, LongType len) {
  if (len <= 0) return;
  fusedUnaryRunTranscendentalSpin_(len, [&](LongType start, LongType stop) {
    fusedUnaryTanhRangeF32(x, z, start, stop);
  });
}

SD_LIB_HIDDEN void fusedUnarySigmoidF32(const float* x, float* z, LongType len) {
  if (len <= 0) return;
  fusedUnaryRunTranscendentalSpin_(len, [&](LongType start, LongType stop) {
    fusedUnarySigmoidRangeF32(x, z, start, stop);
  });
}

SD_LIB_HIDDEN void fusedGatedTanhSigmoidF32(const float* a, const float* b, float* z, LongType len) {
  if (len <= 0) return;
  // Gated tanh*sigmoid computes 2 transcendentals per element (tanh + sigmoid), so switch to the
  // wide spin pool at 32K elements (64K transcendentals) to saturate all cores on Piper WaveNet flows.
  fusedUnaryRunTranscendentalSpin_(
      len,
      [&](LongType start, LongType stop) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (stop - start >= 8 && fusedChainHasAvx2_()) {
      fusedGatedTanhSigmoidRangeAvx2F32_(a, b, z, start, stop);
      return;
    }
#elif defined(__aarch64__)
    LongType i = start;
    for (; i + 8 <= stop; i += 8) {
      const float32x4_t t0 = fusedChainTanh4F32Neon_(vld1q_f32(a + i));
      const float32x4_t s0 = fusedChainSigmoid4F32Neon_(vld1q_f32(b + i));
      const float32x4_t t1 = fusedChainTanh4F32Neon_(vld1q_f32(a + i + 4));
      const float32x4_t s1 = fusedChainSigmoid4F32Neon_(vld1q_f32(b + i + 4));
      vst1q_f32(z + i, vmulq_f32(t0, s0));
      vst1q_f32(z + i + 4, vmulq_f32(t1, s1));
    }
    for (; i + 4 <= stop; i += 4) {
      const float32x4_t t0 = fusedChainTanh4F32Neon_(vld1q_f32(a + i));
      const float32x4_t s0 = fusedChainSigmoid4F32Neon_(vld1q_f32(b + i));
      vst1q_f32(z + i, vmulq_f32(t0, s0));
    }
    for (; i < stop; ++i) {
      z[i] = sd::math::sd_tanh<float, float>(a[i]) * sd::math::sd_sigmoid<float, float>(b[i]);
    }
    return;
#endif
    for (LongType i = start; i < stop; ++i) {
      z[i] = sd::math::sd_tanh<float, float>(a[i]) * sd::math::sd_sigmoid<float, float>(b[i]);
    }
  },
      /*wideThreshold=*/32768);
}

SD_LIB_HIDDEN void fusedUnaryExpF32(const float* x, float* z, LongType len) {
  if (len <= 0) return;
  fusedUnaryRunTranscendentalSpin_(len, [&](LongType start, LongType stop) {
    fusedUnaryExpRangeF32(x, z, start, stop);
  });
}

SD_LIB_HIDDEN void fusedUnaryNegF32(const float* x, float* z, LongType len) {
  if (len <= 0) return;
  fusedChainRunSpinOrParallel_(len, [&](LongType start, LongType stop) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (stop - start >= 8 && fusedChainHasAvx2_()) {
      fusedUnaryNegRangeAvx2F32_(x, z, start, stop);
      return;
    }
#elif defined(__aarch64__)
    LongType i = start;
    for (; i + 8 <= stop; i += 8) {
      vst1q_f32(z + i, vnegq_f32(vld1q_f32(x + i)));
      vst1q_f32(z + i + 4, vnegq_f32(vld1q_f32(x + i + 4)));
    }
    for (; i + 4 <= stop; i += 4) vst1q_f32(z + i, vnegq_f32(vld1q_f32(x + i)));
    for (; i < stop; ++i) z[i] = -x[i];
    return;
#endif
    for (LongType i = start; i < stop; ++i) z[i] = -x[i];
  });
}

SD_LIB_HIDDEN void fusedUnaryPreciseGeluF32(const float* x, float* z, LongType len) {
  if (len <= 0) return;
  fusedUnaryRunTranscendentalSpin_(len, [&](LongType start, LongType stop) {
    fusedUnaryPreciseGeluRangeF32(x, z, start, stop);
  });
}

SD_LIB_HIDDEN void fusedUnarySqrtF32(const float* x, float* z, LongType len) {
  if (len <= 0) return;
  fusedChainRunSpinOrParallel_(len, [&](LongType start, LongType stop) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (stop - start >= 8 && fusedChainHasAvx2_()) {
      fusedUnarySqrtRangeAvx2F32_(x, z, start, stop);
      return;
    }
#elif defined(__aarch64__)
    LongType i = start;
    for (; i + 8 <= stop; i += 8) {
      vst1q_f32(z + i, vsqrtq_f32(vld1q_f32(x + i)));
      vst1q_f32(z + i + 4, vsqrtq_f32(vld1q_f32(x + i + 4)));
    }
    for (; i + 4 <= stop; i += 4) vst1q_f32(z + i, vsqrtq_f32(vld1q_f32(x + i)));
    for (; i < stop; ++i) z[i] = std::sqrt(x[i]);
    return;
#endif
    for (LongType i = start; i < stop; ++i) z[i] = std::sqrt(x[i]);
  });
}

SD_LIB_HIDDEN void fusedUnaryRsqrtF32(const float* x, float* z, LongType len) {
  if (len <= 0) return;
  fusedChainRunSpinOrParallel_(len, [&](LongType start, LongType stop) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (stop - start >= 8 && fusedChainHasAvx2_()) {
      fusedUnaryRsqrtRangeAvx2F32_(x, z, start, stop);
      return;
    }
#elif defined(__aarch64__)
    const float32x4_t vOne = vdupq_n_f32(1.0f);
    LongType i = start;
    for (; i + 8 <= stop; i += 8) {
      vst1q_f32(z + i, vdivq_f32(vOne, vsqrtq_f32(vld1q_f32(x + i))));
      vst1q_f32(z + i + 4, vdivq_f32(vOne, vsqrtq_f32(vld1q_f32(x + i + 4))));
    }
    for (; i + 4 <= stop; i += 4) vst1q_f32(z + i, vdivq_f32(vOne, vsqrtq_f32(vld1q_f32(x + i))));
    for (; i < stop; ++i) z[i] = 1.0f / std::sqrt(x[i]);
    return;
#endif
    for (LongType i = start; i < stop; ++i) z[i] = 1.0f / std::sqrt(x[i]);
  });
}

SD_LIB_HIDDEN void fusedUnarySquareF32(const float* x, float* z, LongType len) {
  if (len <= 0) return;
  fusedChainRunSpinOrParallel_(len, [&](LongType start, LongType stop) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (stop - start >= 8 && fusedChainHasAvx2_()) {
      fusedUnarySquareRangeAvx2F32_(x, z, start, stop);
      return;
    }
#elif defined(__aarch64__)
    LongType i = start;
    for (; i + 8 <= stop; i += 8) {
      const float32x4_t v0 = vld1q_f32(x + i);
      const float32x4_t v1 = vld1q_f32(x + i + 4);
      vst1q_f32(z + i, vmulq_f32(v0, v0));
      vst1q_f32(z + i + 4, vmulq_f32(v1, v1));
    }
    for (; i + 4 <= stop; i += 4) {
      const float32x4_t v = vld1q_f32(x + i);
      vst1q_f32(z + i, vmulq_f32(v, v));
    }
    for (; i < stop; ++i) {
      const float v = x[i];
      z[i] = v * v;
    }
    return;
#endif
    for (LongType i = start; i < stop; ++i) {
      const float v = x[i];
      z[i] = v * v;
    }
  });
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
