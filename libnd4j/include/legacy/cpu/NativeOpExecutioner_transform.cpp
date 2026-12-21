/* ******************************************************************************
 *
 * Transform operations - uses SD_COMMON_TYPES, SD_FLOAT_TYPES, SD_BOOL_TYPES, SD_STRING_TYPES
 *
 ******************************************************************************/

// Selective rendering - MUST be included before types.h to define HAS_* flags
// Note: string_types.h removed to reduce file size - strings will be added separately later
#include <system/selective_rendering/core.h>
#include <system/selective_rendering/bool_types.h>
#include <system/selective_rendering/float_types.h>
#include <system/selective_rendering/bfloat_types.h>
#include <system/selective_rendering/int_types.h>
#include <system/selective_rendering/uint_types.h>

#include <array/DataTypeUtils.h>

#include <execution/Threads.h>
#include <legacy/NativeOpExecutioner.h>
#include <ops/declarable/OpRegistrator.h>
#include <loops/transform_any.h>
#include <loops/transform_any_fp8.h>
#include <loops/transform_bool.h>
#include <loops/transform_float.h>
#include <loops/transform_same.h>
#include <loops/transform_strict.h>
#include <system/env_functions.h>
#include <types/types.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {
SD_LIB_HIDDEN void fusedUnaryTanhRangeF32(const float* x, float* z, sd::LongType start, sd::LongType stop);
SD_LIB_HIDDEN void fusedUnarySigmoidRangeF32(const float* x, float* z, sd::LongType start, sd::LongType stop);
SD_LIB_HIDDEN void fusedUnaryExpRangeF32(const float* x, float* z, sd::LongType start, sd::LongType stop);
SD_LIB_HIDDEN void fusedUnaryPreciseGeluRangeF32(const float* x, float* z, sd::LongType start, sd::LongType stop);
}  // namespace helpers
}  // namespace ops
}  // namespace sd

namespace {

static inline sd::LongType tfPhysicalThreads_(sd::LongType workItems, sd::LongType minItemsPerThread) {
  if (workItems <= minItemsPerThread) return 1;
  const sd::LongType envMax = std::max<sd::LongType>(1, static_cast<sd::LongType>(sd::env_maxMasterThreads()));
  const sd::LongType physMax = std::min<sd::LongType>(16, envMax);
  const sd::LongType byWork = std::max<sd::LongType>(1, workItems / std::max<sd::LongType>(1, minItemsPerThread));
  return std::max<sd::LongType>(1, std::min<sd::LongType>(physMax, byWork));
}

template <typename Fn>
static void tfRunSpinOrParallelDo_(sd::LongType zLen, bool allowParallelism, Fn&& fn) {
  if (!allowParallelism || zLen <= 1024) {
    fn(0, 1);
    return;
  }
  struct SpinCtx {
    typename std::remove_reference<Fn>::type* fn;
    int numTasks;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    (*c->fn)(static_cast<sd::LongType>(taskId), static_cast<sd::LongType>(c->numTasks));
  };
  if (zLen <= 65536) {
    const int numTasks = static_cast<int>(std::min<sd::LongType>(8, std::max<sd::LongType>(2, zLen / 1024)));
    SpinCtx ctx{&fn, numTasks};
    if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) return;
  } else {
    const int numTasks = static_cast<int>(tfPhysicalThreads_(zLen, 1024));
    if (numTasks > 1) {
      SpinCtx ctx{&fn, numTasks};
      if (sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  }
  const sd::LongType numThreads = tfPhysicalThreads_(zLen, 1024);
  auto func = PRAGMA_THREADS_DO { fn(thread_id, numThreads); };
  samediff::Threads::parallel_do(func, numThreads);
}

#ifdef HAS_FLOAT32
static inline bool tfSameOrDisjointF32_(const float* x, const float* z, sd::LongType n) {
  if (x == z) return true;
  const auto xs = reinterpret_cast<uintptr_t>(x);
  const auto zs = reinterpret_cast<uintptr_t>(z);
  const uintptr_t bytes = static_cast<uintptr_t>(n) * sizeof(float);
  return (xs + bytes <= zs) || (zs + bytes <= xs);
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static bool tfHasAvx2_() {
  static const bool supported = __builtin_cpu_supports("avx2");
  return supported;
}

static __attribute__((target("avx2"))) void tfRoundF32Avx2_(const float* x, float* z, sd::LongType s, sd::LongType e) {
  const __m256 vSign = _mm256_set1_ps(-0.0f);
  const __m256 vHalf = _mm256_set1_ps(0.5f);
  const __m256 vOne = _mm256_set1_ps(1.0f);
  sd::LongType i = s;
  for (; i + 16 <= e; i += 16) {
    const __m256 x0 = _mm256_loadu_ps(x + i);
    const __m256 x1 = _mm256_loadu_ps(x + i + 8);
    const __m256 t0 = _mm256_round_ps(x0, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    const __m256 t1 = _mm256_round_ps(x1, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    const __m256 f0 = _mm256_andnot_ps(vSign, _mm256_sub_ps(x0, t0));
    const __m256 f1 = _mm256_andnot_ps(vSign, _mm256_sub_ps(x1, t1));
    const __m256 b0 = _mm256_cmp_ps(f0, vHalf, _CMP_GE_OQ);
    const __m256 b1 = _mm256_cmp_ps(f1, vHalf, _CMP_GE_OQ);
    const __m256 s0 = _mm256_or_ps(_mm256_and_ps(x0, vSign), vOne);
    const __m256 s1 = _mm256_or_ps(_mm256_and_ps(x1, vSign), vOne);
    _mm256_storeu_ps(z + i, _mm256_blendv_ps(t0, _mm256_add_ps(t0, s0), b0));
    _mm256_storeu_ps(z + i + 8, _mm256_blendv_ps(t1, _mm256_add_ps(t1, s1), b1));
  }
  for (; i + 8 <= e; i += 8) {
    const __m256 x0 = _mm256_loadu_ps(x + i);
    const __m256 t0 = _mm256_round_ps(x0, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    const __m256 f0 = _mm256_andnot_ps(vSign, _mm256_sub_ps(x0, t0));
    const __m256 b0 = _mm256_cmp_ps(f0, vHalf, _CMP_GE_OQ);
    const __m256 s0 = _mm256_or_ps(_mm256_and_ps(x0, vSign), vOne);
    _mm256_storeu_ps(z + i, _mm256_blendv_ps(t0, _mm256_add_ps(t0, s0), b0));
  }
  for (; i < e; ++i) z[i] = roundf(x[i]);
}

template <int Mode>
static __attribute__((target("avx2"))) void tfRoundModeF32Avx2_(const float* x, float* z, sd::LongType s, sd::LongType e) {
  sd::LongType i = s;
  for (; i + 32 <= e; i += 32) {
    _mm256_storeu_ps(z + i, _mm256_round_ps(_mm256_loadu_ps(x + i), Mode));
    _mm256_storeu_ps(z + i + 8, _mm256_round_ps(_mm256_loadu_ps(x + i + 8), Mode));
    _mm256_storeu_ps(z + i + 16, _mm256_round_ps(_mm256_loadu_ps(x + i + 16), Mode));
    _mm256_storeu_ps(z + i + 24, _mm256_round_ps(_mm256_loadu_ps(x + i + 24), Mode));
  }
  for (; i + 8 <= e; i += 8) {
    _mm256_storeu_ps(z + i, _mm256_round_ps(_mm256_loadu_ps(x + i), Mode));
  }
  for (; i < e; ++i) {
    if constexpr (Mode == (_MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC)) {
      z[i] = floorf(x[i]);
    } else if constexpr (Mode == (_MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC)) {
      z[i] = ceilf(x[i]);
    } else {
      z[i] = rintf(x[i]);
    }
  }
}

static __attribute__((target("avx2"))) void tfClipF32Avx2_(
    const float* x, float* z, float lo, float hi, sd::LongType s, sd::LongType e) {
  const __m256 vLo = _mm256_set1_ps(lo);
  const __m256 vHi = _mm256_set1_ps(hi);
  sd::LongType i = s;
  for (; i + 16 <= e; i += 16) {
    const __m256 v0 = _mm256_loadu_ps(x + i);
    const __m256 v1 = _mm256_loadu_ps(x + i + 8);
    __m256 r0 = _mm256_blendv_ps(v0, vLo, _mm256_cmp_ps(v0, vLo, _CMP_LT_OQ));
    __m256 r1 = _mm256_blendv_ps(v1, vLo, _mm256_cmp_ps(v1, vLo, _CMP_LT_OQ));
    r0 = _mm256_blendv_ps(r0, vHi, _mm256_cmp_ps(v0, vHi, _CMP_GT_OQ));
    r1 = _mm256_blendv_ps(r1, vHi, _mm256_cmp_ps(v1, vHi, _CMP_GT_OQ));
    _mm256_storeu_ps(z + i, r0);
    _mm256_storeu_ps(z + i + 8, r1);
  }
  for (; i + 8 <= e; i += 8) {
    const __m256 v0 = _mm256_loadu_ps(x + i);
    __m256 r0 = _mm256_blendv_ps(v0, vLo, _mm256_cmp_ps(v0, vLo, _CMP_LT_OQ));
    r0 = _mm256_blendv_ps(r0, vHi, _mm256_cmp_ps(v0, vHi, _CMP_GT_OQ));
    _mm256_storeu_ps(z + i, r0);
  }
  for (; i < e; ++i) {
    const float v = x[i];
    z[i] = (v > hi) ? hi : ((v < lo) ? lo : v);
  }
}

static __attribute__((target("avx2"))) void tfAbsF32Avx2_(const float* x, float* z, sd::LongType s, sd::LongType e) {
  const __m256 vSign = _mm256_set1_ps(-0.0f);
  sd::LongType i = s;
  for (; i + 16 <= e; i += 16) {
    _mm256_storeu_ps(z + i, _mm256_andnot_ps(vSign, _mm256_loadu_ps(x + i)));
    _mm256_storeu_ps(z + i + 8, _mm256_andnot_ps(vSign, _mm256_loadu_ps(x + i + 8)));
  }
  for (; i + 8 <= e; i += 8) _mm256_storeu_ps(z + i, _mm256_andnot_ps(vSign, _mm256_loadu_ps(x + i)));
  for (; i < e; ++i) z[i] = fabsf(x[i]);
}

static __attribute__((target("avx2"))) void tfNegF32Avx2_(const float* x, float* z, sd::LongType s, sd::LongType e) {
  const __m256 vSign = _mm256_set1_ps(-0.0f);
  sd::LongType i = s;
  for (; i + 16 <= e; i += 16) {
    _mm256_storeu_ps(z + i, _mm256_xor_ps(vSign, _mm256_loadu_ps(x + i)));
    _mm256_storeu_ps(z + i + 8, _mm256_xor_ps(vSign, _mm256_loadu_ps(x + i + 8)));
  }
  for (; i + 8 <= e; i += 8) _mm256_storeu_ps(z + i, _mm256_xor_ps(vSign, _mm256_loadu_ps(x + i)));
  for (; i < e; ++i) z[i] = -x[i];
}

static __attribute__((target("avx2"))) void tfSquareF32Avx2_(const float* x, float* z, sd::LongType s, sd::LongType e) {
  sd::LongType i = s;
  for (; i + 16 <= e; i += 16) {
    const __m256 v0 = _mm256_loadu_ps(x + i);
    const __m256 v1 = _mm256_loadu_ps(x + i + 8);
    _mm256_storeu_ps(z + i, _mm256_mul_ps(v0, v0));
    _mm256_storeu_ps(z + i + 8, _mm256_mul_ps(v1, v1));
  }
  for (; i + 8 <= e; i += 8) {
    const __m256 v0 = _mm256_loadu_ps(x + i);
    _mm256_storeu_ps(z + i, _mm256_mul_ps(v0, v0));
  }
  for (; i < e; ++i) z[i] = x[i] * x[i];
}

static __attribute__((target("avx2"))) void tfReciprocalF32Avx2_(const float* x, float* z, sd::LongType s, sd::LongType e) {
  const __m256 vOne = _mm256_set1_ps(1.0f);
  sd::LongType i = s;
  for (; i + 16 <= e; i += 16) {
    _mm256_storeu_ps(z + i, _mm256_div_ps(vOne, _mm256_loadu_ps(x + i)));
    _mm256_storeu_ps(z + i + 8, _mm256_div_ps(vOne, _mm256_loadu_ps(x + i + 8)));
  }
  for (; i + 8 <= e; i += 8) _mm256_storeu_ps(z + i, _mm256_div_ps(vOne, _mm256_loadu_ps(x + i)));
  for (; i < e; ++i) z[i] = 1.0f / x[i];
}

static __attribute__((target("avx2"))) void tfSqrtF32Avx2_(const float* x, float* z, sd::LongType s, sd::LongType e) {
  sd::LongType i = s;
  for (; i + 16 <= e; i += 16) {
    _mm256_storeu_ps(z + i, _mm256_sqrt_ps(_mm256_loadu_ps(x + i)));
    _mm256_storeu_ps(z + i + 8, _mm256_sqrt_ps(_mm256_loadu_ps(x + i + 8)));
  }
  for (; i + 8 <= e; i += 8) _mm256_storeu_ps(z + i, _mm256_sqrt_ps(_mm256_loadu_ps(x + i)));
  for (; i < e; ++i) z[i] = sqrtf(x[i]);
}

static __attribute__((target("avx2"))) void tfRSqrtF32Avx2_(const float* x, float* z, sd::LongType s, sd::LongType e) {
  const __m256 vOne = _mm256_set1_ps(1.0f);
  sd::LongType i = s;
  for (; i + 16 <= e; i += 16) {
    _mm256_storeu_ps(z + i, _mm256_div_ps(vOne, _mm256_sqrt_ps(_mm256_loadu_ps(x + i))));
    _mm256_storeu_ps(z + i + 8, _mm256_div_ps(vOne, _mm256_sqrt_ps(_mm256_loadu_ps(x + i + 8))));
  }
  for (; i + 8 <= e; i += 8) _mm256_storeu_ps(z + i, _mm256_div_ps(vOne, _mm256_sqrt_ps(_mm256_loadu_ps(x + i))));
  for (; i < e; ++i) z[i] = 1.0f / sqrtf(x[i]);
}
#elif defined(__aarch64__)
static void tfRoundF32Neon_(const float* x, float* z, sd::LongType s, sd::LongType e) {
  sd::LongType i = s;
  for (; i + 16 <= e; i += 16) {
    vst1q_f32(z + i, vrndaq_f32(vld1q_f32(x + i)));
    vst1q_f32(z + i + 4, vrndaq_f32(vld1q_f32(x + i + 4)));
    vst1q_f32(z + i + 8, vrndaq_f32(vld1q_f32(x + i + 8)));
    vst1q_f32(z + i + 12, vrndaq_f32(vld1q_f32(x + i + 12)));
  }
  for (; i + 4 <= e; i += 4) vst1q_f32(z + i, vrndaq_f32(vld1q_f32(x + i)));
  for (; i < e; ++i) z[i] = roundf(x[i]);
}

static void tfFloorF32Neon_(const float* x, float* z, sd::LongType s, sd::LongType e) {
  sd::LongType i = s;
  for (; i + 16 <= e; i += 16) {
    vst1q_f32(z + i, vrndmq_f32(vld1q_f32(x + i)));
    vst1q_f32(z + i + 4, vrndmq_f32(vld1q_f32(x + i + 4)));
    vst1q_f32(z + i + 8, vrndmq_f32(vld1q_f32(x + i + 8)));
    vst1q_f32(z + i + 12, vrndmq_f32(vld1q_f32(x + i + 12)));
  }
  for (; i + 4 <= e; i += 4) vst1q_f32(z + i, vrndmq_f32(vld1q_f32(x + i)));
  for (; i < e; ++i) z[i] = floorf(x[i]);
}

static void tfCeilF32Neon_(const float* x, float* z, sd::LongType s, sd::LongType e) {
  sd::LongType i = s;
  for (; i + 16 <= e; i += 16) {
    vst1q_f32(z + i, vrndpq_f32(vld1q_f32(x + i)));
    vst1q_f32(z + i + 4, vrndpq_f32(vld1q_f32(x + i + 4)));
    vst1q_f32(z + i + 8, vrndpq_f32(vld1q_f32(x + i + 8)));
    vst1q_f32(z + i + 12, vrndpq_f32(vld1q_f32(x + i + 12)));
  }
  for (; i + 4 <= e; i += 4) vst1q_f32(z + i, vrndpq_f32(vld1q_f32(x + i)));
  for (; i < e; ++i) z[i] = ceilf(x[i]);
}

static void tfRintF32Neon_(const float* x, float* z, sd::LongType s, sd::LongType e) {
  sd::LongType i = s;
  for (; i + 16 <= e; i += 16) {
    vst1q_f32(z + i, vrndiq_f32(vld1q_f32(x + i)));
    vst1q_f32(z + i + 4, vrndiq_f32(vld1q_f32(x + i + 4)));
    vst1q_f32(z + i + 8, vrndiq_f32(vld1q_f32(x + i + 8)));
    vst1q_f32(z + i + 12, vrndiq_f32(vld1q_f32(x + i + 12)));
  }
  for (; i + 4 <= e; i += 4) vst1q_f32(z + i, vrndiq_f32(vld1q_f32(x + i)));
  for (; i < e; ++i) z[i] = rintf(x[i]);
}

static void tfClipF32Neon_(const float* x, float* z, float lo, float hi, sd::LongType s, sd::LongType e) {
  const float32x4_t vLo = vdupq_n_f32(lo);
  const float32x4_t vHi = vdupq_n_f32(hi);
  sd::LongType i = s;
  for (; i + 8 <= e; i += 8) {
    const float32x4_t v0 = vld1q_f32(x + i);
    const float32x4_t v1 = vld1q_f32(x + i + 4);
    float32x4_t r0 = vbslq_f32(vcltq_f32(v0, vLo), vLo, v0);
    float32x4_t r1 = vbslq_f32(vcltq_f32(v1, vLo), vLo, v1);
    r0 = vbslq_f32(vcgtq_f32(v0, vHi), vHi, r0);
    r1 = vbslq_f32(vcgtq_f32(v1, vHi), vHi, r1);
    vst1q_f32(z + i, r0);
    vst1q_f32(z + i + 4, r1);
  }
  for (; i + 4 <= e; i += 4) {
    const float32x4_t v0 = vld1q_f32(x + i);
    float32x4_t r0 = vbslq_f32(vcltq_f32(v0, vLo), vLo, v0);
    r0 = vbslq_f32(vcgtq_f32(v0, vHi), vHi, r0);
    vst1q_f32(z + i, r0);
  }
  for (; i < e; ++i) {
    const float v = x[i];
    z[i] = (v > hi) ? hi : ((v < lo) ? lo : v);
  }
}

static void tfAbsF32Neon_(const float* x, float* z, sd::LongType s, sd::LongType e) {
  sd::LongType i = s;
  for (; i + 16 <= e; i += 16) {
    vst1q_f32(z + i, vabsq_f32(vld1q_f32(x + i)));
    vst1q_f32(z + i + 4, vabsq_f32(vld1q_f32(x + i + 4)));
    vst1q_f32(z + i + 8, vabsq_f32(vld1q_f32(x + i + 8)));
    vst1q_f32(z + i + 12, vabsq_f32(vld1q_f32(x + i + 12)));
  }
  for (; i + 4 <= e; i += 4) vst1q_f32(z + i, vabsq_f32(vld1q_f32(x + i)));
  for (; i < e; ++i) z[i] = fabsf(x[i]);
}

static void tfNegF32Neon_(const float* x, float* z, sd::LongType s, sd::LongType e) {
  sd::LongType i = s;
  for (; i + 16 <= e; i += 16) {
    vst1q_f32(z + i, vnegq_f32(vld1q_f32(x + i)));
    vst1q_f32(z + i + 4, vnegq_f32(vld1q_f32(x + i + 4)));
    vst1q_f32(z + i + 8, vnegq_f32(vld1q_f32(x + i + 8)));
    vst1q_f32(z + i + 12, vnegq_f32(vld1q_f32(x + i + 12)));
  }
  for (; i + 4 <= e; i += 4) vst1q_f32(z + i, vnegq_f32(vld1q_f32(x + i)));
  for (; i < e; ++i) z[i] = -x[i];
}

static void tfSquareF32Neon_(const float* x, float* z, sd::LongType s, sd::LongType e) {
  sd::LongType i = s;
  for (; i + 16 <= e; i += 16) {
    const float32x4_t v0 = vld1q_f32(x + i);
    const float32x4_t v1 = vld1q_f32(x + i + 4);
    const float32x4_t v2 = vld1q_f32(x + i + 8);
    const float32x4_t v3 = vld1q_f32(x + i + 12);
    vst1q_f32(z + i, vmulq_f32(v0, v0));
    vst1q_f32(z + i + 4, vmulq_f32(v1, v1));
    vst1q_f32(z + i + 8, vmulq_f32(v2, v2));
    vst1q_f32(z + i + 12, vmulq_f32(v3, v3));
  }
  for (; i + 4 <= e; i += 4) {
    const float32x4_t v0 = vld1q_f32(x + i);
    vst1q_f32(z + i, vmulq_f32(v0, v0));
  }
  for (; i < e; ++i) z[i] = x[i] * x[i];
}

static void tfReciprocalF32Neon_(const float* x, float* z, sd::LongType s, sd::LongType e) {
  const float32x4_t vOne = vdupq_n_f32(1.0f);
  sd::LongType i = s;
  for (; i + 8 <= e; i += 8) {
    vst1q_f32(z + i, vdivq_f32(vOne, vld1q_f32(x + i)));
    vst1q_f32(z + i + 4, vdivq_f32(vOne, vld1q_f32(x + i + 4)));
  }
  for (; i + 4 <= e; i += 4) vst1q_f32(z + i, vdivq_f32(vOne, vld1q_f32(x + i)));
  for (; i < e; ++i) z[i] = 1.0f / x[i];
}

static void tfSqrtF32Neon_(const float* x, float* z, sd::LongType s, sd::LongType e) {
  sd::LongType i = s;
  for (; i + 8 <= e; i += 8) {
    vst1q_f32(z + i, vsqrtq_f32(vld1q_f32(x + i)));
    vst1q_f32(z + i + 4, vsqrtq_f32(vld1q_f32(x + i + 4)));
  }
  for (; i + 4 <= e; i += 4) vst1q_f32(z + i, vsqrtq_f32(vld1q_f32(x + i)));
  for (; i < e; ++i) z[i] = sqrtf(x[i]);
}

static void tfRSqrtF32Neon_(const float* x, float* z, sd::LongType s, sd::LongType e) {
  const float32x4_t vOne = vdupq_n_f32(1.0f);
  sd::LongType i = s;
  for (; i + 8 <= e; i += 8) {
    vst1q_f32(z + i, vdivq_f32(vOne, vsqrtq_f32(vld1q_f32(x + i))));
    vst1q_f32(z + i + 4, vdivq_f32(vOne, vsqrtq_f32(vld1q_f32(x + i + 4))));
  }
  for (; i + 4 <= e; i += 4) vst1q_f32(z + i, vdivq_f32(vOne, vsqrtq_f32(vld1q_f32(x + i))));
  for (; i < e; ++i) z[i] = 1.0f / sqrtf(x[i]);
}
#endif

static bool tryRunFastTransformSameF32_(int opNum, const void* hX, const sd::LongType* hXShapeInfo,
                                        void* hZ, const sd::LongType* hZShapeInfo, void* extraParams) {
  if (opNum != sd::transform::Round && opNum != sd::transform::Floor && opNum != sd::transform::Ceiling &&
      opNum != sd::transform::Abs && opNum != sd::transform::Neg && opNum != sd::transform::Square &&
      opNum != sd::transform::Reciprocal &&
      !(opNum == sd::transform::ClipByValue && extraParams != nullptr)) {
    return false;
  }
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if (!tfHasAvx2_()) return false;
#elif !defined(__aarch64__)
  return false;
#endif
  if (!shape::isDenseRowMajor(hXShapeInfo) || !shape::isDenseRowMajor(hZShapeInfo)) return false;
  const sd::LongType len = shape::length(hZShapeInfo);
  if (len <= 0 || shape::length(hXShapeInfo) != len) return false;
  const auto* x = static_cast<const float*>(hX);
  auto* z = static_cast<float*>(hZ);
  if (!tfSameOrDisjointF32_(x, z, len)) return false;

  const float clipLo = (opNum == sd::transform::ClipByValue) ? static_cast<const float*>(extraParams)[0] : 0.0f;
  const float clipHi = (opNum == sd::transform::ClipByValue) ? static_cast<const float*>(extraParams)[1] : 0.0f;
  tfRunSpinOrParallelDo_(len, true, [&](sd::LongType tid, sd::LongType nT) {
    const sd::LongType s = (tid * len) / nT;
    const sd::LongType e = ((tid + 1) * len) / nT;
    if (s >= e) return;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (opNum == sd::transform::Round) tfRoundF32Avx2_(x, z, s, e);
    else if (opNum == sd::transform::Floor) tfRoundModeF32Avx2_<_MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC>(x, z, s, e);
    else if (opNum == sd::transform::Ceiling) tfRoundModeF32Avx2_<_MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC>(x, z, s, e);
    else if (opNum == sd::transform::Abs) tfAbsF32Avx2_(x, z, s, e);
    else if (opNum == sd::transform::Neg) tfNegF32Avx2_(x, z, s, e);
    else if (opNum == sd::transform::Square) tfSquareF32Avx2_(x, z, s, e);
    else if (opNum == sd::transform::Reciprocal) tfReciprocalF32Avx2_(x, z, s, e);
    else tfClipF32Avx2_(x, z, clipLo, clipHi, s, e);
#elif defined(__aarch64__)
    if (opNum == sd::transform::Round) tfRoundF32Neon_(x, z, s, e);
    else if (opNum == sd::transform::Floor) tfFloorF32Neon_(x, z, s, e);
    else if (opNum == sd::transform::Ceiling) tfCeilF32Neon_(x, z, s, e);
    else if (opNum == sd::transform::Abs) tfAbsF32Neon_(x, z, s, e);
    else if (opNum == sd::transform::Neg) tfNegF32Neon_(x, z, s, e);
    else if (opNum == sd::transform::Square) tfSquareF32Neon_(x, z, s, e);
    else if (opNum == sd::transform::Reciprocal) tfReciprocalF32Neon_(x, z, s, e);
    else tfClipF32Neon_(x, z, clipLo, clipHi, s, e);
#endif
  });
  return true;
}

static bool tryRunFastTransformFloatF32_(int opNum, const void* hX, const sd::LongType* hXShapeInfo,
                                         void* hZ, const sd::LongType* hZShapeInfo) {
  if (opNum != sd::transform::Sqrt && opNum != sd::transform::RSqrt) return false;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if (!tfHasAvx2_()) return false;
#elif !defined(__aarch64__)
  return false;
#endif
  if (!shape::isDenseRowMajor(hXShapeInfo) || !shape::isDenseRowMajor(hZShapeInfo)) return false;
  const sd::LongType len = shape::length(hZShapeInfo);
  if (len <= 0 || shape::length(hXShapeInfo) != len) return false;
  const auto* x = static_cast<const float*>(hX);
  auto* z = static_cast<float*>(hZ);
  if (!tfSameOrDisjointF32_(x, z, len)) return false;

  tfRunSpinOrParallelDo_(len, true, [&](sd::LongType tid, sd::LongType nT) {
    const sd::LongType s = (tid * len) / nT;
    const sd::LongType e = ((tid + 1) * len) / nT;
    if (s >= e) return;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    if (opNum == sd::transform::Sqrt) tfSqrtF32Avx2_(x, z, s, e);
    else tfRSqrtF32Avx2_(x, z, s, e);
#elif defined(__aarch64__)
    if (opNum == sd::transform::Sqrt) tfSqrtF32Neon_(x, z, s, e);
    else tfRSqrtF32Neon_(x, z, s, e);
#endif
  });
  return true;
}

// Flat dense-C-contiguous fast path for float32 TransformStrict ops: eliminates
// per-element INDEX2COORDS/COORDS2INDEX overhead in TransformLoops while calling the
// exact same host libm / sd::math functions (0-ULP bit-exact with all CPU lanes).
static bool tryRunFastTransformStrictF32_(int opNum, const void* hX, const sd::LongType* hXShapeInfo,
                                          void* hZ, const sd::LongType* hZShapeInfo) {
  switch (opNum) {
    case sd::transform::Rint:
    case sd::transform::Sin:
    case sd::transform::Cosine:
    case sd::transform::Exp:
    case sd::transform::Log:
    case sd::transform::Tanh:
    case sd::transform::Sigmoid:
    case sd::transform::SoftPlus:
    case sd::transform::Erf:
    case sd::transform::ATan:
    case sd::transform::SoftSign:
    case sd::transform::GELU:
    case sd::transform::PreciseGELU:
      break;
    default:
      return false;
  }
  if (!shape::isDenseRowMajor(hZShapeInfo)) return false;
  const sd::LongType len = shape::length(hZShapeInfo);
  if (len <= 0 || shape::length(hXShapeInfo) != len) return false;
  const auto* x = static_cast<const float*>(hX);
  auto* z = static_cast<float*>(hZ);
  const bool xDense = shape::isDenseRowMajor(hXShapeInfo);
  if (xDense && !tfSameOrDisjointF32_(x, z, len)) return false;

  if (!xDense) {
    if (!shape::shapeEquals(hXShapeInfo, hZShapeInfo)) return false;
    const int rank = shape::rank(hXShapeInfo);
    if (rank < 2 || rank > SD_MAX_RANK) return false;
    const sd::LongType* xShape = shape::shapeOf(hXShapeInfo);
    const sd::LongType* xStride = shape::stride(hXShapeInfo);
    const sd::LongType innerLen = xShape[rank - 1];
    const sd::LongType xInnerStride = xStride[rank - 1];
    if (innerLen <= 0) return false;
    if (x == z) return false;
    const sd::LongType numRows = len / innerLen;
    const int outerRank = rank - 1;
    auto runRowRange = [&](sd::LongType tid, sd::LongType nT) {
      const sd::LongType r0 = (tid * numRows) / nT;
      const sd::LongType r1 = ((tid + 1) * numRows) / nT;
      sd::LongType coords[SD_MAX_RANK];
      for (sd::LongType row = r0; row < r1; ++row) {
        INDEX2COORDS(row, outerRank, xShape, coords);
        sd::LongType xOff = 0;
        for (int d = 0; d < outerRank; ++d) xOff += coords[d] * xStride[d];
        const float* xRow = x + xOff;
        float* zRow = z + row * innerLen;
        switch (opNum) {
          case sd::transform::Rint:
            for (sd::LongType i = 0; i < innerLen; ++i) zRow[i] = rintf(xRow[i * xInnerStride]);
            break;
          case sd::transform::Sin:
            for (sd::LongType i = 0; i < innerLen; ++i) zRow[i] = sinf(xRow[i * xInnerStride]);
            break;
          case sd::transform::Cosine:
            for (sd::LongType i = 0; i < innerLen; ++i) zRow[i] = cosf(xRow[i * xInnerStride]);
            break;
          case sd::transform::Exp:
            if (xInnerStride == 1) sd::ops::helpers::fusedUnaryExpRangeF32(xRow, zRow, 0, innerLen);
            else for (sd::LongType i = 0; i < innerLen; ++i) zRow[i] = sd::math::sd_exp<float, float>(xRow[i * xInnerStride]);
            break;
          case sd::transform::Log:
            for (sd::LongType i = 0; i < innerLen; ++i) zRow[i] = sd::math::sd_log<float, float>(xRow[i * xInnerStride]);
            break;
          case sd::transform::Tanh:
            if (xInnerStride == 1) sd::ops::helpers::fusedUnaryTanhRangeF32(xRow, zRow, 0, innerLen);
            else for (sd::LongType i = 0; i < innerLen; ++i) zRow[i] = sd::math::sd_tanh<float, float>(xRow[i * xInnerStride]);
            break;
          case sd::transform::Sigmoid:
            if (xInnerStride == 1) sd::ops::helpers::fusedUnarySigmoidRangeF32(xRow, zRow, 0, innerLen);
            else for (sd::LongType i = 0; i < innerLen; ++i) zRow[i] = sd::math::sd_sigmoid<float, float>(xRow[i * xInnerStride]);
            break;
          case sd::transform::SoftPlus:
            for (sd::LongType i = 0; i < innerLen; ++i) zRow[i] = sd::math::sd_softplus<float, float>(xRow[i * xInnerStride]);
            break;
          case sd::transform::Erf:
            for (sd::LongType i = 0; i < innerLen; ++i) zRow[i] = sd::math::sd_erf<float, float>(xRow[i * xInnerStride]);
            break;
          case sd::transform::ATan:
            for (sd::LongType i = 0; i < innerLen; ++i) zRow[i] = sd::math::sd_atan<float, float>(xRow[i * xInnerStride]);
            break;
          case sd::transform::SoftSign:
            for (sd::LongType i = 0; i < innerLen; ++i) zRow[i] = sd::math::sd_softsign<float, float>(xRow[i * xInnerStride]);
            break;
          case sd::transform::GELU:
            for (sd::LongType i = 0; i < innerLen; ++i) zRow[i] = simdOps::GELU<float>::op(xRow[i * xInnerStride], nullptr);
            break;
          case sd::transform::PreciseGELU:
            if (xInnerStride == 1) sd::ops::helpers::fusedUnaryPreciseGeluRangeF32(xRow, zRow, 0, innerLen);
            else for (sd::LongType i = 0; i < innerLen; ++i) zRow[i] = simdOps::PreciseGELU<float>::op(xRow[i * xInnerStride], nullptr);
            break;
          default:
            break;
        }
      }
    };
    if (numRows <= 1 || len <= 1024) {
      runRowRange(0, 1);
    } else {
      tfRunSpinOrParallelDo_(len, true, runRowRange);
    }
    return true;
  }

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  const bool hasAvx2 = tfHasAvx2_();
#endif
  tfRunSpinOrParallelDo_(len, true, [&](sd::LongType tid, sd::LongType nT) {
    const sd::LongType s = (tid * len) / nT;
    const sd::LongType e = ((tid + 1) * len) / nT;
    if (s >= e) return;
    switch (opNum) {
      case sd::transform::Rint:
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        if (hasAvx2) {
          tfRoundModeF32Avx2_<_MM_FROUND_CUR_DIRECTION | _MM_FROUND_NO_EXC>(x, z, s, e);
          break;
        }
#elif defined(__aarch64__)
        tfRintF32Neon_(x, z, s, e);
        break;
#endif
        for (sd::LongType i = s; i < e; ++i) z[i] = rintf(x[i]);
        break;
      case sd::transform::Sin:
        for (sd::LongType i = s; i < e; ++i) z[i] = sinf(x[i]);
        break;
      case sd::transform::Cosine:
        for (sd::LongType i = s; i < e; ++i) z[i] = cosf(x[i]);
        break;
      case sd::transform::Exp:
        sd::ops::helpers::fusedUnaryExpRangeF32(x, z, s, e);
        break;
      case sd::transform::Log:
        for (sd::LongType i = s; i < e; ++i) z[i] = sd::math::sd_log<float, float>(x[i]);
        break;
      case sd::transform::Tanh:
        sd::ops::helpers::fusedUnaryTanhRangeF32(x, z, s, e);
        break;
      case sd::transform::Sigmoid:
        sd::ops::helpers::fusedUnarySigmoidRangeF32(x, z, s, e);
        break;
      case sd::transform::SoftPlus:
        for (sd::LongType i = s; i < e; ++i) z[i] = sd::math::sd_softplus<float, float>(x[i]);
        break;
      case sd::transform::Erf:
        for (sd::LongType i = s; i < e; ++i) z[i] = sd::math::sd_erf<float, float>(x[i]);
        break;
      case sd::transform::ATan:
        for (sd::LongType i = s; i < e; ++i) z[i] = sd::math::sd_atan<float, float>(x[i]);
        break;
      case sd::transform::SoftSign:
        for (sd::LongType i = s; i < e; ++i) z[i] = sd::math::sd_softsign<float, float>(x[i]);
        break;
      case sd::transform::GELU:
        for (sd::LongType i = s; i < e; ++i) z[i] = simdOps::GELU<float>::op(x[i], nullptr);
        break;
      case sd::transform::PreciseGELU:
        sd::ops::helpers::fusedUnaryPreciseGeluRangeF32(x, z, s, e);
        break;
      default:
        break;
    }
  });
  return true;
}
#endif

}  // namespace

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execTransformFloat(sd::LaunchContext *lc, int opNum, const void *hX,
                                             const sd::LongType *hXShapeInfo, const void *dX,
                                             const sd::LongType *dXShapeInfo, void *hZ, const sd::LongType *hZShapeInfo,
                                             void *dZ, const sd::LongType *dZShapeInfo, void *extraParams) {
  if (sd::ops::OpRegistrator::getInstance().tryInvokeHelperLegacy(
          sd::ops::platforms::LegacyOpFamily::TRANSFORM_FLOAT, opNum, lc,
          hX, hXShapeInfo, dX, hZ, hZShapeInfo, dZ, extraParams)) return;
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);
  if (!sd::DataTypeUtils::isR(zType))
    THROW_EXCEPTION("NativeOpExecutioner::execTransformFloat requires a floating output type");
#ifdef HAS_FLOAT32
  if (xType == sd::DataType::FLOAT32 && zType == sd::DataType::FLOAT32 &&
      tryRunFastTransformFloatF32_(opNum, hX, hXShapeInfo, hZ, hZShapeInfo)) {
    return;
  }
#endif
  tfRunSpinOrParallelDo_(shape::length(hZShapeInfo), true, [&](sd::LongType thread_id, sd::LongType numThreads) {
    BUILD_DOUBLE_SELECTOR(xType, zType, functions::transform::TransformFloat,
                          ::exec(opNum, hX, hXShapeInfo, hZ, hZShapeInfo, extraParams, thread_id, numThreads),
                          SD_COMMON_TYPES, SD_FLOAT_TYPES);
  });
}

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execTransformBool(sd::LaunchContext *lc, int opNum, const void *hX,
                                            const sd::LongType *hXShapeInfo, const void *dX,
                                            const sd::LongType *dXShapeInfo, void *hZ, const sd::LongType *hZShapeInfo,
                                            void *dZ, const sd::LongType *dZShapeInfo, void *extraParams) {
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);

  tfRunSpinOrParallelDo_(shape::length(hZShapeInfo), true, [&](sd::LongType thread_id, sd::LongType numThreads) {
    BUILD_DOUBLE_SELECTOR(xType, zType, functions::transform::TransformBool,
                          ::exec(opNum, hX, hXShapeInfo, hZ, hZShapeInfo, extraParams, thread_id, numThreads),
                          SD_COMMON_TYPES, SD_BOOL_TYPES);
  });
}

#if defined(HAS_FLOAT8)
////////////////////////////////////////////////////////////////////////
// Copies x of any storage type into the FP8 storage type F8 of z.
template <typename F8>
static void execTransformAnyToFp8(sd::DataType xType, int opNum, const void *hX, const sd::LongType *hXShapeInfo,
                                  void *hZ, const sd::LongType *hZShapeInfo, void *extraParams, sd::LongType threadId,
                                  sd::LongType numThreads) {
  if (xType == sd::DataType::FLOAT8) {
    functions::transform::TransformAnyFp8<F8>::template execToFp8<sd::float8>(
        opNum, hX, hXShapeInfo, hZ, hZShapeInfo, extraParams, threadId, numThreads);
  } else if (xType == sd::DataType::FLOAT8_E5M2) {
    functions::transform::TransformAnyFp8<F8>::template execToFp8<sd::float8_e5m2>(
        opNum, hX, hXShapeInfo, hZ, hZShapeInfo, extraParams, threadId, numThreads);
  } else {
    BUILD_SINGLE_SELECTOR(xType, functions::transform::TransformAnyFp8<F8>::template execToFp8,
                          (opNum, hX, hXShapeInfo, hZ, hZShapeInfo, extraParams, threadId, numThreads),
                          SD_COMMON_TYPES);
  }
}

////////////////////////////////////////////////////////////////////////
// Copies x of the FP8 storage type F8 into z of a common type.
template <typename F8>
static void execTransformAnyFromFp8(sd::DataType zType, int opNum, const void *hX, const sd::LongType *hXShapeInfo,
                                    void *hZ, const sd::LongType *hZShapeInfo, void *extraParams,
                                    sd::LongType threadId, sd::LongType numThreads) {
  BUILD_SINGLE_SELECTOR(zType, functions::transform::TransformAnyFp8<F8>::template execFromFp8,
                        (opNum, hX, hXShapeInfo, hZ, hZShapeInfo, extraParams, threadId, numThreads),
                        SD_COMMON_TYPES);
}
#endif

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execTransformAny(sd::LaunchContext *lc, int opNum, const void *hX,
                                           const sd::LongType *hXShapeInfo, const void *dX,
                                           const sd::LongType *dXShapeInfo, void *hZ, const sd::LongType *hZShapeInfo,
                                           void *dZ, const sd::LongType *dZShapeInfo, void *extraParams,
                                           bool allowParallelism) {
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);

  // String type handling removed temporarily - will be added in separate file to manage compilation size
  tfRunSpinOrParallelDo_(shape::length(hZShapeInfo), allowParallelism, [&](sd::LongType thread_id, sd::LongType numThreads) {
#if defined(HAS_FLOAT8)
    // FP8 is deliberately excluded from the arithmetic SD_COMMON_TYPES matrix.
    // A copy into or out of an FP8 storage type fixes that side and dispatches
    // the other; same-dtype copies stay storage copies.
    if (zType == sd::DataType::FLOAT8) {
      execTransformAnyToFp8<sd::float8>(xType, opNum, hX, hXShapeInfo, hZ, hZShapeInfo, extraParams, thread_id,
                                        numThreads);
      return;
    }
    if (zType == sd::DataType::FLOAT8_E5M2) {
      execTransformAnyToFp8<sd::float8_e5m2>(xType, opNum, hX, hXShapeInfo, hZ, hZShapeInfo, extraParams,
                                             thread_id, numThreads);
      return;
    }
    if (xType == sd::DataType::FLOAT8) {
      execTransformAnyFromFp8<sd::float8>(zType, opNum, hX, hXShapeInfo, hZ, hZShapeInfo, extraParams, thread_id,
                                          numThreads);
      return;
    }
    if (xType == sd::DataType::FLOAT8_E5M2) {
      execTransformAnyFromFp8<sd::float8_e5m2>(zType, opNum, hX, hXShapeInfo, hZ, hZShapeInfo, extraParams,
                                               thread_id, numThreads);
      return;
    }
#endif
    BUILD_DOUBLE_SELECTOR(xType, zType, functions::transform::TransformAny,
                          ::exec(opNum,
                                 hX,
                                 hXShapeInfo,
                                 hZ, hZShapeInfo,
                                 extraParams,
                                 thread_id,
                                 numThreads),
                          SD_COMMON_TYPES, SD_COMMON_TYPES);
  });
}

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execTransformSame(sd::LaunchContext *lc, int opNum, const void *hX,
                                            const sd::LongType *hXShapeInfo, const void *dX,
                                            const sd::LongType *dXShapeInfo, void *hZ, const sd::LongType *hZShapeInfo,
                                            void *dZ, const sd::LongType *dZShapeInfo, void *extraParams,
                                            const sd::LongType *tadShapeInfo, const sd::LongType *tadOffsets) {
  if (sd::ops::OpRegistrator::getInstance().tryInvokeHelperLegacy(
          sd::ops::platforms::LegacyOpFamily::TRANSFORM_SAME, opNum, lc,
          hX, hXShapeInfo, dX, hZ, hZShapeInfo, dZ, extraParams)) return;
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);
  if (xType != zType)
    THROW_EXCEPTION("NativeOpExecutioner::execTransformSame requires X & Z to have the same type");
#ifdef HAS_FLOAT32
  if (xType == sd::DataType::FLOAT32 &&
      tryRunFastTransformSameF32_(opNum, hX, hXShapeInfo, hZ, hZShapeInfo, extraParams)) {
    return;
  }
#endif

  tfRunSpinOrParallelDo_(shape::length(hZShapeInfo), true, [&](sd::LongType thread_id, sd::LongType numThreads) {
    BUILD_SINGLE_SELECTOR(xType, functions::transform::TransformSame,
                          ::exec(opNum, hX, hXShapeInfo, hZ, hZShapeInfo, extraParams, thread_id, numThreads),
                          SD_COMMON_TYPES);
  });
}

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execTransformStrict(sd::LaunchContext *lc, int opNum, const void *hX,
                                              const sd::LongType *hXShapeInfo, const void *dX,
                                              const sd::LongType *dXShapeInfo, void *hZ,
                                              const sd::LongType *hZShapeInfo, void *dZ,
                                              const sd::LongType *dZShapeInfo, void *extraParams) {
  if (sd::ops::OpRegistrator::getInstance().tryInvokeHelperLegacy(
          sd::ops::platforms::LegacyOpFamily::TRANSFORM_STRICT, opNum, lc,
          hX, hXShapeInfo, dX, hZ, hZShapeInfo, dZ, extraParams)) return;
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);
  if (!sd::DataTypeUtils::isR(xType) || xType != zType)
    THROW_EXCEPTION("NativeOpExecutioner::execTransformStrict requires matching floating types");
#ifdef HAS_FLOAT32
  if (xType == sd::DataType::FLOAT32 &&
      tryRunFastTransformStrictF32_(opNum, hX, hXShapeInfo, hZ, hZShapeInfo)) {
    return;
  }
#endif
  tfRunSpinOrParallelDo_(shape::length(hZShapeInfo), true, [&](sd::LongType thread_id, sd::LongType numThreads) {
    BUILD_SINGLE_SELECTOR(xType, functions::transform::TransformStrict,
                          ::exec(opNum, hX, hXShapeInfo, hZ, hZShapeInfo, extraParams, thread_id, numThreads),
                          SD_FLOAT_TYPES);
  });
}
