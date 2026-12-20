/* ******************************************************************************
 *
 * Reduce operations - uses SD_NUMERIC_TYPES, SD_FLOAT_TYPES, SD_COMMON_TYPES, SD_BOOL_TYPES
 *
 ******************************************************************************/

// Selective rendering - MUST be included before types.h to define HAS_* flags
#include <system/selective_rendering/core.h>
#include <system/selective_rendering/bool_types.h>
#include <system/selective_rendering/float_types.h>
#include <system/selective_rendering/bfloat_types.h>
#include <system/selective_rendering/int_types.h>
#include <system/selective_rendering/uint_types.h>

#include <array/TadPack.h>
#include <execution/Threads.h>
#include <helpers/ConstantTadHelper.h>
#include <legacy/NativeOpExecutioner.h>
#include <loops/reduce3.h>
#include <loops/reduce_bool.h>
#include <loops/reduce_float.h>
#include <loops/reduce_long.h>
#include <loops/reduce_same.h>
#include <ops/declarable/OpRegistrator.h>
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
}  // namespace sd

namespace {

static inline sd::LongType redPhysicalThreads_(sd::LongType workItems, sd::LongType minItemsPerThread) {
  if (workItems <= minItemsPerThread) return 1;
  const sd::LongType envMax = std::max<sd::LongType>(1, static_cast<sd::LongType>(sd::env_maxMasterThreads()));
  const sd::LongType physMax = std::min<sd::LongType>(16, envMax);
  const sd::LongType byWork = std::max<sd::LongType>(1, workItems / std::max<sd::LongType>(1, minItemsPerThread));
  return std::max<sd::LongType>(1, std::min<sd::LongType>(physMax, byWork));
}

template <typename Fn>
static int redRunSpinOrParallel_(sd::LongType outerWork, sd::LongType totalElems, Fn&& fn) {
  if (outerWork <= 1 || totalElems <= 4096) {
    fn(0, 1);
    return 1;
  }
  const int numTasks = static_cast<int>(
      std::min<sd::LongType>(outerWork, (totalElems <= 65536) ? std::min<sd::LongType>(8, std::max<sd::LongType>(2, totalElems / 4096))
                                                               : redPhysicalThreads_(totalElems, 4096)));
  if (numTasks <= 1) {
    fn(0, 1);
    return 1;
  }
  struct SpinCtx {
    Fn* fn;
    int numTasks;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    (*c->fn)(static_cast<sd::LongType>(taskId), static_cast<sd::LongType>(c->numTasks));
  };
  SpinCtx ctx{&fn, numTasks};
  if (totalElems <= 65536) {
    if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) return numTasks;
  } else {
    if (sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx)) return numTasks;
  }
  auto func = PRAGMA_THREADS_DO { fn(thread_id, numTasks); };
  samediff::Threads::parallel_do(func, numTasks);
  return numTasks;
}

#ifdef HAS_FLOAT32
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static bool redHasAvx2_() {
  static const bool supported = __builtin_cpu_supports("avx2");
  return supported;
}
#endif

static inline bool redBuffersDisjointF32_(const float* x, sd::LongType xLen, const float* z, sd::LongType zLen) {
  const auto xs = reinterpret_cast<uintptr_t>(x);
  const auto zs = reinterpret_cast<uintptr_t>(z);
  const auto xe = xs + static_cast<uintptr_t>(xLen) * sizeof(float);
  const auto ze = zs + static_cast<uintptr_t>(zLen) * sizeof(float);
  return xe <= zs || ze <= xs;
}

// Exact NaN-first, lowest-index tie-breaking extremum (ADR-0182 / INC-513fe7ccf87b).
template <bool IsMax>
static inline float redExtremumScalarExactF32_(const float* p, sd::LongType n) {
  float best = p[0];
  if (std::isnan(best)) return best;
  for (sd::LongType i = 1; i < n; ++i) {
    const float v = p[i];
    if (std::isnan(v)) return v;
    if constexpr (IsMax) {
      if (v > best) best = v;
    } else {
      if (v < best) best = v;
    }
  }
  return best;
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
template <bool IsMax>
static __attribute__((target("avx2"))) float redExtremumChunkAvx2F32_(const float* p, sd::LongType n) {
  if (n < 16) return redExtremumScalarExactF32_<IsMax>(p, n);
  __m256 vBest0 = _mm256_loadu_ps(p);
  __m256 vBest1 = _mm256_loadu_ps(p + 8);
  __m256 vAnyNan = _mm256_or_ps(_mm256_cmp_ps(vBest0, vBest0, _CMP_UNORD_Q),
                                _mm256_cmp_ps(vBest1, vBest1, _CMP_UNORD_Q));
  sd::LongType i = 16;
  for (; i + 16 <= n; i += 16) {
    const __m256 v0 = _mm256_loadu_ps(p + i);
    const __m256 v1 = _mm256_loadu_ps(p + i + 8);
    vAnyNan = _mm256_or_ps(vAnyNan, _mm256_or_ps(_mm256_cmp_ps(v0, v0, _CMP_UNORD_Q),
                                                 _mm256_cmp_ps(v1, v1, _CMP_UNORD_Q)));
    if constexpr (IsMax) {
      vBest0 = _mm256_max_ps(vBest0, v0);
      vBest1 = _mm256_max_ps(vBest1, v1);
    } else {
      vBest0 = _mm256_min_ps(vBest0, v0);
      vBest1 = _mm256_min_ps(vBest1, v1);
    }
  }
  __m256 vBest = IsMax ? _mm256_max_ps(vBest0, vBest1) : _mm256_min_ps(vBest0, vBest1);
  for (; i + 8 <= n; i += 8) {
    const __m256 v0 = _mm256_loadu_ps(p + i);
    vAnyNan = _mm256_or_ps(vAnyNan, _mm256_cmp_ps(v0, v0, _CMP_UNORD_Q));
    vBest = IsMax ? _mm256_max_ps(vBest, v0) : _mm256_min_ps(vBest, v0);
  }
  if (_mm256_movemask_ps(vAnyNan) != 0) {
    return redExtremumScalarExactF32_<IsMax>(p, n);
  }
  const __m128 lo = _mm256_castps256_ps128(vBest);
  const __m128 hi = _mm256_extractf128_ps(vBest, 1);
  __m128 m4 = IsMax ? _mm_max_ps(lo, hi) : _mm_min_ps(lo, hi);
  __m128 m2 = IsMax ? _mm_max_ps(m4, _mm_movehl_ps(m4, m4)) : _mm_min_ps(m4, _mm_movehl_ps(m4, m4));
  __m128 m1 = IsMax ? _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1)) : _mm_min_ss(m2, _mm_shuffle_ps(m2, m2, 1));
  float best = _mm_cvtss_f32(m1);
  for (; i < n; ++i) {
    const float v = p[i];
    if (std::isnan(v)) return redExtremumScalarExactF32_<IsMax>(p, n);
    if constexpr (IsMax) {
      if (v > best) best = v;
    } else {
      if (v < best) best = v;
    }
  }
  // Signed-zero tie-break (-0.0f vs +0.0f): fall back to left-to-right scan so lowest position wins.
  if (best == 0.0f) return redExtremumScalarExactF32_<IsMax>(p, n);
  return best;
}
#elif defined(__aarch64__)
template <bool IsMax>
static float redExtremumChunkNeonF32_(const float* p, sd::LongType n) {
  if (n < 8) return redExtremumScalarExactF32_<IsMax>(p, n);
  float32x4_t vBest0 = vld1q_f32(p);
  float32x4_t vBest1 = vld1q_f32(p + 4);
  uint32x4_t vAllOrd = vandq_u32(vceqq_f32(vBest0, vBest0), vceqq_f32(vBest1, vBest1));
  sd::LongType i = 8;
  for (; i + 8 <= n; i += 8) {
    const float32x4_t v0 = vld1q_f32(p + i);
    const float32x4_t v1 = vld1q_f32(p + i + 4);
    vAllOrd = vandq_u32(vAllOrd, vandq_u32(vceqq_f32(v0, v0), vceqq_f32(v1, v1)));
    if constexpr (IsMax) {
      vBest0 = vmaxq_f32(vBest0, v0);
      vBest1 = vmaxq_f32(vBest1, v1);
    } else {
      vBest0 = vminq_f32(vBest0, v0);
      vBest1 = vminq_f32(vBest1, v1);
    }
  }
  if (vminvq_u32(vAllOrd) == 0u) {
    return redExtremumScalarExactF32_<IsMax>(p, n);
  }
  float32x4_t vBest = IsMax ? vmaxq_f32(vBest0, vBest1) : vminq_f32(vBest0, vBest1);
  float best = IsMax ? vmaxvq_f32(vBest) : vminvq_f32(vBest);
  for (; i < n; ++i) {
    const float v = p[i];
    if (std::isnan(v)) return redExtremumScalarExactF32_<IsMax>(p, n);
    if constexpr (IsMax) {
      if (v > best) best = v;
    } else {
      if (v < best) best = v;
    }
  }
  if (best == 0.0f) return redExtremumScalarExactF32_<IsMax>(p, n);
  return best;
}
#endif

template <bool IsMax>
static inline float redExtremumChunkF32_(const float* p, sd::LongType n) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if (redHasAvx2_()) return redExtremumChunkAvx2F32_<IsMax>(p, n);
#elif defined(__aarch64__)
  return redExtremumChunkNeonF32_<IsMax>(p, n);
#endif
  return redExtremumScalarExactF32_<IsMax>(p, n);
}

static bool matchTrailingContiguousReduceF32_(const sd::LongType* hXShapeInfo, const sd::LongType* hZShapeInfo,
                                              const sd::LongType* dimension, sd::LongType dimensionLength,
                                              const void* hX, const void* hZ, sd::LongType& outerOut,
                                              sd::LongType& innerOut) {
  if (dimension == nullptr || hX == nullptr || hZ == nullptr) return false;
  const sd::LongType xRank = shape::rank(hXShapeInfo);
  const sd::LongType zRank = shape::rank(hZShapeInfo);
  if (xRank < 2 || zRank < 1 || zRank >= xRank || dimensionLength != xRank) return false;
  if (!shape::isDenseRowMajor(hXShapeInfo) || !shape::isDenseRowMajor(hZShapeInfo)) return false;
  for (sd::LongType d = 0; d < xRank; ++d) {
    if (dimension[d] != d) return false;
  }
  const sd::LongType* xShape = shape::shapeOf(hXShapeInfo);
  const sd::LongType* zShape = shape::shapeOf(hZShapeInfo);
  for (sd::LongType d = 0; d < zRank; ++d) {
    if (xShape[d] != zShape[d]) return false;
  }
  const sd::LongType xLen = shape::length(hXShapeInfo);
  const sd::LongType zLen = shape::length(hZShapeInfo);
  if (xLen <= 0 || zLen <= 0 || (xLen % zLen) != 0) return false;
  if (!redBuffersDisjointF32_(static_cast<const float*>(hX), xLen, static_cast<const float*>(hZ), zLen)) return false;
  outerOut = zLen;
  innerOut = xLen / zLen;
  return true;
}

static bool tryRunFastReduceFloatTrailingF32_(int opNum, const void* hX, const sd::LongType* hXShapeInfo,
                                              void* hZ, const sd::LongType* hZShapeInfo,
                                              const sd::LongType* dimension, sd::LongType dimensionLength) {
  if (opNum != sd::reduce::Mean) return false;
  sd::LongType outer = 0, inner = 0;
  if (!matchTrailingContiguousReduceF32_(hXShapeInfo, hZShapeInfo, dimension, dimensionLength, hX, hZ, outer, inner)) {
    return false;
  }
  const auto* x = static_cast<const float*>(hX);
  auto* z = static_cast<float*>(hZ);
  // Exact left-to-right float accumulation matching ReductionLoops::loopReduce<Mean> 0-ULP bit-for-bit.
  redRunSpinOrParallel_(outer, outer * inner, [&](sd::LongType tid, sd::LongType nT) {
    const sd::LongType rStart = (tid * outer) / nT;
    const sd::LongType rStop = ((tid + 1) * outer) / nT;
    for (sd::LongType r = rStart; r < rStop; ++r) {
      const float* row = x + r * inner;
      float acc = 0.0f;
      for (sd::LongType j = 0; j < inner; ++j) {
        acc += row[j];
      }
      z[r] = acc / static_cast<float>(inner);
    }
  });
  return true;
}

static bool tryRunFastReduceSameTrailingF32_(int opNum, const void* hX, const sd::LongType* hXShapeInfo,
                                             void* hZ, const sd::LongType* hZShapeInfo,
                                             const sd::LongType* dimension, sd::LongType dimensionLength) {
  if (opNum != sd::reduce::Sum && opNum != sd::reduce::Max && opNum != sd::reduce::Min) return false;
  sd::LongType outer = 0, inner = 0;
  if (!matchTrailingContiguousReduceF32_(hXShapeInfo, hZShapeInfo, dimension, dimensionLength, hX, hZ, outer, inner)) {
    return false;
  }
  const auto* x = static_cast<const float*>(hX);
  auto* z = static_cast<float*>(hZ);
  redRunSpinOrParallel_(outer, outer * inner, [&](sd::LongType tid, sd::LongType nT) {
    const sd::LongType rStart = (tid * outer) / nT;
    const sd::LongType rStop = ((tid + 1) * outer) / nT;
    if (opNum == sd::reduce::Sum) {
      for (sd::LongType r = rStart; r < rStop; ++r) {
        const float* row = x + r * inner;
        float acc = 0.0f;
        for (sd::LongType j = 0; j < inner; ++j) acc += row[j];
        z[r] = acc;
      }
    } else if (opNum == sd::reduce::Max) {
      for (sd::LongType r = rStart; r < rStop; ++r) {
        z[r] = redExtremumChunkF32_<true>(x + r * inner, inner);
      }
    } else {
      for (sd::LongType r = rStart; r < rStop; ++r) {
        z[r] = redExtremumChunkF32_<false>(x + r * inner, inner);
      }
    }
  });
  return true;
}

static bool tryRunFastReduceSameScalarF32_(int opNum, const void* hX, const sd::LongType* hXShapeInfo,
                                           void* hZ, const sd::LongType* hZShapeInfo) {
  if (opNum != sd::reduce::Max && opNum != sd::reduce::Min) return false;
  if (hX == nullptr || hZ == nullptr || !shape::isDenseRowMajor(hXShapeInfo)) return false;
  const sd::LongType len = shape::length(hXShapeInfo);
  if (len <= 0 || shape::length(hZShapeInfo) < 1) return false;
  const auto* x = static_cast<const float*>(hX);
  auto* z = static_cast<float*>(hZ);
  float partials[16];
  const int nT = redRunSpinOrParallel_(16, len, [&](sd::LongType tid, sd::LongType nTasks) {
    const sd::LongType s = (tid * len) / nTasks;
    const sd::LongType e = ((tid + 1) * len) / nTasks;
    if (s < e) {
      partials[tid] = (opNum == sd::reduce::Max) ? redExtremumChunkF32_<true>(x + s, e - s)
                                                 : redExtremumChunkF32_<false>(x + s, e - s);
    } else {
      partials[tid] = (opNum == sd::reduce::Max) ? -std::numeric_limits<float>::infinity()
                                                 : std::numeric_limits<float>::infinity();
    }
  });
  z[0] = (opNum == sd::reduce::Max) ? redExtremumScalarExactF32_<true>(partials, nT)
                                    : redExtremumScalarExactF32_<false>(partials, nT);
  return true;
}
#endif

}  // namespace

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execReduceFloat(sd::LaunchContext *lc, int opNum, const void *hX,
                                          const sd::LongType *hXShapeInfo, const void *dX,
                                          const sd::LongType *dXShapeInfo, void *extraParams, void *hZ,
                                          const sd::LongType *hZShapeInfo, void *dZ, const sd::LongType *dZShapeInfo,
                                          sd::LongType *dimension, sd::LongType dimensionLength) {
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);
#ifdef HAS_FLOAT32
  if (xType == sd::DataType::FLOAT32 && zType == sd::DataType::FLOAT32 &&
      tryRunFastReduceFloatTrailingF32_(opNum, hX, hXShapeInfo, hZ, hZShapeInfo, dimension, dimensionLength)) {
    return;
  }
#endif
  // X spans SD_COMMON_TYPES (BOOL included) like the CUDA selector and the CPU instantiations
  BUILD_DOUBLE_SELECTOR(
      xType, zType, functions::reduce::ReduceFloatFunction,
      ::exec(opNum, lc ? lc->getWorkspace() : nullptr, hX, hXShapeInfo, extraParams, hZ, hZShapeInfo, dimension),
      SD_COMMON_TYPES, SD_FLOAT_TYPES);
}

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execReduceSame(sd::LaunchContext *lc, int opNum, const void *hX,
                                         const sd::LongType *hXShapeInfo, const void *dX,
                                         const sd::LongType *dXShapeInfo, void *extraParams, void *hZ,
                                         const sd::LongType *hZShapeInfo, void *dZ, const sd::LongType *dZShapeInfo,
                                         sd::LongType *dimension, sd::LongType dimensionLength) {
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
#ifdef HAS_FLOAT32
  if (xType == sd::DataType::FLOAT32 &&
      tryRunFastReduceSameTrailingF32_(opNum, hX, hXShapeInfo, hZ, hZShapeInfo, dimension, dimensionLength)) {
    return;
  }
#endif
  // ReduceSameFunction is instantiated for SD_COMMON_TYPES, as on CUDA: over BOOL, Sum/Max/ASum/AMax
  // reduce as OR and Prod/Min/AMin as AND (identities false/true)
  BUILD_SINGLE_SELECTOR(
      xType, functions::reduce::ReduceSameFunction,
      ::exec(opNum, lc ? lc->getWorkspace() : nullptr, hX, hXShapeInfo, extraParams, hZ, hZShapeInfo, dimension),
      SD_COMMON_TYPES);
}

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execReduceBool(sd::LaunchContext *lc, int opNum, const void *hX,
                                         const sd::LongType *hXShapeInfo, const void *dX,
                                         const sd::LongType *dXShapeInfo, void *extraParams, void *hZ,
                                         const sd::LongType *hZShapeInfo, void *dZ, const sd::LongType *dZShapeInfo,
                                         sd::LongType *dimension, sd::LongType dimensionLength) {
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);
  BUILD_DOUBLE_SELECTOR(
      xType, zType, functions::reduce::ReduceBoolFunction,
      ::exec(opNum, lc ? lc->getWorkspace() : nullptr, hX, hXShapeInfo, extraParams, hZ, hZShapeInfo, dimension),
      SD_COMMON_TYPES, SD_BOOL_TYPES);
}

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execReduceLong(sd::LaunchContext *lc, int opNum, const void *hX,
                                         const sd::LongType *hXShapeInfo, const void *dX,
                                         const sd::LongType *dXShapeInfo, void *extraParams, void *hZ,
                                         const sd::LongType *hZShapeInfo, void *dZ, const sd::LongType *dZShapeInfo,
                                         sd::LongType *dimension, sd::LongType dimensionLength) {
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);

  // Explicit double handling for REDUCE_LONG dimensional operations
  // BUILD_DOUBLE_SELECTOR may not generate cases for double->long conversions in some build configurations
  if (xType == sd::DataType::DOUBLE) {
    if (zType == sd::DataType::INT64) {
      functions::reduce::ReduceLongFunction<double, sd::LongType>::exec(
          opNum, lc ? lc->getWorkspace() : nullptr, hX, hXShapeInfo, extraParams, hZ, hZShapeInfo, dimension);
      return;
    } else if (zType == sd::DataType::UINT64) {
      functions::reduce::ReduceLongFunction<double, sd::UnsignedLong>::exec(
          opNum, lc ? lc->getWorkspace() : nullptr, hX, hXShapeInfo, extraParams, hZ, hZShapeInfo, dimension);
      return;
    }
  }

  BUILD_DOUBLE_SELECTOR(
      xType, zType, functions::reduce::ReduceLongFunction,
      ::exec(opNum, lc ? lc->getWorkspace() : nullptr, hX, hXShapeInfo, extraParams, hZ, hZShapeInfo, dimension),
      SD_COMMON_TYPES, SD_LONG_TYPES);
}

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execReduceFloatScalar(sd::LaunchContext *lc, int opNum, const void *hX,
                                                const sd::LongType *hXShapeInfo, const void *dX,
                                                const sd::LongType *dXShapeInfo, void *extraParams, void *hZ,
                                                const sd::LongType *hZShapeInfo, void *dZ,
                                                const sd::LongType *dZShapeInfo) {
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);
  BUILD_DOUBLE_SELECTOR(xType, zType, functions::reduce::ReduceFloatFunction,
                        ::execScalar(opNum, hX, hXShapeInfo, extraParams, hZ, hZShapeInfo), SD_COMMON_TYPES,
                        SD_FLOAT_TYPES);
}

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execReduceSameScalar(sd::LaunchContext *lc, int opNum, const void *hX,
                                               const sd::LongType *hXShapeInfo, const void *dX,
                                               const sd::LongType *dXShapeInfo, void *extraParams, void *hZ,
                                               const sd::LongType *hZShapeInfo, void *dZ,
                                               const sd::LongType *dZShapeInfo) {
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
#ifdef HAS_FLOAT32
  if (xType == sd::DataType::FLOAT32 &&
      tryRunFastReduceSameScalarF32_(opNum, hX, hXShapeInfo, hZ, hZShapeInfo)) {
    return;
  }
#endif
  BUILD_SINGLE_SELECTOR(xType, functions::reduce::ReduceSameFunction,
                        ::execScalar(opNum, hX, hXShapeInfo, extraParams, hZ, hZShapeInfo), SD_COMMON_TYPES);
}

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execReduceBoolScalar(sd::LaunchContext *lc, int opNum, const void *hX,
                                               const sd::LongType *hXShapeInfo, const void *dX,
                                               const sd::LongType *dXShapeInfo, void *extraParams, void *hZ,
                                               const sd::LongType *hZShapeInfo, void *dZ,
                                               const sd::LongType *dZShapeInfo) {
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);
  BUILD_DOUBLE_SELECTOR(xType, zType, functions::reduce::ReduceBoolFunction,
                        ::execScalar(opNum, hX, hXShapeInfo, extraParams, hZ, hZShapeInfo), SD_COMMON_TYPES,
                        SD_BOOL_TYPES);
}

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execReduceLongScalar(sd::LaunchContext *lc, int opNum, const void *hX,
                                               const sd::LongType *hXShapeInfo, const void *dX,
                                               const sd::LongType *dXShapeInfo, void *extraParams, void *hZ,
                                               const sd::LongType *hZShapeInfo, void *dZ,
                                               const sd::LongType *dZShapeInfo) {
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);

  // Explicit double handling for REDUCE_LONG scalar operations
  // BUILD_DOUBLE_SELECTOR may not generate cases for double->long conversions in some build configurations
  if (xType == sd::DataType::DOUBLE) {
    if (zType == sd::DataType::INT64) {
      functions::reduce::ReduceLongFunction<double, sd::LongType>::execScalar(
          opNum, hX, hXShapeInfo, extraParams, hZ, hZShapeInfo);
      return;
    } else if (zType == sd::DataType::UINT64) {
      functions::reduce::ReduceLongFunction<double, sd::UnsignedLong>::execScalar(
          opNum, hX, hXShapeInfo, extraParams, hZ, hZShapeInfo);
      return;
    }
  }

  BUILD_DOUBLE_SELECTOR(xType, zType, functions::reduce::ReduceLongFunction,
                        ::execScalar(opNum, hX, hXShapeInfo, extraParams, hZ, hZShapeInfo), SD_COMMON_TYPES,
                        SD_LONG_TYPES);
}

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execReduce3Scalar(sd::LaunchContext *lc, int opNum, const void *hX,
                                            const sd::LongType *hXShapeInfo, const void *dX,
                                            const sd::LongType *dXShapeInfo, void *extraParamsVals, const void *hY,
                                            const sd::LongType *hYShapeInfo, const void *dY,
                                            const sd::LongType *dYShapeInfo, void *hZ, const sd::LongType *hZShapeInfo,
                                            void *dZ, const sd::LongType *dZShapeInfo) {
  // Full reduce3 (LegacyOpFamily::REDUCE3, e.g. the Accelerate Dot helper). The
  // dimensional execReduce3 overloads reach this for a scalar z too.
  if (sd::ops::OpRegistrator::getInstance().tryInvokeHelperLegacyReduce3(
          opNum, lc, hX, hXShapeInfo, hY, hYShapeInfo, hZ, hZShapeInfo, extraParamsVals)) return;
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);
  BUILD_DOUBLE_SELECTOR(xType, zType, functions::reduce3::Reduce3,
                        ::execScalar(opNum, hX, hXShapeInfo, extraParamsVals, hY, hYShapeInfo, hZ, hZShapeInfo),
                        SD_COMMON_TYPES, SD_FLOAT_TYPES);
}

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execReduce3(sd::LaunchContext *lc, int opNum, const void *hX, const sd::LongType *hXShapeInfo,
                                      const void *dX, const sd::LongType *dXShapeInfo, void *extraParamsVals,
                                      const void *hY, const sd::LongType *hYShapeInfo, const void *dY,
                                      const sd::LongType *dYShapeInfo, void *hZ, const sd::LongType *hZShapeInfo,
                                      void *dZ, const sd::LongType *dZShapeInfo) {
  NativeOpExecutioner::execReduce3Scalar(lc, opNum, hX, hXShapeInfo, dX, dXShapeInfo, extraParamsVals, hY, hYShapeInfo,
                                         dY, dYShapeInfo, hZ, hZShapeInfo, dZ, dZShapeInfo);
}

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execReduce3(sd::LaunchContext *lc, int opNum, const void *hX, const sd::LongType *hXShapeInfo,
                                      const void *dX, const sd::LongType *dXShapeInfo, void *extraParamsVals,
                                      const void *hY, const sd::LongType *hYShapeInfo, const void *dY,
                                      const sd::LongType *dYShapeInfo, void *hZ, const sd::LongType *hZShapeInfo,
                                      void *dZ, const sd::LongType *dZShapeInfo,sd::LongType *dimension, sd::LongType dimensionLength,
                                      const sd::LongType *xTadOnlyShapeInfo, const sd::LongType *xTadOffsets,
                                      const sd::LongType *yTadOnlyShapeInfo, const sd::LongType *yTadOffsets) {
  // A scalar z is a full reduction: Reduce3::exec delegates it to execScalar
  // (reduce3.hpp:162-165), so it takes the same helper entry as execReduce3Scalar.
  if (shape::isScalar(hZShapeInfo)) {
    NativeOpExecutioner::execReduce3Scalar(lc, opNum, hX, hXShapeInfo, dX, dXShapeInfo, extraParamsVals, hY,
                                           hYShapeInfo, dY, dYShapeInfo, hZ, hZShapeInfo, dZ, dZShapeInfo);
    return;
  }
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);

  const auto xLen = shape::length(hXShapeInfo);
  const auto yLen = shape::length(hYShapeInfo);

  std::shared_ptr<sd::TadPack> tadPack;
  sd::LongType *castedConst = const_cast<sd::LongType *>(hXShapeInfo);
  sd::LongType *hYShapeInfoNonConst = const_cast<sd::LongType *>(hYShapeInfo);
  if (xLen == yLen) {
    tadPack = sd::ConstantTadHelper::getInstance().tadForDimensions(castedConst, dimension, dimensionLength);
  } else if (yLen > xLen) {
    tadPack = sd::ConstantTadHelper::getInstance().tadForDimensions(hYShapeInfoNonConst, dimension, dimensionLength);
  } else {
    tadPack = sd::ConstantTadHelper::getInstance().tadForDimensions(castedConst, dimension, dimensionLength);
  }

  auto func = PRAGMA_THREADS_FOR {
    BUILD_DOUBLE_SELECTOR(xType, zType, functions::reduce3::Reduce3,
                          ::exec(opNum, hX, hXShapeInfo, extraParamsVals, hY, hYShapeInfo, hZ, hZShapeInfo, dimension,
                                 dimensionLength, start, stop),
                          SD_COMMON_TYPES, SD_FLOAT_TYPES);
  };

  samediff::Threads::parallel_tad(func, 0, tadPack->numberOfTads());
}

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execReduce3All(sd::LaunchContext *lc, int opNum, const void *hX,
                                         const sd::LongType *hXShapeInfo, const void *dX,
                                         const sd::LongType *dXShapeInfo, void *extraParamsVals, const void *hY,
                                         const sd::LongType *hYShapeInfo, const void *dY,
                                         const sd::LongType *dYShapeInfo, void *hZ, const sd::LongType *hZShapeInfo,
                                         void *dZ, const sd::LongType *dZShapeInfo,sd::LongType *dimension, sd::LongType dimensionLength,
                                         const sd::LongType *xTadShapeInfo, const sd::LongType *xOffsets,
                                         const sd::LongType *yTadShapeInfo, const sd::LongType *yOffsets) {
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);

  auto xTadPack = sd::ConstantTadHelper::getInstance().tadForDimensions(const_cast<sd::LongType *>(hXShapeInfo), dimension, dimensionLength);
  auto yTadPack = sd::ConstantTadHelper::getInstance().tadForDimensions(const_cast<sd::LongType *>(hYShapeInfo), dimension, dimensionLength);

  // Capture the number of TADs before entering the lambda so we can pass it to parallel_tad.
  sd::LongType numTads = xTadPack->numberOfTads();

  // Use provided TAD shape infos/offsets if available, otherwise fall back to computed pack.
  // When using the computed pack we must capture the shared_ptr by value in the lambda so the
  // TadPack object stays alive for the entire duration of the parallel execution.  Capturing
  // only the raw pointer is unsafe: the shared_ptr could be destroyed before all worker threads
  // finish, leaving a dangling pointer and causing a SIGSEGV.
  const sd::LongType *xTadSI_provided = xTadShapeInfo;
  const sd::LongType *xOff_provided   = xOffsets;
  const sd::LongType *yTadSI_provided = yTadShapeInfo;
  const sd::LongType *yOff_provided   = yOffsets;

  // Capture shared_ptrs by value so they are kept alive inside all threads.
  // FUNC_1D signature is: void(sd::LongType thread_id, sd::LongType start, sd::LongType stop, sd::LongType increment)
  auto func = [xTadPack, yTadPack,
               hX, hXShapeInfo, extraParamsVals,
               hY, hYShapeInfo,
               hZ, hZShapeInfo,
               dimension, dimensionLength,
               xType, zType,
               opNum,
               xTadSI_provided, xOff_provided,
               yTadSI_provided, yOff_provided](sd::LongType thread_id, sd::LongType start, sd::LongType stop, sd::LongType increment) {
    // Resolve the pointers inside the lambda so the shared_ptr ref-count is held for the
    // entire call (the lambda object itself keeps both shared_ptrs alive).
    const sd::LongType *xTadSI = xTadSI_provided != nullptr ? xTadSI_provided : xTadPack->primaryShapeInfo();
    const sd::LongType *xOff   = xOff_provided   != nullptr ? xOff_provided   : xTadPack->primaryOffsets();
    const sd::LongType *yTadSI = yTadSI_provided != nullptr ? yTadSI_provided : yTadPack->primaryShapeInfo();
    const sd::LongType *yOff   = yOff_provided   != nullptr ? yOff_provided   : yTadPack->primaryOffsets();

    BUILD_DOUBLE_SELECTOR(
        xType, zType, functions::reduce3::Reduce3,
        ::execAll(opNum, hX, hXShapeInfo, extraParamsVals, hY, hYShapeInfo, hZ, hZShapeInfo, dimension, dimensionLength,
                  xTadSI, xOff, yTadSI, yOff, start, stop),
        SD_COMMON_TYPES, SD_FLOAT_TYPES);
  };

  samediff::Threads::parallel_tad(func, 0, numTads);
}

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execReduce3TAD(sd::LaunchContext *lc, int opNum, const void *hX,
                                         const sd::LongType *hXShapeInfo, const void *dX,
                                         const sd::LongType *dXShapeInfo, void *extraParamsVals, const void *hY,
                                         const sd::LongType *hYShapeInfo, const void *dY,
                                         const sd::LongType *dYShapeInfo, void *hZ, const sd::LongType *hZShapeInfo,
                                         void *dZ, const sd::LongType *dZShapeInfo,sd::LongType *dimension, sd::LongType dimensionLength,
                                         const sd::LongType *tadShapeInfo, const sd::LongType *tadOffsets,
                                         const sd::LongType *yTadShapeInfo, const sd::LongType *yTadOffsets) {
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);

  const auto xLen = shape::length(hXShapeInfo);
  const auto yLen = shape::length(hYShapeInfo);

  std::shared_ptr<sd::TadPack> tadPack;
  sd::LongType *castedConst = const_cast<sd::LongType *>(hXShapeInfo);
  sd::LongType *hYShapeInfoNonConst = const_cast<sd::LongType *>(hYShapeInfo);
  if (xLen == yLen) {
    tadPack = sd::ConstantTadHelper::getInstance().tadForDimensions(castedConst, dimension, dimensionLength);
  } else if (yLen > xLen) {
    tadPack = sd::ConstantTadHelper::getInstance().tadForDimensions(hYShapeInfoNonConst, dimension, dimensionLength);
  } else {
    tadPack = sd::ConstantTadHelper::getInstance().tadForDimensions(castedConst, dimension, dimensionLength);
  }
  auto func = PRAGMA_THREADS_FOR {
    BUILD_DOUBLE_SELECTOR(xType, zType, functions::reduce3::Reduce3,
                          ::exec(opNum, hX, hXShapeInfo, extraParamsVals, hY, hYShapeInfo, hZ, hZShapeInfo, dimension,
                                 dimensionLength, tadShapeInfo, tadOffsets, start, stop),
                          SD_NUMERIC_TYPES, SD_FLOAT_TYPES);
  };

  samediff::Threads::parallel_tad(func, 0, tadPack->numberOfTads());
}
