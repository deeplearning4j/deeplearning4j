/* ******************************************************************************
 *
 * Pairwise operations - GENERIC/FLOAT TYPES
 *
 ******************************************************************************/

// Selective rendering - MUST be included before types.h to define HAS_* flags
#include <system/selective_rendering/core.h>
#include <system/selective_rendering/bool_types.h>
#include <system/selective_rendering/float_types.h>
#include <system/selective_rendering/bfloat_types.h>
#include <system/selective_rendering/int_types.h>
#include <system/selective_rendering/uint_types.h>

#include <array/DataTypeUtils.h>

#include <execution/Threads.h>
#include <helpers/shape.h>
#include <legacy/NativeOpExecutioner.h>
#include <loops/pairwise_transform.h>
#include <system/env_functions.h>
#include <types/bfloat16.h>
#include <types/float16.h>
#include <types/types.h>

#include <algorithm>
#include <cstdint>
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <helpers/cpu/x86_cpu_features.h>
#include <immintrin.h>
#endif

namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
}  // namespace sd

namespace {

static inline sd::LongType pwPhysicalThreads_(sd::LongType workItems, sd::LongType minItemsPerThread) {
  if (workItems <= minItemsPerThread) return 1;
  const sd::LongType envMax = std::max<sd::LongType>(1, static_cast<sd::LongType>(sd::env_maxMasterThreads()));
  const sd::LongType physMax = std::min<sd::LongType>(16, envMax);
  const sd::LongType byWork = std::max<sd::LongType>(1, workItems / std::max<sd::LongType>(1, minItemsPerThread));
  return std::max<sd::LongType>(1, std::min<sd::LongType>(physMax, byWork));
}

template <typename T>
static inline bool pwDisjointRanges_(const T* a, const T* b, sd::LongType len) {
  const auto aStart = reinterpret_cast<uintptr_t>(a);
  const auto bStart = reinterpret_cast<uintptr_t>(b);
  const uintptr_t bytes = static_cast<uintptr_t>(len) * sizeof(T);
  return (aStart + bytes <= bStart) || (bStart + bytes <= aStart);
}

static inline bool pwDenseContigSameShape_(const sd::LongType* xShapeInfo, const sd::LongType* yShapeInfo,
                                           const sd::LongType* zShapeInfo) {
  const sd::LongType rank = shape::rank(xShapeInfo);
  if (rank <= 0 || rank != shape::rank(yShapeInfo) || rank != shape::rank(zShapeInfo)) return false;
  const sd::LongType* xShape = shape::shapeOf(xShapeInfo);
  const sd::LongType* yShape = shape::shapeOf(yShapeInfo);
  const sd::LongType* zShape = shape::shapeOf(zShapeInfo);
  const sd::LongType* xStride = shape::stride(xShapeInfo);
  const sd::LongType* yStride = shape::stride(yShapeInfo);
  const sd::LongType* zStride = shape::stride(zShapeInfo);
  sd::LongType expected = 1;
  for (sd::LongType i = rank - 1; i >= 0; --i) {
    if (xShape[i] != yShape[i] || xShape[i] != zShape[i]) return false;
    if (xShape[i] == 1) continue;
    if (xStride[i] != expected || yStride[i] != expected || zStride[i] != expected) return false;
    expected *= xShape[i];
  }
  return true;
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static bool pwHasAvx2_() {
  static const bool supported = __builtin_cpu_supports("avx2");
  return supported;
}

static bool pwHasAvx2F16c_() {
  static const bool supported = __builtin_cpu_supports("avx2") && sd::cpuSupportsF16c();
  return supported;
}

static inline __attribute__((always_inline, target("avx2"))) __m256 pwBf16ToF32_(__m128i raw) {
  return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
}

static inline __attribute__((always_inline, target("avx2"))) __m128i pwF32ToBf16Exact_(__m256 v) {
  const __m256i bits = _mm256_castps_si256(v);
  const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
  const __m256i rounded =
      _mm256_srli_epi32(_mm256_add_epi32(bits, _mm256_add_epi32(_mm256_set1_epi32(0x7fff), lsb)), 16);
  const __m256 nanMaskF = _mm256_cmp_ps(v, v, _CMP_UNORD_Q);
  __m256i res32 = rounded;
  if (__builtin_expect(_mm256_movemask_ps(nanMaskF) != 0, 0)) {
    res32 = _mm256_blendv_epi8(rounded, _mm256_set1_epi32(0x7fc0), _mm256_castps_si256(nanMaskF));
  }
  return _mm_packus_epi32(_mm256_castsi256_si128(res32), _mm256_extracti128_si256(res32, 1));
}

static inline __attribute__((always_inline, target("avx2,f16c"))) __m128i pwF32ToF16Exact_(__m256 v, __m128i vCanonNan) {
  __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256 nanMaskF = _mm256_cmp_ps(v, v, _CMP_UNORD_Q);
  if (__builtin_expect(_mm256_movemask_ps(nanMaskF) != 0, 0)) {
    const __m256i nm32 = _mm256_castps_si256(nanMaskF);
    const __m128i nm16 = _mm_packs_epi32(_mm256_castsi256_si128(nm32), _mm256_extracti128_si256(nm32, 1));
    h = _mm_blendv_epi8(h, vCanonNan, nm16);
  }
  return h;
}

template <int OpKind>
static inline __attribute__((always_inline, target("avx2"))) __m256 pwApplyVecAvx2_(__m256 vx, __m256 vy) {
  if constexpr (OpKind == 0) return _mm256_add_ps(vx, vy);
  else if constexpr (OpKind == 1) return _mm256_sub_ps(vx, vy);
  else if constexpr (OpKind == 2) return _mm256_mul_ps(vx, vy);
  else if constexpr (OpKind == 3) return _mm256_div_ps(vx, vy);
  else if constexpr (OpKind == 4) return _mm256_sub_ps(vy, vx);
  else return _mm256_div_ps(vy, vx);
}

template <int OpKind>
static inline float pwApplyScalar_(float vx, float vy) {
  if constexpr (OpKind == 0) return vx + vy;
  else if constexpr (OpKind == 1) return vx - vy;
  else if constexpr (OpKind == 2) return vx * vy;
  else if constexpr (OpKind == 3) return vx / vy;
  else if constexpr (OpKind == 4) return vy - vx;
  else return vy / vx;
}

template <int OpKind, bool Stream>
static __attribute__((target("avx2"))) void pwRangeAvx2F32_(
    const float* x, const float* y, float* z, sd::LongType start, sd::LongType stop) {
  sd::LongType i = start;
  if constexpr (Stream) {
    while (i < stop && (reinterpret_cast<uintptr_t>(z + i) & 31u) != 0) {
      z[i] = pwApplyScalar_<OpKind>(x[i], y[i]);
      ++i;
    }
    for (; i + 32 <= stop; i += 32) {
      _mm256_stream_ps(z + i + 0, pwApplyVecAvx2_<OpKind>(_mm256_loadu_ps(x + i + 0), _mm256_loadu_ps(y + i + 0)));
      _mm256_stream_ps(z + i + 8, pwApplyVecAvx2_<OpKind>(_mm256_loadu_ps(x + i + 8), _mm256_loadu_ps(y + i + 8)));
      _mm256_stream_ps(z + i + 16, pwApplyVecAvx2_<OpKind>(_mm256_loadu_ps(x + i + 16), _mm256_loadu_ps(y + i + 16)));
      _mm256_stream_ps(z + i + 24, pwApplyVecAvx2_<OpKind>(_mm256_loadu_ps(x + i + 24), _mm256_loadu_ps(y + i + 24)));
    }
    for (; i + 8 <= stop; i += 8) {
      _mm256_stream_ps(z + i, pwApplyVecAvx2_<OpKind>(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    }
    _mm_sfence();
  } else {
    for (; i + 32 <= stop; i += 32) {
      _mm256_storeu_ps(z + i + 0, pwApplyVecAvx2_<OpKind>(_mm256_loadu_ps(x + i + 0), _mm256_loadu_ps(y + i + 0)));
      _mm256_storeu_ps(z + i + 8, pwApplyVecAvx2_<OpKind>(_mm256_loadu_ps(x + i + 8), _mm256_loadu_ps(y + i + 8)));
      _mm256_storeu_ps(z + i + 16, pwApplyVecAvx2_<OpKind>(_mm256_loadu_ps(x + i + 16), _mm256_loadu_ps(y + i + 16)));
      _mm256_storeu_ps(z + i + 24, pwApplyVecAvx2_<OpKind>(_mm256_loadu_ps(x + i + 24), _mm256_loadu_ps(y + i + 24)));
    }
    for (; i + 8 <= stop; i += 8) {
      _mm256_storeu_ps(z + i, pwApplyVecAvx2_<OpKind>(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    }
  }
  for (; i < stop; ++i) z[i] = pwApplyScalar_<OpKind>(x[i], y[i]);
}

template <int OpKind>
static __attribute__((target("avx2,f16c"))) void pwRangeAvx2F16_(
    const float16* x, const float16* y, float16* z, sd::LongType start, sd::LongType stop) {
  const auto* xb = reinterpret_cast<const uint16_t*>(x);
  const auto* yb = reinterpret_cast<const uint16_t*>(y);
  auto* zb = reinterpret_cast<uint16_t*>(z);
  const __m128i vCanonNan = _mm_set1_epi16(static_cast<short>(0x7fff));
  sd::LongType i = start;
  for (; i + 16 <= stop; i += 16) {
    __m256 vx0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i)));
    __m256 vy0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i)));
    __m256 vx1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i + 8)));
    __m256 vy1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i + 8)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i), pwF32ToF16Exact_(pwApplyVecAvx2_<OpKind>(vx0, vy0), vCanonNan));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i + 8), pwF32ToF16Exact_(pwApplyVecAvx2_<OpKind>(vx1, vy1), vCanonNan));
  }
  for (; i + 8 <= stop; i += 8) {
    __m256 vx = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i)));
    __m256 vy = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i), pwF32ToF16Exact_(pwApplyVecAvx2_<OpKind>(vx, vy), vCanonNan));
  }
  for (; i < stop; ++i) {
    z[i] = static_cast<float16>(pwApplyScalar_<OpKind>(static_cast<float>(x[i]), static_cast<float>(y[i])));
  }
}

template <int OpKind>
static __attribute__((target("avx2"))) void pwRangeAvx2Bf16_(
    const bfloat16* x, const bfloat16* y, bfloat16* z, sd::LongType start, sd::LongType stop) {
  const auto* xb = reinterpret_cast<const uint16_t*>(x);
  const auto* yb = reinterpret_cast<const uint16_t*>(y);
  auto* zb = reinterpret_cast<uint16_t*>(z);
  sd::LongType i = start;
  for (; i + 16 <= stop; i += 16) {
    __m256 vx0 = pwBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i)));
    __m256 vy0 = pwBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i)));
    __m256 vx1 = pwBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i + 8)));
    __m256 vy1 = pwBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i + 8)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i), pwF32ToBf16Exact_(pwApplyVecAvx2_<OpKind>(vx0, vy0)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i + 8), pwF32ToBf16Exact_(pwApplyVecAvx2_<OpKind>(vx1, vy1)));
  }
  for (; i + 8 <= stop; i += 8) {
    __m256 vx = pwBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i)));
    __m256 vy = pwBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i), pwF32ToBf16Exact_(pwApplyVecAvx2_<OpKind>(vx, vy)));
  }
  for (; i < stop; ++i) {
    z[i] = static_cast<bfloat16>(pwApplyScalar_<OpKind>(static_cast<float>(x[i]), static_cast<float>(y[i])));
  }
}

template <typename T>
static void pwDispatchContig_(const T* x, const T* y, T* z, sd::LongType len,
                              void (*rangeFn)(const T*, const T*, T*, sd::LongType, sd::LongType)) {
  if (len <= 4096) {
    rangeFn(x, y, z, 0, len);
    return;
  }
  struct SpinCtx {
    const T* x;
    const T* y;
    T* z;
    sd::LongType len;
    int numTasks;
    void (*fn)(const T*, const T*, T*, sd::LongType, sd::LongType);
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const sd::LongType base = c->len / c->numTasks;
    const sd::LongType rem = c->len % c->numTasks;
    const sd::LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const sd::LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) c->fn(c->x, c->y, c->z, st, en);
  };
  if (len <= 65536) {
    const int numTasks = static_cast<int>(std::min<sd::LongType>(8, std::max<sd::LongType>(2, (len + 4095) / 4096)));
    SpinCtx ctx{x, y, z, len, numTasks, rangeFn};
    if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) return;
    if (len <= 32768) {
      rangeFn(x, y, z, 0, len);
      return;
    }
  } else {
    const int numTasks = static_cast<int>(pwPhysicalThreads_(len, 8192));
    if (numTasks > 1) {
      SpinCtx ctx{x, y, z, len, numTasks, rangeFn};
      if (sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  }
  const sd::LongType numThreads = pwPhysicalThreads_(len, 8192);
  auto func = PRAGMA_THREADS_FOR { rangeFn(x, y, z, start, stop); };
  samediff::Threads::parallel_for(func, 0, len, 1, numThreads);
}

static bool tryFastPairwiseAvx2_(int opNum, sd::DataType xType, const void* hX, const sd::LongType* hXShapeInfo,
                                 const void* hY, const sd::LongType* hYShapeInfo, void* hZ,
                                 const sd::LongType* hZShapeInfo, sd::LongType zLen) {
  int opKind = -1;
  switch (opNum) {
    case sd::pairwise::Add: opKind = 0; break;
    case sd::pairwise::Subtract: opKind = 1; break;
    case sd::pairwise::Multiply: opKind = 2; break;
    case sd::pairwise::Divide: opKind = 3; break;
    case sd::pairwise::ReverseSubtract: opKind = 4; break;
    case sd::pairwise::ReverseDivide: opKind = 5; break;
    default: return false;
  }
  if (zLen <= 1 || !pwDenseContigSameShape_(hXShapeInfo, hYShapeInfo, hZShapeInfo)) return false;
  if (xType == sd::DataType::FLOAT32 && pwHasAvx2_()) {
    const auto* x = reinterpret_cast<const float*>(hX);
    const auto* y = reinterpret_cast<const float*>(hY);
    auto* z = reinterpret_cast<float*>(hZ);
    const bool disjX = pwDisjointRanges_(x, z, zLen);
    const bool disjY = pwDisjointRanges_(y, z, zLen);
    if ((hX != hZ && !disjX) || (hY != hZ && !disjY)) return false;
    const bool useStream = (zLen >= 2097152 && disjX && disjY);
    switch (opKind) {
      case 0: pwDispatchContig_(x, y, z, zLen, useStream ? pwRangeAvx2F32_<0, true> : pwRangeAvx2F32_<0, false>); return true;
      case 1: pwDispatchContig_(x, y, z, zLen, useStream ? pwRangeAvx2F32_<1, true> : pwRangeAvx2F32_<1, false>); return true;
      case 2: pwDispatchContig_(x, y, z, zLen, useStream ? pwRangeAvx2F32_<2, true> : pwRangeAvx2F32_<2, false>); return true;
      case 3: pwDispatchContig_(x, y, z, zLen, useStream ? pwRangeAvx2F32_<3, true> : pwRangeAvx2F32_<3, false>); return true;
      case 4: pwDispatchContig_(x, y, z, zLen, useStream ? pwRangeAvx2F32_<4, true> : pwRangeAvx2F32_<4, false>); return true;
      case 5: pwDispatchContig_(x, y, z, zLen, useStream ? pwRangeAvx2F32_<5, true> : pwRangeAvx2F32_<5, false>); return true;
      default: return false;
    }
  }
#if defined(HAS_FLOAT16)
  if (xType == sd::DataType::HALF && pwHasAvx2F16c_()) {
    const auto* x = reinterpret_cast<const float16*>(hX);
    const auto* y = reinterpret_cast<const float16*>(hY);
    auto* z = reinterpret_cast<float16*>(hZ);
    if ((hX != hZ && !pwDisjointRanges_(x, z, zLen)) || (hY != hZ && !pwDisjointRanges_(y, z, zLen))) return false;
    switch (opKind) {
      case 0: pwDispatchContig_(x, y, z, zLen, pwRangeAvx2F16_<0>); return true;
      case 1: pwDispatchContig_(x, y, z, zLen, pwRangeAvx2F16_<1>); return true;
      case 2: pwDispatchContig_(x, y, z, zLen, pwRangeAvx2F16_<2>); return true;
      case 3: pwDispatchContig_(x, y, z, zLen, pwRangeAvx2F16_<3>); return true;
      case 4: pwDispatchContig_(x, y, z, zLen, pwRangeAvx2F16_<4>); return true;
      case 5: pwDispatchContig_(x, y, z, zLen, pwRangeAvx2F16_<5>); return true;
      default: return false;
    }
  }
#endif
#if defined(HAS_BFLOAT16)
  if (xType == sd::DataType::BFLOAT16 && pwHasAvx2_()) {
    const auto* x = reinterpret_cast<const bfloat16*>(hX);
    const auto* y = reinterpret_cast<const bfloat16*>(hY);
    auto* z = reinterpret_cast<bfloat16*>(hZ);
    if ((hX != hZ && !pwDisjointRanges_(x, z, zLen)) || (hY != hZ && !pwDisjointRanges_(y, z, zLen))) return false;
    switch (opKind) {
      case 0: pwDispatchContig_(x, y, z, zLen, pwRangeAvx2Bf16_<0>); return true;
      case 1: pwDispatchContig_(x, y, z, zLen, pwRangeAvx2Bf16_<1>); return true;
      case 2: pwDispatchContig_(x, y, z, zLen, pwRangeAvx2Bf16_<2>); return true;
      case 3: pwDispatchContig_(x, y, z, zLen, pwRangeAvx2Bf16_<3>); return true;
      case 4: pwDispatchContig_(x, y, z, zLen, pwRangeAvx2Bf16_<4>); return true;
      case 5: pwDispatchContig_(x, y, z, zLen, pwRangeAvx2Bf16_<5>); return true;
      default: return false;
    }
  }
#endif
  return false;
}
#endif

}  // namespace

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execPairwiseTransform(sd::LaunchContext *lc, int opNum, const void *hX,
                                                const sd::LongType *hXShapeInfo, const void *dX,
                                                const sd::LongType *dXShapeInfo, const void *hY,
                                                const sd::LongType *hYShapeInfo, const void *dY,
                                                const sd::LongType *dYShapeInfo, void *hZ,
                                                const sd::LongType *hZShapeInfo, void *dZ,
                                                const sd::LongType *dZShapeInfo, void *extraParams) {
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto yType = sd::ArrayOptions::dataType(hYShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);

  if (sd::DataTypeUtils::isS(xType) || sd::DataTypeUtils::isS(yType) || sd::DataTypeUtils::isS(zType)) {
    std::string errorMessage;
    errorMessage += "NativeOpExecutioner::execPairwiseTransform:: unable to execute on strings. ";
    errorMessage += "X type: ";
    errorMessage += sd::DataTypeUtils::asString(xType);
    errorMessage += " Y type: ";
    errorMessage += sd::DataTypeUtils::asString(yType);
    errorMessage += " Z type: ";
    errorMessage += sd::DataTypeUtils::asString(zType);
    THROW_EXCEPTION(errorMessage.c_str());
  }

  if (xType != zType || yType != zType) {
    std::string errorMessage;
    errorMessage += "NativeOpExecutioner::execPairwiseTransform requires all operands to have the same data type. ";
    errorMessage += "X type: ";
    errorMessage += sd::DataTypeUtils::asString(xType);
    errorMessage += " Y type: ";
    errorMessage += sd::DataTypeUtils::asString(yType);
    errorMessage += " Z type: ";
    errorMessage += sd::DataTypeUtils::asString(zType);
    THROW_EXCEPTION(errorMessage.c_str());
  }

  // Empty array fast-path: if any operand has a null data pointer or an empty shape,
  // there is nothing to compute. This handles Java-created Nd4j.empty() singletons whose
  // native shape info may lack the ARRAY_EMPTY flag but whose data buffer pointer is null,
  // as well as shape infos that do carry the ARRAY_EMPTY flag or have zero length.
  if (hX == nullptr || hY == nullptr || hZ == nullptr
      || shape::isEmptyConst(hZShapeInfo) || shape::length(hZShapeInfo) == 0) {
    return;
  }

  auto zLen = shape::length(hZShapeInfo);
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if (tryFastPairwiseAvx2_(opNum, xType, hX, hXShapeInfo, hY, hYShapeInfo, hZ, hZShapeInfo, zLen)) {
    return;
  }
#endif

  if (zLen <= 1024) {
    BUILD_SINGLE_SELECTOR_THRICE(xType, functions::pairwise_transforms::PairWiseTransform,
                                 ::exec(opNum, hX, hXShapeInfo, hY, hYShapeInfo, hZ, hZShapeInfo, extraParams, 0, zLen),
                                 SD_COMMON_TYPES);
    return;
  }

  struct GenericPwCtx {
    sd::DataType xType;
    int opNum;
    const void* hX;
    const sd::LongType* hXShapeInfo;
    const void* hY;
    const sd::LongType* hYShapeInfo;
    void* hZ;
    const sd::LongType* hZShapeInfo;
    void* extraParams;
    sd::LongType zLen;
    int numTasks;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const GenericPwCtx*>(raw);
    const sd::LongType base = c->zLen / c->numTasks;
    const sd::LongType rem = c->zLen % c->numTasks;
    const sd::LongType start = taskId * base + (taskId < rem ? taskId : rem);
    const sd::LongType stop = start + base + (taskId < rem ? 1 : 0);
    if (start < stop) {
      BUILD_SINGLE_SELECTOR_THRICE(
          c->xType, functions::pairwise_transforms::PairWiseTransform,
          ::exec(c->opNum, c->hX, c->hXShapeInfo, c->hY, c->hYShapeInfo, c->hZ, c->hZShapeInfo, c->extraParams, start,
                 stop),
          SD_COMMON_TYPES);
    }
  };
  if (zLen <= 65536) {
    const int numTasks = static_cast<int>(std::min<sd::LongType>(8, std::max<sd::LongType>(2, zLen / 1024)));
    GenericPwCtx ctx{xType, opNum, hX, hXShapeInfo, hY, hYShapeInfo, hZ, hZShapeInfo, extraParams, zLen, numTasks};
    if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) return;
  } else {
    const int numTasks = static_cast<int>(pwPhysicalThreads_(zLen, 1024));
    if (numTasks > 1) {
      GenericPwCtx ctx{xType, opNum, hX, hXShapeInfo, hY, hYShapeInfo, hZ, hZShapeInfo, extraParams, zLen, numTasks};
      if (sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  }

  auto func = PRAGMA_THREADS_FOR {
    BUILD_SINGLE_SELECTOR_THRICE(xType, functions::pairwise_transforms::PairWiseTransform,
                                 ::exec(opNum, hX, hXShapeInfo, hY, hYShapeInfo, hZ, hZShapeInfo, extraParams, start, stop),
                                 SD_COMMON_TYPES);
  };

  samediff::Threads::parallel_for(
      func, 0, zLen, 1,
      pwPhysicalThreads_(zLen, 1024));
}
