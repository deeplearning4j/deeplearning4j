/* ******************************************************************************
 *
 * Scalar operations - FLOAT TYPES ONLY
 *
 ******************************************************************************/

// Selective rendering - include ALL types (this is the master implementation)
#include <system/op_boilerplate.h>

#include <array/DataTypeUtils.h>

#include <execution/Threads.h>
#include <helpers/shape.h>
#include <legacy/NativeOpExecutioner.h>
#include <loops/scalar.h>
#include <system/env_functions.h>
#include <types/bfloat16.h>
#include <types/float16.h>
#include <types/types.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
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

static inline sd::LongType scPhysicalThreads_(sd::LongType workItems, sd::LongType minItemsPerThread) {
  if (workItems <= minItemsPerThread) return 1;
  const sd::LongType envMax = std::max<sd::LongType>(1, static_cast<sd::LongType>(sd::env_maxMasterThreads()));
  const sd::LongType physMax = std::min<sd::LongType>(16, envMax);
  const sd::LongType byWork = std::max<sd::LongType>(1, workItems / std::max<sd::LongType>(1, minItemsPerThread));
  return std::max<sd::LongType>(1, std::min<sd::LongType>(physMax, byWork));
}

template <typename T>
static inline bool scDisjointRanges_(const T* a, const T* b, sd::LongType len) {
  const auto aStart = reinterpret_cast<uintptr_t>(a);
  const auto bStart = reinterpret_cast<uintptr_t>(b);
  const uintptr_t bytes = static_cast<uintptr_t>(len) * sizeof(T);
  return (aStart + bytes <= bStart) || (bStart + bytes <= aStart);
}

static inline bool scDenseContigSameShape_(const sd::LongType* xShapeInfo, const sd::LongType* zShapeInfo) {
  const sd::LongType xRank = shape::rank(xShapeInfo);
  if (xRank != shape::rank(zShapeInfo) || xRank <= 0) return false;
  const sd::LongType* xShape = shape::shapeOf(xShapeInfo);
  const sd::LongType* zShape = shape::shapeOf(zShapeInfo);
  const sd::LongType* xStride = shape::stride(xShapeInfo);
  const sd::LongType* zStride = shape::stride(zShapeInfo);
  sd::LongType expected = 1;
  for (sd::LongType i = xRank - 1; i >= 0; --i) {
    if (xShape[i] != zShape[i]) return false;
    if (xShape[i] == 1) continue;
    if (xStride[i] != expected || zStride[i] != expected) return false;
    expected *= xShape[i];
  }
  return true;
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static bool scHasAvx2_() {
  static const bool supported = __builtin_cpu_supports("avx2");
  return supported;
}

static bool scHasAvx2F16c_() {
  static const bool supported = __builtin_cpu_supports("avx2") && sd::cpuSupportsF16c();
  return supported;
}

static inline __attribute__((always_inline, target("avx2"))) __m256 scBf16ToF32_(__m128i raw) {
  return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
}

static inline __attribute__((always_inline, target("avx2"))) __m128i scF32ToBf16Exact_(__m256 v) {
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

static inline __attribute__((always_inline, target("avx2,f16c"))) __m128i scF32ToF16Exact_(__m256 v, __m128i vCanonNan) {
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
static inline __attribute__((always_inline, target("avx2"))) __m256 scApplyVecAvx2_(__m256 vx, __m256 vs) {
  if constexpr (OpKind == 0) return _mm256_add_ps(vx, vs);
  else if constexpr (OpKind == 1) return _mm256_sub_ps(vx, vs);
  else if constexpr (OpKind == 2) return _mm256_mul_ps(vx, vs);
  else if constexpr (OpKind == 3) return _mm256_div_ps(vx, vs);
  else if constexpr (OpKind == 4) return _mm256_sub_ps(vs, vx);
  else if constexpr (OpKind == 5) return _mm256_div_ps(vs, vx);
  else return _mm256_mul_ps(vx, vx);
}

template <int OpKind>
static inline float scApplyScalar_(float vx, float s) {
  if constexpr (OpKind == 0) return vx + s;
  else if constexpr (OpKind == 1) return vx - s;
  else if constexpr (OpKind == 2) return vx * s;
  else if constexpr (OpKind == 3) return vx / s;
  else if constexpr (OpKind == 4) return s - vx;
  else if constexpr (OpKind == 5) return s / vx;
  else return vx * vx;
}

template <int OpKind, bool Stream>
static __attribute__((target("avx2"))) void scRangeAvx2F32_(
    const float* x, float* z, float s, sd::LongType start, sd::LongType stop) {
  const __m256 vs = _mm256_set1_ps(s);
  sd::LongType i = start;
  if constexpr (Stream) {
    while (i < stop && (reinterpret_cast<uintptr_t>(z + i) & 31u) != 0) {
      z[i] = scApplyScalar_<OpKind>(x[i], s);
      ++i;
    }
    for (; i + 32 <= stop; i += 32) {
      _mm256_stream_ps(z + i + 0, scApplyVecAvx2_<OpKind>(_mm256_loadu_ps(x + i + 0), vs));
      _mm256_stream_ps(z + i + 8, scApplyVecAvx2_<OpKind>(_mm256_loadu_ps(x + i + 8), vs));
      _mm256_stream_ps(z + i + 16, scApplyVecAvx2_<OpKind>(_mm256_loadu_ps(x + i + 16), vs));
      _mm256_stream_ps(z + i + 24, scApplyVecAvx2_<OpKind>(_mm256_loadu_ps(x + i + 24), vs));
    }
    for (; i + 8 <= stop; i += 8) {
      _mm256_stream_ps(z + i, scApplyVecAvx2_<OpKind>(_mm256_loadu_ps(x + i), vs));
    }
    _mm_sfence();
  } else {
    for (; i + 32 <= stop; i += 32) {
      _mm256_storeu_ps(z + i + 0, scApplyVecAvx2_<OpKind>(_mm256_loadu_ps(x + i + 0), vs));
      _mm256_storeu_ps(z + i + 8, scApplyVecAvx2_<OpKind>(_mm256_loadu_ps(x + i + 8), vs));
      _mm256_storeu_ps(z + i + 16, scApplyVecAvx2_<OpKind>(_mm256_loadu_ps(x + i + 16), vs));
      _mm256_storeu_ps(z + i + 24, scApplyVecAvx2_<OpKind>(_mm256_loadu_ps(x + i + 24), vs));
    }
    for (; i + 8 <= stop; i += 8) {
      _mm256_storeu_ps(z + i, scApplyVecAvx2_<OpKind>(_mm256_loadu_ps(x + i), vs));
    }
  }
  for (; i < stop; ++i) z[i] = scApplyScalar_<OpKind>(x[i], s);
}

template <int OpKind>
static __attribute__((target("avx2,f16c"))) void scRangeAvx2F16_(
    const float16* x, float16* z, float s, sd::LongType start, sd::LongType stop) {
  const auto* xb = reinterpret_cast<const uint16_t*>(x);
  auto* zb = reinterpret_cast<uint16_t*>(z);
  const __m256 vs = _mm256_set1_ps(s);
  const __m128i vCanonNan = _mm_set1_epi16(static_cast<short>(0x7fff));
  sd::LongType i = start;
  for (; i + 16 <= stop; i += 16) {
    __m256 vx0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i)));
    __m256 vx1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i + 8)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i), scF32ToF16Exact_(scApplyVecAvx2_<OpKind>(vx0, vs), vCanonNan));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i + 8), scF32ToF16Exact_(scApplyVecAvx2_<OpKind>(vx1, vs), vCanonNan));
  }
  for (; i + 8 <= stop; i += 8) {
    __m256 vx = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i), scF32ToF16Exact_(scApplyVecAvx2_<OpKind>(vx, vs), vCanonNan));
  }
  for (; i < stop; ++i) {
    z[i] = static_cast<float16>(scApplyScalar_<OpKind>(static_cast<float>(x[i]), s));
  }
}

template <int OpKind>
static __attribute__((target("avx2"))) void scRangeAvx2Bf16_(
    const bfloat16* x, bfloat16* z, float s, sd::LongType start, sd::LongType stop) {
  const auto* xb = reinterpret_cast<const uint16_t*>(x);
  auto* zb = reinterpret_cast<uint16_t*>(z);
  const __m256 vs = _mm256_set1_ps(s);
  sd::LongType i = start;
  for (; i + 16 <= stop; i += 16) {
    __m256 vx0 = scBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i)));
    __m256 vx1 = scBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i + 8)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i), scF32ToBf16Exact_(scApplyVecAvx2_<OpKind>(vx0, vs)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i + 8), scF32ToBf16Exact_(scApplyVecAvx2_<OpKind>(vx1, vs)));
  }
  for (; i + 8 <= stop; i += 8) {
    __m256 vx = scBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i), scF32ToBf16Exact_(scApplyVecAvx2_<OpKind>(vx, vs)));
  }
  for (; i < stop; ++i) {
    z[i] = static_cast<bfloat16>(scApplyScalar_<OpKind>(static_cast<float>(x[i]), s));
  }
}

static inline bool scDenseContigBuffer_(const sd::LongType* shapeInfo) {
  const sd::LongType rank = shape::rank(shapeInfo);
  if (rank <= 0) return true;
  const sd::LongType* dims = shape::shapeOf(shapeInfo);
  const sd::LongType* strides = shape::stride(shapeInfo);
  // Check dense C-order contiguous
  bool cOk = true;
  sd::LongType expected = 1;
  for (sd::LongType i = rank - 1; i >= 0; --i) {
    if (dims[i] == 1) continue;
    if (strides[i] != expected) {
      cOk = false;
      break;
    }
    expected *= dims[i];
  }
  if (cOk) return true;
  // Check dense F-order contiguous
  expected = 1;
  for (sd::LongType i = 0; i < rank; ++i) {
    if (dims[i] == 1) continue;
    if (strides[i] != expected) return false;
    expected *= dims[i];
  }
  return true;
}

template <bool Stream>
static __attribute__((target("avx2"))) void scFillBytesAvx2Range_(
    uint8_t* dst, const uint8_t pat32[32], size_t startByte, size_t stopByte) {
  const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pat32));
  size_t off = startByte;
  if constexpr (Stream) {
    while (off < stopByte && (reinterpret_cast<uintptr_t>(dst + off) & 31u) != 0) {
      dst[off] = pat32[off & 31u];
      ++off;
    }
    // Rotate pattern if start alignment shifted relative to element boundary?
    // Caller guarantees startByte & 31u == 0 and elemSize divides 32, so pat32 is aligned at every 32B boundary.
    // Re-load rotated pattern only if base dst pointer wasn't 32B-aligned:
    uint8_t rot32[32];
    const size_t shift = (reinterpret_cast<uintptr_t>(dst + off) - reinterpret_cast<uintptr_t>(dst)) & 31u;
    if (shift != 0) {
      for (size_t k = 0; k < 32; ++k) rot32[k] = pat32[(k + shift) & 31u];
    }
    const __m256i vr = (shift != 0) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rot32)) : v;
    for (; off + 128 <= stopByte; off += 128) {
      _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + off + 0), vr);
      _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + off + 32), vr);
      _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + off + 64), vr);
      _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + off + 96), vr);
    }
    for (; off + 32 <= stopByte; off += 32) {
      _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + off), vr);
    }
    _mm_sfence();
  } else {
    for (; off + 128 <= stopByte; off += 128) {
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 0), v);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32), v);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 64), v);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 96), v);
    }
    for (; off + 32 <= stopByte; off += 32) {
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), v);
    }
  }
  for (; off < stopByte; ++off) dst[off] = pat32[off & 31u];
}

static bool scTryFastScalarCopyPws_(sd::DataType xType, void* hZ, const sd::LongType* hZShapeInfo,
                                    const void* hScalar, sd::LongType zLen, bool allowParallelism) {
  if (zLen <= 0 || hZ == nullptr || hScalar == nullptr) return true;
  const size_t elemSize = sd::DataTypeUtils::sizeOfElement(xType);
  if (elemSize != 1 && elemSize != 2 && elemSize != 4 && elemSize != 8) return false;
  if (zLen == 1) {
    std::memcpy(hZ, hScalar, elemSize);
    return true;
  }
  if (!scDenseContigBuffer_(hZShapeInfo) || !scHasAvx2_()) return false;
  const size_t totalBytes = static_cast<size_t>(zLen) * elemSize;
  uint8_t pat32[32];
  const auto* sb = static_cast<const uint8_t*>(hScalar);
  for (size_t off = 0; off < 32; off += elemSize) {
    std::memcpy(pat32 + off, sb, elemSize);
  }
  auto* dst = static_cast<uint8_t*>(hZ);
  if (!allowParallelism || totalBytes < 65536) {
    scFillBytesAvx2Range_<false>(dst, pat32, 0, totalBytes);
    return true;
  }
  const bool useStream = (totalBytes >= 524288);
  const int envMax = std::max(1, sd::env_maxMasterThreads());
  const int physCap = std::min(16, envMax);
  const int maxWorkers = (totalBytes <= 1048576) ? std::min(8, physCap) : physCap;
  const int numTasks = std::max(1, std::min(maxWorkers, static_cast<int>(totalBytes / 65536)));
  if (numTasks <= 1) {
    if (useStream) scFillBytesAvx2Range_<true>(dst, pat32, 0, totalBytes);
    else scFillBytesAvx2Range_<false>(dst, pat32, 0, totalBytes);
    return true;
  }
  struct FillCtx {
    uint8_t* dst;
    const uint8_t* pat32;
    size_t totalBytes;
    int numTasks;
    bool useStream;
  };
  FillCtx ctx{dst, pat32, totalBytes, numTasks, useStream};
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const FillCtx*>(raw);
    size_t st = (c->totalBytes * static_cast<size_t>(taskId)) / static_cast<size_t>(c->numTasks);
    size_t en = (c->totalBytes * static_cast<size_t>(taskId + 1)) / static_cast<size_t>(c->numTasks);
    // Align chunk boundaries to 64 bytes (divisible by 32 and all elemSize <= 8) to avoid false sharing
    if (taskId > 0) st &= ~static_cast<size_t>(63);
    if (taskId + 1 < c->numTasks) en &= ~static_cast<size_t>(63);
    if (st < en) {
      if (c->useStream) scFillBytesAvx2Range_<true>(c->dst, c->pat32, st, en);
      else scFillBytesAvx2Range_<false>(c->dst, c->pat32, st, en);
    }
  };
  const bool ran = (totalBytes <= 1048576)
                       ? sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)
                       : sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx);
  if (ran) return true;
  auto func = PRAGMA_THREADS_DO {
    size_t st = (totalBytes * static_cast<size_t>(thread_id)) / static_cast<size_t>(numThreads);
    size_t en = (totalBytes * static_cast<size_t>(thread_id + 1)) / static_cast<size_t>(numThreads);
    if (thread_id > 0) st &= ~static_cast<size_t>(63);
    if (thread_id + 1 < numThreads) en &= ~static_cast<size_t>(63);
    if (st < en) {
      if (useStream) scFillBytesAvx2Range_<true>(dst, pat32, st, en);
      else scFillBytesAvx2Range_<false>(dst, pat32, st, en);
    }
  };
  samediff::Threads::parallel_do(func, numTasks);
  return true;
}

template <typename T>
static void scDispatchContig_(const T* x, T* z, float s, sd::LongType len, bool allowParallelism,
                              void (*rangeFn)(const T*, T*, float, sd::LongType, sd::LongType)) {
  if (!allowParallelism || len <= 4096) {
    rangeFn(x, z, s, 0, len);
    return;
  }
  struct SpinCtx {
    const T* x;
    T* z;
    float s;
    sd::LongType len;
    int numTasks;
    void (*fn)(const T*, T*, float, sd::LongType, sd::LongType);
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const sd::LongType base = c->len / c->numTasks;
    const sd::LongType rem = c->len % c->numTasks;
    const sd::LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const sd::LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) c->fn(c->x, c->z, c->s, st, en);
  };
  if (len <= 65536) {
    const int numTasks = static_cast<int>(std::min<sd::LongType>(8, std::max<sd::LongType>(2, (len + 4095) / 4096)));
    SpinCtx ctx{x, z, s, len, numTasks, rangeFn};
    if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) return;
    if (len <= 32768) {
      rangeFn(x, z, s, 0, len);
      return;
    }
  } else {
    const int numTasks = static_cast<int>(scPhysicalThreads_(len, 8192));
    if (numTasks > 1) {
      SpinCtx ctx{x, z, s, len, numTasks, rangeFn};
      if (sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  }
  const sd::LongType numThreads = scPhysicalThreads_(len, 8192);
  auto func = PRAGMA_THREADS_FOR { rangeFn(x, z, s, start, stop); };
  samediff::Threads::parallel_for(func, 0, len, 1, numThreads);
}

#if defined(HAS_INT32)
template <int Op>
static __attribute__((target("avx2"))) void scRangeAvx2I32_(
    const int32_t* x, int32_t* z, int32_t s, sd::LongType start, sd::LongType stop) {
  const __m256i vs = _mm256_set1_epi32(s);
  sd::LongType i = start;
  for (; i + 32 <= stop; i += 32) {
    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i + 8));
    const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i + 16));
    const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i + 24));
    __m256i r0, r1, r2, r3;
    if constexpr (Op == 0) {
      r0 = _mm256_add_epi32(v0, vs); r1 = _mm256_add_epi32(v1, vs);
      r2 = _mm256_add_epi32(v2, vs); r3 = _mm256_add_epi32(v3, vs);
    } else if constexpr (Op == 1) {
      r0 = _mm256_sub_epi32(v0, vs); r1 = _mm256_sub_epi32(v1, vs);
      r2 = _mm256_sub_epi32(v2, vs); r3 = _mm256_sub_epi32(v3, vs);
    } else if constexpr (Op == 2) {
      r0 = _mm256_mullo_epi32(v0, vs); r1 = _mm256_mullo_epi32(v1, vs);
      r2 = _mm256_mullo_epi32(v2, vs); r3 = _mm256_mullo_epi32(v3, vs);
    } else {
      r0 = _mm256_sub_epi32(vs, v0); r1 = _mm256_sub_epi32(vs, v1);
      r2 = _mm256_sub_epi32(vs, v2); r3 = _mm256_sub_epi32(vs, v3);
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(z + i), r0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(z + i + 8), r1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(z + i + 16), r2);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(z + i + 24), r3);
  }
  for (; i + 8 <= stop; i += 8) {
    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
    __m256i r0;
    if constexpr (Op == 0) r0 = _mm256_add_epi32(v0, vs);
    else if constexpr (Op == 1) r0 = _mm256_sub_epi32(v0, vs);
    else if constexpr (Op == 2) r0 = _mm256_mullo_epi32(v0, vs);
    else r0 = _mm256_sub_epi32(vs, v0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(z + i), r0);
  }
  for (; i < stop; ++i) {
    const uint32_t ux = static_cast<uint32_t>(x[i]);
    const uint32_t us = static_cast<uint32_t>(s);
    if constexpr (Op == 0) z[i] = static_cast<int32_t>(ux + us);
    else if constexpr (Op == 1) z[i] = static_cast<int32_t>(ux - us);
    else if constexpr (Op == 2) z[i] = static_cast<int32_t>(ux * us);
    else z[i] = static_cast<int32_t>(us - ux);
  }
}

static void scDispatchContigI32_(const int32_t* x, int32_t* z, int32_t s, sd::LongType len, bool allowParallelism,
                                 void (*rangeFn)(const int32_t*, int32_t*, int32_t, sd::LongType, sd::LongType)) {
  if (!allowParallelism || len <= 8192) {
    rangeFn(x, z, s, 0, len);
    return;
  }
  struct SpinCtx {
    const int32_t* x;
    int32_t* z;
    int32_t s;
    sd::LongType len;
    int numTasks;
    void (*fn)(const int32_t*, int32_t*, int32_t, sd::LongType, sd::LongType);
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const sd::LongType base = c->len / c->numTasks;
    const sd::LongType rem = c->len % c->numTasks;
    const sd::LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const sd::LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) c->fn(c->x, c->z, c->s, st, en);
  };
  if (len <= 65536) {
    const int numTasks = static_cast<int>(std::min<sd::LongType>(8, std::max<sd::LongType>(2, (len + 4095) / 4096)));
    SpinCtx ctx{x, z, s, len, numTasks, rangeFn};
    if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) return;
    if (len <= 32768) {
      rangeFn(x, z, s, 0, len);
      return;
    }
  } else {
    const int numTasks = static_cast<int>(scPhysicalThreads_(len, 8192));
    if (numTasks > 1) {
      SpinCtx ctx{x, z, s, len, numTasks, rangeFn};
      if (sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  }
  const sd::LongType numThreads = scPhysicalThreads_(len, 8192);
  auto func = PRAGMA_THREADS_FOR { rangeFn(x, z, s, start, stop); };
  samediff::Threads::parallel_for(func, 0, len, 1, numThreads);
}
#endif

static bool tryFastScalarAvx2_(int opNum, sd::DataType xType, const void* hX, const sd::LongType* hXShapeInfo,
                               void* hZ, const sd::LongType* hZShapeInfo, const void* hScalar,
                               sd::LongType zLen, bool allowParallelism) {
  if (opNum == sd::scalar::CopyPws) {
    return scTryFastScalarCopyPws_(xType, hZ, hZShapeInfo, hScalar, zLen, allowParallelism);
  }
  int opKind = -1;
  switch (opNum) {
    case sd::scalar::Add: opKind = 0; break;
    case sd::scalar::Subtract: opKind = 1; break;
    case sd::scalar::Multiply: opKind = 2; break;
    case sd::scalar::Divide: opKind = 3; break;
    case sd::scalar::ReverseSubtract: opKind = 4; break;
    case sd::scalar::ReverseDivide: opKind = 5; break;
    case sd::scalar::Pow: opKind = 6; break;
    default: return false;
  }
  if (zLen <= 1 || !scDenseContigSameShape_(hXShapeInfo, hZShapeInfo)) return false;
  if (xType == sd::DataType::FLOAT32 && scHasAvx2_()) {
    const auto* x = reinterpret_cast<const float*>(hX);
    auto* z = reinterpret_cast<float*>(hZ);
    const float s = *reinterpret_cast<const float*>(hScalar);
    if (opKind == 6 && s != 2.0f) return false;
    const bool disj = scDisjointRanges_(x, z, zLen);
    if (hX != hZ && !disj) return false;
    const bool useStream = (zLen >= 2097152 && disj);
    switch (opKind) {
      case 0: scDispatchContig_(x, z, s, zLen, allowParallelism, useStream ? scRangeAvx2F32_<0, true> : scRangeAvx2F32_<0, false>); return true;
      case 1: scDispatchContig_(x, z, s, zLen, allowParallelism, useStream ? scRangeAvx2F32_<1, true> : scRangeAvx2F32_<1, false>); return true;
      case 2: scDispatchContig_(x, z, s, zLen, allowParallelism, useStream ? scRangeAvx2F32_<2, true> : scRangeAvx2F32_<2, false>); return true;
      case 3: scDispatchContig_(x, z, s, zLen, allowParallelism, useStream ? scRangeAvx2F32_<3, true> : scRangeAvx2F32_<3, false>); return true;
      case 4: scDispatchContig_(x, z, s, zLen, allowParallelism, useStream ? scRangeAvx2F32_<4, true> : scRangeAvx2F32_<4, false>); return true;
      case 5: scDispatchContig_(x, z, s, zLen, allowParallelism, useStream ? scRangeAvx2F32_<5, true> : scRangeAvx2F32_<5, false>); return true;
      case 6: scDispatchContig_(x, z, s, zLen, allowParallelism, useStream ? scRangeAvx2F32_<6, true> : scRangeAvx2F32_<6, false>); return true;
      default: return false;
    }
  }
#if defined(HAS_FLOAT16)
  if (xType == sd::DataType::HALF && scHasAvx2F16c_()) {
    const auto* x = reinterpret_cast<const float16*>(hX);
    auto* z = reinterpret_cast<float16*>(hZ);
    if (hX != hZ && !scDisjointRanges_(x, z, zLen)) return false;
    const float s = static_cast<float>(*reinterpret_cast<const float16*>(hScalar));
    switch (opKind) {
      case 0: scDispatchContig_(x, z, s, zLen, allowParallelism, scRangeAvx2F16_<0>); return true;
      case 1: scDispatchContig_(x, z, s, zLen, allowParallelism, scRangeAvx2F16_<1>); return true;
      case 2: scDispatchContig_(x, z, s, zLen, allowParallelism, scRangeAvx2F16_<2>); return true;
      case 3: scDispatchContig_(x, z, s, zLen, allowParallelism, scRangeAvx2F16_<3>); return true;
      case 4: scDispatchContig_(x, z, s, zLen, allowParallelism, scRangeAvx2F16_<4>); return true;
      case 5: scDispatchContig_(x, z, s, zLen, allowParallelism, scRangeAvx2F16_<5>); return true;
      default: return false;
    }
  }
#endif
#if defined(HAS_BFLOAT16)
  if (xType == sd::DataType::BFLOAT16 && scHasAvx2_()) {
    const auto* x = reinterpret_cast<const bfloat16*>(hX);
    auto* z = reinterpret_cast<bfloat16*>(hZ);
    if (hX != hZ && !scDisjointRanges_(x, z, zLen)) return false;
    const float s = static_cast<float>(*reinterpret_cast<const bfloat16*>(hScalar));
    switch (opKind) {
      case 0: scDispatchContig_(x, z, s, zLen, allowParallelism, scRangeAvx2Bf16_<0>); return true;
      case 1: scDispatchContig_(x, z, s, zLen, allowParallelism, scRangeAvx2Bf16_<1>); return true;
      case 2: scDispatchContig_(x, z, s, zLen, allowParallelism, scRangeAvx2Bf16_<2>); return true;
      case 3: scDispatchContig_(x, z, s, zLen, allowParallelism, scRangeAvx2Bf16_<3>); return true;
      case 4: scDispatchContig_(x, z, s, zLen, allowParallelism, scRangeAvx2Bf16_<4>); return true;
      case 5: scDispatchContig_(x, z, s, zLen, allowParallelism, scRangeAvx2Bf16_<5>); return true;
      default: return false;
    }
  }
#endif
#if defined(HAS_INT32)
  if (xType == sd::DataType::INT32 && scHasAvx2_() &&
      (opKind == 0 || opKind == 1 || opKind == 2 || opKind == 4)) {
    const auto* x = reinterpret_cast<const int32_t*>(hX);
    auto* z = reinterpret_cast<int32_t*>(hZ);
    if (hX != hZ && !scDisjointRanges_(x, z, zLen)) return false;
    const int32_t s = *reinterpret_cast<const int32_t*>(hScalar);
    switch (opKind) {
      case 0: scDispatchContigI32_(x, z, s, zLen, allowParallelism, scRangeAvx2I32_<0>); return true;
      case 1: scDispatchContigI32_(x, z, s, zLen, allowParallelism, scRangeAvx2I32_<1>); return true;
      case 2: scDispatchContigI32_(x, z, s, zLen, allowParallelism, scRangeAvx2I32_<2>); return true;
      case 4: scDispatchContigI32_(x, z, s, zLen, allowParallelism, scRangeAvx2I32_<4>); return true;
      default: return false;
    }
  }
#endif
  return false;
}
#endif

}  // namespace

////////////////////////////////////////////////////////////////////////
// Non-TAD execScalar using BUILD_SINGLE_SELECTOR_THRICE (same type for X, Y, Z)
void NativeOpExecutioner::execScalar(sd::LaunchContext *lc, int opNum, const void *hX, const sd::LongType *hXShapeInfo,
                                     const void *dX, const sd::LongType *dXShapeInfo, void *hZ,
                                     const sd::LongType *hZShapeInfo, void *dZ, const sd::LongType *dZShapeInfo,
                                     const void *hScalar, const sd::LongType *hScalarShapeInfo, const void *dScalar,
                                     const sd::LongType *dScalarShapeInfo, void *extraParams, bool allowParallelism) {
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto yType = sd::ArrayOptions::dataType(hScalarShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);
  // The kernel is instantiated for one storage type and reads the scalar and
  // writes z through X's type; any other operand type would be reinterpreted.
  if (xType != yType || xType != zType) {
    std::string errorMessage = "NativeOpExecutioner::execScalar requires X, Y and Z to have the same data type: X=";
    errorMessage += sd::DataTypeUtils::asString(xType);
    errorMessage += ", Y=";
    errorMessage += sd::DataTypeUtils::asString(yType);
    errorMessage += ", Z=";
    errorMessage += sd::DataTypeUtils::asString(zType);
    THROW_EXCEPTION(errorMessage.c_str());
  }

  auto zLen = shape::length(hZShapeInfo);

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if (tryFastScalarAvx2_(opNum, xType, hX, hXShapeInfo, hZ, hZShapeInfo, hScalar, zLen, allowParallelism)) {
    return;
  }
#endif

  if (!allowParallelism || zLen <= 1024) {
    BUILD_SINGLE_SELECTOR_THRICE(xType, functions::scalar::ScalarTransform,
                                 ::transform(opNum, hX, hXShapeInfo, hZ, hZShapeInfo, hScalar, extraParams, 0, zLen),
                                 SD_COMMON_TYPES);
    return;
  }

  struct GenericScCtx {
    sd::DataType xType;
    int opNum;
    const void* hX;
    const sd::LongType* hXShapeInfo;
    void* hZ;
    const sd::LongType* hZShapeInfo;
    const void* hScalar;
    void* extraParams;
    sd::LongType zLen;
    int numTasks;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const GenericScCtx*>(raw);
    const sd::LongType base = c->zLen / c->numTasks;
    const sd::LongType rem = c->zLen % c->numTasks;
    const sd::LongType start = taskId * base + (taskId < rem ? taskId : rem);
    const sd::LongType stop = start + base + (taskId < rem ? 1 : 0);
    if (start < stop) {
      BUILD_SINGLE_SELECTOR_THRICE(
          c->xType, functions::scalar::ScalarTransform,
          ::transform(c->opNum, c->hX, c->hXShapeInfo, c->hZ, c->hZShapeInfo, c->hScalar, c->extraParams, start, stop),
          SD_COMMON_TYPES);
    }
  };
  if (zLen <= 65536) {
    const int numTasks = static_cast<int>(std::min<sd::LongType>(8, std::max<sd::LongType>(2, zLen / 1024)));
    GenericScCtx ctx{xType, opNum, hX, hXShapeInfo, hZ, hZShapeInfo, hScalar, extraParams, zLen, numTasks};
    if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) return;
  } else {
    const int numTasks = static_cast<int>(scPhysicalThreads_(zLen, 1024));
    if (numTasks > 1) {
      GenericScCtx ctx{xType, opNum, hX, hXShapeInfo, hZ, hZShapeInfo, hScalar, extraParams, zLen, numTasks};
      if (sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  }

  auto func = PRAGMA_THREADS_FOR {
    BUILD_SINGLE_SELECTOR_THRICE(xType, functions::scalar::ScalarTransform,
                                 ::transform(opNum, hX, hXShapeInfo, hZ, hZShapeInfo, hScalar, extraParams, start, stop),
                                 SD_COMMON_TYPES);
  };

  samediff::Threads::parallel_for(
      func, 0, zLen, 1,
      scPhysicalThreads_(zLen, 1024));
}
