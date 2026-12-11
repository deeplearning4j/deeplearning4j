/* ******************************************************************************
 *
 * IndexReduce operations - uses SD_COMMON_TYPES and SD_INDEXING_TYPES
 *
 ******************************************************************************/

// Selective rendering - MUST be included before types.h to define HAS_* flags
#include <system/selective_rendering/core.h>
#include <system/selective_rendering/bool_types.h>
#include <system/selective_rendering/float_types.h>
#include <system/selective_rendering/bfloat_types.h>
#include <system/selective_rendering/int_types.h>
#include <system/selective_rendering/uint_types.h>

#include <helpers/ConstantShapeHelper.h>
#include <helpers/ConstantTadHelper.h>
#include <legacy/NativeOpExecutioner.h>
#include <loops/indexreduce.h>
#include <math/templatemath.h>
#include <system/Environment.h>
#include <types/types.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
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

namespace {

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
static bool idxRedHasAvx2F16c_() {
  static const bool supported = []() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && sd::cpuSupportsF16c();
  }();
  return supported;
}

template <int StorageKind>
static __attribute__((target("avx2,f16c"))) inline __m256 idxRedLoad8ToF32_(const void* ptr, sd::LongType offset) {
  if constexpr (StorageKind == 0) {
    return _mm256_loadu_ps(reinterpret_cast<const float*>(ptr) + offset);
  } else if constexpr (StorageKind == 1) {
    const __m128i raw = _mm_loadu_si128(
        reinterpret_cast<const __m128i*>(reinterpret_cast<const uint16_t*>(ptr) + offset));
    return _mm256_cvtph_ps(raw);
  } else {
    const __m128i raw = _mm_loadu_si128(
        reinterpret_cast<const __m128i*>(reinterpret_cast<const uint16_t*>(ptr) + offset));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
  }
}

template <int StorageKind>
static __attribute__((target("avx2,f16c"))) inline float idxRedLoad1ToF32_(const void* ptr, sd::LongType offset) {
  if constexpr (StorageKind == 0) {
    return reinterpret_cast<const float*>(ptr)[offset];
  } else if constexpr (StorageKind == 1) {
    const uint16_t bits = reinterpret_cast<const uint16_t*>(ptr)[offset];
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(bits))));
  } else {
    const uint32_t bits = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(ptr)[offset]) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
  }
}

struct IdxRedChunkRes_ {
  float val;
  sd::LongType idx;
  bool hasNan;
};

// Strictly ADR-0182 NaN-first IndexMax/IndexMin over contiguous [begin, end) (end <= INT32_MAX):
// 1. First (lowest-index) NaN wins.
// 2. Otherwise strict > (IsMax) or < (!IsMax), lowest index wins ties (-0 == +0).
// 3. All -inf (IsMax) or all +inf (!IsMax) resolves to begin.
template <int StorageKind, bool IsMax>
static __attribute__((target("avx2,f16c"))) IdxRedChunkRes_ idxRedRangeAvx2_(
    const void* ptr, sd::LongType begin, sd::LongType end) {
  const float seedF = IsMax ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
  const __m256 vSeed = _mm256_set1_ps(seedF);
  const __m256i vMaxI32 = _mm256_set1_epi32(std::numeric_limits<int32_t>::max());
  __m256 vBestVal0 = vSeed, vBestVal1 = vSeed, vBestVal2 = vSeed, vBestVal3 = vSeed;
  __m256i vBestIdx0 = vMaxI32, vBestIdx1 = vMaxI32, vBestIdx2 = vMaxI32, vBestIdx3 = vMaxI32;
  __m256 vAnyNan = _mm256_setzero_ps();

  const int32_t b32 = static_cast<int32_t>(begin);
  __m256i vCur0 = _mm256_setr_epi32(b32 + 0, b32 + 1, b32 + 2, b32 + 3, b32 + 4, b32 + 5, b32 + 6, b32 + 7);
  __m256i vCur1 = _mm256_add_epi32(vCur0, _mm256_set1_epi32(8));
  __m256i vCur2 = _mm256_add_epi32(vCur0, _mm256_set1_epi32(16));
  __m256i vCur3 = _mm256_add_epi32(vCur0, _mm256_set1_epi32(24));
  const __m256i vStep32 = _mm256_set1_epi32(32);
  const __m256i vStep8 = _mm256_set1_epi32(8);

  constexpr int kCmp = IsMax ? _CMP_GT_OQ : _CMP_LT_OQ;
  sd::LongType i = begin;
  const sd::LongType end32 = begin + ((end - begin) & ~static_cast<sd::LongType>(31));
  for (; i < end32; i += 32) {
    const __m256 x0 = idxRedLoad8ToF32_<StorageKind>(ptr, i);
    const __m256 x1 = idxRedLoad8ToF32_<StorageKind>(ptr, i + 8);
    const __m256 x2 = idxRedLoad8ToF32_<StorageKind>(ptr, i + 16);
    const __m256 x3 = idxRedLoad8ToF32_<StorageKind>(ptr, i + 24);
    const __m256 nan01 = _mm256_or_ps(_mm256_cmp_ps(x0, x0, _CMP_UNORD_Q), _mm256_cmp_ps(x1, x1, _CMP_UNORD_Q));
    const __m256 nan23 = _mm256_or_ps(_mm256_cmp_ps(x2, x2, _CMP_UNORD_Q), _mm256_cmp_ps(x3, x3, _CMP_UNORD_Q));
    vAnyNan = _mm256_or_ps(vAnyNan, _mm256_or_ps(nan01, nan23));
    const __m256 m0 = _mm256_cmp_ps(x0, vBestVal0, kCmp);
    const __m256 m1 = _mm256_cmp_ps(x1, vBestVal1, kCmp);
    const __m256 m2 = _mm256_cmp_ps(x2, vBestVal2, kCmp);
    const __m256 m3 = _mm256_cmp_ps(x3, vBestVal3, kCmp);
    vBestVal0 = _mm256_blendv_ps(vBestVal0, x0, m0);
    vBestVal1 = _mm256_blendv_ps(vBestVal1, x1, m1);
    vBestVal2 = _mm256_blendv_ps(vBestVal2, x2, m2);
    vBestVal3 = _mm256_blendv_ps(vBestVal3, x3, m3);
    vBestIdx0 = _mm256_blendv_epi8(vBestIdx0, vCur0, _mm256_castps_si256(m0));
    vBestIdx1 = _mm256_blendv_epi8(vBestIdx1, vCur1, _mm256_castps_si256(m1));
    vBestIdx2 = _mm256_blendv_epi8(vBestIdx2, vCur2, _mm256_castps_si256(m2));
    vBestIdx3 = _mm256_blendv_epi8(vBestIdx3, vCur3, _mm256_castps_si256(m3));
    vCur0 = _mm256_add_epi32(vCur0, vStep32);
    vCur1 = _mm256_add_epi32(vCur1, vStep32);
    vCur2 = _mm256_add_epi32(vCur2, vStep32);
    vCur3 = _mm256_add_epi32(vCur3, vStep32);
  }

  const sd::LongType end8 = begin + ((end - begin) & ~static_cast<sd::LongType>(7));
  for (; i < end8; i += 8) {
    const __m256 x0 = idxRedLoad8ToF32_<StorageKind>(ptr, i);
    vAnyNan = _mm256_or_ps(vAnyNan, _mm256_cmp_ps(x0, x0, _CMP_UNORD_Q));
    const __m256 m0 = _mm256_cmp_ps(x0, vBestVal0, kCmp);
    vBestVal0 = _mm256_blendv_ps(vBestVal0, x0, m0);
    vBestIdx0 = _mm256_blendv_epi8(vBestIdx0, vCur0, _mm256_castps_si256(m0));
    vCur0 = _mm256_add_epi32(vCur0, vStep8);
  }

  if (_mm256_movemask_ps(vAnyNan) != 0) {
    for (sd::LongType k = begin; k < end8; ++k) {
      const float v = idxRedLoad1ToF32_<StorageKind>(ptr, k);
      if (v != v) return {v, k, true};
    }
  }

  alignas(32) float bestVals[32];
  alignas(32) int32_t bestIdxs[32];
  _mm256_store_ps(bestVals + 0, vBestVal0);
  _mm256_store_ps(bestVals + 8, vBestVal1);
  _mm256_store_ps(bestVals + 16, vBestVal2);
  _mm256_store_ps(bestVals + 24, vBestVal3);
  _mm256_store_si256(reinterpret_cast<__m256i*>(bestIdxs + 0), vBestIdx0);
  _mm256_store_si256(reinterpret_cast<__m256i*>(bestIdxs + 8), vBestIdx1);
  _mm256_store_si256(reinterpret_cast<__m256i*>(bestIdxs + 16), vBestIdx2);
  _mm256_store_si256(reinterpret_cast<__m256i*>(bestIdxs + 24), vBestIdx3);

  float bestVal = seedF;
  sd::LongType bestIdx = begin;
  for (int lane = 0; lane < 32; ++lane) {
    if (bestIdxs[lane] == std::numeric_limits<int32_t>::max()) continue;
    const sd::LongType li = static_cast<sd::LongType>(bestIdxs[lane]);
    const float lv = bestVals[lane];
    const bool better = IsMax ? sd::math::sd_nanFirstMaxIndexReplaces(bestVal, bestIdx, lv, li)
                              : sd::math::sd_nanFirstMinIndexReplaces(bestVal, bestIdx, lv, li);
    if (better) {
      bestVal = lv;
      bestIdx = li;
    }
  }

  for (; i < end; ++i) {
    const float v = idxRedLoad1ToF32_<StorageKind>(ptr, i);
    if (v != v) return {v, i, true};
    const bool better = IsMax ? sd::math::sd_nanFirstMaxIndexReplaces(bestVal, bestIdx, v, i)
                              : sd::math::sd_nanFirstMinIndexReplaces(bestVal, bestIdx, v, i);
    if (better) {
      bestVal = v;
      bestIdx = i;
    }
  }
  return {bestVal, bestIdx, false};
}

static bool idxRedIsDenseContigC_(const sd::LongType* shapeInfo) {
  if (shapeInfo == nullptr || sd::ArrayOptions::arrayType(shapeInfo) != sd::ArrayType::DENSE) return false;
  const sd::LongType rank = shape::rank(shapeInfo);
  const sd::LongType* sh = shape::shapeOf(shapeInfo);
  const sd::LongType* st = shape::stride(shapeInfo);
  sd::LongType expected = 1;
  for (sd::LongType d = rank - 1; d >= 0; --d) {
    if (sh[d] == 1) continue;
    if (st[d] != expected) return false;
    expected *= sh[d];
  }
  return true;
}

template <int StorageKind, bool IsMax>
static sd::LongType idxRedFullRowFast_(const void* ptr, sd::LongType len) {
  if (len <= 32768) {
    return idxRedRangeAvx2_<StorageKind, IsMax>(ptr, 0, len).idx;
  }
  const sd::LongType physMax = std::min<sd::LongType>(
      16, std::max<sd::LongType>(1, static_cast<sd::LongType>(sd::Environment::getInstance().maxMasterThreads())));
  const bool useWide = len > 262144;
  const int nW = static_cast<int>(std::min<sd::LongType>(
      useWide ? std::min<sd::LongType>(physMax, sd::detail::cpuWideSpinPoolMaxThreads())
              : std::min<sd::LongType>(8, physMax),
      std::max<sd::LongType>(1, len / 8192)));
  if (nW >= 2) {
    IdxRedChunkRes_ partials[16];
    struct ChunkCtx {
      const void* ptr;
      sd::LongType len;
      int workers;
      IdxRedChunkRes_* partials;
    } ctx{ptr, len, nW, partials};
    auto spinFn = +[](int taskId, void* raw) {
      auto* c = static_cast<ChunkCtx*>(raw);
      const sd::LongType s0 = (static_cast<sd::LongType>(taskId) * c->len) / c->workers;
      const sd::LongType s1 = (static_cast<sd::LongType>(taskId + 1) * c->len) / c->workers;
      if (s0 < s1) {
        c->partials[taskId] = idxRedRangeAvx2_<StorageKind, IsMax>(c->ptr, s0, s1);
      } else {
        c->partials[taskId] = {0.0f, -1, false};
      }
    };
    const bool ran = useWide ? sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &ctx)
                             : sd::detail::tryRunCpuDecodeSpinTasks(nW, spinFn, &ctx);
    if (ran) {
      float bestVal = IsMax ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
      sd::LongType bestIdx = 0;
      for (int w = 0; w < nW; ++w) {
        if (partials[w].idx < 0) continue;
        if (partials[w].hasNan) return partials[w].idx;
        const bool better = IsMax ? sd::math::sd_nanFirstMaxIndexReplaces(bestVal, bestIdx, partials[w].val, partials[w].idx)
                                  : sd::math::sd_nanFirstMinIndexReplaces(bestVal, bestIdx, partials[w].val, partials[w].idx);
        if (better) {
          bestVal = partials[w].val;
          bestIdx = partials[w].idx;
        }
      }
      return bestIdx;
    }
  }
  return idxRedRangeAvx2_<StorageKind, IsMax>(ptr, 0, len).idx;
}

static bool idxRedTryFastScalar_(int opNum, sd::DataType xType, const void* hX, const sd::LongType* hXShapeInfo,
                                 sd::LongType& outIdx) {
  if ((opNum != sd::indexreduce::IndexMax && opNum != sd::indexreduce::IndexMin) || !idxRedHasAvx2F16c_()) return false;
  if (xType != sd::DataType::FLOAT32 && xType != sd::DataType::HALF && xType != sd::DataType::BFLOAT16) return false;
  if (!idxRedIsDenseContigC_(hXShapeInfo)) return false;
  const sd::LongType len = shape::length(hXShapeInfo);
  if (len <= 0 || len > static_cast<sd::LongType>(std::numeric_limits<int32_t>::max())) return false;
  const bool isMax = (opNum == sd::indexreduce::IndexMax);
  if (xType == sd::DataType::FLOAT32) {
    outIdx = isMax ? idxRedFullRowFast_<0, true>(hX, len) : idxRedFullRowFast_<0, false>(hX, len);
  } else if (xType == sd::DataType::HALF) {
    outIdx = isMax ? idxRedFullRowFast_<1, true>(hX, len) : idxRedFullRowFast_<1, false>(hX, len);
  } else {
    outIdx = isMax ? idxRedFullRowFast_<2, true>(hX, len) : idxRedFullRowFast_<2, false>(hX, len);
  }
  return true;
}

static void idxRedStoreZ_(void* hZ, sd::DataType zType, sd::LongType idx, sd::LongType val) {
  if (zType == sd::DataType::INT32) {
    reinterpret_cast<int32_t*>(hZ)[idx] = static_cast<int32_t>(val);
  } else {
    reinterpret_cast<sd::LongType*>(hZ)[idx] = val;
  }
}

static bool idxRedTryFastLastAxis_(int opNum, sd::DataType xType, sd::DataType zType, const void* hX,
                                   const sd::LongType* hXShapeInfo, void* hZ, const sd::LongType* hZShapeInfo,
                                   const sd::LongType* dimension, sd::LongType dimensionLength) {
  if ((opNum != sd::indexreduce::IndexMax && opNum != sd::indexreduce::IndexMin) || !idxRedHasAvx2F16c_()) return false;
  if (xType != sd::DataType::FLOAT32 && xType != sd::DataType::HALF && xType != sd::DataType::BFLOAT16) return false;
  if (zType != sd::DataType::INT32 && zType != sd::DataType::INT64) return false;
  if (dimension == nullptr || dimensionLength != 1) return false;
  const sd::LongType rank = shape::rank(hXShapeInfo);
  if (rank < 1) return false;
  const sd::LongType dim = dimension[0] < 0 ? dimension[0] + rank : dimension[0];
  if (dim != rank - 1) return false;
  if (!idxRedIsDenseContigC_(hXShapeInfo) || !idxRedIsDenseContigC_(hZShapeInfo)) return false;
  const sd::LongType cols = shape::shapeOf(hXShapeInfo)[rank - 1];
  const sd::LongType zLen = shape::length(hZShapeInfo);
  const sd::LongType totalLen = shape::length(hXShapeInfo);
  if (cols <= 0 || zLen <= 0 || zLen * cols != totalLen ||
      cols > static_cast<sd::LongType>(std::numeric_limits<int32_t>::max())) return false;

  const size_t elemBytes = (xType == sd::DataType::FLOAT32) ? 4 : 2;
  const size_t rowBytes = static_cast<size_t>(cols) * elemBytes;
  const bool isMax = (opNum == sd::indexreduce::IndexMax);
  const uint8_t* base = reinterpret_cast<const uint8_t*>(hX);

  auto runRows = [&](sd::LongType r0, sd::LongType r1) {
    for (sd::LongType r = r0; r < r1; ++r) {
      const void* rowPtr = base + static_cast<size_t>(r) * rowBytes;
      sd::LongType res;
      if (xType == sd::DataType::FLOAT32) {
        res = isMax ? idxRedRangeAvx2_<0, true>(rowPtr, 0, cols).idx
                    : idxRedRangeAvx2_<0, false>(rowPtr, 0, cols).idx;
      } else if (xType == sd::DataType::HALF) {
        res = isMax ? idxRedRangeAvx2_<1, true>(rowPtr, 0, cols).idx
                    : idxRedRangeAvx2_<1, false>(rowPtr, 0, cols).idx;
      } else {
        res = isMax ? idxRedRangeAvx2_<2, true>(rowPtr, 0, cols).idx
                    : idxRedRangeAvx2_<2, false>(rowPtr, 0, cols).idx;
      }
      idxRedStoreZ_(hZ, zType, r, res);
    }
  };

  if (zLen == 1) {
    sd::LongType res = 0;
    if (xType == sd::DataType::FLOAT32) {
      res = isMax ? idxRedFullRowFast_<0, true>(hX, cols) : idxRedFullRowFast_<0, false>(hX, cols);
    } else if (xType == sd::DataType::HALF) {
      res = isMax ? idxRedFullRowFast_<1, true>(hX, cols) : idxRedFullRowFast_<1, false>(hX, cols);
    } else {
      res = isMax ? idxRedFullRowFast_<2, true>(hX, cols) : idxRedFullRowFast_<2, false>(hX, cols);
    }
    idxRedStoreZ_(hZ, zType, 0, res);
    return true;
  }

  if (totalLen < 16384) {
    runRows(0, zLen);
    return true;
  }

  const sd::LongType physMax = std::min<sd::LongType>(
      16, std::max<sd::LongType>(1, static_cast<sd::LongType>(sd::Environment::getInstance().maxMasterThreads())));
  const bool useWide = totalLen > 262144;
  const int nW = static_cast<int>(std::min<sd::LongType>(
      zLen, useWide ? std::min<sd::LongType>(physMax, sd::detail::cpuWideSpinPoolMaxThreads())
                    : std::min<sd::LongType>(8, physMax)));
  if (nW >= 2) {
    struct RowCtx {
      decltype(runRows)* fn;
      sd::LongType rows;
      int workers;
    } ctx{&runRows, zLen, nW};
    auto spinFn = +[](int taskId, void* raw) {
      auto* c = static_cast<RowCtx*>(raw);
      const sd::LongType s0 = (static_cast<sd::LongType>(taskId) * c->rows) / c->workers;
      const sd::LongType s1 = (static_cast<sd::LongType>(taskId + 1) * c->rows) / c->workers;
      if (s0 < s1) (*c->fn)(s0, s1);
    };
    const bool ran = useWide ? sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &ctx)
                             : sd::detail::tryRunCpuDecodeSpinTasks(nW, spinFn, &ctx);
    if (ran) return true;
  }
  runRows(0, zLen);
  return true;
}
#endif

#if defined(HAS_FLOAT8) && defined(HAS_FLOAT32)
static void widenFp8ToFloat_(sd::DataType xType, const void *hX, const sd::LongType *hXShapeInfo,
                             std::vector<float> &out) {
  const sd::LongType len = shape::length(hXShapeInfo);
  out.resize(static_cast<size_t>(len));
  const int rank = shape::rank(hXShapeInfo);
  const sd::LongType *xShape = shape::shapeOf(hXShapeInfo);
  const sd::LongType *xStride = shape::stride(hXShapeInfo);
  sd::LongType coords[SD_MAX_RANK];
  const bool isE5M2 = (xType == sd::DataType::FLOAT8_E5M2);
  if (isE5M2) {
    const auto *src = reinterpret_cast<const sd::float8_e5m2 *>(hX);
    for (sd::LongType i = 0; i < len; ++i) {
      INDEX2COORDS(i, rank, xShape, coords);
      sd::LongType offset = 0;
      COORDS2INDEX(rank, xStride, coords, offset);
      out[static_cast<size_t>(i)] = static_cast<float>(src[offset]);
    }
  } else {
    const auto *src = reinterpret_cast<const sd::float8_e4m3 *>(hX);
    for (sd::LongType i = 0; i < len; ++i) {
      INDEX2COORDS(i, rank, xShape, coords);
      sd::LongType offset = 0;
      COORDS2INDEX(rank, xStride, coords, offset);
      out[static_cast<size_t>(i)] = static_cast<float>(src[offset]);
    }
  }
}

static void *widenFp8ExtraParams_(sd::DataType xType, const void *extraParams, float epFloat[3]) {
  if (extraParams == nullptr) return nullptr;
  if (xType == sd::DataType::FLOAT8_E5M2) {
    const auto *ep = reinterpret_cast<const sd::float8_e5m2 *>(extraParams);
    epFloat[0] = static_cast<float>(ep[0]);
    epFloat[1] = static_cast<float>(ep[1]);
    epFloat[2] = static_cast<float>(ep[2]);
  } else {
    const auto *ep = reinterpret_cast<const sd::float8_e4m3 *>(extraParams);
    epFloat[0] = static_cast<float>(ep[0]);
    epFloat[1] = static_cast<float>(ep[1]);
    epFloat[2] = static_cast<float>(ep[2]);
  }
  return epFloat;
}
#endif

}  // namespace

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execIndexReduceScalar(sd::LaunchContext *lc, int opNum, const void *hX,
                                                const sd::LongType *hXShapeInfo, const void *dX,
                                                const sd::LongType *dXShapeInfo, void *extraParams, void *hZ,
                                                const sd::LongType *hZShapeInfo, void *dZ,
                                                const sd::LongType *dZShapeInfo) {
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);
  auto hz = reinterpret_cast<sd::LongType *>(hZ);
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
  sd::LongType fastIdx = 0;
  if (idxRedTryFastScalar_(opNum, xType, hX, hXShapeInfo, fastIdx)) {
    hz[0] = fastIdx;
    return;
  }
#endif
#if defined(HAS_FLOAT8) && defined(HAS_FLOAT32)
  if (xType == sd::DataType::FLOAT8 || xType == sd::DataType::FLOAT8_E5M2) {
    std::vector<float> tmp;
    widenFp8ToFloat_(xType, hX, hXShapeInfo, tmp);
    const sd::LongType *tmpShape = sd::ConstantShapeHelper::getInstance().vectorShapeInfo(
        static_cast<sd::LongType>(tmp.size()), sd::DataType::FLOAT32);
    float epFloat[3] = {0.0f, 0.0f, 0.0f};
    void *epPtr = widenFp8ExtraParams_(xType, extraParams, epFloat);
#ifdef HAS_INT32
    if (zType == sd::DataType::INT32) {
      hz[0] = functions::indexreduce::IndexReduce<float, int32_t>::execScalar(opNum, tmp.data(), tmpShape, epPtr);
      return;
    }
#endif
#ifdef HAS_LONG
    if (zType == sd::DataType::INT64) {
      hz[0] = functions::indexreduce::IndexReduce<float, sd::LongType>::execScalar(opNum, tmp.data(), tmpShape, epPtr);
      return;
    }
#endif
  }
#endif
  BUILD_DOUBLE_SELECTOR(xType, zType, hz[0] = functions::indexreduce::IndexReduce,
                        ::execScalar(opNum, hX, hXShapeInfo, extraParams), SD_COMMON_TYPES, SD_INDEXING_TYPES);
}

////////////////////////////////////////////////////////////////////////
void NativeOpExecutioner::execIndexReduce(sd::LaunchContext *lc, int opNum, const void *hX,
                                          const sd::LongType *hXShapeInfo, const void *dX,
                                          const sd::LongType *dXShapeInfo, void *extraParams, void *hZ,
                                          const sd::LongType *hZShapeInfo, void *dZ, const sd::LongType *dZShapeInfo,
                                          sd::LongType *dimension, sd::LongType dimensionLength, const sd::LongType *tadShapeInfo,
                                          const sd::LongType *tadOffsets) {
  auto xType = sd::ArrayOptions::dataType(hXShapeInfo);
  auto zType = sd::ArrayOptions::dataType(hZShapeInfo);
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
  if (shape::isScalar(hZShapeInfo) && (zType == sd::DataType::INT32 || zType == sd::DataType::INT64)) {
    sd::LongType fastIdx = 0;
    if (idxRedTryFastScalar_(opNum, xType, hX, hXShapeInfo, fastIdx)) {
      idxRedStoreZ_(hZ, zType, 0, fastIdx);
      return;
    }
  } else if (idxRedTryFastLastAxis_(opNum, xType, zType, hX, hXShapeInfo, hZ, hZShapeInfo, dimension, dimensionLength)) {
    return;
  }
#endif
  auto hz = reinterpret_cast<sd::LongType *>(hZ);
#if defined(HAS_FLOAT8) && defined(HAS_FLOAT32)
  if (xType == sd::DataType::FLOAT8 || xType == sd::DataType::FLOAT8_E5M2) {
    std::vector<float> tmp;
    widenFp8ToFloat_(xType, hX, hXShapeInfo, tmp);
    const sd::LongType *tmpShape = sd::ConstantShapeHelper::getInstance().createShapeInfo(
        sd::DataType::FLOAT32, 'c', shape::rank(hXShapeInfo), shape::shapeOf(hXShapeInfo));
    float epFloat[3] = {0.0f, 0.0f, 0.0f};
    void *epPtr = widenFp8ExtraParams_(xType, extraParams, epFloat);
    auto tadPack = sd::ConstantTadHelper::getInstance().tadForDimensions(
        const_cast<sd::LongType *>(tmpShape), dimension, dimensionLength);
#ifdef HAS_INT32
    if (zType == sd::DataType::INT32) {
      functions::indexreduce::IndexReduce<float, int32_t>::exec(
          opNum, tmp.data(), tmpShape, epPtr, hz, hZShapeInfo, dimension, dimensionLength,
          tadPack->primaryShapeInfo(), tadPack->primaryOffsets());
      return;
    }
#endif
#ifdef HAS_LONG
    if (zType == sd::DataType::INT64) {
      functions::indexreduce::IndexReduce<float, sd::LongType>::exec(
          opNum, tmp.data(), tmpShape, epPtr, hz, hZShapeInfo, dimension, dimensionLength,
          tadPack->primaryShapeInfo(), tadPack->primaryOffsets());
      return;
    }
#endif
  }
#endif
  BUILD_DOUBLE_SELECTOR(xType, zType, functions::indexreduce::IndexReduce,
                        ::exec(opNum, hX, hXShapeInfo, extraParams, hz, hZShapeInfo, dimension, dimensionLength,
                               tadShapeInfo, tadOffsets),
                        SD_COMMON_TYPES, SD_INDEXING_TYPES);
}
