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
// @author AbdelRauf
//
#include <math/templatemath.h>
#include <ops/declarable/helpers/reductions.h>
#include <system/Environment.h>
#include <system/selective_rendering.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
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

namespace sd {
namespace ops {
namespace helpers {
//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
void argMax_(NDArray& input, NDArray& output, const std::vector<LongType>& dimensions);

template <typename X, typename Z>
void argMin_(NDArray& input, NDArray& output, const std::vector<LongType>& dimensions);

template <typename X, typename Z>
void argAbsMax_(NDArray& input, NDArray& output, const std::vector<LongType>& dimensions);

template <typename X, typename Z>
void argAbsMin_(NDArray& input, NDArray& output, const std::vector<LongType>& dimensions);

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
static bool argIdxHasAvx2F16c_() {
  static const bool supported = []() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && sd::cpuSupportsF16c();
  }();
  return supported;
}

template <int StorageKind>
static __attribute__((target("avx2,f16c"))) inline __m256 argIdxLoad8ToF32_(const void* ptr, LongType offset) {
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
static __attribute__((target("avx2,f16c"))) inline float argIdxLoad1ToF32_(const void* ptr, LongType offset) {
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

struct ArgIdxChunkRes_ {
  float val;
  LongType idx;
  bool hasNan;
};

template <int StorageKind, bool IsMax>
static __attribute__((target("avx2,f16c"))) ArgIdxChunkRes_ argIdxRangeAvx2_(
    const void* ptr, LongType begin, LongType end) {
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
  LongType i = begin;
  const LongType end32 = begin + ((end - begin) & ~static_cast<LongType>(31));
  for (; i < end32; i += 32) {
    const __m256 x0 = argIdxLoad8ToF32_<StorageKind>(ptr, i);
    const __m256 x1 = argIdxLoad8ToF32_<StorageKind>(ptr, i + 8);
    const __m256 x2 = argIdxLoad8ToF32_<StorageKind>(ptr, i + 16);
    const __m256 x3 = argIdxLoad8ToF32_<StorageKind>(ptr, i + 24);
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

  const LongType end8 = begin + ((end - begin) & ~static_cast<LongType>(7));
  for (; i < end8; i += 8) {
    const __m256 x0 = argIdxLoad8ToF32_<StorageKind>(ptr, i);
    vAnyNan = _mm256_or_ps(vAnyNan, _mm256_cmp_ps(x0, x0, _CMP_UNORD_Q));
    const __m256 m0 = _mm256_cmp_ps(x0, vBestVal0, kCmp);
    vBestVal0 = _mm256_blendv_ps(vBestVal0, x0, m0);
    vBestIdx0 = _mm256_blendv_epi8(vBestIdx0, vCur0, _mm256_castps_si256(m0));
    vCur0 = _mm256_add_epi32(vCur0, vStep8);
  }

  if (_mm256_movemask_ps(vAnyNan) != 0) {
    for (LongType k = begin; k < end8; ++k) {
      const float v = argIdxLoad1ToF32_<StorageKind>(ptr, k);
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
  LongType bestIdx = begin;
  for (int lane = 0; lane < 32; ++lane) {
    if (bestIdxs[lane] == std::numeric_limits<int32_t>::max()) continue;
    const LongType li = static_cast<LongType>(bestIdxs[lane]);
    const float lv = bestVals[lane];
    const bool better = IsMax ? sd::math::sd_nanFirstMaxIndexReplaces(bestVal, bestIdx, lv, li)
                              : sd::math::sd_nanFirstMinIndexReplaces(bestVal, bestIdx, lv, li);
    if (better) {
      bestVal = lv;
      bestIdx = li;
    }
  }

  for (; i < end; ++i) {
    const float v = argIdxLoad1ToF32_<StorageKind>(ptr, i);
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

template <int StorageKind, bool IsMax>
static LongType argIdxFullRowFast_(const void* ptr, LongType len) {
  if (len <= 32768) {
    return argIdxRangeAvx2_<StorageKind, IsMax>(ptr, 0, len).idx;
  }
  const LongType physMax = std::min<LongType>(
      16, std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));
  const bool useWide = len > 262144;
  const int nW = static_cast<int>(std::min<LongType>(
      useWide ? std::min<LongType>(physMax, sd::detail::cpuWideSpinPoolMaxThreads())
              : std::min<LongType>(8, physMax),
      std::max<LongType>(1, len / 8192)));
  if (nW >= 2) {
    ArgIdxChunkRes_ partials[16];
    struct ChunkCtx {
      const void* ptr;
      LongType len;
      int workers;
      ArgIdxChunkRes_* partials;
    } ctx{ptr, len, nW, partials};
    auto spinFn = +[](int taskId, void* raw) {
      auto* c = static_cast<ChunkCtx*>(raw);
      const LongType s0 = (static_cast<LongType>(taskId) * c->len) / c->workers;
      const LongType s1 = (static_cast<LongType>(taskId + 1) * c->len) / c->workers;
      if (s0 < s1) {
        c->partials[taskId] = argIdxRangeAvx2_<StorageKind, IsMax>(c->ptr, s0, s1);
      } else {
        c->partials[taskId] = {0.0f, -1, false};
      }
    };
    const bool ran = useWide ? sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &ctx)
                             : sd::detail::tryRunCpuDecodeSpinTasks(nW, spinFn, &ctx);
    if (ran) {
      float bestVal = IsMax ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
      LongType bestIdx = 0;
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
  return argIdxRangeAvx2_<StorageKind, IsMax>(ptr, 0, len).idx;
}

static bool argIdxIsDenseContigC_(const LongType* shapeInfo) {
  if (shapeInfo == nullptr || ArrayOptions::arrayType(shapeInfo) != ArrayType::DENSE) return false;
  const LongType rank = shape::rank(shapeInfo);
  const LongType* sh = shape::shapeOf(shapeInfo);
  const LongType* st = shape::stride(shapeInfo);
  LongType expected = 1;
  for (LongType d = rank - 1; d >= 0; --d) {
    if (sh[d] == 1) continue;
    if (st[d] != expected) return false;
    expected *= sh[d];
  }
  return true;
}

template <bool IsMax>
static bool argIdxTryFast_(NDArray& input, NDArray& output, const std::vector<LongType>& dimensions) {
  if (!argIdxHasAvx2F16c_()) return false;
  const DataType xType = input.dataType();
  const DataType zType = output.dataType();
  if (xType != DataType::FLOAT32 && xType != DataType::HALF && xType != DataType::BFLOAT16) return false;
  if (zType != DataType::INT32 && zType != DataType::INT64) return false;
  if (input.isEmpty() || output.isEmpty()) return false;
  if (!argIdxIsDenseContigC_(input.shapeInfo()) || !argIdxIsDenseContigC_(output.shapeInfo())) return false;

  const LongType totalLen = input.lengthOf();
  const LongType rank = input.rankOf();
  const bool isFull = output.isScalar() || dimensions.empty() ||
                      static_cast<LongType>(dimensions.size()) == rank ||
                      (dimensions.size() == 1 && dimensions[0] == DataTypeUtils::max<int>());
  const bool isLastAxis = !isFull && dimensions.size() == 1 && rank >= 1 &&
                          ((dimensions[0] < 0 ? dimensions[0] + rank : dimensions[0]) == rank - 1);
  if (!isFull && !isLastAxis) return false;

  const LongType cols = isFull ? totalLen : input.sizeAt(rank - 1);
  const LongType zLen = isFull ? 1 : output.lengthOf();
  if (cols <= 0 || zLen <= 0 || zLen * cols != totalLen ||
      cols > static_cast<LongType>(std::numeric_limits<int32_t>::max())) return false;

  const void* xPtr = input.buffer();
  void* zPtr = output.buffer();
  auto storeZ = [zPtr, zType](LongType idx, LongType val) {
    if (zType == DataType::INT32) {
      reinterpret_cast<int32_t*>(zPtr)[idx] = static_cast<int32_t>(val);
    } else {
      reinterpret_cast<LongType*>(zPtr)[idx] = val;
    }
  };

  if (zLen == 1) {
    LongType res = 0;
    if (xType == DataType::FLOAT32) {
      res = argIdxFullRowFast_<0, IsMax>(xPtr, cols);
    } else if (xType == DataType::HALF) {
      res = argIdxFullRowFast_<1, IsMax>(xPtr, cols);
    } else {
      res = argIdxFullRowFast_<2, IsMax>(xPtr, cols);
    }
    storeZ(0, res);
    output.tickWriteHost();
    return true;
  }

  const size_t elemBytes = (xType == DataType::FLOAT32) ? 4 : 2;
  const size_t rowBytes = static_cast<size_t>(cols) * elemBytes;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(xPtr);
  auto runRows = [&](LongType r0, LongType r1) {
    for (LongType r = r0; r < r1; ++r) {
      const void* rowPtr = base + static_cast<size_t>(r) * rowBytes;
      LongType res = 0;
      if (xType == DataType::FLOAT32) {
        res = argIdxRangeAvx2_<0, IsMax>(rowPtr, 0, cols).idx;
      } else if (xType == DataType::HALF) {
        res = argIdxRangeAvx2_<1, IsMax>(rowPtr, 0, cols).idx;
      } else {
        res = argIdxRangeAvx2_<2, IsMax>(rowPtr, 0, cols).idx;
      }
      storeZ(r, res);
    }
  };

  if (totalLen < 16384) {
    runRows(0, zLen);
    output.tickWriteHost();
    return true;
  }

  const LongType physMax = std::min<LongType>(
      16, std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));
  const bool useWide = totalLen > 262144;
  const int nW = static_cast<int>(std::min<LongType>(
      zLen, useWide ? std::min<LongType>(physMax, sd::detail::cpuWideSpinPoolMaxThreads())
                    : std::min<LongType>(8, physMax)));
  if (nW >= 2) {
    struct RowCtx {
      decltype(runRows)* fn;
      LongType rows;
      int workers;
    } ctx{&runRows, zLen, nW};
    auto spinFn = +[](int taskId, void* raw) {
      auto* c = static_cast<RowCtx*>(raw);
      const LongType s0 = (static_cast<LongType>(taskId) * c->rows) / c->workers;
      const LongType s1 = (static_cast<LongType>(taskId + 1) * c->rows) / c->workers;
      if (s0 < s1) (*c->fn)(s0, s1);
    };
    const bool ran = useWide ? sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &ctx)
                             : sd::detail::tryRunCpuDecodeSpinTasks(nW, spinFn, &ctx);
    if (ran) {
      output.tickWriteHost();
      return true;
    }
  }
  runRows(0, zLen);
  output.tickWriteHost();
  return true;
}
#endif

//////////////////////////////////////////////////////////////////////////
// The output types the folds hold a position in directly: argIndex_'s Z, which is also its index and loop type
// (SD_INDEXING_TYPES).
static bool foldsPositionInOutput(DataType type) { return type == DataType::INT32 || type == DataType::INT64; }

// Any other output type -- BOOL, a narrower or unsigned integer, a float -- is one the shape function writes
// (argmax.cpp DECLARE_SHAPE_FN: D_ARG(0)), so the op executes it: the position is folded as INT64 and stored the way
// NDArray::assign converts a value, static_cast<Z>(position). BOOL is position != 0; a narrower integer keeps the
// position's low bits. The KernelSpec index reduction stores the same value through the lane's NARROW
// (KernelTemplates.h reduceFinalizeIsPredicate).
template <typename Fold>
static void argIndexInto(NDArray& input, NDArray& output, const std::vector<LongType>& dimensions, Fold fold) {
  if (foldsPositionInOutput(output.dataType())) {
    fold(input, output, dimensions);
    return;
  }
  NDArray positions(output.shapeInfo(), DataType::INT64, false, output.getContext());
  fold(input, positions, dimensions);
  output.assign(&positions);
}

void argMax(NDArray& input, NDArray& output, const std::vector<LongType>& dimensions) {
  argIndexInto(input, output, dimensions, [](NDArray& in, NDArray& out, const std::vector<LongType>& dims) {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    if (argIdxTryFast_<true>(in, out, dims)) return;
#endif
    BUILD_DOUBLE_SELECTOR(in.dataType(), out.dataType(), argMax_, (in, out, dims), SD_COMMON_TYPES,
                          SD_INDEXING_TYPES);
  });
}

void argMin(NDArray& input, NDArray& output, const std::vector<LongType>& dimensions) {
  argIndexInto(input, output, dimensions, [](NDArray& in, NDArray& out, const std::vector<LongType>& dims) {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    if (argIdxTryFast_<false>(in, out, dims)) return;
#endif
    BUILD_DOUBLE_SELECTOR(in.dataType(), out.dataType(), argMin_, (in, out, dims), SD_COMMON_TYPES,
                          SD_INDEXING_TYPES);
  });
}

void argAbsMax(NDArray& input, NDArray& output, const std::vector<LongType>& dimensions) {
  argIndexInto(input, output, dimensions, [](NDArray& in, NDArray& out, const std::vector<LongType>& dims) {
    BUILD_DOUBLE_SELECTOR(in.dataType(), out.dataType(), argAbsMax_, (in, out, dims), SD_COMMON_TYPES,
                          SD_INDEXING_TYPES);
  });
}

void argAbsMin(NDArray& input, NDArray& output, const std::vector<LongType>& dimensions) {
  argIndexInto(input, output, dimensions, [](NDArray& in, NDArray& out, const std::vector<LongType>& dims) {
    BUILD_DOUBLE_SELECTOR(in.dataType(), out.dataType(), argAbsMin_, (in, out, dims), SD_COMMON_TYPES,
                          SD_INDEXING_TYPES);
  });
}
}  // namespace helpers
}  // namespace ops
}  // namespace sd
