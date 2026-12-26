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

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_layer_norm) || NOT_EXCLUDED(OP_fused_layer_norm)
#include <algorithm>
#include <cstdint>
#include <thread>
#include <vector>
#include <array/DataTypeUtils.h>
#include <array/NDArray.h>
#include <execution/Threads.h>
#include <graph/kernelspec/LayerNormTemplates.h>
#include <graph/kernelspec/ReduceBlock.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <ops/op_types.h>
#include <ops/declarable/helpers/cpu/RowBlockFold.h>
#include <ops/declarable/helpers/layer_norm.h>
#include <system/Environment.h>
#include <type_traits>
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#include <helpers/cpu/x86_cpu_features.h>
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace sd {
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

// Rows are logical C-order leading coordinates, not row * strideAt(-2).
// Buffer pointers already include the view base offset.
static LongType layerNormRowOffset(LongType row, const LongType* info) {
  const int leadingRank = shape::rank(info) - 1;
  LongType coords[SD_MAX_RANK];
  LongType offset;
  INDEX2COORDS(row, leadingRank, shape::shapeOf(info), coords);
  COORDS2INDEX(leadingRank, shape::stride(info), coords, offset);
  return offset;
}

// The native CPU helper and CUDA kernels instantiate LayerNormTemplates.h's
// templates through a ScalarLayerNormLane of the kernel's own accumulator
// (AccT); StorageT is the type a STORED step rounds to (comment on the
// struct in LayerNormTemplates.h). This takes the default MultiplyAdd
// (LayerNormProductSum, a * b + c as two roundings): LayerNormTemplates.h
// documents that a*b+c is two roundings for "the scalar lanes' multiplyAdd
// unless the kernel pins one rounding (CUDA passes fma)", and ADR-0141's
// "unmarked multiply-add is not a contraction licence on a CPU host lane"
// entry is the same rule from the other side: the native CPU
// build has no FMA ISA flags, so it rounds every float MUL and ADD on its
// own, and every CPU-targeted compiled lane (CPU-MLIR, MLX, ...) must match
// that, not CUDA's deliberate single-rounding fma().
template <typename AccT, typename StorageT = AccT>
using LayerNormLane = kernelspec::ScalarLayerNormLane<AccT, StorageT>;

// The row's fold order is stated once (ReduceBlock.h / ADR-0141): native CUDA
// (helpers/cuda/layer_norm.cu, device::blockReduceSum) and every compiled
// lane resolve layerNormRowBlock() into the same (lanes, group) tree, so
// native CPU folds a row's mean and variance sums the identical way instead
// of a plain sequential accumulator. rowBlockFold/rowBlockFoldPair are the
// shared primitive (RowBlockFold.h), not a local copy -- rms_norm.cpp, and
// now the softmax/log_softmax family, fold through the identical shared
// tree.

template <typename P>
static void layerNormWidenParam_(NDArray* param, std::vector<double>* values) {
  const P* p = param->bufferAsT<P>();
  const LongType stride = param->strideAt(0);
  for (LongType i = 0; i < param->lengthOf(); ++i) (*values)[i] = static_cast<double>(p[i * stride]);
}

static std::vector<double> layerNormWidenParam(NDArray* param) {
  std::vector<double> values(param->lengthOf());
  BUILD_SINGLE_SELECTOR(param->dataType(), layerNormWidenParam_, (param, &values), SD_FLOAT_TYPES);
  return values;
}

static void checkLayerNormParam(NDArray* param, LongType rowLen, const char* message) {
  if (param == nullptr) return;
  if (!param->isR() || param->rankOf() != 1 || param->lengthOf() != rowLen) THROW_EXCEPTION(message);
}

template <typename P>
static void layerNormWidenParamF32_(NDArray* param, float* dst) {
  const P* p = param->bufferAsT<P>();
  const LongType stride = param->strideAt(0);
  const LongType len = param->lengthOf();
  for (LongType i = 0; i < len; ++i) dst[i] = static_cast<float>(p[i * stride]);
}

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
static SD_INLINE float layerNormAddF32_(float a, float b) { return a + b; }

static __attribute__((target("avx2,f16c"))) SD_INLINE float layerNormTreeMerge4RegsAvx2_(
    __m256 p0, __m256 p1, __m256 p2, __m256 p3) {
  const __m256 a0 = _mm256_add_ps(p0, p2);
  const __m256 a1 = _mm256_add_ps(p1, p3);
  const __m256 b = _mm256_add_ps(a0, a1);
  const __m128 c = _mm_add_ps(_mm256_castps256_ps128(b), _mm256_extractf128_ps(b, 1));
  const __m128 d = _mm_add_ps(c, _mm_movehl_ps(c, c));
  return _mm_cvtss_f32(_mm_add_ss(d, _mm_shuffle_ps(d, d, 1)));
}

// 0-ULP bit-exact AVX2 tree merge for a single 32-lane group: exact binary pairing
// p[0..15]+p[16..31] -> p[0..7]+p[8..15] -> p[0..3]+p[4..7] -> p[0..1]+p[2..3] -> p[0]+p[1].
static __attribute__((target("avx2,f16c"))) SD_INLINE float layerNormTreeMerge32Avx2_(const float* p) {
  return layerNormTreeMerge4RegsAvx2_(_mm256_load_ps(p + 0), _mm256_load_ps(p + 8),
                                      _mm256_load_ps(p + 16), _mm256_load_ps(p + 24));
}

static __attribute__((target("avx2,f16c"))) SD_INLINE float layerNormFinishPartialsAvx2_(
    float* partials, int lanes, int group) {
  const int groups = lanes / group;
  if (group == 32) {
    alignas(32) float groupTotals[32];
    const __m256 zero = _mm256_setzero_ps();
    for (int g = 0; g < 32; g += 8) _mm256_store_ps(groupTotals + g, zero);
    for (int g = 0; g < groups; ++g) groupTotals[g] = layerNormTreeMerge32Avx2_(partials + g * 32);
    return layerNormTreeMerge32Avx2_(groupTotals);
  }
  for (int g = 0; g < groups; ++g) rowBlockTreeMerge(partials + g * group, group / 2, layerNormAddF32_);
  float groupTotals[kRowBlockFoldMaxLanes];
  for (int g = 0; g < group; ++g) groupTotals[g] = 0.0f;
  for (int g = 0; g < groups; ++g) groupTotals[g] = partials[g * group];
  rowBlockTreeMerge(groupTotals, group / 2, layerNormAddF32_);
  return groupTotals[0];
}

// 0-ULP bit-exact AVX2 rowBlockFold sum for F32 rows: starts from +0.0f so 0.0f + (-0.0f) == +0.0f
// matches rowBlockFold identically, then folds lanes in strictly ascending k order.
static __attribute__((target("avx2,f16c"))) float layerNormRowBlockSumAvx2_(
    const float* xF32, LongType rowLen, int lanes, int group) {
  const __m256 zero = _mm256_setzero_ps();
  // Register-only 32-lane group fold: eliminates the stack partials[1024] memset, stores, and reloads
  // (e.g. Piper rowLen=192 -> 6 groups, Kokoro rowLen=768 -> 24 groups) while preserving 0-ULP bit-exact order.
  if (group == 32 && (lanes & 31) == 0 && lanes <= kRowBlockFoldMaxLanes) {
    alignas(32) float groupTotals[32];
    _mm256_store_ps(groupTotals + 0, zero);
    _mm256_store_ps(groupTotals + 8, zero);
    _mm256_store_ps(groupTotals + 16, zero);
    _mm256_store_ps(groupTotals + 24, zero);
    if (rowLen <= lanes) {
      const int fullGroups = static_cast<int>(rowLen / 32);
      for (int g = 0; g < fullGroups; ++g) {
        const float* xp = xF32 + g * 32;
        const __m256 p0 = _mm256_add_ps(zero, _mm256_loadu_ps(xp + 0));
        const __m256 p1 = _mm256_add_ps(zero, _mm256_loadu_ps(xp + 8));
        const __m256 p2 = _mm256_add_ps(zero, _mm256_loadu_ps(xp + 16));
        const __m256 p3 = _mm256_add_ps(zero, _mm256_loadu_ps(xp + 24));
        groupTotals[g] = layerNormTreeMerge4RegsAvx2_(p0, p1, p2, p3);
      }
      const int rem = static_cast<int>(rowLen - static_cast<LongType>(fullGroups) * 32);
      if (rem > 0) {
        alignas(32) float tail[32];
        _mm256_store_ps(tail + 0, zero);
        _mm256_store_ps(tail + 8, zero);
        _mm256_store_ps(tail + 16, zero);
        _mm256_store_ps(tail + 24, zero);
        const float* xp = xF32 + static_cast<LongType>(fullGroups) * 32;
        int j = 0;
        for (; j + 8 <= rem; j += 8) _mm256_store_ps(tail + j, _mm256_add_ps(zero, _mm256_loadu_ps(xp + j)));
        for (; j < rem; ++j) tail[j] = 0.0f + xp[j];
        groupTotals[fullGroups] = layerNormTreeMerge32Avx2_(tail);
      }
      return layerNormTreeMerge32Avx2_(groupTotals);
    }
    const int groups = lanes / 32;
    for (int g = 0; g < groups; ++g) {
      __m256 p0 = zero, p1 = zero, p2 = zero, p3 = zero;
      LongType base = static_cast<LongType>(g) * 32;
      for (; base + 32 <= rowLen; base += lanes) {
        const float* xp = xF32 + base;
        p0 = _mm256_add_ps(p0, _mm256_loadu_ps(xp + 0));
        p1 = _mm256_add_ps(p1, _mm256_loadu_ps(xp + 8));
        p2 = _mm256_add_ps(p2, _mm256_loadu_ps(xp + 16));
        p3 = _mm256_add_ps(p3, _mm256_loadu_ps(xp + 24));
      }
      if (base < rowLen) {
        alignas(32) float tail[32];
        _mm256_store_ps(tail + 0, p0);
        _mm256_store_ps(tail + 8, p1);
        _mm256_store_ps(tail + 16, p2);
        _mm256_store_ps(tail + 24, p3);
        const int rem = static_cast<int>(rowLen - base);
        const float* xp = xF32 + base;
        int j = 0;
        for (; j + 8 <= rem; j += 8) {
          _mm256_store_ps(tail + j, _mm256_add_ps(_mm256_load_ps(tail + j), _mm256_loadu_ps(xp + j)));
        }
        for (; j < rem; ++j) tail[j] = tail[j] + xp[j];
        groupTotals[g] = layerNormTreeMerge32Avx2_(tail);
      } else {
        groupTotals[g] = layerNormTreeMerge4RegsAvx2_(p0, p1, p2, p3);
      }
    }
    return layerNormTreeMerge32Avx2_(groupTotals);
  }
  alignas(32) float partials[kRowBlockFoldMaxLanes];
  for (int l = 0; l < lanes; l += 8) _mm256_store_ps(partials + l, zero);
  LongType base = 0;
  for (; base + lanes <= rowLen; base += lanes) {
    const float* rowChunk = xF32 + base;
    for (int l = 0; l < lanes; l += 8) {
      const __m256 v = _mm256_loadu_ps(rowChunk + l);
      const __m256 p = _mm256_load_ps(partials + l);
      _mm256_store_ps(partials + l, _mm256_add_ps(p, v));
    }
  }
  const int rem = static_cast<int>(rowLen - base);
  if (rem > 0) {
    const float* rowChunk = xF32 + base;
    int l = 0;
    for (; l + 8 <= rem; l += 8) {
      const __m256 v = _mm256_loadu_ps(rowChunk + l);
      const __m256 p = _mm256_load_ps(partials + l);
      _mm256_store_ps(partials + l, _mm256_add_ps(p, v));
    }
    for (; l < rem; ++l) {
      partials[l] = partials[l] + rowChunk[l];
    }
  }
  return layerNormFinishPartialsAvx2_(partials, lanes, group);
}

// 0-ULP bit-exact AVX2 rowBlockFold variance sum: target("avx2,f16c") without "fma" so
// (x - mean)^2 and partials[l] + sq round separately, matching ScalarLayerNormLane's LayerNormProductSum.
static __attribute__((target("avx2,f16c"))) float layerNormRowBlockVarSumAvx2_(
    const float* xF32, LongType rowLen, float mean, int lanes, int group) {
  const __m256 vMean = _mm256_set1_ps(mean);
  const __m256 zero = _mm256_setzero_ps();
  if (group == 32 && (lanes & 31) == 0 && lanes <= kRowBlockFoldMaxLanes) {
    alignas(32) float groupTotals[32];
    _mm256_store_ps(groupTotals + 0, zero);
    _mm256_store_ps(groupTotals + 8, zero);
    _mm256_store_ps(groupTotals + 16, zero);
    _mm256_store_ps(groupTotals + 24, zero);
    if (rowLen <= lanes) {
      const int fullGroups = static_cast<int>(rowLen / 32);
      for (int g = 0; g < fullGroups; ++g) {
        const float* xp = xF32 + g * 32;
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(xp + 0), vMean);
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(xp + 8), vMean);
        const __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(xp + 16), vMean);
        const __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(xp + 24), vMean);
        groupTotals[g] = layerNormTreeMerge4RegsAvx2_(_mm256_mul_ps(d0, d0), _mm256_mul_ps(d1, d1),
                                                      _mm256_mul_ps(d2, d2), _mm256_mul_ps(d3, d3));
      }
      const int rem = static_cast<int>(rowLen - static_cast<LongType>(fullGroups) * 32);
      if (rem > 0) {
        alignas(32) float tail[32];
        _mm256_store_ps(tail + 0, zero);
        _mm256_store_ps(tail + 8, zero);
        _mm256_store_ps(tail + 16, zero);
        _mm256_store_ps(tail + 24, zero);
        const float* xp = xF32 + static_cast<LongType>(fullGroups) * 32;
        int j = 0;
        for (; j + 8 <= rem; j += 8) {
          const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(xp + j), vMean);
          _mm256_store_ps(tail + j, _mm256_mul_ps(d, d));
        }
        for (; j < rem; ++j) {
          const float dev = xp[j] - mean;
          tail[j] = dev * dev;
        }
        groupTotals[fullGroups] = layerNormTreeMerge32Avx2_(tail);
      }
      return layerNormTreeMerge32Avx2_(groupTotals);
    }
    const int groups = lanes / 32;
    for (int g = 0; g < groups; ++g) {
      const float* xp0 = xF32 + static_cast<LongType>(g) * 32;
      const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(xp0 + 0), vMean);
      const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(xp0 + 8), vMean);
      const __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(xp0 + 16), vMean);
      const __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(xp0 + 24), vMean);
      __m256 p0 = _mm256_mul_ps(d0, d0);
      __m256 p1 = _mm256_mul_ps(d1, d1);
      __m256 p2 = _mm256_mul_ps(d2, d2);
      __m256 p3 = _mm256_mul_ps(d3, d3);
      LongType base = static_cast<LongType>(g) * 32 + lanes;
      for (; base + 32 <= rowLen; base += lanes) {
        const float* xp = xF32 + base;
        const __m256 e0 = _mm256_sub_ps(_mm256_loadu_ps(xp + 0), vMean);
        const __m256 e1 = _mm256_sub_ps(_mm256_loadu_ps(xp + 8), vMean);
        const __m256 e2 = _mm256_sub_ps(_mm256_loadu_ps(xp + 16), vMean);
        const __m256 e3 = _mm256_sub_ps(_mm256_loadu_ps(xp + 24), vMean);
        p0 = _mm256_add_ps(p0, _mm256_mul_ps(e0, e0));
        p1 = _mm256_add_ps(p1, _mm256_mul_ps(e1, e1));
        p2 = _mm256_add_ps(p2, _mm256_mul_ps(e2, e2));
        p3 = _mm256_add_ps(p3, _mm256_mul_ps(e3, e3));
      }
      if (base < rowLen) {
        alignas(32) float tail[32];
        _mm256_store_ps(tail + 0, p0);
        _mm256_store_ps(tail + 8, p1);
        _mm256_store_ps(tail + 16, p2);
        _mm256_store_ps(tail + 24, p3);
        const int rem = static_cast<int>(rowLen - base);
        const float* xp = xF32 + base;
        int j = 0;
        for (; j + 8 <= rem; j += 8) {
          const __m256 dev = _mm256_sub_ps(_mm256_loadu_ps(xp + j), vMean);
          _mm256_store_ps(tail + j, _mm256_add_ps(_mm256_load_ps(tail + j), _mm256_mul_ps(dev, dev)));
        }
        for (; j < rem; ++j) {
          const float dev = xp[j] - mean;
          tail[j] = tail[j] + (dev * dev);
        }
        groupTotals[g] = layerNormTreeMerge32Avx2_(tail);
      } else {
        groupTotals[g] = layerNormTreeMerge4RegsAvx2_(p0, p1, p2, p3);
      }
    }
    return layerNormTreeMerge32Avx2_(groupTotals);
  }
  alignas(32) float partials[kRowBlockFoldMaxLanes];
  LongType base = 0;
  if (rowLen >= lanes) {
    for (int l = 0; l < lanes; l += 8) {
      const __m256 dev = _mm256_sub_ps(_mm256_loadu_ps(xF32 + l), vMean);
      _mm256_store_ps(partials + l, _mm256_mul_ps(dev, dev));
    }
    base = lanes;
  } else {
    for (int l = 0; l < lanes; l += 8) _mm256_store_ps(partials + l, zero);
  }
  for (; base + lanes <= rowLen; base += lanes) {
    const float* rowChunk = xF32 + base;
    for (int l = 0; l < lanes; l += 8) {
      const __m256 dev = _mm256_sub_ps(_mm256_loadu_ps(rowChunk + l), vMean);
      const __m256 sq = _mm256_mul_ps(dev, dev);
      const __m256 p = _mm256_load_ps(partials + l);
      _mm256_store_ps(partials + l, _mm256_add_ps(p, sq));
    }
  }
  const int rem = static_cast<int>(rowLen - base);
  if (rem > 0) {
    const float* rowChunk = xF32 + base;
    int l = 0;
    for (; l + 8 <= rem; l += 8) {
      const __m256 dev = _mm256_sub_ps(_mm256_loadu_ps(rowChunk + l), vMean);
      const __m256 sq = _mm256_mul_ps(dev, dev);
      const __m256 p = _mm256_load_ps(partials + l);
      _mm256_store_ps(partials + l, _mm256_add_ps(p, sq));
    }
    for (; l < rem; ++l) {
      const float dev = rowChunk[l] - mean;
      partials[l] = partials[l] + (dev * dev);
    }
  }
  return layerNormFinishPartialsAvx2_(partials, lanes, group);
}

template <typename T>
static __attribute__((target("avx2,f16c"))) void layerNormConvertToF32Avx2_(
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

template <typename Z>
static __attribute__((target("avx2,f16c"))) void layerNormFusedStoreAvx2_(
    const float* xF32, const float* gF32, const float* bF32, Z* z, LongType rowLen, float mean, float invStd) {
  const __m256 vMean = _mm256_set1_ps(mean);
  const __m256 vInvStd = _mm256_set1_ps(invStd);
  LongType i = 0;
  if constexpr (std::is_same<Z, float>::value) {
    if (gF32 != nullptr && bF32 != nullptr) {
      for (; i + 32 <= rowLen; i += 32) {
        __m256 o0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xF32 + i + 0), vMean), vInvStd);
        __m256 o1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xF32 + i + 8), vMean), vInvStd);
        __m256 o2 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xF32 + i + 16), vMean), vInvStd);
        __m256 o3 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xF32 + i + 24), vMean), vInvStd);
        asm("" : "+x"(o0), "+x"(o1), "+x"(o2), "+x"(o3));
        o0 = _mm256_mul_ps(o0, _mm256_loadu_ps(gF32 + i + 0));
        o1 = _mm256_mul_ps(o1, _mm256_loadu_ps(gF32 + i + 8));
        o2 = _mm256_mul_ps(o2, _mm256_loadu_ps(gF32 + i + 16));
        o3 = _mm256_mul_ps(o3, _mm256_loadu_ps(gF32 + i + 24));
        asm("" : "+x"(o0), "+x"(o1), "+x"(o2), "+x"(o3));
        o0 = _mm256_add_ps(o0, _mm256_loadu_ps(bF32 + i + 0));
        o1 = _mm256_add_ps(o1, _mm256_loadu_ps(bF32 + i + 8));
        o2 = _mm256_add_ps(o2, _mm256_loadu_ps(bF32 + i + 16));
        o3 = _mm256_add_ps(o3, _mm256_loadu_ps(bF32 + i + 24));
        asm("" : "+x"(o0), "+x"(o1), "+x"(o2), "+x"(o3));
        _mm256_storeu_ps(z + i + 0, o0);
        _mm256_storeu_ps(z + i + 8, o1);
        _mm256_storeu_ps(z + i + 16, o2);
        _mm256_storeu_ps(z + i + 24, o3);
      }
    }
  }
  for (; i + 8 <= rowLen; i += 8) {
    __m256 dev = _mm256_sub_ps(_mm256_loadu_ps(xF32 + i), vMean);
    __m256 out = _mm256_mul_ps(dev, vInvStd);
    asm("" : "+x"(out));
    if (gF32 != nullptr) {
      out = _mm256_mul_ps(out, _mm256_loadu_ps(gF32 + i));
      asm("" : "+x"(out));
    }
    if (bF32 != nullptr) {
      out = _mm256_add_ps(out, _mm256_loadu_ps(bF32 + i));
      asm("" : "+x"(out));
    }
    if constexpr (std::is_same<Z, float>::value) {
      _mm256_storeu_ps(z + i, out);
    } else if constexpr (std::is_same<Z, float16>::value) {
      _mm_storeu_si128(reinterpret_cast<__m128i*>(z + i),
                       _mm256_cvtps_ph(out, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    } else {
      alignas(32) float outTmp[8];
      _mm256_store_ps(outTmp, out);
      for (int j = 0; j < 8; ++j) z[i + j] = static_cast<Z>(outTmp[j]);
    }
  }
  for (; i < rowLen; ++i) {
    float val = (xF32[i] - mean) * invStd;
    asm("" : "+x"(val));
    if (gF32 != nullptr) {
      val = val * gF32[i];
      asm("" : "+x"(val));
    }
    if (bF32 != nullptr) {
      val = val + bF32[i];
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

static __attribute__((target("avx2,f16c"))) void layerNormStoredF32Avx2_(
    const float* xF32, const float* gF32, const float* bF32, float* z, LongType rowLen, float mean, float stdev) {
  const __m256 vMean = _mm256_set1_ps(mean);
  const __m256 vStdev = _mm256_set1_ps(stdev);
  LongType i = 0;
  for (; i + 8 <= rowLen; i += 8) {
    __m256 dev = _mm256_sub_ps(_mm256_loadu_ps(xF32 + i), vMean);
    __m256 quot = _mm256_div_ps(dev, vStdev);
    asm("" : "+x"(quot));
    __m256 out = _mm256_mul_ps(quot, _mm256_loadu_ps(gF32 + i));
    asm("" : "+x"(out));
    if (bF32 != nullptr) {
      out = _mm256_add_ps(out, _mm256_loadu_ps(bF32 + i));
      asm("" : "+x"(out));
    }
    _mm256_storeu_ps(z + i, out);
  }
  for (; i < rowLen; ++i) {
    float val = (xF32[i] - mean) / stdev;
    asm("" : "+x"(val));
    val = val * gF32[i];
    asm("" : "+x"(val));
    if (bF32 != nullptr) {
      val = val + bF32[i];
      asm("" : "+x"(val));
    }
    z[i] = val;
  }
}
#elif defined(__aarch64__)
static SD_INLINE float layerNormAddF32Neon_(float a, float b) { return a + b; }

static SD_INLINE float layerNormTreeMerge8RegsNeon_(
    float32x4_t p0, float32x4_t p1, float32x4_t p2, float32x4_t p3,
    float32x4_t p4, float32x4_t p5, float32x4_t p6, float32x4_t p7) {
  const float32x4_t a0 = vaddq_f32(p0, p4);
  const float32x4_t a1 = vaddq_f32(p1, p5);
  const float32x4_t a2 = vaddq_f32(p2, p6);
  const float32x4_t a3 = vaddq_f32(p3, p7);
  const float32x4_t b0 = vaddq_f32(a0, a2);
  const float32x4_t b1 = vaddq_f32(a1, a3);
  const float32x4_t c = vaddq_f32(b0, b1);
  const float32x2_t d = vadd_f32(vget_low_f32(c), vget_high_f32(c));
  return vget_lane_f32(d, 0) + vget_lane_f32(d, 1);
}

// 0-ULP bit-exact ARM64 NEON tree merge for a 32-lane group (no FMA contraction):
// exact binary pairing p[0..15]+p[16..31] -> p[0..7]+p[8..15] -> p[0..3]+p[4..7] -> p[0..1]+p[2..3] -> p[0]+p[1].
static SD_INLINE float layerNormTreeMerge32Neon_(const float* p) {
  return layerNormTreeMerge8RegsNeon_(vld1q_f32(p + 0), vld1q_f32(p + 4), vld1q_f32(p + 8), vld1q_f32(p + 12),
                                      vld1q_f32(p + 16), vld1q_f32(p + 20), vld1q_f32(p + 24), vld1q_f32(p + 28));
}

static SD_INLINE float layerNormFinishPartialsNeon_(float* partials, int lanes, int group) {
  const int groups = lanes / group;
  if (group == 32) {
    alignas(16) float groupTotals[32];
    const float32x4_t zero = vdupq_n_f32(0.0f);
    for (int g = 0; g < 32; g += 4) vst1q_f32(groupTotals + g, zero);
    for (int g = 0; g < groups; ++g) groupTotals[g] = layerNormTreeMerge32Neon_(partials + g * 32);
    return layerNormTreeMerge32Neon_(groupTotals);
  }
  for (int g = 0; g < groups; ++g) rowBlockTreeMerge(partials + g * group, group / 2, layerNormAddF32Neon_);
  float groupTotals[kRowBlockFoldMaxLanes];
  for (int g = 0; g < group; ++g) groupTotals[g] = 0.0f;
  for (int g = 0; g < groups; ++g) groupTotals[g] = partials[g * group];
  rowBlockTreeMerge(groupTotals, group / 2, layerNormAddF32Neon_);
  return groupTotals[0];
}

static float layerNormRowBlockSumNeon_(const float* xF32, LongType rowLen, int lanes, int group) {
  const float32x4_t zero = vdupq_n_f32(0.0f);
  if (group == 32 && (lanes & 31) == 0 && lanes <= kRowBlockFoldMaxLanes) {
    alignas(16) float groupTotals[32];
    for (int g = 0; g < 32; g += 4) vst1q_f32(groupTotals + g, zero);
    if (rowLen <= lanes) {
      const int fullGroups = static_cast<int>(rowLen / 32);
      for (int g = 0; g < fullGroups; ++g) {
        const float* xp = xF32 + g * 32;
        groupTotals[g] = layerNormTreeMerge8RegsNeon_(
            vaddq_f32(zero, vld1q_f32(xp + 0)), vaddq_f32(zero, vld1q_f32(xp + 4)),
            vaddq_f32(zero, vld1q_f32(xp + 8)), vaddq_f32(zero, vld1q_f32(xp + 12)),
            vaddq_f32(zero, vld1q_f32(xp + 16)), vaddq_f32(zero, vld1q_f32(xp + 20)),
            vaddq_f32(zero, vld1q_f32(xp + 24)), vaddq_f32(zero, vld1q_f32(xp + 28)));
      }
      const int rem = static_cast<int>(rowLen - static_cast<LongType>(fullGroups) * 32);
      if (rem > 0) {
        alignas(16) float tail[32];
        for (int k = 0; k < 32; k += 4) vst1q_f32(tail + k, zero);
        const float* xp = xF32 + static_cast<LongType>(fullGroups) * 32;
        int j = 0;
        for (; j + 4 <= rem; j += 4) vst1q_f32(tail + j, vaddq_f32(zero, vld1q_f32(xp + j)));
        for (; j < rem; ++j) tail[j] = 0.0f + xp[j];
        groupTotals[fullGroups] = layerNormTreeMerge32Neon_(tail);
      }
      return layerNormTreeMerge32Neon_(groupTotals);
    }
    const int groups = lanes / 32;
    for (int g = 0; g < groups; ++g) {
      float32x4_t p0 = zero, p1 = zero, p2 = zero, p3 = zero;
      float32x4_t p4 = zero, p5 = zero, p6 = zero, p7 = zero;
      LongType base = static_cast<LongType>(g) * 32;
      for (; base + 32 <= rowLen; base += lanes) {
        const float* xp = xF32 + base;
        p0 = vaddq_f32(p0, vld1q_f32(xp + 0));
        p1 = vaddq_f32(p1, vld1q_f32(xp + 4));
        p2 = vaddq_f32(p2, vld1q_f32(xp + 8));
        p3 = vaddq_f32(p3, vld1q_f32(xp + 12));
        p4 = vaddq_f32(p4, vld1q_f32(xp + 16));
        p5 = vaddq_f32(p5, vld1q_f32(xp + 20));
        p6 = vaddq_f32(p6, vld1q_f32(xp + 24));
        p7 = vaddq_f32(p7, vld1q_f32(xp + 28));
      }
      if (base < rowLen) {
        alignas(16) float tail[32];
        vst1q_f32(tail + 0, p0); vst1q_f32(tail + 4, p1); vst1q_f32(tail + 8, p2); vst1q_f32(tail + 12, p3);
        vst1q_f32(tail + 16, p4); vst1q_f32(tail + 20, p5); vst1q_f32(tail + 24, p6); vst1q_f32(tail + 28, p7);
        const int rem = static_cast<int>(rowLen - base);
        const float* xp = xF32 + base;
        int j = 0;
        for (; j + 4 <= rem; j += 4) vst1q_f32(tail + j, vaddq_f32(vld1q_f32(tail + j), vld1q_f32(xp + j)));
        for (; j < rem; ++j) tail[j] = tail[j] + xp[j];
        groupTotals[g] = layerNormTreeMerge32Neon_(tail);
      } else {
        groupTotals[g] = layerNormTreeMerge8RegsNeon_(p0, p1, p2, p3, p4, p5, p6, p7);
      }
    }
    return layerNormTreeMerge32Neon_(groupTotals);
  }
  alignas(16) float partials[kRowBlockFoldMaxLanes];
  for (int l = 0; l < lanes; l += 4) vst1q_f32(partials + l, zero);
  LongType base = 0;
  for (; base + lanes <= rowLen; base += lanes) {
    const float* rowChunk = xF32 + base;
    for (int l = 0; l < lanes; l += 4) {
      vst1q_f32(partials + l, vaddq_f32(vld1q_f32(partials + l), vld1q_f32(rowChunk + l)));
    }
  }
  const int rem = static_cast<int>(rowLen - base);
  if (rem > 0) {
    const float* rowChunk = xF32 + base;
    int l = 0;
    for (; l + 4 <= rem; l += 4) {
      vst1q_f32(partials + l, vaddq_f32(vld1q_f32(partials + l), vld1q_f32(rowChunk + l)));
    }
    for (; l < rem; ++l) partials[l] = partials[l] + rowChunk[l];
  }
  return layerNormFinishPartialsNeon_(partials, lanes, group);
}

static float layerNormRowBlockVarSumNeon_(const float* xF32, LongType rowLen, float mean, int lanes, int group) {
  const float32x4_t vMean = vdupq_n_f32(mean);
  const float32x4_t zero = vdupq_n_f32(0.0f);
  if (group == 32 && (lanes & 31) == 0 && lanes <= kRowBlockFoldMaxLanes) {
    alignas(16) float groupTotals[32];
    for (int g = 0; g < 32; g += 4) vst1q_f32(groupTotals + g, zero);
    if (rowLen <= lanes) {
      const int fullGroups = static_cast<int>(rowLen / 32);
      for (int g = 0; g < fullGroups; ++g) {
        const float* xp = xF32 + g * 32;
        const float32x4_t d0 = vsubq_f32(vld1q_f32(xp + 0), vMean);
        const float32x4_t d1 = vsubq_f32(vld1q_f32(xp + 4), vMean);
        const float32x4_t d2 = vsubq_f32(vld1q_f32(xp + 8), vMean);
        const float32x4_t d3 = vsubq_f32(vld1q_f32(xp + 12), vMean);
        const float32x4_t d4 = vsubq_f32(vld1q_f32(xp + 16), vMean);
        const float32x4_t d5 = vsubq_f32(vld1q_f32(xp + 20), vMean);
        const float32x4_t d6 = vsubq_f32(vld1q_f32(xp + 24), vMean);
        const float32x4_t d7 = vsubq_f32(vld1q_f32(xp + 28), vMean);
        float32x4_t q0 = vmulq_f32(d0, d0), q1 = vmulq_f32(d1, d1), q2 = vmulq_f32(d2, d2), q3 = vmulq_f32(d3, d3);
        float32x4_t q4 = vmulq_f32(d4, d4), q5 = vmulq_f32(d5, d5), q6 = vmulq_f32(d6, d6), q7 = vmulq_f32(d7, d7);
        asm("" : "+w"(q0), "+w"(q1), "+w"(q2), "+w"(q3), "+w"(q4), "+w"(q5), "+w"(q6), "+w"(q7));
        groupTotals[g] = layerNormTreeMerge8RegsNeon_(q0, q1, q2, q3, q4, q5, q6, q7);
      }
      const int rem = static_cast<int>(rowLen - static_cast<LongType>(fullGroups) * 32);
      if (rem > 0) {
        alignas(16) float tail[32];
        for (int k = 0; k < 32; k += 4) vst1q_f32(tail + k, zero);
        const float* xp = xF32 + static_cast<LongType>(fullGroups) * 32;
        int j = 0;
        for (; j + 4 <= rem; j += 4) {
          const float32x4_t d = vsubq_f32(vld1q_f32(xp + j), vMean);
          vst1q_f32(tail + j, vmulq_f32(d, d));
        }
        for (; j < rem; ++j) {
          const float dev = xp[j] - mean;
          tail[j] = dev * dev;
        }
        groupTotals[fullGroups] = layerNormTreeMerge32Neon_(tail);
      }
      return layerNormTreeMerge32Neon_(groupTotals);
    }
    const int groups = lanes / 32;
    for (int g = 0; g < groups; ++g) {
      const float* xp0 = xF32 + static_cast<LongType>(g) * 32;
      const float32x4_t d0 = vsubq_f32(vld1q_f32(xp0 + 0), vMean);
      const float32x4_t d1 = vsubq_f32(vld1q_f32(xp0 + 4), vMean);
      const float32x4_t d2 = vsubq_f32(vld1q_f32(xp0 + 8), vMean);
      const float32x4_t d3 = vsubq_f32(vld1q_f32(xp0 + 12), vMean);
      const float32x4_t d4 = vsubq_f32(vld1q_f32(xp0 + 16), vMean);
      const float32x4_t d5 = vsubq_f32(vld1q_f32(xp0 + 20), vMean);
      const float32x4_t d6 = vsubq_f32(vld1q_f32(xp0 + 24), vMean);
      const float32x4_t d7 = vsubq_f32(vld1q_f32(xp0 + 28), vMean);
      float32x4_t p0 = vmulq_f32(d0, d0), p1 = vmulq_f32(d1, d1), p2 = vmulq_f32(d2, d2), p3 = vmulq_f32(d3, d3);
      float32x4_t p4 = vmulq_f32(d4, d4), p5 = vmulq_f32(d5, d5), p6 = vmulq_f32(d6, d6), p7 = vmulq_f32(d7, d7);
      asm("" : "+w"(p0), "+w"(p1), "+w"(p2), "+w"(p3), "+w"(p4), "+w"(p5), "+w"(p6), "+w"(p7));
      LongType base = static_cast<LongType>(g) * 32 + lanes;
      for (; base + 32 <= rowLen; base += lanes) {
        const float* xp = xF32 + base;
        const float32x4_t e0 = vsubq_f32(vld1q_f32(xp + 0), vMean);
        const float32x4_t e1 = vsubq_f32(vld1q_f32(xp + 4), vMean);
        const float32x4_t e2 = vsubq_f32(vld1q_f32(xp + 8), vMean);
        const float32x4_t e3 = vsubq_f32(vld1q_f32(xp + 12), vMean);
        const float32x4_t e4 = vsubq_f32(vld1q_f32(xp + 16), vMean);
        const float32x4_t e5 = vsubq_f32(vld1q_f32(xp + 20), vMean);
        const float32x4_t e6 = vsubq_f32(vld1q_f32(xp + 24), vMean);
        const float32x4_t e7 = vsubq_f32(vld1q_f32(xp + 28), vMean);
        float32x4_t s0 = vmulq_f32(e0, e0), s1 = vmulq_f32(e1, e1), s2 = vmulq_f32(e2, e2), s3 = vmulq_f32(e3, e3);
        float32x4_t s4 = vmulq_f32(e4, e4), s5 = vmulq_f32(e5, e5), s6 = vmulq_f32(e6, e6), s7 = vmulq_f32(e7, e7);
        asm("" : "+w"(s0), "+w"(s1), "+w"(s2), "+w"(s3), "+w"(s4), "+w"(s5), "+w"(s6), "+w"(s7));
        p0 = vaddq_f32(p0, s0); p1 = vaddq_f32(p1, s1); p2 = vaddq_f32(p2, s2); p3 = vaddq_f32(p3, s3);
        p4 = vaddq_f32(p4, s4); p5 = vaddq_f32(p5, s5); p6 = vaddq_f32(p6, s6); p7 = vaddq_f32(p7, s7);
      }
      if (base < rowLen) {
        alignas(16) float tail[32];
        vst1q_f32(tail + 0, p0); vst1q_f32(tail + 4, p1); vst1q_f32(tail + 8, p2); vst1q_f32(tail + 12, p3);
        vst1q_f32(tail + 16, p4); vst1q_f32(tail + 20, p5); vst1q_f32(tail + 24, p6); vst1q_f32(tail + 28, p7);
        const int rem = static_cast<int>(rowLen - base);
        const float* xp = xF32 + base;
        int j = 0;
        for (; j + 4 <= rem; j += 4) {
          const float32x4_t dev = vsubq_f32(vld1q_f32(xp + j), vMean);
          float32x4_t sq = vmulq_f32(dev, dev);
          asm("" : "+w"(sq));
          vst1q_f32(tail + j, vaddq_f32(vld1q_f32(tail + j), sq));
        }
        for (; j < rem; ++j) {
          const float dev = xp[j] - mean;
          float sq = dev * dev;
          asm("" : "+w"(sq));
          tail[j] = tail[j] + sq;
        }
        groupTotals[g] = layerNormTreeMerge32Neon_(tail);
      } else {
        groupTotals[g] = layerNormTreeMerge8RegsNeon_(p0, p1, p2, p3, p4, p5, p6, p7);
      }
    }
    return layerNormTreeMerge32Neon_(groupTotals);
  }
  alignas(16) float partials[kRowBlockFoldMaxLanes];
  LongType base = 0;
  if (rowLen >= lanes) {
    for (int l = 0; l < lanes; l += 4) {
      const float32x4_t dev = vsubq_f32(vld1q_f32(xF32 + l), vMean);
      vst1q_f32(partials + l, vmulq_f32(dev, dev));
    }
    base = lanes;
  } else {
    for (int l = 0; l < lanes; l += 4) vst1q_f32(partials + l, zero);
  }
  for (; base + lanes <= rowLen; base += lanes) {
    const float* rowChunk = xF32 + base;
    for (int l = 0; l < lanes; l += 4) {
      const float32x4_t dev = vsubq_f32(vld1q_f32(rowChunk + l), vMean);
      float32x4_t sq = vmulq_f32(dev, dev);
      asm("" : "+w"(sq));
      vst1q_f32(partials + l, vaddq_f32(vld1q_f32(partials + l), sq));
    }
  }
  const int rem = static_cast<int>(rowLen - base);
  if (rem > 0) {
    const float* rowChunk = xF32 + base;
    int l = 0;
    for (; l + 4 <= rem; l += 4) {
      const float32x4_t dev = vsubq_f32(vld1q_f32(rowChunk + l), vMean);
      float32x4_t sq = vmulq_f32(dev, dev);
      asm("" : "+w"(sq));
      vst1q_f32(partials + l, vaddq_f32(vld1q_f32(partials + l), sq));
    }
    for (; l < rem; ++l) {
      const float dev = rowChunk[l] - mean;
      float sq = dev * dev;
      asm("" : "+w"(sq));
      partials[l] = partials[l] + sq;
    }
  }
  return layerNormFinishPartialsNeon_(partials, lanes, group);
}

template <typename Z>
static void layerNormFusedStoreNeon_(const float* xF32, const float* gF32, const float* bF32, Z* z, LongType rowLen,
                                     float mean, float invStd) {
  const float32x4_t vMean = vdupq_n_f32(mean);
  const float32x4_t vInvStd = vdupq_n_f32(invStd);
  LongType i = 0;
  if constexpr (std::is_same<Z, float>::value) {
    if (gF32 != nullptr && bF32 != nullptr) {
      for (; i + 16 <= rowLen; i += 16) {
        float32x4_t o0 = vmulq_f32(vsubq_f32(vld1q_f32(xF32 + i + 0), vMean), vInvStd);
        float32x4_t o1 = vmulq_f32(vsubq_f32(vld1q_f32(xF32 + i + 4), vMean), vInvStd);
        float32x4_t o2 = vmulq_f32(vsubq_f32(vld1q_f32(xF32 + i + 8), vMean), vInvStd);
        float32x4_t o3 = vmulq_f32(vsubq_f32(vld1q_f32(xF32 + i + 12), vMean), vInvStd);
        asm("" : "+w"(o0), "+w"(o1), "+w"(o2), "+w"(o3));
        o0 = vmulq_f32(o0, vld1q_f32(gF32 + i + 0));
        o1 = vmulq_f32(o1, vld1q_f32(gF32 + i + 4));
        o2 = vmulq_f32(o2, vld1q_f32(gF32 + i + 8));
        o3 = vmulq_f32(o3, vld1q_f32(gF32 + i + 12));
        asm("" : "+w"(o0), "+w"(o1), "+w"(o2), "+w"(o3));
        o0 = vaddq_f32(o0, vld1q_f32(bF32 + i + 0));
        o1 = vaddq_f32(o1, vld1q_f32(bF32 + i + 4));
        o2 = vaddq_f32(o2, vld1q_f32(bF32 + i + 8));
        o3 = vaddq_f32(o3, vld1q_f32(bF32 + i + 12));
        asm("" : "+w"(o0), "+w"(o1), "+w"(o2), "+w"(o3));
        vst1q_f32(z + i + 0, o0);
        vst1q_f32(z + i + 4, o1);
        vst1q_f32(z + i + 8, o2);
        vst1q_f32(z + i + 12, o3);
      }
    }
  }
  for (; i + 4 <= rowLen; i += 4) {
    float32x4_t dev = vsubq_f32(vld1q_f32(xF32 + i), vMean);
    float32x4_t out = vmulq_f32(dev, vInvStd);
    asm("" : "+w"(out));
    if (gF32 != nullptr) {
      out = vmulq_f32(out, vld1q_f32(gF32 + i));
      asm("" : "+w"(out));
    }
    if (bF32 != nullptr) {
      out = vaddq_f32(out, vld1q_f32(bF32 + i));
      asm("" : "+w"(out));
    }
    if constexpr (std::is_same<Z, float>::value) {
      vst1q_f32(z + i, out);
    } else {
      alignas(16) float outTmp[4];
      vst1q_f32(outTmp, out);
      for (int j = 0; j < 4; ++j) z[i + j] = static_cast<Z>(outTmp[j]);
    }
  }
  for (; i < rowLen; ++i) {
    float val = (xF32[i] - mean) * invStd;
    asm("" : "+w"(val));
    if (gF32 != nullptr) {
      val = val * gF32[i];
      asm("" : "+w"(val));
    }
    if (bF32 != nullptr) {
      val = val + bF32[i];
      asm("" : "+w"(val));
    }
    z[i] = static_cast<Z>(val);
  }
}

static void layerNormStoredF32Neon_(const float* xF32, const float* gF32, const float* bF32, float* z, LongType rowLen,
                                    float mean, float stdev) {
  const float32x4_t vMean = vdupq_n_f32(mean);
  const float32x4_t vStdev = vdupq_n_f32(stdev);
  LongType i = 0;
  for (; i + 4 <= rowLen; i += 4) {
    float32x4_t dev = vsubq_f32(vld1q_f32(xF32 + i), vMean);
    float32x4_t quot = vdivq_f32(dev, vStdev);
    asm("" : "+w"(quot));
    float32x4_t out = vmulq_f32(quot, vld1q_f32(gF32 + i));
    asm("" : "+w"(out));
    if (bF32 != nullptr) {
      out = vaddq_f32(out, vld1q_f32(bF32 + i));
      asm("" : "+w"(out));
    }
    vst1q_f32(z + i, out);
  }
  for (; i < rowLen; ++i) {
    float val = (xF32[i] - mean) / stdev;
    asm("" : "+w"(val));
    val = val * gF32[i];
    asm("" : "+w"(val));
    if (bF32 != nullptr) {
      val = val + bF32[i];
      asm("" : "+w"(val));
    }
    z[i] = val;
  }
}
#endif

// The mean of one row and its centered variance sum, two-pass, folded
// through the row's resolved block (rowBlockFold above) exactly as the
// native CUDA kernel's blockReduceSum does: the mean by plain addition, the
// variance by layerNormVarianceStep's own multiplyAdd (this scalar lane's two
// roundings), both merged the same way. AccT is the kernel's accumulator
// (simdOps::AggregateType<T>::type, the same type NormContract.cpp's
// accumulatorType and helpers/cuda/layer_norm.cu's LayerNormAcc<T> declare:
// FLOAT32 unless T is DOUBLE).
template <typename AccT, typename T>
static void layerNormRowMoments(const T* x, LongType xs, LongType rowLen, const kernelspec::ReduceBlock& block,
                                AccT* mean, AccT* varianceSum) {
  const LayerNormLane<AccT> lane{};
  const AccT sum = rowBlockFold<AccT>(
      rowLen, block, [&](LongType i) { return static_cast<AccT>(x[i * xs]); },
      [](AccT acc, AccT v) { return acc + v; });
  const AccT m = kernelspec::layerNormMean(lane, sum, static_cast<AccT>(rowLen));
  const AccT var = rowBlockFold<AccT>(
      rowLen, block, [&](LongType i) { return static_cast<AccT>(x[i * xs]); },
      [&](AccT acc, AccT xi) { return kernelspec::layerNormVarianceStep(lane, acc, xi, m); });
  *mean = m;
  *varianceSum = var;
}

// Mean and invStd of one row.
template <typename AccT, typename T>
static void layerNormRowStats(const T* x, LongType xs, LongType rowLen, const kernelspec::ReduceBlock& block,
                              double epsilon, AccT* mean, AccT* invStd) {
  AccT varianceSum;
  layerNormRowMoments<AccT>(x, xs, rowLen, block, mean, &varianceSum);
  const LayerNormLane<AccT> lane{};
  *invStd = kernelspec::layerNormInvStd(lane, varianceSum, static_cast<AccT>(rowLen), static_cast<AccT>(epsilon));
}

// The output takes any floating dtype. FUSED rounds each value once from the
// accumulator into it; STORED rounds each step of LayerNormValue::STORED to
// Z. For FLOAT32/HALF/BFLOAT16 inputs (AccT == float), gain/bias are passed as
// float* (zero-copy when already contiguous FLOAT32, stack-widened otherwise);
// for DOUBLE inputs (AccT == double), gain/bias are widened to double*.
template <typename T, typename Z>
static void layerNorm_(NDArray* input, const double* g, const double* b, const float* gF32, const float* bF32,
                       NDArray* output, double epsilon, LayerNormValue value) {
  const LongType rowLen = input->sizeAt(-1);
  const LongType numRows = input->lengthOf() / rowLen;
  const LongType xs = input->strideAt(-1), zs = output->strideAt(-1);
  const T* x = input->bufferAsT<T>();
  Z* z = output->bufferAsT<Z>();
  using AccT = typename simdOps::AggregateType<T>::type;
  const kernelspec::ReduceBlock block = kernelspec::resolveReduceBlock(kernelspec::layerNormRowBlock(), rowLen);
  const LayerNormLane<AccT, Z> storedLane{};
  const LayerNormLane<AccT> lane{};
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

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
  static const bool hasAvx2F16c = __builtin_cpu_supports("avx2") && cpuSupportsF16c();
  const bool useAvx2 = std::is_same<AccT, float>::value && hasAvx2F16c && zs == 1 && rowLen <= 8192 &&
                       (value == LayerNormValue::FUSED ||
                        (gF32 != nullptr && std::is_same<T, float>::value && std::is_same<Z, float>::value));
#else
  const bool useAvx2 = false;
#endif
#if defined(__aarch64__)
  const bool useNeon = std::is_same<AccT, float>::value && zs == 1 && rowLen <= 8192 &&
                       (value == LayerNormValue::FUSED ||
                        (gF32 != nullptr && std::is_same<T, float>::value && std::is_same<Z, float>::value));
#else
  const bool useNeon = false;
#endif

  auto runRange = [&](LongType start, LongType stop, LongType increment) {
#if ((defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)) || defined(__aarch64__)
    alignas(32) float xBufStack[8192];
#endif
    for (LongType row = start; row < stop; row += increment) {
      const T* xRow = simpleContigRows ? (x + row * rowLen) : (x + layerNormRowOffset(row, inShape));
      Z* zRow = simpleContigRows ? (z + row * rowLen) : (z + layerNormRowOffset(row, outShape));
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
      if (useAvx2) {
        if constexpr (std::is_same<AccT, float>::value) {
          const float* xF32 = nullptr;
          if constexpr (std::is_same<T, float>::value) {
            if (xs == 1) {
              xF32 = xRow;
            } else {
              for (LongType i = 0; i < rowLen; ++i) xBufStack[i] = xRow[i * xs];
              xF32 = xBufStack;
            }
          } else {
            if (xs == 1) {
              layerNormConvertToF32Avx2_<T>(xRow, xBufStack, rowLen);
            } else {
              for (LongType i = 0; i < rowLen; ++i) xBufStack[i] = static_cast<float>(xRow[i * xs]);
            }
            xF32 = xBufStack;
          }
          const bool fastTree = (block.lanes >= 8 && (block.lanes & 7) == 0 && block.lanes <= kRowBlockFoldMaxLanes &&
                                 block.group <= block.lanes);
          const float sum = fastTree ? layerNormRowBlockSumAvx2_(xF32, rowLen, block.lanes, block.group)
                                     : rowBlockFold<float>(
                                           rowLen, block, [&](LongType i) { return xF32[i]; },
                                           [](float acc, float v) { return acc + v; });
          const float mean = sum / static_cast<float>(rowLen);
          const float varSum = fastTree ? layerNormRowBlockVarSumAvx2_(xF32, rowLen, mean, block.lanes, block.group)
                                        : rowBlockFold<float>(
                                              rowLen, block, [&](LongType i) { return xF32[i]; },
                                              [&](float acc, float xi) {
                                                const float dev = xi - mean;
                                                return acc + (dev * dev);
                                              });
          if (value == LayerNormValue::FUSED) {
            const float invStd =
                1.0f / math::sd_sqrt<float, float>(varSum / static_cast<float>(rowLen) + static_cast<float>(epsilon));
            layerNormFusedStoreAvx2_<Z>(xF32, gF32, bF32, zRow, rowLen, mean, invStd);
            continue;
          } else if constexpr (std::is_same<T, float>::value && std::is_same<Z, float>::value) {
            const float stdev =
                math::sd_sqrt<float, float>(varSum / static_cast<float>(rowLen) + static_cast<float>(epsilon));
            layerNormStoredF32Avx2_(xF32, gF32, bF32, zRow, rowLen, mean, stdev);
            continue;
          }
        }
      }
#elif defined(__aarch64__)
      if (useNeon) {
        if constexpr (std::is_same<AccT, float>::value) {
          const float* xF32 = nullptr;
          if constexpr (std::is_same<T, float>::value) {
            if (xs == 1) {
              xF32 = xRow;
            } else {
              for (LongType i = 0; i < rowLen; ++i) xBufStack[i] = xRow[i * xs];
              xF32 = xBufStack;
            }
          } else {
            for (LongType i = 0; i < rowLen; ++i) xBufStack[i] = static_cast<float>(xRow[i * xs]);
            xF32 = xBufStack;
          }
          const bool fastTree = (block.lanes >= 4 && (block.lanes & 3) == 0 && block.lanes <= kRowBlockFoldMaxLanes &&
                                 block.group <= block.lanes);
          const float sum = fastTree ? layerNormRowBlockSumNeon_(xF32, rowLen, block.lanes, block.group)
                                     : rowBlockFold<float>(
                                           rowLen, block, [&](LongType i) { return xF32[i]; },
                                           [](float acc, float v) { return acc + v; });
          const float mean = sum / static_cast<float>(rowLen);
          const float varSum = fastTree ? layerNormRowBlockVarSumNeon_(xF32, rowLen, mean, block.lanes, block.group)
                                        : rowBlockFold<float>(
                                              rowLen, block, [&](LongType i) { return xF32[i]; },
                                              [&](float acc, float xi) {
                                                const float dev = xi - mean;
                                                float sq = dev * dev;
                                                asm("" : "+w"(sq));
                                                return acc + sq;
                                              });
          if (value == LayerNormValue::FUSED) {
            const float invStd =
                1.0f / math::sd_sqrt<float, float>(varSum / static_cast<float>(rowLen) + static_cast<float>(epsilon));
            layerNormFusedStoreNeon_<Z>(xF32, gF32, bF32, zRow, rowLen, mean, invStd);
            continue;
          } else if constexpr (std::is_same<T, float>::value && std::is_same<Z, float>::value) {
            const float stdev =
                math::sd_sqrt<float, float>(varSum / static_cast<float>(rowLen) + static_cast<float>(epsilon));
            layerNormStoredF32Neon_(xF32, gF32, bF32, zRow, rowLen, mean, stdev);
            continue;
          }
        }
      }
#endif
      (void)useAvx2;
      (void)useNeon;
      // Element i is read before it is written, so output may alias input.
      const bool hasGain = (g != nullptr || gF32 != nullptr);
      auto readG = [&](LongType i) -> AccT { return g != nullptr ? static_cast<AccT>(g[i]) : static_cast<AccT>(gF32[i]); };
      auto readB = [&](LongType i) -> AccT { return b != nullptr ? static_cast<AccT>(b[i]) : static_cast<AccT>(bF32[i]); };
      const bool hasBias = (b != nullptr || bF32 != nullptr);
      if (value == LayerNormValue::STORED) {
        AccT mean, varianceSum;
        layerNormRowMoments<AccT>(xRow, xs, rowLen, block, &mean, &varianceSum);
        const AccT stdev =
            kernelspec::layerNormStoredStdev(storedLane, varianceSum, static_cast<AccT>(rowLen), static_cast<AccT>(epsilon));
        for (LongType i = 0; i < rowLen; ++i) {
          const AccT quotient =
              kernelspec::layerNormStoredQuotient(storedLane, static_cast<AccT>(xRow[i * xs]), mean, stdev);
          zRow[i * zs] = static_cast<Z>(
              !hasGain ? quotient
                       : (hasBias ? kernelspec::layerNormStoredScaleShift(storedLane, quotient, readG(i), readB(i))
                                  : kernelspec::layerNormStoredScale(storedLane, quotient, readG(i))));
        }
        continue;
      }
      AccT mean, invStd;
      layerNormRowStats<AccT>(xRow, xs, rowLen, block, epsilon, &mean, &invStd);
      for (LongType i = 0; i < rowLen; ++i) {
        const AccT normalized = kernelspec::layerNormNormalized(lane, static_cast<AccT>(xRow[i * xs]), mean, invStd);
        zRow[i * zs] = static_cast<Z>(
            !hasGain ? normalized
                     : (hasBias ? kernelspec::layerNormScaleShift(lane, normalized, readG(i), readB(i))
                                : kernelspec::layerNormScale(lane, normalized, readG(i))));
      }
    }
  };

  const LongType totalElems = numRows * rowLen;
#if defined(__aarch64__)
  static const bool kSmallArmCluster = (std::thread::hardware_concurrency() <= 4);
  const LongType kInlineElemLimit = kSmallArmCluster ? 16384 : 4096;
#else
  const LongType kInlineElemLimit = 4096;
#endif
  if (numRows <= 1 || totalElems < kInlineElemLimit) {
    runRange(0, numRows, 1);
  } else {
#if defined(__aarch64__)
    const LongType maxArchThreads = kSmallArmCluster ? 2 : 16;
#else
    const LongType maxArchThreads = 16;
#endif
    const LongType physThreads = std::min<LongType>(
        maxArchThreads, std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));
    const bool useDecodePool = (totalElems <= 32768);
    const LongType poolCap = std::min<LongType>(
        physThreads,
        std::max<LongType>(1, static_cast<LongType>(useDecodePool ? sd::detail::cpuDecodeSpinPoolMaxThreads()
                                                                  : sd::detail::cpuWideSpinPoolMaxThreads())));
    const LongType workCap = std::max<LongType>(1, totalElems / 4096);
    const int nW = static_cast<int>(std::min<LongType>({poolCap, numRows, workCap}));
    bool ranSpin = false;
    if (nW >= 2) {
      struct LnSpinCtx {
        decltype(&runRange) fn;
        LongType numRows;
        int workers;
      } sctx{&runRange, numRows, nW};
      auto spinTask = +[](int tid, void* raw) {
        auto* c = static_cast<LnSpinCtx*>(raw);
        const LongType r0 = (static_cast<LongType>(tid) * c->numRows) / c->workers;
        const LongType r1 = (static_cast<LongType>(tid + 1) * c->numRows) / c->workers;
        if (r0 < r1) (*c->fn)(r0, r1, 1);
      };
      ranSpin = useDecodePool ? sd::detail::tryRunCpuDecodeSpinTasks(nW, spinTask, &sctx)
                              : sd::detail::tryRunCpuWideSpinTasks(nW, spinTask, &sctx);
    }
    if (!ranSpin) {
      if (nW <= 1) {
        runRange(0, numRows, 1);
      } else {
        auto func = PRAGMA_THREADS_FOR { runRange(start, stop, increment); };
        samediff::Threads::parallel_tad(func, 0, numRows, 1, static_cast<LongType>(nW));
      }
    }
  }
}

void layerNorm(NDArray* input, NDArray* gain, NDArray* bias, NDArray* output, const std::vector<LongType>& axis,
               double epsilon, LayerNormValue value, LaunchContext* context) {
  const int rank = input->rankOf();
  if (axis.size() != 1 || axis[0] != rank - 1) {
    THROW_EXCEPTION("layerNorm: only trailing-axis normalization is supported");
  }
  if (!output->isR() || !output->isSameShape(input)) {
    THROW_EXCEPTION("layerNorm: output must be a floating array of the input's shape");
  }
  const LongType rowLen = rank > 0 ? input->sizeAt(-1) : 0;
  checkLayerNormParam(gain, rowLen, "layerNorm: gain must be a floating rank-1 array of the trailing length");
  checkLayerNormParam(bias, rowLen, "layerNorm: bias must be a floating rank-1 array of the trailing length");
  if (input->isEmpty()) return;

  NDArray::preparePrimaryUse({output}, {input, gain, bias});
  if (input->dataType() == DataType::DOUBLE) {
    std::vector<double> gainValues;
    if (gain != nullptr) gainValues = layerNormWidenParam(gain);
    std::vector<double> biasValues;
    if (bias != nullptr) biasValues = layerNormWidenParam(bias);
    BUILD_DOUBLE_SELECTOR(input->dataType(), output->dataType(), layerNorm_,
                          (input, gain != nullptr ? gainValues.data() : nullptr,
                           bias != nullptr ? biasValues.data() : nullptr, nullptr, nullptr,
                           output, epsilon, value),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  } else {
    float gStack[8192];
    float bStack[8192];
    std::vector<float> gHeap;
    std::vector<float> bHeap;
    const float* gF32 = nullptr;
    if (gain != nullptr) {
      if (gain->dataType() == DataType::FLOAT32 && gain->strideAt(0) == 1) {
        gF32 = gain->bufferAsT<float>();
      } else {
        float* dst = (rowLen <= 8192) ? gStack : (gHeap.resize(static_cast<size_t>(rowLen)), gHeap.data());
        BUILD_SINGLE_SELECTOR(gain->dataType(), layerNormWidenParamF32_, (gain, dst), SD_FLOAT_TYPES);
        gF32 = dst;
      }
    }
    const float* bF32 = nullptr;
    if (bias != nullptr) {
      if (bias->dataType() == DataType::FLOAT32 && bias->strideAt(0) == 1) {
        bF32 = bias->bufferAsT<float>();
      } else {
        float* dst = (rowLen <= 8192) ? bStack : (bHeap.resize(static_cast<size_t>(rowLen)), bHeap.data());
        BUILD_SINGLE_SELECTOR(bias->dataType(), layerNormWidenParamF32_, (bias, dst), SD_FLOAT_TYPES);
        bF32 = dst;
      }
    }
    BUILD_DOUBLE_SELECTOR(input->dataType(), output->dataType(), layerNorm_,
                          (input, nullptr, nullptr, gF32, bF32, output, epsilon, value),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  }
  NDArray::registerPrimaryUse({output}, {input, gain, bias});
}

template <typename T>
static void layerNormBackward_(NDArray* input, const std::vector<double>& gain, NDArray* gradOut,
                               NDArray* gradInput, double* gainSum, double* biasSum, double epsilon) {
  const LongType rowLen = input->sizeAt(-1);
  const LongType numRows = input->lengthOf() / rowLen;
  const LongType xs = input->strideAt(-1), dys = gradOut->strideAt(-1), dxs = gradInput->strideAt(-1);
  const T* x = input->bufferAsT<T>();
  const T* dy = gradOut->bufferAsT<T>();
  T* dx = gradInput->bufferAsT<T>();
  const double* g = gain.data();
  // xhat = (x - mean) * invStd, as layerNorm.h's FUSED convention this
  // backward shares with fused_layer_norm documents; dx is accumulated and
  // stored in the kernel's own AccT (simdOps::AggregateType<T>::type), the
  // same type NormContract.cpp's fusedLayerNormBpProgram and
  // helpers/cuda/layer_norm.cu's LayerNormAcc<T> declare.
  using AccT = typename simdOps::AggregateType<T>::type;
  const kernelspec::ReduceBlock block = kernelspec::resolveReduceBlock(kernelspec::layerNormRowBlock(), rowLen);
  const LayerNormLane<AccT> lane{};

  const bool xDenseC = kernelspec::VendorTensorLayout::fromShapeInfo(input->shapeInfo()).isDenseC();
  const bool dyDenseC = kernelspec::VendorTensorLayout::fromShapeInfo(gradOut->shapeInfo()).isDenseC();
  const bool dxDenseC = kernelspec::VendorTensorLayout::fromShapeInfo(gradInput->shapeInfo()).isDenseC();

  // Row statistics and row offsets, shared by both gradient passes. Stored
  // widened to double for a dtype-independent buffer -- AccT (float) ->
  // double -> AccT round-trips exactly, so narrowing back to AccT below
  // (columnFunc, inputGradFunc) reads the identical value layerNormRowStats
  // produced.
  std::vector<double> stats(2 * numRows);
  std::vector<LongType> xOffsets, dyOffsets;
  if (!xDenseC) xOffsets.resize(static_cast<size_t>(numRows));
  if (!dyDenseC) dyOffsets.resize(static_cast<size_t>(numRows));
  LongType* xOffsetsPtr = xOffsets.data();
  LongType* dyOffsetsPtr = dyOffsets.data();
  auto statsFunc = PRAGMA_THREADS_FOR {
    for (LongType row = start; row < stop; row += increment) {
      const LongType xo = xDenseC ? row * rowLen : layerNormRowOffset(row, input->shapeInfo());
      if (!xDenseC) xOffsetsPtr[row] = xo;
      if (!dyDenseC) dyOffsetsPtr[row] = layerNormRowOffset(row, gradOut->shapeInfo());
      AccT mean, invStd;
      layerNormRowStats<AccT>(x + xo, xs, rowLen, block, epsilon, &mean, &invStd);
      stats[2 * row] = static_cast<double>(mean);
      stats[2 * row + 1] = static_cast<double>(invStd);
    }
  };
  samediff::Threads::parallel_tad(statsFunc, 0, numRows);

  // Parameter gradients: kernelspec::layerNormParamChunks' declared chunk
  // count (ReduceBlock.h) over the rows, each chunk's row range resolved by
  // samediff::ThreadsHelper::threadRange exactly as helpers/cuda/layer_norm.cu's
  // layerNormParamPartialKernel now does, every chunk's rows summed
  // independently in ascending row order, the chunk totals then merged
  // LINEARLY in ascending chunk order (layerNormParamFinalKernel's own
  // order) -- the one association the native CUDA kernel and the KernelSpec
  // row's nativeNormParamOrder (through ReduceOrder::chunks) both resolve.
  // L1-tiled chunk-outer -> row-middle -> col-inner loop preserves the exact
  // chunk boundaries and ascending row order per column (0-ULP identical) while
  // reading x and dy sequentially at unit stride.
  const LongType numParamChunks = kernelspec::layerNormParamChunks(numRows);
  const bool colUnitStrides = (xs == 1 && dys == 1);
  auto columnFunc = PRAGMA_THREADS_FOR {
    if (colUnitStrides && increment == 1) {
      constexpr LongType COL_TILE = 256;
      AccT gainTile[COL_TILE];
      AccT biasTile[COL_TILE];
      AccT chunkGainTile[COL_TILE];
      AccT chunkBiasTile[COL_TILE];
      for (LongType c0 = start; c0 < stop; c0 += COL_TILE) {
        const LongType tileLen = std::min(COL_TILE, stop - c0);
        std::fill_n(gainTile, tileLen, AccT(0));
        std::fill_n(biasTile, tileLen, AccT(0));
        for (LongType chunk = 0; chunk < numParamChunks; ++chunk) {
          int64_t from = 0, to = 0;
          samediff::ThreadsHelper::threadRange(0, numRows, 1, static_cast<uint64_t>(chunk),
                                               static_cast<uint64_t>(numParamChunks), from, to);
          std::fill_n(chunkGainTile, tileLen, AccT(0));
          std::fill_n(chunkBiasTile, tileLen, AccT(0));
          for (LongType row = from; row < to; ++row) {
            const LongType xo = xDenseC ? row * rowLen : xOffsetsPtr[row];
            const LongType dyo = dyDenseC ? row * rowLen : dyOffsetsPtr[row];
            const T* xRow = x + xo + c0;
            const T* dyRow = dy + dyo + c0;
            const AccT mean = static_cast<AccT>(stats[2 * row]);
            const AccT invStd = static_cast<AccT>(stats[2 * row + 1]);
            PRAGMA_OMP_SIMD
            for (LongType t = 0; t < tileLen; ++t) {
              const AccT d = static_cast<AccT>(dyRow[t]);
              const AccT xhat = kernelspec::layerNormNormalized(lane, static_cast<AccT>(xRow[t]), mean, invStd);
              chunkGainTile[t] += kernelspec::layerNormGainGradientTerm(lane, d, xhat);
              chunkBiasTile[t] += d;
            }
          }
          PRAGMA_OMP_SIMD
          for (LongType t = 0; t < tileLen; ++t) {
            gainTile[t] += chunkGainTile[t];
            biasTile[t] += chunkBiasTile[t];
          }
        }
        for (LongType t = 0; t < tileLen; ++t) {
          gainSum[c0 + t] = static_cast<double>(gainTile[t]);
          if (biasSum != nullptr) biasSum[c0 + t] = static_cast<double>(biasTile[t]);
        }
      }
    } else {
      for (LongType col = start; col < stop; col += increment) {
        AccT gain = AccT(0);
        AccT bias = AccT(0);
        for (LongType chunk = 0; chunk < numParamChunks; ++chunk) {
          int64_t from = 0, to = 0;
          samediff::ThreadsHelper::threadRange(0, numRows, 1, static_cast<uint64_t>(chunk),
                                               static_cast<uint64_t>(numParamChunks), from, to);
          AccT chunkGain = AccT(0);
          AccT chunkBias = AccT(0);
          for (LongType row = from; row < to; ++row) {
            const T* xRow = x + (xDenseC ? row * rowLen : xOffsetsPtr[row]);
            const T* dyRow = dy + (dyDenseC ? row * rowLen : dyOffsetsPtr[row]);
            const AccT mean = static_cast<AccT>(stats[2 * row]), invStd = static_cast<AccT>(stats[2 * row + 1]);
            const AccT d = static_cast<AccT>(dyRow[col * dys]);
            const AccT xhat = kernelspec::layerNormNormalized(lane, static_cast<AccT>(xRow[col * xs]), mean, invStd);
            chunkGain += kernelspec::layerNormGainGradientTerm(lane, d, xhat);
            chunkBias += d;
          }
          gain += chunkGain;
          bias += chunkBias;
        }
        gainSum[col] = static_cast<double>(gain);
        if (biasSum != nullptr) biasSum[col] = static_cast<double>(bias);
      }
    }
  };
  samediff::Threads::parallel_for(columnFunc, 0, rowLen);

  // dx runs after every read of input and gradOut above and reads each row
  // fully before writing it. sumA and sumAX fold through the row's block the
  // same way the forward moments do (rowBlockFold/rowBlockFoldPair above),
  // matching helpers/cuda/layer_norm.cu's layerNormInputGradKernel folding
  // both from the same per-element a/xhat via blockAllReduceSum.
  const bool rowUnitStrides = (xs == 1 && dys == 1 && dxs == 1);
  auto inputGradFunc = PRAGMA_THREADS_FOR {
    for (LongType row = start; row < stop; row += increment) {
      const T* xRow = x + (xDenseC ? row * rowLen : xOffsetsPtr[row]);
      const T* dyRow = dy + (dyDenseC ? row * rowLen : dyOffsetsPtr[row]);
      T* dxRow = dx + (dxDenseC ? row * rowLen : layerNormRowOffset(row, gradInput->shapeInfo()));
      const AccT mean = static_cast<AccT>(stats[2 * row]), invStd = static_cast<AccT>(stats[2 * row + 1]);
      AccT sumA, sumAX;
      if (rowUnitStrides) {
        rowBlockFoldPair<AccT>(
            rowLen, block,
            [&](LongType i, AccT& v0, AccT& v1) {
              const AccT a =
                  kernelspec::layerNormNormalizedGradient(lane, static_cast<AccT>(dyRow[i]), static_cast<AccT>(g[i]));
              const AccT xhat = kernelspec::layerNormNormalized(lane, static_cast<AccT>(xRow[i]), mean, invStd);
              v0 = a;
              v1 = kernelspec::layerNormNormalizedGradientMoment(lane, a, xhat);
            },
            &sumA, &sumAX);
        const AccT meanA = kernelspec::layerNormMean(lane, sumA, static_cast<AccT>(rowLen));
        const AccT meanAX = kernelspec::layerNormMean(lane, sumAX, static_cast<AccT>(rowLen));
        PRAGMA_OMP_SIMD
        for (LongType i = 0; i < rowLen; ++i) {
          const AccT a =
              kernelspec::layerNormNormalizedGradient(lane, static_cast<AccT>(dyRow[i]), static_cast<AccT>(g[i]));
          const AccT xhat = kernelspec::layerNormNormalized(lane, static_cast<AccT>(xRow[i]), mean, invStd);
          dxRow[i] = static_cast<T>(kernelspec::layerNormInputGradient(lane, a, xhat, meanA, meanAX, invStd));
        }
      } else {
        rowBlockFoldPair<AccT>(
            rowLen, block,
            [&](LongType i, AccT& v0, AccT& v1) {
              const AccT a =
                  kernelspec::layerNormNormalizedGradient(lane, static_cast<AccT>(dyRow[i * dys]), static_cast<AccT>(g[i]));
              const AccT xhat = kernelspec::layerNormNormalized(lane, static_cast<AccT>(xRow[i * xs]), mean, invStd);
              v0 = a;
              v1 = kernelspec::layerNormNormalizedGradientMoment(lane, a, xhat);
            },
            &sumA, &sumAX);
        const AccT meanA = kernelspec::layerNormMean(lane, sumA, static_cast<AccT>(rowLen));
        const AccT meanAX = kernelspec::layerNormMean(lane, sumAX, static_cast<AccT>(rowLen));
        for (LongType i = 0; i < rowLen; ++i) {
          const AccT a =
              kernelspec::layerNormNormalizedGradient(lane, static_cast<AccT>(dyRow[i * dys]), static_cast<AccT>(g[i]));
          const AccT xhat = kernelspec::layerNormNormalized(lane, static_cast<AccT>(xRow[i * xs]), mean, invStd);
          dxRow[i * dxs] = static_cast<T>(kernelspec::layerNormInputGradient(lane, a, xhat, meanA, meanAX, invStd));
        }
      }
    }
  };
  samediff::Threads::parallel_tad(inputGradFunc, 0, numRows);
}

void layerNormBackward(NDArray* input, NDArray* gain, NDArray* gradOut, NDArray* gradInput, NDArray* gradGain,
                       NDArray* gradBias, double epsilon, LaunchContext* context) {
  const int rank = input->rankOf();
  if (rank < 1) THROW_EXCEPTION("layerNormBackward: input must have rank >= 1");
  if (gradOut->dataType() != input->dataType() || !gradOut->isSameShape(input) ||
      gradInput->dataType() != input->dataType() || !gradInput->isSameShape(input)) {
    THROW_EXCEPTION("layerNormBackward: gradOut and gradInput must match the input's shape and dtype");
  }
  const LongType rowLen = input->sizeAt(-1);
  checkLayerNormParam(gain, rowLen, "layerNormBackward: gain must be a floating rank-1 array of the trailing length");
  checkLayerNormParam(gradGain, rowLen,
                      "layerNormBackward: gradGain must be a floating rank-1 array of the trailing length");
  checkLayerNormParam(gradBias, rowLen,
                      "layerNormBackward: gradBias must be a floating rank-1 array of the trailing length");
  if (input->isEmpty()) {
    // No rows contribute to the parameter gradients.
    if (!gradGain->isEmpty()) gradGain->nullify();
    if (gradBias != nullptr && !gradBias->isEmpty()) gradBias->nullify();
    return;
  }

  std::vector<LongType> sumShape = {rowLen};
  NDArray gainSum('c', sumShape, DataType::DOUBLE, context);
  NDArray biasSum('c', sumShape, DataType::DOUBLE, context);
  NDArray::preparePrimaryUse({gradInput, &gainSum, &biasSum}, {input, gain, gradOut});
  const std::vector<double> gainValues = layerNormWidenParam(gain);
  BUILD_SINGLE_SELECTOR(input->dataType(), layerNormBackward_,
                        (input, gainValues, gradOut, gradInput, gainSum.bufferAsT<double>(),
                         gradBias != nullptr ? biasSum.bufferAsT<double>() : nullptr, epsilon),
                        SD_FLOAT_TYPES);
  NDArray::registerPrimaryUse({gradInput, &gainSum, &biasSum}, {input, gain, gradOut});

  // Typed stores into the caller's gradient dtypes and views.
  gradGain->assign(&gainSum);
  if (gradBias != nullptr) gradBias->assign(&biasSum);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
