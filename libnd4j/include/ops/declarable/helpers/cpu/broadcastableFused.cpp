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

#include <execution/Threads.h>
#include <ops/declarable/helpers/broadcastableFused.h>
#include <system/Environment.h>
#include <algorithm>
#include <cstdint>
#include <thread>
#include <type_traits>
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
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

static inline sd::LongType bfPhysicalThreads_(sd::LongType workItems, sd::LongType minItemsPerThread) {
  if (workItems <= minItemsPerThread) return 1;
  const sd::LongType envMax =
      std::max<sd::LongType>(1, static_cast<sd::LongType>(sd::Environment::getInstance().maxMasterThreads()));
  sd::LongType physMax = std::min<sd::LongType>(16, envMax);
#if defined(__aarch64__)
  // On <=4-core single-cluster ARM64 (e.g. Raspberry Pi 4B with 1 MB shared L2 and one LPDDR4 channel),
  // cap memory-bandwidth elementwise ops to 2 threads so they saturate LPDDR4 cleanly without 4-core
  // barrier / unpinned-worker preemption contention across both OpenBLAS and oneDNN builds.
  static const bool kSmallArmCluster = (std::thread::hardware_concurrency() <= 4);
  if (kSmallArmCluster) {
    physMax = std::min<sd::LongType>(physMax, 2);
  }
#endif
  const sd::LongType byWork = std::max<sd::LongType>(1, workItems / std::max<sd::LongType>(1, minItemsPerThread));
  return std::max<sd::LongType>(1, std::min<sd::LongType>(physMax, byWork));
}

template <typename T>
static inline bool bfDisjointRanges_(const T* a, const T* b, sd::LongType len) {
  const auto aStart = reinterpret_cast<uintptr_t>(a);
  const auto bStart = reinterpret_cast<uintptr_t>(b);
  const uintptr_t bytes = static_cast<uintptr_t>(len) * sizeof(T);
  return (aStart + bytes <= bStart) || (bStart + bytes <= aStart);
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static bool bfHasAvx2_() {
  static const bool supported = __builtin_cpu_supports("avx2");
  return supported;
}

static bool bfHasAvx2F16c_() {
  static const bool supported = __builtin_cpu_supports("avx2") && sd::cpuSupportsF16c();
  return supported;
}

// Exact bit-for-bit match with bfloat16::operator=(float): round-to-nearest-even with
// canonical quiet NaN 0x7FC0 for any NaN lane.
static inline __attribute__((always_inline, target("avx2"))) __m256 bfBf16ToF32_(__m128i raw) {
  return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
}

static inline __attribute__((always_inline, target("avx2"))) __m128i bfF32ToBf16Exact_(__m256 v) {
  const __m256i bits = _mm256_castps_si256(v);
  const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
  const __m256i rounded = _mm256_srli_epi32(_mm256_add_epi32(bits, _mm256_add_epi32(_mm256_set1_epi32(0x7fff), lsb)), 16);
  const __m256 nanMaskF = _mm256_cmp_ps(v, v, _CMP_UNORD_Q);
  __m256i res32 = rounded;
  if (__builtin_expect(_mm256_movemask_ps(nanMaskF) != 0, 0)) {
    res32 = _mm256_blendv_epi8(rounded, _mm256_set1_epi32(0x7fc0), _mm256_castps_si256(nanMaskF));
  }
  const __m128i lo = _mm256_castsi256_si128(res32);
  const __m128i hi = _mm256_extracti128_si256(res32, 1);
  return _mm_packus_epi32(lo, hi);
}

static __attribute__((target("avx2"))) void addContigRangeAvx2Bf16_(
    const bfloat16* x, const bfloat16* y, bfloat16* z, sd::LongType start, sd::LongType stop) {
  const auto* xb = reinterpret_cast<const uint16_t*>(x);
  const auto* yb = reinterpret_cast<const uint16_t*>(y);
  auto* zb = reinterpret_cast<uint16_t*>(z);
  sd::LongType i = start;
  for (; i + 16 <= stop; i += 16) {
    __m256 vx0 = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i)));
    __m256 vy0 = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i)));
    __m256 vx1 = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i + 8)));
    __m256 vy1 = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i + 8)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i), bfF32ToBf16Exact_(_mm256_add_ps(vx0, vy0)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i + 8), bfF32ToBf16Exact_(_mm256_add_ps(vx1, vy1)));
  }
  for (; i + 8 <= stop; i += 8) {
    __m256 vx = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i)));
    __m256 vy = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i), bfF32ToBf16Exact_(_mm256_add_ps(vx, vy)));
  }
  for (; i < stop; ++i) z[i] = x[i] + y[i];
}

static __attribute__((target("avx2"))) void subContigRangeAvx2Bf16_(
    const bfloat16* x, const bfloat16* y, bfloat16* z, sd::LongType start, sd::LongType stop) {
  const auto* xb = reinterpret_cast<const uint16_t*>(x);
  const auto* yb = reinterpret_cast<const uint16_t*>(y);
  auto* zb = reinterpret_cast<uint16_t*>(z);
  sd::LongType i = start;
  for (; i + 16 <= stop; i += 16) {
    __m256 vx0 = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i)));
    __m256 vy0 = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i)));
    __m256 vx1 = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i + 8)));
    __m256 vy1 = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i + 8)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i), bfF32ToBf16Exact_(_mm256_sub_ps(vx0, vy0)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i + 8), bfF32ToBf16Exact_(_mm256_sub_ps(vx1, vy1)));
  }
  for (; i + 8 <= stop; i += 8) {
    __m256 vx = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i)));
    __m256 vy = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i), bfF32ToBf16Exact_(_mm256_sub_ps(vx, vy)));
  }
  for (; i < stop; ++i) z[i] = x[i] - y[i];
}

static __attribute__((target("avx2"))) void mulContigRangeAvx2Bf16_(
    const bfloat16* x, const bfloat16* y, bfloat16* z, sd::LongType start, sd::LongType stop) {
  const auto* xb = reinterpret_cast<const uint16_t*>(x);
  const auto* yb = reinterpret_cast<const uint16_t*>(y);
  auto* zb = reinterpret_cast<uint16_t*>(z);
  sd::LongType i = start;
  for (; i + 16 <= stop; i += 16) {
    __m256 vx0 = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i)));
    __m256 vy0 = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i)));
    __m256 vx1 = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i + 8)));
    __m256 vy1 = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i + 8)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i), bfF32ToBf16Exact_(_mm256_mul_ps(vx0, vy0)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i + 8), bfF32ToBf16Exact_(_mm256_mul_ps(vx1, vy1)));
  }
  for (; i + 8 <= stop; i += 8) {
    __m256 vx = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i)));
    __m256 vy = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i), bfF32ToBf16Exact_(_mm256_mul_ps(vx, vy)));
  }
  for (; i < stop; ++i) z[i] = x[i] * y[i];
}

static __attribute__((target("avx2"))) void divContigRangeAvx2Bf16_(
    const bfloat16* x, const bfloat16* y, bfloat16* z, sd::LongType start, sd::LongType stop) {
  const auto* xb = reinterpret_cast<const uint16_t*>(x);
  const auto* yb = reinterpret_cast<const uint16_t*>(y);
  auto* zb = reinterpret_cast<uint16_t*>(z);
  sd::LongType i = start;
  for (; i + 16 <= stop; i += 16) {
    __m256 vx0 = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i)));
    __m256 vy0 = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i)));
    __m256 vx1 = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i + 8)));
    __m256 vy1 = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i + 8)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i), bfF32ToBf16Exact_(_mm256_div_ps(vx0, vy0)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i + 8), bfF32ToBf16Exact_(_mm256_div_ps(vx1, vy1)));
  }
  for (; i + 8 <= stop; i += 8) {
    __m256 vx = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i)));
    __m256 vy = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i), bfF32ToBf16Exact_(_mm256_div_ps(vx, vy)));
  }
  for (; i < stop; ++i) z[i] = sd::math::sd_quotient<bfloat16>(x[i], y[i]);
}

static __attribute__((target("avx2"))) void add1DLastRangeAvx2Bf16_(
    const bfloat16* x, const bfloat16* y, bfloat16* z, sd::LongType startRow, sd::LongType stopRow, sd::LongType lastDim) {
  const auto* xb = reinterpret_cast<const uint16_t*>(x);
  const auto* yb = reinterpret_cast<const uint16_t*>(y);
  auto* zb = reinterpret_cast<uint16_t*>(z);
  for (sd::LongType row = startRow; row < stopRow; ++row) {
    const uint16_t* xRowB = xb + row * lastDim;
    uint16_t* zRowB = zb + row * lastDim;
    const bfloat16* xRow = x + row * lastDim;
    bfloat16* zRow = z + row * lastDim;
    sd::LongType i = 0;
    for (; i + 16 <= lastDim; i += 16) {
      __m256 vx0 = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xRowB + i)));
      __m256 vy0 = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i)));
      __m256 vx1 = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xRowB + i + 8)));
      __m256 vy1 = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i + 8)));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(zRowB + i), bfF32ToBf16Exact_(_mm256_add_ps(vx0, vy0)));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(zRowB + i + 8), bfF32ToBf16Exact_(_mm256_add_ps(vx1, vy1)));
    }
    for (; i + 8 <= lastDim; i += 8) {
      __m256 vx = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xRowB + i)));
      __m256 vy = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i)));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(zRowB + i), bfF32ToBf16Exact_(_mm256_add_ps(vx, vy)));
    }
    for (; i < lastDim; ++i) zRow[i] = xRow[i] + y[i];
  }
}

static __attribute__((target("avx2"))) void mul1DLastRangeAvx2Bf16_(
    const bfloat16* x, const bfloat16* y, bfloat16* z, sd::LongType startRow, sd::LongType stopRow, sd::LongType lastDim) {
  const auto* xb = reinterpret_cast<const uint16_t*>(x);
  const auto* yb = reinterpret_cast<const uint16_t*>(y);
  auto* zb = reinterpret_cast<uint16_t*>(z);
  for (sd::LongType row = startRow; row < stopRow; ++row) {
    const uint16_t* xRowB = xb + row * lastDim;
    uint16_t* zRowB = zb + row * lastDim;
    const bfloat16* xRow = x + row * lastDim;
    bfloat16* zRow = z + row * lastDim;
    sd::LongType i = 0;
    for (; i + 16 <= lastDim; i += 16) {
      __m256 vx0 = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xRowB + i)));
      __m256 vy0 = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i)));
      __m256 vx1 = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xRowB + i + 8)));
      __m256 vy1 = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i + 8)));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(zRowB + i), bfF32ToBf16Exact_(_mm256_mul_ps(vx0, vy0)));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(zRowB + i + 8), bfF32ToBf16Exact_(_mm256_mul_ps(vx1, vy1)));
    }
    for (; i + 8 <= lastDim; i += 8) {
      __m256 vx = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xRowB + i)));
      __m256 vy = bfBf16ToF32_(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i)));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(zRowB + i), bfF32ToBf16Exact_(_mm256_mul_ps(vx, vy)));
    }
    for (; i < lastDim; ++i) zRow[i] = xRow[i] * y[i];
  }
}

// Exact bit-for-bit match with cpu_float2ihalf_rn (ADR-0154): F16C vcvtps2ph
// round-to-nearest-even (imm 0) plus canonical 0x7fff for any NaN lane.
static inline __attribute__((always_inline, target("avx2,f16c"))) __m128i bfF32ToF16Exact_(
    __m256 v, __m128i vCanonNan) {
  __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
  __m256 nanMaskF = _mm256_cmp_ps(v, v, _CMP_UNORD_Q);
  if (__builtin_expect(_mm256_movemask_ps(nanMaskF) != 0, 0)) {
    __m256i nan32 = _mm256_castps_si256(nanMaskF);
    __m128i nanLo = _mm256_castsi256_si128(nan32);
    __m128i nanHi = _mm256_extracti128_si256(nan32, 1);
    __m128i nan16 = _mm_packs_epi32(nanLo, nanHi);
    h = _mm_blendv_epi8(h, vCanonNan, nan16);
  }
  return h;
}

static __attribute__((target("avx2,f16c"))) void addContigRangeAvx2F16_(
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
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i), bfF32ToF16Exact_(_mm256_add_ps(vx0, vy0), vCanonNan));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i + 8), bfF32ToF16Exact_(_mm256_add_ps(vx1, vy1), vCanonNan));
  }
  for (; i + 8 <= stop; i += 8) {
    __m256 vx = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i)));
    __m256 vy = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i), bfF32ToF16Exact_(_mm256_add_ps(vx, vy), vCanonNan));
  }
  for (; i < stop; ++i) z[i] = x[i] + y[i];
}

static __attribute__((target("avx2,f16c"))) void subContigRangeAvx2F16_(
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
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i), bfF32ToF16Exact_(_mm256_sub_ps(vx0, vy0), vCanonNan));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i + 8), bfF32ToF16Exact_(_mm256_sub_ps(vx1, vy1), vCanonNan));
  }
  for (; i + 8 <= stop; i += 8) {
    __m256 vx = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i)));
    __m256 vy = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i), bfF32ToF16Exact_(_mm256_sub_ps(vx, vy), vCanonNan));
  }
  for (; i < stop; ++i) z[i] = x[i] - y[i];
}

static __attribute__((target("avx2,f16c"))) void mulContigRangeAvx2F16_(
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
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i), bfF32ToF16Exact_(_mm256_mul_ps(vx0, vy0), vCanonNan));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i + 8), bfF32ToF16Exact_(_mm256_mul_ps(vx1, vy1), vCanonNan));
  }
  for (; i + 8 <= stop; i += 8) {
    __m256 vx = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i)));
    __m256 vy = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i), bfF32ToF16Exact_(_mm256_mul_ps(vx, vy), vCanonNan));
  }
  for (; i < stop; ++i) z[i] = x[i] * y[i];
}

static __attribute__((target("avx2,f16c"))) void divContigRangeAvx2F16_(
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
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i), bfF32ToF16Exact_(_mm256_div_ps(vx0, vy0), vCanonNan));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i + 8), bfF32ToF16Exact_(_mm256_div_ps(vx1, vy1), vCanonNan));
  }
  for (; i + 8 <= stop; i += 8) {
    __m256 vx = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + i)));
    __m256 vy = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(zb + i), bfF32ToF16Exact_(_mm256_div_ps(vx, vy), vCanonNan));
  }
  for (; i < stop; ++i) z[i] = sd::math::sd_quotient<float16>(x[i], y[i]);
}

static __attribute__((target("avx2,f16c"))) void add1DLastRangeAvx2F16_(
    const float16* x, const float16* y, float16* z, sd::LongType startRow, sd::LongType stopRow, sd::LongType lastDim) {
  const auto* xb = reinterpret_cast<const uint16_t*>(x);
  const auto* yb = reinterpret_cast<const uint16_t*>(y);
  auto* zb = reinterpret_cast<uint16_t*>(z);
  const __m128i vCanonNan = _mm_set1_epi16(static_cast<short>(0x7fff));
  for (sd::LongType row = startRow; row < stopRow; ++row) {
    const uint16_t* xRowB = xb + row * lastDim;
    uint16_t* zRowB = zb + row * lastDim;
    const float16* xRow = x + row * lastDim;
    float16* zRow = z + row * lastDim;
    sd::LongType i = 0;
    for (; i + 16 <= lastDim; i += 16) {
      __m256 vx0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xRowB + i)));
      __m256 vy0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i)));
      __m256 vx1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xRowB + i + 8)));
      __m256 vy1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i + 8)));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(zRowB + i), bfF32ToF16Exact_(_mm256_add_ps(vx0, vy0), vCanonNan));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(zRowB + i + 8), bfF32ToF16Exact_(_mm256_add_ps(vx1, vy1), vCanonNan));
    }
    for (; i + 8 <= lastDim; i += 8) {
      __m256 vx = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xRowB + i)));
      __m256 vy = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i)));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(zRowB + i), bfF32ToF16Exact_(_mm256_add_ps(vx, vy), vCanonNan));
    }
    for (; i < lastDim; ++i) zRow[i] = xRow[i] + y[i];
  }
}

static __attribute__((target("avx2,f16c"))) void mul1DLastRangeAvx2F16_(
    const float16* x, const float16* y, float16* z, sd::LongType startRow, sd::LongType stopRow, sd::LongType lastDim) {
  const auto* xb = reinterpret_cast<const uint16_t*>(x);
  const auto* yb = reinterpret_cast<const uint16_t*>(y);
  auto* zb = reinterpret_cast<uint16_t*>(z);
  const __m128i vCanonNan = _mm_set1_epi16(static_cast<short>(0x7fff));
  for (sd::LongType row = startRow; row < stopRow; ++row) {
    const uint16_t* xRowB = xb + row * lastDim;
    uint16_t* zRowB = zb + row * lastDim;
    const float16* xRow = x + row * lastDim;
    float16* zRow = z + row * lastDim;
    sd::LongType i = 0;
    for (; i + 16 <= lastDim; i += 16) {
      __m256 vx0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xRowB + i)));
      __m256 vy0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i)));
      __m256 vx1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xRowB + i + 8)));
      __m256 vy1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i + 8)));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(zRowB + i), bfF32ToF16Exact_(_mm256_mul_ps(vx0, vy0), vCanonNan));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(zRowB + i + 8), bfF32ToF16Exact_(_mm256_mul_ps(vx1, vy1), vCanonNan));
    }
    for (; i + 8 <= lastDim; i += 8) {
      __m256 vx = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xRowB + i)));
      __m256 vy = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + i)));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(zRowB + i), bfF32ToF16Exact_(_mm256_mul_ps(vx, vy), vCanonNan));
    }
    for (; i < lastDim; ++i) zRow[i] = xRow[i] * y[i];
  }
}

static __attribute__((target("avx2,f16c"))) void addRowBroadcastRangeAvx2F16_(
    const float16* x, const float16* y, float16* z, sd::LongType startRow, sd::LongType stopRow, sd::LongType lastDim) {
  const auto* xb = reinterpret_cast<const uint16_t*>(x);
  auto* zb = reinterpret_cast<uint16_t*>(z);
  const __m128i vCanonNan = _mm_set1_epi16(static_cast<short>(0x7fff));
  for (sd::LongType row = startRow; row < stopRow; ++row) {
    const uint16_t* xRowB = xb + row * lastDim;
    uint16_t* zRowB = zb + row * lastDim;
    const float16* xRow = x + row * lastDim;
    float16* zRow = z + row * lastDim;
    const float16 yr = y[row];
    const __m256 vy = _mm256_set1_ps(static_cast<float>(yr));
    sd::LongType i = 0;
    for (; i + 16 <= lastDim; i += 16) {
      __m256 vx0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xRowB + i)));
      __m256 vx1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xRowB + i + 8)));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(zRowB + i), bfF32ToF16Exact_(_mm256_add_ps(vx0, vy), vCanonNan));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(zRowB + i + 8), bfF32ToF16Exact_(_mm256_add_ps(vx1, vy), vCanonNan));
    }
    for (; i + 8 <= lastDim; i += 8) {
      __m256 vx = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xRowB + i)));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(zRowB + i), bfF32ToF16Exact_(_mm256_add_ps(vx, vy), vCanonNan));
    }
    for (; i < lastDim; ++i) zRow[i] = xRow[i] + yr;
  }
}

static __attribute__((target("avx2,f16c"))) void subRowBroadcastRangeAvx2F16_(
    const float16* x, const float16* y, float16* z, sd::LongType startRow, sd::LongType stopRow, sd::LongType lastDim) {
  const auto* xb = reinterpret_cast<const uint16_t*>(x);
  auto* zb = reinterpret_cast<uint16_t*>(z);
  const __m128i vCanonNan = _mm_set1_epi16(static_cast<short>(0x7fff));
  for (sd::LongType row = startRow; row < stopRow; ++row) {
    const uint16_t* xRowB = xb + row * lastDim;
    uint16_t* zRowB = zb + row * lastDim;
    const float16* xRow = x + row * lastDim;
    float16* zRow = z + row * lastDim;
    const float16 yr = y[row];
    const __m256 vy = _mm256_set1_ps(static_cast<float>(yr));
    sd::LongType i = 0;
    for (; i + 16 <= lastDim; i += 16) {
      __m256 vx0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xRowB + i)));
      __m256 vx1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xRowB + i + 8)));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(zRowB + i), bfF32ToF16Exact_(_mm256_sub_ps(vx0, vy), vCanonNan));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(zRowB + i + 8), bfF32ToF16Exact_(_mm256_sub_ps(vx1, vy), vCanonNan));
    }
    for (; i + 8 <= lastDim; i += 8) {
      __m256 vx = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xRowB + i)));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(zRowB + i), bfF32ToF16Exact_(_mm256_sub_ps(vx, vy), vCanonNan));
    }
    for (; i < lastDim; ++i) zRow[i] = xRow[i] - yr;
  }
}

static __attribute__((target("avx2,f16c"))) void mulRowBroadcastRangeAvx2F16_(
    const float16* x, const float16* y, float16* z, sd::LongType startRow, sd::LongType stopRow, sd::LongType lastDim) {
  const auto* xb = reinterpret_cast<const uint16_t*>(x);
  auto* zb = reinterpret_cast<uint16_t*>(z);
  const __m128i vCanonNan = _mm_set1_epi16(static_cast<short>(0x7fff));
  for (sd::LongType row = startRow; row < stopRow; ++row) {
    const uint16_t* xRowB = xb + row * lastDim;
    uint16_t* zRowB = zb + row * lastDim;
    const float16* xRow = x + row * lastDim;
    float16* zRow = z + row * lastDim;
    const float16 yr = y[row];
    const __m256 vy = _mm256_set1_ps(static_cast<float>(yr));
    sd::LongType i = 0;
    for (; i + 16 <= lastDim; i += 16) {
      __m256 vx0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xRowB + i)));
      __m256 vx1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xRowB + i + 8)));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(zRowB + i), bfF32ToF16Exact_(_mm256_mul_ps(vx0, vy), vCanonNan));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(zRowB + i + 8), bfF32ToF16Exact_(_mm256_mul_ps(vx1, vy), vCanonNan));
    }
    for (; i + 8 <= lastDim; i += 8) {
      __m256 vx = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xRowB + i)));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(zRowB + i), bfF32ToF16Exact_(_mm256_mul_ps(vx, vy), vCanonNan));
    }
    for (; i < lastDim; ++i) zRow[i] = xRow[i] * yr;
  }
}

static __attribute__((target("avx2,f16c"))) void divRowBroadcastRangeAvx2F16_(
    const float16* x, const float16* y, float16* z, sd::LongType startRow, sd::LongType stopRow, sd::LongType lastDim) {
  const auto* xb = reinterpret_cast<const uint16_t*>(x);
  auto* zb = reinterpret_cast<uint16_t*>(z);
  const __m128i vCanonNan = _mm_set1_epi16(static_cast<short>(0x7fff));
  for (sd::LongType row = startRow; row < stopRow; ++row) {
    const uint16_t* xRowB = xb + row * lastDim;
    uint16_t* zRowB = zb + row * lastDim;
    const float16* xRow = x + row * lastDim;
    float16* zRow = z + row * lastDim;
    const float16 yr = y[row];
    const __m256 vy = _mm256_set1_ps(static_cast<float>(yr));
    sd::LongType i = 0;
    for (; i + 16 <= lastDim; i += 16) {
      __m256 vx0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xRowB + i)));
      __m256 vx1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xRowB + i + 8)));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(zRowB + i), bfF32ToF16Exact_(_mm256_div_ps(vx0, vy), vCanonNan));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(zRowB + i + 8), bfF32ToF16Exact_(_mm256_div_ps(vx1, vy), vCanonNan));
    }
    for (; i + 8 <= lastDim; i += 8) {
      __m256 vx = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xRowB + i)));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(zRowB + i), bfF32ToF16Exact_(_mm256_div_ps(vx, vy), vCanonNan));
    }
    for (; i < lastDim; ++i) zRow[i] = sd::math::sd_quotient<float16>(xRow[i], yr);
  }
}

static __attribute__((target("avx2"))) void addContigRangeAvx2F32_(
    const float* x, const float* y, float* z, sd::LongType start, sd::LongType stop) {
  sd::LongType i = start;
  for (; i + 32 <= stop; i += 32) {
    _mm256_storeu_ps(z + i, _mm256_add_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    _mm256_storeu_ps(z + i + 8, _mm256_add_ps(_mm256_loadu_ps(x + i + 8), _mm256_loadu_ps(y + i + 8)));
    _mm256_storeu_ps(z + i + 16, _mm256_add_ps(_mm256_loadu_ps(x + i + 16), _mm256_loadu_ps(y + i + 16)));
    _mm256_storeu_ps(z + i + 24, _mm256_add_ps(_mm256_loadu_ps(x + i + 24), _mm256_loadu_ps(y + i + 24)));
  }
  for (; i + 8 <= stop; i += 8) {
    _mm256_storeu_ps(z + i, _mm256_add_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
  }
  for (; i < stop; ++i) z[i] = x[i] + y[i];
}

static __attribute__((target("avx2"))) void subContigRangeAvx2F32_(
    const float* x, const float* y, float* z, sd::LongType start, sd::LongType stop) {
  sd::LongType i = start;
  for (; i + 32 <= stop; i += 32) {
    _mm256_storeu_ps(z + i, _mm256_sub_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    _mm256_storeu_ps(z + i + 8, _mm256_sub_ps(_mm256_loadu_ps(x + i + 8), _mm256_loadu_ps(y + i + 8)));
    _mm256_storeu_ps(z + i + 16, _mm256_sub_ps(_mm256_loadu_ps(x + i + 16), _mm256_loadu_ps(y + i + 16)));
    _mm256_storeu_ps(z + i + 24, _mm256_sub_ps(_mm256_loadu_ps(x + i + 24), _mm256_loadu_ps(y + i + 24)));
  }
  for (; i + 8 <= stop; i += 8) {
    _mm256_storeu_ps(z + i, _mm256_sub_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
  }
  for (; i < stop; ++i) z[i] = x[i] - y[i];
}

static __attribute__((target("avx2"))) void mulContigRangeAvx2F32_(
    const float* x, const float* y, float* z, sd::LongType start, sd::LongType stop) {
  sd::LongType i = start;
  for (; i + 32 <= stop; i += 32) {
    _mm256_storeu_ps(z + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    _mm256_storeu_ps(z + i + 8, _mm256_mul_ps(_mm256_loadu_ps(x + i + 8), _mm256_loadu_ps(y + i + 8)));
    _mm256_storeu_ps(z + i + 16, _mm256_mul_ps(_mm256_loadu_ps(x + i + 16), _mm256_loadu_ps(y + i + 16)));
    _mm256_storeu_ps(z + i + 24, _mm256_mul_ps(_mm256_loadu_ps(x + i + 24), _mm256_loadu_ps(y + i + 24)));
  }
  for (; i + 8 <= stop; i += 8) {
    _mm256_storeu_ps(z + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
  }
  for (; i < stop; ++i) z[i] = x[i] * y[i];
}

static __attribute__((target("avx2"))) void add1DLastRangeAvx2F32_(
    const float* x, const float* y, float* z, sd::LongType startRow, sd::LongType stopRow, sd::LongType lastDim) {
  for (sd::LongType row = startRow; row < stopRow; ++row) {
    const float* xRow = x + row * lastDim;
    float* zRow = z + row * lastDim;
    sd::LongType i = 0;
    for (; i + 32 <= lastDim; i += 32) {
      _mm256_storeu_ps(zRow + i, _mm256_add_ps(_mm256_loadu_ps(xRow + i), _mm256_loadu_ps(y + i)));
      _mm256_storeu_ps(zRow + i + 8, _mm256_add_ps(_mm256_loadu_ps(xRow + i + 8), _mm256_loadu_ps(y + i + 8)));
      _mm256_storeu_ps(zRow + i + 16, _mm256_add_ps(_mm256_loadu_ps(xRow + i + 16), _mm256_loadu_ps(y + i + 16)));
      _mm256_storeu_ps(zRow + i + 24, _mm256_add_ps(_mm256_loadu_ps(xRow + i + 24), _mm256_loadu_ps(y + i + 24)));
    }
    for (; i + 8 <= lastDim; i += 8) {
      _mm256_storeu_ps(zRow + i, _mm256_add_ps(_mm256_loadu_ps(xRow + i), _mm256_loadu_ps(y + i)));
    }
    for (; i < lastDim; ++i) zRow[i] = xRow[i] + y[i];
  }
}

static __attribute__((target("avx2"))) void sub1DLastRangeAvx2F32_(
    const float* x, const float* y, float* z, sd::LongType startRow, sd::LongType stopRow, sd::LongType lastDim) {
  for (sd::LongType row = startRow; row < stopRow; ++row) {
    const float* xRow = x + row * lastDim;
    float* zRow = z + row * lastDim;
    sd::LongType i = 0;
    for (; i + 32 <= lastDim; i += 32) {
      _mm256_storeu_ps(zRow + i, _mm256_sub_ps(_mm256_loadu_ps(xRow + i), _mm256_loadu_ps(y + i)));
      _mm256_storeu_ps(zRow + i + 8, _mm256_sub_ps(_mm256_loadu_ps(xRow + i + 8), _mm256_loadu_ps(y + i + 8)));
      _mm256_storeu_ps(zRow + i + 16, _mm256_sub_ps(_mm256_loadu_ps(xRow + i + 16), _mm256_loadu_ps(y + i + 16)));
      _mm256_storeu_ps(zRow + i + 24, _mm256_sub_ps(_mm256_loadu_ps(xRow + i + 24), _mm256_loadu_ps(y + i + 24)));
    }
    for (; i + 8 <= lastDim; i += 8) {
      _mm256_storeu_ps(zRow + i, _mm256_sub_ps(_mm256_loadu_ps(xRow + i), _mm256_loadu_ps(y + i)));
    }
    for (; i < lastDim; ++i) zRow[i] = xRow[i] - y[i];
  }
}

static __attribute__((target("avx2"))) void mul1DLastRangeAvx2F32_(
    const float* x, const float* y, float* z, sd::LongType startRow, sd::LongType stopRow, sd::LongType lastDim) {
  for (sd::LongType row = startRow; row < stopRow; ++row) {
    const float* xRow = x + row * lastDim;
    float* zRow = z + row * lastDim;
    sd::LongType i = 0;
    for (; i + 32 <= lastDim; i += 32) {
      _mm256_storeu_ps(zRow + i, _mm256_mul_ps(_mm256_loadu_ps(xRow + i), _mm256_loadu_ps(y + i)));
      _mm256_storeu_ps(zRow + i + 8, _mm256_mul_ps(_mm256_loadu_ps(xRow + i + 8), _mm256_loadu_ps(y + i + 8)));
      _mm256_storeu_ps(zRow + i + 16, _mm256_mul_ps(_mm256_loadu_ps(xRow + i + 16), _mm256_loadu_ps(y + i + 16)));
      _mm256_storeu_ps(zRow + i + 24, _mm256_mul_ps(_mm256_loadu_ps(xRow + i + 24), _mm256_loadu_ps(y + i + 24)));
    }
    for (; i + 8 <= lastDim; i += 8) {
      _mm256_storeu_ps(zRow + i, _mm256_mul_ps(_mm256_loadu_ps(xRow + i), _mm256_loadu_ps(y + i)));
    }
    for (; i < lastDim; ++i) zRow[i] = xRow[i] * y[i];
  }
}

static __attribute__((target("avx2"))) void div1DLastRangeAvx2F32_(
    const float* x, const float* y, float* z, sd::LongType startRow, sd::LongType stopRow, sd::LongType lastDim) {
  for (sd::LongType row = startRow; row < stopRow; ++row) {
    const float* xRow = x + row * lastDim;
    float* zRow = z + row * lastDim;
    sd::LongType i = 0;
    for (; i + 32 <= lastDim; i += 32) {
      _mm256_storeu_ps(zRow + i, _mm256_div_ps(_mm256_loadu_ps(xRow + i), _mm256_loadu_ps(y + i)));
      _mm256_storeu_ps(zRow + i + 8, _mm256_div_ps(_mm256_loadu_ps(xRow + i + 8), _mm256_loadu_ps(y + i + 8)));
      _mm256_storeu_ps(zRow + i + 16, _mm256_div_ps(_mm256_loadu_ps(xRow + i + 16), _mm256_loadu_ps(y + i + 16)));
      _mm256_storeu_ps(zRow + i + 24, _mm256_div_ps(_mm256_loadu_ps(xRow + i + 24), _mm256_loadu_ps(y + i + 24)));
    }
    for (; i + 8 <= lastDim; i += 8) {
      _mm256_storeu_ps(zRow + i, _mm256_div_ps(_mm256_loadu_ps(xRow + i), _mm256_loadu_ps(y + i)));
    }
    for (; i < lastDim; ++i) zRow[i] = xRow[i] / y[i];
  }
}

static __attribute__((target("avx2"))) void divContigRangeAvx2F32_(
    const float* x, const float* y, float* z, sd::LongType start, sd::LongType stop) {
  sd::LongType i = start;
  for (; i + 32 <= stop; i += 32) {
    _mm256_storeu_ps(z + i, _mm256_div_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    _mm256_storeu_ps(z + i + 8, _mm256_div_ps(_mm256_loadu_ps(x + i + 8), _mm256_loadu_ps(y + i + 8)));
    _mm256_storeu_ps(z + i + 16, _mm256_div_ps(_mm256_loadu_ps(x + i + 16), _mm256_loadu_ps(y + i + 16)));
    _mm256_storeu_ps(z + i + 24, _mm256_div_ps(_mm256_loadu_ps(x + i + 24), _mm256_loadu_ps(y + i + 24)));
  }
  for (; i + 8 <= stop; i += 8) {
    _mm256_storeu_ps(z + i, _mm256_div_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
  }
  for (; i < stop; ++i) z[i] = x[i] / y[i];
}

static __attribute__((target("avx2"))) void addRowBroadcastRangeAvx2F32_(
    const float* x, const float* y, float* z, sd::LongType startRow, sd::LongType stopRow, sd::LongType lastDim) {
  for (sd::LongType row = startRow; row < stopRow; ++row) {
    const float* xRow = x + row * lastDim;
    float* zRow = z + row * lastDim;
    const float yr = y[row];
    const __m256 vy = _mm256_set1_ps(yr);
    sd::LongType i = 0;
    for (; i + 32 <= lastDim; i += 32) {
      _mm256_storeu_ps(zRow + i, _mm256_add_ps(_mm256_loadu_ps(xRow + i), vy));
      _mm256_storeu_ps(zRow + i + 8, _mm256_add_ps(_mm256_loadu_ps(xRow + i + 8), vy));
      _mm256_storeu_ps(zRow + i + 16, _mm256_add_ps(_mm256_loadu_ps(xRow + i + 16), vy));
      _mm256_storeu_ps(zRow + i + 24, _mm256_add_ps(_mm256_loadu_ps(xRow + i + 24), vy));
    }
    for (; i + 8 <= lastDim; i += 8) {
      _mm256_storeu_ps(zRow + i, _mm256_add_ps(_mm256_loadu_ps(xRow + i), vy));
    }
    for (; i < lastDim; ++i) zRow[i] = xRow[i] + yr;
  }
}

static __attribute__((target("avx2"))) void subRowBroadcastRangeAvx2F32_(
    const float* x, const float* y, float* z, sd::LongType startRow, sd::LongType stopRow, sd::LongType lastDim) {
  for (sd::LongType row = startRow; row < stopRow; ++row) {
    const float* xRow = x + row * lastDim;
    float* zRow = z + row * lastDim;
    const float yr = y[row];
    const __m256 vy = _mm256_set1_ps(yr);
    sd::LongType i = 0;
    for (; i + 32 <= lastDim; i += 32) {
      _mm256_storeu_ps(zRow + i, _mm256_sub_ps(_mm256_loadu_ps(xRow + i), vy));
      _mm256_storeu_ps(zRow + i + 8, _mm256_sub_ps(_mm256_loadu_ps(xRow + i + 8), vy));
      _mm256_storeu_ps(zRow + i + 16, _mm256_sub_ps(_mm256_loadu_ps(xRow + i + 16), vy));
      _mm256_storeu_ps(zRow + i + 24, _mm256_sub_ps(_mm256_loadu_ps(xRow + i + 24), vy));
    }
    for (; i + 8 <= lastDim; i += 8) {
      _mm256_storeu_ps(zRow + i, _mm256_sub_ps(_mm256_loadu_ps(xRow + i), vy));
    }
    for (; i < lastDim; ++i) zRow[i] = xRow[i] - yr;
  }
}

static __attribute__((target("avx2"))) void mulRowBroadcastRangeAvx2F32_(
    const float* x, const float* y, float* z, sd::LongType startRow, sd::LongType stopRow, sd::LongType lastDim) {
  for (sd::LongType row = startRow; row < stopRow; ++row) {
    const float* xRow = x + row * lastDim;
    float* zRow = z + row * lastDim;
    const float yr = y[row];
    const __m256 vy = _mm256_set1_ps(yr);
    sd::LongType i = 0;
    for (; i + 32 <= lastDim; i += 32) {
      _mm256_storeu_ps(zRow + i, _mm256_mul_ps(_mm256_loadu_ps(xRow + i), vy));
      _mm256_storeu_ps(zRow + i + 8, _mm256_mul_ps(_mm256_loadu_ps(xRow + i + 8), vy));
      _mm256_storeu_ps(zRow + i + 16, _mm256_mul_ps(_mm256_loadu_ps(xRow + i + 16), vy));
      _mm256_storeu_ps(zRow + i + 24, _mm256_mul_ps(_mm256_loadu_ps(xRow + i + 24), vy));
    }
    for (; i + 8 <= lastDim; i += 8) {
      _mm256_storeu_ps(zRow + i, _mm256_mul_ps(_mm256_loadu_ps(xRow + i), vy));
    }
    for (; i < lastDim; ++i) zRow[i] = xRow[i] * yr;
  }
}

static __attribute__((target("avx2"))) void divRowBroadcastRangeAvx2F32_(
    const float* x, const float* y, float* z, sd::LongType startRow, sd::LongType stopRow, sd::LongType lastDim) {
  for (sd::LongType row = startRow; row < stopRow; ++row) {
    const float* xRow = x + row * lastDim;
    float* zRow = z + row * lastDim;
    const float yr = y[row];
    const __m256 vy = _mm256_set1_ps(yr);
    sd::LongType i = 0;
    for (; i + 32 <= lastDim; i += 32) {
      _mm256_storeu_ps(zRow + i, _mm256_div_ps(_mm256_loadu_ps(xRow + i), vy));
      _mm256_storeu_ps(zRow + i + 8, _mm256_div_ps(_mm256_loadu_ps(xRow + i + 8), vy));
      _mm256_storeu_ps(zRow + i + 16, _mm256_div_ps(_mm256_loadu_ps(xRow + i + 16), vy));
      _mm256_storeu_ps(zRow + i + 24, _mm256_div_ps(_mm256_loadu_ps(xRow + i + 24), vy));
    }
    for (; i + 8 <= lastDim; i += 8) {
      _mm256_storeu_ps(zRow + i, _mm256_div_ps(_mm256_loadu_ps(xRow + i), vy));
    }
    for (; i < lastDim; ++i) zRow[i] = xRow[i] / yr;
  }
}
static __attribute__((target("avx2"))) void addContigRangeAvx2F32Stream_(
    const float* x, const float* y, float* z, sd::LongType start, sd::LongType stop) {
  sd::LongType i = start;
  while (i < stop && (reinterpret_cast<uintptr_t>(z + i) & 31u) != 0) {
    z[i] = x[i] + y[i];
    ++i;
  }
  for (; i + 32 <= stop; i += 32) {
    _mm256_stream_ps(z + i, _mm256_add_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    _mm256_stream_ps(z + i + 8, _mm256_add_ps(_mm256_loadu_ps(x + i + 8), _mm256_loadu_ps(y + i + 8)));
    _mm256_stream_ps(z + i + 16, _mm256_add_ps(_mm256_loadu_ps(x + i + 16), _mm256_loadu_ps(y + i + 16)));
    _mm256_stream_ps(z + i + 24, _mm256_add_ps(_mm256_loadu_ps(x + i + 24), _mm256_loadu_ps(y + i + 24)));
  }
  for (; i + 8 <= stop; i += 8) {
    _mm256_stream_ps(z + i, _mm256_add_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
  }
  _mm_sfence();
  for (; i < stop; ++i) z[i] = x[i] + y[i];
}

static __attribute__((target("avx2"))) void subContigRangeAvx2F32Stream_(
    const float* x, const float* y, float* z, sd::LongType start, sd::LongType stop) {
  sd::LongType i = start;
  while (i < stop && (reinterpret_cast<uintptr_t>(z + i) & 31u) != 0) {
    z[i] = x[i] - y[i];
    ++i;
  }
  for (; i + 32 <= stop; i += 32) {
    _mm256_stream_ps(z + i, _mm256_sub_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    _mm256_stream_ps(z + i + 8, _mm256_sub_ps(_mm256_loadu_ps(x + i + 8), _mm256_loadu_ps(y + i + 8)));
    _mm256_stream_ps(z + i + 16, _mm256_sub_ps(_mm256_loadu_ps(x + i + 16), _mm256_loadu_ps(y + i + 16)));
    _mm256_stream_ps(z + i + 24, _mm256_sub_ps(_mm256_loadu_ps(x + i + 24), _mm256_loadu_ps(y + i + 24)));
  }
  for (; i + 8 <= stop; i += 8) {
    _mm256_stream_ps(z + i, _mm256_sub_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
  }
  _mm_sfence();
  for (; i < stop; ++i) z[i] = x[i] - y[i];
}

static __attribute__((target("avx2"))) void mulContigRangeAvx2F32Stream_(
    const float* x, const float* y, float* z, sd::LongType start, sd::LongType stop) {
  sd::LongType i = start;
  while (i < stop && (reinterpret_cast<uintptr_t>(z + i) & 31u) != 0) {
    z[i] = x[i] * y[i];
    ++i;
  }
  for (; i + 32 <= stop; i += 32) {
    _mm256_stream_ps(z + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    _mm256_stream_ps(z + i + 8, _mm256_mul_ps(_mm256_loadu_ps(x + i + 8), _mm256_loadu_ps(y + i + 8)));
    _mm256_stream_ps(z + i + 16, _mm256_mul_ps(_mm256_loadu_ps(x + i + 16), _mm256_loadu_ps(y + i + 16)));
    _mm256_stream_ps(z + i + 24, _mm256_mul_ps(_mm256_loadu_ps(x + i + 24), _mm256_loadu_ps(y + i + 24)));
  }
  for (; i + 8 <= stop; i += 8) {
    _mm256_stream_ps(z + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
  }
  _mm_sfence();
  for (; i < stop; ++i) z[i] = x[i] * y[i];
}

static __attribute__((target("avx2"))) void divContigRangeAvx2F32Stream_(
    const float* x, const float* y, float* z, sd::LongType start, sd::LongType stop) {
  sd::LongType i = start;
  while (i < stop && (reinterpret_cast<uintptr_t>(z + i) & 31u) != 0) {
    z[i] = x[i] / y[i];
    ++i;
  }
  for (; i + 32 <= stop; i += 32) {
    _mm256_stream_ps(z + i, _mm256_div_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    _mm256_stream_ps(z + i + 8, _mm256_div_ps(_mm256_loadu_ps(x + i + 8), _mm256_loadu_ps(y + i + 8)));
    _mm256_stream_ps(z + i + 16, _mm256_div_ps(_mm256_loadu_ps(x + i + 16), _mm256_loadu_ps(y + i + 16)));
    _mm256_stream_ps(z + i + 24, _mm256_div_ps(_mm256_loadu_ps(x + i + 24), _mm256_loadu_ps(y + i + 24)));
  }
  for (; i + 8 <= stop; i += 8) {
    _mm256_stream_ps(z + i, _mm256_div_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
  }
  _mm_sfence();
  for (; i < stop; ++i) z[i] = x[i] / y[i];
}
#elif defined(__aarch64__)
static void addContigRangeNeonF32_(const float* x, const float* y, float* z, sd::LongType start, sd::LongType stop) {
  sd::LongType i = start;
  for (; i + 16 <= stop; i += 16) {
    __builtin_prefetch(x + i + 64, 0, 0);
    __builtin_prefetch(y + i + 64, 0, 0);
    float32x4_t a0 = vld1q_f32(x + i + 0);
    float32x4_t b0 = vld1q_f32(y + i + 0);
    float32x4_t a1 = vld1q_f32(x + i + 4);
    float32x4_t b1 = vld1q_f32(y + i + 4);
    float32x4_t a2 = vld1q_f32(x + i + 8);
    float32x4_t b2 = vld1q_f32(y + i + 8);
    float32x4_t a3 = vld1q_f32(x + i + 12);
    float32x4_t b3 = vld1q_f32(y + i + 12);
    vst1q_f32(z + i + 0, vaddq_f32(a0, b0));
    vst1q_f32(z + i + 4, vaddq_f32(a1, b1));
    vst1q_f32(z + i + 8, vaddq_f32(a2, b2));
    vst1q_f32(z + i + 12, vaddq_f32(a3, b3));
  }
  for (; i + 4 <= stop; i += 4) {
    vst1q_f32(z + i, vaddq_f32(vld1q_f32(x + i), vld1q_f32(y + i)));
  }
  for (; i < stop; ++i) z[i] = x[i] + y[i];
}

static void subContigRangeNeonF32_(const float* x, const float* y, float* z, sd::LongType start, sd::LongType stop) {
  sd::LongType i = start;
  for (; i + 16 <= stop; i += 16) {
    __builtin_prefetch(x + i + 64, 0, 0);
    __builtin_prefetch(y + i + 64, 0, 0);
    float32x4_t a0 = vld1q_f32(x + i + 0);
    float32x4_t b0 = vld1q_f32(y + i + 0);
    float32x4_t a1 = vld1q_f32(x + i + 4);
    float32x4_t b1 = vld1q_f32(y + i + 4);
    float32x4_t a2 = vld1q_f32(x + i + 8);
    float32x4_t b2 = vld1q_f32(y + i + 8);
    float32x4_t a3 = vld1q_f32(x + i + 12);
    float32x4_t b3 = vld1q_f32(y + i + 12);
    vst1q_f32(z + i + 0, vsubq_f32(a0, b0));
    vst1q_f32(z + i + 4, vsubq_f32(a1, b1));
    vst1q_f32(z + i + 8, vsubq_f32(a2, b2));
    vst1q_f32(z + i + 12, vsubq_f32(a3, b3));
  }
  for (; i + 4 <= stop; i += 4) {
    vst1q_f32(z + i, vsubq_f32(vld1q_f32(x + i), vld1q_f32(y + i)));
  }
  for (; i < stop; ++i) z[i] = x[i] - y[i];
}

static void mulContigRangeNeonF32_(const float* x, const float* y, float* z, sd::LongType start, sd::LongType stop) {
  sd::LongType i = start;
  for (; i + 16 <= stop; i += 16) {
    __builtin_prefetch(x + i + 64, 0, 0);
    __builtin_prefetch(y + i + 64, 0, 0);
    float32x4_t a0 = vld1q_f32(x + i + 0);
    float32x4_t b0 = vld1q_f32(y + i + 0);
    float32x4_t a1 = vld1q_f32(x + i + 4);
    float32x4_t b1 = vld1q_f32(y + i + 4);
    float32x4_t a2 = vld1q_f32(x + i + 8);
    float32x4_t b2 = vld1q_f32(y + i + 8);
    float32x4_t a3 = vld1q_f32(x + i + 12);
    float32x4_t b3 = vld1q_f32(y + i + 12);
    vst1q_f32(z + i + 0, vmulq_f32(a0, b0));
    vst1q_f32(z + i + 4, vmulq_f32(a1, b1));
    vst1q_f32(z + i + 8, vmulq_f32(a2, b2));
    vst1q_f32(z + i + 12, vmulq_f32(a3, b3));
  }
  for (; i + 4 <= stop; i += 4) {
    vst1q_f32(z + i, vmulq_f32(vld1q_f32(x + i), vld1q_f32(y + i)));
  }
  for (; i < stop; ++i) z[i] = x[i] * y[i];
}

static void divContigRangeNeonF32_(const float* x, const float* y, float* z, sd::LongType start, sd::LongType stop) {
  sd::LongType i = start;
  for (; i + 16 <= stop; i += 16) {
    __builtin_prefetch(x + i + 64, 0, 0);
    __builtin_prefetch(y + i + 64, 0, 0);
    float32x4_t a0 = vld1q_f32(x + i + 0);
    float32x4_t b0 = vld1q_f32(y + i + 0);
    float32x4_t a1 = vld1q_f32(x + i + 4);
    float32x4_t b1 = vld1q_f32(y + i + 4);
    float32x4_t a2 = vld1q_f32(x + i + 8);
    float32x4_t b2 = vld1q_f32(y + i + 8);
    float32x4_t a3 = vld1q_f32(x + i + 12);
    float32x4_t b3 = vld1q_f32(y + i + 12);
    vst1q_f32(z + i + 0, vdivq_f32(a0, b0));
    vst1q_f32(z + i + 4, vdivq_f32(a1, b1));
    vst1q_f32(z + i + 8, vdivq_f32(a2, b2));
    vst1q_f32(z + i + 12, vdivq_f32(a3, b3));
  }
  for (; i + 4 <= stop; i += 4) {
    vst1q_f32(z + i, vdivq_f32(vld1q_f32(x + i), vld1q_f32(y + i)));
  }
  for (; i < stop; ++i) z[i] = x[i] / y[i];
}

static void add1DLastRangeNeonF32_(
    const float* x, const float* y, float* z, sd::LongType startRow, sd::LongType stopRow, sd::LongType lastDim) {
  for (sd::LongType row = startRow; row < stopRow; ++row) {
    const float* xRow = x + row * lastDim;
    float* zRow = z + row * lastDim;
    sd::LongType i = 0;
    for (; i + 16 <= lastDim; i += 16) {
      vst1q_f32(zRow + i + 0, vaddq_f32(vld1q_f32(xRow + i + 0), vld1q_f32(y + i + 0)));
      vst1q_f32(zRow + i + 4, vaddq_f32(vld1q_f32(xRow + i + 4), vld1q_f32(y + i + 4)));
      vst1q_f32(zRow + i + 8, vaddq_f32(vld1q_f32(xRow + i + 8), vld1q_f32(y + i + 8)));
      vst1q_f32(zRow + i + 12, vaddq_f32(vld1q_f32(xRow + i + 12), vld1q_f32(y + i + 12)));
    }
    for (; i + 4 <= lastDim; i += 4) {
      vst1q_f32(zRow + i, vaddq_f32(vld1q_f32(xRow + i), vld1q_f32(y + i)));
    }
    for (; i < lastDim; ++i) zRow[i] = xRow[i] + y[i];
  }
}

static void sub1DLastRangeNeonF32_(
    const float* x, const float* y, float* z, sd::LongType startRow, sd::LongType stopRow, sd::LongType lastDim) {
  for (sd::LongType row = startRow; row < stopRow; ++row) {
    const float* xRow = x + row * lastDim;
    float* zRow = z + row * lastDim;
    sd::LongType i = 0;
    for (; i + 16 <= lastDim; i += 16) {
      vst1q_f32(zRow + i + 0, vsubq_f32(vld1q_f32(xRow + i + 0), vld1q_f32(y + i + 0)));
      vst1q_f32(zRow + i + 4, vsubq_f32(vld1q_f32(xRow + i + 4), vld1q_f32(y + i + 4)));
      vst1q_f32(zRow + i + 8, vsubq_f32(vld1q_f32(xRow + i + 8), vld1q_f32(y + i + 8)));
      vst1q_f32(zRow + i + 12, vsubq_f32(vld1q_f32(xRow + i + 12), vld1q_f32(y + i + 12)));
    }
    for (; i + 4 <= lastDim; i += 4) {
      vst1q_f32(zRow + i, vsubq_f32(vld1q_f32(xRow + i), vld1q_f32(y + i)));
    }
    for (; i < lastDim; ++i) zRow[i] = xRow[i] - y[i];
  }
}

static void mul1DLastRangeNeonF32_(
    const float* x, const float* y, float* z, sd::LongType startRow, sd::LongType stopRow, sd::LongType lastDim) {
  for (sd::LongType row = startRow; row < stopRow; ++row) {
    const float* xRow = x + row * lastDim;
    float* zRow = z + row * lastDim;
    sd::LongType i = 0;
    for (; i + 16 <= lastDim; i += 16) {
      vst1q_f32(zRow + i + 0, vmulq_f32(vld1q_f32(xRow + i + 0), vld1q_f32(y + i + 0)));
      vst1q_f32(zRow + i + 4, vmulq_f32(vld1q_f32(xRow + i + 4), vld1q_f32(y + i + 4)));
      vst1q_f32(zRow + i + 8, vmulq_f32(vld1q_f32(xRow + i + 8), vld1q_f32(y + i + 8)));
      vst1q_f32(zRow + i + 12, vmulq_f32(vld1q_f32(xRow + i + 12), vld1q_f32(y + i + 12)));
    }
    for (; i + 4 <= lastDim; i += 4) {
      vst1q_f32(zRow + i, vmulq_f32(vld1q_f32(xRow + i), vld1q_f32(y + i)));
    }
    for (; i < lastDim; ++i) zRow[i] = xRow[i] * y[i];
  }
}

static void div1DLastRangeNeonF32_(
    const float* x, const float* y, float* z, sd::LongType startRow, sd::LongType stopRow, sd::LongType lastDim) {
  for (sd::LongType row = startRow; row < stopRow; ++row) {
    const float* xRow = x + row * lastDim;
    float* zRow = z + row * lastDim;
    sd::LongType i = 0;
    for (; i + 16 <= lastDim; i += 16) {
      vst1q_f32(zRow + i + 0, vdivq_f32(vld1q_f32(xRow + i + 0), vld1q_f32(y + i + 0)));
      vst1q_f32(zRow + i + 4, vdivq_f32(vld1q_f32(xRow + i + 4), vld1q_f32(y + i + 4)));
      vst1q_f32(zRow + i + 8, vdivq_f32(vld1q_f32(xRow + i + 8), vld1q_f32(y + i + 8)));
      vst1q_f32(zRow + i + 12, vdivq_f32(vld1q_f32(xRow + i + 12), vld1q_f32(y + i + 12)));
    }
    for (; i + 4 <= lastDim; i += 4) {
      vst1q_f32(zRow + i, vdivq_f32(vld1q_f32(xRow + i), vld1q_f32(y + i)));
    }
    for (; i < lastDim; ++i) zRow[i] = xRow[i] / y[i];
  }
}

static void addRowBroadcastRangeNeonF32_(
    const float* x, const float* y, float* z, sd::LongType startRow, sd::LongType stopRow, sd::LongType lastDim) {
  for (sd::LongType row = startRow; row < stopRow; ++row) {
    const float* xRow = x + row * lastDim;
    float* zRow = z + row * lastDim;
    const float yr = y[row];
    const float32x4_t vy = vdupq_n_f32(yr);
    sd::LongType i = 0;
    for (; i + 16 <= lastDim; i += 16) {
      __builtin_prefetch(xRow + i + 64, 0, 0);
      vst1q_f32(zRow + i + 0, vaddq_f32(vld1q_f32(xRow + i + 0), vy));
      vst1q_f32(zRow + i + 4, vaddq_f32(vld1q_f32(xRow + i + 4), vy));
      vst1q_f32(zRow + i + 8, vaddq_f32(vld1q_f32(xRow + i + 8), vy));
      vst1q_f32(zRow + i + 12, vaddq_f32(vld1q_f32(xRow + i + 12), vy));
    }
    for (; i + 4 <= lastDim; i += 4) {
      vst1q_f32(zRow + i, vaddq_f32(vld1q_f32(xRow + i), vy));
    }
    for (; i < lastDim; ++i) zRow[i] = xRow[i] + yr;
  }
}

static void subRowBroadcastRangeNeonF32_(
    const float* x, const float* y, float* z, sd::LongType startRow, sd::LongType stopRow, sd::LongType lastDim) {
  for (sd::LongType row = startRow; row < stopRow; ++row) {
    const float* xRow = x + row * lastDim;
    float* zRow = z + row * lastDim;
    const float yr = y[row];
    const float32x4_t vy = vdupq_n_f32(yr);
    sd::LongType i = 0;
    for (; i + 16 <= lastDim; i += 16) {
      __builtin_prefetch(xRow + i + 64, 0, 0);
      vst1q_f32(zRow + i + 0, vsubq_f32(vld1q_f32(xRow + i + 0), vy));
      vst1q_f32(zRow + i + 4, vsubq_f32(vld1q_f32(xRow + i + 4), vy));
      vst1q_f32(zRow + i + 8, vsubq_f32(vld1q_f32(xRow + i + 8), vy));
      vst1q_f32(zRow + i + 12, vsubq_f32(vld1q_f32(xRow + i + 12), vy));
    }
    for (; i + 4 <= lastDim; i += 4) {
      vst1q_f32(zRow + i, vsubq_f32(vld1q_f32(xRow + i), vy));
    }
    for (; i < lastDim; ++i) zRow[i] = xRow[i] - yr;
  }
}

static void mulRowBroadcastRangeNeonF32_(
    const float* x, const float* y, float* z, sd::LongType startRow, sd::LongType stopRow, sd::LongType lastDim) {
  for (sd::LongType row = startRow; row < stopRow; ++row) {
    const float* xRow = x + row * lastDim;
    float* zRow = z + row * lastDim;
    const float yr = y[row];
    const float32x4_t vy = vdupq_n_f32(yr);
    sd::LongType i = 0;
    for (; i + 16 <= lastDim; i += 16) {
      __builtin_prefetch(xRow + i + 64, 0, 0);
      vst1q_f32(zRow + i + 0, vmulq_f32(vld1q_f32(xRow + i + 0), vy));
      vst1q_f32(zRow + i + 4, vmulq_f32(vld1q_f32(xRow + i + 4), vy));
      vst1q_f32(zRow + i + 8, vmulq_f32(vld1q_f32(xRow + i + 8), vy));
      vst1q_f32(zRow + i + 12, vmulq_f32(vld1q_f32(xRow + i + 12), vy));
    }
    for (; i + 4 <= lastDim; i += 4) {
      vst1q_f32(zRow + i, vmulq_f32(vld1q_f32(xRow + i), vy));
    }
    for (; i < lastDim; ++i) zRow[i] = xRow[i] * yr;
  }
}

static void divRowBroadcastRangeNeonF32_(
    const float* x, const float* y, float* z, sd::LongType startRow, sd::LongType stopRow, sd::LongType lastDim) {
  for (sd::LongType row = startRow; row < stopRow; ++row) {
    const float* xRow = x + row * lastDim;
    float* zRow = z + row * lastDim;
    const float yr = y[row];
    const float32x4_t vy = vdupq_n_f32(yr);
    sd::LongType i = 0;
    for (; i + 16 <= lastDim; i += 16) {
      __builtin_prefetch(xRow + i + 64, 0, 0);
      vst1q_f32(zRow + i + 0, vdivq_f32(vld1q_f32(xRow + i + 0), vy));
      vst1q_f32(zRow + i + 4, vdivq_f32(vld1q_f32(xRow + i + 4), vy));
      vst1q_f32(zRow + i + 8, vdivq_f32(vld1q_f32(xRow + i + 8), vy));
      vst1q_f32(zRow + i + 12, vdivq_f32(vld1q_f32(xRow + i + 12), vy));
    }
    for (; i + 4 <= lastDim; i += 4) {
      vst1q_f32(zRow + i, vdivq_f32(vld1q_f32(xRow + i), vy));
    }
    for (; i < lastDim; ++i) zRow[i] = xRow[i] / yr;
  }
}
#endif

#if ((defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))) || defined(__aarch64__)
template <typename T>
static void bfDispatchContig_(const T* x, const T* y, T* z, sd::LongType len,
                              void (*rangeFn)(const T*, const T*, T*, sd::LongType, sd::LongType)) {
#if defined(__aarch64__)
  constexpr sd::LongType kInlineThreshold = 32768;
#else
  constexpr sd::LongType kInlineThreshold = 16384;
#endif
  if (len <= kInlineThreshold) {
    rangeFn(x, y, z, 0, len);
    return;
  }
  if (len <= 65536) {
    const int numTasks = static_cast<int>(std::min<sd::LongType>(8, std::max<sd::LongType>(2, (len + 4095) / 4096)));
    struct SpinCtx {
      const T* x;
      const T* y;
      T* z;
      sd::LongType len;
      int numTasks;
      void (*fn)(const T*, const T*, T*, sd::LongType, sd::LongType);
    };
    SpinCtx ctx{x, y, z, len, numTasks, rangeFn};
    auto spinFn = +[](int taskId, void* raw) {
      const auto* c = static_cast<const SpinCtx*>(raw);
      const sd::LongType base = c->len / c->numTasks;
      const sd::LongType rem = c->len % c->numTasks;
      const sd::LongType s = taskId * base + (taskId < rem ? taskId : rem);
      const sd::LongType e = s + base + (taskId < rem ? 1 : 0);
      if (s < e) c->fn(c->x, c->y, c->z, s, e);
    };
    if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) {
      return;
    }
    if (len <= 32768) {
      rangeFn(x, y, z, 0, len);
      return;
    }
  }
  const sd::LongType numThreads = bfPhysicalThreads_(len, 8192);
  if (numThreads >= 2) {
    const int nW = static_cast<int>(numThreads);
    struct WideContigCtx {
      const T* x;
      const T* y;
      T* z;
      sd::LongType len;
      int numTasks;
      void (*fn)(const T*, const T*, T*, sd::LongType, sd::LongType);
    } wctx{x, y, z, len, nW, rangeFn};
    auto wideFn = +[](int taskId, void* raw) {
      const auto* c = static_cast<const WideContigCtx*>(raw);
      const sd::LongType base = c->len / c->numTasks;
      const sd::LongType rem = c->len % c->numTasks;
      const sd::LongType s = taskId * base + (taskId < rem ? taskId : rem);
      const sd::LongType e = s + base + (taskId < rem ? 1 : 0);
      if (s < e) c->fn(c->x, c->y, c->z, s, e);
    };
    const bool ranSpin = (nW <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                             ? sd::detail::tryRunCpuDecodeSpinTasks(nW, wideFn, &wctx)
                             : (nW <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                                sd::detail::tryRunCpuWideSpinTasks(nW, wideFn, &wctx));
    if (ranSpin) return;
  }
  auto func = PRAGMA_THREADS_FOR { rangeFn(x, y, z, start, stop); };
  samediff::Threads::parallel_for(func, 0, len, 1, numThreads);
}

template <typename T>
static void bfDispatchRows_(const T* x, const T* y, T* z, sd::LongType numRows, sd::LongType lastDim,
                            void (*rowFn)(const T*, const T*, T*, sd::LongType, sd::LongType, sd::LongType)) {
  const sd::LongType totalElems = numRows * lastDim;
  if (numRows <= 1 || totalElems <= 4096) {
    rowFn(x, y, z, 0, numRows, lastDim);
    return;
  }
  if (totalElems <= 65536) {
    const int numTasks = static_cast<int>(
        std::min<sd::LongType>(numRows, std::min<sd::LongType>(8, std::max<sd::LongType>(2, (totalElems + 4095) / 4096))));
    if (numTasks >= 2) {
      struct RowSpinCtx {
        const T* x;
        const T* y;
        T* z;
        sd::LongType numRows;
        sd::LongType lastDim;
        int numTasks;
        void (*fn)(const T*, const T*, T*, sd::LongType, sd::LongType, sd::LongType);
      };
      RowSpinCtx ctx{x, y, z, numRows, lastDim, numTasks, rowFn};
      auto spinFn = +[](int taskId, void* raw) {
        const auto* c = static_cast<const RowSpinCtx*>(raw);
        const sd::LongType base = c->numRows / c->numTasks;
        const sd::LongType rem = c->numRows % c->numTasks;
        const sd::LongType s = taskId * base + (taskId < rem ? taskId : rem);
        const sd::LongType e = s + base + (taskId < rem ? 1 : 0);
        if (s < e) c->fn(c->x, c->y, c->z, s, e, c->lastDim);
      };
      if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) {
        return;
      }
    }
    if (totalElems <= 32768) {
      rowFn(x, y, z, 0, numRows, lastDim);
      return;
    }
  }
  const sd::LongType minRows = std::max<sd::LongType>(1, 8192 / std::max<sd::LongType>(1, lastDim));
  const sd::LongType numThreads = bfPhysicalThreads_(numRows, minRows);
  if (numThreads >= 2) {
    const int nW = static_cast<int>(numThreads);
    struct WideRowCtx {
      const T* x;
      const T* y;
      T* z;
      sd::LongType numRows;
      sd::LongType lastDim;
      int numTasks;
      void (*fn)(const T*, const T*, T*, sd::LongType, sd::LongType, sd::LongType);
    } wctx{x, y, z, numRows, lastDim, nW, rowFn};
    auto wideFn = +[](int taskId, void* raw) {
      const auto* c = static_cast<const WideRowCtx*>(raw);
      const sd::LongType base = c->numRows / c->numTasks;
      const sd::LongType rem = c->numRows % c->numTasks;
      const sd::LongType s = taskId * base + (taskId < rem ? taskId : rem);
      const sd::LongType e = s + base + (taskId < rem ? 1 : 0);
      if (s < e) c->fn(c->x, c->y, c->z, s, e, c->lastDim);
    };
    const bool ranSpin = (nW <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                             ? sd::detail::tryRunCpuDecodeSpinTasks(nW, wideFn, &wctx)
                             : (nW <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                                sd::detail::tryRunCpuWideSpinTasks(nW, wideFn, &wctx));
    if (ranSpin) return;
  }
  auto func = PRAGMA_THREADS_FOR { rowFn(x, y, z, start, stop, lastDim); };
  samediff::Threads::parallel_tad(func, 0, numRows, 1, numThreads);
}
#endif

//////////////////////////////////////////////////////////////////////////
// Template implementations for same-shape contiguous operations

template <typename T>
static void addContiguous_(const void* vx, const void* vy, void* vz, sd::LongType len) {
  const T* x = reinterpret_cast<const T*>(vx);
  const T* y = reinterpret_cast<const T*>(vy);
  T* z = reinterpret_cast<T*>(vz);

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if constexpr (std::is_same<T, float>::value) {
    if (bfHasAvx2_()) {
      if (len >= 2621440 && bfDisjointRanges_(x, z, len) && bfDisjointRanges_(y, z, len)) {
        bfDispatchContig_(x, y, z, len, addContigRangeAvx2F32Stream_);
      } else {
        bfDispatchContig_(x, y, z, len, addContigRangeAvx2F32_);
      }
      return;
    }
  } else if constexpr (std::is_same<T, float16>::value) {
    if (bfHasAvx2F16c_()) {
      bfDispatchContig_(x, y, z, len, addContigRangeAvx2F16_);
      return;
    }
  } else if constexpr (std::is_same<T, bfloat16>::value) {
    if (bfHasAvx2_()) {
      bfDispatchContig_(x, y, z, len, addContigRangeAvx2Bf16_);
      return;
    }
  }
#elif defined(__aarch64__)
  if constexpr (std::is_same<T, float>::value) {
    bfDispatchContig_(x, y, z, len, addContigRangeNeonF32_);
    return;
  }
#endif

  if (len <= 16384) {
    PRAGMA_OMP_SIMD
    for (sd::LongType i = 0; i < len; ++i) z[i] = x[i] + y[i];
    return;
  }
  const sd::LongType numThreads = bfPhysicalThreads_(len, 8192);
  auto func = PRAGMA_THREADS_FOR {
    PRAGMA_OMP_SIMD
    for (auto i = start; i < stop; ++i) {
      z[i] = x[i] + y[i];
    }
  };
  samediff::Threads::parallel_for(func, 0, len, 1, numThreads);
}

template <typename T>
static void subtractContiguous_(const void* vx, const void* vy, void* vz, sd::LongType len) {
  const T* x = reinterpret_cast<const T*>(vx);
  const T* y = reinterpret_cast<const T*>(vy);
  T* z = reinterpret_cast<T*>(vz);

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if constexpr (std::is_same<T, float>::value) {
    if (bfHasAvx2_()) {
      if (len >= 2621440 && bfDisjointRanges_(x, z, len) && bfDisjointRanges_(y, z, len)) {
        bfDispatchContig_(x, y, z, len, subContigRangeAvx2F32Stream_);
      } else {
        bfDispatchContig_(x, y, z, len, subContigRangeAvx2F32_);
      }
      return;
    }
  } else if constexpr (std::is_same<T, float16>::value) {
    if (bfHasAvx2F16c_()) {
      bfDispatchContig_(x, y, z, len, subContigRangeAvx2F16_);
      return;
    }
  } else if constexpr (std::is_same<T, bfloat16>::value) {
    if (bfHasAvx2_()) {
      bfDispatchContig_(x, y, z, len, subContigRangeAvx2Bf16_);
      return;
    }
  }
#elif defined(__aarch64__)
  if constexpr (std::is_same<T, float>::value) {
    bfDispatchContig_(x, y, z, len, subContigRangeNeonF32_);
    return;
  }
#endif

  if (len <= 16384) {
    PRAGMA_OMP_SIMD
    for (sd::LongType i = 0; i < len; ++i) z[i] = x[i] - y[i];
    return;
  }
  const sd::LongType numThreads = bfPhysicalThreads_(len, 8192);
  auto func = PRAGMA_THREADS_FOR {
    PRAGMA_OMP_SIMD
    for (auto i = start; i < stop; ++i) {
      z[i] = x[i] - y[i];
    }
  };
  samediff::Threads::parallel_for(func, 0, len, 1, numThreads);
}

template <typename T>
static void multiplyContiguous_(const void* vx, const void* vy, void* vz, sd::LongType len) {
  const T* x = reinterpret_cast<const T*>(vx);
  const T* y = reinterpret_cast<const T*>(vy);
  T* z = reinterpret_cast<T*>(vz);

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if constexpr (std::is_same<T, float>::value) {
    if (bfHasAvx2_()) {
      if (len >= 2621440 && bfDisjointRanges_(x, z, len) && bfDisjointRanges_(y, z, len)) {
        bfDispatchContig_(x, y, z, len, mulContigRangeAvx2F32Stream_);
      } else {
        bfDispatchContig_(x, y, z, len, mulContigRangeAvx2F32_);
      }
      return;
    }
  } else if constexpr (std::is_same<T, float16>::value) {
    if (bfHasAvx2F16c_()) {
      bfDispatchContig_(x, y, z, len, mulContigRangeAvx2F16_);
      return;
    }
  } else if constexpr (std::is_same<T, bfloat16>::value) {
    if (bfHasAvx2_()) {
      bfDispatchContig_(x, y, z, len, mulContigRangeAvx2Bf16_);
      return;
    }
  }
#elif defined(__aarch64__)
  if constexpr (std::is_same<T, float>::value) {
    bfDispatchContig_(x, y, z, len, mulContigRangeNeonF32_);
    return;
  }
#endif

  if (len <= 16384) {
    PRAGMA_OMP_SIMD
    for (sd::LongType i = 0; i < len; ++i) z[i] = x[i] * y[i];
    return;
  }
  const sd::LongType numThreads = bfPhysicalThreads_(len, 8192);
  auto func = PRAGMA_THREADS_FOR {
    PRAGMA_OMP_SIMD
    for (auto i = start; i < stop; ++i) {
      z[i] = x[i] * y[i];
    }
  };
  samediff::Threads::parallel_for(func, 0, len, 1, numThreads);
}

template <typename T>
static void divideContiguous_(const void* vx, const void* vy, void* vz, sd::LongType len) {
  const T* x = reinterpret_cast<const T*>(vx);
  const T* y = reinterpret_cast<const T*>(vy);
  T* z = reinterpret_cast<T*>(vz);

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if constexpr (std::is_same<T, float>::value) {
    if (bfHasAvx2_()) {
      if (len >= 2621440 && bfDisjointRanges_(x, z, len) && bfDisjointRanges_(y, z, len)) {
        bfDispatchContig_(x, y, z, len, divContigRangeAvx2F32Stream_);
      } else {
        bfDispatchContig_(x, y, z, len, divContigRangeAvx2F32_);
      }
      return;
    }
  } else if constexpr (std::is_same<T, float16>::value) {
    if (bfHasAvx2F16c_()) {
      bfDispatchContig_(x, y, z, len, divContigRangeAvx2F16_);
      return;
    }
  } else if constexpr (std::is_same<T, bfloat16>::value) {
    if (bfHasAvx2_()) {
      bfDispatchContig_(x, y, z, len, divContigRangeAvx2Bf16_);
      return;
    }
  }
#elif defined(__aarch64__)
  if constexpr (std::is_same<T, float>::value) {
    bfDispatchContig_(x, y, z, len, divContigRangeNeonF32_);
    return;
  }
#endif

  if (len <= 16384) {
    PRAGMA_OMP_SIMD
    for (sd::LongType i = 0; i < len; ++i) z[i] = sd::math::sd_quotient<T>(x[i], y[i]);
    return;
  }
  const sd::LongType numThreads = bfPhysicalThreads_(len, 8192);
  auto func = PRAGMA_THREADS_FOR {
    PRAGMA_OMP_SIMD
    for (auto i = start; i < stop; ++i) {
      z[i] = sd::math::sd_quotient<T>(x[i], y[i]);
    }
  };
  samediff::Threads::parallel_for(func, 0, len, 1, numThreads);
}

//////////////////////////////////////////////////////////////////////////
// Template implementations for 1D broadcast along last dimension

template <typename T>
static void add1DLast_(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim) {
  const T* x = reinterpret_cast<const T*>(vx);
  const T* y = reinterpret_cast<const T*>(vy);
  T* z = reinterpret_cast<T*>(vz);
  const sd::LongType totalElems = numRows * lastDim;

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if constexpr (std::is_same<T, float>::value) {
    if (bfHasAvx2_()) {
      bfDispatchRows_(x, y, z, numRows, lastDim, add1DLastRangeAvx2F32_);
      return;
    }
  } else if constexpr (std::is_same<T, float16>::value) {
    if (bfHasAvx2F16c_()) {
      bfDispatchRows_(x, y, z, numRows, lastDim, add1DLastRangeAvx2F16_);
      return;
    }
  } else if constexpr (std::is_same<T, bfloat16>::value) {
    if (bfHasAvx2_()) {
      bfDispatchRows_(x, y, z, numRows, lastDim, add1DLastRangeAvx2Bf16_);
      return;
    }
  }
#elif defined(__aarch64__)
  if constexpr (std::is_same<T, float>::value) {
    bfDispatchRows_(x, y, z, numRows, lastDim, add1DLastRangeNeonF32_);
    return;
  }
#endif

  auto func = PRAGMA_THREADS_FOR {
    for (auto row = start; row < stop; ++row) {
      const T* xRow = x + row * lastDim;
      T* zRow = z + row * lastDim;
      PRAGMA_OMP_SIMD
      for (sd::LongType i = 0; i < lastDim; ++i) {
        zRow[i] = xRow[i] + y[i];
      }
    }
  };
  if (numRows <= 1 || totalElems <= 16384) {
    func(0, 0, numRows, 1);
  } else {
    const sd::LongType minRows = std::max<sd::LongType>(1, 8192 / std::max<sd::LongType>(1, lastDim));
    samediff::Threads::parallel_tad(func, 0, numRows, 1, bfPhysicalThreads_(numRows, minRows));
  }
}

template <typename T>
static void subtract1DLast_(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim) {
  const T* x = reinterpret_cast<const T*>(vx);
  const T* y = reinterpret_cast<const T*>(vy);
  T* z = reinterpret_cast<T*>(vz);
  const sd::LongType totalElems = numRows * lastDim;

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if constexpr (std::is_same<T, float>::value) {
    if (bfHasAvx2_()) {
      bfDispatchRows_(x, y, z, numRows, lastDim, sub1DLastRangeAvx2F32_);
      return;
    }
  }
#elif defined(__aarch64__)
  if constexpr (std::is_same<T, float>::value) {
    bfDispatchRows_(x, y, z, numRows, lastDim, sub1DLastRangeNeonF32_);
    return;
  }
#endif

  auto func = PRAGMA_THREADS_FOR {
    for (auto row = start; row < stop; ++row) {
      const T* xRow = x + row * lastDim;
      T* zRow = z + row * lastDim;
      PRAGMA_OMP_SIMD
      for (sd::LongType i = 0; i < lastDim; ++i) {
        zRow[i] = xRow[i] - y[i];
      }
    }
  };
  if (numRows <= 1 || totalElems <= 16384) {
    func(0, 0, numRows, 1);
  } else {
    const sd::LongType minRows = std::max<sd::LongType>(1, 8192 / std::max<sd::LongType>(1, lastDim));
    samediff::Threads::parallel_tad(func, 0, numRows, 1, bfPhysicalThreads_(numRows, minRows));
  }
}

template <typename T>
static void multiply1DLast_(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim) {
  const T* x = reinterpret_cast<const T*>(vx);
  const T* y = reinterpret_cast<const T*>(vy);
  T* z = reinterpret_cast<T*>(vz);
  const sd::LongType totalElems = numRows * lastDim;

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if constexpr (std::is_same<T, float>::value) {
    if (bfHasAvx2_()) {
      bfDispatchRows_(x, y, z, numRows, lastDim, mul1DLastRangeAvx2F32_);
      return;
    }
  } else if constexpr (std::is_same<T, float16>::value) {
    if (bfHasAvx2F16c_()) {
      bfDispatchRows_(x, y, z, numRows, lastDim, mul1DLastRangeAvx2F16_);
      return;
    }
  } else if constexpr (std::is_same<T, bfloat16>::value) {
    if (bfHasAvx2_()) {
      bfDispatchRows_(x, y, z, numRows, lastDim, mul1DLastRangeAvx2Bf16_);
      return;
    }
  }
#elif defined(__aarch64__)
  if constexpr (std::is_same<T, float>::value) {
    bfDispatchRows_(x, y, z, numRows, lastDim, mul1DLastRangeNeonF32_);
    return;
  }
#endif

  auto func = PRAGMA_THREADS_FOR {
    for (auto row = start; row < stop; ++row) {
      const T* xRow = x + row * lastDim;
      T* zRow = z + row * lastDim;
      PRAGMA_OMP_SIMD
      for (sd::LongType i = 0; i < lastDim; ++i) {
        zRow[i] = xRow[i] * y[i];
      }
    }
  };
  if (numRows <= 1 || totalElems <= 16384) {
    func(0, 0, numRows, 1);
  } else {
    const sd::LongType minRows = std::max<sd::LongType>(1, 8192 / std::max<sd::LongType>(1, lastDim));
    samediff::Threads::parallel_tad(func, 0, numRows, 1, bfPhysicalThreads_(numRows, minRows));
  }
}

template <typename T>
static void divide1DLast_(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim) {
  const T* x = reinterpret_cast<const T*>(vx);
  const T* y = reinterpret_cast<const T*>(vy);
  T* z = reinterpret_cast<T*>(vz);
  const sd::LongType totalElems = numRows * lastDim;

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if constexpr (std::is_same<T, float>::value) {
    if (bfHasAvx2_()) {
      bfDispatchRows_(x, y, z, numRows, lastDim, div1DLastRangeAvx2F32_);
      return;
    }
  }
#elif defined(__aarch64__)
  if constexpr (std::is_same<T, float>::value) {
    bfDispatchRows_(x, y, z, numRows, lastDim, div1DLastRangeNeonF32_);
    return;
  }
#endif

  auto func = PRAGMA_THREADS_FOR {
    for (auto row = start; row < stop; ++row) {
      const T* xRow = x + row * lastDim;
      T* zRow = z + row * lastDim;
      PRAGMA_OMP_SIMD
      for (sd::LongType i = 0; i < lastDim; ++i) {
        zRow[i] = sd::math::sd_quotient<T>(xRow[i], y[i]);
      }
    }
  };
  if (numRows <= 1 || totalElems <= 16384) {
    func(0, 0, numRows, 1);
  } else {
    const sd::LongType minRows = std::max<sd::LongType>(1, 8192 / std::max<sd::LongType>(1, lastDim));
    samediff::Threads::parallel_tad(func, 0, numRows, 1, bfPhysicalThreads_(numRows, minRows));
  }
}

//////////////////////////////////////////////////////////////////////////
// Inner-contiguous strided-view helpers (stride[-1] == 1, dense output z)

enum class StridedBinOp_ { ADD, SUB, MUL, DIV };

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
template <StridedBinOp_ Op, bool SwapXY>
static inline __attribute__((always_inline, target("avx2"))) __m256 transpose2dApplyVecAvx2F32_(__m256 tv, __m256 dv) {
  if constexpr (Op == StridedBinOp_::ADD) return _mm256_add_ps(tv, dv);
  else if constexpr (Op == StridedBinOp_::MUL) return _mm256_mul_ps(tv, dv);
  else if constexpr (Op == StridedBinOp_::SUB) return SwapXY ? _mm256_sub_ps(dv, tv) : _mm256_sub_ps(tv, dv);
  else return SwapXY ? _mm256_div_ps(dv, tv) : _mm256_div_ps(tv, dv);
}

template <StridedBinOp_ Op, bool SwapXY>
static __attribute__((target("avx2"))) void transpose2dBinOpSliceAvx2F32_(
    const float* tBase, const float* dBase, float* zBase,
    sd::LongType rStart, sd::LongType rStop, sd::LongType cols, sd::LongType tColStride) {
  auto applyScalar = [](float tv, float dv) -> float {
    if constexpr (Op == StridedBinOp_::ADD) return tv + dv;
    else if constexpr (Op == StridedBinOp_::MUL) return tv * dv;
    else if constexpr (Op == StridedBinOp_::SUB) return SwapXY ? (dv - tv) : (tv - dv);
    else return SwapXY ? (dv / tv) : (tv / dv);
  };
  sd::LongType r = rStart;
  for (; r + 8 <= rStop; r += 8) {
    sd::LongType c = 0;
    for (; c + 8 <= cols; c += 8) {
      const float* tp = tBase + c * tColStride + r;
      __m256 r0 = _mm256_loadu_ps(tp + 0 * tColStride);
      __m256 r1 = _mm256_loadu_ps(tp + 1 * tColStride);
      __m256 r2 = _mm256_loadu_ps(tp + 2 * tColStride);
      __m256 r3 = _mm256_loadu_ps(tp + 3 * tColStride);
      __m256 r4 = _mm256_loadu_ps(tp + 4 * tColStride);
      __m256 r5 = _mm256_loadu_ps(tp + 5 * tColStride);
      __m256 r6 = _mm256_loadu_ps(tp + 6 * tColStride);
      __m256 r7 = _mm256_loadu_ps(tp + 7 * tColStride);
      __m256 t0 = _mm256_unpacklo_ps(r0, r1);
      __m256 t1 = _mm256_unpackhi_ps(r0, r1);
      __m256 t2 = _mm256_unpacklo_ps(r2, r3);
      __m256 t3 = _mm256_unpackhi_ps(r2, r3);
      __m256 t4 = _mm256_unpacklo_ps(r4, r5);
      __m256 t5 = _mm256_unpackhi_ps(r4, r5);
      __m256 t6 = _mm256_unpacklo_ps(r6, r7);
      __m256 t7 = _mm256_unpackhi_ps(r6, r7);
      __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
      __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
      __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
      __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
      __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
      __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
      __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
      __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));
      __m256 q0 = _mm256_permute2f128_ps(s0, s4, 0x20);
      __m256 q1 = _mm256_permute2f128_ps(s1, s5, 0x20);
      __m256 q2 = _mm256_permute2f128_ps(s2, s6, 0x20);
      __m256 q3 = _mm256_permute2f128_ps(s3, s7, 0x20);
      __m256 q4 = _mm256_permute2f128_ps(s0, s4, 0x31);
      __m256 q5 = _mm256_permute2f128_ps(s1, s5, 0x31);
      __m256 q6 = _mm256_permute2f128_ps(s2, s6, 0x31);
      __m256 q7 = _mm256_permute2f128_ps(s3, s7, 0x31);
      const float* dp = dBase + r * cols + c;
      float* zp = zBase + r * cols + c;
      _mm256_storeu_ps(zp + 0 * cols, transpose2dApplyVecAvx2F32_<Op, SwapXY>(q0, _mm256_loadu_ps(dp + 0 * cols)));
      _mm256_storeu_ps(zp + 1 * cols, transpose2dApplyVecAvx2F32_<Op, SwapXY>(q1, _mm256_loadu_ps(dp + 1 * cols)));
      _mm256_storeu_ps(zp + 2 * cols, transpose2dApplyVecAvx2F32_<Op, SwapXY>(q2, _mm256_loadu_ps(dp + 2 * cols)));
      _mm256_storeu_ps(zp + 3 * cols, transpose2dApplyVecAvx2F32_<Op, SwapXY>(q3, _mm256_loadu_ps(dp + 3 * cols)));
      _mm256_storeu_ps(zp + 4 * cols, transpose2dApplyVecAvx2F32_<Op, SwapXY>(q4, _mm256_loadu_ps(dp + 4 * cols)));
      _mm256_storeu_ps(zp + 5 * cols, transpose2dApplyVecAvx2F32_<Op, SwapXY>(q5, _mm256_loadu_ps(dp + 5 * cols)));
      _mm256_storeu_ps(zp + 6 * cols, transpose2dApplyVecAvx2F32_<Op, SwapXY>(q6, _mm256_loadu_ps(dp + 6 * cols)));
      _mm256_storeu_ps(zp + 7 * cols, transpose2dApplyVecAvx2F32_<Op, SwapXY>(q7, _mm256_loadu_ps(dp + 7 * cols)));
    }
    for (; c < cols; ++c) {
      const float* tp = tBase + c * tColStride + r;
      for (sd::LongType k = 0; k < 8; ++k) {
        const sd::LongType idx = (r + k) * cols + c;
        zBase[idx] = applyScalar(tp[k], dBase[idx]);
      }
    }
  }
  for (; r < rStop; ++r) {
    const float* dp = dBase + r * cols;
    float* zp = zBase + r * cols;
    for (sd::LongType c = 0; c < cols; ++c) {
      zp[c] = applyScalar(tBase[c * tColStride + r], dp[c]);
    }
  }
}
#elif defined(__aarch64__)
template <StridedBinOp_ Op, bool SwapXY>
static void transpose2dBinOpSliceNeonF32_(
    const float* tBase, const float* dBase, float* zBase,
    sd::LongType rStart, sd::LongType rStop, sd::LongType cols, sd::LongType tColStride) {
  auto applyVec = [](float32x4_t tv, float32x4_t dv) -> float32x4_t {
    if constexpr (Op == StridedBinOp_::ADD) return vaddq_f32(tv, dv);
    else if constexpr (Op == StridedBinOp_::MUL) return vmulq_f32(tv, dv);
    else if constexpr (Op == StridedBinOp_::SUB) return SwapXY ? vsubq_f32(dv, tv) : vsubq_f32(tv, dv);
    else return SwapXY ? vdivq_f32(dv, tv) : vdivq_f32(tv, dv);
  };
  auto applyScalar = [](float tv, float dv) -> float {
    if constexpr (Op == StridedBinOp_::ADD) return tv + dv;
    else if constexpr (Op == StridedBinOp_::MUL) return tv * dv;
    else if constexpr (Op == StridedBinOp_::SUB) return SwapXY ? (dv - tv) : (tv - dv);
    else return SwapXY ? (dv / tv) : (tv / dv);
  };
  sd::LongType r = rStart;
  for (; r + 4 <= rStop; r += 4) {
    sd::LongType c = 0;
    for (; c + 4 <= cols; c += 4) {
      const float* tp = tBase + c * tColStride + r;
      float32x4_t r0 = vld1q_f32(tp + 0 * tColStride);
      float32x4_t r1 = vld1q_f32(tp + 1 * tColStride);
      float32x4_t r2 = vld1q_f32(tp + 2 * tColStride);
      float32x4_t r3 = vld1q_f32(tp + 3 * tColStride);
      float32x4x2_t a01 = vtrnq_f32(r0, r1);
      float32x4x2_t a23 = vtrnq_f32(r2, r3);
      float32x4_t q0 = vcombine_f32(vget_low_f32(a01.val[0]), vget_low_f32(a23.val[0]));
      float32x4_t q1 = vcombine_f32(vget_low_f32(a01.val[1]), vget_low_f32(a23.val[1]));
      float32x4_t q2 = vcombine_f32(vget_high_f32(a01.val[0]), vget_high_f32(a23.val[0]));
      float32x4_t q3 = vcombine_f32(vget_high_f32(a01.val[1]), vget_high_f32(a23.val[1]));
      const float* dp = dBase + r * cols + c;
      float* zp = zBase + r * cols + c;
      vst1q_f32(zp + 0 * cols, applyVec(q0, vld1q_f32(dp + 0 * cols)));
      vst1q_f32(zp + 1 * cols, applyVec(q1, vld1q_f32(dp + 1 * cols)));
      vst1q_f32(zp + 2 * cols, applyVec(q2, vld1q_f32(dp + 2 * cols)));
      vst1q_f32(zp + 3 * cols, applyVec(q3, vld1q_f32(dp + 3 * cols)));
    }
    for (; c < cols; ++c) {
      const float* tp = tBase + c * tColStride + r;
      for (sd::LongType k = 0; k < 4; ++k) {
        const sd::LongType idx = (r + k) * cols + c;
        zBase[idx] = applyScalar(tp[k], dBase[idx]);
      }
    }
  }
  for (; r < rStop; ++r) {
    const float* dp = dBase + r * cols;
    float* zp = zBase + r * cols;
    for (sd::LongType c = 0; c < cols; ++c) {
      zp[c] = applyScalar(tBase[c * tColStride + r], dp[c]);
    }
  }
}
#endif

template <typename T, StridedBinOp_ Op>
static void binaryStridedInnerContig_(NDArray& x, NDArray& y, NDArray& z) {
  const auto* xShapeInfo = x.shapeInfo();
  const auto* yShapeInfo = y.shapeInfo();
  const int rank = shape::rank(xShapeInfo);
  const sd::LongType* xShape = shape::shapeOf(xShapeInfo);
  const sd::LongType* xStride = shape::stride(xShapeInfo);
  const sd::LongType* yStride = shape::stride(yShapeInfo);
  const sd::LongType innerLen = xShape[rank - 1];
  const sd::LongType xInnerStride = xStride[rank - 1];
  const sd::LongType yInnerStride = yStride[rank - 1];
  const bool unitInner = (xInnerStride == 1 && yInnerStride == 1);
  const sd::LongType totalElems = z.lengthOf();
  if (innerLen <= 0 || totalElems <= 0) return;
  const sd::LongType numRows = totalElems / innerLen;
  const int outerRank = rank - 1;
  const T* xBase = reinterpret_cast<const T*>(x.buffer());
  const T* yBase = reinterpret_cast<const T*>(y.buffer());
  T* zBase = reinterpret_cast<T*>(z.buffer());
  if (xBase == nullptr || yBase == nullptr || zBase == nullptr) return;

#if ((defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))) || defined(__aarch64__)
  // Fast AVX2 8x8 / NEON 4x4 register-tiled transpose + binary op when one operand is a 2D-inner
  // transposed view [..., M, N] with strides (..., 1, tColStride) and the other is dense (..., N, 1)
  // (e.g. Piper's 13 permute(0,2,1)->add residual connections on [1, 192, 256/452]).
  if constexpr (std::is_same<T, float>::value) {
    if (!unitInner && rank >= 2 && xBase != zBase && yBase != zBase) {
      const sd::LongType rows2d = xShape[rank - 2];
      const sd::LongType cols2d = innerLen;
      const sd::LongType sliceElems = rows2d * cols2d;
      const bool xTransposed2d =
          rows2d >= 8 && cols2d >= 8 && xStride[rank - 2] == 1 && xInnerStride >= rows2d &&
          yInnerStride == 1 && yStride[rank - 2] == cols2d;
      const bool yTransposed2d =
          !xTransposed2d && rows2d >= 8 && cols2d >= 8 && yStride[rank - 2] == 1 && yInnerStride >= rows2d &&
          xInnerStride == 1 && xStride[rank - 2] == cols2d;
      if (xTransposed2d || yTransposed2d) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        const bool simdOk = bfHasAvx2_();
#else
        const bool simdOk = true;
#endif
        if (simdOk) {
          const sd::LongType numSlices = totalElems / sliceElems;
          const int batchRank = rank - 2;
          const sd::LongType tColStride = xTransposed2d ? xInnerStride : yInnerStride;
          const sd::LongType* tStride = xTransposed2d ? xStride : yStride;
          const sd::LongType* dStride = xTransposed2d ? yStride : xStride;
          const float* tPtr = xTransposed2d ? xBase : yBase;
          const float* dPtr = xTransposed2d ? yBase : xBase;
          auto runSlice = [&](const float* tS, const float* dS, float* zS, sd::LongType r0, sd::LongType r1) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
            if (xTransposed2d) transpose2dBinOpSliceAvx2F32_<Op, false>(tS, dS, zS, r0, r1, cols2d, tColStride);
            else transpose2dBinOpSliceAvx2F32_<Op, true>(tS, dS, zS, r0, r1, cols2d, tColStride);
#else
            if (xTransposed2d) transpose2dBinOpSliceNeonF32_<Op, false>(tS, dS, zS, r0, r1, cols2d, tColStride);
            else transpose2dBinOpSliceNeonF32_<Op, true>(tS, dS, zS, r0, r1, cols2d, tColStride);
#endif
          };
          if (numSlices == 1) {
            const sd::LongType rowBlocks = (rows2d + 7) / 8;
            const int nW = (totalElems >= 16384 && rowBlocks >= 2)
                               ? static_cast<int>(std::min<sd::LongType>(rowBlocks, bfPhysicalThreads_(totalElems, 8192)))
                               : 1;
            bool ranSpin = false;
            if (nW >= 2) {
              struct TransBinCtx {
                decltype(&runSlice) fn;
                const float* tS;
                const float* dS;
                float* zS;
                sd::LongType rows2d;
                int workers;
              } tctx{&runSlice, tPtr, dPtr, zBase, rows2d, nW};
              auto taskFn = +[](int tid, void* raw) {
                auto* c = static_cast<TransBinCtx*>(raw);
                const sd::LongType blk = (c->rows2d + 7) / 8;
                const sd::LongType b0 = (static_cast<sd::LongType>(tid) * blk) / c->workers;
                const sd::LongType b1 = (static_cast<sd::LongType>(tid + 1) * blk) / c->workers;
                const sd::LongType r0 = std::min<sd::LongType>(c->rows2d, b0 * 8);
                const sd::LongType r1 = std::min<sd::LongType>(c->rows2d, b1 * 8);
                if (r0 < r1) (*c->fn)(c->tS, c->dS, c->zS, r0, r1);
              };
              ranSpin = (nW <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                            ? sd::detail::tryRunCpuDecodeSpinTasks(nW, taskFn, &tctx)
                            : (nW <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                               sd::detail::tryRunCpuWideSpinTasks(nW, taskFn, &tctx));
            }
            if (!ranSpin) runSlice(tPtr, dPtr, zBase, 0, rows2d);
            return;
          }
          sd::LongType coords[SD_MAX_RANK];
          for (sd::LongType sl = 0; sl < numSlices; ++sl) {
            INDEX2COORDS(sl, batchRank, xShape, coords);
            sd::LongType tOff = 0, dOff = 0;
            for (int d = 0; d < batchRank; ++d) {
              tOff += coords[d] * tStride[d];
              dOff += coords[d] * dStride[d];
            }
            runSlice(tPtr + tOff, dPtr + dOff, zBase + sl * sliceElems, 0, rows2d);
          }
          return;
        }
      }
    }
  }
#endif

  const bool useAvx2F32 =
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
      unitInner && std::is_same<T, float>::value && bfHasAvx2_();
#else
      false;
#endif
  const bool useAvx2F16 =
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
      unitInner && std::is_same<T, float16>::value && bfHasAvx2F16c_();
#else
      false;
#endif

  auto runRowRange = [&](sd::LongType rStart, sd::LongType rStop) {
    sd::LongType coords[SD_MAX_RANK];
    for (auto row = rStart; row < rStop; ++row) {
      INDEX2COORDS(row, outerRank, xShape, coords);
      sd::LongType xOff = 0, yOff = 0;
      for (int d = 0; d < outerRank; ++d) {
        xOff += coords[d] * xStride[d];
        yOff += coords[d] * yStride[d];
      }
      const T* xRow = xBase + xOff;
      const T* yRow = yBase + yOff;
      T* zRow = zBase + row * innerLen;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
      if constexpr (std::is_same<T, float>::value) {
        if (useAvx2F32) {
          if constexpr (Op == StridedBinOp_::ADD) addContigRangeAvx2F32_(xRow, yRow, zRow, 0, innerLen);
          else if constexpr (Op == StridedBinOp_::SUB) subContigRangeAvx2F32_(xRow, yRow, zRow, 0, innerLen);
          else if constexpr (Op == StridedBinOp_::MUL) mulContigRangeAvx2F32_(xRow, yRow, zRow, 0, innerLen);
          else divContigRangeAvx2F32_(xRow, yRow, zRow, 0, innerLen);
          continue;
        }
      } else if constexpr (std::is_same<T, float16>::value) {
        if (useAvx2F16) {
          if constexpr (Op == StridedBinOp_::ADD) addContigRangeAvx2F16_(xRow, yRow, zRow, 0, innerLen);
          else if constexpr (Op == StridedBinOp_::SUB) subContigRangeAvx2F16_(xRow, yRow, zRow, 0, innerLen);
          else if constexpr (Op == StridedBinOp_::MUL) mulContigRangeAvx2F16_(xRow, yRow, zRow, 0, innerLen);
          else divContigRangeAvx2F16_(xRow, yRow, zRow, 0, innerLen);
          continue;
        }
      }
#elif defined(__aarch64__)
      if constexpr (std::is_same<T, float>::value) {
        if (unitInner) {
          if constexpr (Op == StridedBinOp_::ADD) addContigRangeNeonF32_(xRow, yRow, zRow, 0, innerLen);
          else if constexpr (Op == StridedBinOp_::SUB) subContigRangeNeonF32_(xRow, yRow, zRow, 0, innerLen);
          else if constexpr (Op == StridedBinOp_::MUL) mulContigRangeNeonF32_(xRow, yRow, zRow, 0, innerLen);
          else divContigRangeNeonF32_(xRow, yRow, zRow, 0, innerLen);
          continue;
        }
      }
#endif
      if (unitInner) {
        PRAGMA_OMP_SIMD
        for (sd::LongType i = 0; i < innerLen; ++i) {
          if constexpr (Op == StridedBinOp_::ADD) zRow[i] = xRow[i] + yRow[i];
          else if constexpr (Op == StridedBinOp_::SUB) zRow[i] = xRow[i] - yRow[i];
          else if constexpr (Op == StridedBinOp_::MUL) zRow[i] = xRow[i] * yRow[i];
          else zRow[i] = sd::math::sd_quotient<T>(xRow[i], yRow[i]);
        }
      } else {
        for (sd::LongType i = 0; i < innerLen; ++i) {
          const T xv = xRow[i * xInnerStride];
          const T yv = yRow[i * yInnerStride];
          if constexpr (Op == StridedBinOp_::ADD) zRow[i] = xv + yv;
          else if constexpr (Op == StridedBinOp_::SUB) zRow[i] = xv - yv;
          else if constexpr (Op == StridedBinOp_::MUL) zRow[i] = xv * yv;
          else zRow[i] = sd::math::sd_quotient<T>(xv, yv);
        }
      }
    }
  };
  if (numRows <= 1 || totalElems <= 8192) {
    runRowRange(0, numRows);
  } else {
    const sd::LongType minRows = std::max<sd::LongType>(1, 4096 / std::max<sd::LongType>(1, innerLen));
    const int nW = static_cast<int>(bfPhysicalThreads_(numRows, minRows));
    bool ranSpin = false;
    if (nW >= 2) {
      struct StridedBinCtx {
        decltype(&runRowRange) fn;
        sd::LongType numRows;
        int workers;
      } sctx{&runRowRange, numRows, nW};
      auto spinTask = +[](int tid, void* raw) {
        auto* c = static_cast<StridedBinCtx*>(raw);
        const sd::LongType r0 = (static_cast<sd::LongType>(tid) * c->numRows) / c->workers;
        const sd::LongType r1 = (static_cast<sd::LongType>(tid + 1) * c->numRows) / c->workers;
        if (r0 < r1) (*c->fn)(r0, r1);
      };
      ranSpin = (nW <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                    ? sd::detail::tryRunCpuDecodeSpinTasks(nW, spinTask, &sctx)
                    : (nW <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                       sd::detail::tryRunCpuWideSpinTasks(nW, spinTask, &sctx));
    }
    if (!ranSpin) {
      auto rowFunc = PRAGMA_THREADS_FOR { runRowRange(start, stop); };
      samediff::Threads::parallel_tad(rowFunc, 0, numRows, 1, nW);
    }
  }
}

template <typename T, StridedBinOp_ Op>
static void rowBroadcastStridedInnerContig_(NDArray& x, NDArray& y, NDArray& z) {
  const auto* xShapeInfo = x.shapeInfo();
  const auto* yShapeInfo = y.shapeInfo();
  const int rank = shape::rank(xShapeInfo);
  const sd::LongType* xShape = shape::shapeOf(xShapeInfo);
  const sd::LongType* xStride = shape::stride(xShapeInfo);
  const sd::LongType* yStride = shape::stride(yShapeInfo);
  const sd::LongType lastDim = xShape[rank - 1];
  const sd::LongType xInnerStride = xStride[rank - 1];
  const bool unitInner = (xInnerStride == 1);
  const sd::LongType totalElems = z.lengthOf();
  if (lastDim <= 0 || totalElems <= 0) return;
  const sd::LongType numRows = totalElems / lastDim;
  const int outerRank = rank - 1;
  const T* xBase = reinterpret_cast<const T*>(x.buffer());
  const T* yBase = reinterpret_cast<const T*>(y.buffer());
  T* zBase = reinterpret_cast<T*>(z.buffer());
  if (xBase == nullptr || yBase == nullptr || zBase == nullptr) return;

  const bool yDense = shape::isDenseRowMajor(yShapeInfo);
  const bool useAvx2F32 =
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
      unitInner && std::is_same<T, float>::value && bfHasAvx2_();
#else
      false;
#endif
  const bool useAvx2F16 =
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
      unitInner && std::is_same<T, float16>::value && bfHasAvx2F16c_();
#else
      false;
#endif

  auto runRowRange = [&](sd::LongType rStart, sd::LongType rStop) {
    sd::LongType coords[SD_MAX_RANK];
    for (auto row = rStart; row < rStop; ++row) {
      INDEX2COORDS(row, outerRank, xShape, coords);
      sd::LongType xOff = 0, yOff = 0;
      for (int d = 0; d < outerRank; ++d) {
        xOff += coords[d] * xStride[d];
        if (!yDense) yOff += coords[d] * yStride[d];
      }
      const T* xRow = xBase + xOff;
      const T* yPtr = yBase + (yDense ? row : yOff);
      T* zRow = zBase + row * lastDim;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
      if constexpr (std::is_same<T, float>::value) {
        if (useAvx2F32) {
          if constexpr (Op == StridedBinOp_::ADD) addRowBroadcastRangeAvx2F32_(xRow, yPtr, zRow, 0, 1, lastDim);
          else if constexpr (Op == StridedBinOp_::SUB) subRowBroadcastRangeAvx2F32_(xRow, yPtr, zRow, 0, 1, lastDim);
          else if constexpr (Op == StridedBinOp_::MUL) mulRowBroadcastRangeAvx2F32_(xRow, yPtr, zRow, 0, 1, lastDim);
          else divRowBroadcastRangeAvx2F32_(xRow, yPtr, zRow, 0, 1, lastDim);
          continue;
        }
      } else if constexpr (std::is_same<T, float16>::value) {
        if (useAvx2F16) {
          if constexpr (Op == StridedBinOp_::ADD) addRowBroadcastRangeAvx2F16_(xRow, yPtr, zRow, 0, 1, lastDim);
          else if constexpr (Op == StridedBinOp_::SUB) subRowBroadcastRangeAvx2F16_(xRow, yPtr, zRow, 0, 1, lastDim);
          else if constexpr (Op == StridedBinOp_::MUL) mulRowBroadcastRangeAvx2F16_(xRow, yPtr, zRow, 0, 1, lastDim);
          else divRowBroadcastRangeAvx2F16_(xRow, yPtr, zRow, 0, 1, lastDim);
          continue;
        }
      }
#elif defined(__aarch64__)
      if constexpr (std::is_same<T, float>::value) {
        if (unitInner) {
          if constexpr (Op == StridedBinOp_::ADD) addRowBroadcastRangeNeonF32_(xRow, yPtr, zRow, 0, 1, lastDim);
          else if constexpr (Op == StridedBinOp_::SUB) subRowBroadcastRangeNeonF32_(xRow, yPtr, zRow, 0, 1, lastDim);
          else if constexpr (Op == StridedBinOp_::MUL) mulRowBroadcastRangeNeonF32_(xRow, yPtr, zRow, 0, 1, lastDim);
          else divRowBroadcastRangeNeonF32_(xRow, yPtr, zRow, 0, 1, lastDim);
          continue;
        }
      }
#endif
      const T yr = *yPtr;
      if (unitInner) {
        PRAGMA_OMP_SIMD
        for (sd::LongType i = 0; i < lastDim; ++i) {
          if constexpr (Op == StridedBinOp_::ADD) zRow[i] = xRow[i] + yr;
          else if constexpr (Op == StridedBinOp_::SUB) zRow[i] = xRow[i] - yr;
          else if constexpr (Op == StridedBinOp_::MUL) zRow[i] = xRow[i] * yr;
          else zRow[i] = sd::math::sd_quotient<T>(xRow[i], yr);
        }
      } else {
        for (sd::LongType i = 0; i < lastDim; ++i) {
          const T xv = xRow[i * xInnerStride];
          if constexpr (Op == StridedBinOp_::ADD) zRow[i] = xv + yr;
          else if constexpr (Op == StridedBinOp_::SUB) zRow[i] = xv - yr;
          else if constexpr (Op == StridedBinOp_::MUL) zRow[i] = xv * yr;
          else zRow[i] = sd::math::sd_quotient<T>(xv, yr);
        }
      }
    }
  };
  if (numRows <= 1 || totalElems <= 8192) {
    runRowRange(0, numRows);
  } else {
    const sd::LongType minRows = std::max<sd::LongType>(1, 4096 / std::max<sd::LongType>(1, lastDim));
    const int nW = static_cast<int>(bfPhysicalThreads_(numRows, minRows));
    bool ranSpin = false;
    if (nW >= 2) {
      struct StridedRowCtx {
        decltype(&runRowRange) fn;
        sd::LongType numRows;
        int workers;
      } sctx{&runRowRange, numRows, nW};
      auto spinTask = +[](int tid, void* raw) {
        auto* c = static_cast<StridedRowCtx*>(raw);
        const sd::LongType r0 = (static_cast<sd::LongType>(tid) * c->numRows) / c->workers;
        const sd::LongType r1 = (static_cast<sd::LongType>(tid + 1) * c->numRows) / c->workers;
        if (r0 < r1) (*c->fn)(r0, r1);
      };
      ranSpin = (nW <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                    ? sd::detail::tryRunCpuDecodeSpinTasks(nW, spinTask, &sctx)
                    : (nW <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                       sd::detail::tryRunCpuWideSpinTasks(nW, spinTask, &sctx));
    }
    if (!ranSpin) {
      auto rowFunc = PRAGMA_THREADS_FOR { runRowRange(start, stop); };
      samediff::Threads::parallel_tad(rowFunc, 0, numRows, 1, nW);
    }
  }
}

template <typename T>
static void addStridedInnerContig_(NDArray& x, NDArray& y, NDArray& z) {
  binaryStridedInnerContig_<T, StridedBinOp_::ADD>(x, y, z);
}
template <typename T>
static void subStridedInnerContig_(NDArray& x, NDArray& y, NDArray& z) {
  binaryStridedInnerContig_<T, StridedBinOp_::SUB>(x, y, z);
}
template <typename T>
static void mulStridedInnerContig_(NDArray& x, NDArray& y, NDArray& z) {
  binaryStridedInnerContig_<T, StridedBinOp_::MUL>(x, y, z);
}
template <typename T>
static void divStridedInnerContig_(NDArray& x, NDArray& y, NDArray& z) {
  binaryStridedInnerContig_<T, StridedBinOp_::DIV>(x, y, z);
}
template <typename T>
static void addRowBroadcastStrided_(NDArray& x, NDArray& y, NDArray& z) {
  rowBroadcastStridedInnerContig_<T, StridedBinOp_::ADD>(x, y, z);
}
template <typename T>
static void subRowBroadcastStrided_(NDArray& x, NDArray& y, NDArray& z) {
  rowBroadcastStridedInnerContig_<T, StridedBinOp_::SUB>(x, y, z);
}
template <typename T>
static void mulRowBroadcastStrided_(NDArray& x, NDArray& y, NDArray& z) {
  rowBroadcastStridedInnerContig_<T, StridedBinOp_::MUL>(x, y, z);
}
template <typename T>
static void divRowBroadcastStrided_(NDArray& x, NDArray& y, NDArray& z) {
  rowBroadcastStridedInnerContig_<T, StridedBinOp_::DIV>(x, y, z);
}

//////////////////////////////////////////////////////////////////////////
// Public API implementations

void fusedAddContiguous(NDArray& x, NDArray& y, NDArray& z) {
  const sd::LongType len = x.lengthOf();
  // Guard: empty arrays have null data buffers. Mirrors the pairwise null-buffer guard
  // in NativeOpExecutioner_pairwise_*.cpp. Without this, parallel_for invokes the lambda
  // even when len==0 (delta==0 fast-path calls function(0,0,0,1)), and SIMD preamble code
  // may load from address 0 before the loop-bound check, causing SIGSEGV.
  void* xBuf = x.buffer();
  void* yBuf = y.buffer();
  void* zBuf = z.buffer();
  if (xBuf == nullptr || yBuf == nullptr || zBuf == nullptr || len == 0) return;
  if (!shape::isDenseRowMajor(x.shapeInfo()) || !shape::isDenseRowMajor(y.shapeInfo())) {
    BUILD_SINGLE_SELECTOR(x.dataType(), addStridedInnerContig_, (x, y, z), SD_COMMON_TYPES);
    return;
  }
  BUILD_SINGLE_SELECTOR(x.dataType(), addContiguous_, (xBuf, yBuf, zBuf, len), SD_COMMON_TYPES);
}

void fusedSubtractContiguous(NDArray& x, NDArray& y, NDArray& z) {
  const sd::LongType len = x.lengthOf();
  void* xBuf = x.buffer();
  void* yBuf = y.buffer();
  void* zBuf = z.buffer();
  if (xBuf == nullptr || yBuf == nullptr || zBuf == nullptr || len == 0) return;
  if (!shape::isDenseRowMajor(x.shapeInfo()) || !shape::isDenseRowMajor(y.shapeInfo())) {
    BUILD_SINGLE_SELECTOR(x.dataType(), subStridedInnerContig_, (x, y, z), SD_COMMON_TYPES);
    return;
  }
  BUILD_SINGLE_SELECTOR(x.dataType(), subtractContiguous_, (xBuf, yBuf, zBuf, len), SD_COMMON_TYPES);
}

void fusedMultiplyContiguous(NDArray& x, NDArray& y, NDArray& z) {
  const sd::LongType len = x.lengthOf();
  void* xBuf = x.buffer();
  void* yBuf = y.buffer();
  void* zBuf = z.buffer();
  if (xBuf == nullptr || yBuf == nullptr || zBuf == nullptr || len == 0) return;
  if (!shape::isDenseRowMajor(x.shapeInfo()) || !shape::isDenseRowMajor(y.shapeInfo())) {
    BUILD_SINGLE_SELECTOR(x.dataType(), mulStridedInnerContig_, (x, y, z), SD_COMMON_TYPES);
    return;
  }
  BUILD_SINGLE_SELECTOR(x.dataType(), multiplyContiguous_, (xBuf, yBuf, zBuf, len), SD_COMMON_TYPES);
}

void fusedDivideContiguous(NDArray& x, NDArray& y, NDArray& z) {
  const sd::LongType len = x.lengthOf();
  void* xBuf = x.buffer();
  void* yBuf = y.buffer();
  void* zBuf = z.buffer();
  if (xBuf == nullptr || yBuf == nullptr || zBuf == nullptr || len == 0) return;
  if (!shape::isDenseRowMajor(x.shapeInfo()) || !shape::isDenseRowMajor(y.shapeInfo())) {
    BUILD_SINGLE_SELECTOR(x.dataType(), divStridedInnerContig_, (x, y, z), SD_COMMON_TYPES);
    return;
  }
  BUILD_SINGLE_SELECTOR(x.dataType(), divideContiguous_, (xBuf, yBuf, zBuf, len), SD_COMMON_TYPES);
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
template <StridedBinOp_ Op, bool SwapXY>
static __attribute__((target("avx2"))) void transpose2d1DLastSliceAvx2F32_(
    const float* tBase, const float* yBase, float* zBase,
    sd::LongType rStart, sd::LongType rStop, sd::LongType cols, sd::LongType tColStride) {
  auto applyScalar = [](float tv, float yv) -> float {
    if constexpr (Op == StridedBinOp_::ADD) return tv + yv;
    else if constexpr (Op == StridedBinOp_::MUL) return tv * yv;
    else if constexpr (Op == StridedBinOp_::SUB) return SwapXY ? (yv - tv) : (tv - yv);
    else return SwapXY ? (yv / tv) : (tv / yv);
  };
  sd::LongType r = rStart;
  for (; r + 8 <= rStop; r += 8) {
    sd::LongType c = 0;
    for (; c + 8 <= cols; c += 8) {
      const float* tp = tBase + c * tColStride + r;
      __m256 r0 = transpose2dApplyVecAvx2F32_<Op, SwapXY>(_mm256_loadu_ps(tp + 0 * tColStride), _mm256_set1_ps(yBase[c + 0]));
      __m256 r1 = transpose2dApplyVecAvx2F32_<Op, SwapXY>(_mm256_loadu_ps(tp + 1 * tColStride), _mm256_set1_ps(yBase[c + 1]));
      __m256 r2 = transpose2dApplyVecAvx2F32_<Op, SwapXY>(_mm256_loadu_ps(tp + 2 * tColStride), _mm256_set1_ps(yBase[c + 2]));
      __m256 r3 = transpose2dApplyVecAvx2F32_<Op, SwapXY>(_mm256_loadu_ps(tp + 3 * tColStride), _mm256_set1_ps(yBase[c + 3]));
      __m256 r4 = transpose2dApplyVecAvx2F32_<Op, SwapXY>(_mm256_loadu_ps(tp + 4 * tColStride), _mm256_set1_ps(yBase[c + 4]));
      __m256 r5 = transpose2dApplyVecAvx2F32_<Op, SwapXY>(_mm256_loadu_ps(tp + 5 * tColStride), _mm256_set1_ps(yBase[c + 5]));
      __m256 r6 = transpose2dApplyVecAvx2F32_<Op, SwapXY>(_mm256_loadu_ps(tp + 6 * tColStride), _mm256_set1_ps(yBase[c + 6]));
      __m256 r7 = transpose2dApplyVecAvx2F32_<Op, SwapXY>(_mm256_loadu_ps(tp + 7 * tColStride), _mm256_set1_ps(yBase[c + 7]));
      __m256 t0 = _mm256_unpacklo_ps(r0, r1);
      __m256 t1 = _mm256_unpackhi_ps(r0, r1);
      __m256 t2 = _mm256_unpacklo_ps(r2, r3);
      __m256 t3 = _mm256_unpackhi_ps(r2, r3);
      __m256 t4 = _mm256_unpacklo_ps(r4, r5);
      __m256 t5 = _mm256_unpackhi_ps(r4, r5);
      __m256 t6 = _mm256_unpacklo_ps(r6, r7);
      __m256 t7 = _mm256_unpackhi_ps(r6, r7);
      __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
      __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
      __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
      __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
      __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
      __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
      __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
      __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));
      float* zp = zBase + r * cols + c;
      _mm256_storeu_ps(zp + 0 * cols, _mm256_permute2f128_ps(s0, s4, 0x20));
      _mm256_storeu_ps(zp + 1 * cols, _mm256_permute2f128_ps(s1, s5, 0x20));
      _mm256_storeu_ps(zp + 2 * cols, _mm256_permute2f128_ps(s2, s6, 0x20));
      _mm256_storeu_ps(zp + 3 * cols, _mm256_permute2f128_ps(s3, s7, 0x20));
      _mm256_storeu_ps(zp + 4 * cols, _mm256_permute2f128_ps(s0, s4, 0x31));
      _mm256_storeu_ps(zp + 5 * cols, _mm256_permute2f128_ps(s1, s5, 0x31));
      _mm256_storeu_ps(zp + 6 * cols, _mm256_permute2f128_ps(s2, s6, 0x31));
      _mm256_storeu_ps(zp + 7 * cols, _mm256_permute2f128_ps(s3, s7, 0x31));
    }
    for (; c < cols; ++c) {
      const float* tp = tBase + c * tColStride + r;
      const float yv = yBase[c];
      for (sd::LongType k = 0; k < 8; ++k) {
        zBase[(r + k) * cols + c] = applyScalar(tp[k], yv);
      }
    }
  }
  for (; r < rStop; ++r) {
    float* zp = zBase + r * cols;
    for (sd::LongType c = 0; c < cols; ++c) {
      zp[c] = applyScalar(tBase[c * tColStride + r], yBase[c]);
    }
  }
}

template <StridedBinOp_ Op, bool SwapXY>
static __attribute__((target("avx2"))) void transpose2dScalarSliceAvx2F32_(
    const float* tBase, float sv, float* zBase,
    sd::LongType rStart, sd::LongType rStop, sd::LongType cols, sd::LongType tColStride) {
  auto applyScalar = [](float tv, float yv) -> float {
    if constexpr (Op == StridedBinOp_::ADD) return tv + yv;
    else if constexpr (Op == StridedBinOp_::MUL) return tv * yv;
    else if constexpr (Op == StridedBinOp_::SUB) return SwapXY ? (yv - tv) : (tv - yv);
    else return SwapXY ? (yv / tv) : (tv / yv);
  };
  const __m256 vSv = _mm256_set1_ps(sv);
  sd::LongType r = rStart;
  for (; r + 8 <= rStop; r += 8) {
    sd::LongType c = 0;
    for (; c + 8 <= cols; c += 8) {
      const float* tp = tBase + c * tColStride + r;
      __m256 r0 = transpose2dApplyVecAvx2F32_<Op, SwapXY>(_mm256_loadu_ps(tp + 0 * tColStride), vSv);
      __m256 r1 = transpose2dApplyVecAvx2F32_<Op, SwapXY>(_mm256_loadu_ps(tp + 1 * tColStride), vSv);
      __m256 r2 = transpose2dApplyVecAvx2F32_<Op, SwapXY>(_mm256_loadu_ps(tp + 2 * tColStride), vSv);
      __m256 r3 = transpose2dApplyVecAvx2F32_<Op, SwapXY>(_mm256_loadu_ps(tp + 3 * tColStride), vSv);
      __m256 r4 = transpose2dApplyVecAvx2F32_<Op, SwapXY>(_mm256_loadu_ps(tp + 4 * tColStride), vSv);
      __m256 r5 = transpose2dApplyVecAvx2F32_<Op, SwapXY>(_mm256_loadu_ps(tp + 5 * tColStride), vSv);
      __m256 r6 = transpose2dApplyVecAvx2F32_<Op, SwapXY>(_mm256_loadu_ps(tp + 6 * tColStride), vSv);
      __m256 r7 = transpose2dApplyVecAvx2F32_<Op, SwapXY>(_mm256_loadu_ps(tp + 7 * tColStride), vSv);
      __m256 t0 = _mm256_unpacklo_ps(r0, r1);
      __m256 t1 = _mm256_unpackhi_ps(r0, r1);
      __m256 t2 = _mm256_unpacklo_ps(r2, r3);
      __m256 t3 = _mm256_unpackhi_ps(r2, r3);
      __m256 t4 = _mm256_unpacklo_ps(r4, r5);
      __m256 t5 = _mm256_unpackhi_ps(r4, r5);
      __m256 t6 = _mm256_unpacklo_ps(r6, r7);
      __m256 t7 = _mm256_unpackhi_ps(r6, r7);
      __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
      __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
      __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
      __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
      __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
      __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
      __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
      __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));
      float* zp = zBase + r * cols + c;
      _mm256_storeu_ps(zp + 0 * cols, _mm256_permute2f128_ps(s0, s4, 0x20));
      _mm256_storeu_ps(zp + 1 * cols, _mm256_permute2f128_ps(s1, s5, 0x20));
      _mm256_storeu_ps(zp + 2 * cols, _mm256_permute2f128_ps(s2, s6, 0x20));
      _mm256_storeu_ps(zp + 3 * cols, _mm256_permute2f128_ps(s3, s7, 0x20));
      _mm256_storeu_ps(zp + 4 * cols, _mm256_permute2f128_ps(s0, s4, 0x31));
      _mm256_storeu_ps(zp + 5 * cols, _mm256_permute2f128_ps(s1, s5, 0x31));
      _mm256_storeu_ps(zp + 6 * cols, _mm256_permute2f128_ps(s2, s6, 0x31));
      _mm256_storeu_ps(zp + 7 * cols, _mm256_permute2f128_ps(s3, s7, 0x31));
    }
    for (; c < cols; ++c) {
      const float* tp = tBase + c * tColStride + r;
      for (sd::LongType k = 0; k < 8; ++k) {
        zBase[(r + k) * cols + c] = applyScalar(tp[k], sv);
      }
    }
  }
  for (; r < rStop; ++r) {
    float* zp = zBase + r * cols;
    for (sd::LongType c = 0; c < cols; ++c) {
      zp[c] = applyScalar(tBase[c * tColStride + r], sv);
    }
  }
}
#elif defined(__aarch64__)
template <StridedBinOp_ Op, bool SwapXY>
static void transpose2d1DLastSliceNeonF32_(
    const float* tBase, const float* yBase, float* zBase,
    sd::LongType rStart, sd::LongType rStop, sd::LongType cols, sd::LongType tColStride) {
  auto applyVec = [](float32x4_t tv, float32x4_t yv) -> float32x4_t {
    if constexpr (Op == StridedBinOp_::ADD) return vaddq_f32(tv, yv);
    else if constexpr (Op == StridedBinOp_::MUL) return vmulq_f32(tv, yv);
    else if constexpr (Op == StridedBinOp_::SUB) return SwapXY ? vsubq_f32(yv, tv) : vsubq_f32(tv, yv);
    else return SwapXY ? vdivq_f32(yv, tv) : vdivq_f32(tv, yv);
  };
  auto applyScalar = [](float tv, float yv) -> float {
    if constexpr (Op == StridedBinOp_::ADD) return tv + yv;
    else if constexpr (Op == StridedBinOp_::MUL) return tv * yv;
    else if constexpr (Op == StridedBinOp_::SUB) return SwapXY ? (yv - tv) : (tv - yv);
    else return SwapXY ? (yv / tv) : (tv / yv);
  };
  sd::LongType r = rStart;
  for (; r + 4 <= rStop; r += 4) {
    sd::LongType c = 0;
    for (; c + 4 <= cols; c += 4) {
      const float* tp = tBase + c * tColStride + r;
      float32x4_t r0 = applyVec(vld1q_f32(tp + 0 * tColStride), vdupq_n_f32(yBase[c + 0]));
      float32x4_t r1 = applyVec(vld1q_f32(tp + 1 * tColStride), vdupq_n_f32(yBase[c + 1]));
      float32x4_t r2 = applyVec(vld1q_f32(tp + 2 * tColStride), vdupq_n_f32(yBase[c + 2]));
      float32x4_t r3 = applyVec(vld1q_f32(tp + 3 * tColStride), vdupq_n_f32(yBase[c + 3]));
      float32x4x2_t a01 = vtrnq_f32(r0, r1);
      float32x4x2_t a23 = vtrnq_f32(r2, r3);
      float* zp = zBase + r * cols + c;
      vst1q_f32(zp + 0 * cols, vcombine_f32(vget_low_f32(a01.val[0]), vget_low_f32(a23.val[0])));
      vst1q_f32(zp + 1 * cols, vcombine_f32(vget_low_f32(a01.val[1]), vget_low_f32(a23.val[1])));
      vst1q_f32(zp + 2 * cols, vcombine_f32(vget_high_f32(a01.val[0]), vget_high_f32(a23.val[0])));
      vst1q_f32(zp + 3 * cols, vcombine_f32(vget_high_f32(a01.val[1]), vget_high_f32(a23.val[1])));
    }
    for (; c < cols; ++c) {
      const float* tp = tBase + c * tColStride + r;
      const float yv = yBase[c];
      for (sd::LongType k = 0; k < 4; ++k) {
        zBase[(r + k) * cols + c] = applyScalar(tp[k], yv);
      }
    }
  }
  for (; r < rStop; ++r) {
    float* zp = zBase + r * cols;
    for (sd::LongType c = 0; c < cols; ++c) {
      zp[c] = applyScalar(tBase[c * tColStride + r], yBase[c]);
    }
  }
}

template <StridedBinOp_ Op, bool SwapXY>
static void transpose2dScalarSliceNeonF32_(
    const float* tBase, float sv, float* zBase,
    sd::LongType rStart, sd::LongType rStop, sd::LongType cols, sd::LongType tColStride) {
  auto applyVec = [](float32x4_t tv, float32x4_t yv) -> float32x4_t {
    if constexpr (Op == StridedBinOp_::ADD) return vaddq_f32(tv, yv);
    else if constexpr (Op == StridedBinOp_::MUL) return vmulq_f32(tv, yv);
    else if constexpr (Op == StridedBinOp_::SUB) return SwapXY ? vsubq_f32(yv, tv) : vsubq_f32(tv, yv);
    else return SwapXY ? vdivq_f32(yv, tv) : vdivq_f32(tv, yv);
  };
  auto applyScalar = [](float tv, float yv) -> float {
    if constexpr (Op == StridedBinOp_::ADD) return tv + yv;
    else if constexpr (Op == StridedBinOp_::MUL) return tv * yv;
    else if constexpr (Op == StridedBinOp_::SUB) return SwapXY ? (yv - tv) : (tv - yv);
    else return SwapXY ? (yv / tv) : (tv / yv);
  };
  const float32x4_t vSv = vdupq_n_f32(sv);
  sd::LongType r = rStart;
  for (; r + 4 <= rStop; r += 4) {
    sd::LongType c = 0;
    for (; c + 4 <= cols; c += 4) {
      const float* tp = tBase + c * tColStride + r;
      float32x4_t r0 = applyVec(vld1q_f32(tp + 0 * tColStride), vSv);
      float32x4_t r1 = applyVec(vld1q_f32(tp + 1 * tColStride), vSv);
      float32x4_t r2 = applyVec(vld1q_f32(tp + 2 * tColStride), vSv);
      float32x4_t r3 = applyVec(vld1q_f32(tp + 3 * tColStride), vSv);
      float32x4x2_t a01 = vtrnq_f32(r0, r1);
      float32x4x2_t a23 = vtrnq_f32(r2, r3);
      float* zp = zBase + r * cols + c;
      vst1q_f32(zp + 0 * cols, vcombine_f32(vget_low_f32(a01.val[0]), vget_low_f32(a23.val[0])));
      vst1q_f32(zp + 1 * cols, vcombine_f32(vget_low_f32(a01.val[1]), vget_low_f32(a23.val[1])));
      vst1q_f32(zp + 2 * cols, vcombine_f32(vget_high_f32(a01.val[0]), vget_high_f32(a23.val[0])));
      vst1q_f32(zp + 3 * cols, vcombine_f32(vget_high_f32(a01.val[1]), vget_high_f32(a23.val[1])));
    }
    for (; c < cols; ++c) {
      const float* tp = tBase + c * tColStride + r;
      for (sd::LongType k = 0; k < 4; ++k) {
        zBase[(r + k) * cols + c] = applyScalar(tp[k], sv);
      }
    }
  }
  for (; r < rStop; ++r) {
    float* zp = zBase + r * cols;
    for (sd::LongType c = 0; c < cols; ++c) {
      zp[c] = applyScalar(tBase[c * tColStride + r], sv);
    }
  }
}
#endif

template <typename T, StridedBinOp_ Op>
static void binary1DLastStrided_(NDArray& x, NDArray& y, NDArray& z) {
  const auto* xShapeInfo = x.shapeInfo();
  const int rank = shape::rank(xShapeInfo);
  const sd::LongType* xShape = shape::shapeOf(xShapeInfo);
  const sd::LongType* xStride = shape::stride(xShapeInfo);
  const sd::LongType lastDim = y.lengthOf();
  const sd::LongType totalElems = z.lengthOf();
  if (rank <= 0 || lastDim <= 0 || totalElems <= 0 || (totalElems % lastDim) != 0) return;
  const T* xBase = reinterpret_cast<const T*>(x.buffer());
  const T* yBase = reinterpret_cast<const T*>(y.buffer());
  T* zBase = reinterpret_cast<T*>(z.buffer());
  if (xBase == nullptr || yBase == nullptr || zBase == nullptr) return;

#if ((defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))) || defined(__aarch64__)
  // Fast AVX2 8x8 / NEON 4x4 register-tiled transpose + 1D-last broadcast when x is a 2D-inner
  // transposed view [..., rows, cols] with strides (..., 1, tColStride) and y is dense [..., cols]
  // (e.g. Piper dp.flows permute(0,2,1) -> multiply(x, x_mask[1,1,256])).
  if constexpr (std::is_same<T, float>::value) {
    if (rank >= 2 && xBase != zBase && yBase != zBase) {
      const sd::LongType rows2d = xShape[rank - 2];
      const sd::LongType cols2d = xShape[rank - 1];
      if (cols2d == lastDim && rows2d >= 8 && cols2d >= 8 &&
          xStride[rank - 2] == 1 && xStride[rank - 1] >= rows2d) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        const bool simdOk = bfHasAvx2_();
#else
        const bool simdOk = true;
#endif
        if (simdOk) {
          const sd::LongType sliceElems = rows2d * cols2d;
          const sd::LongType numSlices = totalElems / sliceElems;
          const int batchRank = rank - 2;
          const sd::LongType tColStride = xStride[rank - 1];
          auto runSlice = [&](const float* tS, float* zS, sd::LongType r0, sd::LongType r1) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
            transpose2d1DLastSliceAvx2F32_<Op, false>(tS, yBase, zS, r0, r1, cols2d, tColStride);
#else
            transpose2d1DLastSliceNeonF32_<Op, false>(tS, yBase, zS, r0, r1, cols2d, tColStride);
#endif
          };
          if (numSlices == 1) {
            const sd::LongType rowBlocks = (rows2d + 7) / 8;
            const int nW = (totalElems >= 16384 && rowBlocks >= 2)
                               ? static_cast<int>(std::min<sd::LongType>(rowBlocks, bfPhysicalThreads_(totalElems, 8192)))
                               : 1;
            bool ranSpin = false;
            if (nW >= 2) {
              struct Trans1DCtx {
                decltype(&runSlice) fn;
                const float* tS;
                float* zS;
                sd::LongType rows2d;
                int workers;
              } tctx{&runSlice, xBase, zBase, rows2d, nW};
              auto taskFn = +[](int tid, void* raw) {
                auto* c = static_cast<Trans1DCtx*>(raw);
                const sd::LongType blk = (c->rows2d + 7) / 8;
                const sd::LongType b0 = (static_cast<sd::LongType>(tid) * blk) / c->workers;
                const sd::LongType b1 = (static_cast<sd::LongType>(tid + 1) * blk) / c->workers;
                const sd::LongType r0 = std::min<sd::LongType>(c->rows2d, b0 * 8);
                const sd::LongType r1 = std::min<sd::LongType>(c->rows2d, b1 * 8);
                if (r0 < r1) (*c->fn)(c->tS, c->zS, r0, r1);
              };
              ranSpin = (nW <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                            ? sd::detail::tryRunCpuDecodeSpinTasks(nW, taskFn, &tctx)
                            : (nW <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                               sd::detail::tryRunCpuWideSpinTasks(nW, taskFn, &tctx));
            }
            if (!ranSpin) runSlice(xBase, zBase, 0, rows2d);
            return;
          }
          sd::LongType coords[SD_MAX_RANK];
          for (sd::LongType sl = 0; sl < numSlices; ++sl) {
            INDEX2COORDS(sl, batchRank, xShape, coords);
            sd::LongType tOff = 0;
            for (int d = 0; d < batchRank; ++d) tOff += coords[d] * xStride[d];
            runSlice(xBase + tOff, zBase + sl * sliceElems, 0, rows2d);
          }
          return;
        }
      }
    }
  }
#endif

  const sd::LongType numRows = totalElems / lastDim;
  const int outerRank = rank - 1;
  const sd::LongType xInnerStride = xStride[rank - 1];
  for (sd::LongType row = 0; row < numRows; ++row) {
    sd::LongType xOff = 0;
    if (outerRank > 0) {
      sd::LongType rem = row;
      for (int d = outerRank - 1; d >= 0; --d) {
        const sd::LongType dim = xShape[d];
        const sd::LongType coord = (dim > 1) ? (rem % dim) : 0;
        rem = (dim > 1) ? (rem / dim) : rem;
        xOff += coord * xStride[d];
      }
    }
    const T* xr = xBase + xOff;
    T* zr = zBase + row * lastDim;
    if (xInnerStride == 1) {
      for (sd::LongType i = 0; i < lastDim; ++i) {
        if constexpr (Op == StridedBinOp_::ADD) zr[i] = xr[i] + yBase[i];
        else if constexpr (Op == StridedBinOp_::SUB) zr[i] = xr[i] - yBase[i];
        else if constexpr (Op == StridedBinOp_::MUL) zr[i] = xr[i] * yBase[i];
        else zr[i] = sd::math::sd_quotient<T>(xr[i], yBase[i]);
      }
    } else {
      for (sd::LongType i = 0; i < lastDim; ++i) {
        const T xv = xr[i * xInnerStride];
        if constexpr (Op == StridedBinOp_::ADD) zr[i] = xv + yBase[i];
        else if constexpr (Op == StridedBinOp_::SUB) zr[i] = xv - yBase[i];
        else if constexpr (Op == StridedBinOp_::MUL) zr[i] = xv * yBase[i];
        else zr[i] = sd::math::sd_quotient<T>(xv, yBase[i]);
      }
    }
  }
}

template <typename T>
static void add1DLastStrided_(NDArray& x, NDArray& y, NDArray& z) {
  binary1DLastStrided_<T, StridedBinOp_::ADD>(x, y, z);
}
template <typename T>
static void sub1DLastStrided_(NDArray& x, NDArray& y, NDArray& z) {
  binary1DLastStrided_<T, StridedBinOp_::SUB>(x, y, z);
}
template <typename T>
static void mul1DLastStrided_(NDArray& x, NDArray& y, NDArray& z) {
  binary1DLastStrided_<T, StridedBinOp_::MUL>(x, y, z);
}
template <typename T>
static void div1DLastStrided_(NDArray& x, NDArray& y, NDArray& z) {
  binary1DLastStrided_<T, StridedBinOp_::DIV>(x, y, z);
}

template <StridedBinOp_ Op, bool SwapXY>
static void scalarStridedF32Impl_(NDArray& x, float sv, NDArray& z) {
  const auto* xShapeInfo = x.shapeInfo();
  const int rank = shape::rank(xShapeInfo);
  const sd::LongType* xShape = shape::shapeOf(xShapeInfo);
  const sd::LongType* xStride = shape::stride(xShapeInfo);
  const sd::LongType totalElems = z.lengthOf();
  const float* xBase = reinterpret_cast<const float*>(x.buffer());
  float* zBase = reinterpret_cast<float*>(z.buffer());
  if (rank <= 0 || totalElems <= 0 || xBase == nullptr || zBase == nullptr) return;

#if ((defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))) || defined(__aarch64__)
  if (rank >= 2 && xBase != zBase) {
    const sd::LongType rows2d = xShape[rank - 2];
    const sd::LongType cols2d = xShape[rank - 1];
    if (rows2d >= 8 && cols2d >= 8 && xStride[rank - 2] == 1 && xStride[rank - 1] >= rows2d) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
      const bool simdOk = bfHasAvx2_();
#else
      const bool simdOk = true;
#endif
      if (simdOk) {
        const sd::LongType sliceElems = rows2d * cols2d;
        const sd::LongType numSlices = totalElems / sliceElems;
        const int batchRank = rank - 2;
        const sd::LongType tColStride = xStride[rank - 1];
        auto runSlice = [&](const float* tS, float* zS, sd::LongType r0, sd::LongType r1) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
          transpose2dScalarSliceAvx2F32_<Op, SwapXY>(tS, sv, zS, r0, r1, cols2d, tColStride);
#else
          transpose2dScalarSliceNeonF32_<Op, SwapXY>(tS, sv, zS, r0, r1, cols2d, tColStride);
#endif
        };
        if (numSlices == 1) {
          const sd::LongType rowBlocks = (rows2d + 7) / 8;
          const int nW = (totalElems >= 16384 && rowBlocks >= 2)
                             ? static_cast<int>(std::min<sd::LongType>(rowBlocks, bfPhysicalThreads_(totalElems, 8192)))
                             : 1;
          bool ranSpin = false;
          if (nW >= 2) {
            struct TransScCtx {
              decltype(&runSlice) fn;
              const float* tS;
              float* zS;
              sd::LongType rows2d;
              int workers;
            } tctx{&runSlice, xBase, zBase, rows2d, nW};
            auto taskFn = +[](int tid, void* raw) {
              auto* c = static_cast<TransScCtx*>(raw);
              const sd::LongType blk = (c->rows2d + 7) / 8;
              const sd::LongType b0 = (static_cast<sd::LongType>(tid) * blk) / c->workers;
              const sd::LongType b1 = (static_cast<sd::LongType>(tid + 1) * blk) / c->workers;
              const sd::LongType r0 = std::min<sd::LongType>(c->rows2d, b0 * 8);
              const sd::LongType r1 = std::min<sd::LongType>(c->rows2d, b1 * 8);
              if (r0 < r1) (*c->fn)(c->tS, c->zS, r0, r1);
            };
            ranSpin = (nW <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                          ? sd::detail::tryRunCpuDecodeSpinTasks(nW, taskFn, &tctx)
                          : (nW <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                             sd::detail::tryRunCpuWideSpinTasks(nW, taskFn, &tctx));
          }
          if (!ranSpin) runSlice(xBase, zBase, 0, rows2d);
          return;
        }
        sd::LongType coords[SD_MAX_RANK];
        for (sd::LongType sl = 0; sl < numSlices; ++sl) {
          INDEX2COORDS(sl, batchRank, xShape, coords);
          sd::LongType tOff = 0;
          for (int d = 0; d < batchRank; ++d) tOff += coords[d] * xStride[d];
          runSlice(xBase + tOff, zBase + sl * sliceElems, 0, rows2d);
        }
        return;
      }
    }
  }
#endif

  const sd::LongType lastDim = xShape[rank - 1];
  const sd::LongType numRows = totalElems / lastDim;
  const int outerRank = rank - 1;
  const sd::LongType xInnerStride = xStride[rank - 1];
  for (sd::LongType row = 0; row < numRows; ++row) {
    sd::LongType xOff = 0;
    if (outerRank > 0) {
      sd::LongType rem = row;
      for (int d = outerRank - 1; d >= 0; --d) {
        const sd::LongType dim = xShape[d];
        const sd::LongType coord = (dim > 1) ? (rem % dim) : 0;
        rem = (dim > 1) ? (rem / dim) : rem;
        xOff += coord * xStride[d];
      }
    }
    const float* xr = xBase + xOff;
    float* zr = zBase + row * lastDim;
    for (sd::LongType i = 0; i < lastDim; ++i) {
      const float xv = xr[i * xInnerStride];
      if constexpr (Op == StridedBinOp_::ADD) zr[i] = xv + sv;
      else if constexpr (Op == StridedBinOp_::MUL) zr[i] = xv * sv;
      else if constexpr (Op == StridedBinOp_::SUB) zr[i] = SwapXY ? (sv - xv) : (xv - sv);
      else zr[i] = SwapXY ? (sv / xv) : (xv / sv);
    }
  }
}

SD_LIB_HIDDEN void fusedScalarStridedF32(NDArray& x, float scalar, NDArray& z, int opCode, bool swapXY) {
  if (opCode == 0) scalarStridedF32Impl_<StridedBinOp_::ADD, false>(x, scalar, z);
  else if (opCode == 2) scalarStridedF32Impl_<StridedBinOp_::MUL, false>(x, scalar, z);
  else if (opCode == 1) {
    if (swapXY) scalarStridedF32Impl_<StridedBinOp_::SUB, true>(x, scalar, z);
    else scalarStridedF32Impl_<StridedBinOp_::SUB, false>(x, scalar, z);
  } else {
    if (swapXY) scalarStridedF32Impl_<StridedBinOp_::DIV, true>(x, scalar, z);
    else scalarStridedF32Impl_<StridedBinOp_::DIV, false>(x, scalar, z);
  }
}

void fusedAdd1DLast(NDArray& x, NDArray& y, NDArray& z) {
  const sd::LongType lastDim = y.lengthOf();
  // Guard lastDim before the division to avoid UB (divide-by-zero) on empty arrays.
  if (lastDim == 0 || (x.lengthOf() % lastDim) != 0) return;
  const sd::LongType numRows = x.lengthOf() / lastDim;
  void* xBuf = x.buffer();
  void* yBuf = y.buffer();
  void* zBuf = z.buffer();
  if (xBuf == nullptr || yBuf == nullptr || zBuf == nullptr || numRows == 0) return;
  if (!shape::isDenseRowMajor(x.shapeInfo())) {
    BUILD_SINGLE_SELECTOR(x.dataType(), add1DLastStrided_, (x, y, z), SD_COMMON_TYPES);
    return;
  }
  BUILD_SINGLE_SELECTOR(x.dataType(), add1DLast_, (xBuf, yBuf, zBuf, numRows, lastDim), SD_COMMON_TYPES);
}

void fusedSubtract1DLast(NDArray& x, NDArray& y, NDArray& z) {
  const sd::LongType lastDim = y.lengthOf();
  if (lastDim == 0 || (x.lengthOf() % lastDim) != 0) return;
  const sd::LongType numRows = x.lengthOf() / lastDim;
  void* xBuf = x.buffer();
  void* yBuf = y.buffer();
  void* zBuf = z.buffer();
  if (xBuf == nullptr || yBuf == nullptr || zBuf == nullptr || numRows == 0) return;
  if (!shape::isDenseRowMajor(x.shapeInfo())) {
    BUILD_SINGLE_SELECTOR(x.dataType(), sub1DLastStrided_, (x, y, z), SD_COMMON_TYPES);
    return;
  }
  BUILD_SINGLE_SELECTOR(x.dataType(), subtract1DLast_, (xBuf, yBuf, zBuf, numRows, lastDim), SD_COMMON_TYPES);
}

void fusedMultiply1DLast(NDArray& x, NDArray& y, NDArray& z) {
  const sd::LongType lastDim = y.lengthOf();
  // Guard lastDim before the division to avoid UB (divide-by-zero) on empty arrays.
  if (lastDim == 0 || (x.lengthOf() % lastDim) != 0) return;
  const sd::LongType numRows = x.lengthOf() / lastDim;
  void* xBuf = x.buffer();
  void* yBuf = y.buffer();
  void* zBuf = z.buffer();
  if (xBuf == nullptr || yBuf == nullptr || zBuf == nullptr || numRows == 0) return;
  if (!shape::isDenseRowMajor(x.shapeInfo())) {
    BUILD_SINGLE_SELECTOR(x.dataType(), mul1DLastStrided_, (x, y, z), SD_COMMON_TYPES);
    return;
  }
  BUILD_SINGLE_SELECTOR(x.dataType(), multiply1DLast_, (xBuf, yBuf, zBuf, numRows, lastDim), SD_COMMON_TYPES);
}

void fusedDivide1DLast(NDArray& x, NDArray& y, NDArray& z) {
  const sd::LongType lastDim = y.lengthOf();
  if (lastDim == 0 || (x.lengthOf() % lastDim) != 0) return;
  const sd::LongType numRows = x.lengthOf() / lastDim;
  void* xBuf = x.buffer();
  void* yBuf = y.buffer();
  void* zBuf = z.buffer();
  if (xBuf == nullptr || yBuf == nullptr || zBuf == nullptr || numRows == 0) return;
  if (!shape::isDenseRowMajor(x.shapeInfo())) {
    BUILD_SINGLE_SELECTOR(x.dataType(), div1DLastStrided_, (x, y, z), SD_COMMON_TYPES);
    return;
  }
  BUILD_SINGLE_SELECTOR(x.dataType(), divide1DLast_, (xBuf, yBuf, zBuf, numRows, lastDim), SD_COMMON_TYPES);
}

template <typename T>
static void addRowBroadcast_(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim) {
  const T* x = reinterpret_cast<const T*>(vx);
  const T* y = reinterpret_cast<const T*>(vy);
  T* z = reinterpret_cast<T*>(vz);
  const sd::LongType totalElems = numRows * lastDim;

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if constexpr (std::is_same<T, float>::value) {
    if (bfHasAvx2_()) {
      bfDispatchRows_(x, y, z, numRows, lastDim, addRowBroadcastRangeAvx2F32_);
      return;
    }
  } else if constexpr (std::is_same<T, float16>::value) {
    if (bfHasAvx2F16c_()) {
      bfDispatchRows_(x, y, z, numRows, lastDim, addRowBroadcastRangeAvx2F16_);
      return;
    }
  }
#elif defined(__aarch64__)
  if constexpr (std::is_same<T, float>::value) {
    bfDispatchRows_(x, y, z, numRows, lastDim, addRowBroadcastRangeNeonF32_);
    return;
  }
#endif

  auto func = PRAGMA_THREADS_FOR {
    for (auto row = start; row < stop; ++row) {
      const T* xRow = x + row * lastDim;
      T* zRow = z + row * lastDim;
      const T yr = y[row];
      PRAGMA_OMP_SIMD
      for (sd::LongType i = 0; i < lastDim; ++i) zRow[i] = xRow[i] + yr;
    }
  };
  if (numRows <= 1 || totalElems <= 32768) {
    func(0, 0, numRows, 1);
  } else {
    const sd::LongType minRows = std::max<sd::LongType>(1, 8192 / std::max<sd::LongType>(1, lastDim));
    samediff::Threads::parallel_tad(func, 0, numRows, 1, bfPhysicalThreads_(numRows, minRows));
  }
}

template <typename T>
static void subtractRowBroadcast_(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim) {
  const T* x = reinterpret_cast<const T*>(vx);
  const T* y = reinterpret_cast<const T*>(vy);
  T* z = reinterpret_cast<T*>(vz);
  const sd::LongType totalElems = numRows * lastDim;

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if constexpr (std::is_same<T, float>::value) {
    if (bfHasAvx2_()) {
      bfDispatchRows_(x, y, z, numRows, lastDim, subRowBroadcastRangeAvx2F32_);
      return;
    }
  } else if constexpr (std::is_same<T, float16>::value) {
    if (bfHasAvx2F16c_()) {
      bfDispatchRows_(x, y, z, numRows, lastDim, subRowBroadcastRangeAvx2F16_);
      return;
    }
  }
#elif defined(__aarch64__)
  if constexpr (std::is_same<T, float>::value) {
    bfDispatchRows_(x, y, z, numRows, lastDim, subRowBroadcastRangeNeonF32_);
    return;
  }
#endif

  auto func = PRAGMA_THREADS_FOR {
    for (auto row = start; row < stop; ++row) {
      const T* xRow = x + row * lastDim;
      T* zRow = z + row * lastDim;
      const T yr = y[row];
      PRAGMA_OMP_SIMD
      for (sd::LongType i = 0; i < lastDim; ++i) zRow[i] = xRow[i] - yr;
    }
  };
  if (numRows <= 1 || totalElems <= 32768) {
    func(0, 0, numRows, 1);
  } else {
    const sd::LongType minRows = std::max<sd::LongType>(1, 8192 / std::max<sd::LongType>(1, lastDim));
    samediff::Threads::parallel_tad(func, 0, numRows, 1, bfPhysicalThreads_(numRows, minRows));
  }
}

template <typename T>
static void multiplyRowBroadcast_(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim) {
  const T* x = reinterpret_cast<const T*>(vx);
  const T* y = reinterpret_cast<const T*>(vy);
  T* z = reinterpret_cast<T*>(vz);
  const sd::LongType totalElems = numRows * lastDim;

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if constexpr (std::is_same<T, float>::value) {
    if (bfHasAvx2_()) {
      bfDispatchRows_(x, y, z, numRows, lastDim, mulRowBroadcastRangeAvx2F32_);
      return;
    }
  } else if constexpr (std::is_same<T, float16>::value) {
    if (bfHasAvx2F16c_()) {
      bfDispatchRows_(x, y, z, numRows, lastDim, mulRowBroadcastRangeAvx2F16_);
      return;
    }
  }
#elif defined(__aarch64__)
  if constexpr (std::is_same<T, float>::value) {
    bfDispatchRows_(x, y, z, numRows, lastDim, mulRowBroadcastRangeNeonF32_);
    return;
  }
#endif

  auto func = PRAGMA_THREADS_FOR {
    for (auto row = start; row < stop; ++row) {
      const T* xRow = x + row * lastDim;
      T* zRow = z + row * lastDim;
      const T yr = y[row];
      PRAGMA_OMP_SIMD
      for (sd::LongType i = 0; i < lastDim; ++i) zRow[i] = xRow[i] * yr;
    }
  };
  if (numRows <= 1 || totalElems <= 32768) {
    func(0, 0, numRows, 1);
  } else {
    const sd::LongType minRows = std::max<sd::LongType>(1, 8192 / std::max<sd::LongType>(1, lastDim));
    samediff::Threads::parallel_tad(func, 0, numRows, 1, bfPhysicalThreads_(numRows, minRows));
  }
}

template <typename T>
static void divideRowBroadcast_(const void* vx, const void* vy, void* vz, sd::LongType numRows, sd::LongType lastDim) {
  const T* x = reinterpret_cast<const T*>(vx);
  const T* y = reinterpret_cast<const T*>(vy);
  T* z = reinterpret_cast<T*>(vz);
  const sd::LongType totalElems = numRows * lastDim;

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
  if constexpr (std::is_same<T, float>::value) {
    if (bfHasAvx2_()) {
      bfDispatchRows_(x, y, z, numRows, lastDim, divRowBroadcastRangeAvx2F32_);
      return;
    }
  } else if constexpr (std::is_same<T, float16>::value) {
    if (bfHasAvx2F16c_()) {
      bfDispatchRows_(x, y, z, numRows, lastDim, divRowBroadcastRangeAvx2F16_);
      return;
    }
  }
#elif defined(__aarch64__)
  if constexpr (std::is_same<T, float>::value) {
    bfDispatchRows_(x, y, z, numRows, lastDim, divRowBroadcastRangeNeonF32_);
    return;
  }
#endif

  auto func = PRAGMA_THREADS_FOR {
    for (auto row = start; row < stop; ++row) {
      const T* xRow = x + row * lastDim;
      T* zRow = z + row * lastDim;
      const T yr = y[row];
      PRAGMA_OMP_SIMD
      for (sd::LongType i = 0; i < lastDim; ++i) zRow[i] = sd::math::sd_quotient<T>(xRow[i], yr);
    }
  };
  if (numRows <= 1 || totalElems <= 32768) {
    func(0, 0, numRows, 1);
  } else {
    const sd::LongType minRows = std::max<sd::LongType>(1, 8192 / std::max<sd::LongType>(1, lastDim));
    samediff::Threads::parallel_tad(func, 0, numRows, 1, bfPhysicalThreads_(numRows, minRows));
  }
}

void fusedAddRowBroadcast(NDArray& x, NDArray& y, NDArray& z) {
  const sd::LongType lastDim = x.sizeAt(-1);
  if (lastDim == 0) return;
  const sd::LongType numRows = x.lengthOf() / lastDim;
  void* xBuf = x.buffer();
  void* yBuf = y.buffer();
  void* zBuf = z.buffer();
  if (xBuf == nullptr || yBuf == nullptr || zBuf == nullptr || numRows == 0) return;
  if (!shape::isDenseRowMajor(x.shapeInfo()) || !shape::isDenseRowMajor(y.shapeInfo())) {
    BUILD_SINGLE_SELECTOR(x.dataType(), addRowBroadcastStrided_, (x, y, z), SD_COMMON_TYPES);
    return;
  }
  BUILD_SINGLE_SELECTOR(x.dataType(), addRowBroadcast_, (xBuf, yBuf, zBuf, numRows, lastDim), SD_COMMON_TYPES);
}

void fusedSubtractRowBroadcast(NDArray& x, NDArray& y, NDArray& z) {
  const sd::LongType lastDim = x.sizeAt(-1);
  if (lastDim == 0) return;
  const sd::LongType numRows = x.lengthOf() / lastDim;
  void* xBuf = x.buffer();
  void* yBuf = y.buffer();
  void* zBuf = z.buffer();
  if (xBuf == nullptr || yBuf == nullptr || zBuf == nullptr || numRows == 0) return;
  if (!shape::isDenseRowMajor(x.shapeInfo()) || !shape::isDenseRowMajor(y.shapeInfo())) {
    BUILD_SINGLE_SELECTOR(x.dataType(), subRowBroadcastStrided_, (x, y, z), SD_COMMON_TYPES);
    return;
  }
  BUILD_SINGLE_SELECTOR(x.dataType(), subtractRowBroadcast_, (xBuf, yBuf, zBuf, numRows, lastDim), SD_COMMON_TYPES);
}

void fusedMultiplyRowBroadcast(NDArray& x, NDArray& y, NDArray& z) {
  const sd::LongType lastDim = x.sizeAt(-1);
  if (lastDim == 0) return;
  const sd::LongType numRows = x.lengthOf() / lastDim;
  void* xBuf = x.buffer();
  void* yBuf = y.buffer();
  void* zBuf = z.buffer();
  if (xBuf == nullptr || yBuf == nullptr || zBuf == nullptr || numRows == 0) return;
  if (!shape::isDenseRowMajor(x.shapeInfo()) || !shape::isDenseRowMajor(y.shapeInfo())) {
    BUILD_SINGLE_SELECTOR(x.dataType(), mulRowBroadcastStrided_, (x, y, z), SD_COMMON_TYPES);
    return;
  }
  BUILD_SINGLE_SELECTOR(x.dataType(), multiplyRowBroadcast_, (xBuf, yBuf, zBuf, numRows, lastDim), SD_COMMON_TYPES);
}

void fusedDivideRowBroadcast(NDArray& x, NDArray& y, NDArray& z) {
  const sd::LongType lastDim = x.sizeAt(-1);
  if (lastDim == 0) return;
  const sd::LongType numRows = x.lengthOf() / lastDim;
  void* xBuf = x.buffer();
  void* yBuf = y.buffer();
  void* zBuf = z.buffer();
  if (xBuf == nullptr || yBuf == nullptr || zBuf == nullptr || numRows == 0) return;
  if (!shape::isDenseRowMajor(x.shapeInfo()) || !shape::isDenseRowMajor(y.shapeInfo())) {
    BUILD_SINGLE_SELECTOR(x.dataType(), divRowBroadcastStrided_, (x, y, z), SD_COMMON_TYPES);
    return;
  }
  BUILD_SINGLE_SELECTOR(x.dataType(), divideRowBroadcast_, (xBuf, yBuf, zBuf, numRows, lastDim), SD_COMMON_TYPES);
}

//////////////////////////////////////////////////////////////////////////
// General row-wise SIMD broadcast (arbitrary right-aligned ranks & strides,
// outer-product [...,M,1] op [...,1,N], dense row-major output z)

template <typename T, StridedBinOp_ Op>
static void binaryBroadcastGeneralImpl_(const void* vx, const void* vy, void* vz,
                                        const sd::LongType* zShape, const sd::LongType* xS,
                                        const sd::LongType* yS, int zRank, sd::LongType totalElems) {
  const T* xBase = reinterpret_cast<const T*>(vx);
  const T* yBase = reinterpret_cast<const T*>(vy);
  T* zBase = reinterpret_cast<T*>(vz);
  const sd::LongType innerLen = zShape[zRank - 1];
  if (innerLen <= 0 || totalElems <= 0) return;
  const sd::LongType numRows = totalElems / innerLen;
  const int outerRank = zRank - 1;
  const sd::LongType xInner = xS[zRank - 1];
  const sd::LongType yInner = yS[zRank - 1];

  const bool useAvx2F32 =
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
      std::is_same<T, float>::value && bfHasAvx2_();
#else
      false;
#endif
  const bool useAvx2F16 =
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
      std::is_same<T, float16>::value && bfHasAvx2F16c_();
#else
      false;
#endif

  auto runRowRange = [&](sd::LongType rStart, sd::LongType rStop) {
    sd::LongType coords[SD_MAX_RANK];
    sd::LongType xOff = 0;
    sd::LongType yOff = 0;
    if (outerRank > 0) {
      INDEX2COORDS(rStart, outerRank, zShape, coords);
      for (int d = 0; d < outerRank; ++d) {
        xOff += coords[d] * xS[d];
        yOff += coords[d] * yS[d];
      }
    }
    for (sd::LongType row = rStart; row < rStop; ++row) {
      const T* xRow = xBase + xOff;
      const T* yRow = yBase + yOff;
      T* zRow = zBase + row * innerLen;

      if (xInner == 1 && yInner == 1) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        if constexpr (std::is_same<T, float>::value) {
          if (useAvx2F32) {
            if constexpr (Op == StridedBinOp_::ADD) addContigRangeAvx2F32_(xRow, yRow, zRow, 0, innerLen);
            else if constexpr (Op == StridedBinOp_::SUB) subContigRangeAvx2F32_(xRow, yRow, zRow, 0, innerLen);
            else if constexpr (Op == StridedBinOp_::MUL) mulContigRangeAvx2F32_(xRow, yRow, zRow, 0, innerLen);
            else divContigRangeAvx2F32_(xRow, yRow, zRow, 0, innerLen);
            goto advance_odometer;
          }
        } else if constexpr (std::is_same<T, float16>::value) {
          if (useAvx2F16) {
            if constexpr (Op == StridedBinOp_::ADD) addContigRangeAvx2F16_(xRow, yRow, zRow, 0, innerLen);
            else if constexpr (Op == StridedBinOp_::SUB) subContigRangeAvx2F16_(xRow, yRow, zRow, 0, innerLen);
            else if constexpr (Op == StridedBinOp_::MUL) mulContigRangeAvx2F16_(xRow, yRow, zRow, 0, innerLen);
            else divContigRangeAvx2F16_(xRow, yRow, zRow, 0, innerLen);
            goto advance_odometer;
          }
        }
#elif defined(__aarch64__)
        if constexpr (std::is_same<T, float>::value) {
          if constexpr (Op == StridedBinOp_::ADD) addContigRangeNeonF32_(xRow, yRow, zRow, 0, innerLen);
          else if constexpr (Op == StridedBinOp_::SUB) subContigRangeNeonF32_(xRow, yRow, zRow, 0, innerLen);
          else if constexpr (Op == StridedBinOp_::MUL) mulContigRangeNeonF32_(xRow, yRow, zRow, 0, innerLen);
          else divContigRangeNeonF32_(xRow, yRow, zRow, 0, innerLen);
          goto advance_odometer;
        }
#endif
        PRAGMA_OMP_SIMD
        for (sd::LongType i = 0; i < innerLen; ++i) {
          if constexpr (Op == StridedBinOp_::ADD) zRow[i] = xRow[i] + yRow[i];
          else if constexpr (Op == StridedBinOp_::SUB) zRow[i] = xRow[i] - yRow[i];
          else if constexpr (Op == StridedBinOp_::MUL) zRow[i] = xRow[i] * yRow[i];
          else zRow[i] = sd::math::sd_quotient<T>(xRow[i], yRow[i]);
        }
      } else if (xInner == 1 && yInner == 0) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        if constexpr (std::is_same<T, float>::value) {
          if (useAvx2F32) {
            if constexpr (Op == StridedBinOp_::ADD) addRowBroadcastRangeAvx2F32_(xRow, yRow, zRow, 0, 1, innerLen);
            else if constexpr (Op == StridedBinOp_::SUB) subRowBroadcastRangeAvx2F32_(xRow, yRow, zRow, 0, 1, innerLen);
            else if constexpr (Op == StridedBinOp_::MUL) mulRowBroadcastRangeAvx2F32_(xRow, yRow, zRow, 0, 1, innerLen);
            else divRowBroadcastRangeAvx2F32_(xRow, yRow, zRow, 0, 1, innerLen);
            goto advance_odometer;
          }
        } else if constexpr (std::is_same<T, float16>::value) {
          if (useAvx2F16) {
            if constexpr (Op == StridedBinOp_::ADD) addRowBroadcastRangeAvx2F16_(xRow, yRow, zRow, 0, 1, innerLen);
            else if constexpr (Op == StridedBinOp_::SUB) subRowBroadcastRangeAvx2F16_(xRow, yRow, zRow, 0, 1, innerLen);
            else if constexpr (Op == StridedBinOp_::MUL) mulRowBroadcastRangeAvx2F16_(xRow, yRow, zRow, 0, 1, innerLen);
            else divRowBroadcastRangeAvx2F16_(xRow, yRow, zRow, 0, 1, innerLen);
            goto advance_odometer;
          }
        }
#elif defined(__aarch64__)
        if constexpr (std::is_same<T, float>::value) {
          if constexpr (Op == StridedBinOp_::ADD) addRowBroadcastRangeNeonF32_(xRow, yRow, zRow, 0, 1, innerLen);
          else if constexpr (Op == StridedBinOp_::SUB) subRowBroadcastRangeNeonF32_(xRow, yRow, zRow, 0, 1, innerLen);
          else if constexpr (Op == StridedBinOp_::MUL) mulRowBroadcastRangeNeonF32_(xRow, yRow, zRow, 0, 1, innerLen);
          else divRowBroadcastRangeNeonF32_(xRow, yRow, zRow, 0, 1, innerLen);
          goto advance_odometer;
        }
#endif
        const T sy = *yRow;
        PRAGMA_OMP_SIMD
        for (sd::LongType i = 0; i < innerLen; ++i) {
          if constexpr (Op == StridedBinOp_::ADD) zRow[i] = xRow[i] + sy;
          else if constexpr (Op == StridedBinOp_::SUB) zRow[i] = xRow[i] - sy;
          else if constexpr (Op == StridedBinOp_::MUL) zRow[i] = xRow[i] * sy;
          else zRow[i] = sd::math::sd_quotient<T>(xRow[i], sy);
        }
      } else if (xInner == 0 && yInner == 1) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        if constexpr ((Op == StridedBinOp_::ADD || Op == StridedBinOp_::MUL) && std::is_same<T, float>::value) {
          if (useAvx2F32) {
            if constexpr (Op == StridedBinOp_::ADD) addRowBroadcastRangeAvx2F32_(yRow, xRow, zRow, 0, 1, innerLen);
            else mulRowBroadcastRangeAvx2F32_(yRow, xRow, zRow, 0, 1, innerLen);
            goto advance_odometer;
          }
        } else if constexpr ((Op == StridedBinOp_::ADD || Op == StridedBinOp_::MUL) && std::is_same<T, float16>::value) {
          if (useAvx2F16) {
            if constexpr (Op == StridedBinOp_::ADD) addRowBroadcastRangeAvx2F16_(yRow, xRow, zRow, 0, 1, innerLen);
            else mulRowBroadcastRangeAvx2F16_(yRow, xRow, zRow, 0, 1, innerLen);
            goto advance_odometer;
          }
        }
#elif defined(__aarch64__)
        if constexpr ((Op == StridedBinOp_::ADD || Op == StridedBinOp_::MUL) && std::is_same<T, float>::value) {
          if constexpr (Op == StridedBinOp_::ADD) addRowBroadcastRangeNeonF32_(yRow, xRow, zRow, 0, 1, innerLen);
          else mulRowBroadcastRangeNeonF32_(yRow, xRow, zRow, 0, 1, innerLen);
          goto advance_odometer;
        }
#endif
        const T sx = *xRow;
        PRAGMA_OMP_SIMD
        for (sd::LongType i = 0; i < innerLen; ++i) {
          if constexpr (Op == StridedBinOp_::ADD) zRow[i] = sx + yRow[i];
          else if constexpr (Op == StridedBinOp_::SUB) zRow[i] = sx - yRow[i];
          else if constexpr (Op == StridedBinOp_::MUL) zRow[i] = sx * yRow[i];
          else zRow[i] = sd::math::sd_quotient<T>(sx, yRow[i]);
        }
      } else if (xInner == 0 && yInner == 0) {
        const T val = [&]() -> T {
          if constexpr (Op == StridedBinOp_::ADD) return (*xRow) + (*yRow);
          else if constexpr (Op == StridedBinOp_::SUB) return (*xRow) - (*yRow);
          else if constexpr (Op == StridedBinOp_::MUL) return (*xRow) * (*yRow);
          else return sd::math::sd_quotient<T>(*xRow, *yRow);
        }();
        PRAGMA_OMP_SIMD
        for (sd::LongType i = 0; i < innerLen; ++i) zRow[i] = val;
      } else {
        for (sd::LongType i = 0; i < innerLen; ++i) {
          const T xv = xRow[i * xInner];
          const T yv = yRow[i * yInner];
          if constexpr (Op == StridedBinOp_::ADD) zRow[i] = xv + yv;
          else if constexpr (Op == StridedBinOp_::SUB) zRow[i] = xv - yv;
          else if constexpr (Op == StridedBinOp_::MUL) zRow[i] = xv * yv;
          else zRow[i] = sd::math::sd_quotient<T>(xv, yv);
        }
      }

    advance_odometer:
      for (int d = outerRank - 1; d >= 0; --d) {
        if (++coords[d] < zShape[d]) {
          xOff += xS[d];
          yOff += yS[d];
          break;
        }
        coords[d] = 0;
        xOff -= (zShape[d] - 1) * xS[d];
        yOff -= (zShape[d] - 1) * yS[d];
      }
    }
  };

  if (numRows <= 1 || totalElems <= 32768) {
    runRowRange(0, numRows);
  } else {
    const sd::LongType minRows = std::max<sd::LongType>(1, 16384 / std::max<sd::LongType>(1, innerLen));
    const int nW = static_cast<int>(bfPhysicalThreads_(numRows, minRows));
    bool ranSpin = false;
    if (nW >= 2) {
      struct GenBcastCtx {
        decltype(&runRowRange) fn;
        sd::LongType numRows;
        int workers;
      } gctx{&runRowRange, numRows, nW};
      auto spinTask = +[](int tid, void* raw) {
        auto* c = static_cast<GenBcastCtx*>(raw);
        const sd::LongType r0 = (static_cast<sd::LongType>(tid) * c->numRows) / c->workers;
        const sd::LongType r1 = (static_cast<sd::LongType>(tid + 1) * c->numRows) / c->workers;
        if (r0 < r1) (*c->fn)(r0, r1);
      };
      ranSpin = (nW <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                    ? sd::detail::tryRunCpuDecodeSpinTasks(nW, spinTask, &gctx)
                    : (nW <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                       sd::detail::tryRunCpuWideSpinTasks(nW, spinTask, &gctx));
    }
    if (!ranSpin) {
      auto rowFunc = PRAGMA_THREADS_FOR { runRowRange(start, stop); };
      samediff::Threads::parallel_tad(rowFunc, 0, numRows, 1, nW);
    }
  }
}

template <typename T>
static void addBroadcastGeneral_(const void* vx, const void* vy, void* vz, const sd::LongType* zShape,
                                 const sd::LongType* xS, const sd::LongType* yS, int zRank, sd::LongType totalElems) {
  binaryBroadcastGeneralImpl_<T, StridedBinOp_::ADD>(vx, vy, vz, zShape, xS, yS, zRank, totalElems);
}
template <typename T>
static void subBroadcastGeneral_(const void* vx, const void* vy, void* vz, const sd::LongType* zShape,
                                 const sd::LongType* xS, const sd::LongType* yS, int zRank, sd::LongType totalElems) {
  binaryBroadcastGeneralImpl_<T, StridedBinOp_::SUB>(vx, vy, vz, zShape, xS, yS, zRank, totalElems);
}
template <typename T>
static void mulBroadcastGeneral_(const void* vx, const void* vy, void* vz, const sd::LongType* zShape,
                                 const sd::LongType* xS, const sd::LongType* yS, int zRank, sd::LongType totalElems) {
  binaryBroadcastGeneralImpl_<T, StridedBinOp_::MUL>(vx, vy, vz, zShape, xS, yS, zRank, totalElems);
}
template <typename T>
static void divBroadcastGeneral_(const void* vx, const void* vy, void* vz, const sd::LongType* zShape,
                                 const sd::LongType* xS, const sd::LongType* yS, int zRank, sd::LongType totalElems) {
  binaryBroadcastGeneralImpl_<T, StridedBinOp_::DIV>(vx, vy, vz, zShape, xS, yS, zRank, totalElems);
}

static bool prepareGeneralBroadcast_(NDArray& x, NDArray& y, NDArray& z, sd::LongType (&zShapeOut)[SD_MAX_RANK],
                                     sd::LongType (&xSOut)[SD_MAX_RANK], sd::LongType (&ySOut)[SD_MAX_RANK],
                                     int& zRankOut, sd::LongType& totalElemsOut) {
  if (x.isEmpty() || y.isEmpty() || z.isEmpty()) return false;
  const DataType dt = x.dataType();
  if (dt != y.dataType() || dt != z.dataType() || dt == DataType::BOOL) return false;
  if (!(DataTypeUtils::isR(dt) || DataTypeUtils::isZ(dt))) return false;
  if (!shape::isDenseRowMajor(z.shapeInfo())) return false;
  void* xBuf = x.buffer();
  void* yBuf = y.buffer();
  void* zBuf = z.buffer();
  if (xBuf == nullptr || yBuf == nullptr || zBuf == nullptr) return false;
  if (xBuf == zBuf || yBuf == zBuf) return false;

  const auto* xSI = x.shapeInfo();
  const auto* ySI = y.shapeInfo();
  const auto* zSI = z.shapeInfo();
  const int xRank = shape::rank(xSI);
  const int yRank = shape::rank(ySI);
  const int zRank = shape::rank(zSI);
  if (zRank < 1 || zRank > SD_MAX_RANK || xRank < 0 || xRank > zRank || yRank < 0 || yRank > zRank) return false;
  const sd::LongType totalElems = shape::length(zSI);
  if (totalElems <= 0) return false;

  const sd::LongType* xShape = shape::shapeOf(xSI);
  const sd::LongType* yShape = shape::shapeOf(ySI);
  const sd::LongType* zShape = shape::shapeOf(zSI);
  const sd::LongType* xStride = shape::stride(xSI);
  const sd::LongType* yStride = shape::stride(ySI);
  const int xPad = zRank - xRank;
  const int yPad = zRank - yRank;

  for (int d = 0; d < zRank; ++d) {
    const sd::LongType zd = zShape[d];
    if (zd <= 0) return false;
    const sd::LongType xd = (d < xPad) ? 1 : xShape[d - xPad];
    const sd::LongType yd = (d < yPad) ? 1 : yShape[d - yPad];
    if ((xd != zd && xd != 1) || (yd != zd && yd != 1)) return false;
    zShapeOut[d] = zd;
    xSOut[d] = (d < xPad || xd == 1) ? 0 : xStride[d - xPad];
    ySOut[d] = (d < yPad || yd == 1) ? 0 : yStride[d - yPad];
  }
  zRankOut = zRank;
  totalElemsOut = totalElems;
  return true;
}

bool tryFusedAddBroadcastGeneral(NDArray& x, NDArray& y, NDArray& z) {
  sd::LongType zShape[SD_MAX_RANK], xS[SD_MAX_RANK], yS[SD_MAX_RANK];
  int zRank = 0;
  sd::LongType totalElems = 0;
  if (!prepareGeneralBroadcast_(x, y, z, zShape, xS, yS, zRank, totalElems)) return false;
  BUILD_SINGLE_SELECTOR(x.dataType(), addBroadcastGeneral_,
                        (x.buffer(), y.buffer(), z.buffer(), zShape, xS, yS, zRank, totalElems), SD_NUMERIC_TYPES);
  return true;
}

bool tryFusedSubtractBroadcastGeneral(NDArray& x, NDArray& y, NDArray& z) {
  sd::LongType zShape[SD_MAX_RANK], xS[SD_MAX_RANK], yS[SD_MAX_RANK];
  int zRank = 0;
  sd::LongType totalElems = 0;
  if (!prepareGeneralBroadcast_(x, y, z, zShape, xS, yS, zRank, totalElems)) return false;
  BUILD_SINGLE_SELECTOR(x.dataType(), subBroadcastGeneral_,
                        (x.buffer(), y.buffer(), z.buffer(), zShape, xS, yS, zRank, totalElems), SD_NUMERIC_TYPES);
  return true;
}

bool tryFusedMultiplyBroadcastGeneral(NDArray& x, NDArray& y, NDArray& z) {
  sd::LongType zShape[SD_MAX_RANK], xS[SD_MAX_RANK], yS[SD_MAX_RANK];
  int zRank = 0;
  sd::LongType totalElems = 0;
  if (!prepareGeneralBroadcast_(x, y, z, zShape, xS, yS, zRank, totalElems)) return false;
  BUILD_SINGLE_SELECTOR(x.dataType(), mulBroadcastGeneral_,
                        (x.buffer(), y.buffer(), z.buffer(), zShape, xS, yS, zRank, totalElems), SD_NUMERIC_TYPES);
  return true;
}

bool tryFusedDivideBroadcastGeneral(NDArray& x, NDArray& y, NDArray& z) {
  sd::LongType zShape[SD_MAX_RANK], xS[SD_MAX_RANK], yS[SD_MAX_RANK];
  int zRank = 0;
  sd::LongType totalElems = 0;
  if (!prepareGeneralBroadcast_(x, y, z, zShape, xS, yS, zRank, totalElems)) return false;
  BUILD_SINGLE_SELECTOR(x.dataType(), divBroadcastGeneral_,
                        (x.buffer(), y.buffer(), z.buffer(), zShape, xS, yS, zRank, totalElems), SD_NUMERIC_TYPES);
  return true;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
