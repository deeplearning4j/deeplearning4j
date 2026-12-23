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
// @author raver119@gmail.com
// @author Yurii Shyrma (iuriish@yahoo.com)
//
#include "../MmulHelper.h"

#include <array/NDArrayFactory.h>
#include <algorithm>

#include <execution/Threads.h>
#include <ops/declarable/helpers/matmul.h>
#include <cfenv>
#include <helpers/BlasHelper.h>
#include <helpers/ShapeUtils.h>
#include <ops/op_types.h>
#if defined(HAVE_MKL)
#include <helpers/MklBlasHelper.h>
#endif
#include <system/Environment.h>
#include <system/env_functions.h>
#include <system/openmp_pragmas.h>
#include <graph/DspDiagnostics.h>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#include <helpers/cpu/x86_cpu_features.h>
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif
namespace sd {
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
// Runtime-dispatched AVX2+F16C helpers for FP16 and mixed FP16/FP32 GEMM/GEMV.
// nd4jcpu compiles with -march=x86-64 (SSE2 only), so every AVX2/F16C loop lives
// in a standalone target-attributed function (no C++ lambdas inside) guarded by
// __builtin_cpu_supports("avx2") && cpuSupportsF16c().
static inline __attribute__((always_inline, target("avx2"))) float mmulHsumAvx2_(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 sum = _mm_add_ps(lo, hi);
  __m128 shuf = _mm_movehdup_ps(sum);
  sum = _mm_add_ps(sum, shuf);
  shuf = _mm_movehl_ps(shuf, sum);
  sum = _mm_add_ss(sum, shuf);
  return _mm_cvtss_f32(sum);
}

static constexpr int MMUL_F16_TILE_N = 128;

// Exact non-contracting k-outer n-inner AVX2+F16C tile for row-major FP16 GEMM:
// bit-identical to scalar `accum[n] += aVal * static_cast<float>(bRow[n])`.
static __attribute__((target("avx2,f16c"))) void usualGemmF16RowMajorTile_(
    const uint16_t* aRow, const uint16_t* B, uint16_t* C,
    sd::LongType m, sd::LongType M, sd::LongType K, sd::LongType N,
    sd::LongType n0, sd::LongType n1, bool cRowMajor,
    float alphaZ, float betaZ, bool betaPresent) {
  const sd::LongType cnt = n1 - n0;
  alignas(32) float accum[MMUL_F16_TILE_N];
  std::memset(accum, 0, static_cast<size_t>(cnt) * sizeof(float));

  for (sd::LongType k = 0; k < K; ++k) {
    const float aVal = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(aRow[k]))));
    const __m256 vA = _mm256_set1_ps(aVal);
    const uint16_t* bPtr = B + k * N + n0;
    sd::LongType j = 0;
    for (; j + 16 <= cnt; j += 16) {
      const __m256 b0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bPtr + j)));
      const __m256 b1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bPtr + j + 8)));
      __m256 p0 = _mm256_mul_ps(vA, b0);
      __m256 p1 = _mm256_mul_ps(vA, b1);
      asm("" : "+x"(p0), "+x"(p1));
      __m256 a0 = _mm256_add_ps(_mm256_load_ps(accum + j), p0);
      __m256 a1 = _mm256_add_ps(_mm256_load_ps(accum + j + 8), p1);
      asm("" : "+x"(a0), "+x"(a1));
      _mm256_store_ps(accum + j, a0);
      _mm256_store_ps(accum + j + 8, a1);
    }
    for (; j + 8 <= cnt; j += 8) {
      const __m256 b0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bPtr + j)));
      __m256 p0 = _mm256_mul_ps(vA, b0);
      asm("" : "+x"(p0));
      __m256 a0 = _mm256_add_ps(_mm256_load_ps(accum + j), p0);
      asm("" : "+x"(a0));
      _mm256_store_ps(accum + j, a0);
    }
    for (; j < cnt; ++j) {
      const float bVal = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(bPtr[j]))));
      float prod = aVal * bVal;
      asm("" : "+x"(prod));
      float next = accum[j] + prod;
      asm("" : "+x"(next));
      accum[j] = next;
    }
  }

  const __m256 vAlpha = _mm256_set1_ps(alphaZ);
  const __m256 vBeta = _mm256_set1_ps(betaZ);
  if (cRowMajor) {
    uint16_t* cPtr = C + m * N + n0;
    sd::LongType j = 0;
    for (; j + 8 <= cnt; j += 8) {
      __m256 v = _mm256_mul_ps(vAlpha, _mm256_load_ps(accum + j));
      if (betaPresent) {
        __m256 cOld = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cPtr + j)));
        v = _mm256_add_ps(v, _mm256_mul_ps(vBeta, cOld));
      }
      const __m128i outH = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(cPtr + j), outH);
    }
    for (; j < cnt; ++j) {
      float v = alphaZ * accum[j];
      if (betaPresent) {
        const float cOld = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(cPtr[j]))));
        v += betaZ * cOld;
      }
      cPtr[j] = static_cast<uint16_t>(_mm_cvtsi128_si32(
          _mm_cvtps_ph(_mm_set_ss(v), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
    }
  } else {
    for (sd::LongType j = 0; j < cnt; ++j) {
      uint16_t& dst = C[m + (n0 + j) * M];
      float v = alphaZ * accum[j];
      if (betaPresent) {
        const float cOld = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(dst))));
        v += betaZ * cOld;
      }
      dst = static_cast<uint16_t>(_mm_cvtsi128_si32(
          _mm_cvtps_ph(_mm_set_ss(v), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
    }
  }
}

static inline __attribute__((always_inline, target("avx2,f16c"))) void usualGemmF16StoreOne_(
    uint16_t* C, sd::LongType m, sd::LongType M, sd::LongType N, sd::LongType n,
    bool cRowMajor, float sum, float alphaZ, float betaZ, bool betaPresent) {
  uint16_t& dst = cRowMajor ? C[m * N + n] : C[m + n * M];
  float v = alphaZ * sum;
  if (betaPresent) {
    const float cOld = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(dst))));
    v += betaZ * cOld;
  }
  dst = static_cast<uint16_t>(_mm_cvtsi128_si32(
      _mm_cvtps_ph(_mm_set_ss(v), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
}

static __attribute__((target("avx2,f16c"))) void usualGemmF16ConvertRow_(
    const uint16_t* src, float* dst, sd::LongType K) {
  sd::LongType k = 0;
  for (; k + 8 <= K; k += 8) {
    _mm256_storeu_ps(dst + k, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + k))));
  }
  for (; k < K; ++k) {
    dst[k] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(src[k]))));
  }
}

// AVX2+F16C 4-column unrolled contiguous dot product for row-major A [M,K] (pre-converted F32) x col-major B [K,N] (i.e. B^T [N,K]).
static __attribute__((target("avx2,f16c"))) void usualGemmF16ColMajorBBlock_(
    const float* aRowF32, const uint16_t* B, uint16_t* C,
    sd::LongType m, sd::LongType M, sd::LongType K, sd::LongType N,
    sd::LongType n0, sd::LongType n1, bool cRowMajor,
    float alphaZ, float betaZ, bool betaPresent) {
  sd::LongType n = n0;
  for (; n + 4 <= n1; n += 4) {
    const uint16_t* b0 = B + (n + 0) * K;
    const uint16_t* b1 = B + (n + 1) * K;
    const uint16_t* b2 = B + (n + 2) * K;
    const uint16_t* b3 = B + (n + 3) * K;
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    sd::LongType k = 0;
    for (; k + 8 <= K; k += 8) {
      const __m256 vA = _mm256_loadu_ps(aRowF32 + k);
      s0 = _mm256_add_ps(s0, _mm256_mul_ps(vA, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b0 + k)))));
      s1 = _mm256_add_ps(s1, _mm256_mul_ps(vA, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b1 + k)))));
      s2 = _mm256_add_ps(s2, _mm256_mul_ps(vA, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b2 + k)))));
      s3 = _mm256_add_ps(s3, _mm256_mul_ps(vA, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b3 + k)))));
    }
    float r0 = mmulHsumAvx2_(s0);
    float r1 = mmulHsumAvx2_(s1);
    float r2 = mmulHsumAvx2_(s2);
    float r3 = mmulHsumAvx2_(s3);
    for (; k < K; ++k) {
      const float av = aRowF32[k];
      r0 += av * _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(b0[k]))));
      r1 += av * _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(b1[k]))));
      r2 += av * _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(b2[k]))));
      r3 += av * _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(b3[k]))));
    }
    usualGemmF16StoreOne_(C, m, M, N, n + 0, cRowMajor, r0, alphaZ, betaZ, betaPresent);
    usualGemmF16StoreOne_(C, m, M, N, n + 1, cRowMajor, r1, alphaZ, betaZ, betaPresent);
    usualGemmF16StoreOne_(C, m, M, N, n + 2, cRowMajor, r2, alphaZ, betaZ, betaPresent);
    usualGemmF16StoreOne_(C, m, M, N, n + 3, cRowMajor, r3, alphaZ, betaZ, betaPresent);
  }
  for (; n < n1; ++n) {
    const uint16_t* b0 = B + n * K;
    __m256 s0 = _mm256_setzero_ps();
    sd::LongType k = 0;
    for (; k + 8 <= K; k += 8) {
      const __m256 vA = _mm256_loadu_ps(aRowF32 + k);
      s0 = _mm256_add_ps(s0, _mm256_mul_ps(vA, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b0 + k)))));
    }
    float r0 = mmulHsumAvx2_(s0);
    for (; k < K; ++k) {
      r0 += aRowF32[k] * _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(b0[k]))));
    }
    usualGemmF16StoreOne_(C, m, M, N, n, cRowMajor, r0, alphaZ, betaZ, betaPresent);
  }
}

static __attribute__((target("avx2,f16c"))) void mixedGemvF16RowBlockAvx2_(
    const uint16_t* weights, const float* xVals, float* sums,
    sd::LongType depth, sd::LongType depthStride, sd::LongType count) {
  std::memset(sums, 0, static_cast<size_t>(count) * sizeof(float));
  for (sd::LongType k = 0; k < depth; ++k) {
    const float xv = xVals[k];
    const __m256 vX = _mm256_set1_ps(xv);
    const uint16_t* wRow = weights + k * depthStride;
    sd::LongType r = 0;
    for (; r + 16 <= count; r += 16) {
      const __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wRow + r)));
      const __m256 w1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wRow + r + 8)));
      __m256 p0 = _mm256_mul_ps(w0, vX);
      __m256 p1 = _mm256_mul_ps(w1, vX);
      asm("" : "+x"(p0), "+x"(p1));
      __m256 s0 = _mm256_add_ps(_mm256_load_ps(sums + r), p0);
      __m256 s1 = _mm256_add_ps(_mm256_load_ps(sums + r + 8), p1);
      asm("" : "+x"(s0), "+x"(s1));
      _mm256_store_ps(sums + r, s0);
      _mm256_store_ps(sums + r + 8, s1);
    }
    for (; r + 8 <= count; r += 8) {
      const __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wRow + r)));
      __m256 p0 = _mm256_mul_ps(w0, vX);
      asm("" : "+x"(p0));
      __m256 s0 = _mm256_add_ps(_mm256_load_ps(sums + r), p0);
      asm("" : "+x"(s0));
      _mm256_store_ps(sums + r, s0);
    }
    for (; r < count; ++r) {
      const float wv = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(wRow[r]))));
      float prod = wv * xv;
      asm("" : "+x"(prod));
      float next = sums[r] + prod;
      asm("" : "+x"(next));
      sums[r] = next;
    }
  }
}

static __attribute__((target("avx2,f16c"))) void mixedGemvF16DepthMajorAvx2_(
    const uint16_t* weights, const float* xVals, float* outSums,
    sd::LongType rowStart, sd::LongType rowStop, sd::LongType depth, sd::LongType rowStride) {
  sd::LongType row = rowStart;
  for (; row + 4 <= rowStop; row += 4) {
    const uint16_t* w0 = weights + (row + 0) * rowStride;
    const uint16_t* w1 = weights + (row + 1) * rowStride;
    const uint16_t* w2 = weights + (row + 2) * rowStride;
    const uint16_t* w3 = weights + (row + 3) * rowStride;
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    sd::LongType k = 0;
    for (; k + 8 <= depth; k += 8) {
      const __m256 vX = _mm256_loadu_ps(xVals + k);
      s0 = _mm256_add_ps(s0, _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + k))), vX));
      s1 = _mm256_add_ps(s1, _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + k))), vX));
      s2 = _mm256_add_ps(s2, _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w2 + k))), vX));
      s3 = _mm256_add_ps(s3, _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w3 + k))), vX));
    }
    float r0 = mmulHsumAvx2_(s0);
    float r1 = mmulHsumAvx2_(s1);
    float r2 = mmulHsumAvx2_(s2);
    float r3 = mmulHsumAvx2_(s3);
    for (; k < depth; ++k) {
      const float xv = xVals[k];
      r0 += _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(w0[k])))) * xv;
      r1 += _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(w1[k])))) * xv;
      r2 += _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(w2[k])))) * xv;
      r3 += _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(w3[k])))) * xv;
    }
    outSums[row - rowStart + 0] = r0;
    outSums[row - rowStart + 1] = r1;
    outSums[row - rowStart + 2] = r2;
    outSums[row - rowStart + 3] = r3;
  }
  for (; row < rowStop; ++row) {
    const uint16_t* w0 = weights + row * rowStride;
    __m256 s0 = _mm256_setzero_ps();
    sd::LongType k = 0;
    for (; k + 8 <= depth; k += 8) {
      const __m256 vX = _mm256_loadu_ps(xVals + k);
      s0 = _mm256_add_ps(s0, _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + k))), vX));
    }
    float r0 = mmulHsumAvx2_(s0);
    for (; k < depth; ++k) {
      r0 += _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(w0[k])))) * xVals[k];
    }
    outSums[row - rowStart] = r0;
  }
}

// ─── AVX2 BFLOAT16 GEMM/GEMV helpers (0-ULP bit-exact RNE + canonical NaN 0x7FC0) ───
static inline __attribute__((always_inline, target("avx2"))) __m256 mmulLoadBf16x8Avx2_(const uint16_t* p) {
  return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))), 16));
}

static inline __attribute__((always_inline, target("avx2"))) float mmulLoadBf16Scalar_(uint16_t bits) {
  uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

static inline __attribute__((always_inline, target("avx2"))) uint16_t mmulStoreBf16Scalar_(float v) {
  if (v != v) return static_cast<uint16_t>(0x7FC0u);
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(uint32_t));
  const uint32_t lsb = (u >> 16) & 1u;
  return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

static inline __attribute__((always_inline, target("avx2"))) __m128i mmulStoreBf16x8Avx2_(__m256 vf) {
  const __m256i vOne = _mm256_set1_epi32(1);
  const __m256i vBias = _mm256_set1_epi32(0x7fff);
  const __m256i vCanonNan = _mm256_set1_epi32(0x7FC0);
  const __m256i isNan = _mm256_castps_si256(_mm256_cmp_ps(vf, vf, _CMP_UNORD_Q));
  const __m256i u = _mm256_castps_si256(vf);
  const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), vOne);
  const __m256i rounded = _mm256_srli_epi32(_mm256_add_epi32(u, _mm256_add_epi32(vBias, lsb)), 16);
  const __m256i res32 = _mm256_blendv_epi8(rounded, vCanonNan, isNan);
  return _mm_packus_epi32(_mm256_castsi256_si128(res32), _mm256_extracti128_si256(res32, 1));
}

static inline __attribute__((always_inline, target("avx2"))) void usualGemmBf16StoreOne_(
    uint16_t* C, sd::LongType m, sd::LongType M, sd::LongType N, sd::LongType n,
    bool cRowMajor, float sum, float alphaZ, float betaZ, bool betaPresent) {
  uint16_t& dst = cRowMajor ? C[m * N + n] : C[m + n * M];
  float v = alphaZ * sum;
  if (betaPresent) {
    v += betaZ * mmulLoadBf16Scalar_(dst);
  }
  dst = mmulStoreBf16Scalar_(v);
}

static __attribute__((target("avx2"))) void usualGemmBf16ConvertRow_(
    const uint16_t* src, float* dst, sd::LongType K) {
  sd::LongType k = 0;
  for (; k + 8 <= K; k += 8) {
    _mm256_storeu_ps(dst + k, mmulLoadBf16x8Avx2_(src + k));
  }
  for (; k < K; ++k) {
    dst[k] = mmulLoadBf16Scalar_(src[k]);
  }
}

static __attribute__((target("avx2"))) void usualGemmBf16RowMajorTile_(
    const uint16_t* aRow, const uint16_t* B, uint16_t* C,
    sd::LongType m, sd::LongType M, sd::LongType K, sd::LongType N,
    sd::LongType n0, sd::LongType n1, bool cRowMajor,
    float alphaZ, float betaZ, bool betaPresent) {
  const sd::LongType cnt = n1 - n0;
  alignas(32) float accum[MMUL_F16_TILE_N];
  std::memset(accum, 0, static_cast<size_t>(cnt) * sizeof(float));

  for (sd::LongType k = 0; k < K; ++k) {
    const float aVal = mmulLoadBf16Scalar_(aRow[k]);
    const __m256 vA = _mm256_set1_ps(aVal);
    const uint16_t* bPtr = B + k * N + n0;
    sd::LongType j = 0;
    for (; j + 16 <= cnt; j += 16) {
      const __m256 b0 = mmulLoadBf16x8Avx2_(bPtr + j);
      const __m256 b1 = mmulLoadBf16x8Avx2_(bPtr + j + 8);
      __m256 p0 = _mm256_mul_ps(vA, b0);
      __m256 p1 = _mm256_mul_ps(vA, b1);
      asm("" : "+x"(p0), "+x"(p1));
      __m256 a0 = _mm256_add_ps(_mm256_load_ps(accum + j), p0);
      __m256 a1 = _mm256_add_ps(_mm256_load_ps(accum + j + 8), p1);
      asm("" : "+x"(a0), "+x"(a1));
      _mm256_store_ps(accum + j, a0);
      _mm256_store_ps(accum + j + 8, a1);
    }
    for (; j + 8 <= cnt; j += 8) {
      const __m256 b0 = mmulLoadBf16x8Avx2_(bPtr + j);
      __m256 p0 = _mm256_mul_ps(vA, b0);
      asm("" : "+x"(p0));
      __m256 a0 = _mm256_add_ps(_mm256_load_ps(accum + j), p0);
      asm("" : "+x"(a0));
      _mm256_store_ps(accum + j, a0);
    }
    for (; j < cnt; ++j) {
      float prod = aVal * mmulLoadBf16Scalar_(bPtr[j]);
      asm("" : "+x"(prod));
      float next = accum[j] + prod;
      asm("" : "+x"(next));
      accum[j] = next;
    }
  }

  const __m256 vAlpha = _mm256_set1_ps(alphaZ);
  const __m256 vBeta = _mm256_set1_ps(betaZ);
  if (cRowMajor) {
    uint16_t* cPtr = C + m * N + n0;
    sd::LongType j = 0;
    for (; j + 8 <= cnt; j += 8) {
      __m256 v = _mm256_mul_ps(vAlpha, _mm256_load_ps(accum + j));
      if (betaPresent) {
        __m256 cOld = mmulLoadBf16x8Avx2_(cPtr + j);
        v = _mm256_add_ps(v, _mm256_mul_ps(vBeta, cOld));
      }
      _mm_storeu_si128(reinterpret_cast<__m128i*>(cPtr + j), mmulStoreBf16x8Avx2_(v));
    }
    for (; j < cnt; ++j) {
      float v = alphaZ * accum[j];
      if (betaPresent) v += betaZ * mmulLoadBf16Scalar_(cPtr[j]);
      cPtr[j] = mmulStoreBf16Scalar_(v);
    }
  } else {
    for (sd::LongType j = 0; j < cnt; ++j) {
      uint16_t& dst = C[m + (n0 + j) * M];
      float v = alphaZ * accum[j];
      if (betaPresent) v += betaZ * mmulLoadBf16Scalar_(dst);
      dst = mmulStoreBf16Scalar_(v);
    }
  }
}

static __attribute__((target("avx2"))) void usualGemmBf16ColMajorBBlock_(
    const float* aRowF32, const uint16_t* B, uint16_t* C,
    sd::LongType m, sd::LongType M, sd::LongType K, sd::LongType N,
    sd::LongType n0, sd::LongType n1, bool cRowMajor,
    float alphaZ, float betaZ, bool betaPresent) {
  sd::LongType n = n0;
  for (; n + 4 <= n1; n += 4) {
    const uint16_t* b0 = B + (n + 0) * K;
    const uint16_t* b1 = B + (n + 1) * K;
    const uint16_t* b2 = B + (n + 2) * K;
    const uint16_t* b3 = B + (n + 3) * K;
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    sd::LongType k = 0;
    for (; k + 8 <= K; k += 8) {
      const __m256 vA = _mm256_loadu_ps(aRowF32 + k);
      s0 = _mm256_add_ps(s0, _mm256_mul_ps(vA, mmulLoadBf16x8Avx2_(b0 + k)));
      s1 = _mm256_add_ps(s1, _mm256_mul_ps(vA, mmulLoadBf16x8Avx2_(b1 + k)));
      s2 = _mm256_add_ps(s2, _mm256_mul_ps(vA, mmulLoadBf16x8Avx2_(b2 + k)));
      s3 = _mm256_add_ps(s3, _mm256_mul_ps(vA, mmulLoadBf16x8Avx2_(b3 + k)));
    }
    float r0 = mmulHsumAvx2_(s0);
    float r1 = mmulHsumAvx2_(s1);
    float r2 = mmulHsumAvx2_(s2);
    float r3 = mmulHsumAvx2_(s3);
    for (; k < K; ++k) {
      const float av = aRowF32[k];
      r0 += av * mmulLoadBf16Scalar_(b0[k]);
      r1 += av * mmulLoadBf16Scalar_(b1[k]);
      r2 += av * mmulLoadBf16Scalar_(b2[k]);
      r3 += av * mmulLoadBf16Scalar_(b3[k]);
    }
    usualGemmBf16StoreOne_(C, m, M, N, n + 0, cRowMajor, r0, alphaZ, betaZ, betaPresent);
    usualGemmBf16StoreOne_(C, m, M, N, n + 1, cRowMajor, r1, alphaZ, betaZ, betaPresent);
    usualGemmBf16StoreOne_(C, m, M, N, n + 2, cRowMajor, r2, alphaZ, betaZ, betaPresent);
    usualGemmBf16StoreOne_(C, m, M, N, n + 3, cRowMajor, r3, alphaZ, betaZ, betaPresent);
  }
  for (; n < n1; ++n) {
    const uint16_t* b0 = B + n * K;
    __m256 s0 = _mm256_setzero_ps();
    sd::LongType k = 0;
    for (; k + 8 <= K; k += 8) {
      const __m256 vA = _mm256_loadu_ps(aRowF32 + k);
      s0 = _mm256_add_ps(s0, _mm256_mul_ps(vA, mmulLoadBf16x8Avx2_(b0 + k)));
    }
    float r0 = mmulHsumAvx2_(s0);
    for (; k < K; ++k) {
      r0 += aRowF32[k] * mmulLoadBf16Scalar_(b0[k]);
    }
    usualGemmBf16StoreOne_(C, m, M, N, n, cRowMajor, r0, alphaZ, betaZ, betaPresent);
  }
}

static __attribute__((target("avx2"))) void mixedGemvBf16RowBlockAvx2_(
    const uint16_t* weights, const float* xVals, float* sums,
    sd::LongType depth, sd::LongType depthStride, sd::LongType count) {
  std::memset(sums, 0, static_cast<size_t>(count) * sizeof(float));
  for (sd::LongType k = 0; k < depth; ++k) {
    const float xv = xVals[k];
    const __m256 vX = _mm256_set1_ps(xv);
    const uint16_t* wRow = weights + k * depthStride;
    sd::LongType r = 0;
    for (; r + 16 <= count; r += 16) {
      const __m256 w0 = mmulLoadBf16x8Avx2_(wRow + r);
      const __m256 w1 = mmulLoadBf16x8Avx2_(wRow + r + 8);
      __m256 p0 = _mm256_mul_ps(w0, vX);
      __m256 p1 = _mm256_mul_ps(w1, vX);
      asm("" : "+x"(p0), "+x"(p1));
      __m256 s0 = _mm256_add_ps(_mm256_load_ps(sums + r), p0);
      __m256 s1 = _mm256_add_ps(_mm256_load_ps(sums + r + 8), p1);
      asm("" : "+x"(s0), "+x"(s1));
      _mm256_store_ps(sums + r, s0);
      _mm256_store_ps(sums + r + 8, s1);
    }
    for (; r + 8 <= count; r += 8) {
      const __m256 w0 = mmulLoadBf16x8Avx2_(wRow + r);
      __m256 p0 = _mm256_mul_ps(w0, vX);
      asm("" : "+x"(p0));
      __m256 s0 = _mm256_add_ps(_mm256_load_ps(sums + r), p0);
      asm("" : "+x"(s0));
      _mm256_store_ps(sums + r, s0);
    }
    for (; r < count; ++r) {
      float prod = mmulLoadBf16Scalar_(wRow[r]) * xv;
      asm("" : "+x"(prod));
      float next = sums[r] + prod;
      asm("" : "+x"(next));
      sums[r] = next;
    }
  }
}

static __attribute__((target("avx2"))) void mixedGemvBf16DepthMajorAvx2_(
    const uint16_t* weights, const float* xVals, float* outSums,
    sd::LongType rowStart, sd::LongType rowStop, sd::LongType depth, sd::LongType rowStride) {
  sd::LongType row = rowStart;
  for (; row + 4 <= rowStop; row += 4) {
    const uint16_t* w0 = weights + (row + 0) * rowStride;
    const uint16_t* w1 = weights + (row + 1) * rowStride;
    const uint16_t* w2 = weights + (row + 2) * rowStride;
    const uint16_t* w3 = weights + (row + 3) * rowStride;
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    sd::LongType k = 0;
    for (; k + 8 <= depth; k += 8) {
      const __m256 vX = _mm256_loadu_ps(xVals + k);
      s0 = _mm256_add_ps(s0, _mm256_mul_ps(mmulLoadBf16x8Avx2_(w0 + k), vX));
      s1 = _mm256_add_ps(s1, _mm256_mul_ps(mmulLoadBf16x8Avx2_(w1 + k), vX));
      s2 = _mm256_add_ps(s2, _mm256_mul_ps(mmulLoadBf16x8Avx2_(w2 + k), vX));
      s3 = _mm256_add_ps(s3, _mm256_mul_ps(mmulLoadBf16x8Avx2_(w3 + k), vX));
    }
    float r0 = mmulHsumAvx2_(s0);
    float r1 = mmulHsumAvx2_(s1);
    float r2 = mmulHsumAvx2_(s2);
    float r3 = mmulHsumAvx2_(s3);
    for (; k < depth; ++k) {
      const float xv = xVals[k];
      r0 += mmulLoadBf16Scalar_(w0[k]) * xv;
      r1 += mmulLoadBf16Scalar_(w1[k]) * xv;
      r2 += mmulLoadBf16Scalar_(w2[k]) * xv;
      r3 += mmulLoadBf16Scalar_(w3[k]) * xv;
    }
    outSums[row - rowStart + 0] = r0;
    outSums[row - rowStart + 1] = r1;
    outSums[row - rowStart + 2] = r2;
    outSums[row - rowStart + 3] = r3;
  }
  for (; row < rowStop; ++row) {
    const uint16_t* w0 = weights + row * rowStride;
    __m256 s0 = _mm256_setzero_ps();
    sd::LongType k = 0;
    for (; k + 8 <= depth; k += 8) {
      const __m256 vX = _mm256_loadu_ps(xVals + k);
      s0 = _mm256_add_ps(s0, _mm256_mul_ps(mmulLoadBf16x8Avx2_(w0 + k), vX));
    }
    float r0 = mmulHsumAvx2_(s0);
    for (; k < depth; ++k) {
      r0 += mmulLoadBf16Scalar_(w0[k]) * xVals[k];
    }
    outSums[row - rowStart] = r0;
  }
}

// ============================================================================
// Bit-exact (0-ULP) AVX2+F16C+FMA kernels for MATMUL SERIAL_FMA (arithmetic=1).
// Every output element executes the exact sequential k=0..K-1 IEEE-754 FMA
// recurrence + rounded alpha multiply + optional beta FMA of matmulSerialElement.
// ============================================================================
template <typename T>
static inline __attribute__((always_inline, target("avx2,f16c,fma"))) float serialLoad1F32_(const T* ptr) {
  if constexpr (std::is_same<T, float>::value) {
    return *ptr;
  } else if constexpr (std::is_same<T, float16>::value) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
        static_cast<int>(*reinterpret_cast<const uint16_t*>(ptr)))));
  } else {
    return static_cast<float>(*ptr);
  }
}

template <typename T>
static inline __attribute__((always_inline, target("avx2,f16c,fma"))) __m256 serialLoad8F32_(const T* ptr) {
  if constexpr (std::is_same<T, float>::value) {
    return _mm256_loadu_ps(ptr);
  } else if constexpr (std::is_same<T, float16>::value) {
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr)));
  } else if constexpr (std::is_same<T, bfloat16>::value) {
    const __m128i u16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(u16), 16));
  } else {
    alignas(32) float tmp[8];
    for (int i = 0; i < 8; ++i) tmp[i] = static_cast<float>(ptr[i]);
    return _mm256_load_ps(tmp);
  }
}

template <typename Z>
static inline __attribute__((always_inline, target("avx2,f16c,fma"))) void serialStore1_(
    Z* dst, float sum, float alphaF, float betaF, bool betaPresent) {
  float res = alphaF * sum;
  asm("" : "+x"(res));
  if (betaPresent) {
    const float zOld = serialLoad1F32_<Z>(dst);
    res = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(betaF), _mm_set_ss(zOld), _mm_set_ss(res)));
  }
  if constexpr (std::is_same<Z, float16>::value) {
    *reinterpret_cast<uint16_t*>(dst) = static_cast<uint16_t>(
        _mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(res), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
  } else {
    *dst = static_cast<Z>(res);
  }
}

template <typename Z>
static inline __attribute__((always_inline, target("avx2,f16c,fma"))) void serialStore8_(
    Z* dst, __m256 sum, float alphaF, float betaF, bool betaPresent, sd::LongType znS) {
  __m256 res = _mm256_mul_ps(_mm256_set1_ps(alphaF), sum);
  asm("" : "+x"(res));
  if (betaPresent) {
    __m256 zOld;
    if (znS == 1) {
      zOld = serialLoad8F32_<Z>(dst);
    } else {
      alignas(32) float zTmp[8];
      for (int i = 0; i < 8; ++i) zTmp[i] = serialLoad1F32_<Z>(dst + i * znS);
      zOld = _mm256_load_ps(zTmp);
    }
    res = _mm256_fmadd_ps(_mm256_set1_ps(betaF), zOld, res);
  }
  if (znS == 1) {
    if constexpr (std::is_same<Z, float>::value) {
      _mm256_storeu_ps(dst, res);
      return;
    } else if constexpr (std::is_same<Z, float16>::value) {
      _mm_storeu_si128(reinterpret_cast<__m128i*>(dst),
                       _mm256_cvtps_ph(res, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
      return;
    }
  }
  alignas(32) float outTmp[8];
  _mm256_store_ps(outTmp, res);
  for (int i = 0; i < 8; ++i) dst[i * znS] = static_cast<Z>(outTmp[i]);
}

template <typename X>
static __attribute__((target("avx2,f16c,fma"))) void serialConvertRowF32_(
    const X* src, float* dst, sd::LongType K, sd::LongType xkS) {
  sd::LongType k = 0;
  if (xkS == 1) {
    for (; k + 8 <= K; k += 8) {
      _mm256_storeu_ps(dst + k, serialLoad8F32_<X>(src + k));
    }
  }
  for (; k < K; ++k) {
    dst[k] = serialLoad1F32_<X>(src + k * xkS);
  }
}

// Row-major Y (ynS == 1): exact k=0..K-1 serial FMA across 32/64 contiguous output columns.
template <typename Y, typename Z>
static __attribute__((target("avx2,f16c,fma"))) void serialGemmRowMajorYTile_(
    const float* aF32, sd::LongType mCount, const Y* yBase, Z* zBase,
    sd::LongType K, sd::LongType n0, sd::LongType n1,
    sd::LongType ykS, sd::LongType zmS, sd::LongType znS,
    float alphaF, float betaF, bool betaPresent) {
  const sd::LongType cnt = n1 - n0;
  if (mCount == 1 && cnt == 64) {
    __m256 c0 = _mm256_setzero_ps();
    __m256 c1 = _mm256_setzero_ps();
    __m256 c2 = _mm256_setzero_ps();
    __m256 c3 = _mm256_setzero_ps();
    __m256 c4 = _mm256_setzero_ps();
    __m256 c5 = _mm256_setzero_ps();
    __m256 c6 = _mm256_setzero_ps();
    __m256 c7 = _mm256_setzero_ps();
    const bool doPrefetch = (K >= 16) && (ykS * static_cast<sd::LongType>(sizeof(Y)) >= 2048);
    for (sd::LongType k = 0; k < K; ++k) {
      if (doPrefetch && k + 8 < K) {
        const char* pf = reinterpret_cast<const char*>(yBase + (k + 8) * ykS + n0);
        _mm_prefetch(pf, _MM_HINT_T0);
        _mm_prefetch(pf + 64, _MM_HINT_T0);
        if (sizeof(Y) == 4) {
          _mm_prefetch(pf + 128, _MM_HINT_T0);
          _mm_prefetch(pf + 192, _MM_HINT_T0);
        }
      }
      const __m256 va = _mm256_set1_ps(aF32[k]);
      const Y* yr = yBase + k * ykS + n0;
      c0 = _mm256_fmadd_ps(va, serialLoad8F32_<Y>(yr + 0), c0);
      c1 = _mm256_fmadd_ps(va, serialLoad8F32_<Y>(yr + 8), c1);
      c2 = _mm256_fmadd_ps(va, serialLoad8F32_<Y>(yr + 16), c2);
      c3 = _mm256_fmadd_ps(va, serialLoad8F32_<Y>(yr + 24), c3);
      c4 = _mm256_fmadd_ps(va, serialLoad8F32_<Y>(yr + 32), c4);
      c5 = _mm256_fmadd_ps(va, serialLoad8F32_<Y>(yr + 40), c5);
      c6 = _mm256_fmadd_ps(va, serialLoad8F32_<Y>(yr + 48), c6);
      c7 = _mm256_fmadd_ps(va, serialLoad8F32_<Y>(yr + 56), c7);
    }
    Z* zRow = zBase + n0 * znS;
    serialStore8_<Z>(zRow + 0 * znS, c0, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zRow + 8 * znS, c1, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zRow + 16 * znS, c2, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zRow + 24 * znS, c3, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zRow + 32 * znS, c4, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zRow + 40 * znS, c5, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zRow + 48 * znS, c6, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zRow + 56 * znS, c7, alphaF, betaF, betaPresent, znS);
    return;
  }
  if (mCount == 1 && cnt == 32) {
    __m256 c0 = _mm256_setzero_ps();
    __m256 c1 = _mm256_setzero_ps();
    __m256 c2 = _mm256_setzero_ps();
    __m256 c3 = _mm256_setzero_ps();
    const bool doPrefetch = (K >= 16) && (ykS * static_cast<sd::LongType>(sizeof(Y)) >= 2048);
    for (sd::LongType k = 0; k < K; ++k) {
      if (doPrefetch && k + 8 < K) {
        const char* pf = reinterpret_cast<const char*>(yBase + (k + 8) * ykS + n0);
        _mm_prefetch(pf, _MM_HINT_T0);
        if (sizeof(Y) == 4) {
          _mm_prefetch(pf + 64, _MM_HINT_T0);
        }
      }
      const __m256 va = _mm256_set1_ps(aF32[k]);
      const Y* yr = yBase + k * ykS + n0;
      c0 = _mm256_fmadd_ps(va, serialLoad8F32_<Y>(yr + 0), c0);
      c1 = _mm256_fmadd_ps(va, serialLoad8F32_<Y>(yr + 8), c1);
      c2 = _mm256_fmadd_ps(va, serialLoad8F32_<Y>(yr + 16), c2);
      c3 = _mm256_fmadd_ps(va, serialLoad8F32_<Y>(yr + 24), c3);
    }
    Z* zRow = zBase + n0 * znS;
    serialStore8_<Z>(zRow + 0 * znS, c0, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zRow + 8 * znS, c1, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zRow + 16 * znS, c2, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zRow + 24 * znS, c3, alphaF, betaF, betaPresent, znS);
    return;
  }
  if (mCount == 1 && cnt == 16) {
    __m256 c0 = _mm256_setzero_ps();
    __m256 c1 = _mm256_setzero_ps();
    const bool doPrefetch = (K >= 16) && (ykS * static_cast<sd::LongType>(sizeof(Y)) >= 2048);
    for (sd::LongType k = 0; k < K; ++k) {
      if (doPrefetch && k + 8 < K) {
        _mm_prefetch(reinterpret_cast<const char*>(yBase + (k + 8) * ykS + n0), _MM_HINT_T0);
      }
      const __m256 va = _mm256_set1_ps(aF32[k]);
      const Y* yr = yBase + k * ykS + n0;
      c0 = _mm256_fmadd_ps(va, serialLoad8F32_<Y>(yr + 0), c0);
      c1 = _mm256_fmadd_ps(va, serialLoad8F32_<Y>(yr + 8), c1);
    }
    Z* zRow = zBase + n0 * znS;
    serialStore8_<Z>(zRow + 0 * znS, c0, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zRow + 8 * znS, c1, alphaF, betaF, betaPresent, znS);
    return;
  }
  if (mCount == 1 && cnt == 8) {
    __m256 c0 = _mm256_setzero_ps();
    const bool doPrefetch = (K >= 16) && (ykS * static_cast<sd::LongType>(sizeof(Y)) >= 2048);
    for (sd::LongType k = 0; k < K; ++k) {
      if (doPrefetch && k + 8 < K) {
        _mm_prefetch(reinterpret_cast<const char*>(yBase + (k + 8) * ykS + n0), _MM_HINT_T0);
      }
      const __m256 va = _mm256_set1_ps(aF32[k]);
      const Y* yr = yBase + k * ykS + n0;
      c0 = _mm256_fmadd_ps(va, serialLoad8F32_<Y>(yr + 0), c0);
    }
    Z* zRow = zBase + n0 * znS;
    serialStore8_<Z>(zRow + 0 * znS, c0, alphaF, betaF, betaPresent, znS);
    return;
  }
  if (mCount == 6 && cnt == 16) {
    __m256 a0c0 = _mm256_setzero_ps(), a0c1 = _mm256_setzero_ps();
    __m256 a1c0 = _mm256_setzero_ps(), a1c1 = _mm256_setzero_ps();
    __m256 a2c0 = _mm256_setzero_ps(), a2c1 = _mm256_setzero_ps();
    __m256 a3c0 = _mm256_setzero_ps(), a3c1 = _mm256_setzero_ps();
    __m256 a4c0 = _mm256_setzero_ps(), a4c1 = _mm256_setzero_ps();
    __m256 a5c0 = _mm256_setzero_ps(), a5c1 = _mm256_setzero_ps();
    const float* a0 = aF32;
    const float* a1 = aF32 + 1 * K;
    const float* a2 = aF32 + 2 * K;
    const float* a3 = aF32 + 3 * K;
    const float* a4 = aF32 + 4 * K;
    const float* a5 = aF32 + 5 * K;
    const bool doPrefetch = (K >= 16) && (ykS * static_cast<sd::LongType>(sizeof(Y)) >= 2048);
    for (sd::LongType k = 0; k < K; ++k) {
      if (doPrefetch && k + 8 < K) {
        _mm_prefetch(reinterpret_cast<const char*>(yBase + (k + 8) * ykS + n0), _MM_HINT_T0);
      }
      const Y* yr = yBase + k * ykS + n0;
      const __m256 y0 = serialLoad8F32_<Y>(yr + 0);
      const __m256 y1 = serialLoad8F32_<Y>(yr + 8);
      __m256 va = _mm256_set1_ps(a0[k]);
      a0c0 = _mm256_fmadd_ps(va, y0, a0c0);
      a0c1 = _mm256_fmadd_ps(va, y1, a0c1);
      va = _mm256_set1_ps(a1[k]);
      a1c0 = _mm256_fmadd_ps(va, y0, a1c0);
      a1c1 = _mm256_fmadd_ps(va, y1, a1c1);
      va = _mm256_set1_ps(a2[k]);
      a2c0 = _mm256_fmadd_ps(va, y0, a2c0);
      a2c1 = _mm256_fmadd_ps(va, y1, a2c1);
      va = _mm256_set1_ps(a3[k]);
      a3c0 = _mm256_fmadd_ps(va, y0, a3c0);
      a3c1 = _mm256_fmadd_ps(va, y1, a3c1);
      va = _mm256_set1_ps(a4[k]);
      a4c0 = _mm256_fmadd_ps(va, y0, a4c0);
      a4c1 = _mm256_fmadd_ps(va, y1, a4c1);
      va = _mm256_set1_ps(a5[k]);
      a5c0 = _mm256_fmadd_ps(va, y0, a5c0);
      a5c1 = _mm256_fmadd_ps(va, y1, a5c1);
    }
    serialStore8_<Z>(zBase + 0 * zmS + n0 * znS + 0 * znS, a0c0, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 0 * zmS + n0 * znS + 8 * znS, a0c1, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 1 * zmS + n0 * znS + 0 * znS, a1c0, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 1 * zmS + n0 * znS + 8 * znS, a1c1, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 2 * zmS + n0 * znS + 0 * znS, a2c0, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 2 * zmS + n0 * znS + 8 * znS, a2c1, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 3 * zmS + n0 * znS + 0 * znS, a3c0, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 3 * zmS + n0 * znS + 8 * znS, a3c1, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 4 * zmS + n0 * znS + 0 * znS, a4c0, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 4 * zmS + n0 * znS + 8 * znS, a4c1, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 5 * zmS + n0 * znS + 0 * znS, a5c0, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 5 * zmS + n0 * znS + 8 * znS, a5c1, alphaF, betaF, betaPresent, znS);
    return;
  }
  if (mCount == 5 && cnt == 16) {
    __m256 a0c0 = _mm256_setzero_ps(), a0c1 = _mm256_setzero_ps();
    __m256 a1c0 = _mm256_setzero_ps(), a1c1 = _mm256_setzero_ps();
    __m256 a2c0 = _mm256_setzero_ps(), a2c1 = _mm256_setzero_ps();
    __m256 a3c0 = _mm256_setzero_ps(), a3c1 = _mm256_setzero_ps();
    __m256 a4c0 = _mm256_setzero_ps(), a4c1 = _mm256_setzero_ps();
    const float* a0 = aF32;
    const float* a1 = aF32 + 1 * K;
    const float* a2 = aF32 + 2 * K;
    const float* a3 = aF32 + 3 * K;
    const float* a4 = aF32 + 4 * K;
    const bool doPrefetch = (K >= 16) && (ykS * static_cast<sd::LongType>(sizeof(Y)) >= 2048);
    for (sd::LongType k = 0; k < K; ++k) {
      if (doPrefetch && k + 8 < K) {
        _mm_prefetch(reinterpret_cast<const char*>(yBase + (k + 8) * ykS + n0), _MM_HINT_T0);
      }
      const Y* yr = yBase + k * ykS + n0;
      const __m256 y0 = serialLoad8F32_<Y>(yr + 0);
      const __m256 y1 = serialLoad8F32_<Y>(yr + 8);
      __m256 va = _mm256_set1_ps(a0[k]);
      a0c0 = _mm256_fmadd_ps(va, y0, a0c0);
      a0c1 = _mm256_fmadd_ps(va, y1, a0c1);
      va = _mm256_set1_ps(a1[k]);
      a1c0 = _mm256_fmadd_ps(va, y0, a1c0);
      a1c1 = _mm256_fmadd_ps(va, y1, a1c1);
      va = _mm256_set1_ps(a2[k]);
      a2c0 = _mm256_fmadd_ps(va, y0, a2c0);
      a2c1 = _mm256_fmadd_ps(va, y1, a2c1);
      va = _mm256_set1_ps(a3[k]);
      a3c0 = _mm256_fmadd_ps(va, y0, a3c0);
      a3c1 = _mm256_fmadd_ps(va, y1, a3c1);
      va = _mm256_set1_ps(a4[k]);
      a4c0 = _mm256_fmadd_ps(va, y0, a4c0);
      a4c1 = _mm256_fmadd_ps(va, y1, a4c1);
    }
    serialStore8_<Z>(zBase + 0 * zmS + n0 * znS + 0 * znS, a0c0, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 0 * zmS + n0 * znS + 8 * znS, a0c1, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 1 * zmS + n0 * znS + 0 * znS, a1c0, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 1 * zmS + n0 * znS + 8 * znS, a1c1, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 2 * zmS + n0 * znS + 0 * znS, a2c0, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 2 * zmS + n0 * znS + 8 * znS, a2c1, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 3 * zmS + n0 * znS + 0 * znS, a3c0, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 3 * zmS + n0 * znS + 8 * znS, a3c1, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 4 * zmS + n0 * znS + 0 * znS, a4c0, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 4 * zmS + n0 * znS + 8 * znS, a4c1, alphaF, betaF, betaPresent, znS);
    return;
  }
  if (mCount == 4 && cnt == 16) {
    __m256 a0c0 = _mm256_setzero_ps(), a0c1 = _mm256_setzero_ps();
    __m256 a1c0 = _mm256_setzero_ps(), a1c1 = _mm256_setzero_ps();
    __m256 a2c0 = _mm256_setzero_ps(), a2c1 = _mm256_setzero_ps();
    __m256 a3c0 = _mm256_setzero_ps(), a3c1 = _mm256_setzero_ps();
    const float* a0 = aF32;
    const float* a1 = aF32 + 1 * K;
    const float* a2 = aF32 + 2 * K;
    const float* a3 = aF32 + 3 * K;
    const bool doPrefetch = (K >= 16) && (ykS * static_cast<sd::LongType>(sizeof(Y)) >= 2048);
    for (sd::LongType k = 0; k < K; ++k) {
      if (doPrefetch && k + 8 < K) {
        _mm_prefetch(reinterpret_cast<const char*>(yBase + (k + 8) * ykS + n0), _MM_HINT_T0);
      }
      const Y* yr = yBase + k * ykS + n0;
      const __m256 y0 = serialLoad8F32_<Y>(yr + 0);
      const __m256 y1 = serialLoad8F32_<Y>(yr + 8);
      const __m256 va0 = _mm256_set1_ps(a0[k]);
      const __m256 va1 = _mm256_set1_ps(a1[k]);
      const __m256 va2 = _mm256_set1_ps(a2[k]);
      const __m256 va3 = _mm256_set1_ps(a3[k]);
      a0c0 = _mm256_fmadd_ps(va0, y0, a0c0);
      a0c1 = _mm256_fmadd_ps(va0, y1, a0c1);
      a1c0 = _mm256_fmadd_ps(va1, y0, a1c0);
      a1c1 = _mm256_fmadd_ps(va1, y1, a1c1);
      a2c0 = _mm256_fmadd_ps(va2, y0, a2c0);
      a2c1 = _mm256_fmadd_ps(va2, y1, a2c1);
      a3c0 = _mm256_fmadd_ps(va3, y0, a3c0);
      a3c1 = _mm256_fmadd_ps(va3, y1, a3c1);
    }
    serialStore8_<Z>(zBase + 0 * zmS + n0 * znS + 0 * znS, a0c0, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 0 * zmS + n0 * znS + 8 * znS, a0c1, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 1 * zmS + n0 * znS + 0 * znS, a1c0, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 1 * zmS + n0 * znS + 8 * znS, a1c1, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 2 * zmS + n0 * znS + 0 * znS, a2c0, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 2 * zmS + n0 * znS + 8 * znS, a2c1, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 3 * zmS + n0 * znS + 0 * znS, a3c0, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 3 * zmS + n0 * znS + 8 * znS, a3c1, alphaF, betaF, betaPresent, znS);
    return;
  }
  if (mCount == 3 && cnt == 16) {
    __m256 a0c0 = _mm256_setzero_ps(), a0c1 = _mm256_setzero_ps();
    __m256 a1c0 = _mm256_setzero_ps(), a1c1 = _mm256_setzero_ps();
    __m256 a2c0 = _mm256_setzero_ps(), a2c1 = _mm256_setzero_ps();
    const float* a0 = aF32;
    const float* a1 = aF32 + 1 * K;
    const float* a2 = aF32 + 2 * K;
    const bool doPrefetch = (K >= 16) && (ykS * static_cast<sd::LongType>(sizeof(Y)) >= 2048);
    for (sd::LongType k = 0; k < K; ++k) {
      if (doPrefetch && k + 8 < K) {
        _mm_prefetch(reinterpret_cast<const char*>(yBase + (k + 8) * ykS + n0), _MM_HINT_T0);
      }
      const Y* yr = yBase + k * ykS + n0;
      const __m256 y0 = serialLoad8F32_<Y>(yr + 0);
      const __m256 y1 = serialLoad8F32_<Y>(yr + 8);
      const __m256 va0 = _mm256_set1_ps(a0[k]);
      const __m256 va1 = _mm256_set1_ps(a1[k]);
      const __m256 va2 = _mm256_set1_ps(a2[k]);
      a0c0 = _mm256_fmadd_ps(va0, y0, a0c0);
      a0c1 = _mm256_fmadd_ps(va0, y1, a0c1);
      a1c0 = _mm256_fmadd_ps(va1, y0, a1c0);
      a1c1 = _mm256_fmadd_ps(va1, y1, a1c1);
      a2c0 = _mm256_fmadd_ps(va2, y0, a2c0);
      a2c1 = _mm256_fmadd_ps(va2, y1, a2c1);
    }
    serialStore8_<Z>(zBase + 0 * zmS + n0 * znS + 0 * znS, a0c0, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 0 * zmS + n0 * znS + 8 * znS, a0c1, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 1 * zmS + n0 * znS + 0 * znS, a1c0, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 1 * zmS + n0 * znS + 8 * znS, a1c1, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 2 * zmS + n0 * znS + 0 * znS, a2c0, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 2 * zmS + n0 * znS + 8 * znS, a2c1, alphaF, betaF, betaPresent, znS);
    return;
  }
  if (mCount == 2 && cnt == 16) {
    __m256 a0c0 = _mm256_setzero_ps(), a0c1 = _mm256_setzero_ps();
    __m256 a1c0 = _mm256_setzero_ps(), a1c1 = _mm256_setzero_ps();
    const float* a0 = aF32;
    const float* a1 = aF32 + 1 * K;
    const bool doPrefetch = (K >= 16) && (ykS * static_cast<sd::LongType>(sizeof(Y)) >= 2048);
    for (sd::LongType k = 0; k < K; ++k) {
      if (doPrefetch && k + 8 < K) {
        _mm_prefetch(reinterpret_cast<const char*>(yBase + (k + 8) * ykS + n0), _MM_HINT_T0);
      }
      const Y* yr = yBase + k * ykS + n0;
      const __m256 y0 = serialLoad8F32_<Y>(yr + 0);
      const __m256 y1 = serialLoad8F32_<Y>(yr + 8);
      const __m256 va0 = _mm256_set1_ps(a0[k]);
      const __m256 va1 = _mm256_set1_ps(a1[k]);
      a0c0 = _mm256_fmadd_ps(va0, y0, a0c0);
      a0c1 = _mm256_fmadd_ps(va0, y1, a0c1);
      a1c0 = _mm256_fmadd_ps(va1, y0, a1c0);
      a1c1 = _mm256_fmadd_ps(va1, y1, a1c1);
    }
    serialStore8_<Z>(zBase + 0 * zmS + n0 * znS + 0 * znS, a0c0, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 0 * zmS + n0 * znS + 8 * znS, a0c1, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 1 * zmS + n0 * znS + 0 * znS, a1c0, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zBase + 1 * zmS + n0 * znS + 8 * znS, a1c1, alphaF, betaF, betaPresent, znS);
    return;
  }
  if (mCount == 2 && cnt == 32) {
    __m256 a0c0 = _mm256_setzero_ps(), a0c1 = _mm256_setzero_ps();
    __m256 a0c2 = _mm256_setzero_ps(), a0c3 = _mm256_setzero_ps();
    __m256 a1c0 = _mm256_setzero_ps(), a1c1 = _mm256_setzero_ps();
    __m256 a1c2 = _mm256_setzero_ps(), a1c3 = _mm256_setzero_ps();
    const float* a0 = aF32;
    const float* a1 = aF32 + K;
    const bool doPrefetch = (K >= 16) && (ykS * static_cast<sd::LongType>(sizeof(Y)) >= 2048);
    for (sd::LongType k = 0; k < K; ++k) {
      if (doPrefetch && k + 8 < K) {
        const char* pf = reinterpret_cast<const char*>(yBase + (k + 8) * ykS + n0);
        _mm_prefetch(pf, _MM_HINT_T0);
        if (sizeof(Y) == 4) {
          _mm_prefetch(pf + 64, _MM_HINT_T0);
        }
      }
      const __m256 va0 = _mm256_set1_ps(a0[k]);
      const __m256 va1 = _mm256_set1_ps(a1[k]);
      const Y* yr = yBase + k * ykS + n0;
      const __m256 y0 = serialLoad8F32_<Y>(yr + 0);
      const __m256 y1 = serialLoad8F32_<Y>(yr + 8);
      const __m256 y2 = serialLoad8F32_<Y>(yr + 16);
      const __m256 y3 = serialLoad8F32_<Y>(yr + 24);
      a0c0 = _mm256_fmadd_ps(va0, y0, a0c0);
      a1c0 = _mm256_fmadd_ps(va1, y0, a1c0);
      a0c1 = _mm256_fmadd_ps(va0, y1, a0c1);
      a1c1 = _mm256_fmadd_ps(va1, y1, a1c1);
      a0c2 = _mm256_fmadd_ps(va0, y2, a0c2);
      a1c2 = _mm256_fmadd_ps(va1, y2, a1c2);
      a0c3 = _mm256_fmadd_ps(va0, y3, a0c3);
      a1c3 = _mm256_fmadd_ps(va1, y3, a1c3);
    }
    Z* zRow0 = zBase + n0 * znS;
    Z* zRow1 = zBase + zmS + n0 * znS;
    serialStore8_<Z>(zRow0 + 0 * znS, a0c0, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zRow0 + 8 * znS, a0c1, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zRow0 + 16 * znS, a0c2, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zRow0 + 24 * znS, a0c3, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zRow1 + 0 * znS, a1c0, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zRow1 + 8 * znS, a1c1, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zRow1 + 16 * znS, a1c2, alphaF, betaF, betaPresent, znS);
    serialStore8_<Z>(zRow1 + 24 * znS, a1c3, alphaF, betaF, betaPresent, znS);
    return;
  }
  alignas(32) float accum[64];
  for (sd::LongType mi = 0; mi < mCount; ++mi) {
    const float* aRow = aF32 + mi * K;
    std::memset(accum, 0, static_cast<size_t>(cnt) * sizeof(float));
    for (sd::LongType k = 0; k < K; ++k) {
      const float av = aRow[k];
      const __m256 va = _mm256_set1_ps(av);
      const Y* yr = yBase + k * ykS + n0;
      sd::LongType j = 0;
      for (; j + 8 <= cnt; j += 8) {
        const __m256 yv = serialLoad8F32_<Y>(yr + j);
        const __m256 acc = _mm256_load_ps(accum + j);
        _mm256_store_ps(accum + j, _mm256_fmadd_ps(va, yv, acc));
      }
      for (; j < cnt; ++j) {
        const float yv = serialLoad1F32_<Y>(yr + j);
        accum[j] = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(av), _mm_set_ss(yv), _mm_set_ss(accum[j])));
      }
    }
    Z* zRow = zBase + mi * zmS + n0 * znS;
    sd::LongType j = 0;
    for (; j + 8 <= cnt; j += 8) {
      serialStore8_<Z>(zRow + j * znS, _mm256_load_ps(accum + j), alphaF, betaF, betaPresent, znS);
    }
    for (; j < cnt; ++j) {
      serialStore1_<Z>(zRow + j * znS, accum[j], alphaF, betaF, betaPresent);
    }
  }
}

// 1-pass L2-resident FP32 packing for row-major Y [K, 16]: converts Y once and eliminates
// M/6-fold redundant F16C/BF16 conversions and huge-stride L1 DTLB misses during prefill.
// Exact 0-ULP bit-identity: produces identical float32 bit patterns for ascending-K FMA.
template <typename Y>
static __attribute__((target("avx2,f16c,fma"))) void serialPackRowMajorY16_(
    const Y* yBase, sd::LongType K, sd::LongType n0, sd::LongType ykS, float* dst16) {
  const bool doPrefetch = (K >= 16) && (ykS * static_cast<sd::LongType>(sizeof(Y)) >= 2048);
  for (sd::LongType k = 0; k < K; ++k) {
    if (doPrefetch && k + 8 < K) {
      _mm_prefetch(reinterpret_cast<const char*>(yBase + (k + 8) * ykS + n0), _MM_HINT_T0);
    }
    const Y* yr = yBase + k * ykS + n0;
    _mm256_storeu_ps(dst16 + k * 16 + 0, serialLoad8F32_<Y>(yr + 0));
    _mm256_storeu_ps(dst16 + k * 16 + 8, serialLoad8F32_<Y>(yr + 8));
  }
}

// 1-pass L2-resident FP32 packing for row-major Y [K, 32] split into two contiguous [K, 16]
// strips: reads one full 64B cache line per k row for F16/BF16 weights (zero cache-line waste,
// single TLB walk across all M rows).
template <typename Y>
static __attribute__((target("avx2,f16c,fma"))) void serialPackRowMajorY32To2x16_(
    const Y* yBase, sd::LongType K, sd::LongType n0, sd::LongType ykS, float* dstA16, float* dstB16) {
  const bool doPrefetch = (K >= 16) && (ykS * static_cast<sd::LongType>(sizeof(Y)) >= 2048);
  for (sd::LongType k = 0; k < K; ++k) {
    if (doPrefetch && k + 8 < K) {
      const char* pf = reinterpret_cast<const char*>(yBase + (k + 8) * ykS + n0);
      _mm_prefetch(pf, _MM_HINT_T0);
      if (sizeof(Y) == 4) {
        _mm_prefetch(pf + 64, _MM_HINT_T0);
      }
    }
    const Y* yr = yBase + k * ykS + n0;
    _mm256_storeu_ps(dstA16 + k * 16 + 0, serialLoad8F32_<Y>(yr + 0));
    _mm256_storeu_ps(dstA16 + k * 16 + 8, serialLoad8F32_<Y>(yr + 8));
    _mm256_storeu_ps(dstB16 + k * 16 + 0, serialLoad8F32_<Y>(yr + 16));
    _mm256_storeu_ps(dstB16 + k * 16 + 8, serialLoad8F32_<Y>(yr + 24));
  }
}

// 1-pass L2-resident FP32 transpose-pack for col-major Y [N, K] (16 columns [n0, n0+16))
// into contiguous row-major [K, 16]: executes the 8x8 AVX2 transpose and F16C/BF16 decode
// ONCE instead of M/4 times, then feeds the 12-accumulator 6x16 serial FMA microkernel.
template <typename Y>
static __attribute__((target("avx2,f16c,fma"))) void serialPackColMajorY16_(
    const Y* yBase, sd::LongType K, sd::LongType n0, sd::LongType ynS, float* dst16) {
  for (int half = 0; half < 2; ++half) {
    const sd::LongType nb = n0 + half * 8;
    const Y* yp0 = yBase + (nb + 0) * ynS;
    const Y* yp1 = yBase + (nb + 1) * ynS;
    const Y* yp2 = yBase + (nb + 2) * ynS;
    const Y* yp3 = yBase + (nb + 3) * ynS;
    const Y* yp4 = yBase + (nb + 4) * ynS;
    const Y* yp5 = yBase + (nb + 5) * ynS;
    const Y* yp6 = yBase + (nb + 6) * ynS;
    const Y* yp7 = yBase + (nb + 7) * ynS;
    float* outHalf = dst16 + half * 8;
    sd::LongType k = 0;
    for (; k + 8 <= K; k += 8) {
      const __m256 r0 = serialLoad8F32_<Y>(yp0 + k);
      const __m256 r1 = serialLoad8F32_<Y>(yp1 + k);
      const __m256 r2 = serialLoad8F32_<Y>(yp2 + k);
      const __m256 r3 = serialLoad8F32_<Y>(yp3 + k);
      const __m256 r4 = serialLoad8F32_<Y>(yp4 + k);
      const __m256 r5 = serialLoad8F32_<Y>(yp5 + k);
      const __m256 r6 = serialLoad8F32_<Y>(yp6 + k);
      const __m256 r7 = serialLoad8F32_<Y>(yp7 + k);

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

      _mm256_storeu_ps(outHalf + (k + 0) * 16, _mm256_permute2f128_ps(s0, s4, 0x20));
      _mm256_storeu_ps(outHalf + (k + 1) * 16, _mm256_permute2f128_ps(s1, s5, 0x20));
      _mm256_storeu_ps(outHalf + (k + 2) * 16, _mm256_permute2f128_ps(s2, s6, 0x20));
      _mm256_storeu_ps(outHalf + (k + 3) * 16, _mm256_permute2f128_ps(s3, s7, 0x20));
      _mm256_storeu_ps(outHalf + (k + 4) * 16, _mm256_permute2f128_ps(s0, s4, 0x31));
      _mm256_storeu_ps(outHalf + (k + 5) * 16, _mm256_permute2f128_ps(s1, s5, 0x31));
      _mm256_storeu_ps(outHalf + (k + 6) * 16, _mm256_permute2f128_ps(s2, s6, 0x31));
      _mm256_storeu_ps(outHalf + (k + 7) * 16, _mm256_permute2f128_ps(s3, s7, 0x31));
    }
    for (; k < K; ++k) {
      float* dstRow = outHalf + k * 16;
      dstRow[0] = serialLoad1F32_<Y>(yp0 + k);
      dstRow[1] = serialLoad1F32_<Y>(yp1 + k);
      dstRow[2] = serialLoad1F32_<Y>(yp2 + k);
      dstRow[3] = serialLoad1F32_<Y>(yp3 + k);
      dstRow[4] = serialLoad1F32_<Y>(yp4 + k);
      dstRow[5] = serialLoad1F32_<Y>(yp5 + k);
      dstRow[6] = serialLoad1F32_<Y>(yp6 + k);
      dstRow[7] = serialLoad1F32_<Y>(yp7 + k);
    }
  }
}

template <typename Z>
static __attribute__((target("avx2,f16c,fma"))) void serialGemmPackedY16_(
    const float* aBatch, sd::LongType M, const float* yPack16, Z* zBatch,
    sd::LongType K, sd::LongType nCol, sd::LongType zmS, sd::LongType znS,
    float alphaF, float betaF, bool betaPresent) {
  Z* zCol = zBatch + nCol * znS;
  sd::LongType m0 = 0;
  while (m0 + 6 <= M) {
    serialGemmRowMajorYTile_<float, Z>(aBatch + m0 * K, 6, yPack16, zCol + m0 * zmS,
                                       K, 0, 16, 16, zmS, znS, alphaF, betaF, betaPresent);
    m0 += 6;
  }
  if (m0 + 5 <= M) {
    serialGemmRowMajorYTile_<float, Z>(aBatch + m0 * K, 5, yPack16, zCol + m0 * zmS,
                                       K, 0, 16, 16, zmS, znS, alphaF, betaF, betaPresent);
    m0 += 5;
  }
  if (m0 + 4 <= M) {
    serialGemmRowMajorYTile_<float, Z>(aBatch + m0 * K, 4, yPack16, zCol + m0 * zmS,
                                       K, 0, 16, 16, zmS, znS, alphaF, betaF, betaPresent);
    m0 += 4;
  }
  if (m0 + 3 <= M) {
    serialGemmRowMajorYTile_<float, Z>(aBatch + m0 * K, 3, yPack16, zCol + m0 * zmS,
                                       K, 0, 16, 16, zmS, znS, alphaF, betaF, betaPresent);
    m0 += 3;
  }
  if (m0 + 2 <= M) {
    serialGemmRowMajorYTile_<float, Z>(aBatch + m0 * K, 2, yPack16, zCol + m0 * zmS,
                                       K, 0, 16, 16, zmS, znS, alphaF, betaF, betaPresent);
    m0 += 2;
  }
  if (m0 < M) {
    serialGemmRowMajorYTile_<float, Z>(aBatch + m0 * K, 1, yPack16, zCol + m0 * zmS,
                                       K, 0, 16, 16, zmS, znS, alphaF, betaF, betaPresent);
  }
}

// Pack A [M, K] into contiguous mStep-interleaved panels [K, mStep] (mStep = 6 for full panels,
// mRem = M % 6 for the final panel). Same total footprint (M * K floats), but eliminates 6-way
// 4 KiB/8 KiB/16 KiB L1d set-aliasing on K = 1024/2048/4096 and collapses 6 A streams into 1
// sequential stream across all N/16 column panels while preserving 0-ULP bit-exact FMA order.
template <typename X>
static __attribute__((target("avx2,f16c,fma"))) void serialPackAPanelRange_(
    const X* xSlice, float* dstBatch, sd::LongType M, sd::LongType K,
    sd::LongType xmS, sd::LongType xkS) {
  sd::LongType m0 = 0;
  while (m0 < M) {
    const sd::LongType mStep = (m0 + 6 <= M) ? 6 : (M - m0);
    float* ap = dstBatch + m0 * K;
    const X* rows[6];
    for (sd::LongType r = 0; r < mStep; ++r) rows[r] = xSlice + (m0 + r) * xmS;
    sd::LongType k = 0;
    if (xkS == 1) {
      alignas(32) float tmp[6][8];
      for (; k + 8 <= K; k += 8) {
        for (sd::LongType r = 0; r < mStep; ++r) {
          _mm256_store_ps(tmp[r], serialLoad8F32_<X>(rows[r] + k));
        }
        for (sd::LongType j = 0; j < 8; ++j) {
          float* dstK = ap + (k + j) * mStep;
          for (sd::LongType r = 0; r < mStep; ++r) dstK[r] = tmp[r][j];
        }
      }
    }
    for (; k < K; ++k) {
      float* dstK = ap + k * mStep;
      for (sd::LongType r = 0; r < mStep; ++r) {
        dstK[r] = serialLoad1F32_<X>(rows[r] + k * xkS);
      }
    }
    m0 += mStep;
  }
}

// 4x k-unrolled 0-ULP bit-exact microkernels for contiguous packed A [K, mStep] x packed Y [K, 16].
// Preserves exact ascending k = 0..K-1 IEEE-754 FMA recurrence; reads 2 contiguous streams only.
template <typename Z>
static __attribute__((target("avx2,f16c,fma"))) void serialGemmPackedAB_6x16_(
    const float* __restrict ap, const float* __restrict yp, Z* __restrict zCol,
    sd::LongType K, sd::LongType zmS, sd::LongType znS,
    float alphaF, float betaF, bool betaPresent) {
  __m256 a0c0 = _mm256_setzero_ps(), a0c1 = _mm256_setzero_ps();
  __m256 a1c0 = _mm256_setzero_ps(), a1c1 = _mm256_setzero_ps();
  __m256 a2c0 = _mm256_setzero_ps(), a2c1 = _mm256_setzero_ps();
  __m256 a3c0 = _mm256_setzero_ps(), a3c1 = _mm256_setzero_ps();
  __m256 a4c0 = _mm256_setzero_ps(), a4c1 = _mm256_setzero_ps();
  __m256 a5c0 = _mm256_setzero_ps(), a5c1 = _mm256_setzero_ps();
  sd::LongType k = 0;
  for (; k + 4 <= K; k += 4, ap += 24, yp += 64) {
    for (int u = 0; u < 4; ++u) {
      const float* au = ap + u * 6;
      const float* yu = yp + u * 16;
      const __m256 y0 = _mm256_loadu_ps(yu + 0);
      const __m256 y1 = _mm256_loadu_ps(yu + 8);
      __m256 va = _mm256_broadcast_ss(au + 0);
      a0c0 = _mm256_fmadd_ps(va, y0, a0c0);
      a0c1 = _mm256_fmadd_ps(va, y1, a0c1);
      va = _mm256_broadcast_ss(au + 1);
      a1c0 = _mm256_fmadd_ps(va, y0, a1c0);
      a1c1 = _mm256_fmadd_ps(va, y1, a1c1);
      va = _mm256_broadcast_ss(au + 2);
      a2c0 = _mm256_fmadd_ps(va, y0, a2c0);
      a2c1 = _mm256_fmadd_ps(va, y1, a2c1);
      va = _mm256_broadcast_ss(au + 3);
      a3c0 = _mm256_fmadd_ps(va, y0, a3c0);
      a3c1 = _mm256_fmadd_ps(va, y1, a3c1);
      va = _mm256_broadcast_ss(au + 4);
      a4c0 = _mm256_fmadd_ps(va, y0, a4c0);
      a4c1 = _mm256_fmadd_ps(va, y1, a4c1);
      va = _mm256_broadcast_ss(au + 5);
      a5c0 = _mm256_fmadd_ps(va, y0, a5c0);
      a5c1 = _mm256_fmadd_ps(va, y1, a5c1);
    }
  }
  for (; k < K; ++k, ap += 6, yp += 16) {
    const __m256 y0 = _mm256_loadu_ps(yp + 0);
    const __m256 y1 = _mm256_loadu_ps(yp + 8);
    __m256 va = _mm256_broadcast_ss(ap + 0);
    a0c0 = _mm256_fmadd_ps(va, y0, a0c0);
    a0c1 = _mm256_fmadd_ps(va, y1, a0c1);
    va = _mm256_broadcast_ss(ap + 1);
    a1c0 = _mm256_fmadd_ps(va, y0, a1c0);
    a1c1 = _mm256_fmadd_ps(va, y1, a1c1);
    va = _mm256_broadcast_ss(ap + 2);
    a2c0 = _mm256_fmadd_ps(va, y0, a2c0);
    a2c1 = _mm256_fmadd_ps(va, y1, a2c1);
    va = _mm256_broadcast_ss(ap + 3);
    a3c0 = _mm256_fmadd_ps(va, y0, a3c0);
    a3c1 = _mm256_fmadd_ps(va, y1, a3c1);
    va = _mm256_broadcast_ss(ap + 4);
    a4c0 = _mm256_fmadd_ps(va, y0, a4c0);
    a4c1 = _mm256_fmadd_ps(va, y1, a4c1);
    va = _mm256_broadcast_ss(ap + 5);
    a5c0 = _mm256_fmadd_ps(va, y0, a5c0);
    a5c1 = _mm256_fmadd_ps(va, y1, a5c1);
  }
  serialStore8_<Z>(zCol + 0 * zmS + 0 * znS, a0c0, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 0 * zmS + 8 * znS, a0c1, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 1 * zmS + 0 * znS, a1c0, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 1 * zmS + 8 * znS, a1c1, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 2 * zmS + 0 * znS, a2c0, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 2 * zmS + 8 * znS, a2c1, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 3 * zmS + 0 * znS, a3c0, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 3 * zmS + 8 * znS, a3c1, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 4 * zmS + 0 * znS, a4c0, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 4 * zmS + 8 * znS, a4c1, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 5 * zmS + 0 * znS, a5c0, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 5 * zmS + 8 * znS, a5c1, alphaF, betaF, betaPresent, znS);
}

template <typename Z>
static __attribute__((target("avx2,f16c,fma"))) void serialGemmPackedAB_5x16_(
    const float* __restrict ap, const float* __restrict yp, Z* __restrict zCol,
    sd::LongType K, sd::LongType zmS, sd::LongType znS,
    float alphaF, float betaF, bool betaPresent) {
  __m256 a0c0 = _mm256_setzero_ps(), a0c1 = _mm256_setzero_ps();
  __m256 a1c0 = _mm256_setzero_ps(), a1c1 = _mm256_setzero_ps();
  __m256 a2c0 = _mm256_setzero_ps(), a2c1 = _mm256_setzero_ps();
  __m256 a3c0 = _mm256_setzero_ps(), a3c1 = _mm256_setzero_ps();
  __m256 a4c0 = _mm256_setzero_ps(), a4c1 = _mm256_setzero_ps();
  sd::LongType k = 0;
  for (; k + 4 <= K; k += 4, ap += 20, yp += 64) {
    for (int u = 0; u < 4; ++u) {
      const float* au = ap + u * 5;
      const float* yu = yp + u * 16;
      const __m256 y0 = _mm256_loadu_ps(yu + 0);
      const __m256 y1 = _mm256_loadu_ps(yu + 8);
      __m256 va = _mm256_broadcast_ss(au + 0);
      a0c0 = _mm256_fmadd_ps(va, y0, a0c0);
      a0c1 = _mm256_fmadd_ps(va, y1, a0c1);
      va = _mm256_broadcast_ss(au + 1);
      a1c0 = _mm256_fmadd_ps(va, y0, a1c0);
      a1c1 = _mm256_fmadd_ps(va, y1, a1c1);
      va = _mm256_broadcast_ss(au + 2);
      a2c0 = _mm256_fmadd_ps(va, y0, a2c0);
      a2c1 = _mm256_fmadd_ps(va, y1, a2c1);
      va = _mm256_broadcast_ss(au + 3);
      a3c0 = _mm256_fmadd_ps(va, y0, a3c0);
      a3c1 = _mm256_fmadd_ps(va, y1, a3c1);
      va = _mm256_broadcast_ss(au + 4);
      a4c0 = _mm256_fmadd_ps(va, y0, a4c0);
      a4c1 = _mm256_fmadd_ps(va, y1, a4c1);
    }
  }
  for (; k < K; ++k, ap += 5, yp += 16) {
    const __m256 y0 = _mm256_loadu_ps(yp + 0);
    const __m256 y1 = _mm256_loadu_ps(yp + 8);
    __m256 va = _mm256_broadcast_ss(ap + 0);
    a0c0 = _mm256_fmadd_ps(va, y0, a0c0);
    a0c1 = _mm256_fmadd_ps(va, y1, a0c1);
    va = _mm256_broadcast_ss(ap + 1);
    a1c0 = _mm256_fmadd_ps(va, y0, a1c0);
    a1c1 = _mm256_fmadd_ps(va, y1, a1c1);
    va = _mm256_broadcast_ss(ap + 2);
    a2c0 = _mm256_fmadd_ps(va, y0, a2c0);
    a2c1 = _mm256_fmadd_ps(va, y1, a2c1);
    va = _mm256_broadcast_ss(ap + 3);
    a3c0 = _mm256_fmadd_ps(va, y0, a3c0);
    a3c1 = _mm256_fmadd_ps(va, y1, a3c1);
    va = _mm256_broadcast_ss(ap + 4);
    a4c0 = _mm256_fmadd_ps(va, y0, a4c0);
    a4c1 = _mm256_fmadd_ps(va, y1, a4c1);
  }
  serialStore8_<Z>(zCol + 0 * zmS + 0 * znS, a0c0, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 0 * zmS + 8 * znS, a0c1, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 1 * zmS + 0 * znS, a1c0, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 1 * zmS + 8 * znS, a1c1, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 2 * zmS + 0 * znS, a2c0, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 2 * zmS + 8 * znS, a2c1, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 3 * zmS + 0 * znS, a3c0, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 3 * zmS + 8 * znS, a3c1, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 4 * zmS + 0 * znS, a4c0, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 4 * zmS + 8 * znS, a4c1, alphaF, betaF, betaPresent, znS);
}

template <typename Z>
static __attribute__((target("avx2,f16c,fma"))) void serialGemmPackedAB_4x16_(
    const float* __restrict ap, const float* __restrict yp, Z* __restrict zCol,
    sd::LongType K, sd::LongType zmS, sd::LongType znS,
    float alphaF, float betaF, bool betaPresent) {
  __m256 a0c0 = _mm256_setzero_ps(), a0c1 = _mm256_setzero_ps();
  __m256 a1c0 = _mm256_setzero_ps(), a1c1 = _mm256_setzero_ps();
  __m256 a2c0 = _mm256_setzero_ps(), a2c1 = _mm256_setzero_ps();
  __m256 a3c0 = _mm256_setzero_ps(), a3c1 = _mm256_setzero_ps();
  sd::LongType k = 0;
  for (; k + 4 <= K; k += 4, ap += 16, yp += 64) {
    for (int u = 0; u < 4; ++u) {
      const float* au = ap + u * 4;
      const float* yu = yp + u * 16;
      const __m256 y0 = _mm256_loadu_ps(yu + 0);
      const __m256 y1 = _mm256_loadu_ps(yu + 8);
      __m256 va = _mm256_broadcast_ss(au + 0);
      a0c0 = _mm256_fmadd_ps(va, y0, a0c0);
      a0c1 = _mm256_fmadd_ps(va, y1, a0c1);
      va = _mm256_broadcast_ss(au + 1);
      a1c0 = _mm256_fmadd_ps(va, y0, a1c0);
      a1c1 = _mm256_fmadd_ps(va, y1, a1c1);
      va = _mm256_broadcast_ss(au + 2);
      a2c0 = _mm256_fmadd_ps(va, y0, a2c0);
      a2c1 = _mm256_fmadd_ps(va, y1, a2c1);
      va = _mm256_broadcast_ss(au + 3);
      a3c0 = _mm256_fmadd_ps(va, y0, a3c0);
      a3c1 = _mm256_fmadd_ps(va, y1, a3c1);
    }
  }
  for (; k < K; ++k, ap += 4, yp += 16) {
    const __m256 y0 = _mm256_loadu_ps(yp + 0);
    const __m256 y1 = _mm256_loadu_ps(yp + 8);
    __m256 va = _mm256_broadcast_ss(ap + 0);
    a0c0 = _mm256_fmadd_ps(va, y0, a0c0);
    a0c1 = _mm256_fmadd_ps(va, y1, a0c1);
    va = _mm256_broadcast_ss(ap + 1);
    a1c0 = _mm256_fmadd_ps(va, y0, a1c0);
    a1c1 = _mm256_fmadd_ps(va, y1, a1c1);
    va = _mm256_broadcast_ss(ap + 2);
    a2c0 = _mm256_fmadd_ps(va, y0, a2c0);
    a2c1 = _mm256_fmadd_ps(va, y1, a2c1);
    va = _mm256_broadcast_ss(ap + 3);
    a3c0 = _mm256_fmadd_ps(va, y0, a3c0);
    a3c1 = _mm256_fmadd_ps(va, y1, a3c1);
  }
  serialStore8_<Z>(zCol + 0 * zmS + 0 * znS, a0c0, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 0 * zmS + 8 * znS, a0c1, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 1 * zmS + 0 * znS, a1c0, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 1 * zmS + 8 * znS, a1c1, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 2 * zmS + 0 * znS, a2c0, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 2 * zmS + 8 * znS, a2c1, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 3 * zmS + 0 * znS, a3c0, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 3 * zmS + 8 * znS, a3c1, alphaF, betaF, betaPresent, znS);
}

template <typename Z>
static __attribute__((target("avx2,f16c,fma"))) void serialGemmPackedAB_3x16_(
    const float* __restrict ap, const float* __restrict yp, Z* __restrict zCol,
    sd::LongType K, sd::LongType zmS, sd::LongType znS,
    float alphaF, float betaF, bool betaPresent) {
  __m256 a0c0 = _mm256_setzero_ps(), a0c1 = _mm256_setzero_ps();
  __m256 a1c0 = _mm256_setzero_ps(), a1c1 = _mm256_setzero_ps();
  __m256 a2c0 = _mm256_setzero_ps(), a2c1 = _mm256_setzero_ps();
  sd::LongType k = 0;
  for (; k + 4 <= K; k += 4, ap += 12, yp += 64) {
    for (int u = 0; u < 4; ++u) {
      const float* au = ap + u * 3;
      const float* yu = yp + u * 16;
      const __m256 y0 = _mm256_loadu_ps(yu + 0);
      const __m256 y1 = _mm256_loadu_ps(yu + 8);
      __m256 va = _mm256_broadcast_ss(au + 0);
      a0c0 = _mm256_fmadd_ps(va, y0, a0c0);
      a0c1 = _mm256_fmadd_ps(va, y1, a0c1);
      va = _mm256_broadcast_ss(au + 1);
      a1c0 = _mm256_fmadd_ps(va, y0, a1c0);
      a1c1 = _mm256_fmadd_ps(va, y1, a1c1);
      va = _mm256_broadcast_ss(au + 2);
      a2c0 = _mm256_fmadd_ps(va, y0, a2c0);
      a2c1 = _mm256_fmadd_ps(va, y1, a2c1);
    }
  }
  for (; k < K; ++k, ap += 3, yp += 16) {
    const __m256 y0 = _mm256_loadu_ps(yp + 0);
    const __m256 y1 = _mm256_loadu_ps(yp + 8);
    __m256 va = _mm256_broadcast_ss(ap + 0);
    a0c0 = _mm256_fmadd_ps(va, y0, a0c0);
    a0c1 = _mm256_fmadd_ps(va, y1, a0c1);
    va = _mm256_broadcast_ss(ap + 1);
    a1c0 = _mm256_fmadd_ps(va, y0, a1c0);
    a1c1 = _mm256_fmadd_ps(va, y1, a1c1);
    va = _mm256_broadcast_ss(ap + 2);
    a2c0 = _mm256_fmadd_ps(va, y0, a2c0);
    a2c1 = _mm256_fmadd_ps(va, y1, a2c1);
  }
  serialStore8_<Z>(zCol + 0 * zmS + 0 * znS, a0c0, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 0 * zmS + 8 * znS, a0c1, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 1 * zmS + 0 * znS, a1c0, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 1 * zmS + 8 * znS, a1c1, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 2 * zmS + 0 * znS, a2c0, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 2 * zmS + 8 * znS, a2c1, alphaF, betaF, betaPresent, znS);
}

template <typename Z>
static __attribute__((target("avx2,f16c,fma"))) void serialGemmPackedAB_2x16_(
    const float* __restrict ap, const float* __restrict yp, Z* __restrict zCol,
    sd::LongType K, sd::LongType zmS, sd::LongType znS,
    float alphaF, float betaF, bool betaPresent) {
  __m256 a0c0 = _mm256_setzero_ps(), a0c1 = _mm256_setzero_ps();
  __m256 a1c0 = _mm256_setzero_ps(), a1c1 = _mm256_setzero_ps();
  sd::LongType k = 0;
  for (; k + 4 <= K; k += 4, ap += 8, yp += 64) {
    for (int u = 0; u < 4; ++u) {
      const float* au = ap + u * 2;
      const float* yu = yp + u * 16;
      const __m256 y0 = _mm256_loadu_ps(yu + 0);
      const __m256 y1 = _mm256_loadu_ps(yu + 8);
      __m256 va = _mm256_broadcast_ss(au + 0);
      a0c0 = _mm256_fmadd_ps(va, y0, a0c0);
      a0c1 = _mm256_fmadd_ps(va, y1, a0c1);
      va = _mm256_broadcast_ss(au + 1);
      a1c0 = _mm256_fmadd_ps(va, y0, a1c0);
      a1c1 = _mm256_fmadd_ps(va, y1, a1c1);
    }
  }
  for (; k < K; ++k, ap += 2, yp += 16) {
    const __m256 y0 = _mm256_loadu_ps(yp + 0);
    const __m256 y1 = _mm256_loadu_ps(yp + 8);
    __m256 va = _mm256_broadcast_ss(ap + 0);
    a0c0 = _mm256_fmadd_ps(va, y0, a0c0);
    a0c1 = _mm256_fmadd_ps(va, y1, a0c1);
    va = _mm256_broadcast_ss(ap + 1);
    a1c0 = _mm256_fmadd_ps(va, y0, a1c0);
    a1c1 = _mm256_fmadd_ps(va, y1, a1c1);
  }
  serialStore8_<Z>(zCol + 0 * zmS + 0 * znS, a0c0, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 0 * zmS + 8 * znS, a0c1, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 1 * zmS + 0 * znS, a1c0, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 1 * zmS + 8 * znS, a1c1, alphaF, betaF, betaPresent, znS);
}

template <typename Z>
static __attribute__((target("avx2,f16c,fma"))) void serialGemmPackedAB_1x16_(
    const float* __restrict ap, const float* __restrict yp, Z* __restrict zCol,
    sd::LongType K, sd::LongType znS,
    float alphaF, float betaF, bool betaPresent) {
  __m256 a0c0 = _mm256_setzero_ps(), a0c1 = _mm256_setzero_ps();
  sd::LongType k = 0;
  for (; k + 4 <= K; k += 4, ap += 4, yp += 64) {
    for (int u = 0; u < 4; ++u) {
      const float* yu = yp + u * 16;
      const __m256 va = _mm256_broadcast_ss(ap + u);
      a0c0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(yu + 0), a0c0);
      a0c1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(yu + 8), a0c1);
    }
  }
  for (; k < K; ++k, ap += 1, yp += 16) {
    const __m256 va = _mm256_broadcast_ss(ap);
    a0c0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(yp + 0), a0c0);
    a0c1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(yp + 8), a0c1);
  }
  serialStore8_<Z>(zCol + 0 * znS, a0c0, alphaF, betaF, betaPresent, znS);
  serialStore8_<Z>(zCol + 8 * znS, a0c1, alphaF, betaF, betaPresent, znS);
}

template <typename Z>
static __attribute__((target("avx2,f16c,fma"))) void serialGemmPackedAB16_(
    const float* aPackedBatch, sd::LongType M, const float* yPack16, Z* zBatch,
    sd::LongType K, sd::LongType nCol, sd::LongType zmS, sd::LongType znS,
    float alphaF, float betaF, bool betaPresent) {
  Z* zCol = zBatch + nCol * znS;
  sd::LongType m0 = 0;
  while (m0 + 6 <= M) {
    serialGemmPackedAB_6x16_<Z>(aPackedBatch + m0 * K, yPack16, zCol + m0 * zmS,
                                K, zmS, znS, alphaF, betaF, betaPresent);
    m0 += 6;
  }
  const sd::LongType rem = M - m0;
  if (rem == 5) {
    serialGemmPackedAB_5x16_<Z>(aPackedBatch + m0 * K, yPack16, zCol + m0 * zmS,
                                K, zmS, znS, alphaF, betaF, betaPresent);
  } else if (rem == 4) {
    serialGemmPackedAB_4x16_<Z>(aPackedBatch + m0 * K, yPack16, zCol + m0 * zmS,
                                K, zmS, znS, alphaF, betaF, betaPresent);
  } else if (rem == 3) {
    serialGemmPackedAB_3x16_<Z>(aPackedBatch + m0 * K, yPack16, zCol + m0 * zmS,
                                K, zmS, znS, alphaF, betaF, betaPresent);
  } else if (rem == 2) {
    serialGemmPackedAB_2x16_<Z>(aPackedBatch + m0 * K, yPack16, zCol + m0 * zmS,
                                K, zmS, znS, alphaF, betaF, betaPresent);
  } else if (rem == 1) {
    serialGemmPackedAB_1x16_<Z>(aPackedBatch + m0 * K, yPack16, zCol + m0 * zmS,
                                K, znS, alphaF, betaF, betaPresent);
  }
}

// Col-major Y (ykS == 1, e.g. ty==1 [N,K]): 8x8 in-register transpose gives exact
// k=0..K-1 serial FMA across 8 output columns simultaneously with contiguous Y loads.
template <typename Y, typename Z>
static __attribute__((target("avx2,f16c,fma"))) void serialGemmColMajorYTile_(
    const float* aF32, sd::LongType mCount, const Y* yBase, Z* zBase,
    sd::LongType K, sd::LongType n0, sd::LongType n1,
    sd::LongType ynS, sd::LongType zmS, sd::LongType znS,
    float alphaF, float betaF, bool betaPresent) {
  sd::LongType n = n0;
  for (; n + 8 <= n1; n += 8) {
    const Y* yp0 = yBase + (n + 0) * ynS;
    const Y* yp1 = yBase + (n + 1) * ynS;
    const Y* yp2 = yBase + (n + 2) * ynS;
    const Y* yp3 = yBase + (n + 3) * ynS;
    const Y* yp4 = yBase + (n + 4) * ynS;
    const Y* yp5 = yBase + (n + 5) * ynS;
    const Y* yp6 = yBase + (n + 6) * ynS;
    const Y* yp7 = yBase + (n + 7) * ynS;
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    const float* a0 = aF32;
    const float* a1 = mCount > 1 ? aF32 + 1 * K : aF32;
    const float* a2 = mCount > 2 ? aF32 + 2 * K : aF32;
    const float* a3 = mCount > 3 ? aF32 + 3 * K : aF32;

    sd::LongType k = 0;
    for (; k + 8 <= K; k += 8) {
      const __m256 r0 = serialLoad8F32_<Y>(yp0 + k);
      const __m256 r1 = serialLoad8F32_<Y>(yp1 + k);
      const __m256 r2 = serialLoad8F32_<Y>(yp2 + k);
      const __m256 r3 = serialLoad8F32_<Y>(yp3 + k);
      const __m256 r4 = serialLoad8F32_<Y>(yp4 + k);
      const __m256 r5 = serialLoad8F32_<Y>(yp5 + k);
      const __m256 r6 = serialLoad8F32_<Y>(yp6 + k);
      const __m256 r7 = serialLoad8F32_<Y>(yp7 + k);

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

      const __m256 c0 = _mm256_permute2f128_ps(s0, s4, 0x20);
      const __m256 c1 = _mm256_permute2f128_ps(s1, s5, 0x20);
      const __m256 c2 = _mm256_permute2f128_ps(s2, s6, 0x20);
      const __m256 c3 = _mm256_permute2f128_ps(s3, s7, 0x20);
      const __m256 c4 = _mm256_permute2f128_ps(s0, s4, 0x31);
      const __m256 c5 = _mm256_permute2f128_ps(s1, s5, 0x31);
      const __m256 c6 = _mm256_permute2f128_ps(s2, s6, 0x31);
      const __m256 c7 = _mm256_permute2f128_ps(s3, s7, 0x31);

      acc0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k + 0]), c0, acc0);
      acc0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k + 1]), c1, acc0);
      acc0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k + 2]), c2, acc0);
      acc0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k + 3]), c3, acc0);
      acc0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k + 4]), c4, acc0);
      acc0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k + 5]), c5, acc0);
      acc0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k + 6]), c6, acc0);
      acc0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k + 7]), c7, acc0);
      if (mCount > 1) {
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[k + 0]), c0, acc1);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[k + 1]), c1, acc1);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[k + 2]), c2, acc1);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[k + 3]), c3, acc1);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[k + 4]), c4, acc1);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[k + 5]), c5, acc1);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[k + 6]), c6, acc1);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[k + 7]), c7, acc1);
      }
      if (mCount > 2) {
        acc2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[k + 0]), c0, acc2);
        acc2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[k + 1]), c1, acc2);
        acc2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[k + 2]), c2, acc2);
        acc2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[k + 3]), c3, acc2);
        acc2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[k + 4]), c4, acc2);
        acc2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[k + 5]), c5, acc2);
        acc2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[k + 6]), c6, acc2);
        acc2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[k + 7]), c7, acc2);
      }
      if (mCount > 3) {
        acc3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[k + 0]), c0, acc3);
        acc3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[k + 1]), c1, acc3);
        acc3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[k + 2]), c2, acc3);
        acc3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[k + 3]), c3, acc3);
        acc3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[k + 4]), c4, acc3);
        acc3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[k + 5]), c5, acc3);
        acc3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[k + 6]), c6, acc3);
        acc3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[k + 7]), c7, acc3);
      }
    }
    for (; k < K; ++k) {
      alignas(32) float yCol[8] = {
          serialLoad1F32_<Y>(yp0 + k), serialLoad1F32_<Y>(yp1 + k),
          serialLoad1F32_<Y>(yp2 + k), serialLoad1F32_<Y>(yp3 + k),
          serialLoad1F32_<Y>(yp4 + k), serialLoad1F32_<Y>(yp5 + k),
          serialLoad1F32_<Y>(yp6 + k), serialLoad1F32_<Y>(yp7 + k)};
      const __m256 vc = _mm256_load_ps(yCol);
      acc0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k]), vc, acc0);
      if (mCount > 1) acc1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[k]), vc, acc1);
      if (mCount > 2) acc2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[k]), vc, acc2);
      if (mCount > 3) acc3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[k]), vc, acc3);
    }
    serialStore8_<Z>(zBase + 0 * zmS + n * znS, acc0, alphaF, betaF, betaPresent, znS);
    if (mCount > 1) serialStore8_<Z>(zBase + 1 * zmS + n * znS, acc1, alphaF, betaF, betaPresent, znS);
    if (mCount > 2) serialStore8_<Z>(zBase + 2 * zmS + n * znS, acc2, alphaF, betaF, betaPresent, znS);
    if (mCount > 3) serialStore8_<Z>(zBase + 3 * zmS + n * znS, acc3, alphaF, betaF, betaPresent, znS);
  }
  for (; n < n1; ++n) {
    const Y* yp = yBase + n * ynS;
    for (sd::LongType mi = 0; mi < mCount; ++mi) {
      const float* aRow = aF32 + mi * K;
      float sum = 0.0f;
      for (sd::LongType k = 0; k < K; ++k) {
        const float yv = serialLoad1F32_<Y>(yp + k);
        sum = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(aRow[k]), _mm_set_ss(yv), _mm_set_ss(sum)));
      }
      serialStore1_<Z>(zBase + mi * zmS + n * znS, sum, alphaF, betaF, betaPresent);
    }
  }
}
#endif

struct MmulCpuTopology_ {
  int physicalCores = 1;
  int l3PhysicalCores = 1;
};

#if defined(__linux__)
static std::set<int> mmulParseCpuList_(const std::string& listStr) {
  std::set<int> cpus;
  size_t pos = 0;
  while (pos < listStr.size()) {
    while (pos < listStr.size() && (listStr[pos] == ',' || listStr[pos] == ' ' || listStr[pos] == '\n' || listStr[pos] == '\r'))
      ++pos;
    if (pos >= listStr.size()) break;
    size_t end = listStr.find(',', pos);
    std::string tok = listStr.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
    size_t dash = tok.find('-');
    try {
      if (dash == std::string::npos) {
        cpus.insert(std::stoi(tok));
      } else {
        int lo = std::stoi(tok.substr(0, dash));
        int hi = std::stoi(tok.substr(dash + 1));
        for (int c = lo; c <= hi; ++c) cpus.insert(c);
      }
    } catch (...) {
    }
    if (end == std::string::npos) break;
    pos = end + 1;
  }
  return cpus;
}
#endif

static MmulCpuTopology_ mmulDetectCpuTopology_() {
  static const MmulCpuTopology_ info = []() -> MmulCpuTopology_ {
    MmulCpuTopology_ out;
#if defined(__linux__)
    std::set<std::pair<int, int>> uniqueCores;
    std::set<int> l3Cpus;
    {
      std::ifstream l3File("/sys/devices/system/cpu/cpu0/cache/index3/shared_cpu_list");
      std::string line;
      if (l3File.is_open() && std::getline(l3File, line)) {
        l3Cpus = mmulParseCpuList_(line);
      }
    }
    std::set<int> presentCpus;
    {
      std::ifstream presentFile("/sys/devices/system/cpu/present");
      std::string line;
      if (presentFile.is_open() && std::getline(presentFile, line)) {
        presentCpus = mmulParseCpuList_(line);
      }
    }
    if (presentCpus.empty()) {
      const unsigned hc = std::thread::hardware_concurrency();
      const int maxCpu = std::max(32, static_cast<int>(hc) * 2);
      for (int cpu = 0; cpu < maxCpu; ++cpu) presentCpus.insert(cpu);
    }
    std::set<std::pair<int, int>> l3UniqueCores;
    for (int cpu : presentCpus) {
      std::ifstream pkgFile("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/physical_package_id");
      std::ifstream coreFile("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/core_id");
      if (!pkgFile.is_open() || !coreFile.is_open()) continue;
      int pkg = 0, core = 0;
      if ((pkgFile >> pkg) && (coreFile >> core)) {
        uniqueCores.insert({pkg, core});
        if (l3Cpus.count(cpu) != 0) l3UniqueCores.insert({pkg, core});
      }
    }
    if (!uniqueCores.empty()) {
      out.physicalCores = static_cast<int>(uniqueCores.size());
      out.l3PhysicalCores = l3UniqueCores.empty() ? out.physicalCores : static_cast<int>(l3UniqueCores.size());
      return out;
    }
#endif
    const unsigned hc = std::thread::hardware_concurrency();
    const int n = hc > 0 ? static_cast<int>(hc) : 1;
    out.physicalCores = n;
    out.l3PhysicalCores = n;
    return out;
  }();
  return info;
}

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
// Pure-register single-pass AVX2+FMA GEMV for M=1 FP32 row-major B ([K, N]) over NVECS*8 columns (NVECS in 1..12).
// Holds all NVECS accumulators in YMM registers (max 12/16 YMM regs -> zero spills), so every decode projection
// per-thread slice (e.g. 24 cols for k/v, 40/72 cols for q/o/down, 96 cols for gate/up/lm_head) runs in a single K-pass.
template <int NVECS, bool Accumulate>
static __attribute__((target("avx2,fma"))) void mmulF32RowMajorM1Tile_(
    const float* aRow, const float* bBase, float* cRow,
    sd::LongType kBegin, sd::LongType kEnd, sd::LongType n0, sd::LongType ykS) {
  __m256 acc[NVECS];
  float* dst = cRow + n0;
  if constexpr (Accumulate) {
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 12
#endif
    for (int v = 0; v < NVECS; ++v) acc[v] = _mm256_loadu_ps(dst + v * 8);
  } else {
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 12
#endif
    for (int v = 0; v < NVECS; ++v) acc[v] = _mm256_setzero_ps();
  }
  const sd::LongType kLen = kEnd - kBegin;
  const sd::LongType pfDist = (kLen >= 16) ? (ykS >= 4096 ? 4 : (ykS >= 512 && ykS < 1024 && kLen <= 768 ? 12 : 0)) : 0;
  const int pfStep = (ykS >= 4096) ? 128 : 64;
  const float* yr = bBase + kBegin * ykS + n0;
  for (sd::LongType k = kBegin; k < kEnd; ++k) {
    if (pfDist > 0 && k + pfDist < kEnd) {
      const char* pf = reinterpret_cast<const char*>(yr + pfDist * ykS);
      for (int off = 0; off < NVECS * 32; off += pfStep) {
        _mm_prefetch(pf + off, _MM_HINT_T0);
      }
    }
    const __m256 va = _mm256_set1_ps(aRow[k]);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 12
#endif
    for (int v = 0; v < NVECS; ++v) {
      acc[v] = _mm256_fmadd_ps(va, _mm256_loadu_ps(yr + v * 8), acc[v]);
    }
    yr += ykS;
  }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 12
#endif
  for (int v = 0; v < NVECS; ++v) {
    _mm256_storeu_ps(dst + v * 8, acc[v]);
  }
}

template <bool Accumulate>
static void mmulF32RowMajorM1RangeK_(
    const float* aRow, const float* bBase, float* cRow,
    sd::LongType kBegin, sd::LongType kEnd, sd::LongType n0, sd::LongType n1, sd::LongType ykS) {
  sd::LongType c = n0;
  for (; c + 96 <= n1; c += 96) {
    mmulF32RowMajorM1Tile_<12, Accumulate>(aRow, bBase, cRow, kBegin, kEnd, c, ykS);
  }
  const sd::LongType remVecs = (n1 - c) / 8;
  switch (remVecs) {
    case 11: mmulF32RowMajorM1Tile_<11, Accumulate>(aRow, bBase, cRow, kBegin, kEnd, c, ykS); c += 88; break;
    case 10: mmulF32RowMajorM1Tile_<10, Accumulate>(aRow, bBase, cRow, kBegin, kEnd, c, ykS); c += 80; break;
    case 9:  mmulF32RowMajorM1Tile_<9, Accumulate>(aRow, bBase, cRow, kBegin, kEnd, c, ykS);  c += 72; break;
    case 8:  mmulF32RowMajorM1Tile_<8, Accumulate>(aRow, bBase, cRow, kBegin, kEnd, c, ykS);  c += 64; break;
    case 7:  mmulF32RowMajorM1Tile_<7, Accumulate>(aRow, bBase, cRow, kBegin, kEnd, c, ykS);  c += 56; break;
    case 6:  mmulF32RowMajorM1Tile_<6, Accumulate>(aRow, bBase, cRow, kBegin, kEnd, c, ykS);  c += 48; break;
    case 5:  mmulF32RowMajorM1Tile_<5, Accumulate>(aRow, bBase, cRow, kBegin, kEnd, c, ykS);  c += 40; break;
    case 4:  mmulF32RowMajorM1Tile_<4, Accumulate>(aRow, bBase, cRow, kBegin, kEnd, c, ykS);  c += 32; break;
    case 3:  mmulF32RowMajorM1Tile_<3, Accumulate>(aRow, bBase, cRow, kBegin, kEnd, c, ykS);  c += 24; break;
    case 2:  mmulF32RowMajorM1Tile_<2, Accumulate>(aRow, bBase, cRow, kBegin, kEnd, c, ykS);  c += 16; break;
    case 1:  mmulF32RowMajorM1Tile_<1, Accumulate>(aRow, bBase, cRow, kBegin, kEnd, c, ykS);  c += 8;  break;
    default: break;
  }
  if (c < n1) {
    for (sd::LongType col = c; col < n1; ++col) {
      float acc = Accumulate ? cRow[col] : 0.0f;
      const float* bp = bBase + kBegin * ykS + col;
      for (sd::LongType k = kBegin; k < kEnd; ++k) {
        acc = std::fmaf(aRow[k], *bp, acc);
        bp += ykS;
      }
      cRow[col] = acc;
    }
  }
}

static void mmulF32RowMajorM1Avx2_(
    const float* aRow, const float* bBase, float* cRow,
    sd::LongType K, sd::LongType n0, sd::LongType n1, sd::LongType ykS) {
  // For very wide row-major matrices (e.g. LM head ykS=49280), block K into 64-row strips
  // (fitting Zen 3's 64-entry L1 DTLB) over 1024-float (4 KB page) column blocks so each
  // touched page is streamed completely while keeping exact ascending k=0..K-1 FMA order (0 ULP).
  // Moderate widths (e.g. FFN ykS=1536) stream faster in a single K pass with zero cRow reloads.
  if (ykS >= 4096 && (n1 - n0) > 256 && K > 64) {
    constexpr sd::LongType kColBlock = 1024;
    constexpr sd::LongType kRowBlock = 64;
    for (sd::LongType c0 = n0; c0 < n1; c0 += kColBlock) {
      const sd::LongType c1 = (c0 + kColBlock < n1) ? (c0 + kColBlock) : n1;
      for (sd::LongType k0 = 0; k0 < K; k0 += kRowBlock) {
        const sd::LongType k1 = (k0 + kRowBlock < K) ? (k0 + kRowBlock) : K;
        if (k0 == 0) {
          mmulF32RowMajorM1RangeK_<false>(aRow, bBase, cRow, k0, k1, c0, c1, ykS);
        } else {
          mmulF32RowMajorM1RangeK_<true>(aRow, bBase, cRow, k0, k1, c0, c1, ykS);
        }
      }
    }
    return;
  }
  mmulF32RowMajorM1RangeK_<false>(aRow, bBase, cRow, 0, K, n0, n1, ykS);
}

static __attribute__((target("avx2,fma"))) void mmulF32KContigM1Avx2_(
    const float* aRow, const float* bBase, float* cRow,
    sd::LongType K, sd::LongType n0, sd::LongType n1, sd::LongType ynS);

// Shared zero-alloc FP32 small-M (M <= 4) AVX2+FMA decode GEMV/GEMM dispatcher
// used by both mmulMxMImpl (2D x 2D) and mmulNxN (3D [1, M, K] x 2D [K, N]).
static void mmulF32SmallMRun_(const float* aPtr, sd::LongType aRowStride,
                              const float* bPtr, bool bNContig, sd::LongType ykS, sd::LongType ynS,
                              float* cPtr, sd::LongType zmS,
                              sd::LongType M, sd::LongType K, sd::LongType N) {
  std::vector<float> aPacked;
  const float* aUse = aPtr;
  if (M > 1 && aRowStride != K) {
    aPacked.resize(static_cast<size_t>(M * K));
    for (sd::LongType mi = 0; mi < M; ++mi) {
      std::memcpy(aPacked.data() + mi * K, aPtr + mi * aRowStride, static_cast<size_t>(K) * sizeof(float));
    }
    aUse = aPacked.data();
  }
  const sd::LongType nVecs8 = (N + 7) / 8;
  const sd::LongType totalMacs = M * N * K;

  auto runColRange = [&](sd::LongType colBegin, sd::LongType colEnd) {
    if (bNContig) {
      if (M == 1) {
        mmulF32RowMajorM1Avx2_(aUse, bPtr, cPtr, K, colBegin, colEnd, ykS);
      } else {
        sd::LongType c = colBegin;
        while (c + 32 <= colEnd) {
          serialGemmRowMajorYTile_<float, float>(aUse, M, bPtr, cPtr, K, c, c + 32, ykS, zmS, 1, 1.0f, 0.0f, false);
          c += 32;
        }
        if (c < colEnd) {
          serialGemmRowMajorYTile_<float, float>(aUse, M, bPtr, cPtr, K, c, colEnd, ykS, zmS, 1, 1.0f, 0.0f, false);
        }
      }
    } else if (M == 1) {
      mmulF32KContigM1Avx2_(aUse, bPtr, cPtr, K, colBegin, colEnd, ynS);
    } else {
      sd::LongType c = colBegin;
      while (c < colEnd) {
        const sd::LongType cNext = (c + 32 < colEnd) ? (c + 32) : colEnd;
        serialGemmColMajorYTile_<float, float>(aUse, M, bPtr, cPtr, K, c, cNext, ynS, zmS, 1, 1.0f, 0.0f, false);
        c = cNext;
      }
    }
  };

  if (totalMacs <= 32768LL || nVecs8 <= 1) {
    runColRange(0, N);
    return;
  }
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const MmulCpuTopology_ topo = mmulDetectCpuTopology_();
  const int l3Max = std::min(envMax, topo.l3PhysicalCores);
  // Keep all small-M decode projections inside one L3/CCD domain (CCD 0 on multi-CCD Zen):
  // waking CCD 1 adds ~20us cross-CCD barrier + all-core boost clock drop for <3% peak bandwidth.
  // Scale down thread count on small projections (e.g. 576x192 K/V, Kokoro 128x1024 AdaIN) to
  // avoid waking excess workers, and dispatch through the zero-futex decode spin pool instead of
  // futex-based parallel_tad (~0.3 us vs ~15-20 us wakeup per call).
  int capThreads = l3Max;
  if (totalMacs <= 65536LL) {
    capThreads = std::min(capThreads, 2);
  } else if (totalMacs <= 262144LL) {
    capThreads = std::min(capThreads, 4);
  }
  const sd::LongType numThreads = std::max<sd::LongType>(1, std::min<sd::LongType>(capThreads, nVecs8));
  if (numThreads <= 1) {
    runColRange(0, N);
    return;
  }
  const sd::LongType baseVecs = nVecs8 / numThreads;
  const sd::LongType remVecs = nVecs8 % numThreads;
  const int nW = static_cast<int>(numThreads);
  struct SmallMSpinCtx {
    decltype(&runColRange) fn;
    sd::LongType baseVecs;
    sd::LongType remVecs;
    sd::LongType N;
  } sctx{&runColRange, baseVecs, remVecs, N};
  auto spinFn = +[](int tid, void* raw) {
    const auto* c = static_cast<const SmallMSpinCtx*>(raw);
    const sd::LongType v0 = tid * c->baseVecs + (tid < c->remVecs ? tid : c->remVecs);
    const sd::LongType v1 = v0 + c->baseVecs + (tid < c->remVecs ? 1 : 0);
    const sd::LongType c0 = v0 * 8;
    const sd::LongType c1 = (v1 * 8 < c->N) ? (v1 * 8) : c->N;
    if (c0 < c1) (*(c->fn))(c0, c1);
  };
  const bool ranSpin = (nW <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                           ? sd::detail::tryRunCpuDecodeSpinTasks(nW, spinFn, &sctx)
                           : (nW <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                              sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &sctx));
  if (ranSpin) return;
  auto func = PRAGMA_THREADS_FOR {
    for (sd::LongType tid = start; tid < stop; tid += increment) {
      const sd::LongType v0 = tid * baseVecs + (tid < remVecs ? tid : remVecs);
      const sd::LongType v1 = v0 + baseVecs + (tid < remVecs ? 1 : 0);
      const sd::LongType c0 = v0 * 8;
      const sd::LongType c1 = (v1 * 8 < N) ? (v1 * 8) : N;
      if (c0 < c1) runColRange(c0, c1);
    }
  };
  samediff::Threads::parallel_tad(func, 0, numThreads, 1, numThreads);
}

// Transpose-free AVX2+FMA GEMV for M=1 FP32 K-contiguous B ([N, K] transposed):
// computes 4 output columns simultaneously with contiguous loads along K and zero 8x8 transpose.
static __attribute__((target("avx2,fma"))) void mmulF32KContigM1Avx2_(
    const float* aRow, const float* bBase, float* cRow,
    sd::LongType K, sd::LongType n0, sd::LongType n1, sd::LongType ynS) {
  sd::LongType n = n0;
  const sd::LongType kVec16 = (K / 16) * 16;
  const sd::LongType kVec8 = (K / 8) * 8;
  for (; n + 4 <= n1; n += 4) {
    const float* b0 = bBase + (n + 0) * ynS;
    const float* b1 = bBase + (n + 1) * ynS;
    const float* b2 = bBase + (n + 2) * ynS;
    const float* b3 = bBase + (n + 3) * ynS;
    __m256 s0a = _mm256_setzero_ps(), s0b = _mm256_setzero_ps();
    __m256 s1a = _mm256_setzero_ps(), s1b = _mm256_setzero_ps();
    __m256 s2a = _mm256_setzero_ps(), s2b = _mm256_setzero_ps();
    __m256 s3a = _mm256_setzero_ps(), s3b = _mm256_setzero_ps();
    sd::LongType k = 0;
    for (; k < kVec16; k += 16) {
      if (k + 48 < K) {
        _mm_prefetch(reinterpret_cast<const char*>(b0 + k + 48), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(b1 + k + 48), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(b2 + k + 48), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(b3 + k + 48), _MM_HINT_T0);
      }
      const __m256 va0 = _mm256_loadu_ps(aRow + k);
      const __m256 va1 = _mm256_loadu_ps(aRow + k + 8);
      s0a = _mm256_fmadd_ps(va0, _mm256_loadu_ps(b0 + k), s0a);
      s0b = _mm256_fmadd_ps(va1, _mm256_loadu_ps(b0 + k + 8), s0b);
      s1a = _mm256_fmadd_ps(va0, _mm256_loadu_ps(b1 + k), s1a);
      s1b = _mm256_fmadd_ps(va1, _mm256_loadu_ps(b1 + k + 8), s1b);
      s2a = _mm256_fmadd_ps(va0, _mm256_loadu_ps(b2 + k), s2a);
      s2b = _mm256_fmadd_ps(va1, _mm256_loadu_ps(b2 + k + 8), s2b);
      s3a = _mm256_fmadd_ps(va0, _mm256_loadu_ps(b3 + k), s3a);
      s3b = _mm256_fmadd_ps(va1, _mm256_loadu_ps(b3 + k + 8), s3b);
    }
    s0a = _mm256_add_ps(s0a, s0b);
    s1a = _mm256_add_ps(s1a, s1b);
    s2a = _mm256_add_ps(s2a, s2b);
    s3a = _mm256_add_ps(s3a, s3b);
    for (; k < kVec8; k += 8) {
      const __m256 va0 = _mm256_loadu_ps(aRow + k);
      s0a = _mm256_fmadd_ps(va0, _mm256_loadu_ps(b0 + k), s0a);
      s1a = _mm256_fmadd_ps(va0, _mm256_loadu_ps(b1 + k), s1a);
      s2a = _mm256_fmadd_ps(va0, _mm256_loadu_ps(b2 + k), s2a);
      s3a = _mm256_fmadd_ps(va0, _mm256_loadu_ps(b3 + k), s3a);
    }
    // Horizontal reduction of 4 __m256 accumulators -> 4 floats
    __m128 h0 = _mm_add_ps(_mm256_castps256_ps128(s0a), _mm256_extractf128_ps(s0a, 1));
    __m128 h1 = _mm_add_ps(_mm256_castps256_ps128(s1a), _mm256_extractf128_ps(s1a, 1));
    __m128 h2 = _mm_add_ps(_mm256_castps256_ps128(s2a), _mm256_extractf128_ps(s2a, 1));
    __m128 h3 = _mm_add_ps(_mm256_castps256_ps128(s3a), _mm256_extractf128_ps(s3a, 1));
    __m128 p01 = _mm_hadd_ps(h0, h1);
    __m128 p23 = _mm_hadd_ps(h2, h3);
    __m128 sums = _mm_hadd_ps(p01, p23);
    alignas(16) float out4[4];
    _mm_store_ps(out4, sums);
    for (sd::LongType kt = k; kt < K; ++kt) {
      const float av = aRow[kt];
      out4[0] += av * b0[kt];
      out4[1] += av * b1[kt];
      out4[2] += av * b2[kt];
      out4[3] += av * b3[kt];
    }
    cRow[n + 0] = out4[0];
    cRow[n + 1] = out4[1];
    cRow[n + 2] = out4[2];
    cRow[n + 3] = out4[3];
  }
  for (; n < n1; ++n) {
    const float* bn = bBase + n * ynS;
    __m256 sa = _mm256_setzero_ps();
    sd::LongType k = 0;
    for (; k < kVec8; k += 8) {
      sa = _mm256_fmadd_ps(_mm256_loadu_ps(aRow + k), _mm256_loadu_ps(bn + k), sa);
    }
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(sa), _mm256_extractf128_ps(sa, 1));
    h = _mm_hadd_ps(h, h);
    h = _mm_hadd_ps(h, h);
    float sum = _mm_cvtss_f32(h);
    for (; k < K; ++k) sum += aRow[k] * bn[k];
    cRow[n] = sum;
  }
}
#endif

static sd::LongType mmulChooseThreads_(sd::LongType M, sd::LongType totalMacs, sd::LongType totalTasks) {
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const MmulCpuTopology_ topo = mmulDetectCpuTopology_();
  const int physMax = std::min(envMax, topo.physicalCores);
  const int l3Max = std::min(envMax, topo.l3PhysicalCores);
  // Multi-row compute-bound GEMMs (prefill M >= 12 / batched) scale across all physical cores;
  // single/small-batch memory-bound GEMVs (M <= 11, incl. decode M=1 & MTP verify W=5) stay on
  // the zero-futex 8-core cross-CCD spin pool which already saturates DDR4 bandwidth.
  int desired = (M >= 12 && totalMacs >= 8388608LL) ? physMax : l3Max;
  if (totalMacs < 262144LL) {
    const int64_t scaled = (totalMacs + 65535LL) / 65536LL;
    desired = static_cast<int>(std::min<int64_t>(std::max<int64_t>(2, scaled), l3Max));
  }
  return std::max<sd::LongType>(1, std::min<sd::LongType>(desired, totalTasks));
}

// Explicit, shape-invariant arithmetic. Parallelize outputs, never the K recurrence.
// Private templates are completely defined before their selective dispatch.
template <typename X, typename Y = X, typename Z = X>
static void serialGemm(NDArray* x, NDArray* y, NDArray* z, bool tx, bool ty, double alpha, double beta) {
  const X* xb = x->bufferAsT<X>();
  const Y* yb = y->bufferAsT<Y>();
  Z* zb = z->bufferAsT<Z>();
  const auto* xs = x->shapeInfo();
  const auto* ys = y->shapeInfo();
  const auto* zs = z->shapeInfo();

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
  using AccT = typename simdOps::AggregateType<Z>::type;
  if constexpr (std::is_same<AccT, float>::value &&
                (std::is_same<X, float>::value || std::is_same<X, float16>::value || std::is_same<X, bfloat16>::value) &&
                (std::is_same<Y, float>::value || std::is_same<Y, float16>::value || std::is_same<Y, bfloat16>::value) &&
                (std::is_same<Z, float>::value || std::is_same<Z, float16>::value || std::is_same<Z, bfloat16>::value)) {
    static const bool hasAvx2F16cFma =
        __builtin_cpu_supports("avx2") && cpuSupportsF16c() && __builtin_cpu_supports("fma");
    const int xr = shape::rank(xs);
    const int yr = shape::rank(ys);
    const int zr = shape::rank(zs);
    if (hasAvx2F16cFma && xr >= 2 && yr >= 2 && zr >= 2 && zr == std::max(xr, yr)) {
      const sd::LongType M = shape::shapeOf(zs)[zr - 2];
      const sd::LongType N = shape::shapeOf(zs)[zr - 1];
      const sd::LongType K = shape::shapeOf(xs)[tx ? xr - 2 : xr - 1];
      const sd::LongType xmS = shape::stride(xs)[tx ? xr - 1 : xr - 2];
      const sd::LongType xkS = shape::stride(xs)[tx ? xr - 2 : xr - 1];
      const sd::LongType ykS = shape::stride(ys)[ty ? yr - 1 : yr - 2];
      const sd::LongType ynS = shape::stride(ys)[ty ? yr - 2 : yr - 1];
      const sd::LongType zmS = shape::stride(zs)[zr - 2];
      const sd::LongType znS = shape::stride(zs)[zr - 1];
      const bool yRowMajor = (N <= 1 || ynS == 1);
      const bool yColMajor = !yRowMajor && (K <= 1 || ykS == 1);

      if (M > 0 && N > 0 && K >= 0 && (yRowMajor || yColMajor)) {
        const int batchRank = zr - 2;
        sd::LongType batchCount = 1;
        for (int d = 0; d < batchRank; ++d) batchCount *= shape::shapeOf(zs)[d];

        const float alphaF = static_cast<float>(alpha);
        const float betaF = static_cast<float>(beta);
        const bool betaPresent = (beta != 0.0);

        // Precompute per-batch base offsets (handles broadcast and arbitrary strides)
        // using stack storage for small batch counts (zero heap alloc on batchCount == 1).
        sd::LongType xboStack[8] = {};
        sd::LongType yboStack[8] = {};
        sd::LongType zboStack[8] = {};
        std::vector<sd::LongType> xBatchOff;
        std::vector<sd::LongType> yBatchOff;
        std::vector<sd::LongType> zBatchOff;
        sd::LongType* xboMut = xboStack;
        sd::LongType* yboMut = yboStack;
        sd::LongType* zboMut = zboStack;
        if (batchCount > 8) {
          xBatchOff.assign(static_cast<size_t>(batchCount), 0);
          yBatchOff.assign(static_cast<size_t>(batchCount), 0);
          zBatchOff.assign(static_cast<size_t>(batchCount), 0);
          xboMut = xBatchOff.data();
          yboMut = yBatchOff.data();
          zboMut = zBatchOff.data();
        }
        if (batchRank > 0 && batchCount > 1) {
          sd::LongType bCoords[SD_MAX_RANK] = {};
          const auto* zShape = shape::shapeOf(zs);
          const auto* zStr = shape::stride(zs);
          const auto* xShape = shape::shapeOf(xs);
          const auto* xStr = shape::stride(xs);
          const auto* yShape = shape::shapeOf(ys);
          const auto* yStr = shape::stride(ys);
          for (sd::LongType b = 0; b < batchCount; ++b) {
            sd::LongType rem = b;
            for (int d = batchRank - 1; d >= 0; --d) {
              bCoords[d] = rem % zShape[d];
              rem /= zShape[d];
            }
            sd::LongType xo = 0, yo = 0, zo = 0;
            for (int d = 0; d < batchRank; ++d) zo += bCoords[d] * zStr[d];
            for (int d = 0; d < xr - 2; ++d)
              if (xShape[d] != 1) xo += bCoords[batchRank - (xr - 2) + d] * xStr[d];
            for (int d = 0; d < yr - 2; ++d)
              if (yShape[d] != 1) yo += bCoords[batchRank - (yr - 2) + d] * yStr[d];
            xboMut[b] = xo;
            yboMut[b] = yo;
            zboMut[b] = zo;
          }
        }
        const sd::LongType* xboPtr = xboMut;
        const sd::LongType* yboPtr = yboMut;
        const sd::LongType* zboPtr = zboMut;

        // Pre-convert A to float32 when total size is modest (all LLM decode/prefill shapes),
        // using a stack buffer up to 8192 floats (zero heap alloc on decode/small prefill).
        const sd::LongType totalARows = batchCount * M;
        const bool preconvertA = (K > 0 && totalARows * K <= 1048576);
        const bool useRowYPack =
            preconvertA && yRowMajor && K > 0 && K <= 8192 &&
            ((sizeof(Y) < 4 && M >= 4) ||
             (M >= 6 && ykS * static_cast<sd::LongType>(sizeof(Y)) >= 2048));
        const bool useColYPack = preconvertA && !yRowMajor && K > 0 && K <= 8192 && M >= 4;
        const bool usePackedAPanels = (useRowYPack || useColYPack) && ((N & 15) == 0);
        alignas(32) float aStack[8192];
        std::vector<float> aAllF32;
        float* aAllMut = nullptr;
        if (preconvertA) {
          const sd::LongType totalA = totalARows * K;
          if (totalA <= 8192) {
            aAllMut = aStack;
          } else {
            aAllF32.resize(static_cast<size_t>(totalA));
            aAllMut = aAllF32.data();
          }
          if (usePackedAPanels) {
            for (sd::LongType b = 0; b < batchCount; ++b) {
              const X* xSlice = xb + xboPtr[b];
              serialPackAPanelRange_<X>(xSlice, aAllMut + b * M * K, M, K, xmS, xkS);
            }
          } else {
            for (sd::LongType b = 0; b < batchCount; ++b) {
              const X* xSlice = xb + xboPtr[b];
              for (sd::LongType m = 0; m < M; ++m) {
                serialConvertRowF32_<X>(xSlice + m * xmS, aAllMut + (b * M + m) * K, K, xkS);
              }
            }
          }
        }
        const float* aAllPtr = aAllMut;
        const sd::LongType totalMacs = batchCount * M * N * std::max<sd::LongType>(K, 1);

        if (preconvertA) {
          // L2-cache-blocked N-outer / M-inner scheduling with 1-pass L2-resident FP32 Y packing
          // for prefill (M >= 4): reads each weight strip ONCE (full 64B cache lines for F16/BF16,
          // single TLB walk, single F16C/BF16 decode & col-major 8x8 transpose) and runs the 0-ULP
          // bit-exact 6x16/5x16/4x16/3x16/2x16/1x16 ascending-K FMA microkernels over contiguous L2 data.
          const sd::LongType nTile =
              useRowYPack ? (K <= 2048 ? 32 : 16)
                          : (useColYPack ? (K <= 2048 ? 32 : 16)
                                         : (yRowMajor ? (M == 1 ? 64
                                                                : (M == 2 ? 32
                                                                          : ((K * 64 * static_cast<sd::LongType>(sizeof(Y)) <= 262144) ? 64 : 32)))
                                                      : 32));
          const sd::LongType nTiles = (N + nTile - 1) / nTile;
          const sd::LongType totalNTasks = batchCount * nTiles;

          auto runNTask = [&](sd::LongType taskIdx) {
            const sd::LongType nIdx = taskIdx % nTiles;
            const sd::LongType b = taskIdx / nTiles;
            const sd::LongType n0 = nIdx * nTile;
            const sd::LongType n1 = std::min(N, n0 + nTile);
            const float* aBatch = aAllPtr + b * M * K;
            const Y* ySlice = yb + yboPtr[b];
            Z* zBatch = zb + zboPtr[b];
            if (useRowYPack) {
              thread_local std::vector<float> tlRowYPack;
              const sd::LongType width = n1 - n0;
              if (width == 32) {
                const size_t need = static_cast<size_t>(K) * 32u;
                if (tlRowYPack.size() < need) tlRowYPack.resize(need);
                float* packA = tlRowYPack.data();
                float* packB = packA + static_cast<size_t>(K) * 16u;
                serialPackRowMajorY32To2x16_<Y>(ySlice, K, n0, ykS, packA, packB);
                if (usePackedAPanels) {
                  serialGemmPackedAB16_<Z>(aBatch, M, packA, zBatch, K, n0, zmS, znS, alphaF, betaF, betaPresent);
                  serialGemmPackedAB16_<Z>(aBatch, M, packB, zBatch, K, n0 + 16, zmS, znS, alphaF, betaF, betaPresent);
                } else {
                  serialGemmPackedY16_<Z>(aBatch, M, packA, zBatch, K, n0, zmS, znS, alphaF, betaF, betaPresent);
                  serialGemmPackedY16_<Z>(aBatch, M, packB, zBatch, K, n0 + 16, zmS, znS, alphaF, betaF, betaPresent);
                }
                return;
              }
              sd::LongType subN = n0;
              if (subN + 16 <= n1) {
                const size_t need = static_cast<size_t>(K) * 16u;
                if (tlRowYPack.size() < need) tlRowYPack.resize(need);
                float* packA = tlRowYPack.data();
                for (; subN + 16 <= n1; subN += 16) {
                  serialPackRowMajorY16_<Y>(ySlice, K, subN, ykS, packA);
                  if (usePackedAPanels) {
                    serialGemmPackedAB16_<Z>(aBatch, M, packA, zBatch, K, subN, zmS, znS, alphaF, betaF, betaPresent);
                  } else {
                    serialGemmPackedY16_<Z>(aBatch, M, packA, zBatch, K, subN, zmS, znS, alphaF, betaF, betaPresent);
                  }
                }
              }
              if (subN < n1) {
                serialGemmRowMajorYTile_<Y, Z>(aBatch, M, ySlice, zBatch, K, subN, n1, ykS, zmS, znS,
                                               alphaF, betaF, betaPresent);
              }
              return;
            }
            if (useColYPack) {
              thread_local std::vector<float> tlColYPack;
              sd::LongType subN = n0;
              if (subN + 16 <= n1) {
                const size_t need = static_cast<size_t>(K) * 16u;
                if (tlColYPack.size() < need) tlColYPack.resize(need);
                float* packA = tlColYPack.data();
                for (; subN + 16 <= n1; subN += 16) {
                  serialPackColMajorY16_<Y>(ySlice, K, subN, ynS, packA);
                  if (usePackedAPanels) {
                    serialGemmPackedAB16_<Z>(aBatch, M, packA, zBatch, K, subN, zmS, znS, alphaF, betaF, betaPresent);
                  } else {
                    serialGemmPackedY16_<Z>(aBatch, M, packA, zBatch, K, subN, zmS, znS, alphaF, betaF, betaPresent);
                  }
                }
              }
              if (subN < n1) {
                for (sd::LongType m0 = 0; m0 < M; m0 += 4) {
                  const sd::LongType mCnt = (m0 + 4 <= M) ? 4 : (M - m0);
                  serialGemmColMajorYTile_<Y, Z>(aBatch + m0 * K, mCnt, ySlice, zBatch + m0 * zmS,
                                                 K, subN, n1, ynS, zmS, znS, alphaF, betaF, betaPresent);
                }
              }
              return;
            }
            if (yRowMajor) {
              if (M == 1) {
                serialGemmRowMajorYTile_<Y, Z>(aBatch, 1, ySlice, zBatch, K, n0, n1, ykS, zmS, znS,
                                               alphaF, betaF, betaPresent);
              } else if (M == 2) {
                serialGemmRowMajorYTile_<Y, Z>(aBatch, 2, ySlice, zBatch, K, n0, n1, ykS, zmS, znS,
                                               alphaF, betaF, betaPresent);
              } else {
                sd::LongType m0 = 0;
                while (m0 + 6 <= M) {
                  for (sd::LongType subN = n0; subN < n1; subN += 16) {
                    const sd::LongType subN1 = (subN + 16 < n1) ? (subN + 16) : n1;
                    serialGemmRowMajorYTile_<Y, Z>(aBatch + m0 * K, 6, ySlice, zBatch + m0 * zmS,
                                                   K, subN, subN1, ykS, zmS, znS, alphaF, betaF, betaPresent);
                  }
                  m0 += 6;
                }
                if (m0 + 5 <= M) {
                  for (sd::LongType subN = n0; subN < n1; subN += 16) {
                    const sd::LongType subN1 = (subN + 16 < n1) ? (subN + 16) : n1;
                    serialGemmRowMajorYTile_<Y, Z>(aBatch + m0 * K, 5, ySlice, zBatch + m0 * zmS,
                                                   K, subN, subN1, ykS, zmS, znS, alphaF, betaF, betaPresent);
                  }
                  m0 += 5;
                }
                if (m0 + 4 <= M) {
                  for (sd::LongType subN = n0; subN < n1; subN += 16) {
                    const sd::LongType subN1 = (subN + 16 < n1) ? (subN + 16) : n1;
                    serialGemmRowMajorYTile_<Y, Z>(aBatch + m0 * K, 4, ySlice, zBatch + m0 * zmS,
                                                   K, subN, subN1, ykS, zmS, znS, alphaF, betaF, betaPresent);
                  }
                  m0 += 4;
                }
                if (m0 + 3 <= M) {
                  for (sd::LongType subN = n0; subN < n1; subN += 16) {
                    const sd::LongType subN1 = (subN + 16 < n1) ? (subN + 16) : n1;
                    serialGemmRowMajorYTile_<Y, Z>(aBatch + m0 * K, 3, ySlice, zBatch + m0 * zmS,
                                                   K, subN, subN1, ykS, zmS, znS, alphaF, betaF, betaPresent);
                  }
                  m0 += 3;
                }
                if (m0 + 2 <= M) {
                  for (sd::LongType subN = n0; subN < n1; subN += 32) {
                    const sd::LongType subN1 = (subN + 32 < n1) ? (subN + 32) : n1;
                    serialGemmRowMajorYTile_<Y, Z>(aBatch + m0 * K, 2, ySlice, zBatch + m0 * zmS,
                                                   K, subN, subN1, ykS, zmS, znS, alphaF, betaF, betaPresent);
                  }
                  m0 += 2;
                }
                if (m0 < M) {
                  serialGemmRowMajorYTile_<Y, Z>(aBatch + m0 * K, 1, ySlice, zBatch + m0 * zmS,
                                                 K, n0, n1, ykS, zmS, znS, alphaF, betaF, betaPresent);
                }
              }
            } else {
              for (sd::LongType m0 = 0; m0 < M; m0 += 4) {
                const sd::LongType mCnt = (m0 + 4 <= M) ? 4 : (M - m0);
                serialGemmColMajorYTile_<Y, Z>(aBatch + m0 * K, mCnt, ySlice, zBatch + m0 * zmS,
                                               K, n0, n1, ynS, zmS, znS, alphaF, betaF, betaPresent);
              }
            }
          };

          if (totalNTasks <= 1 || totalMacs <= 32768) {
            if (std::fegetround() != FE_TONEAREST)
              THROW_EXCEPTION("MATMUL SERIAL_FMA requires round-to-nearest arithmetic");
            for (sd::LongType t = 0; t < totalNTasks; ++t) runNTask(t);
          } else {
            const sd::LongType numThreads = mmulChooseThreads_(M, totalMacs, totalNTasks);
            struct SpinSerialCtx {
              decltype(&runNTask) fn;
              sd::LongType totalNTasks;
              int numWorkers;
              std::atomic<bool> roundErr;
            };
            const int numWorkers = static_cast<int>(numThreads);
            SpinSerialCtx sctx{&runNTask, totalNTasks, numWorkers, false};
            auto spinFn = [](int workerIdx, void* raw) {
              auto* c = static_cast<SpinSerialCtx*>(raw);
              if (std::fegetround() != FE_TONEAREST) {
                c->roundErr.store(true, std::memory_order_relaxed);
                return;
              }
              const sd::LongType base = c->totalNTasks / c->numWorkers;
              const sd::LongType rem = c->totalNTasks % c->numWorkers;
              const sd::LongType t0 = workerIdx * base + (workerIdx < rem ? workerIdx : rem);
              const sd::LongType t1 = t0 + base + (workerIdx < rem ? 1 : 0);
              for (sd::LongType t = t0; t < t1; ++t) (*c->fn)(t);
            };
            const bool useWideSpin =
                (numWorkers > 1 && numWorkers <= sd::detail::cpuWideSpinPoolMaxThreads());
            if (useWideSpin &&
                (numWorkers <= sd::detail::cpuDecodeSpinPoolMaxThreads()
                     ? sd::detail::tryRunCpuDecodeSpinTasks(numWorkers, spinFn, &sctx)
                     : sd::detail::tryRunCpuWideSpinTasks(numWorkers, spinFn, &sctx))) {
              if (sctx.roundErr.load(std::memory_order_relaxed))
                THROW_EXCEPTION("MATMUL SERIAL_FMA requires round-to-nearest arithmetic");
            } else {
              auto work = PRAGMA_THREADS_FOR {
                if (std::fegetround() != FE_TONEAREST)
                  THROW_EXCEPTION("MATMUL SERIAL_FMA requires round-to-nearest arithmetic");
                for (auto t = start; t < stop; ++t) runNTask(t);
              };
              samediff::Threads::parallel_tad(work, 0, totalNTasks, 1, numThreads);
            }
          }
          return;
        }

        const sd::LongType mTile = yRowMajor ? (M >= 2 ? 2 : 1) : (M >= 4 ? 4 : M);
        const sd::LongType nTile = yRowMajor ? (mTile == 2 ? 32 : 64) : 32;
        const sd::LongType mTiles = (M + mTile - 1) / mTile;
        const sd::LongType nTiles = (N + nTile - 1) / nTile;
        const sd::LongType totalTasks = batchCount * mTiles * nTiles;

        auto runTask = [&](sd::LongType taskIdx, std::vector<float>& localA) {
          const sd::LongType nIdx = taskIdx % nTiles;
          const sd::LongType bm = taskIdx / nTiles;
          const sd::LongType mIdx = bm % mTiles;
          const sd::LongType b = bm / mTiles;
          const sd::LongType m0 = mIdx * mTile;
          const sd::LongType mCnt = std::min(mTile, M - m0);
          const sd::LongType n0 = nIdx * nTile;
          const sd::LongType n1 = std::min(N, n0 + nTile);

          if (static_cast<sd::LongType>(localA.size()) < mCnt * K)
            localA.resize(static_cast<size_t>(mCnt * K));
          const X* xSlice = xb + xboPtr[b];
          for (sd::LongType mi = 0; mi < mCnt; ++mi) {
            serialConvertRowF32_<X>(xSlice + (m0 + mi) * xmS, localA.data() + mi * K, K, xkS);
          }
          const float* aPtr = localA.data();
          const Y* ySlice = yb + yboPtr[b];
          Z* zSlice = zb + zboPtr[b] + m0 * zmS;
          if (yRowMajor) {
            serialGemmRowMajorYTile_<Y, Z>(aPtr, mCnt, ySlice, zSlice, K, n0, n1, ykS, zmS, znS,
                                           alphaF, betaF, betaPresent);
          } else {
            serialGemmColMajorYTile_<Y, Z>(aPtr, mCnt, ySlice, zSlice, K, n0, n1, ynS, zmS, znS,
                                           alphaF, betaF, betaPresent);
          }
        };

        if (totalTasks <= 1 || totalMacs <= 32768) {
          if (std::fegetround() != FE_TONEAREST)
            THROW_EXCEPTION("MATMUL SERIAL_FMA requires round-to-nearest arithmetic");
          std::vector<float> localA;
          for (sd::LongType t = 0; t < totalTasks; ++t) runTask(t, localA);
        } else {
          const sd::LongType numThreads = mmulChooseThreads_(M, totalMacs, totalTasks);
          auto work = PRAGMA_THREADS_FOR {
            if (std::fegetround() != FE_TONEAREST)
              THROW_EXCEPTION("MATMUL SERIAL_FMA requires round-to-nearest arithmetic");
            std::vector<float> localA;
            for (auto t = start; t < stop; ++t) runTask(t, localA);
          };
          samediff::Threads::parallel_tad(work, 0, totalTasks, 1, numThreads);
        }
        return;
      }
    }
  }
#endif

  auto work = PRAGMA_THREADS_FOR {
    if (std::fegetround() != FE_TONEAREST)
      THROW_EXCEPTION("MATMUL SERIAL_FMA requires round-to-nearest arithmetic");
    for (LongType i = start; i < stop; i += increment)
      ops::helpers::matmulSerialElement(i, xb, yb, zb, xs, ys, zs, tx, ty, alpha, beta);
  };
  samediff::Threads::parallel_for(work, 0, z->lengthOf());
}

void MmulHelper::matmulSerial(LaunchContext* context, NDArray* x, NDArray* y, NDArray* z,
                            bool tx, bool ty, double alpha, double beta) {
  if (!ops::helpers::matmulSerialStorageSupported(x->dataType(), y->dataType(), z->dataType()))
    THROW_EXCEPTION("MATMUL SERIAL_FMA: unsupported storage dtype combination");
  if (z->isEmpty()) return;
  if (x->getDataBuffer() == z->getDataBuffer() || y->getDataBuffer() == z->getDataBuffer())
    THROW_EXCEPTION("MATMUL SERIAL_FMA: output must not alias an input");
  if (beta != 0.0) NDArray::preparePrimaryUse({z}, {x, y, z});
  else NDArray::preparePrimaryUse({z}, {x, y});
  BUILD_TRIPLE_SELECTOR(x->dataType(), y->dataType(), z->dataType(), serialGemm,
                        (x, y, z, tx, ty, alpha, beta),
                        SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  NDArray::registerPrimaryUse({z}, {x, y});
}

// CPU stubs for cast cache methods (only used on CUDA)
void MmulHelper::clearCastCache() {}
void MmulHelper::resetCastCacheIndices() {}
void* MmulHelper::enterCastCacheScope(const void*, LongType) { return nullptr; }
void MmulHelper::restoreCastCacheScope(void*) {}
void MmulHelper::releaseCastCacheScopes(const void*) {}


#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
// L2-cache-blocked N-outer / M-inner F16/BF16 GEMM for usualGemm & batchedGemm (M >= 2).
// Reads each [K, 32]/[K, 16] weight strip from DRAM ONCE (single F16C/BF16 decode & col-major
// 8x8 transpose) instead of M times, then drives the 0-ULP bit-exact 6x16/5x16/4x16/3x16/2x16/1x16
// ascending-K AVX2+FMA microkernels across all M rows.
template <typename T>
static void usualGemmPackedF16Bf16_(
    const T* A, const T* B, T* C,
    sd::LongType batchSize, sd::LongType M, sd::LongType N, sd::LongType K,
    bool bRowMajor, bool cRowMajor,
    float alphaF, float betaF, bool betaPresent) {
  const sd::LongType totalA = batchSize * M * K;
  alignas(32) float stackAF32[8192];
  std::vector<float> heapAF32;
  float* aAllMut = stackAF32;
  if (totalA > 8192) {
    heapAF32.resize(static_cast<size_t>(totalA));
    aAllMut = heapAF32.data();
  }
  const sd::LongType totalRows = batchSize * M;
  const sd::LongType physCores = std::max<sd::LongType>(1, static_cast<sd::LongType>(mmulDetectCpuTopology_().physicalCores));
  const sd::LongType envMax = std::max<sd::LongType>(1, static_cast<sd::LongType>(sd::Environment::getInstance().maxMasterThreads()));
  const sd::LongType physThreads = std::min<sd::LongType>(physCores, envMax);
  const bool usePackedAPanels = (M >= 4) && ((N & 15) == 0);
  if (usePackedAPanels) {
    if (batchSize >= 2 && totalA >= 65536 && physThreads > 1) {
      const int nW = static_cast<int>(std::min<sd::LongType>(physThreads, batchSize));
      struct PackABatchCtx {
        const T* A;
        float* aAllMut;
        sd::LongType batchSize;
        sd::LongType M;
        sd::LongType K;
        int workers;
      } pctx{A, aAllMut, batchSize, M, K, nW};
      auto packFn = +[](int tid, void* raw) {
        const auto* c = static_cast<const PackABatchCtx*>(raw);
        const sd::LongType b0 = (static_cast<sd::LongType>(tid) * c->batchSize) / c->workers;
        const sd::LongType b1 = (static_cast<sd::LongType>(tid + 1) * c->batchSize) / c->workers;
        for (sd::LongType b = b0; b < b1; ++b) {
          serialPackAPanelRange_<T>(c->A + b * c->M * c->K, c->aAllMut + b * c->M * c->K, c->M, c->K, c->K, 1);
        }
      };
      const bool ranPack = (nW <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                               ? sd::detail::tryRunCpuDecodeSpinTasks(nW, packFn, &pctx)
                               : (nW <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                                  sd::detail::tryRunCpuWideSpinTasks(nW, packFn, &pctx));
      if (!ranPack) {
        auto convFn = PRAGMA_THREADS_FOR {
          for (auto b = start; b < stop; ++b) {
            serialPackAPanelRange_<T>(A + b * M * K, aAllMut + b * M * K, M, K, K, 1);
          }
        };
        samediff::Threads::parallel_tad(convFn, 0, batchSize, 1, nW);
      }
    } else {
      for (sd::LongType b = 0; b < batchSize; ++b) {
        serialPackAPanelRange_<T>(A + b * M * K, aAllMut + b * M * K, M, K, K, 1);
      }
    }
  } else if (totalA >= 65536 && totalRows >= 4 && physThreads > 1) {
    const int nW = static_cast<int>(std::min<sd::LongType>(physThreads, totalRows));
    struct ConvACtx {
      const T* A;
      float* aAllMut;
      sd::LongType totalRows;
      sd::LongType K;
      int workers;
    } cctx{A, aAllMut, totalRows, K, nW};
    auto convSpinFn = +[](int tid, void* raw) {
      const auto* c = static_cast<const ConvACtx*>(raw);
      const sd::LongType r0 = (static_cast<sd::LongType>(tid) * c->totalRows) / c->workers;
      const sd::LongType r1 = (static_cast<sd::LongType>(tid + 1) * c->totalRows) / c->workers;
      for (sd::LongType r = r0; r < r1; ++r) {
        serialConvertRowF32_<T>(c->A + r * c->K, c->aAllMut + r * c->K, c->K, 1);
      }
    };
    const bool ranConv = (nW <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                             ? sd::detail::tryRunCpuDecodeSpinTasks(nW, convSpinFn, &cctx)
                             : (nW <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                                sd::detail::tryRunCpuWideSpinTasks(nW, convSpinFn, &cctx));
    if (!ranConv) {
      auto convFn = PRAGMA_THREADS_FOR {
        for (auto r = start; r < stop; ++r) {
          serialConvertRowF32_<T>(A + r * K, aAllMut + r * K, K, 1);
        }
      };
      samediff::Threads::parallel_tad(convFn, 0, totalRows, 1, nW);
    }
  } else {
    for (sd::LongType r = 0; r < totalRows; ++r) {
      serialConvertRowF32_<T>(A + r * K, aAllMut + r * K, K, 1);
    }
  }
  const float* aAllPtr = aAllMut;

  const sd::LongType strideB = K * N;
  const sd::LongType strideC = M * N;
  const sd::LongType zmS = cRowMajor ? N : 1;
  const sd::LongType znS = cRowMajor ? 1 : M;
  const sd::LongType nTile = (M >= 4) ? (K <= 2048 ? 32 : 16) : 32;
  const sd::LongType nTiles = (N + nTile - 1) / nTile;
  const sd::LongType bnTiles = batchSize * nTiles;

  sd::LongType mParts = 1;
  sd::LongType mChunk = M;
  if (bnTiles < physThreads && M >= 12) {
    const sd::LongType wantParts = (physThreads + bnTiles - 1) / bnTiles;
    const sd::LongType maxParts = (M + 5) / 6;
    mParts = std::min<sd::LongType>(wantParts, maxParts);
    mChunk = ((M + mParts - 1) / mParts + 5) / 6 * 6;
    mParts = (M + mChunk - 1) / mChunk;
  }
  const sd::LongType totalTasks = bnTiles * mParts;
  const sd::LongType totalMacs = batchSize * M * N * K;

  auto runTask = [&](sd::LongType taskIdx) {
    const sd::LongType mp = taskIdx % mParts;
    const sd::LongType bnIdx = taskIdx / mParts;
    const sd::LongType nIdx = bnIdx % nTiles;
    const sd::LongType b = bnIdx / nTiles;
    const sd::LongType n0 = nIdx * nTile;
    const sd::LongType n1 = std::min(N, n0 + nTile);
    const sd::LongType mStart = mp * mChunk;
    const sd::LongType mEnd = std::min(M, mStart + mChunk);
    const sd::LongType mSlice = mEnd - mStart;
    const float* aSlice = aAllPtr + (b * M + mStart) * K;
    const T* bSlice = B + b * strideB;
    T* cSlice = C + b * strideC + mStart * zmS;

    if (bRowMajor) {
      if (mSlice >= 4 || usePackedAPanels) {
        thread_local std::vector<float> tlUsualRowYPack;
        const sd::LongType width = n1 - n0;
        if (width == 32) {
          const size_t need = static_cast<size_t>(K) * 32u;
          if (tlUsualRowYPack.size() < need) tlUsualRowYPack.resize(need);
          float* packA = tlUsualRowYPack.data();
          float* packB = packA + static_cast<size_t>(K) * 16u;
          serialPackRowMajorY32To2x16_<T>(bSlice, K, n0, N, packA, packB);
          if (usePackedAPanels) {
            serialGemmPackedAB16_<T>(aSlice, mSlice, packA, cSlice, K, n0, zmS, znS, alphaF, betaF, betaPresent);
            serialGemmPackedAB16_<T>(aSlice, mSlice, packB, cSlice, K, n0 + 16, zmS, znS, alphaF, betaF, betaPresent);
          } else {
            serialGemmPackedY16_<T>(aSlice, mSlice, packA, cSlice, K, n0, zmS, znS, alphaF, betaF, betaPresent);
            serialGemmPackedY16_<T>(aSlice, mSlice, packB, cSlice, K, n0 + 16, zmS, znS, alphaF, betaF, betaPresent);
          }
          return;
        }
        sd::LongType subN = n0;
        if (subN + 16 <= n1) {
          const size_t need = static_cast<size_t>(K) * 16u;
          if (tlUsualRowYPack.size() < need) tlUsualRowYPack.resize(need);
          float* packA = tlUsualRowYPack.data();
          for (; subN + 16 <= n1; subN += 16) {
            serialPackRowMajorY16_<T>(bSlice, K, subN, N, packA);
            if (usePackedAPanels) {
              serialGemmPackedAB16_<T>(aSlice, mSlice, packA, cSlice, K, subN, zmS, znS, alphaF, betaF, betaPresent);
            } else {
              serialGemmPackedY16_<T>(aSlice, mSlice, packA, cSlice, K, subN, zmS, znS, alphaF, betaF, betaPresent);
            }
          }
        }
        if (subN < n1) {
          serialGemmRowMajorYTile_<T, T>(aSlice, mSlice, bSlice, cSlice, K, subN, n1, N, zmS, znS,
                                         alphaF, betaF, betaPresent);
        }
        return;
      }
      for (sd::LongType subN = n0; subN < n1; subN += 16) {
        const sd::LongType subN1 = (subN + 16 < n1) ? (subN + 16) : n1;
        serialGemmRowMajorYTile_<T, T>(aSlice, mSlice, bSlice, cSlice, K, subN, subN1, N, zmS, znS,
                                       alphaF, betaF, betaPresent);
      }
      return;
    }

    // bColMajor (B is [N, K] contiguous in K)
    if (mSlice >= 4 || usePackedAPanels) {
      thread_local std::vector<float> tlUsualColYPack;
      sd::LongType subN = n0;
      if (subN + 16 <= n1) {
        const size_t need = static_cast<size_t>(K) * 16u;
        if (tlUsualColYPack.size() < need) tlUsualColYPack.resize(need);
        float* packA = tlUsualColYPack.data();
        for (; subN + 16 <= n1; subN += 16) {
          serialPackColMajorY16_<T>(bSlice, K, subN, K, packA);
          if (usePackedAPanels) {
            serialGemmPackedAB16_<T>(aSlice, mSlice, packA, cSlice, K, subN, zmS, znS, alphaF, betaF, betaPresent);
          } else {
            serialGemmPackedY16_<T>(aSlice, mSlice, packA, cSlice, K, subN, zmS, znS, alphaF, betaF, betaPresent);
          }
        }
      }
      if (subN < n1) {
        for (sd::LongType m0 = 0; m0 < mSlice; m0 += 4) {
          const sd::LongType mCnt = (m0 + 4 <= mSlice) ? 4 : (mSlice - m0);
          serialGemmColMajorYTile_<T, T>(aSlice + m0 * K, mCnt, bSlice, cSlice + m0 * zmS,
                                         K, subN, n1, K, zmS, znS, alphaF, betaF, betaPresent);
        }
      }
      return;
    }
    serialGemmColMajorYTile_<T, T>(aSlice, mSlice, bSlice, cSlice, K, n0, n1, K, zmS, znS,
                                   alphaF, betaF, betaPresent);
  };

  if (totalTasks <= 1 || totalMacs <= 32768 || physThreads <= 1) {
    for (sd::LongType t = 0; t < totalTasks; ++t) runTask(t);
  } else {
    const sd::LongType numThreads = mmulChooseThreads_(totalTasks, totalMacs, M);
    const int nW = static_cast<int>(numThreads);
    bool ranSpin = false;
    if (nW >= 2) {
      struct UsualGemmSpinCtx {
        decltype(&runTask) fn;
        sd::LongType totalTasks;
        std::atomic<sd::LongType> nextTask{0};
      } sctx{&runTask, totalTasks};
      auto spinFn = +[](int /*tid*/, void* raw) {
        auto* c = static_cast<UsualGemmSpinCtx*>(raw);
        for (;;) {
          const sd::LongType t = c->nextTask.fetch_add(1, std::memory_order_relaxed);
          if (t >= c->totalTasks) break;
          (*c->fn)(t);
        }
      };
      ranSpin = (nW <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                    ? sd::detail::tryRunCpuDecodeSpinTasks(nW, spinFn, &sctx)
                    : (nW <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                       sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &sctx));
    }
    if (!ranSpin) {
      auto func = PRAGMA_THREADS_FOR {
        for (auto t = start; t < stop; ++t) runTask(t);
      };
      samediff::Threads::parallel_tad(func, 0, totalTasks, 1, numThreads);
    }
  }
}
#endif

template <typename Fn>
static void mmulCpuRunSpinOrParallel_(sd::LongType numItems, sd::LongType workOps, bool allowWide, Fn&& fn) {
  if (numItems <= 1 || workOps <= 16384) {
    if (numItems > 0) fn(0, numItems);
    return;
  }
  const sd::LongType envMax = std::max<sd::LongType>(1, static_cast<sd::LongType>(sd::Environment::getInstance().maxMasterThreads()));
  const sd::LongType physMax = std::min<sd::LongType>(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    sd::LongType numItems;
    int numTasks;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const sd::LongType base = c->numItems / c->numTasks;
    const sd::LongType rem = c->numItems % c->numTasks;
    const sd::LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const sd::LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (!allowWide || workOps <= 262144) {
    const int numTasks = static_cast<int>(std::min<sd::LongType>({numItems, physMax, 8}));
    if (numTasks > 1) {
      SpinCtx ctx{&fn, numItems, numTasks};
      if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  } else {
    const int numTasks = static_cast<int>(std::min<sd::LongType>(numItems, physMax));
    if (numTasks > 1) {
      SpinCtx ctx{&fn, numItems, numTasks};
      if (sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_tad(work, 0, numItems, 1, std::min<sd::LongType>(numItems, physMax));
}

//////////////////////////////////////////////////////////////////////////////
// MXK x KxN = MxN              -> actual sequence of axes doesn't matter
template <typename T1, typename T2, typename T3>
static void usualGemm(NDArray* vA, NDArray* vB, NDArray* vC, const int aMaxis, const int aKaxis,
                      const int bKaxis, const int bNaxis, const int cMaxis, const int cNaxis, const double alpha,
                      const double beta) {
  // Validate type sizes match template types to prevent buffer overrun from type-punned pointer arithmetic.
  // usualGemm reinterprets buffer memory as T1/T2/T3 pointers; if the actual element size differs,
  // pointer arithmetic advances by sizeof(T) bytes but elements are sizeof(actual) bytes apart,
  // producing out-of-bounds accesses (SEGV_ACCERR on guard page).
  if (sizeof(T1) != DataTypeUtils::sizeOf(vA->dataType()))
    THROW_EXCEPTION("usualGemm: type size mismatch for A — pointer arithmetic would overrun buffer");
  if (sizeof(T2) != DataTypeUtils::sizeOf(vB->dataType()))
    THROW_EXCEPTION("usualGemm: type size mismatch for B — pointer arithmetic would overrun buffer");
  if (sizeof(T3) != DataTypeUtils::sizeOf(vC->dataType()))
    THROW_EXCEPTION("usualGemm: type size mismatch for C — pointer arithmetic would overrun buffer");

  T1* A = vA->bufferAsT<T1>();
  T2* B = vB->bufferAsT<T2>();
  T3* C = vC->bufferAsT<T3>();
  if (A == nullptr) {
    THROW_EXCEPTION("usualGemm: A is nullptr");
  }
  if (B == nullptr) {
    THROW_EXCEPTION("usualGemm: B is nullptr");
  }
  if (C == nullptr) {
    THROW_EXCEPTION("usualGemm: C is nullptr");
  }

  // AggregateType<T3> widens low-precision storage only; integer and double contracts stay unchanged. The sums
  // run in its wrapping twin (WrappingArithmeticOf): an integer product wraps modulo the accumulator's
  // width, never overflows a signed type.
  using AggT = typename simdOps::AggregateType<T3>::type;
  using AccT = WrappingArithmeticOf<AggT>;
  const AccT alphaZ = wrappingScalar<AggT>(alpha);
  const AccT betaZ = wrappingScalar<AggT>(beta);

  const bool betaPresent = beta;

  const sd::LongType* aShapeInfo = vA->shapeInfo();
  const sd::LongType* bShapeInfo = vB->shapeInfo();
  const sd::LongType* cShapeInfo = vC->shapeInfo();

  const int aRank = vA->rankOf();
  const int bRank = vB->rankOf();
  const int cRank = vC->rankOf();
  const int M = vC->sizeAt(cMaxis);
  const int N = vC->sizeAt(cNaxis);
  const int K = vA->sizeAt(aKaxis);

  sd::LongType *aStride = shape::stride(aShapeInfo);
  sd::LongType *bStride = shape::stride(bShapeInfo);
  sd::LongType *cStride = shape::stride(cShapeInfo);

  // Check array layouts for fast paths
  // Row-major: stride[last]=1, stride[first]=num_cols (size-1 axes have arbitrary stride)
  // Column-major: stride[first]=1, stride[last]=num_rows
  const bool aRowMajor = (K <= 1 || aStride[aKaxis] == 1) && (M <= 1 || aStride[aMaxis] == K);
  const bool bRowMajor = (N <= 1 || bStride[bNaxis] == 1) && (K <= 1 || bStride[bKaxis] == N);
  const bool bColMajor = (K <= 1 || bStride[bKaxis] == 1) && (N <= 1 || bStride[bNaxis] == K);
  const bool cRowMajor = (N <= 1 || cStride[cNaxis] == 1) && (M <= 1 || cStride[cMaxis] == N);
  const bool cColMajor = (M <= 1 || cStride[cMaxis] == 1) && (N <= 1 || cStride[cNaxis] == M);

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
  if constexpr ((std::is_same<T1, float16>::value && std::is_same<T2, float16>::value &&
                 std::is_same<T3, float16>::value) ||
                (std::is_same<T1, bfloat16>::value && std::is_same<T2, bfloat16>::value &&
                 std::is_same<T3, bfloat16>::value)) {
    constexpr bool isF16 = std::is_same<T1, float16>::value;
    static const bool hasAvx2F16c = __builtin_cpu_supports("avx2") && cpuSupportsF16c();
    static const bool hasAvx2 = __builtin_cpu_supports("avx2");
    static const bool hasAvx2Fma = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    const bool isaOk = isF16 ? hasAvx2F16c : hasAvx2;
    const bool fmaIsaOk = isF16 ? (hasAvx2Fma && hasAvx2F16c) : hasAvx2Fma;
    if (isaOk && aRowMajor && (cRowMajor || cColMajor) && (bRowMajor || bColMajor) &&
        M > 0 && N > 0 && K >= 0) {
      const float alphaF = static_cast<float>(alpha);
      const float betaF = static_cast<float>(beta);
      const sd::LongType mL = static_cast<sd::LongType>(M);
      const sd::LongType nL = static_cast<sd::LongType>(N);
      const sd::LongType kL = static_cast<sd::LongType>(K);
      if (mL >= 2 && kL > 0 && kL <= 8192 && fmaIsaOk &&
          vA->getDataBuffer() != vC->getDataBuffer() && vB->getDataBuffer() != vC->getDataBuffer()) {
        usualGemmPackedF16Bf16_<T1>(A, B, C, 1, mL, nL, kL, bRowMajor, cRowMajor,
                                    alphaF, betaF, betaPresent);
        return;
      }
      const auto* aU16 = reinterpret_cast<const uint16_t*>(A);
      const auto* bU16 = reinterpret_cast<const uint16_t*>(B);
      auto* cU16 = reinterpret_cast<uint16_t*>(C);
      auto runRowMajorTile = [&](sd::LongType m, sd::LongType n0, sd::LongType n1) {
        if constexpr (isF16) {
          usualGemmF16RowMajorTile_(aU16 + m * kL, bU16, cU16, m, mL, kL, nL, n0, n1, cRowMajor,
                                    alphaF, betaF, betaPresent);
        } else {
          usualGemmBf16RowMajorTile_(aU16 + m * kL, bU16, cU16, m, mL, kL, nL, n0, n1, cRowMajor,
                                     alphaF, betaF, betaPresent);
        }
      };
      if (bRowMajor) {
        const sd::LongType nTiles = (nL + MMUL_F16_TILE_N - 1) / MMUL_F16_TILE_N;
        const sd::LongType totalTasks = mL * nTiles;
        const sd::LongType totalMacs = mL * nL * kL;
        if (totalTasks <= 1 || totalMacs <= 32768) {
          for (sd::LongType t = 0; t < totalTasks; ++t) {
            const sd::LongType m = t / nTiles;
            const sd::LongType n0 = (t % nTiles) * MMUL_F16_TILE_N;
            const sd::LongType n1 = std::min(nL, n0 + static_cast<sd::LongType>(MMUL_F16_TILE_N));
            runRowMajorTile(m, n0, n1);
          }
        } else {
          auto func = PRAGMA_THREADS_FOR {
            for (auto t = start; t < stop; ++t) {
              const sd::LongType m = t / nTiles;
              const sd::LongType n0 = (t % nTiles) * MMUL_F16_TILE_N;
              const sd::LongType n1 = std::min(nL, n0 + static_cast<sd::LongType>(MMUL_F16_TILE_N));
              runRowMajorTile(m, n0, n1);
            }
          };
          const sd::LongType envMax = std::max<sd::LongType>(1, sd::Environment::getInstance().maxMasterThreads());
          const sd::LongType numThreads = std::min<sd::LongType>(std::min<sd::LongType>(16, envMax), totalTasks);
          samediff::Threads::parallel_tad(func, 0, totalTasks, 1, numThreads);
        }
        return;
      }
      if (bColMajor) {
        constexpr sd::LongType kColBlock = 32;
        const sd::LongType nBlocks = (nL + kColBlock - 1) / kColBlock;
        const sd::LongType totalTasks = mL * nBlocks;
        const sd::LongType totalMacs = mL * nL * kL;
        alignas(32) float stackAF32[4096];
        std::vector<float> heapAF32;
        float* aF32Ptr = stackAF32;
        if (mL * kL > 4096) {
          heapAF32.resize(static_cast<size_t>(mL * kL));
          aF32Ptr = heapAF32.data();
        }
        for (sd::LongType m = 0; m < mL; ++m) {
          if constexpr (isF16) {
            usualGemmF16ConvertRow_(aU16 + m * kL, aF32Ptr + m * kL, kL);
          } else {
            usualGemmBf16ConvertRow_(aU16 + m * kL, aF32Ptr + m * kL, kL);
          }
        }
        auto runColMajorBlock = [&](sd::LongType m, sd::LongType n0, sd::LongType n1) {
          if constexpr (isF16) {
            usualGemmF16ColMajorBBlock_(aF32Ptr + m * kL, bU16, cU16, m, mL, kL, nL, n0, n1, cRowMajor,
                                        alphaF, betaF, betaPresent);
          } else {
            usualGemmBf16ColMajorBBlock_(aF32Ptr + m * kL, bU16, cU16, m, mL, kL, nL, n0, n1, cRowMajor,
                                         alphaF, betaF, betaPresent);
          }
        };
        if (totalTasks <= 1 || totalMacs <= 32768) {
          for (sd::LongType t = 0; t < totalTasks; ++t) {
            const sd::LongType m = t / nBlocks;
            const sd::LongType n0 = (t % nBlocks) * kColBlock;
            const sd::LongType n1 = std::min(nL, n0 + kColBlock);
            runColMajorBlock(m, n0, n1);
          }
        } else {
          mmulCpuRunSpinOrParallel_(totalTasks, totalMacs, mL >= 12, [&](sd::LongType start, sd::LongType stop) {
            for (sd::LongType t = start; t < stop; ++t) {
              const sd::LongType m = t / nBlocks;
              const sd::LongType n0 = (t % nBlocks) * kColBlock;
              const sd::LongType n1 = std::min(nL, n0 + kColBlock);
              runColMajorBlock(m, n0, n1);
            }
          });
        }
        return;
      }
    }
    if (DSP_DIAG_ENABLED(TIMING)) {
      static std::atomic<int> missLog{0};
      if (missLog.fetch_add(1, std::memory_order_relaxed) < 5) {
        DSP_DIAG(TIMING, "usualGemm_f16_miss M=%d N=%d K=%d aStr=(%lld,%lld) bStr=(%lld,%lld) cStr=(%lld,%lld) aRM=%d bRM=%d bCM=%d cRM=%d cCM=%d",
                 M, N, K, (long long)aStride[aMaxis], (long long)aStride[aKaxis],
                 (long long)bStride[bKaxis], (long long)bStride[bNaxis],
                 (long long)cStride[cMaxis], (long long)cStride[cNaxis],
                 aRowMajor ? 1 : 0, bRowMajor ? 1 : 0, bColMajor ? 1 : 0, cRowMajor ? 1 : 0, cColMajor ? 1 : 0);
      }
    }
  }
#endif

  const sd::LongType usualMacs = static_cast<sd::LongType>(M) * static_cast<sd::LongType>(N) * static_cast<sd::LongType>(K);
  if (aRowMajor && bRowMajor && cRowMajor) {
    // Fast path: all row-major - cache-friendly loop order
    mmulCpuRunSpinOrParallel_(static_cast<sd::LongType>(M), usualMacs, M >= 12, [&](sd::LongType start, sd::LongType stop) {
      std::vector<AccT> accum(N);
      for (sd::LongType m = start; m < stop; ++m) {
        T1* aRow = A + m * K;
        T3* cRow = C + m * N;
        std::fill(accum.begin(), accum.end(), static_cast<AccT>(0));

        // Cache-friendly loop order: k outer, n inner
        for (int k = 0; k < K; ++k) {
          const AccT aVal = static_cast<AccT>(aRow[k]);
          const T2* bRow = B + k * N;
          PRAGMA_OMP_SIMD
          for (int n = 0; n < N; ++n) {
            accum[n] += aVal * static_cast<AccT>(bRow[n]);
          }
        }
        for (sd::LongType n = 0; n < N; ++n)
          cRow[n] = static_cast<T3>(alphaZ * accum[n] +
              (betaPresent ? betaZ * static_cast<AccT>(cRow[n]) : static_cast<AccT>(0)));
      }
    });
  } else if (aRowMajor && bRowMajor && cColMajor) {
    // Fast path: A,B row-major, C column-major (common from tensorDot)
    // C column-major means C[m,n] is at offset m + n*M
    mmulCpuRunSpinOrParallel_(static_cast<sd::LongType>(M), usualMacs, M >= 12, [&](sd::LongType start, sd::LongType stop) {
      std::vector<AccT> accum(N);
      for (sd::LongType m = start; m < stop; ++m) {
        T1* aRow = A + m * K;
        std::fill(accum.begin(), accum.end(), static_cast<AccT>(0));

        // k outer for A cache locality, n inner for B cache locality
        for (int k = 0; k < K; ++k) {
          const AccT aVal = static_cast<AccT>(aRow[k]);
          const T2* bRow = B + k * N;
          PRAGMA_OMP_SIMD
          for (int n = 0; n < N; ++n) {
            accum[n] += aVal * static_cast<AccT>(bRow[n]);
          }
        }
        for (int n = 0; n < N; ++n)
          C[m + n * M] = static_cast<T3>(alphaZ * accum[n] +
              (betaPresent ? betaZ * static_cast<AccT>(C[m + n * M]) : static_cast<AccT>(0)));
      }
    });
  } else {
    // General strided path - original implementation
    const sd::LongType cLen = vC->lengthOf();

    mmulCpuRunSpinOrParallel_(cLen, cLen * static_cast<sd::LongType>(K), M >= 12, [&](sd::LongType start, sd::LongType stop) {
      std::vector<sd::LongType> aCoords(aRank), bCoords(bRank), cCoords(cRank);

      for (sd::LongType i = start; i < stop; i++) {
        // evaluate C coordinates
        INDEX2COORDS(i, cRank, shape::shapeOf(cShapeInfo), cCoords.data());

        // evaluate A coordinates
        aCoords[aMaxis] = cCoords[cMaxis];
        aCoords[aKaxis] = 0;

        // evaluate B coordinates
        bCoords[bKaxis] = 0;
        bCoords[bNaxis] = cCoords[cNaxis];

        sd::LongType aOffset, bOffset, cOffset;
        COORDS2INDEX(aRank, aStride, aCoords.data(), aOffset);
        COORDS2INDEX(bRank, bStride, bCoords.data(), bOffset);

        // Zero-initialized accumulator (matches BLAS/CUTLASS/cuBLAS and the fast paths above):
        // seeding with the first product instead made an all-negative-zero K produce -0 here
        // while the fast paths above produced +0 for the same inputs, and made K == 0 read
        // A/B out of bounds. The read/accumulate order for k >= 0 is unchanged.
        AccT val = static_cast<AccT>(0);
        for (int j = 0; j < K; j++) {
          val += static_cast<AccT>(A[aOffset]) * static_cast<AccT>(B[bOffset]);
          aOffset += aStride[aKaxis];
          bOffset += bStride[bKaxis];
        }

        COORDS2INDEX(cRank, cStride, cCoords.data(), cOffset);
        if (betaPresent) {
          C[cOffset] = alphaZ * val + betaZ * static_cast<AccT>(C[cOffset]);
        } else {
          C[cOffset] = alphaZ * val;
        }
      }
    });
  }
}

//////////////////////////////////////////////////////////////////////////////
// MXN x N = M  -> actual sequence of {M,N} axes doesn't matter
template <typename T1, typename T2, typename T3>
static void usualGemv( NDArray* vA, NDArray* vX, NDArray* vY, const int incx, const int incy,
                       const int aMaxis, const double alpha, const double beta) {
  T1* A = vA->bufferAsT<T1>();
  T2* X = vX->bufferAsT<T2>();
  T3* Y = vY->bufferAsT<T3>();

  // Widen low-precision storage only; integer and double contracts stay unchanged.
  // The sums run in AggregateType<T3>'s wrapping twin (WrappingArithmeticOf), as in usualGemm.
  using AggT = typename simdOps::AggregateType<T3>::type;
  using AccT = WrappingArithmeticOf<AggT>;
  const AccT alphaZ = wrappingScalar<AggT>(alpha);
  const AccT betaZ = wrappingScalar<AggT>(beta);

  const bool betaPersent = beta;

  const sd::LongType* aShapeInfo = vA->shapeInfo();
  const sd::LongType* xShapeInfo = vX->shapeInfo();
  const sd::LongType* yShapeInfo = vY->shapeInfo();

  const int N = vX->lengthOf();
  const int M = vY->lengthOf();

  const auto aMstride = vA->strideAt(aMaxis);
  const auto aNstride = vA->strideAt(aMaxis == 0 ? 1 : 0);

  mmulCpuRunSpinOrParallel_(static_cast<sd::LongType>(M), static_cast<sd::LongType>(M) * static_cast<sd::LongType>(N), false,
                            [&](sd::LongType start, sd::LongType stop) {
    for (sd::LongType i = start; i < stop; ++i) {
      // evaluate offsets
      auto aOffset = i * aMstride;
      auto xOffset = 0;

      // Zero-initialized accumulator: see usualGemm's general strided path above for why
      // first-product seeding is wrong (sign-of-zero divergence plus an N == 0 OOB read).
      AccT val = static_cast<AccT>(0);
      for (int j = 0; j < N; ++j) {
        val = val + static_cast<AccT>(A[aOffset]) * static_cast<AccT>(X[xOffset]);
        aOffset += aNstride;
        xOffset += incx;
      }

      auto yOffset = i * incy;

      if (betaPersent)
        Y[yOffset] = alphaZ * val + betaZ * static_cast<AccT>(Y[yOffset]);
      else
        Y[yOffset] = alphaZ * val;
    }
  });
}

//////////////////////////////////////////////////////////////////////////////
// (X*Y) = Z[0]
template <typename T1, typename T2, typename T3>
static void usualDot(const sd::LongType length, const double alpha, const void* vX, const sd::LongType incx,
                     const void* vY, const sd::LongType incy, const double beta, void* vZ) {
  T1* X = reinterpret_cast<T1*>(const_cast<void*>(vX));
  T2* Y = reinterpret_cast<T2*>(const_cast<void*>(vY));
  T3* Z = reinterpret_cast<T3*>(vZ);

  // Widen low-precision storage only; one storage type throughout keeps its contract. The sums and the
  // per-thread partials run in the accumulator's wrapping twin (WrappingArithmeticOf), as in usualGemm.
  using AggT = ops::helpers::ProductAccumulator<T1, T2, T3>;
  using AccT = WrappingArithmeticOf<AggT>;
  const AccT alphaZ = wrappingScalar<AggT>(alpha);
  const AccT betaZ = wrappingScalar<AggT>(beta);

  const bool betaPersent = beta;

  // Each thread sums its own range into its own slot, and the slots are added after the
  // threads finish; one accumulator shared by the threads would race.
  const sd::LongType numThreads =
      std::max<sd::LongType>(1, sd::Environment::getInstance().maxMasterThreads());
  std::vector<AccT> partials(numThreads, static_cast<AccT>(0));

  auto func = PRAGMA_THREADS_FOR {
    AccT partial = static_cast<AccT>(0);
    for (sd::LongType i = start; i < stop; ++i) {
      partial += static_cast<AccT>(X[i * incx]) * static_cast<AccT>(Y[i * incy]);
    }
    partials[thread_id] += partial;
  };

  samediff::Threads::parallel_for(func, 0, length, 1, numThreads);

  AccT sum = static_cast<AccT>(0);
  for (const auto partial : partials) sum += partial;

  if (betaPersent)
    *Z = static_cast<T3>(alphaZ * sum + betaZ * static_cast<AccT>(*Z));
  else
    *Z = static_cast<T3>(alphaZ * sum);
}

//////////////////////////////////////////////////////////////////////////////
// Mixed GEMV (ops::helpers::MixedGemvLayout): W, x and y are read in place in their storage
// types and summed in the accumulator type, so no operand is copied.
#if defined(__aarch64__) || defined(_M_ARM64)
// ARM64 NEON 4-row unrolled GEMV kernels for float / float16 / bfloat16 weights
// (notably tied BFLOAT16 lm_head projections such as Qwen3.5 [1, 1024] x [1024, 248320]).
// Kind: 0 = float, 1 = float16, 2 = bfloat16.
template <int Kind>
static SD_INLINE float32x4_t mmulLoad4F32Neon_(const void* ptr) {
  if constexpr (Kind == 0) {
    return vld1q_f32(static_cast<const float*>(ptr));
  } else if constexpr (Kind == 1) {
    const uint16x4_t raw = vld1_u16(static_cast<const uint16_t*>(ptr));
    return vcvt_f32_f16(vreinterpret_f16_u16(raw));
  } else {
    const uint16x4_t raw = vld1_u16(static_cast<const uint16_t*>(ptr));
    return vreinterpretq_f32_u32(vshll_n_u16(raw, 16));
  }
}

template <int Kind>
static SD_INLINE float mmulLoadScalarF32Neon_(const void* ptr, sd::LongType idx) {
  if constexpr (Kind == 0) {
    return static_cast<const float*>(ptr)[idx];
  } else if constexpr (Kind == 1) {
    return static_cast<float>(static_cast<const float16*>(ptr)[idx]);
  } else {
    const uint32_t bits = static_cast<uint32_t>(static_cast<const uint16_t*>(ptr)[idx]) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
  }
}

template <int Kind>
static void mixedGemvDepthMajorNeon_(
    const void* weights, const float* xVals, float* outSums,
    sd::LongType rowStart, sd::LongType rowStop, sd::LongType depth, sd::LongType rowStride) {
  constexpr sd::LongType kElemBytes = (Kind == 0) ? 4 : 2;
  const auto* wBytes = static_cast<const uint8_t*>(weights);
  const sd::LongType rowBytes = rowStride * kElemBytes;
  sd::LongType row = rowStart;
  for (; row + 4 <= rowStop; row += 4) {
    const uint8_t* w0 = wBytes + (row + 0) * rowBytes;
    const uint8_t* w1 = wBytes + (row + 1) * rowBytes;
    const uint8_t* w2 = wBytes + (row + 2) * rowBytes;
    const uint8_t* w3 = wBytes + (row + 3) * rowBytes;
    float32x4_t s0a = vdupq_n_f32(0.0f), s0b = vdupq_n_f32(0.0f);
    float32x4_t s1a = vdupq_n_f32(0.0f), s1b = vdupq_n_f32(0.0f);
    float32x4_t s2a = vdupq_n_f32(0.0f), s2b = vdupq_n_f32(0.0f);
    float32x4_t s3a = vdupq_n_f32(0.0f), s3b = vdupq_n_f32(0.0f);
    sd::LongType k = 0;
    for (; k + 8 <= depth; k += 8) {
      const sd::LongType off0 = k * kElemBytes;
      const sd::LongType off1 = (k + 4) * kElemBytes;
      if ((k & 31) == 0 && k + 64 < depth) {
        const sd::LongType pfOff = (k + 64) * kElemBytes;
        __builtin_prefetch(w0 + pfOff, 0, 0);
        __builtin_prefetch(w1 + pfOff, 0, 0);
        __builtin_prefetch(w2 + pfOff, 0, 0);
        __builtin_prefetch(w3 + pfOff, 0, 0);
      }
      const float32x4_t vx0 = vld1q_f32(xVals + k);
      const float32x4_t vx1 = vld1q_f32(xVals + k + 4);
      s0a = vfmaq_f32(s0a, mmulLoad4F32Neon_<Kind>(w0 + off0), vx0);
      s0b = vfmaq_f32(s0b, mmulLoad4F32Neon_<Kind>(w0 + off1), vx1);
      s1a = vfmaq_f32(s1a, mmulLoad4F32Neon_<Kind>(w1 + off0), vx0);
      s1b = vfmaq_f32(s1b, mmulLoad4F32Neon_<Kind>(w1 + off1), vx1);
      s2a = vfmaq_f32(s2a, mmulLoad4F32Neon_<Kind>(w2 + off0), vx0);
      s2b = vfmaq_f32(s2b, mmulLoad4F32Neon_<Kind>(w2 + off1), vx1);
      s3a = vfmaq_f32(s3a, mmulLoad4F32Neon_<Kind>(w3 + off0), vx0);
      s3b = vfmaq_f32(s3b, mmulLoad4F32Neon_<Kind>(w3 + off1), vx1);
    }
    if (k + 4 <= depth) {
      const sd::LongType off0 = k * kElemBytes;
      const float32x4_t vx0 = vld1q_f32(xVals + k);
      s0a = vfmaq_f32(s0a, mmulLoad4F32Neon_<Kind>(w0 + off0), vx0);
      s1a = vfmaq_f32(s1a, mmulLoad4F32Neon_<Kind>(w1 + off0), vx0);
      s2a = vfmaq_f32(s2a, mmulLoad4F32Neon_<Kind>(w2 + off0), vx0);
      s3a = vfmaq_f32(s3a, mmulLoad4F32Neon_<Kind>(w3 + off0), vx0);
      k += 4;
    }
    float r0 = vaddvq_f32(vaddq_f32(s0a, s0b));
    float r1 = vaddvq_f32(vaddq_f32(s1a, s1b));
    float r2 = vaddvq_f32(vaddq_f32(s2a, s2b));
    float r3 = vaddvq_f32(vaddq_f32(s3a, s3b));
    for (; k < depth; ++k) {
      const float xv = xVals[k];
      r0 += mmulLoadScalarF32Neon_<Kind>(w0, k) * xv;
      r1 += mmulLoadScalarF32Neon_<Kind>(w1, k) * xv;
      r2 += mmulLoadScalarF32Neon_<Kind>(w2, k) * xv;
      r3 += mmulLoadScalarF32Neon_<Kind>(w3, k) * xv;
    }
    outSums[row - rowStart + 0] = r0;
    outSums[row - rowStart + 1] = r1;
    outSums[row - rowStart + 2] = r2;
    outSums[row - rowStart + 3] = r3;
  }
  for (; row < rowStop; ++row) {
    const uint8_t* w0 = wBytes + row * rowBytes;
    float32x4_t s0a = vdupq_n_f32(0.0f), s0b = vdupq_n_f32(0.0f);
    sd::LongType k = 0;
    for (; k + 8 <= depth; k += 8) {
      const float32x4_t vx0 = vld1q_f32(xVals + k);
      const float32x4_t vx1 = vld1q_f32(xVals + k + 4);
      s0a = vfmaq_f32(s0a, mmulLoad4F32Neon_<Kind>(w0 + k * kElemBytes), vx0);
      s0b = vfmaq_f32(s0b, mmulLoad4F32Neon_<Kind>(w0 + (k + 4) * kElemBytes), vx1);
    }
    if (k + 4 <= depth) {
      s0a = vfmaq_f32(s0a, mmulLoad4F32Neon_<Kind>(w0 + k * kElemBytes), vld1q_f32(xVals + k));
      k += 4;
    }
    float r0 = vaddvq_f32(vaddq_f32(s0a, s0b));
    for (; k < depth; ++k) {
      r0 += mmulLoadScalarF32Neon_<Kind>(w0, k) * xVals[k];
    }
    outSums[row - rowStart] = r0;
  }
}

template <int Kind>
static void mixedGemvRowBlockNeon_(
    const void* weights, const float* xVals, float* sums,
    sd::LongType depth, sd::LongType depthStride, sd::LongType count) {
  constexpr sd::LongType kElemBytes = (Kind == 0) ? 4 : 2;
  const auto* wBytes = static_cast<const uint8_t*>(weights);
  const sd::LongType depthBytes = depthStride * kElemBytes;
  const float32x4_t vZero = vdupq_n_f32(0.0f);
  sd::LongType r = 0;
  for (; r + 4 <= count; r += 4) vst1q_f32(sums + r, vZero);
  for (; r < count; ++r) sums[r] = 0.0f;

  for (sd::LongType k = 0; k < depth; ++k) {
    const float xv = xVals[k];
    const float32x4_t vx = vdupq_n_f32(xv);
    const uint8_t* rowPtr = wBytes + k * depthBytes;
    if (k + 4 < depth) {
      __builtin_prefetch(wBytes + (k + 4) * depthBytes, 0, 0);
    }
    r = 0;
    for (; r + 8 <= count; r += 8) {
      float32x4_t a0 = vld1q_f32(sums + r);
      float32x4_t a1 = vld1q_f32(sums + r + 4);
      a0 = vfmaq_f32(a0, mmulLoad4F32Neon_<Kind>(rowPtr + r * kElemBytes), vx);
      a1 = vfmaq_f32(a1, mmulLoad4F32Neon_<Kind>(rowPtr + (r + 4) * kElemBytes), vx);
      vst1q_f32(sums + r, a0);
      vst1q_f32(sums + r + 4, a1);
    }
    if (r + 4 <= count) {
      float32x4_t a0 = vld1q_f32(sums + r);
      a0 = vfmaq_f32(a0, mmulLoad4F32Neon_<Kind>(rowPtr + r * kElemBytes), vx);
      vst1q_f32(sums + r, a0);
      r += 4;
    }
    for (; r < count; ++r) {
      sums[r] += mmulLoadScalarF32Neon_<Kind>(rowPtr, r) * xv;
    }
  }
}
#endif

template <typename W, typename X, typename Y>
static void mixedGemv_(NDArray* w, NDArray* x, NDArray* y, const ops::helpers::MixedGemvLayout& layout,
                       double alpha, double beta) {
  using AccT = ops::helpers::ProductAccumulator<W, X, Y>;
  const W* weights = w->bufferAsT<W>();
  const X* vector = x->bufferAsT<X>();
  Y* output = y->bufferAsT<Y>();
  const AccT alphaAcc = static_cast<AccT>(alpha);
  const AccT betaAcc = static_cast<AccT>(beta);
  auto store = [&](sd::LongType row, AccT sum) {
    Y& out = output[row * layout.yStride];
    AccT result = alphaAcc * sum;
    if (beta != 0.0) result += betaAcc * static_cast<AccT>(out);
    out = static_cast<Y>(result);
  };

  if (layout.depthMajor()) {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
    if constexpr ((std::is_same<W, float16>::value || std::is_same<W, bfloat16>::value) &&
                  std::is_same<AccT, float>::value) {
      constexpr bool isF16 = std::is_same<W, float16>::value;
      static const bool hasAvx2F16c = __builtin_cpu_supports("avx2") && cpuSupportsF16c();
      static const bool hasAvx2 = __builtin_cpu_supports("avx2");
      const bool isaOk = isF16 ? hasAvx2F16c : hasAvx2;
      if (isaOk && layout.depthStride == 1 && layout.rows > 0 && layout.depth >= 0) {
        alignas(32) float stackX[4096];
        std::vector<float> heapX;
        float* xF32 = stackX;
        if (layout.depth > 4096) {
          heapX.resize(static_cast<size_t>(layout.depth));
          xF32 = heapX.data();
        }
        for (sd::LongType k = 0; k < layout.depth; ++k) {
          xF32[k] = static_cast<float>(vector[k * layout.xStride]);
        }
        const auto* wU16 = reinterpret_cast<const uint16_t*>(weights);
        constexpr sd::LongType kRowBlock = 32;
        const sd::LongType numBlocks = (layout.rows + kRowBlock - 1) / kRowBlock;
        mmulCpuRunSpinOrParallel_(numBlocks, layout.rows * layout.depth, false, [&](sd::LongType start, sd::LongType stop) {
          float sums[kRowBlock];
          for (sd::LongType blk = start; blk < stop; ++blk) {
            const sd::LongType r0 = blk * kRowBlock;
            const sd::LongType r1 = std::min(layout.rows, r0 + kRowBlock);
            if constexpr (isF16) {
              mixedGemvF16DepthMajorAvx2_(wU16, xF32, sums, r0, r1, layout.depth, layout.rowStride);
            } else {
              mixedGemvBf16DepthMajorAvx2_(wU16, xF32, sums, r0, r1, layout.depth, layout.rowStride);
            }
            for (sd::LongType r = r0; r < r1; ++r) store(r, sums[r - r0]);
          }
        });
        return;
      }
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    if constexpr ((std::is_same<W, float>::value || std::is_same<W, float16>::value ||
                   std::is_same<W, bfloat16>::value) &&
                  std::is_same<AccT, float>::value) {
      constexpr int kKind = std::is_same<W, float>::value ? 0 : (std::is_same<W, float16>::value ? 1 : 2);
      if (layout.depthStride == 1 && layout.rows > 0 && layout.depth >= 0) {
        alignas(16) float stackX[4096];
        std::vector<float> heapX;
        float* xF32 = stackX;
        if (layout.depth > 4096) {
          heapX.resize(static_cast<size_t>(layout.depth));
          xF32 = heapX.data();
        }
        for (sd::LongType k = 0; k < layout.depth; ++k) {
          xF32[k] = static_cast<float>(vector[k * layout.xStride]);
        }
        constexpr sd::LongType kRowBlock = 32;
        const sd::LongType numBlocks = (layout.rows + kRowBlock - 1) / kRowBlock;
        mmulCpuRunSpinOrParallel_(numBlocks, layout.rows * layout.depth, false, [&](sd::LongType start, sd::LongType stop) {
          float sums[kRowBlock];
          for (sd::LongType blk = start; blk < stop; ++blk) {
            const sd::LongType r0 = blk * kRowBlock;
            const sd::LongType r1 = std::min(layout.rows, r0 + kRowBlock);
            mixedGemvDepthMajorNeon_<kKind>(weights, xF32, sums, r0, r1, layout.depth, layout.rowStride);
            for (sd::LongType r = r0; r < r1; ++r) store(r, sums[r - r0]);
          }
        });
        return;
      }
    }
#endif
    // A row's weights are adjacent: one dot product per row.
    mmulCpuRunSpinOrParallel_(layout.rows, layout.rows * layout.depth, false, [&](sd::LongType start, sd::LongType stop) {
      for (sd::LongType row = start; row < stop; ++row) {
        const W* rowWeights = weights + row * layout.rowStride;
        AccT sum = static_cast<AccT>(0);
        for (sd::LongType k = 0; k < layout.depth; ++k)
          sum += static_cast<AccT>(rowWeights[k * layout.depthStride]) * static_cast<AccT>(vector[k * layout.xStride]);
        store(row, sum);
      }
    });
    return;
  }

  // Neighbouring rows' weights are adjacent: a thread sweeps the depth over a block of rows, so
  // it reads W in storage order.
  constexpr sd::LongType kBlockRows = 256;
  const sd::LongType blocks = (layout.rows + kBlockRows - 1) / kBlockRows;
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
  if constexpr ((std::is_same<W, float16>::value || std::is_same<W, bfloat16>::value) &&
                std::is_same<AccT, float>::value) {
    constexpr bool isF16 = std::is_same<W, float16>::value;
    static const bool hasAvx2F16c = __builtin_cpu_supports("avx2") && cpuSupportsF16c();
    static const bool hasAvx2 = __builtin_cpu_supports("avx2");
    const bool isaOk = isF16 ? hasAvx2F16c : hasAvx2;
    if (isaOk && layout.rowStride == 1 && layout.rows > 0 && layout.depth >= 0) {
      alignas(32) float stackX[4096];
      std::vector<float> heapX;
      float* xF32 = stackX;
      if (layout.depth > 4096) {
        heapX.resize(static_cast<size_t>(layout.depth));
        xF32 = heapX.data();
      }
      for (sd::LongType k = 0; k < layout.depth; ++k) {
        xF32[k] = static_cast<float>(vector[k * layout.xStride]);
      }
      const auto* wU16 = reinterpret_cast<const uint16_t*>(weights);
      mmulCpuRunSpinOrParallel_(blocks, layout.rows * layout.depth, false, [&](sd::LongType start, sd::LongType stop) {
        alignas(32) float sums[kBlockRows];
        for (sd::LongType block = start; block < stop; ++block) {
          const sd::LongType first = block * kBlockRows;
          const sd::LongType count = std::min(kBlockRows, layout.rows - first);
          if constexpr (isF16) {
            mixedGemvF16RowBlockAvx2_(wU16 + first, xF32, sums, layout.depth, layout.depthStride, count);
          } else {
            mixedGemvBf16RowBlockAvx2_(wU16 + first, xF32, sums, layout.depth, layout.depthStride, count);
          }
          for (sd::LongType r = 0; r < count; ++r) store(first + r, sums[r]);
        }
      });
      return;
    }
  }
#elif defined(__aarch64__) || defined(_M_ARM64)
  if constexpr ((std::is_same<W, float>::value || std::is_same<W, float16>::value ||
                 std::is_same<W, bfloat16>::value) &&
                std::is_same<AccT, float>::value) {
    constexpr int kKind = std::is_same<W, float>::value ? 0 : (std::is_same<W, float16>::value ? 1 : 2);
    if (layout.rowStride == 1 && layout.rows > 0 && layout.depth >= 0) {
      alignas(16) float stackX[4096];
      std::vector<float> heapX;
      float* xF32 = stackX;
      if (layout.depth > 4096) {
        heapX.resize(static_cast<size_t>(layout.depth));
        xF32 = heapX.data();
      }
      for (sd::LongType k = 0; k < layout.depth; ++k) {
        xF32[k] = static_cast<float>(vector[k * layout.xStride]);
      }
      mmulCpuRunSpinOrParallel_(blocks, layout.rows * layout.depth, false, [&](sd::LongType start, sd::LongType stop) {
        alignas(16) float sums[kBlockRows];
        for (sd::LongType block = start; block < stop; ++block) {
          const sd::LongType first = block * kBlockRows;
          const sd::LongType count = std::min(kBlockRows, layout.rows - first);
          mixedGemvRowBlockNeon_<kKind>(weights + first, xF32, sums, layout.depth, layout.depthStride, count);
          for (sd::LongType r = 0; r < count; ++r) store(first + r, sums[r]);
        }
      });
      return;
    }
  }
#endif
  mmulCpuRunSpinOrParallel_(blocks, layout.rows * layout.depth, false, [&](sd::LongType start, sd::LongType stop) {
    AccT sums[kBlockRows];
    for (sd::LongType block = start; block < stop; ++block) {
      const sd::LongType first = block * kBlockRows;
      const sd::LongType count = std::min(kBlockRows, layout.rows - first);
      std::fill(sums, sums + count, static_cast<AccT>(0));
      for (sd::LongType k = 0; k < layout.depth; ++k) {
        const AccT value = static_cast<AccT>(vector[k * layout.xStride]);
        const W* depthWeights = weights + k * layout.depthStride + first * layout.rowStride;
        for (sd::LongType r = 0; r < count; ++r)
          sums[r] += static_cast<AccT>(depthWeights[r * layout.rowStride]) * value;
      }
      for (sd::LongType r = 0; r < count; ++r) store(first + r, sums[r]);
    }
  });
}

static void mixedGemv(NDArray* w, NDArray* x, NDArray* y, const ops::helpers::MixedGemvLayout& layout,
                      double alpha, double beta) {
  BUILD_TRIPLE_SELECTOR(w->dataType(), x->dataType(), y->dataType(), mixedGemv_, (w, x, y, layout, alpha, beta),
                        SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);
}

// Host BLAS reads one FLOAT32 or DOUBLE type throughout, so the mixed GEMV and usualDot take every
// product of float storage whose types are not all one, reading each operand in place.
static bool mixedFloatStorage(DataType a, DataType b, DataType c) {
  return (a != b || a != c) && ops::helpers::mixedGemvStorage(a) && ops::helpers::mixedGemvStorage(b) &&
         ops::helpers::mixedGemvStorage(c);
}

//////////////////////////////////////////////////////////////////////////////
// MXK x KxN = MxN
// The body behind the public MmulHelper::mmulMxM defined after it; the
// mixed-storage path below calls it recursively.
static NDArray* mmulMxMImpl( NDArray* A,  NDArray* B, NDArray* C, const double alpha, const double beta,
                              const char outOrder) {

  // Cache dimensions to avoid repeated virtual calls
  const auto M = A->sizeAt(0);
  const auto K = A->sizeAt(1);
  const auto N = B->sizeAt(1);

  // Validate inputs (lazy error message construction)
  if (C != nullptr && C->rankOf() != 2) {
    THROW_EXCEPTION("MmulHelper::mmulMxM: rank of C array should be equal to 2");
  }
  if (B->sizeAt(0) != K) {
    THROW_EXCEPTION("MmulHelper::mmulMxM: B rows must equal A columns");
  }
  if (C != nullptr && (C->sizeAt(0) != M || C->sizeAt(1) != N)) {
    THROW_EXCEPTION("MmulHelper::mmulMxM: C shape must match [M, N]");
  }

  if (C == nullptr) {
    std::vector<sd::LongType> shape = {M, N};
    C = new NDArray(outOrder, shape, ops::helpers::matmulOutputType(A->dataType(), B->dataType()),
                    A->getContext());
  }
  if (C->isEmpty()) return C;

  // If C shares storage with A or B, writing C (or BLAS scaling C by beta first)
  // corrupts unread operand elements. Snapshot any aliased input first.
  const bool aliasA = (A->dataBuffer() != nullptr && A->dataBuffer() == C->dataBuffer());
  const bool aliasB = (B->dataBuffer() != nullptr && B->dataBuffer() == C->dataBuffer());
  if (aliasA || aliasB) {
    NDArray* safeA = aliasA ? A->dup() : A;
    NDArray* safeB = aliasB ? B->dup() : B;
    mmulMxMImpl(safeA, safeB, C, alpha, beta, outOrder);
    if (aliasA) delete safeA;
    if (aliasB) delete safeB;
    return C;
  }

  const auto aType = A->dataType();
  const auto bType = B->dataType();
  const auto cType = C->dataType();

  // One output row or column of mixed float storage (or ARM64 low-precision/non-row-major
  // decode GEMV): mixedGemv reads every operand in place with NEON/AVX2 instead of widening
  // or falling back to scalar usualGemm.
  if (M == 1 || N == 1) {
    NDArray* matrix = M == 1 ? B : A;
    NDArray* vector = M == 1 ? A : B;
    const auto mType = matrix->dataType();
    const auto vType = vector->dataType();
    bool useMixedGemv = mixedFloatStorage(mType, vType, cType);
#if defined(__aarch64__) || defined(_M_ARM64)
    if (!useMixedGemv && mType == vType && mType == cType &&
        (mType == DataType::HALF || mType == DataType::BFLOAT16 ||
         (mType == DataType::FLOAT32 &&
          !((N <= 1 || B->strideAt(1) == 1) && (K <= 1 || B->strideAt(0) == N))))) {
      useMixedGemv = true;
    }
#endif
    if (useMixedGemv) {
      mixedGemv(matrix, vector, C, ops::helpers::mixedGemvLayoutOfGemm(A, B, C), alpha, beta);
      return C;
    }
  }

  // Any other mix of storage types computes in one type that narrows no operand
  // (ops::helpers::mixedGemmComputeType) and lands in C: the kernels below read all three
  // operands through one element type.
  if (aType != bType || aType != cType) {
    const DataType computeType = ops::helpers::mixedGemmComputeType(aType, bType, cType);
    NDArray* computeA = aType == computeType ? A : A->cast(computeType);
    NDArray* computeB = bType == computeType ? B : B->cast(computeType);
    NDArray* computeC = cType == computeType ? C : C->cast(computeType);
    mmulMxMImpl(computeA, computeB, computeC, alpha, beta, outOrder);
    if (computeC != C) {
      C->assign(computeC);
      delete computeC;
    }
    if (computeA != A) delete computeA;
    if (computeB != B) delete computeB;
    return C;
  }

  // Fast path for small-M FP32 decode GEMV/GEMM (M <= 4): avoids OpenBLAS 32-thread
  // synchronization, SMT contention, and GEMM matrix packing overhead on memory-bound decode.
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
  static const bool hasAvx2F16cFmaSmallM =
      __builtin_cpu_supports("avx2") && cpuSupportsF16c() && __builtin_cpu_supports("fma");
  if (aType == DataType::FLOAT32 && B->dataType() == DataType::FLOAT32 && C->dataType() == DataType::FLOAT32 &&
      M >= 1 && M <= 4 && K >= 1 && N >= 1 && alpha == 1.0 && beta == 0.0 &&
      A->buffer() != C->buffer() && B->buffer() != C->buffer() && hasAvx2F16cFmaSmallM &&
      sd::env_isEnableBlas() && !BlasHelper::getInstance().delegationOff()) {
    const bool aKContig = (K == 1 || A->strideAt(1) == 1);
    const bool cNContig = (N == 1 || C->strideAt(1) == 1);
    const bool bNContig = (N == 1 || B->strideAt(1) == 1);
    const bool bKContig = (!bNContig && (K == 1 || B->strideAt(0) == 1));
    if (aKContig && cNContig && (bNContig || bKContig)) {
      const sd::LongType aRowStride = (M > 1) ? A->strideAt(0) : K;
      const sd::LongType zmS = (M > 1) ? C->strideAt(0) : N;
      const sd::LongType ykS = (K > 1) ? B->strideAt(0) : N;
      const sd::LongType ynS = (N > 1) ? B->strideAt(1) : K;
      mmulF32SmallMRun_(A->bufferAsT<float>(), aRowStride, B->bufferAsT<float>(), bNContig, ykS, ynS,
                        C->bufferAsT<float>(), zmS, M, K, N);
      return C;
    }
  }
#endif

  // Fast path: check for row-major contiguous arrays (most common case in BERT)
  // Row-major means stride(-1)=1 and stride(-2)=ncols (size-1 axes may have arbitrary stride)
  const bool aRowMajor = (K <= 1 || A->strideAt(1) == 1) && (M <= 1 || A->strideAt(0) == K);
  const bool bRowMajor = (N <= 1 || B->strideAt(1) == 1) && (K <= 1 || B->strideAt(0) == N);
  const bool cRowMajor = (N <= 1 || C->strideAt(1) == 1) && (M <= 1 || C->strideAt(0) == N);

  if (aRowMajor && bRowMajor && cRowMajor && sd::env_isEnableBlas()) {
    // Validate dimensions before BLAS call to prevent crashes
    if (M <= 0 || N <= 0 || K <= 0) {
      std::string errorMessage = "MmulHelper::mmul (fast path): Invalid matrix dimensions. ";
      errorMessage += "M=" + std::to_string(M) + ", N=" + std::to_string(N) + ", K=" + std::to_string(K);
      errorMessage += ". Shapes: A=" + ShapeUtils::shapeAsString(A) + ", B=" + ShapeUtils::shapeAsString(B) + ", C=" + ShapeUtils::shapeAsString(C);
      THROW_EXCEPTION(errorMessage.c_str());
    }

    // Optimized fast path for contiguous row-major arrays
    auto& blasHelper = BlasHelper::getInstance();
    auto blasLock = blasHelper.lockBlas();

    if (aType == DataType::FLOAT32 && blasHelper.hasGEMM(aType)) {
      blasHelper.sgemm()(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, (float)alpha,
                         A->bufferAsT<float>(), K, B->bufferAsT<float>(), N, (float)beta,
                         C->bufferAsT<float>(), N);
      return C;
    } else if (aType == DataType::DOUBLE && blasHelper.hasGEMM(aType)) {
      blasHelper.dgemm()(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, alpha,
                         A->bufferAsT<double>(), K, B->bufferAsT<double>(), N, beta,
                         C->bufferAsT<double>(), N);
      return C;
    }
  }

  // General path for non-contiguous or non-standard layouts
  const bool hasGemm = BlasHelper::getInstance().hasGEMM(aType);
  const bool typeDouble = hasGemm && aType == DataType::DOUBLE;
  const bool typeFloat = hasGemm && aType == DataType::FLOAT32;

  if ((!typeFloat && !typeDouble) || !sd::env_isEnableBlas()) {
    BUILD_SINGLE_SELECTOR_THRICE(aType, usualGemm, (A, B, C, 0, 1, 0, 1, 0, 1, alpha, beta), SD_NUMERIC_TYPES);
  } else {
    NDArray *pA = const_cast<NDArray*>(A);
    NDArray *pB = const_cast<NDArray*>(B);
    NDArray *pC = const_cast<NDArray*>(C);
    NDArray *tempA = nullptr, *tempB = nullptr, *tempC = nullptr;

    bool aMcont = M == 1 || A->strideAt(0) == 1;
    bool aKcont = K == 1 || A->strideAt(1) == 1;
    bool bKcont = K == 1 || B->strideAt(0) == 1;
    bool bNcont = N == 1 || B->strideAt(1) == 1;
    bool cMcont = M == 1 || C->strideAt(0) == 1;
    bool cNcont = N == 1 || C->strideAt(1) == 1;

    if (!aMcont && !aKcont) {
      tempA = pA = A->dup('f', false);
      aMcont = true;
    }
    if (!bKcont && !bNcont) {
      tempB = pB = B->dup('f', false);
      bKcont = true;
    }
    if (!cMcont && !cNcont) {
      tempC = pC = C->dup('f', false);
      cMcont = true;
    }

    const CBLAS_ORDER blasOrder = cMcont ? CblasColMajor : CblasRowMajor;

    const bool transA = (!aMcont && cMcont) || (aMcont && !cMcont);
    const bool transB = (!bKcont && cMcont) || (bKcont && !cMcont);

    const CBLAS_TRANSPOSE transAblas = transA ? CblasTrans : CblasNoTrans;
    const CBLAS_TRANSPOSE transBblas = transB ? CblasTrans : CblasNoTrans;

    const int lda = (aMcont && aKcont) ? M : !aMcont ? pA->strideAt(0) : pA->strideAt(1);
    const int ldb = (bKcont && bNcont) ? K : !bKcont ? pB->strideAt(0) : pB->strideAt(1);
    const int ldc = (cMcont && cNcont) ? M : !cMcont ? pC->strideAt(0) : pC->strideAt(1);

    // Validate BLAS parameters before calling to prevent crashes
    // For row-major: lda >= K (or M if transposed), ldb >= N (or K if transposed), ldc >= N (or M if transposed)
    // For col-major: lda >= M (or K if transposed), ldb >= K (or N if transposed), ldc >= M (or N if transposed)
    if (lda <= 0 || ldb <= 0 || ldc <= 0) {
      std::string errorMessage = "MmulHelper::mmul: Invalid leading dimension(s). ";
      errorMessage += "lda=" + std::to_string(lda) + ", ldb=" + std::to_string(ldb) + ", ldc=" + std::to_string(ldc);
      errorMessage += ". Shapes: A=" + ShapeUtils::shapeAsString(pA) + ", B=" + ShapeUtils::shapeAsString(pB) + ", C=" + ShapeUtils::shapeAsString(pC);
      THROW_EXCEPTION(errorMessage.c_str());
    }

    if (M <= 0 || N <= 0 || K <= 0) {
      std::string errorMessage = "MmulHelper::mmul: Invalid matrix dimensions. ";
      errorMessage += "M=" + std::to_string(M) + ", N=" + std::to_string(N) + ", K=" + std::to_string(K);
      THROW_EXCEPTION(errorMessage.c_str());
    }

    // Acquire BLAS lock to prevent OpenBLAS TLS corruption and race conditions
    auto blasLock = BlasHelper::getInstance().lockBlas();

    if (typeFloat) {
      BlasHelper::getInstance().sgemm()(blasOrder, transAblas, transBblas, M, N, K, (float)alpha,
                                        pA->bufferAsT<float>(), lda, pB->bufferAsT<float>(), ldb, (float)beta,
                                        pC->bufferAsT<float>(), ldc);
    } else if (typeDouble) {
      BlasHelper::getInstance().dgemm()(blasOrder, transAblas, transBblas, M, N, K, (double)alpha,
                                        pA->bufferAsT<double>(), lda, pB->bufferAsT<double>(), ldb, (double)beta,
                                        pC->bufferAsT<double>(), ldc);
    }

    if (pC != C) {
      C->assign(pC);
    }

    delete tempA;
    delete tempB;
    delete tempC;
  }

  return C;
}

//////////////////////////////////////////////////////////////////////////////
// Public entry point: the plain MxK x KxN product. The generic CPU GEMM is no
// matmul-epilogue consumer (kernelspec/MatmulEpilogueBinding.h): it never
// claims an offered bias/activation, so a DSP epilogue chain's members
// execute as their own ops -- the same bias broadcast and the same relu/gelu
// rows a consumer here would have re-run as separate passes.
NDArray* MmulHelper::mmulMxM(NDArray* A, NDArray* B, NDArray* C, const double alpha, const double beta,
                             const char outOrder) {
  return mmulMxMImpl(A, B, C, alpha, beta, outOrder);
}

////////////////////////////////////////////////////////////////////////////
// MXN x N = M
NDArray* MmulHelper::mmulMxV( NDArray* A, NDArray* X, sd::NDArray* Y, const double alpha, const double beta,
                              const char outOrder) {
  sd::LongType xLenDim, yLenDim(0);

  if (A->rankOf() != 2) THROW_EXCEPTION("MmulHelper::mmulMxV: rank of A array is not equal 2 !");
  if (!shape::isCommonVector(X->shapeInfo(), xLenDim))
    THROW_EXCEPTION("MmulHelper::mmulMxV: X array must be vector !");

  const auto M = A->sizeAt(0);
  const auto N = A->sizeAt(1);

  if (Y != nullptr && !shape::isCommonVector(Y->shapeInfo(), yLenDim))
    THROW_EXCEPTION("MmulHelper::mmulMxV: Y array must be vector !");
  if (X->lengthOf() != N) THROW_EXCEPTION("MmulHelper::mmulMxV: X vector has wrong length !");
  if (Y != nullptr && Y->lengthOf() != M) THROW_EXCEPTION("MmulHelper::mmulMxV: Y array has wrong length !");

  if (Y == nullptr) {
    std::vector<sd::LongType> shape = {M};
    Y = new NDArray(outOrder,shape, ops::helpers::matmulOutputType(A->dataType(), X->dataType()),
                    A->getContext());
  }
  if (Y->isEmpty()) return Y;

  const auto aType = A->dataType();
  const auto xType = X->dataType();
  const auto yType = Y->dataType();

  // Mixed float storage: the mixed GEMV reads every operand in place instead of widening it.
  if (mixedFloatStorage(aType, xType, yType)) {
    mixedGemv(A, X, Y, {M, N, A->strideAt(0), A->strideAt(1), X->strideAt(xLenDim), Y->strideAt(yLenDim)}, alpha,
              beta);
    return Y;
  }

  // Any other mix of storage types computes in one type that narrows no operand
  // (ops::helpers::mixedGemmComputeType) and lands in Y: usualGemv reads all three operands
  // through one element type.
  if (aType != xType || aType != yType) {
    const DataType computeType = ops::helpers::mixedGemmComputeType(aType, xType, yType);
    NDArray* computeA = aType == computeType ? A : A->cast(computeType);
    NDArray* computeX = xType == computeType ? X : X->cast(computeType);
    NDArray* computeY = yType == computeType ? Y : Y->cast(computeType);
    mmulMxV(computeA, computeX, computeY, alpha, beta, outOrder);
    if (computeY != Y) {
      Y->assign(computeY);
      delete computeY;
    }
    if (computeA != A) delete computeA;
    if (computeX != X) delete computeX;
    return Y;
  }

  const int incx = X->stridesOf()[xLenDim];
  const int incy = Y->stridesOf()[yLenDim];

  const bool hasGemv = BlasHelper::getInstance().hasGEMV(aType);

  const bool typeDouble = hasGemv && aType == DataType::DOUBLE;
  const bool typeFloat = hasGemv && aType == DataType::FLOAT32;

  if ((!typeDouble && !typeFloat) || !sd::env_isEnableBlas()) {
    BUILD_SINGLE_SELECTOR_THRICE(aType, usualGemv, (A, X, Y, incx, incy, 0, alpha, beta), SD_NUMERIC_TYPES);
  } else {
    NDArray* pA(const_cast<NDArray*>(A));

    bool aMcont = M == 1 || A->strideAt(0) == 1;
    bool aNcont = N == 1 || A->strideAt(1) == 1;

    if (!aMcont && !aNcont) {
      pA = A->dup('f', false);  // dup() already returns NDArray*, no need for new
      aMcont = true;
    }
    const CBLAS_ORDER blasOrder = aMcont ? CblasColMajor : CblasRowMajor;

    const int lda = (aMcont && aNcont) ? M : !aMcont ? pA->strideAt(0) : pA->strideAt(1);

    // Acquire BLAS lock to prevent OpenBLAS TLS corruption and race conditions
    auto blasLock = BlasHelper::getInstance().lockBlas();

    // choose appropriate cuda gemm api depending on data types
    if (typeDouble) {
      BlasHelper::getInstance().dgemv()(blasOrder, CblasNoTrans, M, N, alpha, (double*)pA->buffer(), lda,
                                        (double*)X->buffer(), incx, beta, (double*)Y->buffer(), incy);
    } else if (typeFloat) {
      BlasHelper::getInstance().sgemv()(blasOrder, CblasNoTrans, M, N, (float)alpha, (float*)pA->buffer(), lda,
                                        (float*)X->buffer(), incx, (float)beta, (float*)Y->buffer(), incy);
    }

    // Clean up duplicated array
    if (pA != A) {
      delete pA;
    }

  }

  return Y;
}

////////////////////////////////////////////////////////////////////////////
// (X * Y) = Z[0]
NDArray* MmulHelper::dot(NDArray* X, NDArray* Y, sd::NDArray* Z, const double alpha, const double beta) {
  sd::LongType xLenDim(0), yLenDim(0);

  if (!shape::isCommonVector(X->shapeInfo(), xLenDim)) {
    std::string errorMessage = "MmulHelper::dot: X array must be a vector, but its shape is: ";
    for (int i = 0; i < X->rankOf(); ++i) {
      errorMessage += std::to_string(X->sizeAt(i));
      if (i < X->rankOf() - 1) errorMessage += "x";
    }
    THROW_EXCEPTION(errorMessage.c_str());
  }
  if (!shape::isCommonVector(Y->shapeInfo(), yLenDim)) {
    std::string errorMessage = "MmulHelper::dot: Y array must be a vector, but its shape is: ";
    for (int i = 0; i < Y->rankOf(); ++i) {
      errorMessage += std::to_string(Y->sizeAt(i));
      if (i < Y->rankOf() - 1) errorMessage += "x";
    }
    THROW_EXCEPTION(errorMessage.c_str());
  }
  if (Z != nullptr && Z->lengthOf() > 1) {
    std::string errorMessage = "MmulHelper::dot: Z array must be a scalar, but it has length " + std::to_string(Z->lengthOf());
    THROW_EXCEPTION(errorMessage.c_str());
  }

  const auto length = X->lengthOf();

  if (Y->lengthOf() != length) {
    std::string errorMessage = "MmulHelper::dot: lengths of input vectors are different! ";
    errorMessage += "X length: " + std::to_string(X->lengthOf()) + ", ";
    errorMessage += "Y length: " + std::to_string(Y->lengthOf());
    THROW_EXCEPTION(errorMessage.c_str());
  }

  if (Z == nullptr)
    Z = new NDArray(ops::helpers::matmulOutputType(X->dataType(), Y->dataType()), X->getContext());

  const sd::LongType incx = X->stridesOf()[xLenDim];
  const sd::LongType incy = Y->stridesOf()[yLenDim];

  const auto xType = X->dataType();
  const auto yType = Y->dataType();
  const auto zType = Z->dataType();

  if (mixedFloatStorage(xType, yType, zType)) {
    BUILD_TRIPLE_SELECTOR(xType, yType, zType, usualDot,
                          (length, alpha, X->buffer(), incx, Y->buffer(), incy, beta, Z->buffer()),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    return Z;
  }

  // Any other mix of storage types computes in one type that narrows no operand
  // (ops::helpers::mixedGemmComputeType) and lands in Z.
  if (xType != yType || xType != zType) {
    const DataType computeType = ops::helpers::mixedGemmComputeType(xType, yType, zType);
    NDArray* computeX = xType == computeType ? X : X->cast(computeType);
    NDArray* computeY = yType == computeType ? Y : Y->cast(computeType);
    NDArray* computeZ = zType == computeType ? Z : Z->cast(computeType);
    dot(computeX, computeY, computeZ, alpha, beta);
    if (computeZ != Z) {
      Z->assign(computeZ);
      delete computeZ;
    }
    if (computeX != X) delete computeX;
    if (computeY != Y) delete computeY;
    return Z;
  }

  BUILD_SINGLE_SELECTOR_THRICE(
      xType, usualDot, (length, alpha, X->buffer(), incx, Y->buffer(), incy, beta, Z->buffer()), SD_NUMERIC_TYPES);

  return Z;
}

//////////////////////////////////////////////////////////////////////////////
// [bS,M,K] x [bS,K,N] = [bS,M,N]
// [bS,M,K] x    [K,N] = [bS,M,N]
//    [M,K] x [bS,K,N] = [bS,M,N]
// bS could stand for several axes
template <typename T1, typename T2, typename T3>
static void batchedGemm(NDArray* vA, NDArray* vB, NDArray* vC, const sd::LongType* aBatchDims,
                        const sd::LongType* bBatchDims, const sd::LongType* cBatchDims, sd::LongType aMaxis, sd::LongType aKaxis,
                        sd::LongType bKaxis, sd::LongType bNaxis, sd::LongType cMaxis, sd::LongType cNaxis, const double alpha, const double beta) {
  T1* A = vA->bufferAsT<T1>();
  T2* B = vB->bufferAsT<T2>();
  T3* C = vC->bufferAsT<T3>();

  // AggregateType<T3> widens low-precision storage only; integer and double contracts stay unchanged. The sums
  // run in its wrapping twin (WrappingArithmeticOf): an integer product wraps modulo the accumulator's
  // width, never overflows a signed type.
  using AggT = typename simdOps::AggregateType<T3>::type;
  using AccT = WrappingArithmeticOf<AggT>;
  const AccT alphaZ = wrappingScalar<AggT>(alpha);
  const AccT betaZ = wrappingScalar<AggT>(beta);

  const bool betaPresent = beta;

  const sd::LongType* aShapeInfo = vA->shapeInfo();
  const sd::LongType* bShapeInfo = vB->shapeInfo();
  const sd::LongType* cShapeInfo = vC->shapeInfo();

  const sd::LongType aRank = vA->rankOf();
  const sd::LongType bRank = vB->rankOf();
  const sd::LongType cRank = vC->rankOf();

  const sd::LongType M = vC->sizeAt(cMaxis);
  const sd::LongType N = vC->sizeAt(cNaxis);
  const sd::LongType K = vA->sizeAt(aKaxis);

  sd::LongType *aStride = shape::stride(aShapeInfo);
  sd::LongType *bStride = shape::stride(bShapeInfo);
  sd::LongType *cStride = shape::stride(cShapeInfo);

  // Check for contiguous 3D case: [batch, M, K] x [batch, K, N] = [batch, M, N]
  // All arrays must be rank 3 with row-major layout (size-1 axes may have arbitrary stride)
  const bool is3D = (aRank == 3) && (bRank == 3) && (cRank == 3);
  const bool aRowMajor = (K <= 1 || aStride[aKaxis] == 1) && (M <= 1 || aStride[aMaxis] == K);
  const bool bRowMajor = (N <= 1 || bStride[bNaxis] == 1) && (K <= 1 || bStride[bKaxis] == N);
  const bool bColMajor = (K <= 1 || bStride[bKaxis] == 1) && (N <= 1 || bStride[bNaxis] == K);
  const bool cRowMajor = (N <= 1 || cStride[cNaxis] == 1) && (M <= 1 || cStride[cMaxis] == N);
  const bool allRowMajor = aRowMajor && bRowMajor && cRowMajor;

  // Check batch strides for contiguity
  const bool aBatchContiguous = is3D && (vA->sizeAt(0) <= 1 || aStride[0] == M * K);
  const bool bBatchContiguous = is3D && (vB->sizeAt(0) <= 1 || bStride[0] == K * N);
  const bool cBatchContiguous = is3D && (vC->sizeAt(0) <= 1 || cStride[0] == M * N);
  const bool allBatchContiguous = aBatchContiguous && bBatchContiguous && cBatchContiguous;

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
  if constexpr ((std::is_same<T1, float16>::value && std::is_same<T2, float16>::value &&
                 std::is_same<T3, float16>::value) ||
                (std::is_same<T1, bfloat16>::value && std::is_same<T2, bfloat16>::value &&
                 std::is_same<T3, bfloat16>::value)) {
    constexpr bool isF16 = std::is_same<T1, float16>::value;
    static const bool hasAvx2F16c = __builtin_cpu_supports("avx2") && cpuSupportsF16c();
    static const bool hasAvx2 = __builtin_cpu_supports("avx2");
    static const bool hasAvx2Fma = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    const bool isaOk = isF16 ? hasAvx2F16c : hasAvx2;
    const bool fmaIsaOk = isF16 ? (hasAvx2Fma && hasAvx2F16c) : hasAvx2Fma;
    if (isaOk && is3D && aRowMajor && cRowMajor && (bRowMajor || bColMajor) && allBatchContiguous &&
        M > 0 && N > 0 && K >= 0) {
      const sd::LongType batchSize = vA->sizeAt(0);
      const float alphaF = static_cast<float>(alpha);
      const float betaF = static_cast<float>(beta);
      if (M >= 2 && K > 0 && K <= 8192 && fmaIsaOk &&
          vA->getDataBuffer() != vC->getDataBuffer() && vB->getDataBuffer() != vC->getDataBuffer()) {
        usualGemmPackedF16Bf16_<T1>(A, B, C, batchSize, M, N, K, bRowMajor, true,
                                    alphaF, betaF, betaPresent);
        return;
      }
      const sd::LongType strideA = M * K;
      const sd::LongType strideB = K * N;
      const sd::LongType strideC = M * N;
      const auto* aU16 = reinterpret_cast<const uint16_t*>(A);
      const auto* bU16 = reinterpret_cast<const uint16_t*>(B);
      auto* cU16 = reinterpret_cast<uint16_t*>(C);
      if (bRowMajor) {
        const sd::LongType nTiles = (N + MMUL_F16_TILE_N - 1) / MMUL_F16_TILE_N;
        const sd::LongType totalTasks = batchSize * M * nTiles;
        const sd::LongType totalMacs = batchSize * M * N * K;
        auto runRmTask = [&](sd::LongType t) {
          const sd::LongType bm = t / nTiles;
          const sd::LongType b = bm / M;
          const sd::LongType m = bm % M;
          const sd::LongType n0 = (t % nTiles) * MMUL_F16_TILE_N;
          const sd::LongType n1 = std::min(N, n0 + static_cast<sd::LongType>(MMUL_F16_TILE_N));
          if constexpr (isF16) {
            usualGemmF16RowMajorTile_(aU16 + b * strideA + m * K, bU16 + b * strideB, cU16 + b * strideC,
                                      m, M, K, N, n0, n1, true, alphaF, betaF, betaPresent);
          } else {
            usualGemmBf16RowMajorTile_(aU16 + b * strideA + m * K, bU16 + b * strideB, cU16 + b * strideC,
                                       m, M, K, N, n0, n1, true, alphaF, betaF, betaPresent);
          }
        };
        if (totalTasks <= 1 || totalMacs <= 32768) {
          for (sd::LongType t = 0; t < totalTasks; ++t) runRmTask(t);
        } else {
          mmulCpuRunSpinOrParallel_(totalTasks, totalMacs, M >= 12 || totalMacs >= 2000000,
                                    [&](sd::LongType start, sd::LongType stop) {
            for (sd::LongType t = start; t < stop; ++t) runRmTask(t);
          });
        }
        return;
      }
      if (bColMajor) {
        constexpr sd::LongType kColBlock = 32;
        const sd::LongType nBlocks = (N + kColBlock - 1) / kColBlock;
        const sd::LongType totalTasks = batchSize * M * nBlocks;
        const sd::LongType totalMacs = batchSize * M * N * K;
        const sd::LongType totalA = batchSize * M * K;
        alignas(32) float stackAF32[4096];
        std::vector<float> heapAF32;
        float* aF32Ptr = stackAF32;
        if (totalA > 4096) {
          heapAF32.resize(static_cast<size_t>(totalA));
          aF32Ptr = heapAF32.data();
        }
        for (sd::LongType bm = 0; bm < batchSize * M; ++bm) {
          if constexpr (isF16) {
            usualGemmF16ConvertRow_(aU16 + bm * K, aF32Ptr + bm * K, K);
          } else {
            usualGemmBf16ConvertRow_(aU16 + bm * K, aF32Ptr + bm * K, K);
          }
        }
        auto runCmTask = [&](sd::LongType t) {
          const sd::LongType bm = t / nBlocks;
          const sd::LongType b = bm / M;
          const sd::LongType m = bm % M;
          const sd::LongType n0 = (t % nBlocks) * kColBlock;
          const sd::LongType n1 = std::min(N, n0 + kColBlock);
          if constexpr (isF16) {
            usualGemmF16ColMajorBBlock_(aF32Ptr + bm * K, bU16 + b * strideB, cU16 + b * strideC,
                                        m, M, K, N, n0, n1, true, alphaF, betaF, betaPresent);
          } else {
            usualGemmBf16ColMajorBBlock_(aF32Ptr + bm * K, bU16 + b * strideB, cU16 + b * strideC,
                                         m, M, K, N, n0, n1, true, alphaF, betaF, betaPresent);
          }
        };
        if (totalTasks <= 1 || totalMacs <= 32768) {
          for (sd::LongType t = 0; t < totalTasks; ++t) runCmTask(t);
        } else {
          mmulCpuRunSpinOrParallel_(totalTasks, totalMacs, M >= 12 || totalMacs >= 2000000,
                                    [&](sd::LongType start, sd::LongType stop) {
            for (sd::LongType t = start; t < stop; ++t) runCmTask(t);
          });
        }
        return;
      }
    }
    if (DSP_DIAG_ENABLED(TIMING)) {
      static std::atomic<int> bMissLog{0};
      if (bMissLog.fetch_add(1, std::memory_order_relaxed) < 5) {
        DSP_DIAG(TIMING, "batchedGemm_f16_miss ranks=(%d,%d,%d) M=%lld N=%lld K=%lld aRM=%d bRM=%d bCM=%d cRM=%d bc=%d",
                 aRank, bRank, cRank, (long long)M, (long long)N, (long long)K,
                 aRowMajor ? 1 : 0, bRowMajor ? 1 : 0, bColMajor ? 1 : 0, cRowMajor ? 1 : 0, allBatchContiguous ? 1 : 0);
      }
    }
  }
#endif

  if (is3D && allRowMajor && allBatchContiguous) {
    // Fast path for contiguous 3D: parallelize over (batch * M) rows
    const sd::LongType batchSize = vA->sizeAt(0);
    const sd::LongType totalRows = batchSize * M;
    const sd::LongType strideA = M * K;
    const sd::LongType strideB = K * N;
    const sd::LongType strideC = M * N;
    const sd::LongType totalMacs = totalRows * N * K;

    mmulCpuRunSpinOrParallel_(totalRows, totalMacs, M >= 12 || totalMacs >= 2000000,
                              [&](sd::LongType start, sd::LongType stop) {
      std::vector<AccT> accum(N);
      for (sd::LongType rowIdx = start; rowIdx < stop; ++rowIdx) {
        const sd::LongType b = rowIdx / M;
        const sd::LongType m = rowIdx % M;
        T1* aRow = A + b * strideA + m * K;
        T2* bBase = B + b * strideB;
        T3* cRow = C + b * strideC + m * N;
        std::fill(accum.begin(), accum.end(), static_cast<AccT>(0));

        // Cache-friendly loop order: k outer, n inner
        for (sd::LongType k = 0; k < K; ++k) {
          const AccT aVal = static_cast<AccT>(aRow[k]);
          const T2* bRow = bBase + k * N;
          PRAGMA_OMP_SIMD
          for (sd::LongType n = 0; n < N; ++n) {
            accum[n] += aVal * static_cast<AccT>(bRow[n]);
          }
        }
        for (sd::LongType n = 0; n < N; ++n)
          cRow[n] = static_cast<T3>(alphaZ * accum[n] +
              (betaPresent ? betaZ * static_cast<AccT>(cRow[n]) : static_cast<AccT>(0)));
      }
    });
  } else {
    // General strided path - original implementation
    const sd::LongType cLen = vC->lengthOf();

    sd::LongType *cShape = shape::shapeOf(cShapeInfo);

    mmulCpuRunSpinOrParallel_(cLen, cLen * K, M >= 12 || (cLen * K) >= 2000000,
                              [&](sd::LongType start, sd::LongType stop) {
      std::vector<sd::LongType> aCoords(aRank), bCoords(bRank), cCoords(cRank);

      for (sd::LongType i = start; i < stop; ++i) {
        // evaluate C coordinates
        INDEX2COORDS(i, cRank, cShape, cCoords.data());

        // evaluate A coordinates: copy batch dims directly from C coords.
        // Batch dims are always the leading dims: [0..rank-3] for each array.
        // The previous approach (batchInd via COORDS2INDEX + INDEX2COORDS roundtrip)
        // was incorrect for ranks > 3 because cCoords includes the M/N matrix dims,
        // making batchInd exceed A's element count and producing wrong batch coordinates.
        if (aRank > 2) {
          // Copy shared batch dimensions from C to A (batch dims are 0..aRank-3)
          for (sd::LongType d = 0; d < aRank - 2; ++d) aCoords[d] = cCoords[d];
        }
        aCoords[aMaxis] = cCoords[cMaxis];
        aCoords[aKaxis] = 0;

        // evaluate B coordinates: same direct-copy approach for batch dims
        if (bRank > 2) {
          for (sd::LongType d = 0; d < bRank - 2; ++d) bCoords[d] = cCoords[d];
        }
        bCoords[bKaxis] = 0;
        bCoords[bNaxis] = cCoords[cNaxis];

        sd::LongType aOffset, bOffset, cOffset;
        COORDS2INDEX(aRank, aStride, aCoords.data(), aOffset);
        COORDS2INDEX(bRank, bStride, bCoords.data(), bOffset);

        // Zero-initialized accumulator: see usualGemm's general strided path above for why
        // first-product seeding is wrong (sign-of-zero divergence plus a K == 0 OOB read).
        AccT val = static_cast<AccT>(0);
        for (sd::LongType j = 0; j < K; ++j) {
          val = val + static_cast<AccT>(A[aOffset]) * static_cast<AccT>(B[bOffset]);
          aOffset += aStride[aKaxis];
          bOffset += bStride[bKaxis];
        }

        COORDS2INDEX(cRank, cStride, cCoords.data(), cOffset);

        if (betaPresent)
          C[cOffset] = alphaZ * val + betaZ * static_cast<AccT>(C[cOffset]);
        else
          C[cOffset] = alphaZ * val;
      }
    });
  }
}
//////////////////////////////////////////////////////////////////////////
NDArray* MmulHelper::mmulNxN( NDArray* A,  NDArray* B, NDArray* C, const double alpha, const double beta,
                              const char outOrder) {
  const sd::LongType aRank = A->rankOf();
  const sd::LongType bRank = B->rankOf();

  // Zero-alloc fast path for CPU small-M 3D [1, M<=4, K] x 2D [K, N] FP32 decode:
  // skips std::vector<LongType> cExpectedShape and evalDimsToExclude heap allocations.
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
  static const bool hasAvx2F16cFmaNxN =
      __builtin_cpu_supports("avx2") && cpuSupportsF16c() && __builtin_cpu_supports("fma");
  if (C != nullptr && aRank == 3 && bRank == 2 && C->rankOf() == 3 &&
      A->sizeAt(0) == 1 && C->sizeAt(0) == 1 && A->sizeAt(1) >= 1 && A->sizeAt(1) <= 4 &&
      A->dataType() == DataType::FLOAT32 && B->dataType() == DataType::FLOAT32 && C->dataType() == DataType::FLOAT32 &&
      alpha == 1.0 && beta == 0.0 && A->buffer() != C->buffer() && B->buffer() != C->buffer() &&
      hasAvx2F16cFmaNxN && sd::env_isEnableBlas() &&
      !BlasHelper::getInstance().delegationOff()) {
    const sd::LongType M = A->sizeAt(1);
    const sd::LongType K = A->sizeAt(2);
    const sd::LongType N = B->sizeAt(1);
    if (K == B->sizeAt(0) && C->sizeAt(1) == M && C->sizeAt(2) == N && K >= 1 && N >= 1) {
      const bool aKContig = (K == 1 || A->strideAt(2) == 1);
      const bool cNContig = (N == 1 || C->strideAt(2) == 1);
      const bool bNContig = (N == 1 || B->strideAt(1) == 1);
      const bool bKContig = (!bNContig && (K == 1 || B->strideAt(0) == 1));
      if (aKContig && cNContig && (bNContig || bKContig)) {
        const sd::LongType aRowStride = (M > 1) ? A->strideAt(1) : K;
        const sd::LongType zmS = (M > 1) ? C->strideAt(1) : N;
        const sd::LongType ykS = (K > 1) ? B->strideAt(0) : N;
        const sd::LongType ynS = (N > 1) ? B->strideAt(1) : K;
        mmulF32SmallMRun_(A->bufferAsT<float>(), aRowStride, B->bufferAsT<float>(), bNContig, ykS, ynS,
                          C->bufferAsT<float>(), zmS, M, K, N);
        return C;
      }
    }
  }
#endif

  auto shapeToString = []( NDArray* arr) {
    std::string shape = "[";
    for (int i = 0; i < arr->rankOf(); ++i) {
      shape += std::to_string(arr->sizeAt(i));
      if (i < arr->rankOf() - 1) shape += ",";
    }
    shape += "]";
    return shape;
  };

  // input ranks validation
  if (aRank > bRank && bRank != 2) {
    std::string errorMessage = "MmulHelper::mmulNxN: rank of B array should be equal 2, but got " + std::to_string(bRank) +
                               "! A shape: " + shapeToString(A) + ", B shape: " + shapeToString(B);
    THROW_EXCEPTION(errorMessage.c_str());
  } else if (bRank > aRank && aRank != 2) {
    std::string errorMessage = "MmulHelper::mmulNxN: rank of A array should be equal 2, but got " + std::to_string(aRank) +
                               "! A shape: " + shapeToString(A) + ", B shape: " + shapeToString(B);
    THROW_EXCEPTION(errorMessage.c_str());
  } else if (aRank == bRank) {
    for (int i = 0; i < aRank - 2; ++i)
      if (A->sizeAt(i) != B->sizeAt(i)) {
        std::string errorMessage = "MmulHelper::mmulNxN: shapes of A and B arrays are not suitable for matrix multiplication! "
                                   "Mismatch at dimension " + std::to_string(i) + ": A[" + std::to_string(i) + "] = " +
                                   std::to_string(A->sizeAt(i)) + ", B[" + std::to_string(i) + "] = " + std::to_string(B->sizeAt(i)) +
                                   ". Full shapes: A " + shapeToString(A) + ", B " + shapeToString(B);
        THROW_EXCEPTION(errorMessage.c_str());
      }
  }

  if (A->sizeAt(-1) != B->sizeAt(-2)) {
    std::string errorMessage = "MmulHelper::mmulNxN: shapes of A and B arrays are not suitable for matrix multiplication! "
                               "A's last dimension (" + std::to_string(A->sizeAt(-1)) + ") must match B's second-to-last dimension (" +
                               std::to_string(B->sizeAt(-2)) + "). Full shapes: A " + shapeToString(A) + ", B " + shapeToString(B);
    THROW_EXCEPTION(errorMessage.c_str());
  }
  // validation of C array - build expected shape without allocation
  const sd::LongType maxRank = aRank > bRank ? aRank : bRank;
  std::vector<sd::LongType> cExpectedShape(maxRank);
  NDArray* sourceArr = aRank > bRank ? A : B;
  for (sd::LongType i = 0; i < maxRank; ++i) {
    cExpectedShape[i] = sourceArr->sizeAt(i);
  }
  cExpectedShape[maxRank - 2] = A->sizeAt(-2);
  cExpectedShape[maxRank - 1] = B->sizeAt(-1);

  if (C != nullptr) {
    if (!C->isSameShape(cExpectedShape)) {
      std::string errorMessage = "MmulHelper::mmulNxN: shape of C array is not suitable for AxB matrix multiplication! "
                                 "Expected shape: [";
      for (size_t i = 0; i < cExpectedShape.size(); ++i) {
        errorMessage += std::to_string(cExpectedShape[i]);
        if (i < cExpectedShape.size() - 1) errorMessage += ",";
      }
      errorMessage += "], but got: " + shapeToString(C) + ". A shape: " + shapeToString(A) + ", B shape: " + shapeToString(B);
      THROW_EXCEPTION(errorMessage.c_str());
    }
  } else {
    // Same output-type authority as mmulMxM and the CUDA mmulNxN: symmetric and wide enough
    // for both operands, never B's type alone.
    C = new NDArray(outOrder, cExpectedShape, ops::helpers::matmulOutputType(A->dataType(), B->dataType()),
                    A->getContext());
  }

  if (C->isEmpty()) return C;

  // batchedGemm is instantiated on one type for all three operands, so mixed storage computes
  // in the one type that narrows no operand (ops::helpers::mixedGemmComputeType), exactly as
  // mmulMxM, mmulMxV, dot and the CUDA mmulNxN do: cast each operand that differs, run into a
  // copy of C in that type (kept for beta), then assign back. Casting B to A's type instead
  // rounded a wider B (FLOAT32 x DOUBLE computed in FLOAT32).
  const auto aType = A->dataType();
  const auto bType = B->dataType();
  const auto cType = C->dataType();
  if (aType != bType || aType != cType) {
    const DataType computeType = ops::helpers::mixedGemmComputeType(aType, bType, cType);
    NDArray* computeA = aType == computeType ? A : A->cast(computeType);
    NDArray* computeB = bType == computeType ? B : B->cast(computeType);
    NDArray* computeC = cType == computeType ? C : C->cast(computeType);
    mmulNxN(computeA, computeB, computeC, alpha, beta, outOrder);
    if (computeC != C) {
      C->assign(computeC);
      delete computeC;
    }
    if (computeA != A) delete computeA;
    if (computeB != B) delete computeB;
    return C;
  }

  const sd::LongType cRank = C->rankOf();

  const sd::LongType aMaxis(aRank - 2), aKaxis(aRank - 1), bKaxis(bRank - 2), bNaxis(bRank - 1), cMaxis(cRank - 2),
      cNaxis(cRank - 1);

  std::vector<sd::LongType> *aBatchDims, *bBatchDims, *cBatchDims;
  if (aRank > 2) {
    sd::LongType aaxes[2];
    aaxes[0] = aMaxis;
    aaxes[1] = aKaxis;
    aBatchDims = ShapeUtils::evalDimsToExclude(aRank,2,aaxes);
  } else {
    aBatchDims = new std::vector<sd::LongType>();
  }
  if (bRank > 2) {
    sd::LongType baxes[2];
    baxes[0] = bKaxis;
    baxes[1] = bNaxis;
    bBatchDims = ShapeUtils::evalDimsToExclude(bRank, 2,baxes);
  } else {
    bBatchDims = new std::vector<sd::LongType>();
  }

  if (cRank > 2) {
    sd::LongType caxes[2];
    caxes[0] = cMaxis;
    caxes[1] = cNaxis;
    cBatchDims = ShapeUtils::evalDimsToExclude(cRank, 2,caxes);
  } else {
    cBatchDims = new std::vector<sd::LongType>();
  }

  BUILD_SINGLE_SELECTOR_THRICE(A->dataType(), batchedGemm,
                               (A, B, C, aBatchDims->data(), bBatchDims->data(), cBatchDims->data(), aMaxis, aKaxis,
                                   bKaxis, bNaxis, cMaxis
                                , cNaxis, alpha, beta),
                               SD_NUMERIC_TYPES);

  if(aBatchDims != nullptr)
    delete aBatchDims;
  if(bBatchDims != nullptr)
    delete bBatchDims;
  if(cBatchDims != nullptr)
    delete cBatchDims;

  return C;
}

//////////////////////////////////////////////////////////////////////////
// Strided batch GEMM - most efficient for contiguous batched data
// Uses cblas_sgemm_batch_strided/cblas_dgemm_batch_strided (MKL on CPU)
// Only handles simple row-major contiguous case for reliability
// Non-standard layouts fall through to tryBlasBatched/tryBlasPerBatch
//////////////////////////////////////////////////////////////////////////
bool MmulHelper::tryBlasStridedBatched(NDArray* A, NDArray* B, NDArray* C,
                                        double alpha, double beta,
                                        bool transA, bool transB) {
#if defined(HAVE_MKL)
  if (!Environment::getInstance().isEnableBlas()) {
    return false;
  }

  // Check if strided batch GEMM is available
  if (!BlasHelper::getInstance().hasStridedBatchGEMM()) {
    return false;
  }

  const int aRank = A->rankOf();
  const int bRank = B->rankOf();
  const int cRank = C->rankOf();

  // Only handle 3D tensors for simplicity (most common case)
  if (aRank != 3 || bRank != 3 || cRank != 3) {
    return false;
  }

  const auto xType = A->dataType();
  const auto yType = B->dataType();
  const auto zType = C->dataType();

  // Types must match
  if (xType != yType || yType != zType) {
    return false;
  }

  // Only float and double supported for strided batch
  if (xType != DataType::FLOAT32 && xType != DataType::DOUBLE) {
    return false;
  }

  // Validate buffers and reject aliasing
  if (A->buffer() == nullptr || B->buffer() == nullptr || C->buffer() == nullptr ||
      A->buffer() == C->buffer() || B->buffer() == C->buffer()) {
    return false;
  }

  // Get stored dimensions and derive logical (M, N, K) respecting transA / transB.
  const int batchSize = static_cast<int>(A->sizeAt(0));
  if (batchSize <= 0 || B->sizeAt(0) != batchSize || C->sizeAt(0) != batchSize) {
    return false;
  }
  const int aRows = static_cast<int>(A->sizeAt(1));
  const int aCols = static_cast<int>(A->sizeAt(2));
  const int bRows = static_cast<int>(B->sizeAt(1));
  const int bCols = static_cast<int>(B->sizeAt(2));

  const int M = transA ? aCols : aRows;
  const int K = transA ? aRows : aCols;
  const int K2 = transB ? bCols : bRows;
  const int N = transB ? bRows : bCols;

  // Validate dimensions
  if (M <= 0 || K <= 0 || N <= 0 || K != K2 || C->sizeAt(1) != M || C->sizeAt(2) != N) {
    return false;
  }

  // A K == 1 batch is a batch of outer products, which MKL stores without the +0 dot-product seed.
  // tryBlasBatched/tryBlasPerBatch reach BlasHelper's zero-seeded GEMM accessors instead.
  if (K == 1) {
    return false;
  }

  // Require strict row-major contiguous layout for all stored matrices
  const LongType expectedStrideA = static_cast<LongType>(aRows) * aCols;
  const LongType expectedStrideB = static_cast<LongType>(bRows) * bCols;
  const LongType expectedStrideC = static_cast<LongType>(M) * N;

  const bool aValid = (aCols == 1 || A->strideAt(2) == 1) && (aRows == 1 || A->strideAt(1) == aCols) &&
                      (batchSize == 1 || A->strideAt(0) == expectedStrideA);
  const bool bValid = (bCols == 1 || B->strideAt(2) == 1) && (bRows == 1 || B->strideAt(1) == bCols) &&
                      (batchSize == 1 || B->strideAt(0) == expectedStrideB);
  const bool cValid = (N == 1 || C->strideAt(2) == 1) && (M == 1 || C->strideAt(1) == N) &&
                      (batchSize == 1 || C->strideAt(0) == expectedStrideC);

  if (!aValid || !bValid || !cValid) {
    return false;
  }

  const CBLAS_TRANSPOSE cblasTransA = transA ? CblasTrans : CblasNoTrans;
  const CBLAS_TRANSPOSE cblasTransB = transB ? CblasTrans : CblasNoTrans;

  // Use MKL's strided batch GEMM
  auto blasLock = BlasHelper::getInstance().lockBlas();

  if (xType == DataType::FLOAT32) {
    sd::mkl::sgemmBatchStrided(
        CblasRowMajor, cblasTransA, cblasTransB,
        M, N, K,
        static_cast<float>(alpha),
        A->bufferAsT<float>(), aCols, static_cast<MKL_INT>(expectedStrideA),
        B->bufferAsT<float>(), bCols, static_cast<MKL_INT>(expectedStrideB),
        static_cast<float>(beta),
        C->bufferAsT<float>(), N, static_cast<MKL_INT>(expectedStrideC),
        batchSize);
  } else {
    sd::mkl::dgemmBatchStrided(
        CblasRowMajor, cblasTransA, cblasTransB,
        M, N, K,
        alpha,
        A->bufferAsT<double>(), aCols, static_cast<MKL_INT>(expectedStrideA),
        B->bufferAsT<double>(), bCols, static_cast<MKL_INT>(expectedStrideB),
        beta,
        C->bufferAsT<double>(), N, static_cast<MKL_INT>(expectedStrideC),
        batchSize);
  }

  return true;
#else
  // MKL not available - strided batch not supported here
  return false;
#endif
}

}  // namespace sd
