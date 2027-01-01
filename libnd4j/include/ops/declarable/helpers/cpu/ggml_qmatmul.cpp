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
// CPU implementation of ggml_qmatmul.
//
// Strategy: correctness-first.
//   For each output row n, decode one block of K/blockSize packed bytes into a
//   small stack-allocated float buffer, then dot it with the matching K elements
//   of the activation row.  samediff::Threads::parallel_tad over N.
//
// The block decode is the one ggml_dequantize uses (GgmlBlockDecodeTemplates.h), so the
// dequantize path is an exact reference for the decoded weights.
//
// The activation and output storages are template parameters <X, Z> dispatched over
// SD_FLOAT_TYPES; the arithmetic type is kernelspec::DoubleOrFloat32AccT<X, Z>.
//

#include <config.h>
#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_ggml_qmatmul)

#include <ops/declarable/helpers/ggml_qmatmul.h>
#include <ops/declarable/helpers/ggml_dequantize.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <graph/kernelspec/GgmlBlockDecodeTemplates.h>
#include <system/openmp_pragmas.h>
#include <execution/Threads.h>
#include <types/float16.h>
#include <types/bfloat16.h>
#include <helpers/ShapeUtils.h>
#include <helpers/MmulHelper.h>
#include <helpers/BlasHelper.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <array/NDArray.h>
#include <system/Environment.h>
#include <system/env_functions.h>
#if defined(HAVE_ONEDNN) && HAVE_ONEDNN
#include <dnnl.hpp>
#if DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_THREADPOOL
#include <dnnl_threadpool.hpp>
#endif
#endif

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#include <helpers/cpu/x86_cpu_features.h>
#include <immintrin.h>
#define SD_GGML_QMATMUL_X86_AVX2 1
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define SD_GGML_QMATMUL_ARM64_NEON 1
#endif

namespace sd {
namespace detail {
// Exported from MmulHelper.cpp: dispatches tasks on the self-parking cross-CCD spin pool.
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail

namespace ops {
namespace helpers {

namespace {

SD_INLINE float fp16BitsToF32Exact_(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exponent = (h >> 10) & 31u;
  const uint32_t mantissa = h & 1023u;
  if (exponent == 0) {
    const float value = static_cast<float>(mantissa) * 0x1p-24f;
    return sign ? -value : value;
  }
  uint32_t u = sign | ((exponent == 31u ? 255u : exponent + 112u) << 23) | (mantissa << 13);
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

SD_INLINE uint16_t readU16Le_(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

#if defined(SD_GGML_QMATMUL_X86_AVX2)
static bool ggmlHasAvx2_() {
  static const bool supported = __builtin_cpu_supports("avx2");
  return supported;
}

static bool ggmlHasAvx2Fma_() {
  static const bool supported = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  return supported;
}

static bool ggmlHasAvx2F16c_() {
  static const bool supported = __builtin_cpu_supports("avx2") && sd::cpuSupportsF16c();
  return supported;
}

// Prevent GCC/Clang from contracting weight-decode mul+add/sub into FMA inside target("avx2,fma") functions,
// keeping weight dequantization 0-ULP bit-exact with GgmlBlockDecodeTemplates.h.
static __attribute__((target("avx2"))) SD_INLINE __m256 noContractMulPs_(__m256 a, __m256 b) {
  __m256 p = _mm256_mul_ps(a, b);
  asm("" : "+x"(p));
  return p;
}

static __attribute__((target("avx2,fma"))) SD_INLINE float hsum256_(__m256 s) {
  __m128 lo = _mm256_castps256_ps128(s);
  __m128 hi = _mm256_extractf128_ps(s, 1);
  __m128 v = _mm_add_ps(lo, hi);
  v = _mm_add_ps(v, _mm_movehl_ps(v, v));
  v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));
  return _mm_cvtss_f32(v);
}

static __attribute__((target("avx2,f16c"))) void convertF16ToF32Avx2_(const uint16_t* src, float* dst, sd::LongType n) {
  sd::LongType i = 0;
  for (; i + 16 <= n; i += 16) {
    __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    __m128i h1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 8));
    _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h0));
    _mm256_storeu_ps(dst + i + 8, _mm256_cvtph_ps(h1));
  }
  for (; i + 8 <= n; i += 8) {
    __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h0));
  }
  for (; i < n; ++i) {
    dst[i] = fp16BitsToF32Exact_(src[i]);
  }
}

static __attribute__((target("avx2"))) void convertBf16ToF32Avx2_(const uint16_t* src, float* dst, sd::LongType n) {
  sd::LongType i = 0;
  for (; i + 16 <= n; i += 16) {
    __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 8));
    _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16)));
    _mm256_storeu_ps(dst + i + 8, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b1), 16)));
  }
  for (; i + 8 <= n; i += 8) {
    __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16)));
  }
  for (; i < n; ++i) {
    uint32_t u = static_cast<uint32_t>(src[i]) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    dst[i] = f;
  }
}

// Strict non-FMA AVX2 decoders: exact 0-ULP match with kernelspec::ggml::decode (no mul-add contraction).
static __attribute__((target("avx2"))) void dequantQ4_0Avx2_(const uint8_t* block, float* dst) {
  const __m256 vd = _mm256_set1_ps(fp16BitsToF32Exact_(readU16Le_(block)));
  const uint8_t* qs = block + 2;
  const __m128i maskLow = _mm_set1_epi8(0x0F);
  const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
  const __m128i lo = _mm_sub_epi8(_mm_and_si128(raw, maskLow), _mm_set1_epi8(8));
  const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), maskLow), _mm_set1_epi8(8));
  _mm256_storeu_ps(dst + 0, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo))));
  _mm256_storeu_ps(dst + 8, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)))));
  _mm256_storeu_ps(dst + 16, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi))));
  _mm256_storeu_ps(dst + 24, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)))));
}

static __attribute__((target("avx2"))) void dequantQ4_1Avx2_(const uint8_t* block, float* dst) {
  const __m256 vd = _mm256_set1_ps(fp16BitsToF32Exact_(readU16Le_(block)));
  const __m256 vm = _mm256_set1_ps(fp16BitsToF32Exact_(readU16Le_(block + 2)));
  const uint8_t* qs = block + 4;
  const __m128i maskLow = _mm_set1_epi8(0x0F);
  const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
  const __m128i lo = _mm_and_si128(raw, maskLow);
  const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), maskLow);
  _mm256_storeu_ps(dst + 0, _mm256_add_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo))), vm));
  _mm256_storeu_ps(dst + 8, _mm256_add_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)))), vm));
  _mm256_storeu_ps(dst + 16, _mm256_add_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi))), vm));
  _mm256_storeu_ps(dst + 24, _mm256_add_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)))), vm));
}

static __attribute__((target("avx2"))) void dequantQ8_0Avx2_(const uint8_t* block, float* dst) {
  const __m256 vd = _mm256_set1_ps(fp16BitsToF32Exact_(readU16Le_(block)));
  const uint8_t* qs = block + 2;
  const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
  const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 16));
  _mm256_storeu_ps(dst + 0, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(r0))));
  _mm256_storeu_ps(dst + 8, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(r0, 8)))));
  _mm256_storeu_ps(dst + 16, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(r1))));
  _mm256_storeu_ps(dst + 24, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(r1, 8)))));
}

static __attribute__((target("avx2"))) void dequantQ4_KAvx2_(const uint8_t* block, float* dst) {
  const float d = fp16BitsToF32Exact_(readU16Le_(block));
  const float dmin = fp16BitsToF32Exact_(readU16Le_(block + 2));
  const uint8_t* scales = block + 4;
  const uint8_t* qs = block + 16;
  const __m128i maskLow = _mm_set1_epi8(0x0F);

  for (int pair = 0; pair < 4; ++pair) {
    const int s0 = pair * 2;
    const int s1 = s0 + 1;
    int sc0, mn0, sc1, mn1;
    if (s0 < 4) {
      sc0 = scales[s0] & 63;
      mn0 = scales[4 + s0] & 63;
      sc1 = scales[s1] & 63;
      mn1 = scales[4 + s1] & 63;
    } else {
      sc0 = (scales[8 + (s0 - 4)] & 15) | ((scales[s0 - 4] >> 6) << 4);
      mn0 = (scales[8 + (s0 - 4)] >> 4) | ((scales[4 + (s0 - 4)] >> 6) << 4);
      sc1 = (scales[8 + (s1 - 4)] & 15) | ((scales[s1 - 4] >> 6) << 4);
      mn1 = (scales[8 + (s1 - 4)] >> 4) | ((scales[4 + (s1 - 4)] >> 6) << 4);
    }
    // Separate IEEE-754 mul then sub (no FMA contraction) matches GgmlBlockDecodeTemplates.h bit-for-bit.
    const __m256 vd0 = _mm256_set1_ps(d * static_cast<float>(sc0));
    const __m256 vm0 = _mm256_set1_ps(dmin * static_cast<float>(mn0));
    const __m256 vd1 = _mm256_set1_ps(d * static_cast<float>(sc1));
    const __m256 vm1 = _mm256_set1_ps(dmin * static_cast<float>(mn1));

    const uint8_t* qp = qs + pair * 32;
    float* out0 = dst + pair * 64;
    float* out1 = out0 + 32;
    for (int off = 0; off < 32; off += 16) {
      const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp + off));
      const __m128i lo = _mm_and_si128(raw, maskLow);
      const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), maskLow);
      _mm256_storeu_ps(out0 + off + 0, _mm256_sub_ps(_mm256_mul_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo))), vm0));
      _mm256_storeu_ps(out0 + off + 8, _mm256_sub_ps(_mm256_mul_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)))), vm0));
      _mm256_storeu_ps(out1 + off + 0, _mm256_sub_ps(_mm256_mul_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi))), vm1));
      _mm256_storeu_ps(out1 + off + 8, _mm256_sub_ps(_mm256_mul_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)))), vm1));
    }
  }
}

static __attribute__((target("avx2"))) void dequantQ5_KAvx2_(const uint8_t* block, float* dst) {
  const float d = fp16BitsToF32Exact_(readU16Le_(block));
  const float dmin = fp16BitsToF32Exact_(readU16Le_(block + 2));
  const uint8_t* scales = block + 4;
  const uint8_t* qh = block + 16;
  const uint8_t* qs = block + 48;
  const __m128i maskLow = _mm_set1_epi8(0x0F);

  for (int pair = 0; pair < 4; ++pair) {
    const int s0 = pair * 2;
    const int s1 = s0 + 1;
    int sc0, mn0, sc1, mn1;
    if (s0 < 4) {
      sc0 = scales[s0] & 63;
      mn0 = scales[4 + s0] & 63;
      sc1 = scales[s1] & 63;
      mn1 = scales[4 + s1] & 63;
    } else {
      sc0 = (scales[8 + (s0 - 4)] & 15) | ((scales[s0 - 4] >> 6) << 4);
      mn0 = (scales[8 + (s0 - 4)] >> 4) | ((scales[4 + (s0 - 4)] >> 6) << 4);
      sc1 = (scales[8 + (s1 - 4)] & 15) | ((scales[s1 - 4] >> 6) << 4);
      mn1 = (scales[8 + (s1 - 4)] >> 4) | ((scales[4 + (s1 - 4)] >> 6) << 4);
    }
    const __m256 vd0 = _mm256_set1_ps(d * static_cast<float>(sc0));
    const __m256 vm0 = _mm256_set1_ps(dmin * static_cast<float>(mn0));
    const __m256 vd1 = _mm256_set1_ps(d * static_cast<float>(sc1));
    const __m256 vm1 = _mm256_set1_ps(dmin * static_cast<float>(mn1));
    const __m128i bit0 = _mm_set1_epi8(static_cast<char>(1 << s0));
    const __m128i bit1 = _mm_set1_epi8(static_cast<char>(1 << s1));
    const __m128i sixteen = _mm_set1_epi8(16);

    const uint8_t* qp = qs + pair * 32;
    float* out0 = dst + pair * 64;
    float* out1 = out0 + 32;
    for (int off = 0; off < 32; off += 16) {
      const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp + off));
      const __m128i hraw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + off));
      const __m128i h0 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hraw, bit0), bit0), sixteen);
      const __m128i h1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hraw, bit1), bit1), sixteen);
      const __m128i lo = _mm_or_si128(_mm_and_si128(raw, maskLow), h0);
      const __m128i hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw, 4), maskLow), h1);
      _mm256_storeu_ps(out0 + off + 0, _mm256_sub_ps(_mm256_mul_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo))), vm0));
      _mm256_storeu_ps(out0 + off + 8, _mm256_sub_ps(_mm256_mul_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)))), vm0));
      _mm256_storeu_ps(out1 + off + 0, _mm256_sub_ps(_mm256_mul_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi))), vm1));
      _mm256_storeu_ps(out1 + off + 8, _mm256_sub_ps(_mm256_mul_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)))), vm1));
    }
  }
}

static __attribute__((target("avx2"))) void dequantQ6_KAvx2_(const uint8_t* block, float* dst) {
  const uint8_t* ql = block;
  const uint8_t* qh = block + 128;
  const int8_t* sc = reinterpret_cast<const int8_t*>(block + 192);
  const float d = fp16BitsToF32Exact_(readU16Le_(block + 208));
  const __m128i mask4 = _mm_set1_epi8(0x0F);
  const __m128i mask2 = _mm_set1_epi8(0x03);
  const __m128i bias32 = _mm_set1_epi8(32);

  for (int half = 0; half < 2; ++half) {
    const uint8_t* qlH = ql + half * 64;
    const uint8_t* qhH = qh + half * 32;
    const int8_t* scH = sc + half * 8;
    float* outH = dst + half * 128;

    for (int off = 0; off < 32; off += 16) {
      const int sg = off >> 4;  // 0 or 1
      const __m128i ql0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qlH + off));
      const __m128i ql1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qlH + 32 + off));
      const __m128i qhV = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qhH + off));

      const __m128i q0 = _mm_sub_epi8(
          _mm_or_si128(_mm_and_si128(ql0, mask4), _mm_slli_epi16(_mm_and_si128(qhV, mask2), 4)), bias32);
      const __m128i q1 = _mm_sub_epi8(
          _mm_or_si128(_mm_and_si128(ql1, mask4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhV, 2), mask2), 4)), bias32);
      const __m128i q2 = _mm_sub_epi8(
          _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), mask4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhV, 4), mask2), 4)), bias32);
      const __m128i q3 = _mm_sub_epi8(
          _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), mask4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhV, 6), mask2), 4)), bias32);

      const __m256 vd0 = _mm256_set1_ps(d * static_cast<float>(scH[0 + sg]));
      const __m256 vd1 = _mm256_set1_ps(d * static_cast<float>(scH[2 + sg]));
      const __m256 vd2 = _mm256_set1_ps(d * static_cast<float>(scH[4 + sg]));
      const __m256 vd3 = _mm256_set1_ps(d * static_cast<float>(scH[6 + sg]));

      _mm256_storeu_ps(outH + 0 + off + 0, _mm256_mul_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0))));
      _mm256_storeu_ps(outH + 0 + off + 8, _mm256_mul_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8)))));
      _mm256_storeu_ps(outH + 32 + off + 0, _mm256_mul_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1))));
      _mm256_storeu_ps(outH + 32 + off + 8, _mm256_mul_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)))));
      _mm256_storeu_ps(outH + 64 + off + 0, _mm256_mul_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q2))));
      _mm256_storeu_ps(outH + 64 + off + 8, _mm256_mul_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q2, 8)))));
      _mm256_storeu_ps(outH + 96 + off + 0, _mm256_mul_ps(vd3, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q3))));
      _mm256_storeu_ps(outH + 96 + off + 8, _mm256_mul_ps(vd3, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q3, 8)))));
    }
  }
}

// 2-accumulator AVX2+FMA dot product: matches dotF32Avx2x4_'s exact reduction order so every activation row
// produces bit-identical results regardless of M (whether in a 4-row group or a remainder / small-M call).
static __attribute__((target("avx2,fma"))) float dotF32Avx2_(const float* a, const float* b, int n) {
  __m256 ra = _mm256_setzero_ps();
  __m256 rb = _mm256_setzero_ps();
  for (int i = 0; i < n; i += 16) {
    ra = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 0), _mm256_loadu_ps(b + i + 0), ra);
    rb = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), rb);
  }
  return hsum256_(_mm256_add_ps(ra, rb));
}

// 4-row unrolled AVX2+FMA dot product: loads wBlock ONCE per 4 activation rows (4x lower wBlock L1 load traffic).
static __attribute__((target("avx2,fma"))) void dotF32Avx2x4_(
    const float* a0, const float* a1, const float* a2, const float* a3,
    const float* w, int n, float& out0, float& out1, float& out2, float& out3) {
  __m256 r0a = _mm256_setzero_ps(), r0b = _mm256_setzero_ps();
  __m256 r1a = _mm256_setzero_ps(), r1b = _mm256_setzero_ps();
  __m256 r2a = _mm256_setzero_ps(), r2b = _mm256_setzero_ps();
  __m256 r3a = _mm256_setzero_ps(), r3b = _mm256_setzero_ps();
  for (int i = 0; i < n; i += 16) {
    const __m256 w0 = _mm256_loadu_ps(w + i + 0);
    const __m256 w1 = _mm256_loadu_ps(w + i + 8);
    r0a = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + i + 0), w0, r0a);
    r0b = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + i + 8), w1, r0b);
    r1a = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + i + 0), w0, r1a);
    r1b = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + i + 8), w1, r1b);
    r2a = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + i + 0), w0, r2a);
    r2b = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + i + 8), w1, r2b);
    r3a = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + i + 0), w0, r3a);
    r3b = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + i + 8), w1, r3b);
  }
  out0 += hsum256_(_mm256_add_ps(r0a, r0b));
  out1 += hsum256_(_mm256_add_ps(r1a, r1b));
  out2 += hsum256_(_mm256_add_ps(r2a, r2b));
  out3 += hsum256_(_mm256_add_ps(r3a, r3b));
}

// ─── Fused register-accumulating AVX2+FMA dequant-dot kernels for M == 1 ─────
// Eliminates wBlock[256] stack store/reload and per-block horizontal reductions;
// 2-row unrolled variants load activation vectors ONCE per 2 weight rows.

static __attribute__((target("avx2,fma"))) float dotQ4_0SingleAvx2Fma_(
    const float* act, const uint8_t* wRow, sd::LongType numBlocks) {
  const __m128i maskLow = _mm_set1_epi8(0x0F);
  const __m128i bias8 = _mm_set1_epi8(8);
  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
  __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const uint8_t* blk = wRow + b * 18;
    const float* a = act + b * 32;
    const __m256 vd = _mm256_set1_ps(fp16BitsToF32Exact_(readU16Le_(blk)));
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
    const __m128i lo = _mm_sub_epi8(_mm_and_si128(raw, maskLow), bias8);
    const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), maskLow), bias8);
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 0), _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo))), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 8), _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)))), s1);
    s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 16), _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi))), s2);
    s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 24), _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)))), s3);
  }
  return hsum256_(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
}

static __attribute__((target("avx2,fma"))) void dotQ4_0PairAvx2Fma_(
    const float* act, const uint8_t* wRow0, const uint8_t* wRow1, sd::LongType numBlocks,
    float& out0, float& out1) {
  const __m128i maskLow = _mm_set1_epi8(0x0F);
  const __m128i bias8 = _mm_set1_epi8(8);
  __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
  __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
  __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
  __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const uint8_t* blk0 = wRow0 + b * 18;
    const uint8_t* blk1 = wRow1 + b * 18;
    const float* a = act + b * 32;
    const __m256 va0 = _mm256_loadu_ps(a + 0);
    const __m256 va1 = _mm256_loadu_ps(a + 8);
    const __m256 va2 = _mm256_loadu_ps(a + 16);
    const __m256 va3 = _mm256_loadu_ps(a + 24);
    {
      const __m256 vd = _mm256_set1_ps(fp16BitsToF32Exact_(readU16Le_(blk0)));
      const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0 + 2));
      const __m128i lo = _mm_sub_epi8(_mm_and_si128(raw, maskLow), bias8);
      const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), maskLow), bias8);
      a0 = _mm256_fmadd_ps(va0, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo))), a0);
      a1 = _mm256_fmadd_ps(va1, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)))), a1);
      a2 = _mm256_fmadd_ps(va2, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi))), a2);
      a3 = _mm256_fmadd_ps(va3, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)))), a3);
    }
    {
      const __m256 vd = _mm256_set1_ps(fp16BitsToF32Exact_(readU16Le_(blk1)));
      const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk1 + 2));
      const __m128i lo = _mm_sub_epi8(_mm_and_si128(raw, maskLow), bias8);
      const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), maskLow), bias8);
      b0 = _mm256_fmadd_ps(va0, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo))), b0);
      b1 = _mm256_fmadd_ps(va1, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)))), b1);
      b2 = _mm256_fmadd_ps(va2, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi))), b2);
      b3 = _mm256_fmadd_ps(va3, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)))), b3);
    }
  }
  out0 = hsum256_(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
  out1 = hsum256_(_mm256_add_ps(_mm256_add_ps(b0, b1), _mm256_add_ps(b2, b3)));
}

static __attribute__((target("avx2,fma"))) float dotQ4_1SingleAvx2Fma_(
    const float* act, const uint8_t* wRow, sd::LongType numBlocks) {
  const __m128i maskLow = _mm_set1_epi8(0x0F);
  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
  __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const uint8_t* blk = wRow + b * 20;
    const float* a = act + b * 32;
    const __m256 vd = _mm256_set1_ps(fp16BitsToF32Exact_(readU16Le_(blk)));
    const __m256 vm = _mm256_set1_ps(fp16BitsToF32Exact_(readU16Le_(blk + 2)));
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 4));
    const __m128i lo = _mm_and_si128(raw, maskLow);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), maskLow);
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 0), _mm256_add_ps(noContractMulPs_(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo))), vm), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 8), _mm256_add_ps(noContractMulPs_(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)))), vm), s1);
    s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 16), _mm256_add_ps(noContractMulPs_(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi))), vm), s2);
    s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 24), _mm256_add_ps(noContractMulPs_(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)))), vm), s3);
  }
  return hsum256_(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
}

static __attribute__((target("avx2,fma"))) void dotQ4_1PairAvx2Fma_(
    const float* act, const uint8_t* wRow0, const uint8_t* wRow1, sd::LongType numBlocks,
    float& out0, float& out1) {
  const __m128i maskLow = _mm_set1_epi8(0x0F);
  __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
  __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
  __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
  __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const uint8_t* blk0 = wRow0 + b * 20;
    const uint8_t* blk1 = wRow1 + b * 20;
    const float* a = act + b * 32;
    const __m256 va0 = _mm256_loadu_ps(a + 0);
    const __m256 va1 = _mm256_loadu_ps(a + 8);
    const __m256 va2 = _mm256_loadu_ps(a + 16);
    const __m256 va3 = _mm256_loadu_ps(a + 24);
    {
      const __m256 vd = _mm256_set1_ps(fp16BitsToF32Exact_(readU16Le_(blk0)));
      const __m256 vm = _mm256_set1_ps(fp16BitsToF32Exact_(readU16Le_(blk0 + 2)));
      const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0 + 4));
      const __m128i lo = _mm_and_si128(raw, maskLow);
      const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), maskLow);
      a0 = _mm256_fmadd_ps(va0, _mm256_add_ps(noContractMulPs_(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo))), vm), a0);
      a1 = _mm256_fmadd_ps(va1, _mm256_add_ps(noContractMulPs_(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)))), vm), a1);
      a2 = _mm256_fmadd_ps(va2, _mm256_add_ps(noContractMulPs_(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi))), vm), a2);
      a3 = _mm256_fmadd_ps(va3, _mm256_add_ps(noContractMulPs_(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)))), vm), a3);
    }
    {
      const __m256 vd = _mm256_set1_ps(fp16BitsToF32Exact_(readU16Le_(blk1)));
      const __m256 vm = _mm256_set1_ps(fp16BitsToF32Exact_(readU16Le_(blk1 + 2)));
      const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk1 + 4));
      const __m128i lo = _mm_and_si128(raw, maskLow);
      const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), maskLow);
      b0 = _mm256_fmadd_ps(va0, _mm256_add_ps(noContractMulPs_(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo))), vm), b0);
      b1 = _mm256_fmadd_ps(va1, _mm256_add_ps(noContractMulPs_(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)))), vm), b1);
      b2 = _mm256_fmadd_ps(va2, _mm256_add_ps(noContractMulPs_(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi))), vm), b2);
      b3 = _mm256_fmadd_ps(va3, _mm256_add_ps(noContractMulPs_(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)))), vm), b3);
    }
  }
  out0 = hsum256_(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
  out1 = hsum256_(_mm256_add_ps(_mm256_add_ps(b0, b1), _mm256_add_ps(b2, b3)));
}

static __attribute__((target("avx2,fma"))) float dotQ8_0SingleAvx2Fma_(
    const float* act, const uint8_t* wRow, sd::LongType numBlocks) {
  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
  __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const uint8_t* blk = wRow + b * 34;
    const float* a = act + b * 32;
    const __m256 vd = _mm256_set1_ps(fp16BitsToF32Exact_(readU16Le_(blk)));
    const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
    const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 18));
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 0), _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(r0))), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 8), _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(r0, 8)))), s1);
    s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 16), _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(r1))), s2);
    s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 24), _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(r1, 8)))), s3);
  }
  return hsum256_(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
}

static __attribute__((target("avx2,fma"))) void dotQ8_0PairAvx2Fma_(
    const float* act, const uint8_t* wRow0, const uint8_t* wRow1, sd::LongType numBlocks,
    float& out0, float& out1) {
  __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
  __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
  __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
  __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const uint8_t* blk0 = wRow0 + b * 34;
    const uint8_t* blk1 = wRow1 + b * 34;
    const float* a = act + b * 32;
    const __m256 va0 = _mm256_loadu_ps(a + 0);
    const __m256 va1 = _mm256_loadu_ps(a + 8);
    const __m256 va2 = _mm256_loadu_ps(a + 16);
    const __m256 va3 = _mm256_loadu_ps(a + 24);
    {
      const __m256 vd = _mm256_set1_ps(fp16BitsToF32Exact_(readU16Le_(blk0)));
      const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0 + 2));
      const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0 + 18));
      a0 = _mm256_fmadd_ps(va0, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(r0))), a0);
      a1 = _mm256_fmadd_ps(va1, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(r0, 8)))), a1);
      a2 = _mm256_fmadd_ps(va2, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(r1))), a2);
      a3 = _mm256_fmadd_ps(va3, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(r1, 8)))), a3);
    }
    {
      const __m256 vd = _mm256_set1_ps(fp16BitsToF32Exact_(readU16Le_(blk1)));
      const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk1 + 2));
      const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk1 + 18));
      b0 = _mm256_fmadd_ps(va0, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(r0))), b0);
      b1 = _mm256_fmadd_ps(va1, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(r0, 8)))), b1);
      b2 = _mm256_fmadd_ps(va2, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(r1))), b2);
      b3 = _mm256_fmadd_ps(va3, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(r1, 8)))), b3);
    }
  }
  out0 = hsum256_(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
  out1 = hsum256_(_mm256_add_ps(_mm256_add_ps(b0, b1), _mm256_add_ps(b2, b3)));
}

static __attribute__((target("avx2,fma"))) void decodeKScalesPair_(
    const uint8_t* scales, int pair, int& sc0, int& mn0, int& sc1, int& mn1) {
  const int s0 = pair * 2;
  const int s1 = s0 + 1;
  if (s0 < 4) {
    sc0 = scales[s0] & 63;
    mn0 = scales[4 + s0] & 63;
    sc1 = scales[s1] & 63;
    mn1 = scales[4 + s1] & 63;
  } else {
    sc0 = (scales[8 + (s0 - 4)] & 15) | ((scales[s0 - 4] >> 6) << 4);
    mn0 = (scales[8 + (s0 - 4)] >> 4) | ((scales[4 + (s0 - 4)] >> 6) << 4);
    sc1 = (scales[8 + (s1 - 4)] & 15) | ((scales[s1 - 4] >> 6) << 4);
    mn1 = (scales[8 + (s1 - 4)] >> 4) | ((scales[4 + (s1 - 4)] >> 6) << 4);
  }
}

static __attribute__((target("avx2,fma"))) float dotQ4_KSingleAvx2Fma_(
    const float* act, const uint8_t* wRow, sd::LongType numBlocks) {
  const __m128i maskLow = _mm_set1_epi8(0x0F);
  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const uint8_t* blk = wRow + b * 144;
    const float* aBlk = act + b * 256;
    const float d = fp16BitsToF32Exact_(readU16Le_(blk));
    const float dmin = fp16BitsToF32Exact_(readU16Le_(blk + 2));
    const uint8_t* scales = blk + 4;
    const uint8_t* qs = blk + 16;
    for (int pair = 0; pair < 4; ++pair) {
      int sc0, mn0, sc1, mn1;
      decodeKScalesPair_(scales, pair, sc0, mn0, sc1, mn1);
      const __m256 vd0 = _mm256_set1_ps(d * static_cast<float>(sc0));
      const __m256 vm0 = _mm256_set1_ps(dmin * static_cast<float>(mn0));
      const __m256 vd1 = _mm256_set1_ps(d * static_cast<float>(sc1));
      const __m256 vm1 = _mm256_set1_ps(dmin * static_cast<float>(mn1));
      const uint8_t* qp = qs + pair * 32;
      const float* a0 = aBlk + pair * 64;
      const float* a1 = a0 + 32;
      for (int off = 0; off < 32; off += 16) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp + off));
        const __m128i lo = _mm_and_si128(raw, maskLow);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), maskLow);
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + off + 0), _mm256_sub_ps(noContractMulPs_(vd0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo))), vm0), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + off + 8), _mm256_sub_ps(noContractMulPs_(vd0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)))), vm0), s1);
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + off + 0), _mm256_sub_ps(noContractMulPs_(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi))), vm1), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + off + 8), _mm256_sub_ps(noContractMulPs_(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)))), vm1), s1);
      }
    }
  }
  return hsum256_(_mm256_add_ps(s0, s1));
}

static __attribute__((target("avx2,fma"))) void dotQ4_KPairAvx2Fma_(
    const float* act, const uint8_t* wRow0, const uint8_t* wRow1, sd::LongType numBlocks,
    float& out0, float& out1) {
  const __m128i maskLow = _mm_set1_epi8(0x0F);
  __m256 r0a = _mm256_setzero_ps(), r0b = _mm256_setzero_ps();
  __m256 r1a = _mm256_setzero_ps(), r1b = _mm256_setzero_ps();
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const uint8_t* blk0 = wRow0 + b * 144;
    const uint8_t* blk1 = wRow1 + b * 144;
    const float* aBlk = act + b * 256;
    const float dA = fp16BitsToF32Exact_(readU16Le_(blk0));
    const float dmA = fp16BitsToF32Exact_(readU16Le_(blk0 + 2));
    const float dB = fp16BitsToF32Exact_(readU16Le_(blk1));
    const float dmB = fp16BitsToF32Exact_(readU16Le_(blk1 + 2));
    const uint8_t* scalesA = blk0 + 4;
    const uint8_t* scalesB = blk1 + 4;
    const uint8_t* qsA = blk0 + 16;
    const uint8_t* qsB = blk1 + 16;
    for (int pair = 0; pair < 4; ++pair) {
      int scA0, mnA0, scA1, mnA1, scB0, mnB0, scB1, mnB1;
      decodeKScalesPair_(scalesA, pair, scA0, mnA0, scA1, mnA1);
      decodeKScalesPair_(scalesB, pair, scB0, mnB0, scB1, mnB1);
      const __m256 vdA0 = _mm256_set1_ps(dA * static_cast<float>(scA0));
      const __m256 vmA0 = _mm256_set1_ps(dmA * static_cast<float>(mnA0));
      const __m256 vdA1 = _mm256_set1_ps(dA * static_cast<float>(scA1));
      const __m256 vmA1 = _mm256_set1_ps(dmA * static_cast<float>(mnA1));
      const __m256 vdB0 = _mm256_set1_ps(dB * static_cast<float>(scB0));
      const __m256 vmB0 = _mm256_set1_ps(dmB * static_cast<float>(mnB0));
      const __m256 vdB1 = _mm256_set1_ps(dB * static_cast<float>(scB1));
      const __m256 vmB1 = _mm256_set1_ps(dmB * static_cast<float>(mnB1));
      const uint8_t* qpA = qsA + pair * 32;
      const uint8_t* qpB = qsB + pair * 32;
      const float* a0 = aBlk + pair * 64;
      const float* a1 = a0 + 32;
      for (int off = 0; off < 32; off += 16) {
        const __m256 va00 = _mm256_loadu_ps(a0 + off + 0);
        const __m256 va08 = _mm256_loadu_ps(a0 + off + 8);
        const __m256 va10 = _mm256_loadu_ps(a1 + off + 0);
        const __m256 va18 = _mm256_loadu_ps(a1 + off + 8);
        {
          const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qpA + off));
          const __m128i lo = _mm_and_si128(raw, maskLow);
          const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), maskLow);
          r0a = _mm256_fmadd_ps(va00, _mm256_sub_ps(noContractMulPs_(vdA0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo))), vmA0), r0a);
          r0b = _mm256_fmadd_ps(va08, _mm256_sub_ps(noContractMulPs_(vdA0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)))), vmA0), r0b);
          r0a = _mm256_fmadd_ps(va10, _mm256_sub_ps(noContractMulPs_(vdA1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi))), vmA1), r0a);
          r0b = _mm256_fmadd_ps(va18, _mm256_sub_ps(noContractMulPs_(vdA1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)))), vmA1), r0b);
        }
        {
          const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qpB + off));
          const __m128i lo = _mm_and_si128(raw, maskLow);
          const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), maskLow);
          r1a = _mm256_fmadd_ps(va00, _mm256_sub_ps(noContractMulPs_(vdB0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo))), vmB0), r1a);
          r1b = _mm256_fmadd_ps(va08, _mm256_sub_ps(noContractMulPs_(vdB0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)))), vmB0), r1b);
          r1a = _mm256_fmadd_ps(va10, _mm256_sub_ps(noContractMulPs_(vdB1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi))), vmB1), r1a);
          r1b = _mm256_fmadd_ps(va18, _mm256_sub_ps(noContractMulPs_(vdB1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)))), vmB1), r1b);
        }
      }
    }
  }
  out0 = hsum256_(_mm256_add_ps(r0a, r0b));
  out1 = hsum256_(_mm256_add_ps(r1a, r1b));
}

static __attribute__((target("avx2,fma"))) float dotQ5_KSingleAvx2Fma_(
    const float* act, const uint8_t* wRow, sd::LongType numBlocks) {
  const __m128i maskLow = _mm_set1_epi8(0x0F);
  const __m128i sixteen = _mm_set1_epi8(16);
  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const uint8_t* blk = wRow + b * 176;
    const float* aBlk = act + b * 256;
    const float d = fp16BitsToF32Exact_(readU16Le_(blk));
    const float dmin = fp16BitsToF32Exact_(readU16Le_(blk + 2));
    const uint8_t* scales = blk + 4;
    const uint8_t* qh = blk + 16;
    const uint8_t* qs = blk + 48;
    for (int pair = 0; pair < 4; ++pair) {
      int sc0, mn0, sc1, mn1;
      decodeKScalesPair_(scales, pair, sc0, mn0, sc1, mn1);
      const __m256 vd0 = _mm256_set1_ps(d * static_cast<float>(sc0));
      const __m256 vm0 = _mm256_set1_ps(dmin * static_cast<float>(mn0));
      const __m256 vd1 = _mm256_set1_ps(d * static_cast<float>(sc1));
      const __m256 vm1 = _mm256_set1_ps(dmin * static_cast<float>(mn1));
      const __m128i bit0 = _mm_set1_epi8(static_cast<char>(1 << (2 * pair)));
      const __m128i bit1 = _mm_set1_epi8(static_cast<char>(1 << (2 * pair + 1)));
      const uint8_t* qp = qs + pair * 32;
      const float* a0 = aBlk + pair * 64;
      const float* a1 = a0 + 32;
      for (int off = 0; off < 32; off += 16) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp + off));
        const __m128i hraw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + off));
        const __m128i h0 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hraw, bit0), bit0), sixteen);
        const __m128i h1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hraw, bit1), bit1), sixteen);
        const __m128i lo = _mm_or_si128(_mm_and_si128(raw, maskLow), h0);
        const __m128i hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw, 4), maskLow), h1);
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + off + 0), _mm256_sub_ps(noContractMulPs_(vd0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo))), vm0), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + off + 8), _mm256_sub_ps(noContractMulPs_(vd0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)))), vm0), s1);
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + off + 0), _mm256_sub_ps(noContractMulPs_(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi))), vm1), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + off + 8), _mm256_sub_ps(noContractMulPs_(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)))), vm1), s1);
      }
    }
  }
  return hsum256_(_mm256_add_ps(s0, s1));
}

static __attribute__((target("avx2,fma"))) void dotQ5_KPairAvx2Fma_(
    const float* act, const uint8_t* wRow0, const uint8_t* wRow1, sd::LongType numBlocks,
    float& out0, float& out1) {
  const __m128i maskLow = _mm_set1_epi8(0x0F);
  const __m128i sixteen = _mm_set1_epi8(16);
  __m256 r0a = _mm256_setzero_ps(), r0b = _mm256_setzero_ps();
  __m256 r1a = _mm256_setzero_ps(), r1b = _mm256_setzero_ps();
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const uint8_t* blk0 = wRow0 + b * 176;
    const uint8_t* blk1 = wRow1 + b * 176;
    const float* aBlk = act + b * 256;
    const float dA = fp16BitsToF32Exact_(readU16Le_(blk0));
    const float dmA = fp16BitsToF32Exact_(readU16Le_(blk0 + 2));
    const float dB = fp16BitsToF32Exact_(readU16Le_(blk1));
    const float dmB = fp16BitsToF32Exact_(readU16Le_(blk1 + 2));
    const uint8_t* scalesA = blk0 + 4;
    const uint8_t* scalesB = blk1 + 4;
    const uint8_t* qhA = blk0 + 16;
    const uint8_t* qhB = blk1 + 16;
    const uint8_t* qsA = blk0 + 48;
    const uint8_t* qsB = blk1 + 48;
    for (int pair = 0; pair < 4; ++pair) {
      int scA0, mnA0, scA1, mnA1, scB0, mnB0, scB1, mnB1;
      decodeKScalesPair_(scalesA, pair, scA0, mnA0, scA1, mnA1);
      decodeKScalesPair_(scalesB, pair, scB0, mnB0, scB1, mnB1);
      const __m256 vdA0 = _mm256_set1_ps(dA * static_cast<float>(scA0));
      const __m256 vmA0 = _mm256_set1_ps(dmA * static_cast<float>(mnA0));
      const __m256 vdA1 = _mm256_set1_ps(dA * static_cast<float>(scA1));
      const __m256 vmA1 = _mm256_set1_ps(dmA * static_cast<float>(mnA1));
      const __m256 vdB0 = _mm256_set1_ps(dB * static_cast<float>(scB0));
      const __m256 vmB0 = _mm256_set1_ps(dmB * static_cast<float>(mnB0));
      const __m256 vdB1 = _mm256_set1_ps(dB * static_cast<float>(scB1));
      const __m256 vmB1 = _mm256_set1_ps(dmB * static_cast<float>(mnB1));
      const __m128i bit0 = _mm_set1_epi8(static_cast<char>(1 << (2 * pair)));
      const __m128i bit1 = _mm_set1_epi8(static_cast<char>(1 << (2 * pair + 1)));
      const uint8_t* qpA = qsA + pair * 32;
      const uint8_t* qpB = qsB + pair * 32;
      const float* a0 = aBlk + pair * 64;
      const float* a1 = a0 + 32;
      for (int off = 0; off < 32; off += 16) {
        const __m256 va00 = _mm256_loadu_ps(a0 + off + 0);
        const __m256 va08 = _mm256_loadu_ps(a0 + off + 8);
        const __m256 va10 = _mm256_loadu_ps(a1 + off + 0);
        const __m256 va18 = _mm256_loadu_ps(a1 + off + 8);
        {
          const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qpA + off));
          const __m128i hraw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qhA + off));
          const __m128i h0 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hraw, bit0), bit0), sixteen);
          const __m128i h1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hraw, bit1), bit1), sixteen);
          const __m128i lo = _mm_or_si128(_mm_and_si128(raw, maskLow), h0);
          const __m128i hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw, 4), maskLow), h1);
          r0a = _mm256_fmadd_ps(va00, _mm256_sub_ps(noContractMulPs_(vdA0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo))), vmA0), r0a);
          r0b = _mm256_fmadd_ps(va08, _mm256_sub_ps(noContractMulPs_(vdA0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)))), vmA0), r0b);
          r0a = _mm256_fmadd_ps(va10, _mm256_sub_ps(noContractMulPs_(vdA1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi))), vmA1), r0a);
          r0b = _mm256_fmadd_ps(va18, _mm256_sub_ps(noContractMulPs_(vdA1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)))), vmA1), r0b);
        }
        {
          const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qpB + off));
          const __m128i hraw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qhB + off));
          const __m128i h0 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hraw, bit0), bit0), sixteen);
          const __m128i h1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hraw, bit1), bit1), sixteen);
          const __m128i lo = _mm_or_si128(_mm_and_si128(raw, maskLow), h0);
          const __m128i hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw, 4), maskLow), h1);
          r1a = _mm256_fmadd_ps(va00, _mm256_sub_ps(noContractMulPs_(vdB0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo))), vmB0), r1a);
          r1b = _mm256_fmadd_ps(va08, _mm256_sub_ps(noContractMulPs_(vdB0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)))), vmB0), r1b);
          r1a = _mm256_fmadd_ps(va10, _mm256_sub_ps(noContractMulPs_(vdB1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi))), vmB1), r1a);
          r1b = _mm256_fmadd_ps(va18, _mm256_sub_ps(noContractMulPs_(vdB1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)))), vmB1), r1b);
        }
      }
    }
  }
  out0 = hsum256_(_mm256_add_ps(r0a, r0b));
  out1 = hsum256_(_mm256_add_ps(r1a, r1b));
}

static __attribute__((target("avx2,fma"))) float dotQ6_KSingleAvx2Fma_(
    const float* act, const uint8_t* wRow, sd::LongType numBlocks) {
  const __m128i mask4 = _mm_set1_epi8(0x0F);
  const __m128i mask2 = _mm_set1_epi8(0x03);
  const __m128i bias32 = _mm_set1_epi8(32);
  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const uint8_t* blk = wRow + b * 210;
    const float* aBlk = act + b * 256;
    const uint8_t* ql = blk;
    const uint8_t* qh = blk + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
    const float d = fp16BitsToF32Exact_(readU16Le_(blk + 208));
    for (int half = 0; half < 2; ++half) {
      const uint8_t* qlH = ql + half * 64;
      const uint8_t* qhH = qh + half * 32;
      const int8_t* scH = sc + half * 8;
      const float* aH = aBlk + half * 128;
      for (int off = 0; off < 32; off += 16) {
        const int sg = off >> 4;
        const __m128i ql0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qlH + off));
        const __m128i ql1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qlH + 32 + off));
        const __m128i qhV = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qhH + off));
        const __m128i q0 = _mm_sub_epi8(
            _mm_or_si128(_mm_and_si128(ql0, mask4), _mm_slli_epi16(_mm_and_si128(qhV, mask2), 4)), bias32);
        const __m128i q1 = _mm_sub_epi8(
            _mm_or_si128(_mm_and_si128(ql1, mask4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhV, 2), mask2), 4)), bias32);
        const __m128i q2 = _mm_sub_epi8(
            _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), mask4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhV, 4), mask2), 4)), bias32);
        const __m128i q3 = _mm_sub_epi8(
            _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), mask4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhV, 6), mask2), 4)), bias32);
        const __m256 vd0 = _mm256_set1_ps(d * static_cast<float>(scH[0 + sg]));
        const __m256 vd1 = _mm256_set1_ps(d * static_cast<float>(scH[2 + sg]));
        const __m256 vd2 = _mm256_set1_ps(d * static_cast<float>(scH[4 + sg]));
        const __m256 vd3 = _mm256_set1_ps(d * static_cast<float>(scH[6 + sg]));
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(aH + 0 + off + 0), _mm256_mul_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0))), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(aH + 0 + off + 8), _mm256_mul_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8)))), s1);
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(aH + 32 + off + 0), _mm256_mul_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1))), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(aH + 32 + off + 8), _mm256_mul_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)))), s1);
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(aH + 64 + off + 0), _mm256_mul_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q2))), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(aH + 64 + off + 8), _mm256_mul_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q2, 8)))), s1);
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(aH + 96 + off + 0), _mm256_mul_ps(vd3, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q3))), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(aH + 96 + off + 8), _mm256_mul_ps(vd3, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q3, 8)))), s1);
      }
    }
  }
  return hsum256_(_mm256_add_ps(s0, s1));
}

static __attribute__((target("avx2,fma"))) void dotQ6_KPairAvx2Fma_(
    const float* act, const uint8_t* wRow0, const uint8_t* wRow1, sd::LongType numBlocks,
    float& out0, float& out1) {
  const __m128i mask4 = _mm_set1_epi8(0x0F);
  const __m128i mask2 = _mm_set1_epi8(0x03);
  const __m128i bias32 = _mm_set1_epi8(32);
  __m256 r0a = _mm256_setzero_ps(), r0b = _mm256_setzero_ps();
  __m256 r1a = _mm256_setzero_ps(), r1b = _mm256_setzero_ps();
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const uint8_t* blk0 = wRow0 + b * 210;
    const uint8_t* blk1 = wRow1 + b * 210;
    const float* aBlk = act + b * 256;
    const float dA = fp16BitsToF32Exact_(readU16Le_(blk0 + 208));
    const float dB = fp16BitsToF32Exact_(readU16Le_(blk1 + 208));
    const int8_t* scA = reinterpret_cast<const int8_t*>(blk0 + 192);
    const int8_t* scB = reinterpret_cast<const int8_t*>(blk1 + 192);
    for (int half = 0; half < 2; ++half) {
      const uint8_t* qlAH = blk0 + half * 64;
      const uint8_t* qhAH = blk0 + 128 + half * 32;
      const int8_t* scAH = scA + half * 8;
      const uint8_t* qlBH = blk1 + half * 64;
      const uint8_t* qhBH = blk1 + 128 + half * 32;
      const int8_t* scBH = scB + half * 8;
      const float* aH = aBlk + half * 128;
      for (int off = 0; off < 32; off += 16) {
        const int sg = off >> 4;
        const __m256 va00 = _mm256_loadu_ps(aH + 0 + off + 0);
        const __m256 va08 = _mm256_loadu_ps(aH + 0 + off + 8);
        const __m256 va10 = _mm256_loadu_ps(aH + 32 + off + 0);
        const __m256 va18 = _mm256_loadu_ps(aH + 32 + off + 8);
        const __m256 va20 = _mm256_loadu_ps(aH + 64 + off + 0);
        const __m256 va28 = _mm256_loadu_ps(aH + 64 + off + 8);
        const __m256 va30 = _mm256_loadu_ps(aH + 96 + off + 0);
        const __m256 va38 = _mm256_loadu_ps(aH + 96 + off + 8);
        {
          const __m128i ql0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qlAH + off));
          const __m128i ql1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qlAH + 32 + off));
          const __m128i qhV = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qhAH + off));
          const __m128i q0 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(ql0, mask4), _mm_slli_epi16(_mm_and_si128(qhV, mask2), 4)), bias32);
          const __m128i q1 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(ql1, mask4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhV, 2), mask2), 4)), bias32);
          const __m128i q2 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), mask4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhV, 4), mask2), 4)), bias32);
          const __m128i q3 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), mask4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhV, 6), mask2), 4)), bias32);
          const __m256 vd0 = _mm256_set1_ps(dA * static_cast<float>(scAH[0 + sg]));
          const __m256 vd1 = _mm256_set1_ps(dA * static_cast<float>(scAH[2 + sg]));
          const __m256 vd2 = _mm256_set1_ps(dA * static_cast<float>(scAH[4 + sg]));
          const __m256 vd3 = _mm256_set1_ps(dA * static_cast<float>(scAH[6 + sg]));
          r0a = _mm256_fmadd_ps(va00, _mm256_mul_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0))), r0a);
          r0b = _mm256_fmadd_ps(va08, _mm256_mul_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8)))), r0b);
          r0a = _mm256_fmadd_ps(va10, _mm256_mul_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1))), r0a);
          r0b = _mm256_fmadd_ps(va18, _mm256_mul_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)))), r0b);
          r0a = _mm256_fmadd_ps(va20, _mm256_mul_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q2))), r0a);
          r0b = _mm256_fmadd_ps(va28, _mm256_mul_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q2, 8)))), r0b);
          r0a = _mm256_fmadd_ps(va30, _mm256_mul_ps(vd3, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q3))), r0a);
          r0b = _mm256_fmadd_ps(va38, _mm256_mul_ps(vd3, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q3, 8)))), r0b);
        }
        {
          const __m128i ql0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qlBH + off));
          const __m128i ql1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qlBH + 32 + off));
          const __m128i qhV = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qhBH + off));
          const __m128i q0 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(ql0, mask4), _mm_slli_epi16(_mm_and_si128(qhV, mask2), 4)), bias32);
          const __m128i q1 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(ql1, mask4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhV, 2), mask2), 4)), bias32);
          const __m128i q2 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), mask4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhV, 4), mask2), 4)), bias32);
          const __m128i q3 = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), mask4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhV, 6), mask2), 4)), bias32);
          const __m256 vd0 = _mm256_set1_ps(dB * static_cast<float>(scBH[0 + sg]));
          const __m256 vd1 = _mm256_set1_ps(dB * static_cast<float>(scBH[2 + sg]));
          const __m256 vd2 = _mm256_set1_ps(dB * static_cast<float>(scBH[4 + sg]));
          const __m256 vd3 = _mm256_set1_ps(dB * static_cast<float>(scBH[6 + sg]));
          r1a = _mm256_fmadd_ps(va00, _mm256_mul_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0))), r1a);
          r1b = _mm256_fmadd_ps(va08, _mm256_mul_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8)))), r1b);
          r1a = _mm256_fmadd_ps(va10, _mm256_mul_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1))), r1a);
          r1b = _mm256_fmadd_ps(va18, _mm256_mul_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)))), r1b);
          r1a = _mm256_fmadd_ps(va20, _mm256_mul_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q2))), r1a);
          r1b = _mm256_fmadd_ps(va28, _mm256_mul_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q2, 8)))), r1b);
          r1a = _mm256_fmadd_ps(va30, _mm256_mul_ps(vd3, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q3))), r1a);
          r1b = _mm256_fmadd_ps(va38, _mm256_mul_ps(vd3, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q3, 8)))), r1b);
        }
      }
    }
  }
  out0 = hsum256_(_mm256_add_ps(r0a, r0b));
  out1 = hsum256_(_mm256_add_ps(r1a, r1b));
}

static __attribute__((target("avx2"))) void dequantQ5_0Avx2_(const uint8_t* block, float* dst) {
  const __m256 vd = _mm256_set1_ps(fp16BitsToF32Exact_(readU16Le_(block)));
  uint32_t qh = 0;
  std::memcpy(&qh, block + 2, sizeof(uint32_t));
  const __m128i maskLow = _mm_set1_epi8(0x0F);
  const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 6));
  const __m128i lo4 = _mm_and_si128(raw, maskLow);
  const __m128i hi4 = _mm_and_si128(_mm_srli_epi16(raw, 4), maskLow);
  const __m128i shuf = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
  const __m128i bitMask = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, static_cast<char>(128),
                                        1, 2, 4, 8, 16, 32, 64, static_cast<char>(128));
  const __m128i sixteen = _mm_set1_epi8(16);
  const __m128i qhLoVec = _mm_shuffle_epi8(_mm_cvtsi32_si128(static_cast<int>(qh & 0xFFFFu)), shuf);
  const __m128i qhHiVec = _mm_shuffle_epi8(_mm_cvtsi32_si128(static_cast<int>(qh >> 16)), shuf);
  const __m128i h0 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qhLoVec, bitMask), bitMask), sixteen);
  const __m128i h1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qhHiVec, bitMask), bitMask), sixteen);
  const __m128i lo = _mm_sub_epi8(_mm_or_si128(lo4, h0), sixteen);
  const __m128i hi = _mm_sub_epi8(_mm_or_si128(hi4, h1), sixteen);
  _mm256_storeu_ps(dst + 0, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo))));
  _mm256_storeu_ps(dst + 8, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)))));
  _mm256_storeu_ps(dst + 16, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi))));
  _mm256_storeu_ps(dst + 24, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)))));
}

static __attribute__((target("avx2"))) void dequantQ5_1Avx2_(const uint8_t* block, float* dst) {
  const __m256 vd = _mm256_set1_ps(fp16BitsToF32Exact_(readU16Le_(block)));
  const __m256 vm = _mm256_set1_ps(fp16BitsToF32Exact_(readU16Le_(block + 2)));
  uint32_t qh = 0;
  std::memcpy(&qh, block + 4, sizeof(uint32_t));
  const __m128i maskLow = _mm_set1_epi8(0x0F);
  const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 8));
  const __m128i lo4 = _mm_and_si128(raw, maskLow);
  const __m128i hi4 = _mm_and_si128(_mm_srli_epi16(raw, 4), maskLow);
  const __m128i shuf = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
  const __m128i bitMask = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, static_cast<char>(128),
                                        1, 2, 4, 8, 16, 32, 64, static_cast<char>(128));
  const __m128i sixteen = _mm_set1_epi8(16);
  const __m128i qhLoVec = _mm_shuffle_epi8(_mm_cvtsi32_si128(static_cast<int>(qh & 0xFFFFu)), shuf);
  const __m128i qhHiVec = _mm_shuffle_epi8(_mm_cvtsi32_si128(static_cast<int>(qh >> 16)), shuf);
  const __m128i h0 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qhLoVec, bitMask), bitMask), sixteen);
  const __m128i h1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qhHiVec, bitMask), bitMask), sixteen);
  const __m128i lo = _mm_or_si128(lo4, h0);
  const __m128i hi = _mm_or_si128(hi4, h1);
  _mm256_storeu_ps(dst + 0, _mm256_add_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo))), vm));
  _mm256_storeu_ps(dst + 8, _mm256_add_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)))), vm));
  _mm256_storeu_ps(dst + 16, _mm256_add_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi))), vm));
  _mm256_storeu_ps(dst + 24, _mm256_add_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)))), vm));
}

static __attribute__((target("avx2"))) void dequantQ2_KAvx2_(const uint8_t* block, float* dst) {
  const uint8_t* scales = block;
  const uint8_t* qs = block + 16;
  const float d = fp16BitsToF32Exact_(readU16Le_(block + 80));
  const float dmin = fp16BitsToF32Exact_(readU16Le_(block + 82));
  const __m128i mask2 = _mm_set1_epi8(0x03);
  for (int half = 0; half < 2; ++half) {
    const uint8_t* qH = qs + half * 32;
    const uint8_t* scH = scales + half * 8;
    float* outH = dst + half * 128;
    for (int off = 0; off < 32; off += 16) {
      const int sg = off >> 4;
      const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qH + off));
      const __m128i q0 = _mm_and_si128(raw, mask2);
      const __m128i q1 = _mm_and_si128(_mm_srli_epi16(raw, 2), mask2);
      const __m128i q2 = _mm_and_si128(_mm_srli_epi16(raw, 4), mask2);
      const __m128i q3 = _mm_and_si128(_mm_srli_epi16(raw, 6), mask2);
      const uint8_t s0 = scH[0 + sg], s1 = scH[2 + sg], s2 = scH[4 + sg], s3 = scH[6 + sg];
      const __m256 vd0 = _mm256_set1_ps(d * static_cast<float>(s0 & 15));
      const __m256 vm0 = _mm256_set1_ps(dmin * static_cast<float>(s0 >> 4));
      const __m256 vd1 = _mm256_set1_ps(d * static_cast<float>(s1 & 15));
      const __m256 vm1 = _mm256_set1_ps(dmin * static_cast<float>(s1 >> 4));
      const __m256 vd2 = _mm256_set1_ps(d * static_cast<float>(s2 & 15));
      const __m256 vm2 = _mm256_set1_ps(dmin * static_cast<float>(s2 >> 4));
      const __m256 vd3 = _mm256_set1_ps(d * static_cast<float>(s3 & 15));
      const __m256 vm3 = _mm256_set1_ps(dmin * static_cast<float>(s3 >> 4));
      _mm256_storeu_ps(outH + 0 + off + 0, _mm256_sub_ps(_mm256_mul_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q0))), vm0));
      _mm256_storeu_ps(outH + 0 + off + 8, _mm256_sub_ps(_mm256_mul_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q0, 8)))), vm0));
      _mm256_storeu_ps(outH + 32 + off + 0, _mm256_sub_ps(_mm256_mul_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q1))), vm1));
      _mm256_storeu_ps(outH + 32 + off + 8, _mm256_sub_ps(_mm256_mul_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q1, 8)))), vm1));
      _mm256_storeu_ps(outH + 64 + off + 0, _mm256_sub_ps(_mm256_mul_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q2))), vm2));
      _mm256_storeu_ps(outH + 64 + off + 8, _mm256_sub_ps(_mm256_mul_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q2, 8)))), vm2));
      _mm256_storeu_ps(outH + 96 + off + 0, _mm256_sub_ps(_mm256_mul_ps(vd3, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q3))), vm3));
      _mm256_storeu_ps(outH + 96 + off + 8, _mm256_sub_ps(_mm256_mul_ps(vd3, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q3, 8)))), vm3));
    }
  }
}

static __attribute__((target("avx2"))) void dequantQ3_KAvx2_(const uint8_t* block, float* dst) {
  const uint8_t* hmask = block;
  const uint8_t* qs = block + 32;
  const uint8_t* scales = block + 96;
  const float d = fp16BitsToF32Exact_(readU16Le_(block + 108));
  float ds[16];
  for (int s = 0; s < 16; ++s) {
    const int low = (scales[s & 7] >> (4 * (s >> 3))) & 15;
    const int high = (scales[8 + (s & 3)] >> (2 * (s >> 2))) & 3;
    ds[s] = d * static_cast<float>((low | (high << 4)) - 32);
  }
  const __m128i mask2 = _mm_set1_epi8(0x03);
  const __m128i four = _mm_set1_epi8(4);
  const __m128i zero = _mm_setzero_si128();
  for (int half = 0; half < 2; ++half) {
    const uint8_t* qH = qs + half * 32;
    const float* dsH = ds + half * 8;
    float* outH = dst + half * 128;
    const __m128i b0 = _mm_set1_epi8(static_cast<char>(1 << (half * 4 + 0)));
    const __m128i b1 = _mm_set1_epi8(static_cast<char>(1 << (half * 4 + 1)));
    const __m128i b2 = _mm_set1_epi8(static_cast<char>(1 << (half * 4 + 2)));
    const __m128i b3 = _mm_set1_epi8(static_cast<char>(1 << (half * 4 + 3)));
    for (int off = 0; off < 32; off += 16) {
      const int sg = off >> 4;
      const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qH + off));
      const __m128i hm = _mm_loadu_si128(reinterpret_cast<const __m128i*>(hmask + off));
      const __m128i sub0 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm, b0), zero), four);
      const __m128i sub1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm, b1), zero), four);
      const __m128i sub2 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm, b2), zero), four);
      const __m128i sub3 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm, b3), zero), four);
      const __m128i q0 = _mm_sub_epi8(_mm_and_si128(raw, mask2), sub0);
      const __m128i q1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 2), mask2), sub1);
      const __m128i q2 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask2), sub2);
      const __m128i q3 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 6), mask2), sub3);
      const __m256 vd0 = _mm256_set1_ps(dsH[0 + sg]);
      const __m256 vd1 = _mm256_set1_ps(dsH[2 + sg]);
      const __m256 vd2 = _mm256_set1_ps(dsH[4 + sg]);
      const __m256 vd3 = _mm256_set1_ps(dsH[6 + sg]);
      _mm256_storeu_ps(outH + 0 + off + 0, _mm256_mul_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0))));
      _mm256_storeu_ps(outH + 0 + off + 8, _mm256_mul_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8)))));
      _mm256_storeu_ps(outH + 32 + off + 0, _mm256_mul_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1))));
      _mm256_storeu_ps(outH + 32 + off + 8, _mm256_mul_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)))));
      _mm256_storeu_ps(outH + 64 + off + 0, _mm256_mul_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q2))));
      _mm256_storeu_ps(outH + 64 + off + 8, _mm256_mul_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q2, 8)))));
      _mm256_storeu_ps(outH + 96 + off + 0, _mm256_mul_ps(vd3, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q3))));
      _mm256_storeu_ps(outH + 96 + off + 8, _mm256_mul_ps(vd3, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q3, 8)))));
    }
  }
}

static __attribute__((target("avx2,fma"))) float dotQ5_0SingleAvx2Fma_(const float* act, const uint8_t* wRow, sd::LongType numBlocks) {
  __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
  const __m128i maskLow = _mm_set1_epi8(0x0F);
  const __m128i shuf = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
  const __m128i bitMask = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, static_cast<char>(128),
                                        1, 2, 4, 8, 16, 32, 64, static_cast<char>(128));
  const __m128i sixteen = _mm_set1_epi8(16);
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const uint8_t* blk = wRow + b * 22;
    const float* ab = act + b * 32;
    const __m256 vd = _mm256_set1_ps(fp16BitsToF32Exact_(readU16Le_(blk)));
    uint32_t qh = 0;
    std::memcpy(&qh, blk + 2, sizeof(uint32_t));
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 6));
    const __m128i lo4 = _mm_and_si128(raw, maskLow);
    const __m128i hi4 = _mm_and_si128(_mm_srli_epi16(raw, 4), maskLow);
    const __m128i qhLoVec = _mm_shuffle_epi8(_mm_cvtsi32_si128(static_cast<int>(qh & 0xFFFFu)), shuf);
    const __m128i qhHiVec = _mm_shuffle_epi8(_mm_cvtsi32_si128(static_cast<int>(qh >> 16)), shuf);
    const __m128i h0 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qhLoVec, bitMask), bitMask), sixteen);
    const __m128i h1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qhHiVec, bitMask), bitMask), sixteen);
    const __m128i lo = _mm_sub_epi8(_mm_or_si128(lo4, h0), sixteen);
    const __m128i hi = _mm_sub_epi8(_mm_or_si128(hi4, h1), sixteen);
    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(ab + 0), _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo))), a0);
    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(ab + 8), _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)))), a1);
    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(ab + 16), _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi))), a0);
    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(ab + 24), _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)))), a1);
  }
  return hsum256_(_mm256_add_ps(a0, a1));
}

static __attribute__((target("avx2,fma"))) void dotQ5_0PairAvx2Fma_(
    const float* act, const uint8_t* wRow0, const uint8_t* wRow1, sd::LongType numBlocks, float& out0, float& out1) {
  __m256 r0a = _mm256_setzero_ps(), r0b = _mm256_setzero_ps();
  __m256 r1a = _mm256_setzero_ps(), r1b = _mm256_setzero_ps();
  const __m128i maskLow = _mm_set1_epi8(0x0F);
  const __m128i shuf = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
  const __m128i bitMask = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, static_cast<char>(128),
                                        1, 2, 4, 8, 16, 32, 64, static_cast<char>(128));
  const __m128i sixteen = _mm_set1_epi8(16);
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const float* ab = act + b * 32;
    const __m256 va0 = _mm256_loadu_ps(ab + 0);
    const __m256 va1 = _mm256_loadu_ps(ab + 8);
    const __m256 va2 = _mm256_loadu_ps(ab + 16);
    const __m256 va3 = _mm256_loadu_ps(ab + 24);
    {
      const uint8_t* blk = wRow0 + b * 22;
      const __m256 vd = _mm256_set1_ps(fp16BitsToF32Exact_(readU16Le_(blk)));
      uint32_t qh = 0;
      std::memcpy(&qh, blk + 2, sizeof(uint32_t));
      const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 6));
      const __m128i lo4 = _mm_and_si128(raw, maskLow);
      const __m128i hi4 = _mm_and_si128(_mm_srli_epi16(raw, 4), maskLow);
      const __m128i qhLoVec = _mm_shuffle_epi8(_mm_cvtsi32_si128(static_cast<int>(qh & 0xFFFFu)), shuf);
      const __m128i qhHiVec = _mm_shuffle_epi8(_mm_cvtsi32_si128(static_cast<int>(qh >> 16)), shuf);
      const __m128i h0 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qhLoVec, bitMask), bitMask), sixteen);
      const __m128i h1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qhHiVec, bitMask), bitMask), sixteen);
      const __m128i lo = _mm_sub_epi8(_mm_or_si128(lo4, h0), sixteen);
      const __m128i hi = _mm_sub_epi8(_mm_or_si128(hi4, h1), sixteen);
      r0a = _mm256_fmadd_ps(va0, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo))), r0a);
      r0b = _mm256_fmadd_ps(va1, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)))), r0b);
      r0a = _mm256_fmadd_ps(va2, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi))), r0a);
      r0b = _mm256_fmadd_ps(va3, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)))), r0b);
    }
    {
      const uint8_t* blk = wRow1 + b * 22;
      const __m256 vd = _mm256_set1_ps(fp16BitsToF32Exact_(readU16Le_(blk)));
      uint32_t qh = 0;
      std::memcpy(&qh, blk + 2, sizeof(uint32_t));
      const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 6));
      const __m128i lo4 = _mm_and_si128(raw, maskLow);
      const __m128i hi4 = _mm_and_si128(_mm_srli_epi16(raw, 4), maskLow);
      const __m128i qhLoVec = _mm_shuffle_epi8(_mm_cvtsi32_si128(static_cast<int>(qh & 0xFFFFu)), shuf);
      const __m128i qhHiVec = _mm_shuffle_epi8(_mm_cvtsi32_si128(static_cast<int>(qh >> 16)), shuf);
      const __m128i h0 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qhLoVec, bitMask), bitMask), sixteen);
      const __m128i h1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qhHiVec, bitMask), bitMask), sixteen);
      const __m128i lo = _mm_sub_epi8(_mm_or_si128(lo4, h0), sixteen);
      const __m128i hi = _mm_sub_epi8(_mm_or_si128(hi4, h1), sixteen);
      r1a = _mm256_fmadd_ps(va0, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo))), r1a);
      r1b = _mm256_fmadd_ps(va1, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)))), r1b);
      r1a = _mm256_fmadd_ps(va2, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi))), r1a);
      r1b = _mm256_fmadd_ps(va3, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)))), r1b);
    }
  }
  out0 = hsum256_(_mm256_add_ps(r0a, r0b));
  out1 = hsum256_(_mm256_add_ps(r1a, r1b));
}

static __attribute__((target("avx2,fma"))) float dotQ5_1SingleAvx2Fma_(const float* act, const uint8_t* wRow, sd::LongType numBlocks) {
  __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
  const __m128i maskLow = _mm_set1_epi8(0x0F);
  const __m128i shuf = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
  const __m128i bitMask = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, static_cast<char>(128),
                                        1, 2, 4, 8, 16, 32, 64, static_cast<char>(128));
  const __m128i sixteen = _mm_set1_epi8(16);
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const uint8_t* blk = wRow + b * 24;
    const float* ab = act + b * 32;
    const __m256 vd = _mm256_set1_ps(fp16BitsToF32Exact_(readU16Le_(blk)));
    const __m256 vm = _mm256_set1_ps(fp16BitsToF32Exact_(readU16Le_(blk + 2)));
    uint32_t qh = 0;
    std::memcpy(&qh, blk + 4, sizeof(uint32_t));
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 8));
    const __m128i lo4 = _mm_and_si128(raw, maskLow);
    const __m128i hi4 = _mm_and_si128(_mm_srli_epi16(raw, 4), maskLow);
    const __m128i qhLoVec = _mm_shuffle_epi8(_mm_cvtsi32_si128(static_cast<int>(qh & 0xFFFFu)), shuf);
    const __m128i qhHiVec = _mm_shuffle_epi8(_mm_cvtsi32_si128(static_cast<int>(qh >> 16)), shuf);
    const __m128i h0 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qhLoVec, bitMask), bitMask), sixteen);
    const __m128i h1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qhHiVec, bitMask), bitMask), sixteen);
    const __m128i lo = _mm_or_si128(lo4, h0);
    const __m128i hi = _mm_or_si128(hi4, h1);
    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(ab + 0), _mm256_add_ps(noContractMulPs_(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo))), vm), a0);
    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(ab + 8), _mm256_add_ps(noContractMulPs_(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)))), vm), a1);
    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(ab + 16), _mm256_add_ps(noContractMulPs_(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi))), vm), a0);
    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(ab + 24), _mm256_add_ps(noContractMulPs_(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)))), vm), a1);
  }
  return hsum256_(_mm256_add_ps(a0, a1));
}

static __attribute__((target("avx2,fma"))) void dotQ5_1PairAvx2Fma_(
    const float* act, const uint8_t* wRow0, const uint8_t* wRow1, sd::LongType numBlocks, float& out0, float& out1) {
  __m256 r0a = _mm256_setzero_ps(), r0b = _mm256_setzero_ps();
  __m256 r1a = _mm256_setzero_ps(), r1b = _mm256_setzero_ps();
  const __m128i maskLow = _mm_set1_epi8(0x0F);
  const __m128i shuf = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
  const __m128i bitMask = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, static_cast<char>(128),
                                        1, 2, 4, 8, 16, 32, 64, static_cast<char>(128));
  const __m128i sixteen = _mm_set1_epi8(16);
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const float* ab = act + b * 32;
    const __m256 va0 = _mm256_loadu_ps(ab + 0);
    const __m256 va1 = _mm256_loadu_ps(ab + 8);
    const __m256 va2 = _mm256_loadu_ps(ab + 16);
    const __m256 va3 = _mm256_loadu_ps(ab + 24);
    {
      const uint8_t* blk = wRow0 + b * 24;
      const __m256 vd = _mm256_set1_ps(fp16BitsToF32Exact_(readU16Le_(blk)));
      const __m256 vm = _mm256_set1_ps(fp16BitsToF32Exact_(readU16Le_(blk + 2)));
      uint32_t qh = 0;
      std::memcpy(&qh, blk + 4, sizeof(uint32_t));
      const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 8));
      const __m128i lo4 = _mm_and_si128(raw, maskLow);
      const __m128i hi4 = _mm_and_si128(_mm_srli_epi16(raw, 4), maskLow);
      const __m128i qhLoVec = _mm_shuffle_epi8(_mm_cvtsi32_si128(static_cast<int>(qh & 0xFFFFu)), shuf);
      const __m128i qhHiVec = _mm_shuffle_epi8(_mm_cvtsi32_si128(static_cast<int>(qh >> 16)), shuf);
      const __m128i h0 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qhLoVec, bitMask), bitMask), sixteen);
      const __m128i h1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qhHiVec, bitMask), bitMask), sixteen);
      const __m128i lo = _mm_or_si128(lo4, h0);
      const __m128i hi = _mm_or_si128(hi4, h1);
      r0a = _mm256_fmadd_ps(va0, _mm256_add_ps(noContractMulPs_(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo))), vm), r0a);
      r0b = _mm256_fmadd_ps(va1, _mm256_add_ps(noContractMulPs_(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)))), vm), r0b);
      r0a = _mm256_fmadd_ps(va2, _mm256_add_ps(noContractMulPs_(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi))), vm), r0a);
      r0b = _mm256_fmadd_ps(va3, _mm256_add_ps(noContractMulPs_(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)))), vm), r0b);
    }
    {
      const uint8_t* blk = wRow1 + b * 24;
      const __m256 vd = _mm256_set1_ps(fp16BitsToF32Exact_(readU16Le_(blk)));
      const __m256 vm = _mm256_set1_ps(fp16BitsToF32Exact_(readU16Le_(blk + 2)));
      uint32_t qh = 0;
      std::memcpy(&qh, blk + 4, sizeof(uint32_t));
      const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 8));
      const __m128i lo4 = _mm_and_si128(raw, maskLow);
      const __m128i hi4 = _mm_and_si128(_mm_srli_epi16(raw, 4), maskLow);
      const __m128i qhLoVec = _mm_shuffle_epi8(_mm_cvtsi32_si128(static_cast<int>(qh & 0xFFFFu)), shuf);
      const __m128i qhHiVec = _mm_shuffle_epi8(_mm_cvtsi32_si128(static_cast<int>(qh >> 16)), shuf);
      const __m128i h0 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qhLoVec, bitMask), bitMask), sixteen);
      const __m128i h1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qhHiVec, bitMask), bitMask), sixteen);
      const __m128i lo = _mm_or_si128(lo4, h0);
      const __m128i hi = _mm_or_si128(hi4, h1);
      r1a = _mm256_fmadd_ps(va0, _mm256_add_ps(noContractMulPs_(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo))), vm), r1a);
      r1b = _mm256_fmadd_ps(va1, _mm256_add_ps(noContractMulPs_(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)))), vm), r1b);
      r1a = _mm256_fmadd_ps(va2, _mm256_add_ps(noContractMulPs_(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi))), vm), r1a);
      r1b = _mm256_fmadd_ps(va3, _mm256_add_ps(noContractMulPs_(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)))), vm), r1b);
    }
  }
  out0 = hsum256_(_mm256_add_ps(r0a, r0b));
  out1 = hsum256_(_mm256_add_ps(r1a, r1b));
}

static __attribute__((target("avx2,fma"))) float dotQ2_KSingleAvx2Fma_(const float* act, const uint8_t* wRow, sd::LongType numBlocks) {
  __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
  const __m128i mask2 = _mm_set1_epi8(0x03);
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const uint8_t* blk = wRow + b * 84;
    const uint8_t* scales = blk;
    const uint8_t* qs = blk + 16;
    const float d = fp16BitsToF32Exact_(readU16Le_(blk + 80));
    const float dmin = fp16BitsToF32Exact_(readU16Le_(blk + 82));
    const float* aBlk = act + b * 256;
    for (int half = 0; half < 2; ++half) {
      const uint8_t* qH = qs + half * 32;
      const uint8_t* scH = scales + half * 8;
      const float* aH = aBlk + half * 128;
      for (int off = 0; off < 32; off += 16) {
        const int sg = off >> 4;
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qH + off));
        const __m128i q0 = _mm_and_si128(raw, mask2);
        const __m128i q1 = _mm_and_si128(_mm_srli_epi16(raw, 2), mask2);
        const __m128i q2 = _mm_and_si128(_mm_srli_epi16(raw, 4), mask2);
        const __m128i q3 = _mm_and_si128(_mm_srli_epi16(raw, 6), mask2);
        const uint8_t s0 = scH[0 + sg], s1 = scH[2 + sg], s2 = scH[4 + sg], s3 = scH[6 + sg];
        const __m256 vd0 = _mm256_set1_ps(d * static_cast<float>(s0 & 15));
        const __m256 vm0 = _mm256_set1_ps(dmin * static_cast<float>(s0 >> 4));
        const __m256 vd1 = _mm256_set1_ps(d * static_cast<float>(s1 & 15));
        const __m256 vm1 = _mm256_set1_ps(dmin * static_cast<float>(s1 >> 4));
        const __m256 vd2 = _mm256_set1_ps(d * static_cast<float>(s2 & 15));
        const __m256 vm2 = _mm256_set1_ps(dmin * static_cast<float>(s2 >> 4));
        const __m256 vd3 = _mm256_set1_ps(d * static_cast<float>(s3 & 15));
        const __m256 vm3 = _mm256_set1_ps(dmin * static_cast<float>(s3 >> 4));
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(aH + 0 + off + 0), _mm256_sub_ps(noContractMulPs_(vd0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q0))), vm0), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(aH + 0 + off + 8), _mm256_sub_ps(noContractMulPs_(vd0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q0, 8)))), vm0), a1);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(aH + 32 + off + 0), _mm256_sub_ps(noContractMulPs_(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q1))), vm1), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(aH + 32 + off + 8), _mm256_sub_ps(noContractMulPs_(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q1, 8)))), vm1), a1);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(aH + 64 + off + 0), _mm256_sub_ps(noContractMulPs_(vd2, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q2))), vm2), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(aH + 64 + off + 8), _mm256_sub_ps(noContractMulPs_(vd2, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q2, 8)))), vm2), a1);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(aH + 96 + off + 0), _mm256_sub_ps(noContractMulPs_(vd3, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q3))), vm3), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(aH + 96 + off + 8), _mm256_sub_ps(noContractMulPs_(vd3, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q3, 8)))), vm3), a1);
      }
    }
  }
  return hsum256_(_mm256_add_ps(a0, a1));
}

static __attribute__((target("avx2,fma"))) void dotQ2_KPairAvx2Fma_(
    const float* act, const uint8_t* wRow0, const uint8_t* wRow1, sd::LongType numBlocks, float& out0, float& out1) {
  __m256 r0a = _mm256_setzero_ps(), r0b = _mm256_setzero_ps();
  __m256 r1a = _mm256_setzero_ps(), r1b = _mm256_setzero_ps();
  const __m128i mask2 = _mm_set1_epi8(0x03);
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const uint8_t* blkA = wRow0 + b * 84;
    const uint8_t* blkB = wRow1 + b * 84;
    const float dA = fp16BitsToF32Exact_(readU16Le_(blkA + 80));
    const float dminA = fp16BitsToF32Exact_(readU16Le_(blkA + 82));
    const float dB = fp16BitsToF32Exact_(readU16Le_(blkB + 80));
    const float dminB = fp16BitsToF32Exact_(readU16Le_(blkB + 82));
    const float* aBlk = act + b * 256;
    for (int half = 0; half < 2; ++half) {
      const uint8_t* qAH = blkA + 16 + half * 32;
      const uint8_t* scAH = blkA + half * 8;
      const uint8_t* qBH = blkB + 16 + half * 32;
      const uint8_t* scBH = blkB + half * 8;
      const float* aH = aBlk + half * 128;
      for (int off = 0; off < 32; off += 16) {
        const int sg = off >> 4;
        const __m256 va00 = _mm256_loadu_ps(aH + 0 + off + 0);
        const __m256 va08 = _mm256_loadu_ps(aH + 0 + off + 8);
        const __m256 va10 = _mm256_loadu_ps(aH + 32 + off + 0);
        const __m256 va18 = _mm256_loadu_ps(aH + 32 + off + 8);
        const __m256 va20 = _mm256_loadu_ps(aH + 64 + off + 0);
        const __m256 va28 = _mm256_loadu_ps(aH + 64 + off + 8);
        const __m256 va30 = _mm256_loadu_ps(aH + 96 + off + 0);
        const __m256 va38 = _mm256_loadu_ps(aH + 96 + off + 8);
        {
          const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qAH + off));
          const __m128i q0 = _mm_and_si128(raw, mask2);
          const __m128i q1 = _mm_and_si128(_mm_srli_epi16(raw, 2), mask2);
          const __m128i q2 = _mm_and_si128(_mm_srli_epi16(raw, 4), mask2);
          const __m128i q3 = _mm_and_si128(_mm_srli_epi16(raw, 6), mask2);
          const uint8_t s0 = scAH[0 + sg], s1 = scAH[2 + sg], s2 = scAH[4 + sg], s3 = scAH[6 + sg];
          const __m256 vd0 = _mm256_set1_ps(dA * static_cast<float>(s0 & 15));
          const __m256 vm0 = _mm256_set1_ps(dminA * static_cast<float>(s0 >> 4));
          const __m256 vd1 = _mm256_set1_ps(dA * static_cast<float>(s1 & 15));
          const __m256 vm1 = _mm256_set1_ps(dminA * static_cast<float>(s1 >> 4));
          const __m256 vd2 = _mm256_set1_ps(dA * static_cast<float>(s2 & 15));
          const __m256 vm2 = _mm256_set1_ps(dminA * static_cast<float>(s2 >> 4));
          const __m256 vd3 = _mm256_set1_ps(dA * static_cast<float>(s3 & 15));
          const __m256 vm3 = _mm256_set1_ps(dminA * static_cast<float>(s3 >> 4));
          r0a = _mm256_fmadd_ps(va00, _mm256_sub_ps(noContractMulPs_(vd0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q0))), vm0), r0a);
          r0b = _mm256_fmadd_ps(va08, _mm256_sub_ps(noContractMulPs_(vd0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q0, 8)))), vm0), r0b);
          r0a = _mm256_fmadd_ps(va10, _mm256_sub_ps(noContractMulPs_(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q1))), vm1), r0a);
          r0b = _mm256_fmadd_ps(va18, _mm256_sub_ps(noContractMulPs_(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q1, 8)))), vm1), r0b);
          r0a = _mm256_fmadd_ps(va20, _mm256_sub_ps(noContractMulPs_(vd2, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q2))), vm2), r0a);
          r0b = _mm256_fmadd_ps(va28, _mm256_sub_ps(noContractMulPs_(vd2, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q2, 8)))), vm2), r0b);
          r0a = _mm256_fmadd_ps(va30, _mm256_sub_ps(noContractMulPs_(vd3, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q3))), vm3), r0a);
          r0b = _mm256_fmadd_ps(va38, _mm256_sub_ps(noContractMulPs_(vd3, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q3, 8)))), vm3), r0b);
        }
        {
          const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qBH + off));
          const __m128i q0 = _mm_and_si128(raw, mask2);
          const __m128i q1 = _mm_and_si128(_mm_srli_epi16(raw, 2), mask2);
          const __m128i q2 = _mm_and_si128(_mm_srli_epi16(raw, 4), mask2);
          const __m128i q3 = _mm_and_si128(_mm_srli_epi16(raw, 6), mask2);
          const uint8_t s0 = scBH[0 + sg], s1 = scBH[2 + sg], s2 = scBH[4 + sg], s3 = scBH[6 + sg];
          const __m256 vd0 = _mm256_set1_ps(dB * static_cast<float>(s0 & 15));
          const __m256 vm0 = _mm256_set1_ps(dminB * static_cast<float>(s0 >> 4));
          const __m256 vd1 = _mm256_set1_ps(dB * static_cast<float>(s1 & 15));
          const __m256 vm1 = _mm256_set1_ps(dminB * static_cast<float>(s1 >> 4));
          const __m256 vd2 = _mm256_set1_ps(dB * static_cast<float>(s2 & 15));
          const __m256 vm2 = _mm256_set1_ps(dminB * static_cast<float>(s2 >> 4));
          const __m256 vd3 = _mm256_set1_ps(dB * static_cast<float>(s3 & 15));
          const __m256 vm3 = _mm256_set1_ps(dminB * static_cast<float>(s3 >> 4));
          r1a = _mm256_fmadd_ps(va00, _mm256_sub_ps(noContractMulPs_(vd0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q0))), vm0), r1a);
          r1b = _mm256_fmadd_ps(va08, _mm256_sub_ps(noContractMulPs_(vd0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q0, 8)))), vm0), r1b);
          r1a = _mm256_fmadd_ps(va10, _mm256_sub_ps(noContractMulPs_(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q1))), vm1), r1a);
          r1b = _mm256_fmadd_ps(va18, _mm256_sub_ps(noContractMulPs_(vd1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q1, 8)))), vm1), r1b);
          r1a = _mm256_fmadd_ps(va20, _mm256_sub_ps(noContractMulPs_(vd2, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q2))), vm2), r1a);
          r1b = _mm256_fmadd_ps(va28, _mm256_sub_ps(noContractMulPs_(vd2, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q2, 8)))), vm2), r1b);
          r1a = _mm256_fmadd_ps(va30, _mm256_sub_ps(noContractMulPs_(vd3, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q3))), vm3), r1a);
          r1b = _mm256_fmadd_ps(va38, _mm256_sub_ps(noContractMulPs_(vd3, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q3, 8)))), vm3), r1b);
        }
      }
    }
  }
  out0 = hsum256_(_mm256_add_ps(r0a, r0b));
  out1 = hsum256_(_mm256_add_ps(r1a, r1b));
}

static __attribute__((target("avx2,fma"))) float dotQ3_KSingleAvx2Fma_(const float* act, const uint8_t* wRow, sd::LongType numBlocks) {
  __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
  const __m128i mask2 = _mm_set1_epi8(0x03);
  const __m128i four = _mm_set1_epi8(4);
  const __m128i zero = _mm_setzero_si128();
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const uint8_t* blk = wRow + b * 110;
    const uint8_t* hmask = blk;
    const uint8_t* qs = blk + 32;
    const uint8_t* scales = blk + 96;
    const float d = fp16BitsToF32Exact_(readU16Le_(blk + 108));
    float ds[16];
    for (int s = 0; s < 16; ++s) {
      const int low = (scales[s & 7] >> (4 * (s >> 3))) & 15;
      const int high = (scales[8 + (s & 3)] >> (2 * (s >> 2))) & 3;
      ds[s] = d * static_cast<float>((low | (high << 4)) - 32);
    }
    const float* aBlk = act + b * 256;
    for (int half = 0; half < 2; ++half) {
      const uint8_t* qH = qs + half * 32;
      const float* dsH = ds + half * 8;
      const float* aH = aBlk + half * 128;
      const __m128i b0 = _mm_set1_epi8(static_cast<char>(1 << (half * 4 + 0)));
      const __m128i b1 = _mm_set1_epi8(static_cast<char>(1 << (half * 4 + 1)));
      const __m128i b2 = _mm_set1_epi8(static_cast<char>(1 << (half * 4 + 2)));
      const __m128i b3 = _mm_set1_epi8(static_cast<char>(1 << (half * 4 + 3)));
      for (int off = 0; off < 32; off += 16) {
        const int sg = off >> 4;
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qH + off));
        const __m128i hm = _mm_loadu_si128(reinterpret_cast<const __m128i*>(hmask + off));
        const __m128i sub0 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm, b0), zero), four);
        const __m128i sub1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm, b1), zero), four);
        const __m128i sub2 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm, b2), zero), four);
        const __m128i sub3 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm, b3), zero), four);
        const __m128i q0 = _mm_sub_epi8(_mm_and_si128(raw, mask2), sub0);
        const __m128i q1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 2), mask2), sub1);
        const __m128i q2 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask2), sub2);
        const __m128i q3 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 6), mask2), sub3);
        const __m256 vd0 = _mm256_set1_ps(dsH[0 + sg]);
        const __m256 vd1 = _mm256_set1_ps(dsH[2 + sg]);
        const __m256 vd2 = _mm256_set1_ps(dsH[4 + sg]);
        const __m256 vd3 = _mm256_set1_ps(dsH[6 + sg]);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(aH + 0 + off + 0), _mm256_mul_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0))), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(aH + 0 + off + 8), _mm256_mul_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8)))), a1);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(aH + 32 + off + 0), _mm256_mul_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1))), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(aH + 32 + off + 8), _mm256_mul_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)))), a1);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(aH + 64 + off + 0), _mm256_mul_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q2))), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(aH + 64 + off + 8), _mm256_mul_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q2, 8)))), a1);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(aH + 96 + off + 0), _mm256_mul_ps(vd3, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q3))), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(aH + 96 + off + 8), _mm256_mul_ps(vd3, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q3, 8)))), a1);
      }
    }
  }
  return hsum256_(_mm256_add_ps(a0, a1));
}

static __attribute__((target("avx2,fma"))) void dotQ3_KPairAvx2Fma_(
    const float* act, const uint8_t* wRow0, const uint8_t* wRow1, sd::LongType numBlocks, float& out0, float& out1) {
  __m256 r0a = _mm256_setzero_ps(), r0b = _mm256_setzero_ps();
  __m256 r1a = _mm256_setzero_ps(), r1b = _mm256_setzero_ps();
  const __m128i mask2 = _mm_set1_epi8(0x03);
  const __m128i four = _mm_set1_epi8(4);
  const __m128i zero = _mm_setzero_si128();
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const uint8_t* blkA = wRow0 + b * 110;
    const uint8_t* blkB = wRow1 + b * 110;
    const float dA = fp16BitsToF32Exact_(readU16Le_(blkA + 108));
    const float dB = fp16BitsToF32Exact_(readU16Le_(blkB + 108));
    const uint8_t* scA = blkA + 96;
    const uint8_t* scB = blkB + 96;
    float dsA[16], dsB[16];
    for (int s = 0; s < 16; ++s) {
      const int lowA = (scA[s & 7] >> (4 * (s >> 3))) & 15;
      const int highA = (scA[8 + (s & 3)] >> (2 * (s >> 2))) & 3;
      dsA[s] = dA * static_cast<float>((lowA | (highA << 4)) - 32);
      const int lowB = (scB[s & 7] >> (4 * (s >> 3))) & 15;
      const int highB = (scB[8 + (s & 3)] >> (2 * (s >> 2))) & 3;
      dsB[s] = dB * static_cast<float>((lowB | (highB << 4)) - 32);
    }
    const float* aBlk = act + b * 256;
    for (int half = 0; half < 2; ++half) {
      const uint8_t* qAH = blkA + 32 + half * 32;
      const uint8_t* qBH = blkB + 32 + half * 32;
      const float* dsAH = dsA + half * 8;
      const float* dsBH = dsB + half * 8;
      const float* aH = aBlk + half * 128;
      const __m128i b0 = _mm_set1_epi8(static_cast<char>(1 << (half * 4 + 0)));
      const __m128i b1 = _mm_set1_epi8(static_cast<char>(1 << (half * 4 + 1)));
      const __m128i b2 = _mm_set1_epi8(static_cast<char>(1 << (half * 4 + 2)));
      const __m128i b3 = _mm_set1_epi8(static_cast<char>(1 << (half * 4 + 3)));
      for (int off = 0; off < 32; off += 16) {
        const int sg = off >> 4;
        const __m256 va00 = _mm256_loadu_ps(aH + 0 + off + 0);
        const __m256 va08 = _mm256_loadu_ps(aH + 0 + off + 8);
        const __m256 va10 = _mm256_loadu_ps(aH + 32 + off + 0);
        const __m256 va18 = _mm256_loadu_ps(aH + 32 + off + 8);
        const __m256 va20 = _mm256_loadu_ps(aH + 64 + off + 0);
        const __m256 va28 = _mm256_loadu_ps(aH + 64 + off + 8);
        const __m256 va30 = _mm256_loadu_ps(aH + 96 + off + 0);
        const __m256 va38 = _mm256_loadu_ps(aH + 96 + off + 8);
        {
          const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qAH + off));
          const __m128i hm = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blkA + off));
          const __m128i sub0 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm, b0), zero), four);
          const __m128i sub1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm, b1), zero), four);
          const __m128i sub2 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm, b2), zero), four);
          const __m128i sub3 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm, b3), zero), four);
          const __m128i q0 = _mm_sub_epi8(_mm_and_si128(raw, mask2), sub0);
          const __m128i q1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 2), mask2), sub1);
          const __m128i q2 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask2), sub2);
          const __m128i q3 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 6), mask2), sub3);
          const __m256 vd0 = _mm256_set1_ps(dsAH[0 + sg]);
          const __m256 vd1 = _mm256_set1_ps(dsAH[2 + sg]);
          const __m256 vd2 = _mm256_set1_ps(dsAH[4 + sg]);
          const __m256 vd3 = _mm256_set1_ps(dsAH[6 + sg]);
          r0a = _mm256_fmadd_ps(va00, _mm256_mul_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0))), r0a);
          r0b = _mm256_fmadd_ps(va08, _mm256_mul_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8)))), r0b);
          r0a = _mm256_fmadd_ps(va10, _mm256_mul_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1))), r0a);
          r0b = _mm256_fmadd_ps(va18, _mm256_mul_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)))), r0b);
          r0a = _mm256_fmadd_ps(va20, _mm256_mul_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q2))), r0a);
          r0b = _mm256_fmadd_ps(va28, _mm256_mul_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q2, 8)))), r0b);
          r0a = _mm256_fmadd_ps(va30, _mm256_mul_ps(vd3, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q3))), r0a);
          r0b = _mm256_fmadd_ps(va38, _mm256_mul_ps(vd3, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q3, 8)))), r0b);
        }
        {
          const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qBH + off));
          const __m128i hm = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blkB + off));
          const __m128i sub0 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm, b0), zero), four);
          const __m128i sub1 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm, b1), zero), four);
          const __m128i sub2 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm, b2), zero), four);
          const __m128i sub3 = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm, b3), zero), four);
          const __m128i q0 = _mm_sub_epi8(_mm_and_si128(raw, mask2), sub0);
          const __m128i q1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 2), mask2), sub1);
          const __m128i q2 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask2), sub2);
          const __m128i q3 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 6), mask2), sub3);
          const __m256 vd0 = _mm256_set1_ps(dsBH[0 + sg]);
          const __m256 vd1 = _mm256_set1_ps(dsBH[2 + sg]);
          const __m256 vd2 = _mm256_set1_ps(dsBH[4 + sg]);
          const __m256 vd3 = _mm256_set1_ps(dsBH[6 + sg]);
          r1a = _mm256_fmadd_ps(va00, _mm256_mul_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0))), r1a);
          r1b = _mm256_fmadd_ps(va08, _mm256_mul_ps(vd0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8)))), r1b);
          r1a = _mm256_fmadd_ps(va10, _mm256_mul_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1))), r1a);
          r1b = _mm256_fmadd_ps(va18, _mm256_mul_ps(vd1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)))), r1b);
          r1a = _mm256_fmadd_ps(va20, _mm256_mul_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q2))), r1a);
          r1b = _mm256_fmadd_ps(va28, _mm256_mul_ps(vd2, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q2, 8)))), r1b);
          r1a = _mm256_fmadd_ps(va30, _mm256_mul_ps(vd3, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q3))), r1a);
          r1b = _mm256_fmadd_ps(va38, _mm256_mul_ps(vd3, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q3, 8)))), r1b);
        }
      }
    }
  }
  out0 = hsum256_(_mm256_add_ps(r0a, r0b));
  out1 = hsum256_(_mm256_add_ps(r1a, r1b));
}

static bool hasFusedDotAvx2Fma_(int quantType) {
  switch (quantType) {
    case 0: case 1: case 2: case 3: case 4: case 6: case 7: case 8: case 9: case 10: return true;
    default: return false;
  }
}

static float dotFusedSingleAvx2Fma_(const float* act, const uint8_t* wRow, sd::LongType numBlocks, int quantType) {
  switch (quantType) {
    case 0: return dotQ4_0SingleAvx2Fma_(act, wRow, numBlocks);
    case 1: return dotQ4_1SingleAvx2Fma_(act, wRow, numBlocks);
    case 2: return dotQ5_0SingleAvx2Fma_(act, wRow, numBlocks);
    case 3: return dotQ5_1SingleAvx2Fma_(act, wRow, numBlocks);
    case 4: return dotQ8_0SingleAvx2Fma_(act, wRow, numBlocks);
    case 6: return dotQ2_KSingleAvx2Fma_(act, wRow, numBlocks);
    case 7: return dotQ3_KSingleAvx2Fma_(act, wRow, numBlocks);
    case 8: return dotQ4_KSingleAvx2Fma_(act, wRow, numBlocks);
    case 9: return dotQ5_KSingleAvx2Fma_(act, wRow, numBlocks);
    case 10: return dotQ6_KSingleAvx2Fma_(act, wRow, numBlocks);
    default: return 0.0f;
  }
}

static void dotFusedPairAvx2Fma_(const float* act, const uint8_t* wRow0, const uint8_t* wRow1,
                                  sd::LongType numBlocks, int quantType, float& out0, float& out1) {
  switch (quantType) {
    case 0: dotQ4_0PairAvx2Fma_(act, wRow0, wRow1, numBlocks, out0, out1); return;
    case 1: dotQ4_1PairAvx2Fma_(act, wRow0, wRow1, numBlocks, out0, out1); return;
    case 2: dotQ5_0PairAvx2Fma_(act, wRow0, wRow1, numBlocks, out0, out1); return;
    case 3: dotQ5_1PairAvx2Fma_(act, wRow0, wRow1, numBlocks, out0, out1); return;
    case 4: dotQ8_0PairAvx2Fma_(act, wRow0, wRow1, numBlocks, out0, out1); return;
    case 6: dotQ2_KPairAvx2Fma_(act, wRow0, wRow1, numBlocks, out0, out1); return;
    case 7: dotQ3_KPairAvx2Fma_(act, wRow0, wRow1, numBlocks, out0, out1); return;
    case 8: dotQ4_KPairAvx2Fma_(act, wRow0, wRow1, numBlocks, out0, out1); return;
    case 9: dotQ5_KPairAvx2Fma_(act, wRow0, wRow1, numBlocks, out0, out1); return;
    case 10: dotQ6_KPairAvx2Fma_(act, wRow0, wRow1, numBlocks, out0, out1); return;
    default: return;
  }
}
#endif  // SD_GGML_QMATMUL_X86_AVX2

#if defined(SD_GGML_QMATMUL_ARM64_NEON)

SD_INLINE void decodeKScalesPairNeon_(
    const uint8_t* scales, int pair, int& sc0, int& mn0, int& sc1, int& mn1) {
  const int s0 = pair * 2;
  const int s1 = s0 + 1;
  if (s0 < 4) {
    sc0 = scales[s0] & 63;
    mn0 = scales[4 + s0] & 63;
    sc1 = scales[s1] & 63;
    mn1 = scales[4 + s1] & 63;
  } else {
    sc0 = (scales[8 + (s0 - 4)] & 15) | ((scales[s0 - 4] >> 6) << 4);
    mn0 = (scales[8 + (s0 - 4)] >> 4) | ((scales[4 + (s0 - 4)] >> 6) << 4);
    sc1 = (scales[8 + (s1 - 4)] & 15) | ((scales[s1 - 4] >> 6) << 4);
    mn1 = (scales[8 + (s1 - 4)] >> 4) | ((scales[4 + (s1 - 4)] >> 6) << 4);
  }
}

static inline float dotF32Neon_(const float* a, const float* b, int n) {
  float32x4_t s0 = vdupq_n_f32(0.0f);
  float32x4_t s1 = vdupq_n_f32(0.0f);
  float32x4_t s2 = vdupq_n_f32(0.0f);
  float32x4_t s3 = vdupq_n_f32(0.0f);
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    s0 = vfmaq_f32(s0, vld1q_f32(a + i + 0), vld1q_f32(b + i + 0));
    s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
    s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
  }
  float32x4_t sum = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
  for (; i + 4 <= n; i += 4) {
    sum = vfmaq_f32(sum, vld1q_f32(a + i), vld1q_f32(b + i));
  }
  float res = vaddvq_f32(sum);
  for (; i < n; ++i) res += a[i] * b[i];
  return res;
}

static inline void dotF32Neonx4_(
    const float* a0, const float* a1, const float* a2, const float* a3,
    const float* b, int n, float& acc0, float& acc1, float& acc2, float& acc3) {
  float32x4_t s0 = vdupq_n_f32(0.0f);
  float32x4_t s1 = vdupq_n_f32(0.0f);
  float32x4_t s2 = vdupq_n_f32(0.0f);
  float32x4_t s3 = vdupq_n_f32(0.0f);
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    const float32x4_t vb = vld1q_f32(b + i);
    s0 = vfmaq_f32(s0, vld1q_f32(a0 + i), vb);
    s1 = vfmaq_f32(s1, vld1q_f32(a1 + i), vb);
    s2 = vfmaq_f32(s2, vld1q_f32(a2 + i), vb);
    s3 = vfmaq_f32(s3, vld1q_f32(a3 + i), vb);
  }
  acc0 += vaddvq_f32(s0);
  acc1 += vaddvq_f32(s1);
  acc2 += vaddvq_f32(s2);
  acc3 += vaddvq_f32(s3);
  for (; i < n; ++i) {
    const float bv = b[i];
    acc0 += a0[i] * bv;
    acc1 += a1[i] * bv;
    acc2 += a2[i] * bv;
    acc3 += a3[i] * bv;
  }
}

// Accumulate dot(act[0..15], u8[0..15]) into two float32x4_t lanes (reusing loaded act vectors).
SD_INLINE void neonDotU8x16_(
    const float32x4_t a0, const float32x4_t a1, const float32x4_t a2, const float32x4_t a3,
    uint8x16_t q, float32x4_t& acc0, float32x4_t& acc1) {
  const uint16x8_t lo16 = vmovl_u8(vget_low_u8(q));
  const uint16x8_t hi16 = vmovl_u8(vget_high_u8(q));
  acc0 = vfmaq_f32(acc0, a0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))));
  acc1 = vfmaq_f32(acc1, a1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))));
  acc0 = vfmaq_f32(acc0, a2, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))));
  acc1 = vfmaq_f32(acc1, a3, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))));
}

SD_INLINE void neonDotS8x16_(
    const float32x4_t a0, const float32x4_t a1, const float32x4_t a2, const float32x4_t a3,
    int8x16_t q, float32x4_t& acc0, float32x4_t& acc1) {
  const int16x8_t lo16 = vmovl_s8(vget_low_s8(q));
  const int16x8_t hi16 = vmovl_s8(vget_high_s8(q));
  acc0 = vfmaq_f32(acc0, a0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))));
  acc1 = vfmaq_f32(acc1, a1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))));
  acc0 = vfmaq_f32(acc0, a2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))));
  acc1 = vfmaq_f32(acc1, a3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))));
}

static void dequantQ4_0Neon_(const uint8_t* block, float* dst) {
  const float32x4_t vd = vdupq_n_f32(fp16BitsToF32Exact_(readU16Le_(block)));
  const uint8x16_t maskLow = vdupq_n_u8(0x0F);
  const int8x16_t bias8 = vdupq_n_s8(8);
  const uint8x16_t raw = vld1q_u8(block + 2);
  const int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, maskLow)), bias8);
  const int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), bias8);
  const int16x8_t lo0 = vmovl_s8(vget_low_s8(lo));
  const int16x8_t lo1 = vmovl_s8(vget_high_s8(lo));
  const int16x8_t hi0 = vmovl_s8(vget_low_s8(hi));
  const int16x8_t hi1 = vmovl_s8(vget_high_s8(hi));
  vst1q_f32(dst + 0, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0)))));
  vst1q_f32(dst + 4, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0)))));
  vst1q_f32(dst + 8, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1)))));
  vst1q_f32(dst + 12, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1)))));
  vst1q_f32(dst + 16, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0)))));
  vst1q_f32(dst + 20, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0)))));
  vst1q_f32(dst + 24, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1)))));
  vst1q_f32(dst + 28, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1)))));
}

static void dequantQ8_0Neon_(const uint8_t* block, float* dst) {
  const float32x4_t vd = vdupq_n_f32(fp16BitsToF32Exact_(readU16Le_(block)));
  for (int off = 0; off < 32; off += 16) {
    const int8x16_t raw = vld1q_s8(reinterpret_cast<const int8_t*>(block + 2 + off));
    const int16x8_t lo = vmovl_s8(vget_low_s8(raw));
    const int16x8_t hi = vmovl_s8(vget_high_s8(raw));
    vst1q_f32(dst + off + 0, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo)))));
    vst1q_f32(dst + off + 4, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo)))));
    vst1q_f32(dst + off + 8, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi)))));
    vst1q_f32(dst + off + 12, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi)))));
  }
}

static void dequantQ4_KNeon_(const uint8_t* block, float* dst) {
  const float d = fp16BitsToF32Exact_(readU16Le_(block));
  const float dmin = fp16BitsToF32Exact_(readU16Le_(block + 2));
  const uint8_t* scales = block + 4;
  const uint8_t* qs = block + 16;
  const uint8x16_t maskLow = vdupq_n_u8(0x0F);
  for (int pair = 0; pair < 4; ++pair) {
    int sc0, mn0, sc1, mn1;
    decodeKScalesPairNeon_(scales, pair, sc0, mn0, sc1, mn1);
    const float32x4_t vd0 = vdupq_n_f32(d * static_cast<float>(sc0));
    const float32x4_t vm0 = vdupq_n_f32(-(dmin * static_cast<float>(mn0)));
    const float32x4_t vd1 = vdupq_n_f32(d * static_cast<float>(sc1));
    const float32x4_t vm1 = vdupq_n_f32(-(dmin * static_cast<float>(mn1)));
    const uint8_t* qp = qs + pair * 32;
    float* out0 = dst + pair * 64;
    float* out1 = out0 + 32;
    for (int off = 0; off < 32; off += 16) {
      const uint8x16_t raw = vld1q_u8(qp + off);
      const uint8x16_t lo = vandq_u8(raw, maskLow);
      const uint8x16_t hi = vshrq_n_u8(raw, 4);
      const uint16x8_t l0 = vmovl_u8(vget_low_u8(lo));
      const uint16x8_t l1 = vmovl_u8(vget_high_u8(lo));
      const uint16x8_t h0 = vmovl_u8(vget_low_u8(hi));
      const uint16x8_t h1 = vmovl_u8(vget_high_u8(hi));
      vst1q_f32(out0 + off + 0, vfmaq_f32(vm0, vd0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(l0)))));
      vst1q_f32(out0 + off + 4, vfmaq_f32(vm0, vd0, vcvtq_f32_u32(vmovl_u16(vget_high_u16(l0)))));
      vst1q_f32(out0 + off + 8, vfmaq_f32(vm0, vd0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(l1)))));
      vst1q_f32(out0 + off + 12, vfmaq_f32(vm0, vd0, vcvtq_f32_u32(vmovl_u16(vget_high_u16(l1)))));
      vst1q_f32(out1 + off + 0, vfmaq_f32(vm1, vd1, vcvtq_f32_u32(vmovl_u16(vget_low_u16(h0)))));
      vst1q_f32(out1 + off + 4, vfmaq_f32(vm1, vd1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(h0)))));
      vst1q_f32(out1 + off + 8, vfmaq_f32(vm1, vd1, vcvtq_f32_u32(vmovl_u16(vget_low_u16(h1)))));
      vst1q_f32(out1 + off + 12, vfmaq_f32(vm1, vd1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(h1)))));
    }
  }
}

static void dequantQ6_KNeon_(const uint8_t* block, float* dst) {
  const float d = fp16BitsToF32Exact_(readU16Le_(block + 208));
  const int8_t* sc = reinterpret_cast<const int8_t*>(block + 192);
  const uint8x16_t mask4 = vdupq_n_u8(0x0F);
  const uint8x16_t mask2 = vdupq_n_u8(0x03);
  const int8x16_t bias32 = vdupq_n_s8(32);
  for (int half = 0; half < 2; ++half) {
    const uint8_t* ql = block + half * 64;
    const uint8_t* qh = block + 128 + half * 32;
    const int8_t* scH = sc + half * 8;
    float* outH = dst + half * 128;
    for (int off = 0; off < 32; off += 16) {
      const int sg = off >> 4;
      const uint8x16_t ql0 = vld1q_u8(ql + off);
      const uint8x16_t ql1 = vld1q_u8(ql + 32 + off);
      const uint8x16_t qhV = vld1q_u8(qh + off);
      const int8x16_t q[4] = {
          vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, mask4), vshlq_n_u8(vandq_u8(qhV, mask2), 4))), bias32),
          vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, mask4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhV, 2), mask2), 4))), bias32),
          vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhV, 4), mask2), 4))), bias32),
          vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vshrq_n_u8(qhV, 6), 4))), bias32)
      };
      const float32x4_t vd[4] = {
          vdupq_n_f32(d * static_cast<float>(scH[0 + sg])),
          vdupq_n_f32(d * static_cast<float>(scH[2 + sg])),
          vdupq_n_f32(d * static_cast<float>(scH[4 + sg])),
          vdupq_n_f32(d * static_cast<float>(scH[6 + sg]))
      };
      for (int g = 0; g < 4; ++g) {
        const int16x8_t lo = vmovl_s8(vget_low_s8(q[g]));
        const int16x8_t hi = vmovl_s8(vget_high_s8(q[g]));
        float* o = outH + g * 32 + off;
        vst1q_f32(o + 0, vmulq_f32(vd[g], vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo)))));
        vst1q_f32(o + 4, vmulq_f32(vd[g], vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo)))));
        vst1q_f32(o + 8, vmulq_f32(vd[g], vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi)))));
        vst1q_f32(o + 12, vmulq_f32(vd[g], vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi)))));
      }
    }
  }
}

static float dotQ4_KSingleNeon_(const float* act, const uint8_t* wRow, sd::LongType numBlocks) {
  const uint8x16_t maskLow = vdupq_n_u8(0x0F);
  float total = 0.0f;
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const uint8_t* blk = wRow + b * 144;
    const float* aBlk = act + b * 256;
    const float d = fp16BitsToF32Exact_(readU16Le_(blk));
    const float dmin = fp16BitsToF32Exact_(readU16Le_(blk + 2));
    const uint8_t* scales = blk + 4;
    const uint8_t* qs = blk + 16;
    for (int pair = 0; pair < 4; ++pair) {
      int sc0, mn0, sc1, mn1;
      decodeKScalesPairNeon_(scales, pair, sc0, mn0, sc1, mn1);
      const uint8_t* qp = qs + pair * 32;
      const float* a0 = aBlk + pair * 64;
      const float* a1 = a0 + 32;
      float32x4_t dot0a = vdupq_n_f32(0.0f), dot0b = vdupq_n_f32(0.0f);
      float32x4_t dot1a = vdupq_n_f32(0.0f), dot1b = vdupq_n_f32(0.0f);
      float32x4_t sumA0 = vdupq_n_f32(0.0f), sumA1 = vdupq_n_f32(0.0f);
      for (int off = 0; off < 32; off += 16) {
        const float32x4_t va00 = vld1q_f32(a0 + off + 0);
        const float32x4_t va04 = vld1q_f32(a0 + off + 4);
        const float32x4_t va08 = vld1q_f32(a0 + off + 8);
        const float32x4_t va0c = vld1q_f32(a0 + off + 12);
        const float32x4_t va10 = vld1q_f32(a1 + off + 0);
        const float32x4_t va14 = vld1q_f32(a1 + off + 4);
        const float32x4_t va18 = vld1q_f32(a1 + off + 8);
        const float32x4_t va1c = vld1q_f32(a1 + off + 12);
        sumA0 = vaddq_f32(sumA0, vaddq_f32(vaddq_f32(va00, va04), vaddq_f32(va08, va0c)));
        sumA1 = vaddq_f32(sumA1, vaddq_f32(vaddq_f32(va10, va14), vaddq_f32(va18, va1c)));
        const uint8x16_t raw = vld1q_u8(qp + off);
        neonDotU8x16_(va00, va04, va08, va0c, vandq_u8(raw, maskLow), dot0a, dot0b);
        neonDotU8x16_(va10, va14, va18, va1c, vshrq_n_u8(raw, 4), dot1a, dot1b);
      }
      total += (d * static_cast<float>(sc0)) * vaddvq_f32(vaddq_f32(dot0a, dot0b))
             - (dmin * static_cast<float>(mn0)) * vaddvq_f32(sumA0)
             + (d * static_cast<float>(sc1)) * vaddvq_f32(vaddq_f32(dot1a, dot1b))
             - (dmin * static_cast<float>(mn1)) * vaddvq_f32(sumA1);
    }
  }
  return total;
}

static void dotQ4_KPairNeon_(
    const float* act, const uint8_t* wRow0, const uint8_t* wRow1, sd::LongType numBlocks,
    float& out0, float& out1) {
  const uint8x16_t maskLow = vdupq_n_u8(0x0F);
  float total0 = 0.0f, total1 = 0.0f;
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    if (b + 2 < numBlocks) {
      __builtin_prefetch(wRow0 + (b + 2) * 144, 0, 0);
      __builtin_prefetch(wRow1 + (b + 2) * 144, 0, 0);
    }
    const uint8_t* blk0 = wRow0 + b * 144;
    const uint8_t* blk1 = wRow1 + b * 144;
    const float* aBlk = act + b * 256;
    const float dA = fp16BitsToF32Exact_(readU16Le_(blk0));
    const float dmA = fp16BitsToF32Exact_(readU16Le_(blk0 + 2));
    const float dB = fp16BitsToF32Exact_(readU16Le_(blk1));
    const float dmB = fp16BitsToF32Exact_(readU16Le_(blk1 + 2));
    const uint8_t* scalesA = blk0 + 4;
    const uint8_t* scalesB = blk1 + 4;
    const uint8_t* qsA = blk0 + 16;
    const uint8_t* qsB = blk1 + 16;
    for (int pair = 0; pair < 4; ++pair) {
      int scA0, mnA0, scA1, mnA1, scB0, mnB0, scB1, mnB1;
      decodeKScalesPairNeon_(scalesA, pair, scA0, mnA0, scA1, mnA1);
      decodeKScalesPairNeon_(scalesB, pair, scB0, mnB0, scB1, mnB1);
      const uint8_t* qpA = qsA + pair * 32;
      const uint8_t* qpB = qsB + pair * 32;
      const float* a0 = aBlk + pair * 64;
      const float* a1 = a0 + 32;
      float32x4_t dotA0a = vdupq_n_f32(0.0f), dotA0b = vdupq_n_f32(0.0f);
      float32x4_t dotA1a = vdupq_n_f32(0.0f), dotA1b = vdupq_n_f32(0.0f);
      float32x4_t dotB0a = vdupq_n_f32(0.0f), dotB0b = vdupq_n_f32(0.0f);
      float32x4_t dotB1a = vdupq_n_f32(0.0f), dotB1b = vdupq_n_f32(0.0f);
      float32x4_t sumA0 = vdupq_n_f32(0.0f), sumA1 = vdupq_n_f32(0.0f);
      for (int off = 0; off < 32; off += 16) {
        const float32x4_t va00 = vld1q_f32(a0 + off + 0);
        const float32x4_t va04 = vld1q_f32(a0 + off + 4);
        const float32x4_t va08 = vld1q_f32(a0 + off + 8);
        const float32x4_t va0c = vld1q_f32(a0 + off + 12);
        const float32x4_t va10 = vld1q_f32(a1 + off + 0);
        const float32x4_t va14 = vld1q_f32(a1 + off + 4);
        const float32x4_t va18 = vld1q_f32(a1 + off + 8);
        const float32x4_t va1c = vld1q_f32(a1 + off + 12);
        sumA0 = vaddq_f32(sumA0, vaddq_f32(vaddq_f32(va00, va04), vaddq_f32(va08, va0c)));
        sumA1 = vaddq_f32(sumA1, vaddq_f32(vaddq_f32(va10, va14), vaddq_f32(va18, va1c)));
        const uint8x16_t rawA = vld1q_u8(qpA + off);
        neonDotU8x16_(va00, va04, va08, va0c, vandq_u8(rawA, maskLow), dotA0a, dotA0b);
        neonDotU8x16_(va10, va14, va18, va1c, vshrq_n_u8(rawA, 4), dotA1a, dotA1b);
        const uint8x16_t rawB = vld1q_u8(qpB + off);
        neonDotU8x16_(va00, va04, va08, va0c, vandq_u8(rawB, maskLow), dotB0a, dotB0b);
        neonDotU8x16_(va10, va14, va18, va1c, vshrq_n_u8(rawB, 4), dotB1a, dotB1b);
      }
      const float sA0 = vaddvq_f32(sumA0);
      const float sA1 = vaddvq_f32(sumA1);
      total0 += (dA * static_cast<float>(scA0)) * vaddvq_f32(vaddq_f32(dotA0a, dotA0b))
              - (dmA * static_cast<float>(mnA0)) * sA0
              + (dA * static_cast<float>(scA1)) * vaddvq_f32(vaddq_f32(dotA1a, dotA1b))
              - (dmA * static_cast<float>(mnA1)) * sA1;
      total1 += (dB * static_cast<float>(scB0)) * vaddvq_f32(vaddq_f32(dotB0a, dotB0b))
              - (dmB * static_cast<float>(mnB0)) * sA0
              + (dB * static_cast<float>(scB1)) * vaddvq_f32(vaddq_f32(dotB1a, dotB1b))
              - (dmB * static_cast<float>(mnB1)) * sA1;
    }
  }
  out0 = total0;
  out1 = total1;
}

static void dotQ4_KQuadNeon_(
    const float* act,
    const uint8_t* wRow0, const uint8_t* wRow1, const uint8_t* wRow2, const uint8_t* wRow3,
    sd::LongType numBlocks,
    float& out0, float& out1, float& out2, float& out3) {
  const uint8x16_t maskLow = vdupq_n_u8(0x0F);
  float total0 = 0.0f, total1 = 0.0f, total2 = 0.0f, total3 = 0.0f;
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    if (b + 2 < numBlocks) {
      __builtin_prefetch(wRow0 + (b + 2) * 144, 0, 0);
      __builtin_prefetch(wRow1 + (b + 2) * 144, 0, 0);
      __builtin_prefetch(wRow2 + (b + 2) * 144, 0, 0);
      __builtin_prefetch(wRow3 + (b + 2) * 144, 0, 0);
    }
    const uint8_t* blk0 = wRow0 + b * 144;
    const uint8_t* blk1 = wRow1 + b * 144;
    const uint8_t* blk2 = wRow2 + b * 144;
    const uint8_t* blk3 = wRow3 + b * 144;
    const float* aBlk = act + b * 256;
    const float d0 = fp16BitsToF32Exact_(readU16Le_(blk0));
    const float dm0 = fp16BitsToF32Exact_(readU16Le_(blk0 + 2));
    const float d1 = fp16BitsToF32Exact_(readU16Le_(blk1));
    const float dm1 = fp16BitsToF32Exact_(readU16Le_(blk1 + 2));
    const float d2 = fp16BitsToF32Exact_(readU16Le_(blk2));
    const float dm2 = fp16BitsToF32Exact_(readU16Le_(blk2 + 2));
    const float d3 = fp16BitsToF32Exact_(readU16Le_(blk3));
    const float dm3 = fp16BitsToF32Exact_(readU16Le_(blk3 + 2));
    const uint8_t* scales0 = blk0 + 4;
    const uint8_t* scales1 = blk1 + 4;
    const uint8_t* scales2 = blk2 + 4;
    const uint8_t* scales3 = blk3 + 4;
    const uint8_t* qs0 = blk0 + 16;
    const uint8_t* qs1 = blk1 + 16;
    const uint8_t* qs2 = blk2 + 16;
    const uint8_t* qs3 = blk3 + 16;
    for (int pair = 0; pair < 4; ++pair) {
      int sc00, mn00, sc01, mn01, sc10, mn10, sc11, mn11;
      int sc20, mn20, sc21, mn21, sc30, mn30, sc31, mn31;
      decodeKScalesPairNeon_(scales0, pair, sc00, mn00, sc01, mn01);
      decodeKScalesPairNeon_(scales1, pair, sc10, mn10, sc11, mn11);
      decodeKScalesPairNeon_(scales2, pair, sc20, mn20, sc21, mn21);
      decodeKScalesPairNeon_(scales3, pair, sc30, mn30, sc31, mn31);
      const uint8_t* qp0 = qs0 + pair * 32;
      const uint8_t* qp1 = qs1 + pair * 32;
      const uint8_t* qp2 = qs2 + pair * 32;
      const uint8_t* qp3 = qs3 + pair * 32;
      const float* a0 = aBlk + pair * 64;
      const float* a1 = a0 + 32;
      float32x4_t dot00a = vdupq_n_f32(0.0f), dot00b = vdupq_n_f32(0.0f);
      float32x4_t dot01a = vdupq_n_f32(0.0f), dot01b = vdupq_n_f32(0.0f);
      float32x4_t dot10a = vdupq_n_f32(0.0f), dot10b = vdupq_n_f32(0.0f);
      float32x4_t dot11a = vdupq_n_f32(0.0f), dot11b = vdupq_n_f32(0.0f);
      float32x4_t dot20a = vdupq_n_f32(0.0f), dot20b = vdupq_n_f32(0.0f);
      float32x4_t dot21a = vdupq_n_f32(0.0f), dot21b = vdupq_n_f32(0.0f);
      float32x4_t dot30a = vdupq_n_f32(0.0f), dot30b = vdupq_n_f32(0.0f);
      float32x4_t dot31a = vdupq_n_f32(0.0f), dot31b = vdupq_n_f32(0.0f);
      float32x4_t sumA0 = vdupq_n_f32(0.0f), sumA1 = vdupq_n_f32(0.0f);
      for (int off = 0; off < 32; off += 16) {
        const float32x4_t va00 = vld1q_f32(a0 + off + 0);
        const float32x4_t va04 = vld1q_f32(a0 + off + 4);
        const float32x4_t va08 = vld1q_f32(a0 + off + 8);
        const float32x4_t va0c = vld1q_f32(a0 + off + 12);
        const float32x4_t va10 = vld1q_f32(a1 + off + 0);
        const float32x4_t va14 = vld1q_f32(a1 + off + 4);
        const float32x4_t va18 = vld1q_f32(a1 + off + 8);
        const float32x4_t va1c = vld1q_f32(a1 + off + 12);
        sumA0 = vaddq_f32(sumA0, vaddq_f32(vaddq_f32(va00, va04), vaddq_f32(va08, va0c)));
        sumA1 = vaddq_f32(sumA1, vaddq_f32(vaddq_f32(va10, va14), vaddq_f32(va18, va1c)));
        const uint8x16_t raw0 = vld1q_u8(qp0 + off);
        neonDotU8x16_(va00, va04, va08, va0c, vandq_u8(raw0, maskLow), dot00a, dot00b);
        neonDotU8x16_(va10, va14, va18, va1c, vshrq_n_u8(raw0, 4), dot01a, dot01b);
        const uint8x16_t raw1 = vld1q_u8(qp1 + off);
        neonDotU8x16_(va00, va04, va08, va0c, vandq_u8(raw1, maskLow), dot10a, dot10b);
        neonDotU8x16_(va10, va14, va18, va1c, vshrq_n_u8(raw1, 4), dot11a, dot11b);
        const uint8x16_t raw2 = vld1q_u8(qp2 + off);
        neonDotU8x16_(va00, va04, va08, va0c, vandq_u8(raw2, maskLow), dot20a, dot20b);
        neonDotU8x16_(va10, va14, va18, va1c, vshrq_n_u8(raw2, 4), dot21a, dot21b);
        const uint8x16_t raw3 = vld1q_u8(qp3 + off);
        neonDotU8x16_(va00, va04, va08, va0c, vandq_u8(raw3, maskLow), dot30a, dot30b);
        neonDotU8x16_(va10, va14, va18, va1c, vshrq_n_u8(raw3, 4), dot31a, dot31b);
      }
      const float sA0 = vaddvq_f32(sumA0);
      const float sA1 = vaddvq_f32(sumA1);
      total0 += (d0 * static_cast<float>(sc00)) * vaddvq_f32(vaddq_f32(dot00a, dot00b))
              - (dm0 * static_cast<float>(mn00)) * sA0
              + (d0 * static_cast<float>(sc01)) * vaddvq_f32(vaddq_f32(dot01a, dot01b))
              - (dm0 * static_cast<float>(mn01)) * sA1;
      total1 += (d1 * static_cast<float>(sc10)) * vaddvq_f32(vaddq_f32(dot10a, dot10b))
              - (dm1 * static_cast<float>(mn10)) * sA0
              + (d1 * static_cast<float>(sc11)) * vaddvq_f32(vaddq_f32(dot11a, dot11b))
              - (dm1 * static_cast<float>(mn11)) * sA1;
      total2 += (d2 * static_cast<float>(sc20)) * vaddvq_f32(vaddq_f32(dot20a, dot20b))
              - (dm2 * static_cast<float>(mn20)) * sA0
              + (d2 * static_cast<float>(sc21)) * vaddvq_f32(vaddq_f32(dot21a, dot21b))
              - (dm2 * static_cast<float>(mn21)) * sA1;
      total3 += (d3 * static_cast<float>(sc30)) * vaddvq_f32(vaddq_f32(dot30a, dot30b))
              - (dm3 * static_cast<float>(mn30)) * sA0
              + (d3 * static_cast<float>(sc31)) * vaddvq_f32(vaddq_f32(dot31a, dot31b))
              - (dm3 * static_cast<float>(mn31)) * sA1;
    }
  }
  out0 = total0;
  out1 = total1;
  out2 = total2;
  out3 = total3;
}

static float dotQ6_KSingleNeon_(const float* act, const uint8_t* wRow, sd::LongType numBlocks) {
  const uint8x16_t mask4 = vdupq_n_u8(0x0F);
  const uint8x16_t mask2 = vdupq_n_u8(0x03);
  const int8x16_t bias32 = vdupq_n_s8(32);
  float total = 0.0f;
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const uint8_t* blk = wRow + b * 210;
    const float* aBlk = act + b * 256;
    const float d = fp16BitsToF32Exact_(readU16Le_(blk + 208));
    const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
    for (int half = 0; half < 2; ++half) {
      const uint8_t* ql = blk + half * 64;
      const uint8_t* qh = blk + 128 + half * 32;
      const int8_t* scH = sc + half * 8;
      const float* aH = aBlk + half * 128;
      for (int off = 0; off < 32; off += 16) {
        const int sg = off >> 4;
        const uint8x16_t ql0 = vld1q_u8(ql + off);
        const uint8x16_t ql1 = vld1q_u8(ql + 32 + off);
        const uint8x16_t qhV = vld1q_u8(qh + off);
        const int8x16_t q[4] = {
            vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, mask4), vshlq_n_u8(vandq_u8(qhV, mask2), 4))), bias32),
            vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, mask4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhV, 2), mask2), 4))), bias32),
            vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhV, 4), mask2), 4))), bias32),
            vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vshrq_n_u8(qhV, 6), 4))), bias32)
        };
        for (int g = 0; g < 4; ++g) {
          const float* ag = aH + g * 32 + off;
          float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
          neonDotS8x16_(vld1q_f32(ag + 0), vld1q_f32(ag + 4), vld1q_f32(ag + 8), vld1q_f32(ag + 12),
                        q[g], acc0, acc1);
          total += (d * static_cast<float>(scH[g * 2 + sg])) * vaddvq_f32(vaddq_f32(acc0, acc1));
        }
      }
    }
  }
  return total;
}

static void dotQ6_KPairNeon_(
    const float* act, const uint8_t* wRow0, const uint8_t* wRow1, sd::LongType numBlocks,
    float& out0, float& out1) {
  const uint8x16_t mask4 = vdupq_n_u8(0x0F);
  const uint8x16_t mask2 = vdupq_n_u8(0x03);
  const int8x16_t bias32 = vdupq_n_s8(32);
  float total0 = 0.0f, total1 = 0.0f;
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const uint8_t* blk0 = wRow0 + b * 210;
    const uint8_t* blk1 = wRow1 + b * 210;
    const float* aBlk = act + b * 256;
    const float dA = fp16BitsToF32Exact_(readU16Le_(blk0 + 208));
    const float dB = fp16BitsToF32Exact_(readU16Le_(blk1 + 208));
    const int8_t* scA = reinterpret_cast<const int8_t*>(blk0 + 192);
    const int8_t* scB = reinterpret_cast<const int8_t*>(blk1 + 192);
    for (int half = 0; half < 2; ++half) {
      const uint8_t* qlAH = blk0 + half * 64;
      const uint8_t* qhAH = blk0 + 128 + half * 32;
      const int8_t* scAH = scA + half * 8;
      const uint8_t* qlBH = blk1 + half * 64;
      const uint8_t* qhBH = blk1 + 128 + half * 32;
      const int8_t* scBH = scB + half * 8;
      const float* aH = aBlk + half * 128;
      for (int off = 0; off < 32; off += 16) {
        const int sg = off >> 4;
        const uint8x16_t qlA0 = vld1q_u8(qlAH + off);
        const uint8x16_t qlA1 = vld1q_u8(qlAH + 32 + off);
        const uint8x16_t qhAV = vld1q_u8(qhAH + off);
        const uint8x16_t qlB0 = vld1q_u8(qlBH + off);
        const uint8x16_t qlB1 = vld1q_u8(qlBH + 32 + off);
        const uint8x16_t qhBV = vld1q_u8(qhBH + off);
        const int8x16_t qA[4] = {
            vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qlA0, mask4), vshlq_n_u8(vandq_u8(qhAV, mask2), 4))), bias32),
            vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qlA1, mask4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhAV, 2), mask2), 4))), bias32),
            vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qlA0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhAV, 4), mask2), 4))), bias32),
            vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qlA1, 4), vshlq_n_u8(vshrq_n_u8(qhAV, 6), 4))), bias32)
        };
        const int8x16_t qB[4] = {
            vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qlB0, mask4), vshlq_n_u8(vandq_u8(qhBV, mask2), 4))), bias32),
            vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qlB1, mask4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhBV, 2), mask2), 4))), bias32),
            vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qlB0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhBV, 4), mask2), 4))), bias32),
            vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qlB1, 4), vshlq_n_u8(vshrq_n_u8(qhBV, 6), 4))), bias32)
        };
        for (int g = 0; g < 4; ++g) {
          const float* ag = aH + g * 32 + off;
          const float32x4_t va0 = vld1q_f32(ag + 0);
          const float32x4_t va4 = vld1q_f32(ag + 4);
          const float32x4_t va8 = vld1q_f32(ag + 8);
          const float32x4_t vac = vld1q_f32(ag + 12);
          float32x4_t accA0 = vdupq_n_f32(0.0f), accA1 = vdupq_n_f32(0.0f);
          float32x4_t accB0 = vdupq_n_f32(0.0f), accB1 = vdupq_n_f32(0.0f);
          neonDotS8x16_(va0, va4, va8, vac, qA[g], accA0, accA1);
          neonDotS8x16_(va0, va4, va8, vac, qB[g], accB0, accB1);
          total0 += (dA * static_cast<float>(scAH[g * 2 + sg])) * vaddvq_f32(vaddq_f32(accA0, accA1));
          total1 += (dB * static_cast<float>(scBH[g * 2 + sg])) * vaddvq_f32(vaddq_f32(accB0, accB1));
        }
      }
    }
  }
  out0 = total0;
  out1 = total1;
}

static float dotQ8_0SingleNeon_(const float* act, const uint8_t* wRow, sd::LongType numBlocks) {
  float total = 0.0f;
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const uint8_t* blk = wRow + b * 34;
    const float* a = act + b * 32;
    const float d = fp16BitsToF32Exact_(readU16Le_(blk));
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    neonDotS8x16_(vld1q_f32(a + 0), vld1q_f32(a + 4), vld1q_f32(a + 8), vld1q_f32(a + 12),
                  vld1q_s8(reinterpret_cast<const int8_t*>(blk + 2)), acc0, acc1);
    neonDotS8x16_(vld1q_f32(a + 16), vld1q_f32(a + 20), vld1q_f32(a + 24), vld1q_f32(a + 28),
                  vld1q_s8(reinterpret_cast<const int8_t*>(blk + 18)), acc0, acc1);
    total += d * vaddvq_f32(vaddq_f32(acc0, acc1));
  }
  return total;
}

static void dotQ8_0PairNeon_(
    const float* act, const uint8_t* wRow0, const uint8_t* wRow1, sd::LongType numBlocks,
    float& out0, float& out1) {
  float total0 = 0.0f, total1 = 0.0f;
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const uint8_t* blk0 = wRow0 + b * 34;
    const uint8_t* blk1 = wRow1 + b * 34;
    const float* a = act + b * 32;
    const float32x4_t va0 = vld1q_f32(a + 0);
    const float32x4_t va4 = vld1q_f32(a + 4);
    const float32x4_t va8 = vld1q_f32(a + 8);
    const float32x4_t vac = vld1q_f32(a + 12);
    const float32x4_t vb0 = vld1q_f32(a + 16);
    const float32x4_t vb4 = vld1q_f32(a + 20);
    const float32x4_t vb8 = vld1q_f32(a + 24);
    const float32x4_t vbc = vld1q_f32(a + 28);
    float32x4_t accA0 = vdupq_n_f32(0.0f), accA1 = vdupq_n_f32(0.0f);
    float32x4_t accB0 = vdupq_n_f32(0.0f), accB1 = vdupq_n_f32(0.0f);
    neonDotS8x16_(va0, va4, va8, vac, vld1q_s8(reinterpret_cast<const int8_t*>(blk0 + 2)), accA0, accA1);
    neonDotS8x16_(vb0, vb4, vb8, vbc, vld1q_s8(reinterpret_cast<const int8_t*>(blk0 + 18)), accA0, accA1);
    neonDotS8x16_(va0, va4, va8, vac, vld1q_s8(reinterpret_cast<const int8_t*>(blk1 + 2)), accB0, accB1);
    neonDotS8x16_(vb0, vb4, vb8, vbc, vld1q_s8(reinterpret_cast<const int8_t*>(blk1 + 18)), accB0, accB1);
    total0 += fp16BitsToF32Exact_(readU16Le_(blk0)) * vaddvq_f32(vaddq_f32(accA0, accA1));
    total1 += fp16BitsToF32Exact_(readU16Le_(blk1)) * vaddvq_f32(vaddq_f32(accB0, accB1));
  }
  out0 = total0;
  out1 = total1;
}

static float dotQ4_0SingleNeon_(const float* act, const uint8_t* wRow, sd::LongType numBlocks) {
  const uint8x16_t maskLow = vdupq_n_u8(0x0F);
  const int8x16_t bias8 = vdupq_n_s8(8);
  float total = 0.0f;
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const uint8_t* blk = wRow + b * 18;
    const float* a = act + b * 32;
    const uint8x16_t raw = vld1q_u8(blk + 2);
    const int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, maskLow)), bias8);
    const int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), bias8);
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    neonDotS8x16_(vld1q_f32(a + 0), vld1q_f32(a + 4), vld1q_f32(a + 8), vld1q_f32(a + 12), lo, acc0, acc1);
    neonDotS8x16_(vld1q_f32(a + 16), vld1q_f32(a + 20), vld1q_f32(a + 24), vld1q_f32(a + 28), hi, acc0, acc1);
    total += fp16BitsToF32Exact_(readU16Le_(blk)) * vaddvq_f32(vaddq_f32(acc0, acc1));
  }
  return total;
}

static void dotQ4_0PairNeon_(
    const float* act, const uint8_t* wRow0, const uint8_t* wRow1, sd::LongType numBlocks,
    float& out0, float& out1) {
  const uint8x16_t maskLow = vdupq_n_u8(0x0F);
  const int8x16_t bias8 = vdupq_n_s8(8);
  float total0 = 0.0f, total1 = 0.0f;
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const uint8_t* blk0 = wRow0 + b * 18;
    const uint8_t* blk1 = wRow1 + b * 18;
    const float* a = act + b * 32;
    const float32x4_t va0 = vld1q_f32(a + 0);
    const float32x4_t va4 = vld1q_f32(a + 4);
    const float32x4_t va8 = vld1q_f32(a + 8);
    const float32x4_t vac = vld1q_f32(a + 12);
    const float32x4_t vb0 = vld1q_f32(a + 16);
    const float32x4_t vb4 = vld1q_f32(a + 20);
    const float32x4_t vb8 = vld1q_f32(a + 24);
    const float32x4_t vbc = vld1q_f32(a + 28);
    const uint8x16_t raw0 = vld1q_u8(blk0 + 2);
    const uint8x16_t raw1 = vld1q_u8(blk1 + 2);
    float32x4_t accA0 = vdupq_n_f32(0.0f), accA1 = vdupq_n_f32(0.0f);
    float32x4_t accB0 = vdupq_n_f32(0.0f), accB1 = vdupq_n_f32(0.0f);
    neonDotS8x16_(va0, va4, va8, vac, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw0, maskLow)), bias8), accA0, accA1);
    neonDotS8x16_(vb0, vb4, vb8, vbc, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4)), bias8), accA0, accA1);
    neonDotS8x16_(va0, va4, va8, vac, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw1, maskLow)), bias8), accB0, accB1);
    neonDotS8x16_(vb0, vb4, vb8, vbc, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4)), bias8), accB0, accB1);
    total0 += fp16BitsToF32Exact_(readU16Le_(blk0)) * vaddvq_f32(vaddq_f32(accA0, accA1));
    total1 += fp16BitsToF32Exact_(readU16Le_(blk1)) * vaddvq_f32(vaddq_f32(accB0, accB1));
  }
  out0 = total0;
  out1 = total1;
}

static void dotQ8_0QuadNeon_(
    const float* act,
    const uint8_t* wRow0, const uint8_t* wRow1, const uint8_t* wRow2, const uint8_t* wRow3,
    sd::LongType numBlocks, float& out0, float& out1, float& out2, float& out3) {
  float total0 = 0.0f, total1 = 0.0f, total2 = 0.0f, total3 = 0.0f;
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const uint8_t* blk0 = wRow0 + b * 34;
    const uint8_t* blk1 = wRow1 + b * 34;
    const uint8_t* blk2 = wRow2 + b * 34;
    const uint8_t* blk3 = wRow3 + b * 34;
    const float* a = act + b * 32;
    const float32x4_t va0 = vld1q_f32(a + 0), va4 = vld1q_f32(a + 4);
    const float32x4_t va8 = vld1q_f32(a + 8), vac = vld1q_f32(a + 12);
    const float32x4_t vb0 = vld1q_f32(a + 16), vb4 = vld1q_f32(a + 20);
    const float32x4_t vb8 = vld1q_f32(a + 24), vbc = vld1q_f32(a + 28);
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
    float32x4_t c0 = vdupq_n_f32(0.0f), c1 = vdupq_n_f32(0.0f);
    float32x4_t d0 = vdupq_n_f32(0.0f), d1 = vdupq_n_f32(0.0f);
    neonDotS8x16_(va0, va4, va8, vac, vld1q_s8(reinterpret_cast<const int8_t*>(blk0 + 2)), a0, a1);
    neonDotS8x16_(vb0, vb4, vb8, vbc, vld1q_s8(reinterpret_cast<const int8_t*>(blk0 + 18)), a0, a1);
    neonDotS8x16_(va0, va4, va8, vac, vld1q_s8(reinterpret_cast<const int8_t*>(blk1 + 2)), b0, b1);
    neonDotS8x16_(vb0, vb4, vb8, vbc, vld1q_s8(reinterpret_cast<const int8_t*>(blk1 + 18)), b0, b1);
    neonDotS8x16_(va0, va4, va8, vac, vld1q_s8(reinterpret_cast<const int8_t*>(blk2 + 2)), c0, c1);
    neonDotS8x16_(vb0, vb4, vb8, vbc, vld1q_s8(reinterpret_cast<const int8_t*>(blk2 + 18)), c0, c1);
    neonDotS8x16_(va0, va4, va8, vac, vld1q_s8(reinterpret_cast<const int8_t*>(blk3 + 2)), d0, d1);
    neonDotS8x16_(vb0, vb4, vb8, vbc, vld1q_s8(reinterpret_cast<const int8_t*>(blk3 + 18)), d0, d1);
    total0 += fp16BitsToF32Exact_(readU16Le_(blk0)) * vaddvq_f32(vaddq_f32(a0, a1));
    total1 += fp16BitsToF32Exact_(readU16Le_(blk1)) * vaddvq_f32(vaddq_f32(b0, b1));
    total2 += fp16BitsToF32Exact_(readU16Le_(blk2)) * vaddvq_f32(vaddq_f32(c0, c1));
    total3 += fp16BitsToF32Exact_(readU16Le_(blk3)) * vaddvq_f32(vaddq_f32(d0, d1));
  }
  out0 = total0; out1 = total1; out2 = total2; out3 = total3;
}

static void dotQ4_0QuadNeon_(
    const float* act,
    const uint8_t* wRow0, const uint8_t* wRow1, const uint8_t* wRow2, const uint8_t* wRow3,
    sd::LongType numBlocks, float& out0, float& out1, float& out2, float& out3) {
  const uint8x16_t maskLow = vdupq_n_u8(0x0F);
  const int8x16_t bias8 = vdupq_n_s8(8);
  float total0 = 0.0f, total1 = 0.0f, total2 = 0.0f, total3 = 0.0f;
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const uint8_t* blk0 = wRow0 + b * 18;
    const uint8_t* blk1 = wRow1 + b * 18;
    const uint8_t* blk2 = wRow2 + b * 18;
    const uint8_t* blk3 = wRow3 + b * 18;
    const float* a = act + b * 32;
    const float32x4_t va0 = vld1q_f32(a + 0), va4 = vld1q_f32(a + 4);
    const float32x4_t va8 = vld1q_f32(a + 8), vac = vld1q_f32(a + 12);
    const float32x4_t vb0 = vld1q_f32(a + 16), vb4 = vld1q_f32(a + 20);
    const float32x4_t vb8 = vld1q_f32(a + 24), vbc = vld1q_f32(a + 28);
    const uint8x16_t r0 = vld1q_u8(blk0 + 2), r1 = vld1q_u8(blk1 + 2);
    const uint8x16_t r2 = vld1q_u8(blk2 + 2), r3 = vld1q_u8(blk3 + 2);
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
    float32x4_t c0 = vdupq_n_f32(0.0f), c1 = vdupq_n_f32(0.0f);
    float32x4_t d0 = vdupq_n_f32(0.0f), d1 = vdupq_n_f32(0.0f);
    neonDotS8x16_(va0, va4, va8, vac, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r0, maskLow)), bias8), a0, a1);
    neonDotS8x16_(vb0, vb4, vb8, vbc, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r0, 4)), bias8), a0, a1);
    neonDotS8x16_(va0, va4, va8, vac, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r1, maskLow)), bias8), b0, b1);
    neonDotS8x16_(vb0, vb4, vb8, vbc, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r1, 4)), bias8), b0, b1);
    neonDotS8x16_(va0, va4, va8, vac, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r2, maskLow)), bias8), c0, c1);
    neonDotS8x16_(vb0, vb4, vb8, vbc, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r2, 4)), bias8), c0, c1);
    neonDotS8x16_(va0, va4, va8, vac, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r3, maskLow)), bias8), d0, d1);
    neonDotS8x16_(vb0, vb4, vb8, vbc, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r3, 4)), bias8), d0, d1);
    total0 += fp16BitsToF32Exact_(readU16Le_(blk0)) * vaddvq_f32(vaddq_f32(a0, a1));
    total1 += fp16BitsToF32Exact_(readU16Le_(blk1)) * vaddvq_f32(vaddq_f32(b0, b1));
    total2 += fp16BitsToF32Exact_(readU16Le_(blk2)) * vaddvq_f32(vaddq_f32(c0, c1));
    total3 += fp16BitsToF32Exact_(readU16Le_(blk3)) * vaddvq_f32(vaddq_f32(d0, d1));
  }
  out0 = total0; out1 = total1; out2 = total2; out3 = total3;
}

// ─── ARM64 NEON int8-accumulated Q8_0 activation kernels (llama.cpp PR #36203 / PR #33543) ───
// ARMv8.0 non-dotprod (Raspberry Pi 4B Cortex-A72): vmull_s8/vmlal_s8/vpadalq_s16 (~3x fewer
// hot-loop instructions than widening every weight to FP32). ARMv8.2+ dotprod (Pi 5 Cortex-A76):
// vdotq_s32 (16 int8 MACs/inst). Opt-in via SD_GGML_QMATMUL_ARM64_INT8_ACT=1 to preserve exact
// FP32-activation bit-parity on unit tests by default.
struct NeonQ8Block32_ {
  float d;
  float sumF;
  int8_t qs[32];
};

static inline bool arm64UseInt8ActNeon_() {
  static const bool enabled = []() {
    const char* v = std::getenv("SD_GGML_QMATMUL_ARM64_INT8_ACT");
    return v != nullptr && v[0] == '1';
  }();
  return enabled;
}

static void quantizeActToQ8_0Neon_(const float* act, sd::LongType K, std::vector<NeonQ8Block32_>& out) {
  const sd::LongType nb = K / 32;
  out.resize(static_cast<size_t>(nb));
  for (sd::LongType b = 0; b < nb; ++b) {
    const float* a = act + b * 32;
    float32x4_t vmax0 = vabsq_f32(vld1q_f32(a + 0));
    float32x4_t vmax1 = vabsq_f32(vld1q_f32(a + 4));
    float32x4_t vmax2 = vabsq_f32(vld1q_f32(a + 8));
    float32x4_t vmax3 = vabsq_f32(vld1q_f32(a + 12));
    vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(a + 16)));
    vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(a + 20)));
    vmax2 = vmaxq_f32(vmax2, vabsq_f32(vld1q_f32(a + 24)));
    vmax3 = vmaxq_f32(vmax3, vabsq_f32(vld1q_f32(a + 28)));
    const float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vmax0, vmax1), vmaxq_f32(vmax2, vmax3)));
    const float d = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    out[static_cast<size_t>(b)].d = d;
    const float32x4_t vid = vdupq_n_f32(id);
    float32x4_t vsum = vdupq_n_f32(0.0f);
    for (int j = 0; j < 32; j += 16) {
      const float32x4_t f0 = vld1q_f32(a + j + 0), f1 = vld1q_f32(a + j + 4);
      const float32x4_t f2 = vld1q_f32(a + j + 8), f3 = vld1q_f32(a + j + 12);
      vsum = vaddq_f32(vsum, vaddq_f32(vaddq_f32(f0, f1), vaddq_f32(f2, f3)));
      const int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(f0, vid));
      const int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(f1, vid));
      const int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(f2, vid));
      const int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(f3, vid));
      const int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
      const int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
      vst1q_s8(out[static_cast<size_t>(b)].qs + j, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
    }
    out[static_cast<size_t>(b)].sumF = vaddvq_f32(vsum);
  }
}

SD_INLINE int32_t neonDotS8x32Int_(const int8x16_t aLo, const int8x16_t aHi,
                                   const int8x16_t wLo, const int8x16_t wHi) {
#if defined(__ARM_FEATURE_DOTPROD)
  int32x4_t acc = vdupq_n_s32(0);
  acc = vdotq_s32(acc, aLo, wLo);
  acc = vdotq_s32(acc, aHi, wHi);
  return vaddvq_s32(acc);
#else
  // ARMv8.0 non-dotprod (Pi 4B Cortex-A72, PR #36203): smull/smlal2 + sadalp
  const int16x8_t p0 = vmlal_s8(vmull_s8(vget_low_s8(aLo), vget_low_s8(wLo)),
                                vget_high_s8(aLo), vget_high_s8(wLo));
  const int16x8_t p1 = vmlal_s8(vmull_s8(vget_low_s8(aHi), vget_low_s8(wHi)),
                                vget_high_s8(aHi), vget_high_s8(wHi));
  return vaddvq_s32(vpadalq_s16(vpaddlq_s16(p0), p1));
#endif
}

static void dotQ4_0Q8_0PairNeon_(
    const NeonQ8Block32_* qAct, const uint8_t* wRow0, const uint8_t* wRow1,
    sd::LongType numBlocks, float& out0, float& out1) {
  const uint8x16_t maskLow = vdupq_n_u8(0x0F);
  const int8x16_t bias8 = vdupq_n_s8(8);
  float total0 = 0.0f;
  float total1 = 0.0f;
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const uint8_t* blk0 = wRow0 + b * 18;
    const uint8_t* blk1 = wRow1 + b * 18;
    const int8x16_t aLo = vld1q_s8(qAct[b].qs + 0);
    const int8x16_t aHi = vld1q_s8(qAct[b].qs + 16);
    const uint8x16_t r0 = vld1q_u8(blk0 + 2);
    const uint8x16_t r1 = vld1q_u8(blk1 + 2);
    const int32_t s0 = neonDotS8x32Int_(
        aLo, aHi,
        vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r0, maskLow)), bias8),
        vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r0, 4)), bias8));
    const int32_t s1 = neonDotS8x32Int_(
        aLo, aHi,
        vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r1, maskLow)), bias8),
        vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r1, 4)), bias8));
    const float da = qAct[b].d;
    const float sc0 = fp16BitsToF32Exact_(readU16Le_(blk0)) * da;
    const float sc1 = fp16BitsToF32Exact_(readU16Le_(blk1)) * da;
    total0 = std::fma(sc0, static_cast<float>(s0), total0);
    total1 = std::fma(sc1, static_cast<float>(s1), total1);
  }
  out0 = total0;
  out1 = total1;
}

static void dotQ8_0Q8_0PairNeon_(
    const NeonQ8Block32_* qAct, const uint8_t* wRow0, const uint8_t* wRow1,
    sd::LongType numBlocks, float& out0, float& out1) {
  float total0 = 0.0f, total1 = 0.0f;
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const uint8_t* blk0 = wRow0 + b * 34;
    const uint8_t* blk1 = wRow1 + b * 34;
    const int8x16_t aLo = vld1q_s8(qAct[b].qs + 0);
    const int8x16_t aHi = vld1q_s8(qAct[b].qs + 16);
    const int32_t s0 = neonDotS8x32Int_(
        aLo, aHi,
        vld1q_s8(reinterpret_cast<const int8_t*>(blk0 + 2)),
        vld1q_s8(reinterpret_cast<const int8_t*>(blk0 + 18)));
    const int32_t s1 = neonDotS8x32Int_(
        aLo, aHi,
        vld1q_s8(reinterpret_cast<const int8_t*>(blk1 + 2)),
        vld1q_s8(reinterpret_cast<const int8_t*>(blk1 + 18)));
    const float da = qAct[b].d;
    total0 += (fp16BitsToF32Exact_(readU16Le_(blk0)) * da) * static_cast<float>(s0);
    total1 += (fp16BitsToF32Exact_(readU16Le_(blk1)) * da) * static_cast<float>(s1);
  }
  out0 = total0;
  out1 = total1;
}

static void dotQ4_KQ8_0PairNeon_(
    const NeonQ8Block32_* qAct, const uint8_t* wRow0, const uint8_t* wRow1,
    sd::LongType numBlocks, float& out0, float& out1) {
  const uint8x16_t maskLow = vdupq_n_u8(0x0F);
  float total0 = 0.0f, total1 = 0.0f;
  for (sd::LongType b = 0; b < numBlocks; ++b) {
    const uint8_t* blk0 = wRow0 + b * 144;
    const uint8_t* blk1 = wRow1 + b * 144;
    const float d0 = fp16BitsToF32Exact_(readU16Le_(blk0));
    const float dm0 = fp16BitsToF32Exact_(readU16Le_(blk0 + 2));
    const float d1 = fp16BitsToF32Exact_(readU16Le_(blk1));
    const float dm1 = fp16BitsToF32Exact_(readU16Le_(blk1 + 2));
    const uint8_t* sc0Ptr = blk0 + 4;
    const uint8_t* sc1Ptr = blk1 + 4;
    const uint8_t* qs0 = blk0 + 16;
    const uint8_t* qs1 = blk1 + 16;
    for (int pair = 0; pair < 4; ++pair) {
      int sA0, mA0, sA1, mA1, sB0, mB0, sB1, mB1;
      decodeKScalesPairNeon_(sc0Ptr, pair, sA0, mA0, sA1, mA1);
      decodeKScalesPairNeon_(sc1Ptr, pair, sB0, mB0, sB1, mB1);
      const NeonQ8Block32_& qb0 = qAct[b * 8 + pair * 2 + 0];
      const NeonQ8Block32_& qb1 = qAct[b * 8 + pair * 2 + 1];
      const int8x16_t a0Lo = vld1q_s8(qb0.qs + 0), a0Hi = vld1q_s8(qb0.qs + 16);
      const int8x16_t a1Lo = vld1q_s8(qb1.qs + 0), a1Hi = vld1q_s8(qb1.qs + 16);
      const uint8x16_t r0Lo = vld1q_u8(qs0 + pair * 32 + 0);
      const uint8x16_t r0Hi = vld1q_u8(qs0 + pair * 32 + 16);
      const uint8x16_t r1Lo = vld1q_u8(qs1 + pair * 32 + 0);
      const uint8x16_t r1Hi = vld1q_u8(qs1 + pair * 32 + 16);
      const int32_t dotA0 = neonDotS8x32Int_(
          a0Lo, a0Hi, vreinterpretq_s8_u8(vandq_u8(r0Lo, maskLow)), vreinterpretq_s8_u8(vandq_u8(r0Hi, maskLow)));
      const int32_t dotA1 = neonDotS8x32Int_(
          a1Lo, a1Hi, vreinterpretq_s8_u8(vshrq_n_u8(r0Lo, 4)), vreinterpretq_s8_u8(vshrq_n_u8(r0Hi, 4)));
      const int32_t dotB0 = neonDotS8x32Int_(
          a0Lo, a0Hi, vreinterpretq_s8_u8(vandq_u8(r1Lo, maskLow)), vreinterpretq_s8_u8(vandq_u8(r1Hi, maskLow)));
      const int32_t dotB1 = neonDotS8x32Int_(
          a1Lo, a1Hi, vreinterpretq_s8_u8(vshrq_n_u8(r1Lo, 4)), vreinterpretq_s8_u8(vshrq_n_u8(r1Hi, 4)));
      total0 += (d0 * static_cast<float>(sA0) * qb0.d) * static_cast<float>(dotA0)
              - (dm0 * static_cast<float>(mA0)) * qb0.sumF
              + (d0 * static_cast<float>(sA1) * qb1.d) * static_cast<float>(dotA1)
              - (dm0 * static_cast<float>(mA1)) * qb1.sumF;
      total1 += (d1 * static_cast<float>(sB0) * qb0.d) * static_cast<float>(dotB0)
              - (dm1 * static_cast<float>(mB0)) * qb0.sumF
              + (d1 * static_cast<float>(sB1) * qb1.d) * static_cast<float>(dotB1)
              - (dm1 * static_cast<float>(mB1)) * qb1.sumF;
    }
  }
  out0 = total0;
  out1 = total1;
}

static inline bool hasFusedDotNeon_(int format) {
  return format == 0 || format == 4 || format == 8 || format == 10;
}

static float dotFusedSingleNeon_(const float* act, const uint8_t* wRow, sd::LongType numBlocks, int format) {
  switch (format) {
    case 0: return dotQ4_0SingleNeon_(act, wRow, numBlocks);
    case 4: return dotQ8_0SingleNeon_(act, wRow, numBlocks);
    case 8: return dotQ4_KSingleNeon_(act, wRow, numBlocks);
    case 10: return dotQ6_KSingleNeon_(act, wRow, numBlocks);
    default: return 0.0f;
  }
}

static void dotFusedPairNeon_(const float* act, const uint8_t* wRow0, const uint8_t* wRow1,
                              sd::LongType numBlocks, int format, float& out0, float& out1) {
  switch (format) {
    case 0: dotQ4_0PairNeon_(act, wRow0, wRow1, numBlocks, out0, out1); return;
    case 4: dotQ8_0PairNeon_(act, wRow0, wRow1, numBlocks, out0, out1); return;
    case 8: dotQ4_KPairNeon_(act, wRow0, wRow1, numBlocks, out0, out1); return;
    case 10: dotQ6_KPairNeon_(act, wRow0, wRow1, numBlocks, out0, out1); return;
    default: out0 = 0.0f; out1 = 0.0f; return;
  }
}

#endif  // SD_GGML_QMATMUL_ARM64_NEON

}  // namespace

// The dequantization op and fused matmul instantiate the same block program.
static void dequantBlock(const uint8_t* block, float* dst, int format) {
#if defined(SD_GGML_QMATMUL_X86_AVX2)
  if (ggmlHasAvx2_()) {
    switch (format) {
      case 0: dequantQ4_0Avx2_(block, dst); return;
      case 1: dequantQ4_1Avx2_(block, dst); return;
      case 2: dequantQ5_0Avx2_(block, dst); return;
      case 3: dequantQ5_1Avx2_(block, dst); return;
      case 4: dequantQ8_0Avx2_(block, dst); return;
      case 6: dequantQ2_KAvx2_(block, dst); return;
      case 7: dequantQ3_KAvx2_(block, dst); return;
      case 8: dequantQ4_KAvx2_(block, dst); return;
      case 9: dequantQ5_KAvx2_(block, dst); return;
      case 10: dequantQ6_KAvx2_(block, dst); return;
      default: break;
    }
  }
#elif defined(SD_GGML_QMATMUL_ARM64_NEON)
  switch (format) {
    case 0: dequantQ4_0Neon_(block, dst); return;
    case 4: dequantQ8_0Neon_(block, dst); return;
    case 8: dequantQ4_KNeon_(block, dst); return;
    case 10: dequantQ6_KNeon_(block, dst); return;
    default: break;
  }
#endif
  kernelspec::ggml::ScalarAccess access{block};
  const int n = kernelspec::ggml::blockElements(format);
  for (int e = 0; e < n; ++e)
    dst[e] = static_cast<float>(kernelspec::ggml::decode(access, format, e));
}

#if defined(HAVE_ONEDNN) && HAVE_ONEDNN
#if DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_THREADPOOL
class QMatmulSingleThreadDnnlPool final : public dnnl::threadpool_interop::threadpool_iface {
 public:
  int get_num_threads() const override { return 1; }
  bool get_in_parallel() const override { return true; }
  uint64_t get_flags() const override { return 0; }
  void parallel_for(int n, const std::function<void(int, int)>& fn) override {
    for (int i = 0; i < n; ++i) fn(i, n);
  }
};
#endif
#endif

static inline bool qmatmulSgemm1T_(sd::LongType M, sd::LongType N, sd::LongType K,
                                   const float* A, sd::LongType lda,
                                   const float* B, sd::LongType ldb,
                                   float* C, sd::LongType ldc) {
#if defined(HAVE_ONEDNN) && HAVE_ONEDNN
#if DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_THREADPOOL
  static QMatmulSingleThreadDnnlPool s_singlePool;
  return dnnl::threadpool_interop::sgemm(
             'N', 'T', static_cast<dnnl_dim_t>(M), static_cast<dnnl_dim_t>(N), static_cast<dnnl_dim_t>(K),
             1.0f, A, static_cast<dnnl_dim_t>(lda), B, static_cast<dnnl_dim_t>(ldb),
             0.0f, C, static_cast<dnnl_dim_t>(ldc), &s_singlePool) == dnnl::status::success;
#else
  return dnnl_sgemm(
             'N', 'T', static_cast<dnnl_dim_t>(M), static_cast<dnnl_dim_t>(N), static_cast<dnnl_dim_t>(K),
             1.0f, A, static_cast<dnnl_dim_t>(lda), B, static_cast<dnnl_dim_t>(ldb),
             0.0f, C, static_cast<dnnl_dim_t>(ldc)) == dnnl_success;
#endif
#else
  if (M > std::numeric_limits<int>::max() || N > std::numeric_limits<int>::max() ||
      K > std::numeric_limits<int>::max() || lda > std::numeric_limits<int>::max() ||
      ldb > std::numeric_limits<int>::max() || ldc > std::numeric_limits<int>::max()) {
    return false;
  }
  auto& bh = sd::BlasHelper::getInstance();
  if (!bh.hasGEMM(sd::DataType::FLOAT32) || bh.sgemm() == nullptr) {
    return false;
  }
  auto blasLock = bh.lockBlas();
  bh.sgemm()(CblasRowMajor, CblasNoTrans, CblasTrans,
             static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
             1.0f, const_cast<float*>(A), static_cast<int>(lda),
             const_cast<float*>(B), static_cast<int>(ldb),
             0.0f, C, static_cast<int>(ldc));
  return true;
#endif
}

#if defined(SD_GGML_QMATMUL_X86_AVX2)
static __attribute__((target("avx2,f16c"))) void storeF32ToF16RowAvx2_(const float* src, uint16_t* dst, sd::LongType n) {
  const __m128i vCanonNan = _mm_set1_epi16(static_cast<short>(0x7fff));
  sd::LongType i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256 v = _mm256_loadu_ps(src + i);
    __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 nanMaskF = _mm256_cmp_ps(v, v, _CMP_UNORD_Q);
    if (__builtin_expect(_mm256_movemask_ps(nanMaskF) != 0, 0)) {
      const __m256i nm32 = _mm256_castps_si256(nanMaskF);
      const __m128i nm16 = _mm_packs_epi32(_mm256_castsi256_si128(nm32), _mm256_extracti128_si256(nm32, 1));
      h = _mm_blendv_epi8(h, vCanonNan, nm16);
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h);
  }
  for (; i < n; ++i) dst[i] = static_cast<float16>(src[i]).data.x;
}
#endif

template <typename X, typename Z>
static bool qmatmulTiledSgemmRange_(const X* act,
                                    const uint8_t* wBytes,
                                    Z* out,
                                    int quantType,
                                    int bpb,
                                    int epb,
                                    sd::LongType M,
                                    sd::LongType N,
                                    sd::LongType K,
                                    sd::LongType numBlocks,
                                    sd::LongType nStart,
                                    sd::LongType nStop) {
  const sd::LongType rowBytes = numBlocks * bpb;
  // Keep decoded weight tile L2-resident (~256 KiB -> 65536 floats), clamped to [16, 64] rows.
  const sd::LongType kMaxNTile = std::max<sd::LongType>(16, std::min<sd::LongType>(64, 65536 / std::max<sd::LongType>(1, K)));
  const sd::LongType kMaxMTile = (M <= 128) ? M : 128;
  thread_local std::vector<float> tlWTile;
  thread_local std::vector<float> tlCTile;
  thread_local std::vector<float> tlATile;
  const size_t needW = static_cast<size_t>(kMaxNTile) * static_cast<size_t>(K);
  const size_t needC = static_cast<size_t>(kMaxMTile) * static_cast<size_t>(kMaxNTile);
  if (tlWTile.size() < needW) tlWTile.resize(needW);
  if (tlCTile.size() < needC) tlCTile.resize(needC);
  if constexpr (!std::is_same<X, float>::value) {
    const size_t needA = static_cast<size_t>(kMaxMTile) * static_cast<size_t>(K);
    if (tlATile.size() < needA) tlATile.resize(needA);
  }
  float* wTile = tlWTile.data();
  float* cTile = tlCTile.data();

  for (sd::LongType n0 = nStart; n0 < nStop; n0 += kMaxNTile) {
    const sd::LongType nTile = std::min<sd::LongType>(kMaxNTile, nStop - n0);
    // Decode each weight block ONCE per N-tile across all M rows (eliminates ceil(M/16)-fold re-dequant).
    for (sd::LongType ni = 0; ni < nTile; ++ni) {
      const uint8_t* wRow = wBytes + (n0 + ni) * rowBytes;
      float* wDst = wTile + ni * K;
      for (sd::LongType b = 0; b < numBlocks; ++b) {
        dequantBlock(wRow + b * bpb, wDst + b * epb, quantType);
      }
    }
    for (sd::LongType m0 = 0; m0 < M; m0 += kMaxMTile) {
      const sd::LongType mTile = std::min<sd::LongType>(kMaxMTile, M - m0);
      const float* aTilePtr = nullptr;
      if constexpr (std::is_same<X, float>::value) {
        aTilePtr = act + m0 * K;
      } else {
        float* aDst = tlATile.data();
        const X* aSrc = act + m0 * K;
        const sd::LongType aElems = mTile * K;
        PRAGMA_OMP_SIMD
        for (sd::LongType i = 0; i < aElems; ++i) aDst[i] = static_cast<float>(aSrc[i]);
        aTilePtr = aDst;
      }
      if (!qmatmulSgemm1T_(mTile, nTile, K, aTilePtr, K, wTile, K, cTile, nTile)) {
        return false;
      }
      for (sd::LongType mi = 0; mi < mTile; ++mi) {
        const float* cRow = cTile + mi * nTile;
        Z* outRow = out + (m0 + mi) * N + n0;
        if constexpr (std::is_same<Z, float>::value) {
          std::memcpy(outRow, cRow, static_cast<size_t>(nTile) * sizeof(float));
#if defined(HAS_FLOAT16) && defined(SD_GGML_QMATMUL_X86_AVX2)
        } else if constexpr (std::is_same<Z, float16>::value) {
          if (ggmlHasAvx2F16c_()) {
            storeF32ToF16RowAvx2_(cRow, reinterpret_cast<uint16_t*>(outRow), nTile);
          } else {
            for (sd::LongType ni = 0; ni < nTile; ++ni) outRow[ni] = static_cast<Z>(cRow[ni]);
          }
#endif
        } else {
          for (sd::LongType ni = 0; ni < nTile; ++ni) outRow[ni] = static_cast<Z>(cRow[ni]);
        }
      }
    }
  }
  return true;
}

template <typename X, typename Z>
static void qmatmulRowRange_(const X* act,
                             const uint8_t* wBytes,
                             Z* out,
                             int quantType,
                             int bpb,
                             int epb,
                             sd::LongType M,
                             sd::LongType N,
                             sd::LongType K,
                             sd::LongType numBlocks,
                             sd::LongType nStart,
                             sd::LongType nStop) {
  using AccT = kernelspec::DoubleOrFloat32AccT<X, Z>;
  constexpr sd::LongType kMBlock = 16;
  const sd::LongType rowBytes = numBlocks * bpb;
  const bool blasAllowed = sd::Environment::getInstance().isEnableBlas();
  if constexpr (std::is_same<AccT, float>::value) {
    if (M >= 4 && blasAllowed && sd::env_helpersAllowed() && !sd::BlasHelper::getInstance().delegationOff()) {
      if (qmatmulTiledSgemmRange_<X, Z>(act, wBytes, out, quantType, bpb, epb, M, N, K, numBlocks, nStart, nStop)) {
        return;
      }
    }
  }
#if defined(SD_GGML_QMATMUL_X86_AVX2)
  const bool useAvx2Dot = blasAllowed && std::is_same<AccT, float>::value && (epb % 32 == 0) && ggmlHasAvx2Fma_();
  if constexpr (std::is_same<X, float>::value && std::is_same<AccT, float>::value) {
    if (M == 1 && useAvx2Dot && hasFusedDotAvx2Fma_(quantType)) {
      sd::LongType n = nStart;
      for (; n + 1 < nStop; n += 2) {
        float r0 = 0.0f;
        float r1 = 0.0f;
        dotFusedPairAvx2Fma_(act, wBytes + n * rowBytes, wBytes + (n + 1) * rowBytes, numBlocks, quantType, r0, r1);
        out[n] = static_cast<Z>(r0);
        out[n + 1] = static_cast<Z>(r1);
      }
      if (n < nStop) {
        out[n] = static_cast<Z>(dotFusedSingleAvx2Fma_(act, wBytes + n * rowBytes, numBlocks, quantType));
      }
      return;
    }
  }
#elif defined(SD_GGML_QMATMUL_ARM64_NEON)
  const bool useNeonDot = std::is_same<AccT, float>::value && (epb % 32 == 0);
  if constexpr (std::is_same<X, float>::value && std::is_same<AccT, float>::value) {
    if (M == 1 && useNeonDot && hasFusedDotNeon_(quantType)) {
      sd::LongType n = nStart;
      if (arm64UseInt8ActNeon_() && (quantType == 0 || quantType == 4 || quantType == 8) && (K % 32 == 0)) {
        thread_local std::vector<NeonQ8Block32_> tlQAct;
        quantizeActToQ8_0Neon_(act, K, tlQAct);
        for (; n + 1 < nStop; n += 2) {
          float r0 = 0.0f, r1 = 0.0f;
          if (quantType == 0) {
            dotQ4_0Q8_0PairNeon_(tlQAct.data(), wBytes + n * rowBytes, wBytes + (n + 1) * rowBytes, numBlocks, r0, r1);
          } else if (quantType == 4) {
            dotQ8_0Q8_0PairNeon_(tlQAct.data(), wBytes + n * rowBytes, wBytes + (n + 1) * rowBytes, numBlocks, r0, r1);
          } else {
            dotQ4_KQ8_0PairNeon_(tlQAct.data(), wBytes + n * rowBytes, wBytes + (n + 1) * rowBytes, numBlocks, r0, r1);
          }
          out[n] = static_cast<Z>(r0);
          out[n + 1] = static_cast<Z>(r1);
        }
        if (n < nStop) {
          out[n] = static_cast<Z>(dotFusedSingleNeon_(act, wBytes + n * rowBytes, numBlocks, quantType));
        }
        return;
      }
      if (quantType == 8 || quantType == 4 || quantType == 0) {
        for (; n + 3 < nStop; n += 4) {
          float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
          const uint8_t* w0 = wBytes + (n + 0) * rowBytes;
          const uint8_t* w1 = wBytes + (n + 1) * rowBytes;
          const uint8_t* w2 = wBytes + (n + 2) * rowBytes;
          const uint8_t* w3 = wBytes + (n + 3) * rowBytes;
          if (quantType == 8) {
            dotQ4_KQuadNeon_(act, w0, w1, w2, w3, numBlocks, r0, r1, r2, r3);
          } else if (quantType == 4) {
            dotQ8_0QuadNeon_(act, w0, w1, w2, w3, numBlocks, r0, r1, r2, r3);
          } else {
            dotQ4_0QuadNeon_(act, w0, w1, w2, w3, numBlocks, r0, r1, r2, r3);
          }
          out[n + 0] = static_cast<Z>(r0);
          out[n + 1] = static_cast<Z>(r1);
          out[n + 2] = static_cast<Z>(r2);
          out[n + 3] = static_cast<Z>(r3);
        }
      }
      for (; n + 1 < nStop; n += 2) {
        float r0 = 0.0f;
        float r1 = 0.0f;
        dotFusedPairNeon_(act, wBytes + n * rowBytes, wBytes + (n + 1) * rowBytes, numBlocks, quantType, r0, r1);
        out[n] = static_cast<Z>(r0);
        out[n + 1] = static_cast<Z>(r1);
      }
      if (n < nStop) {
        out[n] = static_cast<Z>(dotFusedSingleNeon_(act, wBytes + n * rowBytes, numBlocks, quantType));
      }
      return;
    }
  }
#endif

  alignas(32) float wBlock[256];
#if defined(SD_GGML_QMATMUL_X86_AVX2) || defined(SD_GGML_QMATMUL_ARM64_NEON)
  alignas(32) float aF32[256];
#endif
  for (sd::LongType n = nStart; n < nStop; ++n) {
    const uint8_t* wRow = wBytes + n * rowBytes;
    if (M == 1) {
      AccT acc = static_cast<AccT>(0);
      for (sd::LongType b = 0; b < numBlocks; ++b) {
        dequantBlock(wRow + b * bpb, wBlock, quantType);
        const sd::LongType kBase = b * epb;
#if defined(SD_GGML_QMATMUL_X86_AVX2)
        if constexpr (std::is_same<AccT, float>::value) {
          if (useAvx2Dot) {
            if constexpr (std::is_same<X, float>::value) {
              acc += dotF32Avx2_(act + kBase, wBlock, epb);
            } else {
              const X* aSlice = act + kBase;
              for (int e = 0; e < epb; ++e) aF32[e] = static_cast<float>(aSlice[e]);
              acc += dotF32Avx2_(aF32, wBlock, epb);
            }
            continue;
          }
        }
#elif defined(SD_GGML_QMATMUL_ARM64_NEON)
        if constexpr (std::is_same<AccT, float>::value) {
          if (useNeonDot) {
            if constexpr (std::is_same<X, float>::value) {
              acc += dotF32Neon_(act + kBase, wBlock, epb);
            } else {
              const X* aSlice = act + kBase;
              for (int e = 0; e < epb; ++e) aF32[e] = static_cast<float>(aSlice[e]);
              acc += dotF32Neon_(aF32, wBlock, epb);
            }
            continue;
          }
        }
#endif
        for (int e = 0; e < epb; ++e) {
          const AccT av = static_cast<AccT>(act[kBase + e]);
          acc += av * static_cast<AccT>(wBlock[e]);
        }
      }
      out[n] = static_cast<Z>(acc);
    } else {
      // Decode each weight block ONCE per 16 activation rows (eliminates M-fold redundant dequant).
      for (sd::LongType m0 = 0; m0 < M; m0 += kMBlock) {
        const sd::LongType mLen = std::min(kMBlock, M - m0);
        AccT acc[kMBlock];
        for (sd::LongType mi = 0; mi < mLen; ++mi) acc[mi] = static_cast<AccT>(0);
        for (sd::LongType b = 0; b < numBlocks; ++b) {
          dequantBlock(wRow + b * bpb, wBlock, quantType);
          const sd::LongType kBase = b * epb;
#if defined(SD_GGML_QMATMUL_X86_AVX2)
          if constexpr (std::is_same<X, float>::value && std::is_same<AccT, float>::value) {
            if (useAvx2Dot) {
              sd::LongType mi = 0;
              for (; mi + 4 <= mLen; mi += 4) {
                dotF32Avx2x4_(act + (m0 + mi + 0) * K + kBase,
                              act + (m0 + mi + 1) * K + kBase,
                              act + (m0 + mi + 2) * K + kBase,
                              act + (m0 + mi + 3) * K + kBase,
                              wBlock, epb, acc[mi + 0], acc[mi + 1], acc[mi + 2], acc[mi + 3]);
              }
              for (; mi < mLen; ++mi) {
                acc[mi] += dotF32Avx2_(act + (m0 + mi) * K + kBase, wBlock, epb);
              }
              continue;
            }
          }
#elif defined(SD_GGML_QMATMUL_ARM64_NEON)
          if constexpr (std::is_same<X, float>::value && std::is_same<AccT, float>::value) {
            if (useNeonDot) {
              sd::LongType mi = 0;
              for (; mi + 4 <= mLen; mi += 4) {
                dotF32Neonx4_(act + (m0 + mi + 0) * K + kBase,
                              act + (m0 + mi + 1) * K + kBase,
                              act + (m0 + mi + 2) * K + kBase,
                              act + (m0 + mi + 3) * K + kBase,
                              wBlock, epb, acc[mi + 0], acc[mi + 1], acc[mi + 2], acc[mi + 3]);
              }
              for (; mi < mLen; ++mi) {
                acc[mi] += dotF32Neon_(act + (m0 + mi) * K + kBase, wBlock, epb);
              }
              continue;
            }
          }
#endif
          for (sd::LongType mi = 0; mi < mLen; ++mi) {
            const X* aSlice = act + (m0 + mi) * K + kBase;
#if defined(SD_GGML_QMATMUL_X86_AVX2)
            if constexpr (std::is_same<AccT, float>::value) {
              if (useAvx2Dot) {
                for (int e = 0; e < epb; ++e) aF32[e] = static_cast<float>(aSlice[e]);
                acc[mi] += dotF32Avx2_(aF32, wBlock, epb);
                continue;
              }
            }
#elif defined(SD_GGML_QMATMUL_ARM64_NEON)
            if constexpr (std::is_same<AccT, float>::value) {
              if (useNeonDot) {
                for (int e = 0; e < epb; ++e) aF32[e] = static_cast<float>(aSlice[e]);
                acc[mi] += dotF32Neon_(aF32, wBlock, epb);
                continue;
              }
            }
#endif
            AccT local = acc[mi];
            for (int e = 0; e < epb; ++e) {
              local += static_cast<AccT>(aSlice[e]) * static_cast<AccT>(wBlock[e]);
            }
            acc[mi] = local;
          }
        }
        for (sd::LongType mi = 0; mi < mLen; ++mi) {
          out[(m0 + mi) * N + n] = static_cast<Z>(acc[mi]);
        }
      }
    }
  }
}

template <typename X, typename Z>
static void qmatmulDispatch_(const X* act,
                             const uint8_t* wBytes,
                             Z* out,
                             int quantType,
                             int bpb,
                             int epb,
                             sd::LongType M,
                             sd::LongType N,
                             sd::LongType K,
                             sd::LongType numBlocks) {
  if (N >= 32) {
    struct SpinTaskCtx {
      const X* act;
      const uint8_t* wBytes;
      Z* out;
      int quantType;
      int bpb;
      int epb;
      sd::LongType M;
      sd::LongType N;
      sd::LongType K;
      sd::LongType numBlocks;
      int numTasks;
    };
    const int numTasks = (M <= 8)
                             ? static_cast<int>(std::min<sd::LongType>(N, 32))
                             : static_cast<int>(std::min<sd::LongType>(
                                   16, std::min<sd::LongType>(
                                           std::max<sd::LongType>(
                                               1, static_cast<sd::LongType>(sd::Environment::getInstance().maxMasterThreads())),
                                           std::max<sd::LongType>(1, (N + 15) / 16))));
    if (numTasks > 1) {
      SpinTaskCtx ctx{act, wBytes, out, quantType, bpb, epb, M, N, K, numBlocks, numTasks};
      auto taskFn = [](int taskIdx, void* raw) {
        const auto* c = static_cast<const SpinTaskCtx*>(raw);
        const sd::LongType base = c->N / c->numTasks;
        const sd::LongType rem = c->N % c->numTasks;
        const sd::LongType n0 = taskIdx * base + (taskIdx < rem ? taskIdx : rem);
        const sd::LongType n1 = n0 + base + (taskIdx < rem ? 1 : 0);
        if (n0 < n1) {
          qmatmulRowRange_<X, Z>(c->act, c->wBytes, c->out, c->quantType, c->bpb, c->epb,
                                 c->M, c->N, c->K, c->numBlocks, n0, n1);
        }
      };
      const bool ran = (M <= 8)
                           ? sd::detail::tryRunCpuDecodeSpinTasks(numTasks, taskFn, &ctx)
                           : sd::detail::tryRunCpuWideSpinTasks(numTasks, taskFn, &ctx);
      if (ran) return;
    }
  }

  const sd::LongType maxThreads =
      std::min<sd::LongType>(16, std::max<sd::LongType>(1, static_cast<sd::LongType>(sd::Environment::getInstance().maxMasterThreads())));
  const sd::LongType numThreads = std::min<sd::LongType>(maxThreads, std::max<sd::LongType>(1, (N + 15) / 16));
  auto weightRows = PRAGMA_THREADS_FOR {
    qmatmulRowRange_<X, Z>(act, wBytes, out, quantType, bpb, epb, M, N, K, numBlocks, start, stop);
  };
  samediff::Threads::parallel_tad(weightRows, 0, N, 1, numThreads);
}

// ─── main CPU entry point ─────────────────────────────────────────────────────
// ggmlQMatMulBytesPerBlock and ggmlQMatMulElemsPerBlock are defined inline
// in ggml_qmatmul.h to be visible in both CPU and CUDA translation units.
// X: activation storage, Z: output storage. AccT is the DOUBLE_OR_FLOAT32 accumulator of the two
// storages (float, or double when either is double), the accumulator cuda/ggml_qmatmul.cu folds in too.
// Each product is formed and summed in AccT from the decoded weight and the activation, and the sum is
// converted to Z once.
template <typename X, typename Z>
static void qmatmul_(sd::NDArray* activations,
                     sd::NDArray* packedWeights,
                     sd::NDArray* output,
                     int quantType,
                     sd::LongType N,
                     sd::LongType K) {
  const int bpb = ggmlQMatMulBytesPerBlock(quantType);
  const int epb = ggmlQMatMulElemsPerBlock(quantType);

  // Collapse leading dims into M
  sd::LongType M = 1;
  const int rank = activations->rankOf();
  for (int i = 0; i < rank - 1; ++i) M *= activations->sizeAt(i);

  const sd::LongType numBlocks = K / epb;  // blocks per weight row

  const uint8_t* wBytes = reinterpret_cast<const uint8_t*>(packedWeights->buffer());
  const X* act = activations->bufferAsT<X>();
  Z* out = output->bufferAsT<Z>();

  // Pre-convert HALF/BFLOAT16 activations to float ONCE before the N loop (eliminates N-fold
  // redundant scalar conversions and guarantees 0-ULP bit-identity with the FLOAT32 path).
  using AccT = kernelspec::DoubleOrFloat32AccT<X, Z>;
  if constexpr (std::is_same<AccT, float>::value && !std::is_same<X, float>::value) {
    const sd::LongType totalAct = M * K;
    alignas(32) float stackBuf[8192];
    std::vector<float> heapBuf;
    float* actF32 = stackBuf;
    if (totalAct > 8192) {
      heapBuf.resize(static_cast<size_t>(totalAct));
      actF32 = heapBuf.data();
    }
    bool converted = false;
#if defined(SD_GGML_QMATMUL_X86_AVX2)
#if defined(HAS_FLOAT16)
    if constexpr (std::is_same<X, float16>::value) {
      if (ggmlHasAvx2F16c_()) {
        convertF16ToF32Avx2_(reinterpret_cast<const uint16_t*>(act), actF32, totalAct);
        converted = true;
      }
    }
#endif
#if defined(HAS_BFLOAT16)
    if constexpr (std::is_same<X, bfloat16>::value) {
      if (ggmlHasAvx2_()) {
        convertBf16ToF32Avx2_(reinterpret_cast<const uint16_t*>(act), actF32, totalAct);
        converted = true;
      }
    }
#endif
#elif defined(SD_GGML_QMATMUL_ARM64_NEON)
#if defined(HAS_BFLOAT16)
    if constexpr (std::is_same<X, bfloat16>::value) {
      const auto* raw = reinterpret_cast<const uint16_t*>(act);
      sd::LongType i = 0;
      for (; i + 8 <= totalAct; i += 8) {
        const uint16x8_t u16 = vld1q_u16(raw + i);
        const float32x4_t lo = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(u16)), 16));
        const float32x4_t hi = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(u16)), 16));
        vst1q_f32(actF32 + i, lo);
        vst1q_f32(actF32 + i + 4, hi);
      }
      for (; i < totalAct; ++i) {
        const uint32_t bits = static_cast<uint32_t>(raw[i]) << 16;
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(float));
        actF32[i] = f;
      }
      converted = true;
    }
#endif
#endif
    if (!converted) {
      for (sd::LongType i = 0; i < totalAct; ++i) actF32[i] = static_cast<float>(act[i]);
    }
    qmatmulDispatch_<float, Z>(actF32, wBytes, out, quantType, bpb, epb, M, N, K, numBlocks);
    return;
  }

  qmatmulDispatch_<X, Z>(act, wBytes, out, quantType, bpb, epb, M, N, K, numBlocks);
}

// An operand's logical C-order stream as one dense buffer: the array itself when its layout is dense in C order
// (VendorTensorLayout::isDenseC; a size-1 axis may carry any stride), otherwise a fresh C-order copy (NDArray::dup('c')
// assigns at the same logical coordinates). The caller retires a copy with MmulHelper::deleteTemporary.
static NDArray* qmatmulDenseOperand(NDArray* arr) {
    return kernelspec::VendorTensorLayout::fromShapeInfo(arr->shapeInfo()).isDenseC() ? arr : arr->dup('c');
}

// Where the products are written: the output itself when it is dense in C order, otherwise a fresh dense C-order array
// of its shape and dtype that the caller assigns into the output (NDArray::assign honours the output's strides).
static NDArray* qmatmulDenseTarget(NDArray* output) {
    if (kernelspec::VendorTensorLayout::fromShapeInfo(output->shapeInfo()).isDenseC()) return output;
    std::vector<LongType> shape(output->shapeOf(), output->shapeOf() + output->rankOf());
    return new NDArray('c', shape, output->dataType(), output->getContext());
}

void ggmlQMatMul(sd::LaunchContext* /*context*/,
                 sd::NDArray* activations,
                 sd::NDArray* packedWeights,
                 sd::NDArray* output,
                 int quantType,
                 sd::LongType N,
                 sd::LongType K) {
    if (ggmlQMatMulBytesPerBlock(quantType) < 0 || ggmlQMatMulElemsPerBlock(quantType) < 0) {
        THROW_EXCEPTION("ggml_qmatmul CPU: unsupported quantType");
    }
    if (ggmlOutputDtypeCode(activations->dataType()) < 0 || ggmlOutputDtypeCode(output->dataType()) < 0) {
        THROW_EXCEPTION("ggml_qmatmul CPU: activations and output must be FLOAT32/HALF/BFLOAT16/DOUBLE");
    }

    // qmatmul_ reads the activations as act[m * K + k] and the packed weights from their first byte, and writes
    // out[m * N + n]: dense C-order buffers. Each operand is taken as its LOGICAL C-order stream whatever its layout (a
    // stepped, offset or permuted view, an F-order array) -- itself when dense, else its dense C-order copy -- and a
    // result that cannot be written directly is computed densely and assigned into the output.
    NDArray* act = qmatmulDenseOperand(activations);
    NDArray* weights = qmatmulDenseOperand(packedWeights);
    NDArray* result = qmatmulDenseTarget(output);
    BUILD_DOUBLE_SELECTOR(act->dataType(), result->dataType(), qmatmul_,
                          (act, weights, result, quantType, N, K), SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    if (result != output) {
        output->assign(result);
        MmulHelper::deleteTemporary(result);
    }
    if (act != activations) MmulHelper::deleteTemporary(act);
    if (weights != packedWeights) MmulHelper::deleteTemporary(weights);
}

bool ggmlCanOfferActMulMxfp8Prologue(sd::LaunchContext* /*context*/,
                                     sd::NDArray* /*gate*/,
                                     sd::NDArray* /*up*/,
                                     sd::NDArray* /*deferredOutput*/,
                                     GgmlPendingActMulKind /*kind*/) {
    return false;
}

void ggmlSetPendingActMulPrologue(sd::LaunchContext* /*context*/,
                                  sd::NDArray* /*gate*/,
                                  sd::NDArray* /*up*/,
                                  sd::NDArray* /*deferredOutput*/,
                                  GgmlPendingActMulKind /*kind*/) {}

void ggmlFlushPendingActMulPrologue() {}

bool ggmlHasPendingActMulPrologue() { return false; }

void ggmlFlushPendingActMulIfUnsafeForSlot(sd::NDArray* const* /*inputs*/,
                                           int /*numInputs*/,
                                           sd::NDArray* const* /*outputs*/,
                                           int /*numOutputs*/) {}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_ggml_qmatmul)
