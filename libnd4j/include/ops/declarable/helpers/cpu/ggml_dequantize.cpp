/* SPDX-License-Identifier: Apache-2.0 */
#include <execution/Threads.h>
#include <graph/kernelspec/GgmlBlockDecodeTemplates.h>
#include <ops/declarable/helpers/ggml_dequantize.h>
#include <system/Environment.h>
#include <algorithm>
#include <cstring>
#include <string>
#include <type_traits>

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#include <helpers/cpu/x86_cpu_features.h>
#include <immintrin.h>
#define SD_GGML_DEQUANT_X86_AVX2 1
#endif

#if NOT_EXCLUDED(OP_ggml_dequantize)
namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {

template <typename Fn>
static void dqRunSpinOrParallel_(LongType blocks, LongType totalElems, Fn&& fn) {
  if (blocks <= 1 || totalElems <= 4096) {
    if (blocks > 0) fn(0, blocks);
    return;
  }
  const LongType envMax = std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads()));
  const LongType physMax = std::min<LongType>(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    LongType blocks;
    int numTasks;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->blocks / c->numTasks;
    const LongType rem = c->blocks % c->numTasks;
    const LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (totalElems <= 65536) {
    const int numTasks = static_cast<int>(std::min<LongType>({blocks, physMax, 8, std::max<LongType>(2, totalElems / 4096)}));
    if (numTasks > 1) {
      SpinCtx ctx{&fn, blocks, numTasks};
      if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  } else {
    const int numTasks = static_cast<int>(std::min<LongType>({blocks, physMax, std::max<LongType>(2, totalElems / 8192)}));
    if (numTasks > 1) {
      SpinCtx ctx{&fn, blocks, numTasks};
      if (sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, blocks, 1, std::min<LongType>(blocks, physMax));
}

}  // namespace

namespace {

SD_INLINE float dqFp16BitsToF32Exact_(uint16_t h) {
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

SD_INLINE uint16_t dqReadU16Le_(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

#if defined(SD_GGML_DEQUANT_X86_AVX2)
static bool dqHasAvx2_() {
  static const bool supported = __builtin_cpu_supports("avx2");
  return supported;
}

static bool dqHasAvx2F16c_() {
  static const bool supported = __builtin_cpu_supports("avx2") && sd::cpuSupportsF16c();
  return supported;
}

// 0-ULP bit-identical to float16.h (ADR-0154 canonical NaN 0x7fff).
static __attribute__((target("avx2,f16c"))) void dqStoreF32ToF16Avx2_(
    const float* src, uint16_t* dst, int count) {
  const __m128i vCanonNan16 = _mm_set1_epi16(0x7fff);
  int i = 0;
  for (; i + 32 <= count; i += 32) {
    const __m256 vf0 = _mm256_loadu_ps(src + i);
    const __m256 vf1 = _mm256_loadu_ps(src + i + 8);
    const __m256 vf2 = _mm256_loadu_ps(src + i + 16);
    const __m256 vf3 = _mm256_loadu_ps(src + i + 24);
    const __m128i vh0 = _mm256_cvtps_ph(vf0, _MM_FROUND_TO_NEAREST_INT);
    const __m128i vh1 = _mm256_cvtps_ph(vf1, _MM_FROUND_TO_NEAREST_INT);
    const __m128i vh2 = _mm256_cvtps_ph(vf2, _MM_FROUND_TO_NEAREST_INT);
    const __m128i vh3 = _mm256_cvtps_ph(vf3, _MM_FROUND_TO_NEAREST_INT);
    const __m256i n0 = _mm256_castps_si256(_mm256_cmp_ps(vf0, vf0, _CMP_UNORD_Q));
    const __m256i n1 = _mm256_castps_si256(_mm256_cmp_ps(vf1, vf1, _CMP_UNORD_Q));
    const __m256i n2 = _mm256_castps_si256(_mm256_cmp_ps(vf2, vf2, _CMP_UNORD_Q));
    const __m256i n3 = _mm256_castps_si256(_mm256_cmp_ps(vf3, vf3, _CMP_UNORD_Q));
    const __m128i m0 = _mm_packs_epi32(_mm256_castsi256_si128(n0), _mm256_extracti128_si256(n0, 1));
    const __m128i m1 = _mm_packs_epi32(_mm256_castsi256_si128(n1), _mm256_extracti128_si256(n1, 1));
    const __m128i m2 = _mm_packs_epi32(_mm256_castsi256_si128(n2), _mm256_extracti128_si256(n2, 1));
    const __m128i m3 = _mm_packs_epi32(_mm256_castsi256_si128(n3), _mm256_extracti128_si256(n3, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_blendv_epi8(vh0, vCanonNan16, m0));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 8), _mm_blendv_epi8(vh1, vCanonNan16, m1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 16), _mm_blendv_epi8(vh2, vCanonNan16, m2));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 24), _mm_blendv_epi8(vh3, vCanonNan16, m3));
  }
  for (; i + 8 <= count; i += 8) {
    const __m256 vf = _mm256_loadu_ps(src + i);
    const __m128i vh = _mm256_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT);
    const __m256i isNan32 = _mm256_castps_si256(_mm256_cmp_ps(vf, vf, _CMP_UNORD_Q));
    const __m128i isNan16 = _mm_packs_epi32(
        _mm256_castsi256_si128(isNan32), _mm256_extracti128_si256(isNan32, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_blendv_epi8(vh, vCanonNan16, isNan16));
  }
  for (; i < count; ++i) {
    const float16 h = static_cast<float16>(src[i]);
    dst[i] = h.data.x;
  }
}

// 0-ULP bit-identical to bfloat16.h (RNE + canonical NaN 0x7FC0).
static __attribute__((target("avx2"))) void dqStoreF32ToBf16Avx2_(
    const float* src, uint16_t* dst, int count) {
  const __m256i vOne = _mm256_set1_epi32(1);
  const __m256i vBias = _mm256_set1_epi32(0x7fff);
  const __m256i vCanonNan = _mm256_set1_epi32(0x7FC0);
  int i = 0;
  for (; i + 16 <= count; i += 16) {
    const __m256 vf0 = _mm256_loadu_ps(src + i);
    const __m256 vf1 = _mm256_loadu_ps(src + i + 8);
    const __m256i n0 = _mm256_castps_si256(_mm256_cmp_ps(vf0, vf0, _CMP_UNORD_Q));
    const __m256i n1 = _mm256_castps_si256(_mm256_cmp_ps(vf1, vf1, _CMP_UNORD_Q));
    const __m256i u0 = _mm256_castps_si256(vf0);
    const __m256i u1 = _mm256_castps_si256(vf1);
    const __m256i r0 = _mm256_srli_epi32(
        _mm256_add_epi32(u0, _mm256_add_epi32(vBias, _mm256_and_si256(_mm256_srli_epi32(u0, 16), vOne))), 16);
    const __m256i r1 = _mm256_srli_epi32(
        _mm256_add_epi32(u1, _mm256_add_epi32(vBias, _mm256_and_si256(_mm256_srli_epi32(u1, 16), vOne))), 16);
    const __m256i res0 = _mm256_blendv_epi8(r0, vCanonNan, n0);
    const __m256i res1 = _mm256_blendv_epi8(r1, vCanonNan, n1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                     _mm_packus_epi32(_mm256_castsi256_si128(res0), _mm256_extracti128_si256(res0, 1)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 8),
                     _mm_packus_epi32(_mm256_castsi256_si128(res1), _mm256_extracti128_si256(res1, 1)));
  }
  for (; i + 8 <= count; i += 8) {
    const __m256 vf = _mm256_loadu_ps(src + i);
    const __m256i isNan = _mm256_castps_si256(_mm256_cmp_ps(vf, vf, _CMP_UNORD_Q));
    const __m256i u = _mm256_castps_si256(vf);
    const __m256i rounded = _mm256_srli_epi32(
        _mm256_add_epi32(u, _mm256_add_epi32(vBias, _mm256_and_si256(_mm256_srli_epi32(u, 16), vOne))), 16);
    const __m256i res32 = _mm256_blendv_epi8(rounded, vCanonNan, isNan);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                     _mm_packus_epi32(_mm256_castsi256_si128(res32), _mm256_extracti128_si256(res32, 1)));
  }
  for (; i < count; ++i) {
    const bfloat16 bf = static_cast<bfloat16>(src[i]);
    dst[i] = bf._data;
  }
}

// Strict non-FMA AVX2 decoders: 0-ULP bit-identical to kernelspec::ggml::decode.
static __attribute__((target("avx2"))) void dqQ4_0Avx2_(const uint8_t* block, float* dst) {
  const __m256 vd = _mm256_set1_ps(dqFp16BitsToF32Exact_(dqReadU16Le_(block)));
  const __m128i maskLow = _mm_set1_epi8(0x0F);
  const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 2));
  const __m128i lo = _mm_sub_epi8(_mm_and_si128(raw, maskLow), _mm_set1_epi8(8));
  const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), maskLow), _mm_set1_epi8(8));
  _mm256_storeu_ps(dst + 0, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo))));
  _mm256_storeu_ps(dst + 8, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)))));
  _mm256_storeu_ps(dst + 16, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi))));
  _mm256_storeu_ps(dst + 24, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)))));
}

static __attribute__((target("avx2"))) void dqQ4_1Avx2_(const uint8_t* block, float* dst) {
  const __m256 vd = _mm256_set1_ps(dqFp16BitsToF32Exact_(dqReadU16Le_(block)));
  const __m256 vm = _mm256_set1_ps(dqFp16BitsToF32Exact_(dqReadU16Le_(block + 2)));
  const __m128i maskLow = _mm_set1_epi8(0x0F);
  const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 4));
  const __m128i lo = _mm_and_si128(raw, maskLow);
  const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), maskLow);
  _mm256_storeu_ps(dst + 0, _mm256_add_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo))), vm));
  _mm256_storeu_ps(dst + 8, _mm256_add_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)))), vm));
  _mm256_storeu_ps(dst + 16, _mm256_add_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi))), vm));
  _mm256_storeu_ps(dst + 24, _mm256_add_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)))), vm));
}

static __attribute__((target("avx2"))) void dqQ8_0Avx2_(const uint8_t* block, float* dst) {
  const __m256 vd = _mm256_set1_ps(dqFp16BitsToF32Exact_(dqReadU16Le_(block)));
  const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 2));
  const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 18));
  _mm256_storeu_ps(dst + 0, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(r0))));
  _mm256_storeu_ps(dst + 8, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(r0, 8)))));
  _mm256_storeu_ps(dst + 16, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(r1))));
  _mm256_storeu_ps(dst + 24, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(r1, 8)))));
}

static __attribute__((target("avx2"))) void dqQ4_KAvx2_(const uint8_t* block, float* dst) {
  const float d = dqFp16BitsToF32Exact_(dqReadU16Le_(block));
  const float dmin = dqFp16BitsToF32Exact_(dqReadU16Le_(block + 2));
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

static __attribute__((target("avx2"))) void dqQ5_KAvx2_(const uint8_t* block, float* dst) {
  const float d = dqFp16BitsToF32Exact_(dqReadU16Le_(block));
  const float dmin = dqFp16BitsToF32Exact_(dqReadU16Le_(block + 2));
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

static __attribute__((target("avx2"))) void dqQ6_KAvx2_(const uint8_t* block, float* dst) {
  const uint8_t* ql = block;
  const uint8_t* qh = block + 128;
  const int8_t* sc = reinterpret_cast<const int8_t*>(block + 192);
  const float d = dqFp16BitsToF32Exact_(dqReadU16Le_(block + 208));
  const __m128i mask4 = _mm_set1_epi8(0x0F);
  const __m128i mask2 = _mm_set1_epi8(0x03);
  const __m128i bias32 = _mm_set1_epi8(32);

  for (int half = 0; half < 2; ++half) {
    const uint8_t* qlH = ql + half * 64;
    const uint8_t* qhH = qh + half * 32;
    const int8_t* scH = sc + half * 8;
    float* outH = dst + half * 128;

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

static __attribute__((target("avx2"))) void dqQ5_0Avx2_(const uint8_t* block, float* dst) {
  const __m256 vd = _mm256_set1_ps(dqFp16BitsToF32Exact_(dqReadU16Le_(block)));
  uint32_t qh = 0;
  std::memcpy(&qh, block + 2, sizeof(uint32_t));
  const __m128i maskLow = _mm_set1_epi8(0x0F);
  const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 6));
  const __m128i lo4 = _mm_and_si128(raw, maskLow);
  const __m128i hi4 = _mm_and_si128(_mm_srli_epi16(raw, 4), maskLow);
  // Expand 16 low bits (for 0..15) and 16 high bits (for 16..31) of qh into byte masks of 0 or 16.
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

static __attribute__((target("avx2"))) void dqQ5_1Avx2_(const uint8_t* block, float* dst) {
  const __m256 vd = _mm256_set1_ps(dqFp16BitsToF32Exact_(dqReadU16Le_(block)));
  const __m256 vm = _mm256_set1_ps(dqFp16BitsToF32Exact_(dqReadU16Le_(block + 2)));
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

static __attribute__((target("avx2"))) void dqQ2_KAvx2_(const uint8_t* block, float* dst) {
  const uint8_t* scales = block;
  const uint8_t* qs = block + 16;
  const float d = dqFp16BitsToF32Exact_(dqReadU16Le_(block + 80));
  const float dmin = dqFp16BitsToF32Exact_(dqReadU16Le_(block + 82));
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

static __attribute__((target("avx2"))) void dqQ3_KAvx2_(const uint8_t* block, float* dst) {
  const uint8_t* hmask = block;
  const uint8_t* qs = block + 32;
  const uint8_t* scales = block + 96;
  const float d = dqFp16BitsToF32Exact_(dqReadU16Le_(block + 108));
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

static bool tryDequantBlockAvx2_(const uint8_t* block, float* dst, int format) {
  switch (format) {
    case 0: dqQ4_0Avx2_(block, dst); return true;
    case 1: dqQ4_1Avx2_(block, dst); return true;
    case 2: dqQ5_0Avx2_(block, dst); return true;
    case 3: dqQ5_1Avx2_(block, dst); return true;
    case 4: dqQ8_0Avx2_(block, dst); return true;
    case 6: dqQ2_KAvx2_(block, dst); return true;
    case 7: dqQ3_KAvx2_(block, dst); return true;
    case 8: dqQ4_KAvx2_(block, dst); return true;
    case 9: dqQ5_KAvx2_(block, dst); return true;
    case 10: dqQ6_KAvx2_(block, dst); return true;
    default: return false;
  }
}
#endif

}  // namespace

// The output storage is independent of the FP32 decode computation.
template <typename T>
static void dequantize(NDArray* input, NDArray* output, int format) {
  namespace ggml = kernelspec::ggml;
  const auto* bytes = reinterpret_cast<const uint8_t*>(input->buffer());
  auto* result = output->bufferAsT<T>();
  const LongType length = output->lengthOf();
  const LongType* zShape = output->shapeInfo();
  const LongType stride = input->strideAt(0);
  const int elements = ggml::blockElements(format), packed = ggml::blockBytes(format);
  const LongType blocks = length / elements + (length % elements != 0);
  const bool inContig = (input->rankOf() == 1)
                            ? (stride == 1)
                            : (input->ordering() == 'c' && input->ews() == 1);
  const bool contiguousOut =
      output->ordering() == 'c' && shape::strideDescendingCAscendingF(const_cast<LongType*>(zShape));

  if (contiguousOut && inContig) {
#if defined(SD_GGML_DEQUANT_X86_AVX2)
    const bool useAvx2 = dqHasAvx2_() &&
                         (format == 0 || format == 1 || format == 2 || format == 3 || format == 4 ||
                          format == 6 || format == 7 || format == 8 || format == 9 || format == 10);
    const bool useAvx2F16Store = useAvx2 && dqHasAvx2F16c_();
#else
    const bool useAvx2 = false;
    const bool useAvx2F16Store = false;
#endif
    dqRunSpinOrParallel_(blocks, length, [&](LongType start, LongType stop) {
      alignas(32) float tmp[256];
      for (LongType b = start; b < stop; ++b) {
        const uint8_t* blk = bytes + b * packed;
        const LongType base = b * elements;
        const int count = static_cast<int>((base + elements <= length) ? elements : (length - base));
#if defined(SD_GGML_DEQUANT_X86_AVX2)
        if (useAvx2) {
          if constexpr (std::is_same<T, float>::value) {
            if (count == elements) {
              tryDequantBlockAvx2_(blk, result + base, format);
              continue;
            }
          }
          tryDequantBlockAvx2_(blk, tmp, format);
          if constexpr (std::is_same<T, float16>::value) {
            if (useAvx2F16Store) {
              dqStoreF32ToF16Avx2_(tmp, reinterpret_cast<uint16_t*>(result + base), count);
              continue;
            }
          } else if constexpr (std::is_same<T, bfloat16>::value) {
            dqStoreF32ToBf16Avx2_(tmp, reinterpret_cast<uint16_t*>(result + base), count);
            continue;
          }
          for (int j = 0; j < count; ++j) result[base + j] = static_cast<T>(tmp[j]);
          continue;
        }
#endif
        ggml::ScalarAccess access{blk, 1};
        for (int j = 0; j < count; ++j) {
          result[base + j] = static_cast<T>(static_cast<float>(ggml::decode(access, format, j)));
        }
      }
    });
    return;
  }

  dqRunSpinOrParallel_(blocks, length, [&](LongType start, LongType stop) {
    for (LongType b = start; b < stop; ++b) {
      ggml::ScalarAccess access{bytes + b * packed * stride, stride};
      for (int j = 0; j < elements && b * elements + j < length; ++j) {
        const LongType at = b * elements + j;
        LongType coordinates[SD_MAX_RANK], offset;
        INDEX2COORDS(at, shape::rank(zShape), shape::shapeOf(zShape), coordinates);
        COORDS2INDEX(shape::rank(zShape), shape::stride(zShape), coordinates, offset);
        result[offset] = static_cast<T>(static_cast<float>(ggml::decode(access, format, j)));
      }
    }
  });
}

void ggmlDequantize(LaunchContext* context, NDArray* input, NDArray* output, int quantType) {
  namespace ggml = kernelspec::ggml;
  const int packed = ggml::blockBytes(quantType);
  if (packed < 0) {
    const std::string message = "ggml_dequantize: unknown quantType " + std::to_string(quantType);
    THROW_EXCEPTION(message.c_str());
  }
  const bool inDenseC = (input->ordering() == 'c' && input->ews() == 1);
  if (input->rankOf() < 1 || (input->rankOf() > 1 && !inDenseC) ||
      (input->dataType() != DataType::INT8 && input->dataType() != DataType::UINT8))
    THROW_EXCEPTION("ggml_dequantize: packed input must be a dense C-order INT8/UINT8 byte array");
  const LongType elements = ggml::blockElements(quantType);
  const LongType length = output->lengthOf();
  const LongType blocks = length / elements + (length % elements != 0);
  if (blocks > input->lengthOf() / packed)
    THROW_EXCEPTION("ggml_dequantize: truncated packed block buffer");
  if (ggmlOutputDtypeCode(output->dataType()) < 0)
    THROW_EXCEPTION("ggml_dequantize: output must be FLOAT32/HALF/BFLOAT16/DOUBLE");
  NDArray::preparePrimaryUse({output}, {input});
  BUILD_SINGLE_SELECTOR(output->dataType(), dequantize, (input, output, quantType), SD_FLOAT_TYPES);
  NDArray::registerPrimaryUse({output}, {input});
}
}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
