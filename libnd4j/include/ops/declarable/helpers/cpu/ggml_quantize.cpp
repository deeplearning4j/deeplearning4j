/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
// @author Eclipse Deeplearning4j
//

#include <ops/declarable/helpers/ggml_quantize.h>
#include <execution/Threads.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <helpers/MmulHelper.h>
#include <system/Environment.h>
#include <system/openmp_pragmas.h>
#include <types/float16.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#define SD_GGML_QUANT_X86_AVX2 1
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

namespace {
template <typename Fn>
void runQuantBlocks_(LongType nb, Fn&& fn) {
  if (nb <= 0) return;
  if (nb <= 128) {
    fn(0, nb);
    return;
  }
  const int maxT = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physCap = std::min(16, maxT);
  const LongType byChunk = std::max<LongType>(1, (nb + 255) / 256);
  const int workers = static_cast<int>(std::min<LongType>(physCap, byChunk));
  if (workers <= 1) {
    fn(0, nb);
    return;
  }
  struct Ctx {
    LongType nb;
    int workers;
    Fn* fn;
  };
  Ctx ctx{nb, workers, &fn};
  auto task = [](int tid, void* raw) {
    const auto* c = static_cast<const Ctx*>(raw);
    const LongType s = (static_cast<LongType>(tid) * c->nb) / c->workers;
    const LongType e = (static_cast<LongType>(tid + 1) * c->nb) / c->workers;
    if (s < e) (*c->fn)(s, e);
  };
  const bool ran = (workers <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                       ? sd::detail::tryRunCpuDecodeSpinTasks(workers, task, &ctx)
                       : (workers <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                          sd::detail::tryRunCpuWideSpinTasks(workers, task, &ctx));
  if (!ran) {
    auto fallback = PRAGMA_THREADS_FOR {
      for (LongType tid = start; tid < stop; ++tid) {
        task(static_cast<int>(tid), &ctx);
      }
    };
    samediff::Threads::parallel_tad(fallback, 0, workers);
  }
}

#if defined(SD_GGML_QUANT_X86_AVX2)
bool ggmlQuantHasAvx2_() {
  static const bool supported = __builtin_cpu_supports("avx2");
  return supported;
}

__attribute__((target("avx2"))) void quantizeQ8_0BlockAvx2_(const float* xb, float id, int8_t* qs) {
  const __m256 vid = _mm256_set1_ps(id);
  const __m256d vHalf = _mm256_set1_pd(0.5);
  const __m256d vSignMask = _mm256_set1_pd(-0.0);
  const __m128i vMin = _mm_set1_epi32(-128);
  const __m128i vMax = _mm_set1_epi32(127);
  for (int g = 0; g < 32; g += 16) {
    const __m256 v0 = _mm256_mul_ps(_mm256_loadu_ps(xb + g), vid);
    const __m256 v1 = _mm256_mul_ps(_mm256_loadu_ps(xb + g + 8), vid);

    const __m256d d0 = _mm256_cvtps_pd(_mm256_castps256_ps128(v0));
    const __m256d d1 = _mm256_cvtps_pd(_mm256_extractf128_ps(v0, 1));
    const __m256d d2 = _mm256_cvtps_pd(_mm256_castps256_ps128(v1));
    const __m256d d3 = _mm256_cvtps_pd(_mm256_extractf128_ps(v1, 1));

    const __m128i q0 = _mm_min_epi32(vMax, _mm_max_epi32(vMin, _mm256_cvttpd_epi32(_mm256_add_pd(d0, _mm256_or_pd(vHalf, _mm256_and_pd(d0, vSignMask))))));
    const __m128i q1 = _mm_min_epi32(vMax, _mm_max_epi32(vMin, _mm256_cvttpd_epi32(_mm256_add_pd(d1, _mm256_or_pd(vHalf, _mm256_and_pd(d1, vSignMask))))));
    const __m128i q2 = _mm_min_epi32(vMax, _mm_max_epi32(vMin, _mm256_cvttpd_epi32(_mm256_add_pd(d2, _mm256_or_pd(vHalf, _mm256_and_pd(d2, vSignMask))))));
    const __m128i q3 = _mm_min_epi32(vMax, _mm_max_epi32(vMin, _mm256_cvttpd_epi32(_mm256_add_pd(d3, _mm256_or_pd(vHalf, _mm256_and_pd(d3, vSignMask))))));

    const __m128i p01 = _mm_packs_epi32(q0, q1);
    const __m128i p23 = _mm_packs_epi32(q2, q3);
    const __m128i packed = _mm_packs_epi16(p01, p23);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(qs + g), packed);
  }
}

__attribute__((target("avx2"))) void quantizeQ4_0BlockAvx2_(const float* xb, float id, uint8_t* qs) {
  const __m256 vid = _mm256_set1_ps(id);
  const __m256 vOff = _mm256_set1_ps(8.5f);
  const __m256i vZero = _mm256_setzero_si256();
  const __m256i vFifteen = _mm256_set1_epi32(15);
  alignas(32) int32_t tmp[32];
  for (int g = 0; g < 32; g += 8) {
    const __m256 v = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + g), vid), vOff);
    const __m256i q = _mm256_min_epi32(vFifteen, _mm256_max_epi32(vZero, _mm256_cvttps_epi32(v)));
    _mm256_store_si256(reinterpret_cast<__m256i*>(tmp + g), q);
  }
  for (int j = 0; j < 16; ++j) {
    qs[j] = static_cast<uint8_t>(tmp[j] | (tmp[j + 16] << 4));
  }
}
#endif
}  // namespace

static constexpr int QK = 32;         // block size for Q4_0 and Q8_0
static constexpr int Q4_0_BYTES = 18; // 2 (fp16 d) + 16 (32 nibbles)
static constexpr int Q8_0_BYTES = 34; // 2 (fp16 d) + 32 (int8)

static SD_INLINE void writeFp16(uint8_t* dst, float v) {
    float16 h = v;
    std::memcpy(dst, &h, 2);
}

// Q4_0: d = max/-8; qs[j] packs elements j (low nibble) and j+16 (high nibble)
// — GGML split-half packing matching GgmlBlockDecodeTemplates.h and ggml_dequantize.cpp.
static void quantizeQ4_0(const float* x, uint8_t* out, LongType numElements) {
    const LongType nb = numElements / QK;
#if defined(SD_GGML_QUANT_X86_AVX2)
    const bool useAvx2 = ggmlQuantHasAvx2_();
#else
    const bool useAvx2 = false;
#endif
    runQuantBlocks_(nb, [&](LongType start, LongType stop) {
        for (LongType b = start; b < stop; ++b) {
            const float* xb = x + b * QK;
            uint8_t* ob = out + b * Q4_0_BYTES;

            float amax = 0.0f, max = 0.0f;
            for (int j = 0; j < QK; j++) {
                const float v = xb[j];
                const float a = std::fabs(v);
                if (a > amax) { amax = a; max = v; }
            }
            const float d = max / -8.0f;
            const float id = d != 0.0f ? 1.0f / d : 0.0f;

            writeFp16(ob, d);
            uint8_t* qs = ob + 2;
#if defined(SD_GGML_QUANT_X86_AVX2)
            if (useAvx2 && std::isfinite(amax) && std::isfinite(id)) {
                quantizeQ4_0BlockAvx2_(xb, id, qs);
                continue;
            }
#endif
            for (int j = 0; j < QK / 2; j++) {
                const float x0 = xb[j] * id;
                const float x1 = xb[j + QK / 2] * id;
                int xi0 = sd::sd_cast<float, int>(x0 + 8.5f);
                int xi1 = sd::sd_cast<float, int>(x1 + 8.5f);
                if (xi0 < 0) xi0 = 0; else if (xi0 > 15) xi0 = 15;
                if (xi1 < 0) xi1 = 0; else if (xi1 > 15) xi1 = 15;
                qs[j] = static_cast<uint8_t>(xi0 | (xi1 << 4));
            }
        }
    });
}

// Q8_0: d = max|x|/127; qs[j] = round(x[j]/d) as int8.
static void quantizeQ8_0(const float* x, uint8_t* out, LongType numElements) {
    const LongType nb = numElements / QK;
#if defined(SD_GGML_QUANT_X86_AVX2)
    const bool useAvx2 = ggmlQuantHasAvx2_();
#else
    const bool useAvx2 = false;
#endif
    runQuantBlocks_(nb, [&](LongType start, LongType stop) {
        for (LongType b = start; b < stop; ++b) {
            const float* xb = x + b * QK;
            uint8_t* ob = out + b * Q8_0_BYTES;

            float amax = 0.0f;
            for (int j = 0; j < QK; j++) amax = std::max(amax, std::fabs(xb[j]));
            const float d = amax / 127.0f;
            const float id = d != 0.0f ? 1.0f / d : 0.0f;

            writeFp16(ob, d);
            int8_t* qs = reinterpret_cast<int8_t*>(ob + 2);
            if (id == 0.0f && amax == 0.0f) {
                std::memset(qs, 0, QK);
                continue;
            }
#if defined(SD_GGML_QUANT_X86_AVX2)
            if (useAvx2 && std::isfinite(amax) && std::isfinite(id)) {
                quantizeQ8_0BlockAvx2_(xb, id, qs);
                continue;
            }
#endif
            for (int j = 0; j < QK; j++) {
                int q = static_cast<int>(std::lround(xb[j] * id));
                if (q > 127) q = 127; else if (q < -128) q = -128;
                qs[j] = static_cast<int8_t>(q);
            }
        }
    });
}

// The input's logical C-order stream as one dense buffer: the input itself when its layout is dense in C order
// (VendorTensorLayout::isDenseC; a size-1 axis may carry any stride), otherwise a fresh C-order copy (NDArray::dup('c')
// assigns at the same logical coordinates). The caller retires a copy with MmulHelper::deleteTemporary.
static NDArray* quantizeInputStream(NDArray* input) {
    return kernelspec::VendorTensorLayout::fromShapeInfo(input->shapeInfo()).isDenseC() ? input : input->dup('c');
}

// Where the packed bytes are written: the output itself when it is dense in C order, otherwise a fresh dense C-order
// array of its shape and dtype that the caller assigns into the output (NDArray::assign honours the output's strides).
static NDArray* quantizeOutputTarget(NDArray* output) {
    if (kernelspec::VendorTensorLayout::fromShapeInfo(output->shapeInfo()).isDenseC()) return output;
    std::vector<LongType> shape(output->shapeOf(), output->shapeOf() + output->rankOf());
    return new NDArray('c', shape, output->dataType(), output->getContext());
}

void ggmlQuantize(LaunchContext* context, NDArray* input, NDArray* output, int quantType) {
    if (quantType != 0 && quantType != 4)
        THROW_EXCEPTION("ggmlQuantize: unsupported quantType (only Q4_0=0 and Q8_0=4 supported)");
    if (input->dataType() != DataType::FLOAT32)
        THROW_EXCEPTION("ggmlQuantize: the input must be FLOAT32 (quantizeImpl converts every other float dtype)");
    const LongType n = input->lengthOf();
    const LongType blockBytes = quantType == 0 ? Q4_0_BYTES : Q8_0_BYTES;
    if (output->lengthOf() != (n / QK) * blockBytes)
        THROW_EXCEPTION("ggmlQuantize: the output must hold exactly one packed block per 32 input elements");

    // Each block is 32 consecutive elements of the input's LOGICAL C-order stream, whatever its layout (a stepped,
    // offset or permuted view, an F-order array): the block loops read one dense buffer, so a layout that is not one is
    // read through its dense C-order copy, and the packed bytes go to a dense target likewise.
    NDArray* x = quantizeInputStream(input);
    NDArray* packed = quantizeOutputTarget(output);
    const auto* xs = x->bufferAsT<float>();
    auto* out = packed->bufferAsT<uint8_t>();
    if (quantType == 0)
        quantizeQ4_0(xs, out, n);  // GGML_QUANT_Q4_0
    else
        quantizeQ8_0(xs, out, n);  // GGML_QUANT_Q8_0
    if (packed != output) {
        output->assign(packed);
        MmulHelper::deleteTemporary(packed);
    }
    if (x != input) MmulHelper::deleteTemporary(x);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
