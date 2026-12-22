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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 18.09.2018
//
#include <array/NDArrayFactory.h>
#include <execution/Threads.h>
#include <helpers/MmulHelper.h>
#include <ops/declarable/helpers/addBias.h>
#include <ops/declarable/helpers/col2im.h>
#include <ops/declarable/helpers/convolutions.h>
#include <ops/declarable/helpers/convolution_compute_target.h>
#include <ops/declarable/helpers/im2col.h>
#include <system/Environment.h>

#include <algorithm>
#include <type_traits>
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif
#if NOT_EXCLUDED(OP_depthwise_conv2d) || NOT_EXCLUDED(OP_sconv2d)
namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {

namespace {

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static bool depthwiseHasAvx2_() {
  static const bool supported = __builtin_cpu_supports("avx2");
  return supported;
}

static __attribute__((target("avx2"))) void depthwise1dInteriorS1Avx2F32_(
    const float* inRow, const float* wCh, float* outRow,
    LongType owInteriorStart, LongType owInteriorEnd,
    LongType kW, LongType pW, LongType dW, LongType wTapStride, float biasVal) {
  const LongType len = owInteriorEnd - owInteriorStart;
  float* dst = outRow + owInteriorStart;
  const float* srcBase = inRow + (owInteriorStart - pW);
  const __m256 vBias = _mm256_set1_ps(biasVal);
  if (kW == 3) {
    const float w0 = wCh[0];
    const float w1 = wCh[wTapStride];
    const float w2 = wCh[2 * wTapStride];
    const __m256 vw0 = _mm256_set1_ps(w0);
    const __m256 vw1 = _mm256_set1_ps(w1);
    const __m256 vw2 = _mm256_set1_ps(w2);
    const float* s0 = srcBase;
    const float* s1 = srcBase + dW;
    const float* s2 = srcBase + 2 * dW;
    LongType j = 0;
    for (; j + 8 <= len; j += 8) {
      __m256 acc = _mm256_add_ps(vBias, _mm256_mul_ps(_mm256_loadu_ps(s0 + j), vw0));
      acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(s1 + j), vw1));
      acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(s2 + j), vw2));
      _mm256_storeu_ps(dst + j, acc);
    }
    for (; j < len; ++j) {
      float acc = biasVal + s0[j] * w0;
      acc += s1[j] * w1;
      acc += s2[j] * w2;
      dst[j] = acc;
    }
    return;
  }
  if (kW == 5) {
    const float w0 = wCh[0], w1 = wCh[wTapStride], w2 = wCh[2 * wTapStride], w3 = wCh[3 * wTapStride], w4 = wCh[4 * wTapStride];
    const __m256 vw0 = _mm256_set1_ps(w0), vw1 = _mm256_set1_ps(w1), vw2 = _mm256_set1_ps(w2),
                 vw3 = _mm256_set1_ps(w3), vw4 = _mm256_set1_ps(w4);
    const float* s0 = srcBase;
    const float* s1 = srcBase + dW;
    const float* s2 = srcBase + 2 * dW;
    const float* s3 = srcBase + 3 * dW;
    const float* s4 = srcBase + 4 * dW;
    LongType j = 0;
    for (; j + 8 <= len; j += 8) {
      __m256 acc = _mm256_add_ps(vBias, _mm256_mul_ps(_mm256_loadu_ps(s0 + j), vw0));
      acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(s1 + j), vw1));
      acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(s2 + j), vw2));
      acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(s3 + j), vw3));
      acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(s4 + j), vw4));
      _mm256_storeu_ps(dst + j, acc);
    }
    for (; j < len; ++j) {
      float acc = biasVal + s0[j] * w0;
      acc += s1[j] * w1;
      acc += s2[j] * w2;
      acc += s3[j] * w3;
      acc += s4[j] * w4;
      dst[j] = acc;
    }
    return;
  }
  if (kW == 7) {
    const float w0 = wCh[0], w1 = wCh[wTapStride], w2 = wCh[2 * wTapStride], w3 = wCh[3 * wTapStride],
                w4 = wCh[4 * wTapStride], w5 = wCh[5 * wTapStride], w6 = wCh[6 * wTapStride];
    const __m256 vw0 = _mm256_set1_ps(w0), vw1 = _mm256_set1_ps(w1), vw2 = _mm256_set1_ps(w2),
                 vw3 = _mm256_set1_ps(w3), vw4 = _mm256_set1_ps(w4), vw5 = _mm256_set1_ps(w5),
                 vw6 = _mm256_set1_ps(w6);
    LongType j = 0;
    for (; j + 8 <= len; j += 8) {
      __m256 acc = _mm256_add_ps(vBias, _mm256_mul_ps(_mm256_loadu_ps(srcBase + j), vw0));
      acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(srcBase + dW + j), vw1));
      acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(srcBase + 2 * dW + j), vw2));
      acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(srcBase + 3 * dW + j), vw3));
      acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(srcBase + 4 * dW + j), vw4));
      acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(srcBase + 5 * dW + j), vw5));
      acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(srcBase + 6 * dW + j), vw6));
      _mm256_storeu_ps(dst + j, acc);
    }
    for (; j < len; ++j) {
      float acc = biasVal + srcBase[j] * w0;
      acc += srcBase[dW + j] * w1;
      acc += srcBase[2 * dW + j] * w2;
      acc += srcBase[3 * dW + j] * w3;
      acc += srcBase[4 * dW + j] * w4;
      acc += srcBase[5 * dW + j] * w5;
      acc += srcBase[6 * dW + j] * w6;
      dst[j] = acc;
    }
    return;
  }
  LongType j0 = 0;
  for (; j0 + 8 <= len; j0 += 8) _mm256_storeu_ps(dst + j0, vBias);
  for (; j0 < len; ++j0) dst[j0] = biasVal;
  for (LongType kw = 0; kw < kW; ++kw) {
    const float wv = wCh[kw * wTapStride];
    const __m256 vwv = _mm256_set1_ps(wv);
    const float* src = srcBase + kw * dW;
    LongType j = 0;
    for (; j + 8 <= len; j += 8) {
      _mm256_storeu_ps(dst + j, _mm256_add_ps(_mm256_loadu_ps(dst + j), _mm256_mul_ps(_mm256_loadu_ps(src + j), vwv)));
    }
    for (; j < len; ++j) dst[j] += src[j] * wv;
  }
}
#elif defined(__aarch64__)
static void depthwise1dInteriorS1NeonF32_(
    const float* inRow, const float* wCh, float* outRow,
    LongType owInteriorStart, LongType owInteriorEnd,
    LongType kW, LongType pW, LongType dW, LongType wTapStride, float biasVal) {
  const LongType len = owInteriorEnd - owInteriorStart;
  float* dst = outRow + owInteriorStart;
  const float* srcBase = inRow + (owInteriorStart - pW);
  const float32x4_t vBias = vdupq_n_f32(biasVal);
  if (kW == 3) {
    const float w0 = wCh[0], w1 = wCh[wTapStride], w2 = wCh[2 * wTapStride];
    const float32x4_t vw0 = vdupq_n_f32(w0), vw1 = vdupq_n_f32(w1), vw2 = vdupq_n_f32(w2);
    const float* s0 = srcBase;
    const float* s1 = srcBase + dW;
    const float* s2 = srcBase + 2 * dW;
    LongType j = 0;
    for (; j + 4 <= len; j += 4) {
      float32x4_t acc = vaddq_f32(vBias, vmulq_f32(vld1q_f32(s0 + j), vw0));
      acc = vaddq_f32(acc, vmulq_f32(vld1q_f32(s1 + j), vw1));
      acc = vaddq_f32(acc, vmulq_f32(vld1q_f32(s2 + j), vw2));
      vst1q_f32(dst + j, acc);
    }
    for (; j < len; ++j) {
      float acc = biasVal + s0[j] * w0;
      acc += s1[j] * w1;
      acc += s2[j] * w2;
      dst[j] = acc;
    }
    return;
  }
  if (kW == 5) {
    const float w0 = wCh[0], w1 = wCh[wTapStride], w2 = wCh[2 * wTapStride], w3 = wCh[3 * wTapStride], w4 = wCh[4 * wTapStride];
    const float32x4_t vw0 = vdupq_n_f32(w0), vw1 = vdupq_n_f32(w1), vw2 = vdupq_n_f32(w2),
                      vw3 = vdupq_n_f32(w3), vw4 = vdupq_n_f32(w4);
    LongType j = 0;
    for (; j + 4 <= len; j += 4) {
      float32x4_t acc = vaddq_f32(vBias, vmulq_f32(vld1q_f32(srcBase + j), vw0));
      acc = vaddq_f32(acc, vmulq_f32(vld1q_f32(srcBase + dW + j), vw1));
      acc = vaddq_f32(acc, vmulq_f32(vld1q_f32(srcBase + 2 * dW + j), vw2));
      acc = vaddq_f32(acc, vmulq_f32(vld1q_f32(srcBase + 3 * dW + j), vw3));
      acc = vaddq_f32(acc, vmulq_f32(vld1q_f32(srcBase + 4 * dW + j), vw4));
      vst1q_f32(dst + j, acc);
    }
    for (; j < len; ++j) {
      float acc = biasVal + srcBase[j] * w0;
      acc += srcBase[dW + j] * w1;
      acc += srcBase[2 * dW + j] * w2;
      acc += srcBase[3 * dW + j] * w3;
      acc += srcBase[4 * dW + j] * w4;
      dst[j] = acc;
    }
    return;
  }
  LongType j0 = 0;
  for (; j0 + 4 <= len; j0 += 4) vst1q_f32(dst + j0, vBias);
  for (; j0 < len; ++j0) dst[j0] = biasVal;
  for (LongType kw = 0; kw < kW; ++kw) {
    const float wv = wCh[kw * wTapStride];
    const float32x4_t vwv = vdupq_n_f32(wv);
    const float* src = srcBase + kw * dW;
    LongType j = 0;
    for (; j + 4 <= len; j += 4) {
      vst1q_f32(dst + j, vaddq_f32(vld1q_f32(dst + j), vmulq_f32(vld1q_f32(src + j), vwv)));
    }
    for (; j < len; ++j) dst[j] += src[j] * wv;
  }
}
#endif

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static __attribute__((target("avx2"))) void depthwise1dNhwcDenseRowAvx2F32_(
    const float* inBatch, const float* wPtr, const float* bPtr, float* outRow,
    LongType iW, LongType iC, LongType ow, LongType kW, LongType sW, LongType pW, LongType dW) {
  const LongType iw0 = ow * sW - pW;
  LongType ic = 0;
  for (; ic + 8 <= iC; ic += 8) {
    __m256 acc = bPtr != nullptr ? _mm256_loadu_ps(bPtr + ic) : _mm256_setzero_ps();
    for (LongType kw = 0; kw < kW; ++kw) {
      const LongType iw = iw0 + kw * dW;
      if (static_cast<uint64_t>(iw) < static_cast<uint64_t>(iW)) {
        acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(inBatch + iw * iC + ic),
                                               _mm256_loadu_ps(wPtr + kw * iC + ic)));
      }
    }
    _mm256_storeu_ps(outRow + ic, acc);
  }
  for (; ic < iC; ++ic) {
    float acc = bPtr != nullptr ? bPtr[ic] : 0.0f;
    for (LongType kw = 0; kw < kW; ++kw) {
      const LongType iw = iw0 + kw * dW;
      if (static_cast<uint64_t>(iw) < static_cast<uint64_t>(iW)) {
        acc += inBatch[iw * iC + ic] * wPtr[kw * iC + ic];
      }
    }
    outRow[ic] = acc;
  }
}

static __attribute__((target("avx2"))) void depthwise1dNhwcFromNcwTile8x8Avx2F32_(
    const float* inBatch, const float* wPtr, const float* bPtr, float* outBatch,
    LongType iW, LongType iC, LongType ow0, LongType kW, LongType pW, LongType dW) {
  LongType ic = 0;
  for (; ic + 8 <= iC; ic += 8) {
    __m256 r[8];
    for (int k = 0; k < 8; ++k) {
      const LongType c = ic + k;
      const float* inRow = inBatch + c * iW + (ow0 - pW);
      __m256 acc = bPtr != nullptr ? _mm256_set1_ps(bPtr[c]) : _mm256_setzero_ps();
      for (LongType kw = 0; kw < kW; ++kw) {
        acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(inRow + kw * dW),
                                               _mm256_set1_ps(wPtr[kw * iC + c])));
      }
      r[k] = acc;
    }
    __m256 t0 = _mm256_unpacklo_ps(r[0], r[1]);
    __m256 t1 = _mm256_unpackhi_ps(r[0], r[1]);
    __m256 t2 = _mm256_unpacklo_ps(r[2], r[3]);
    __m256 t3 = _mm256_unpackhi_ps(r[2], r[3]);
    __m256 t4 = _mm256_unpacklo_ps(r[4], r[5]);
    __m256 t5 = _mm256_unpackhi_ps(r[4], r[5]);
    __m256 t6 = _mm256_unpacklo_ps(r[6], r[7]);
    __m256 t7 = _mm256_unpackhi_ps(r[6], r[7]);
    __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));
    float* zp = outBatch + ow0 * iC + ic;
    _mm256_storeu_ps(zp + 0 * iC, _mm256_permute2f128_ps(s0, s4, 0x20));
    _mm256_storeu_ps(zp + 1 * iC, _mm256_permute2f128_ps(s1, s5, 0x20));
    _mm256_storeu_ps(zp + 2 * iC, _mm256_permute2f128_ps(s2, s6, 0x20));
    _mm256_storeu_ps(zp + 3 * iC, _mm256_permute2f128_ps(s3, s7, 0x20));
    _mm256_storeu_ps(zp + 4 * iC, _mm256_permute2f128_ps(s0, s4, 0x31));
    _mm256_storeu_ps(zp + 5 * iC, _mm256_permute2f128_ps(s1, s5, 0x31));
    _mm256_storeu_ps(zp + 6 * iC, _mm256_permute2f128_ps(s2, s6, 0x31));
    _mm256_storeu_ps(zp + 7 * iC, _mm256_permute2f128_ps(s3, s7, 0x31));
  }
  for (; ic < iC; ++ic) {
    const float* inRow = inBatch + ic * iW + (ow0 - pW);
    const float bv = bPtr != nullptr ? bPtr[ic] : 0.0f;
    for (int t = 0; t < 8; ++t) {
      float acc = bv;
      for (LongType kw = 0; kw < kW; ++kw) acc += inRow[t + kw * dW] * wPtr[kw * iC + ic];
      outBatch[(ow0 + t) * iC + ic] = acc;
    }
  }
}
#elif defined(__aarch64__)
static void depthwise1dNhwcDenseRowNeonF32_(
    const float* inBatch, const float* wPtr, const float* bPtr, float* outRow,
    LongType iW, LongType iC, LongType ow, LongType kW, LongType sW, LongType pW, LongType dW) {
  const LongType iw0 = ow * sW - pW;
  LongType ic = 0;
  for (; ic + 4 <= iC; ic += 4) {
    float32x4_t acc = bPtr != nullptr ? vld1q_f32(bPtr + ic) : vdupq_n_f32(0.0f);
    for (LongType kw = 0; kw < kW; ++kw) {
      const LongType iw = iw0 + kw * dW;
      if (static_cast<uint64_t>(iw) < static_cast<uint64_t>(iW)) {
        acc = vaddq_f32(acc, vmulq_f32(vld1q_f32(inBatch + iw * iC + ic),
                                       vld1q_f32(wPtr + kw * iC + ic)));
      }
    }
    vst1q_f32(outRow + ic, acc);
  }
  for (; ic < iC; ++ic) {
    float acc = bPtr != nullptr ? bPtr[ic] : 0.0f;
    for (LongType kw = 0; kw < kW; ++kw) {
      const LongType iw = iw0 + kw * dW;
      if (static_cast<uint64_t>(iw) < static_cast<uint64_t>(iW)) {
        acc += inBatch[iw * iC + ic] * wPtr[kw * iC + ic];
      }
    }
    outRow[ic] = acc;
  }
}

static void depthwise1dNhwcFromNcwTile4x4NeonF32_(
    const float* inBatch, const float* wPtr, const float* bPtr, float* outBatch,
    LongType iW, LongType iC, LongType ow0, LongType kW, LongType pW, LongType dW) {
  LongType ic = 0;
  for (; ic + 4 <= iC; ic += 4) {
    float32x4_t r[4];
    for (int k = 0; k < 4; ++k) {
      const LongType c = ic + k;
      const float* inRow = inBatch + c * iW + (ow0 - pW);
      float32x4_t acc = bPtr != nullptr ? vdupq_n_f32(bPtr[c]) : vdupq_n_f32(0.0f);
      for (LongType kw = 0; kw < kW; ++kw) {
        acc = vaddq_f32(acc, vmulq_f32(vld1q_f32(inRow + kw * dW), vdupq_n_f32(wPtr[kw * iC + c])));
      }
      r[k] = acc;
    }
    float32x4x2_t a01 = vtrnq_f32(r[0], r[1]);
    float32x4x2_t a23 = vtrnq_f32(r[2], r[3]);
    float* zp = outBatch + ow0 * iC + ic;
    vst1q_f32(zp + 0 * iC, vcombine_f32(vget_low_f32(a01.val[0]), vget_low_f32(a23.val[0])));
    vst1q_f32(zp + 1 * iC, vcombine_f32(vget_low_f32(a01.val[1]), vget_low_f32(a23.val[1])));
    vst1q_f32(zp + 2 * iC, vcombine_f32(vget_high_f32(a01.val[0]), vget_high_f32(a23.val[0])));
    vst1q_f32(zp + 3 * iC, vcombine_f32(vget_high_f32(a01.val[1]), vget_high_f32(a23.val[1])));
  }
  for (; ic < iC; ++ic) {
    const float* inRow = inBatch + ic * iW + (ow0 - pW);
    const float bv = bPtr != nullptr ? bPtr[ic] : 0.0f;
    for (int t = 0; t < 4; ++t) {
      float acc = bv;
      for (LongType kw = 0; kw < kW; ++kw) acc += inRow[t + kw * dW] * wPtr[kw * iC + ic];
      outBatch[(ow0 + t) * iC + ic] = acc;
    }
  }
}
#endif

inline bool depthwiseIsDenseC_(NDArray* arr) {
  return arr != nullptr && arr->ordering() == 'c' && shape::isDenseRowMajor(arr->shapeInfo());
}

template <typename Fn>
void depthwiseRunSpinOrParallel_(LongType totalTasks, LongType totalWork, Fn&& fn) {
  if (totalTasks <= 0) return;
  if (totalTasks <= 1 || totalWork <= 8192) {
    fn(0, totalTasks);
    return;
  }
  const LongType envMax = std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads()));
  const LongType physMax = std::min<LongType>(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    LongType totalTasks;
    int numTasks;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->totalTasks / c->numTasks;
    const LongType rem = c->totalTasks % c->numTasks;
    const LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (totalWork <= 131072) {
    const int numTasks = static_cast<int>(std::min<LongType>({totalTasks, physMax, 8}));
    if (numTasks > 1) {
      SpinCtx ctx{&fn, totalTasks, numTasks};
      if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  } else {
    const int numTasks = static_cast<int>(std::min<LongType>(totalTasks, physMax));
    if (numTasks > 1) {
      SpinCtx ctx{&fn, totalTasks, numTasks};
      if (sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  }
  auto ompFunc = PRAGMA_THREADS_FOR {
    fn(start, stop);
  };
  samediff::Threads::parallel_for(ompFunc, 0, totalTasks, 1);
}

// Direct zero-alloc NHWC 1D depthwise conv2d FP32 fast path (e.g. Piper's 18+ DDSConv depthwise_conv2d ops
// from ONNX Conv.kt: [bS, 1, iW, iC] NHWC dense OR NCW-permuted NHWC view with wFormat==0, mC==1).
bool depthwiseConv2dCpuDirectNhwc1dF32_(NDArray* input, NDArray* weights, NDArray* bias, NDArray* output,
                                        LongType bS, LongType iC, LongType iH, LongType iW,
                                        LongType mC, LongType oC, LongType oH, LongType oW,
                                        LongType kH, LongType kW, LongType sH, LongType sW,
                                        LongType pH, LongType pW, LongType dH, LongType dW,
                                        int wFormat) {
  if (wFormat != 0 || mC != 1 || oC != iC || kH != 1 || iH != 1 || oH != 1 || pH != 0 || sH != 1) {
    return false;
  }
  if (input == nullptr || weights == nullptr || output == nullptr ||
      input->hasPaddedBuffer() || weights->hasPaddedBuffer() || output->hasPaddedBuffer()) {
    return false;
  }
  if (!depthwiseIsDenseC_(weights) || !depthwiseIsDenseC_(output)) return false;
  if (bias != nullptr && (!depthwiseIsDenseC_(bias) || bias->lengthOf() != oC)) return false;

  const bool xDenseNhwc = depthwiseIsDenseC_(input);
  const LongType* xSt = input->stridesOf();
  const bool xNcwView = !xDenseNhwc && (iW == 1 || xSt[2] == 1) && (iC == 1 || xSt[3] == iW) &&
                        (bS == 1 || xSt[0] == iC * iW);
  if (!xDenseNhwc && !xNcwView) return false;

  const float* inPtr = input->bufferAsT<float>();
  const float* wPtr = weights->bufferAsT<float>();
  const float* bPtr = bias != nullptr ? bias->bufferAsT<float>() : nullptr;
  float* outPtr = output->bufferAsT<float>();
  if (inPtr == nullptr || wPtr == nullptr || outPtr == nullptr) return false;

  const LongType totalWork = bS * oW * iC * kW;
  if (xDenseNhwc) {
    const LongType totalRows = bS * oW;
    depthwiseRunSpinOrParallel_(totalRows, totalWork, [&](LongType rowStart, LongType rowEnd) {
      for (LongType r = rowStart; r < rowEnd; ++r) {
        const LongType b = r / oW;
        const LongType ow = r - b * oW;
        const float* inBatch = inPtr + b * iW * iC;
        float* outRow = outPtr + r * iC;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        if (depthwiseHasAvx2_()) {
          depthwise1dNhwcDenseRowAvx2F32_(inBatch, wPtr, bPtr, outRow, iW, iC, ow, kW, sW, pW, dW);
          continue;
        }
#elif defined(__aarch64__)
        depthwise1dNhwcDenseRowNeonF32_(inBatch, wPtr, bPtr, outRow, iW, iC, ow, kW, sW, pW, dW);
        continue;
#endif
        const LongType iw0 = ow * sW - pW;
        for (LongType ic = 0; ic < iC; ++ic) {
          float acc = bPtr != nullptr ? bPtr[ic] : 0.0f;
          for (LongType kw = 0; kw < kW; ++kw) {
            const LongType iw = iw0 + kw * dW;
            if (static_cast<uint64_t>(iw) < static_cast<uint64_t>(iW)) {
              acc += inBatch[iw * iC + ic] * wPtr[kw * iC + ic];
            }
          }
          outRow[ic] = acc;
        }
      }
    });
    return true;
  }

  // NCW-permuted NHWC view [bS, 1, iW, iC] with strides [iC*iW, *, 1, iW].
  const LongType maxSpan = (kW - 1) * dW;
  LongType owInteriorStart = (pW > 0) ? ((pW + sW - 1) / sW) : 0;
  if (owInteriorStart > oW) owInteriorStart = oW;
  LongType owInteriorEnd = 0;
  if (iW > maxSpan) {
    const LongType maxIw0 = iW - 1 - maxSpan;
    owInteriorEnd = (maxIw0 + pW >= 0) ? ((maxIw0 + pW) / sW + 1) : 0;
    if (owInteriorEnd > oW) owInteriorEnd = oW;
  }
  if (owInteriorEnd < owInteriorStart) owInteriorEnd = owInteriorStart;

  auto runBatchRange = [&](LongType b, LongType owStart, LongType owEnd) {
    const float* inBatch = inPtr + b * iC * iW;
    float* outBatch = outPtr + b * oW * iC;
    LongType ow = owStart;
    auto evalScalarOw = [&](LongType pos) {
      const LongType iw0 = pos * sW - pW;
      float* outRow = outBatch + pos * iC;
      for (LongType ic = 0; ic < iC; ++ic) {
        const float* inRow = inBatch + ic * iW;
        float acc = bPtr != nullptr ? bPtr[ic] : 0.0f;
        for (LongType kw = 0; kw < kW; ++kw) {
          const LongType iw = iw0 + kw * dW;
          if (static_cast<uint64_t>(iw) < static_cast<uint64_t>(iW)) {
            acc += inRow[iw] * wPtr[kw * iC + ic];
          }
        }
        outRow[ic] = acc;
      }
    };
    while (ow < owEnd && ow < owInteriorStart) {
      evalScalarOw(ow++);
    }
    const LongType vecEnd = std::min(owEnd, owInteriorEnd);
    if (sW == 1) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
      if (depthwiseHasAvx2_()) {
        for (; ow + 8 <= vecEnd; ow += 8) {
          depthwise1dNhwcFromNcwTile8x8Avx2F32_(inBatch, wPtr, bPtr, outBatch, iW, iC, ow, kW, pW, dW);
        }
      }
#elif defined(__aarch64__)
      for (; ow + 4 <= vecEnd; ow += 4) {
        depthwise1dNhwcFromNcwTile4x4NeonF32_(inBatch, wPtr, bPtr, outBatch, iW, iC, ow, kW, pW, dW);
      }
#endif
    }
    while (ow < owEnd) {
      evalScalarOw(ow++);
    }
  };

#if defined(__aarch64__)
  constexpr LongType kTileW = 4;
#else
  constexpr LongType kTileW = 8;
#endif
  if (bS == 1) {
    const LongType totalTiles = (oW + kTileW - 1) / kTileW;
    depthwiseRunSpinOrParallel_(totalTiles, totalWork, [&](LongType tStart, LongType tEnd) {
      const LongType ow0 = std::min(oW, tStart * kTileW);
      const LongType ow1 = std::min(oW, tEnd * kTileW);
      if (ow0 < ow1) runBatchRange(0, ow0, ow1);
    });
  } else {
    depthwiseRunSpinOrParallel_(bS, totalWork, [&](LongType bStart, LongType bEnd) {
      for (LongType b = bStart; b < bEnd; ++b) runBatchRange(b, 0, oW);
    });
  }
  return true;
}

template <typename T>
bool depthwiseConv2dCpuDirectNchw_(NDArray* input, NDArray* weights, NDArray* bias, NDArray* output,
                                   LongType bS, LongType iC, LongType iH, LongType iW,
                                   LongType mC, LongType oC, LongType oH, LongType oW,
                                   LongType kH, LongType kW, LongType sH, LongType sW,
                                   LongType pH, LongType pW, LongType dH, LongType dW,
                                   int wFormat) {
  if (wFormat < 0 || wFormat > 2) return false;
  if (!depthwiseIsDenseC_(output)) return false;
  if (input == nullptr || input->isEmpty() || input->hasPaddedBuffer() || input->rankOf() != 4 ||
      input->dataBuffer() == nullptr || input->dataBuffer()->primary() == nullptr) {
    return false;
  }
  const bool is1dAlongW = (kH == 1 && iH == 1 && oH == 1 && pH == 0 && sH == 1);
  const bool is1dAlongH = (!is1dAlongW && kW == 1 && iW == 1 && oW == 1 && pW == 0 && sW == 1);
  const bool xDenseC = depthwiseIsDenseC_(input);
  const LongType xStrB = input->strideAt(0);
  const LongType xStrC = input->strideAt(1);
  const bool x1dSliceView =
      !xDenseC && (is1dAlongW || is1dAlongH) && xStrB >= 0 && xStrC >= 0 &&
      (is1dAlongW ? (iW == 1 || input->strideAt(3) == 1) : (iH == 1 || input->strideAt(2) == 1));
  if (!xDenseC && !x1dSliceView) return false;
  if (weights == nullptr || weights->isEmpty() || weights->hasPaddedBuffer() || weights->rankOf() != 4 ||
      weights->dataBuffer() == nullptr || weights->dataBuffer()->primary() == nullptr) {
    return false;
  }
  const int khAxis = (wFormat == 0) ? 0 : (wFormat == 1 ? 2 : 1);
  const int kwAxis = (wFormat == 0) ? 1 : (wFormat == 1 ? 3 : 2);
  const int icAxis = (wFormat == 0) ? 2 : (wFormat == 1 ? 1 : 3);
  const int mcAxis = (wFormat == 0) ? 3 : 0;
  const LongType wStrKh = weights->strideAt(khAxis);
  const LongType wStrKw = weights->strideAt(kwAxis);
  const LongType wStrIc = weights->strideAt(icAxis);
  const LongType wStrMc = weights->strideAt(mcAxis);
  if (wStrKh < 0 || wStrKw < 0 || wStrIc < 0 || wStrMc < 0) return false;
  if (bias != nullptr && (!depthwiseIsDenseC_(bias) || bias->lengthOf() != oC)) return false;

  const T* inPtr = static_cast<const T*>(input->bufferWithOffset(0));
  const T* wPtr = static_cast<const T*>(weights->bufferWithOffset(0));
  const T* bPtr = bias != nullptr ? bias->bufferAsT<T>() : nullptr;
  T* outPtr = output->bufferAsT<T>();

  const LongType inSpatial = iH * iW;
  const LongType outSpatial = oH * oW;
  const LongType totalOutCh = bS * oC;
  const LongType totalWork = totalOutCh * outSpatial * kH * kW;

  if (is1dAlongW || is1dAlongH) {
    // 1D NCHW depthwise conv (both [bS, C, 1, L] and [bS, C, L, 1], dense or strided slice-view input,
    // dense or permuted-view weights): zero-alloc cache-hot AVX2/NEON inner loop.
    const LongType inL = is1dAlongW ? iW : iH;
    const LongType outL = is1dAlongW ? oW : oH;
    const LongType kL = is1dAlongW ? kW : kH;
    const LongType sL = is1dAlongW ? sW : sH;
    const LongType pL = is1dAlongW ? pW : pH;
    const LongType dL = is1dAlongW ? dW : dH;
    const LongType wTapStride = is1dAlongW ? wStrKw : wStrKh;
    const LongType rowStrideB = xDenseC ? (iC * inL) : xStrB;
    const LongType rowStrideC = xDenseC ? inL : xStrC;
    depthwiseRunSpinOrParallel_(totalOutCh, totalWork, [&](LongType chStart, LongType chEnd) {
      for (LongType bo = chStart; bo < chEnd; ++bo) {
        const LongType b = bo / oC;
        const LongType oc = bo - b * oC;
        const LongType ic = oc / mC;
        const LongType m = oc - ic * mC;
        const T* inRow = inPtr + b * rowStrideB + ic * rowStrideC;
        T* outRow = outPtr + bo * outL;
        const T biasVal = bPtr != nullptr ? bPtr[oc] : static_cast<T>(0);
        const T* wCh = wPtr + ic * wStrIc + m * wStrMc;

        // Compute interior [owStart, owEnd) where all kL taps are guaranteed in-bounds.
        const LongType maxSpan = (kL - 1) * dL;
        LongType owInteriorStart = (pL > 0) ? ((pL + sL - 1) / sL) : 0;
        if (owInteriorStart > outL) owInteriorStart = outL;
        LongType owInteriorEnd = 0;
        if (inL > maxSpan) {
          const LongType maxIw0 = inL - 1 - maxSpan;
          owInteriorEnd = (maxIw0 + pL >= 0) ? ((maxIw0 + pL) / sL + 1) : 0;
          if (owInteriorEnd > outL) owInteriorEnd = outL;
        }
        if (owInteriorEnd < owInteriorStart) owInteriorEnd = owInteriorStart;

        auto evalBoundary = [&](LongType ow) {
          T acc = biasVal;
          const LongType iw0 = ow * sL - pL;
          for (LongType kw = 0; kw < kL; ++kw) {
            const LongType iw = iw0 + kw * dL;
            if (static_cast<uint64_t>(iw) < static_cast<uint64_t>(inL)) {
              acc += inRow[iw] * wCh[kw * wTapStride];
            }
          }
          outRow[ow] = acc;
        };

        for (LongType ow = 0; ow < owInteriorStart; ++ow) evalBoundary(ow);
        if (owInteriorStart < owInteriorEnd) {
          if (sL == 1) {
            bool ranSimd = false;
            if constexpr (std::is_same<T, float>::value) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
              if (depthwiseHasAvx2_()) {
                depthwise1dInteriorS1Avx2F32_(inRow, wCh, outRow, owInteriorStart, owInteriorEnd,
                                              kL, pL, dL, wTapStride, biasVal);
                ranSimd = true;
              }
#elif defined(__aarch64__)
              depthwise1dInteriorS1NeonF32_(inRow, wCh, outRow, owInteriorStart, owInteriorEnd,
                                            kL, pL, dL, wTapStride, biasVal);
              ranSimd = true;
#endif
            }
            if (!ranSimd) {
              // Initialize interior output with bias then accumulate per tap so inner loop over ow vectorizes cleanly.
              for (LongType ow = owInteriorStart; ow < owInteriorEnd; ++ow) outRow[ow] = biasVal;
              for (LongType kw = 0; kw < kL; ++kw) {
                const T wv = wCh[kw * wTapStride];
                const T* src = inRow + (owInteriorStart - pL + kw * dL);
                T* dst = outRow + owInteriorStart;
                const LongType len = owInteriorEnd - owInteriorStart;
                for (LongType j = 0; j < len; ++j) {
                  dst[j] += src[j] * wv;
                }
              }
            }
          } else {
            for (LongType ow = owInteriorStart; ow < owInteriorEnd; ++ow) outRow[ow] = biasVal;
            for (LongType kw = 0; kw < kL; ++kw) {
              const T wv = wCh[kw * wTapStride];
              const LongType offset = kw * dL - pL;
              for (LongType ow = owInteriorStart; ow < owInteriorEnd; ++ow) {
                outRow[ow] += inRow[ow * sL + offset] * wv;
              }
            }
          }
        }
        for (LongType ow = owInteriorEnd; ow < outL; ++ow) evalBoundary(ow);
      }
    });
    return true;
  }

  // General 2D NCHW direct depthwise conv: zero-alloc parallel over (b, oc).
  depthwiseRunSpinOrParallel_(totalOutCh, totalWork, [&](LongType chStart, LongType chEnd) {
    for (LongType bo = chStart; bo < chEnd; ++bo) {
      const LongType b = bo / oC;
      const LongType oc = bo - b * oC;
      const LongType ic = oc / mC;
      const LongType m = oc - ic * mC;
      const T* inPlane = inPtr + (b * iC + ic) * inSpatial;
      T* outPlane = outPtr + bo * outSpatial;
      const T biasVal = bPtr != nullptr ? bPtr[oc] : static_cast<T>(0);
      const T* wChBase = wPtr + ic * wStrIc + m * wStrMc;

      for (LongType oh = 0; oh < oH; ++oh) {
        T* outRow = outPlane + oh * oW;
        for (LongType ow = 0; ow < oW; ++ow) outRow[ow] = biasVal;
        const LongType ih0 = oh * sH - pH;
        for (LongType kh = 0; kh < kH; ++kh) {
          const LongType ih = ih0 + kh * dH;
          if (static_cast<uint64_t>(ih) >= static_cast<uint64_t>(iH)) continue;
          const T* inRow = inPlane + ih * iW;
          const T* wKhBase = wChBase + kh * wStrKh;
          for (LongType kw = 0; kw < kW; ++kw) {
            const T wv = wKhBase[kw * wStrKw];
            const LongType offset = kw * dW - pW;
            if (sW == 1) {
              const LongType owStart = std::max<LongType>(0, -offset);
              const LongType owEnd = std::min<LongType>(oW, iW - offset);
              for (LongType ow = owStart; ow < owEnd; ++ow) {
                outRow[ow] += inRow[ow + offset] * wv;
              }
            } else {
              for (LongType ow = 0; ow < oW; ++ow) {
                const LongType iw = ow * sW + offset;
                if (static_cast<uint64_t>(iw) < static_cast<uint64_t>(iW)) {
                  outRow[ow] += inRow[iw] * wv;
                }
              }
            }
          }
        }
      }
    }
  });
  return true;
}

}  // namespace

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Y>
static void depthwiseConv2d_(sd::graph::Context& block, NDArray* input, NDArray* weights,
                             NDArray* bias, NDArray* output, const LongType kH, const LongType kW, const LongType sH,
                             const LongType sW, LongType pH, LongType pW, const LongType dH, const LongType dW, const int paddingMode,
                             const int isNCHW, const int wFormat) {
  // input     [bS, iH, iW, iC] (NHWC) or [bS, iC, iH, iW] (NCHW)
  // weights   [kH, kW, iC, mC], [mC, iC, kH, kW], [mC, kH, kW, iC]
  // bias      [oC] = iC*mC
  // output    [bS, oH, oW, iC*mC] (NHWC) or [bS, iC*mC, oH, oW] (NCHW)

  // kH           filter(kernel) height
  // kW           filter(kernel) width
  // sH           strides height
  // sW           strides width
  // pH           paddings height
  // pW           paddings width
  // dH           dilations height
  // dW           dilations width
  // paddingMode  0-VALID, 1-SAME
  // isNCHW       0-NCHW,  1-NHWC

  LongType bS, iC, iH, iW, mC, oC, oH, oW;  // batch size, input channels, input height/width, channels multiplier(oC =
  // iC*mC), output channels, output height/width
  LongType indIOioC, indIiH, indWmC, indWiC, indWkH, indOoH;  // corresponding indexes
  ConvolutionUtils::getSizesAndIndexesConv2d(isNCHW, wFormat, *input, *output, bS, iC, iH, iW, oC, oH, oW, indIOioC,
                                             indIiH, indWiC, indWmC, indWkH, indOoH);
  mC = weights->sizeAt(indWmC);  // channels multiplier

  // Direct zero-alloc NHWC 1D depthwise conv2d FP32 fast path (before allocating input->permute / 6D columns).
  if (!isNCHW && !sd::Environment::getInstance().isDebug() &&
      input->dataType() == DataType::FLOAT32 && weights->dataType() == DataType::FLOAT32 &&
      output->dataType() == DataType::FLOAT32 &&
      (bias == nullptr || bias->dataType() == DataType::FLOAT32) &&
      kH == 1 && iH == 1 && oH == 1 && sH == 1 && mC == 1 && wFormat == 0) {
    LongType effPH = pH, effPW = pW;
    if (paddingMode == 1 || paddingMode == 2) {
      const LongType eKH = (kH - 1) * dH + 1;
      const LongType eKW = (kW - 1) * dW + 1;
      const LongType totalPadH = std::max<LongType>(0, (oH - 1) * sH + eKH - iH);
      const LongType totalPadW = std::max<LongType>(0, (oW - 1) * sW + eKW - iW);
      if (paddingMode == 1) {
        effPH = totalPadH / 2;
        effPW = totalPadW / 2;
      } else {
        effPH = (kH - 1) * dH;
        effPW = (kW - 1) * dW;
      }
    }
    if (effPH == 0 &&
        depthwiseConv2dCpuDirectNhwc1dF32_(input, weights, bias, output,
                                           bS, iC, iH, iW, mC, oC, oH, oW,
                                           kH, kW, sH, sW, effPH, effPW, dH, dW, wFormat)) {
      return;
    }
  }

  std::vector<std::vector<sd::LongType>> modifColumns = {
      {1, 0, 4, 5, 2, 3},
      {iC, bS * oH * oW, kH * kW}};  // [bS,iC,kH,kW,oH,oW] -> [iC,bS,oH,oW,kH,kW] -> [iC,bS*oH*oW,kH*kW]
  std::vector<std::vector<sd::LongType>> modifOutput, modifWeights;
  std::vector<sd::LongType> outReShape;

  if (!isNCHW) {
    outReShape = {bS, oH, oW, iC, mC};  // [bS,oH,oW,iC*mC] -> [bS,oH,oW,iC,mC]
    modifOutput = {{3, 0, 1, 2, 4},
                   {iC, bS * oH * oW, mC}};             // [bS,oH,oW,iC,mC] -> [iC,bS,oH,oW,mC] -> [iC,bS*oH*oW,mC]
    std::vector<sd::LongType> perm = {0, 3, 1, 2};  // [bS,iH,iW,iC]    -> [bS,iC,iH,iW]
    input = input->permute(perm, false, false);  // [bS,iH,iW,iC]    -> [bS,iC,iH,iW]
  } else {
    outReShape = {bS, iC, mC, oH, oW};  // [bS,iC*mC,oH,oW] -> [bS,iC,mC,oH,oW]
    modifOutput = {{1, 0, 3, 4, 2},
                   {iC, bS * oH * oW, mC}};  // [bS,iC,mC,oH,oW] -> [iC,bS,oH,oW,mC] -> [iC,bS*oH*oW,mC]
  }

  if (0 == wFormat)
    modifWeights = {{2, 0, 1, 3}, {iC, kH * kW, mC}};
  else if (1 == wFormat)
    modifWeights = {{1, 2, 3, 0}, {iC, kH * kW, mC}};
  else
    modifWeights = {{3, 1, 2, 0}, {iC, kH * kW, mC}};

  // For SAME/CAUSAL padding modes, compute padding values using the TF formula.
  // NOTE: Do NOT use calcPadding2D's SAME branch here -- its symmetry adjustment
  // can produce negative padding values for stride>1 cases. Compute directly,
  // mirroring convolutions_conv2d.cpp/convolutions_conv2dBP.cpp.
  if (paddingMode == 1 || paddingMode == 2) {
    const LongType eKH = (kH - 1) * dH + 1;
    const LongType eKW = (kW - 1) * dW + 1;
    LongType totalPadH = std::max((LongType)0, (oH - 1) * sH + eKH - iH);
    LongType totalPadW = std::max((LongType)0, (oW - 1) * sW + eKW - iW);
    if (paddingMode == 1) {
      // SAME: centered padding, extra goes to bottom/right (TF convention)
      pH = totalPadH / 2;
      pW = totalPadW / 2;
    } else {
      // CAUSAL: explicit left-only padding = (kernel-1) * dilation
      pH = (kH - 1) * dH;
      pW = (kW - 1) * dW;
    }
  }

  // Direct zero-alloc NCHW CPU fast path for dense C-order float/double (eliminates 6D im2col + tensorDot).
  if (isNCHW && !sd::Environment::getInstance().isDebug() &&
      input->dataType() == weights->dataType() && input->dataType() == output->dataType() &&
      (bias == nullptr || bias->dataType() == output->dataType())) {
    if (input->dataType() == DataType::FLOAT32 &&
        depthwiseConv2dCpuDirectNchw_<float>(input, weights, bias, output,
                                             bS, iC, iH, iW, mC, oC, oH, oW,
                                             kH, kW, sH, sW, pH, pW, dH, dW, wFormat)) {
      return;
    }
    if (input->dataType() == DataType::DOUBLE &&
        depthwiseConv2dCpuDirectNchw_<double>(input, weights, bias, output,
                                              bS, iC, iH, iW, mC, oC, oH, oW,
                                              kH, kW, sH, sW, pH, pW, dH, dW, wFormat)) {
      return;
    }
  }

  std::vector<sd::LongType> colShape = {bS, iC, kH, kW, oH, oW};
  // Output channel c * mC + m is filter m of input channel c: the output's channels split in logical
  // (C) order whatever its memory order (splitting one axis always gives a view)
  NDArray columns('c', colShape, input->dataType(), input->getContext());
  // The GEMM writes the compute target (convolution_compute_target.h): the output's type joined with the data, the
  // weights and the bias, so a bias wider than the output is added at its own precision and the sum is rounded into
  // the output once. It has the output's shape and order, so the channel split below is a view of it as of output.
  helpers::ConvolutionComputeTarget target(
      output, helpers::convolutionComputeType(output->dataType(), {input, weights, bias}));
  NDArray *outputReshaped = target.get()->reshape('c', outReShape, false);
  NDArray *zero = NDArrayFactory::create(0.f, input->getContext());

  // CAUSAL (paddingMode==2) and SAME (paddingMode==1) both hand pH/pW straight to im2col, exactly
  // like VALID (paddingMode==0) does -- im2col's own index arithmetic (helpers/cpu/im2col.cpp)
  // applies the left-only/centered padding by bounds-checking each window read and writing *zero
  // for any out-of-range coordinate, with no floating-point operation of its own. There is no
  // materialized padded copy here: do not reintroduce one as a way to influence downstream
  // allocation/alignment -- that masks a real MmulHelper/tensorDot determinism bug (or a genuine
  // im2col content bug) instead of fixing it. See the DEPTHWISE_CONV2D_COLUMNS dump below (enabled
  // via Nd4j.getEnvironment().setDebug(true)) for bit-level comparison against the pad-then-VALID
  // reference when chasing non-bit-exact CAUSAL results.
  helpers::im2col(*output->getContext(), *input, columns, kH, kW, sH, sW, pH, pW, dH, dW,
                  *zero);  // [bS, iC, iH, iW] is convoluted to [bS, iC, kH, kW, oH, oW]

  if (sd::Environment::getInstance().isDebug()) {
    columns.printIndexedBuffer(("DEPTHWISE_CONV2D_COLUMNS paddingMode=" + std::to_string(paddingMode) +
                                 " pH=" + std::to_string(pH) + " pW=" + std::to_string(pW)).c_str());
  }

  MmulHelper::tensorDot(&columns, weights, outputReshaped, modifColumns, modifWeights,
                        modifOutput);  // [iC, bS*oH*oW, kW*kH] x [iC, kH*kW, mC] = [iC, bS*oH*oW, mC]
   delete zero;

  helpers::addConvolutionBias(block, *target.get(), bias, isNCHW);
  target.roundIntoOutput();

  delete outputReshaped;
  if (!isNCHW) delete input;
}

void ConvolutionUtils::depthwiseConv2d(sd::graph::Context& block, NDArray* input, NDArray* weights,
                                       NDArray* bias, NDArray* output, const LongType kH, const LongType kW, const LongType sH,
                                       const LongType sW, LongType pH, LongType pW, const LongType dH, const LongType dW, const int paddingMode,
                                       const int isNCHW, const int wFormat) {
  // depthwiseConv2d_ never touches X/Y either: columns/output flow through MmulHelper::tensorDot,
  // which already promotes mixed int/float operands (ops::helpers::mixedGemmComputeType -- BOOL
  // included, cast() covers BOOL->FLOAT32). The op's own descriptor admits ANY input 0 and its
  // DECLARE_SHAPE_FN allocates output in the weights' floating type, so only the dispatch here
  // needs widening: every common type (BOOL added to the numeric types), matching conv2d above.
  BUILD_SINGLE_SELECTOR_TWICE(
      input->dataType(), depthwiseConv2d_,
      (block, input, weights, bias, output, kH, kW, sH, sW, pH, pW, dH, dW, paddingMode, isNCHW, wFormat),
      SD_COMMON_TYPES);
}

namespace helpers {
SD_LIB_HIDDEN bool tryRunCpuDirectDepthwiseConv2dF32(
    NDArray* input, NDArray* weights, NDArray* bias, NDArray* output,
    LongType kH, LongType kW, LongType sH, LongType sW,
    LongType pH, LongType pW, LongType dH, LongType dW,
    int paddingMode, int isNCHW, int wFormat) {
  if (sd::Environment::getInstance().isDebug() || wFormat < 0 || wFormat > 2 ||
      paddingMode < 0 || paddingMode > 2 || input == nullptr || weights == nullptr || output == nullptr ||
      input->dataType() != DataType::FLOAT32 || output->dataType() != DataType::FLOAT32 ||
      (weights->dataType() != DataType::FLOAT32 && weights->dataType() != DataType::HALF &&
       weights->dataType() != DataType::BFLOAT16) ||
      (bias != nullptr && bias->dataType() != DataType::FLOAT32)) {
    return false;
  }
  const LongType bS = input->sizeAt(0);
  const LongType iC = isNCHW ? input->sizeAt(1) : input->sizeAt(3);
  const LongType iH = isNCHW ? input->sizeAt(2) : input->sizeAt(1);
  const LongType iW = isNCHW ? input->sizeAt(3) : input->sizeAt(2);
  const LongType oC = isNCHW ? output->sizeAt(1) : output->sizeAt(3);
  const LongType oH = isNCHW ? output->sizeAt(2) : output->sizeAt(1);
  const LongType oW = isNCHW ? output->sizeAt(3) : output->sizeAt(2);
  if (iC <= 0 || oC <= 0 || (oC % iC) != 0) return false;
  const LongType mC = oC / iC;
  if (paddingMode == 1 || paddingMode == 2) {
    const LongType eKH = (kH - 1) * dH + 1;
    const LongType eKW = (kW - 1) * dW + 1;
    const LongType totalPadH = std::max<LongType>(0, (oH - 1) * sH + eKH - iH);
    const LongType totalPadW = std::max<LongType>(0, (oW - 1) * sW + eKW - iW);
    if (paddingMode == 1) {
      pH = totalPadH / 2;
      pW = totalPadW / 2;
    } else {
      pH = (kH - 1) * dH;
      pW = (kW - 1) * dW;
    }
  }
  // Exact widening for FP16/BF16 weights (e.g. Kokoro ONNX quantized ConvTranspose depthwise layers
  // where activations are FLOAT32 and weights are HALF). Avoids falling back to generic im2col+mmul.
  if (weights->dataType() == DataType::HALF || weights->dataType() == DataType::BFLOAT16) {
    if (weights->isEmpty() || weights->hasPaddedBuffer() || weights->rankOf() != 4 ||
        weights->dataBuffer() == nullptr || weights->dataBuffer()->primary() == nullptr ||
        weights->lengthOf() <= 0 || weights->lengthOf() > 1048576) {
      return false;
    }
    const LongType d0 = weights->sizeAt(0);
    const LongType d1 = weights->sizeAt(1);
    const LongType d2 = weights->sizeAt(2);
    const LongType d3 = weights->sizeAt(3);
    const LongType st0 = weights->strideAt(0);
    const LongType st1 = weights->strideAt(1);
    const LongType st2 = weights->strideAt(2);
    const LongType st3 = weights->strideAt(3);
    if (st0 < 0 || st1 < 0 || st2 < 0 || st3 < 0) return false;
    static thread_local std::vector<float> s_wF32;
    const size_t total = static_cast<size_t>(d0) * static_cast<size_t>(d1) *
                         static_cast<size_t>(d2) * static_cast<size_t>(d3);
    if (s_wF32.size() < total) s_wF32.resize(total);
    float* dst = s_wF32.data();
    auto widenLoop = [&](const auto* src) {
      size_t outIdx = 0;
      for (LongType i0 = 0; i0 < d0; ++i0) {
        const LongType o0 = i0 * st0;
        for (LongType i1 = 0; i1 < d1; ++i1) {
          const LongType o1 = o0 + i1 * st1;
          for (LongType i2 = 0; i2 < d2; ++i2) {
            const LongType o2 = o1 + i2 * st2;
            for (LongType i3 = 0; i3 < d3; ++i3) {
              dst[outIdx++] = static_cast<float>(src[o2 + i3 * st3]);
            }
          }
        }
      }
    };
    if (weights->dataType() == DataType::HALF) {
      widenLoop(static_cast<const float16*>(weights->bufferWithOffset(0)));
    } else {
      widenLoop(static_cast<const bfloat16*>(weights->bufferWithOffset(0)));
    }
    LongType wDims[4] = {d0, d1, d2, d3};
    const LongType* wShape = ConstantShapeHelper::getInstance().createShapeInfo(DataType::FLOAT32, 'c', 4, wDims);
    if (wShape == nullptr) return false;
    NDArray wF32(static_cast<void*>(dst), const_cast<LongType*>(wShape), LaunchContext::defaultContext(), false, 0);
    if (!isNCHW) {
      return depthwiseConv2dCpuDirectNhwc1dF32_(
          input, &wF32, bias, output, bS, iC, iH, iW, mC, oC, oH, oW,
          kH, kW, sH, sW, pH, pW, dH, dW, wFormat);
    }
    return depthwiseConv2dCpuDirectNchw_<float>(
        input, &wF32, bias, output, bS, iC, iH, iW, mC, oC, oH, oW,
        kH, kW, sH, sW, pH, pW, dH, dW, wFormat);
  }
  if (!isNCHW) {
    return depthwiseConv2dCpuDirectNhwc1dF32_(
        input, weights, bias, output, bS, iC, iH, iW, mC, oC, oH, oW,
        kH, kW, sH, sW, pH, pW, dH, dW, wFormat);
  }
  return depthwiseConv2dCpuDirectNchw_<float>(
      input, weights, bias, output, bS, iC, iH, iW, mC, oC, oH, oW,
      kH, kW, sH, sW, pH, pW, dH, dW, wFormat);
}
}  // namespace helpers

}  // namespace ops
}  // namespace sd
#endif