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

#ifndef LIBND4J_ONEDNN_FAST_SGEMM_H
#define LIBND4J_ONEDNN_FAST_SGEMM_H

#include <system/common.h>
#include <algorithm>
#include <cstring>
#include <functional>
#include <vector>

#if HAVE_ONEDNN
#include <dnnl.hpp>
#if DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_THREADPOOL
#include <dnnl_threadpool.hpp>
#endif
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace sd {
namespace detail {

#if defined(__aarch64__)
// Lock-free, thread-local-scratch, BLIS-packed ARM64 NEON 8x12 FP32 SGEMM microkernel.
// oneDNN's dnnl::sgemm has no AArch64 NEON assembly kernel when built without ACL/CBLAS
// (it falls back to unpacked 4x4 C++ ref_gemm_f32.cpp at ~6.8 GFLOP/s on Raspberry Pi 4B).
// This 8x12 vfmaq_laneq_f32 microkernel uses 24 accumulators + 2 A + 3 B = 29/32 NEON
// registers (zero spills), packs A into 8-row and B into 12-col contiguous micro-panels
// sized for Cortex-A72's 32 KB L1D / 1 MB shared L2, and runs lock-free inside our own
// zero-futex spin-pool threads without fighting OpenBLAS's mutex or thread pool.
namespace arm64_sgemm {

constexpr sd::LongType kMR = 8;
constexpr sd::LongType kNR = 12;
constexpr sd::LongType kMC = 64;   // 8 * 8 rows -> 64 * 192 * 4 = 48 KB packed A
constexpr sd::LongType kNC = 60;   // 5 * 12 cols -> 192 * 60 * 4 = 45 KB packed B (9 KB / micro-panel in L1D)
constexpr sd::LongType kKC = 192;  // 93 KB/thread -> 372 KB across 4T on Pi 4B 1 MB shared L2 (vs 640 KB)

static SD_INLINE void packAMicro8(const float* A, sd::LongType lda, sd::LongType mr, sd::LongType kc,
                                  bool transA, float* dst) {
  if (!transA) {
    if (mr == 8) {
      const float* r0 = A + 0 * lda;
      const float* r1 = A + 1 * lda;
      const float* r2 = A + 2 * lda;
      const float* r3 = A + 3 * lda;
      const float* r4 = A + 4 * lda;
      const float* r5 = A + 5 * lda;
      const float* r6 = A + 6 * lda;
      const float* r7 = A + 7 * lda;
      sd::LongType p = 0;
      for (; p + 4 <= kc; p += 4) {
        const float32x4_t a0 = vld1q_f32(r0 + p);
        const float32x4_t a1 = vld1q_f32(r1 + p);
        const float32x4_t a2 = vld1q_f32(r2 + p);
        const float32x4_t a3 = vld1q_f32(r3 + p);
        const float32x4_t t0 = vtrn1q_f32(a0, a1);
        const float32x4_t t1 = vtrn2q_f32(a0, a1);
        const float32x4_t t2 = vtrn1q_f32(a2, a3);
        const float32x4_t t3 = vtrn2q_f32(a2, a3);
        const float32x4_t b0 = vld1q_f32(r4 + p);
        const float32x4_t b1 = vld1q_f32(r5 + p);
        const float32x4_t b2 = vld1q_f32(r6 + p);
        const float32x4_t b3 = vld1q_f32(r7 + p);
        const float32x4_t u0 = vtrn1q_f32(b0, b1);
        const float32x4_t u1 = vtrn2q_f32(b0, b1);
        const float32x4_t u2 = vtrn1q_f32(b2, b3);
        const float32x4_t u3 = vtrn2q_f32(b2, b3);
        vst1q_f32(dst + 0, vcombine_f32(vget_low_f32(t0), vget_low_f32(t2)));
        vst1q_f32(dst + 4, vcombine_f32(vget_low_f32(u0), vget_low_f32(u2)));
        vst1q_f32(dst + 8, vcombine_f32(vget_low_f32(t1), vget_low_f32(t3)));
        vst1q_f32(dst + 12, vcombine_f32(vget_low_f32(u1), vget_low_f32(u3)));
        vst1q_f32(dst + 16, vcombine_f32(vget_high_f32(t0), vget_high_f32(t2)));
        vst1q_f32(dst + 20, vcombine_f32(vget_high_f32(u0), vget_high_f32(u2)));
        vst1q_f32(dst + 24, vcombine_f32(vget_high_f32(t1), vget_high_f32(t3)));
        vst1q_f32(dst + 28, vcombine_f32(vget_high_f32(u1), vget_high_f32(u3)));
        dst += 32;
      }
      for (; p < kc; ++p) {
        dst[0] = r0[p];
        dst[1] = r1[p];
        dst[2] = r2[p];
        dst[3] = r3[p];
        dst[4] = r4[p];
        dst[5] = r5[p];
        dst[6] = r6[p];
        dst[7] = r7[p];
        dst += 8;
      }
    } else {
      for (sd::LongType p = 0; p < kc; ++p) {
        sd::LongType i = 0;
        for (; i < mr; ++i) dst[i] = A[i * lda + p];
        for (; i < 8; ++i) dst[i] = 0.0f;
        dst += 8;
      }
    }
  } else {
    if (mr == 8) {
      for (sd::LongType p = 0; p < kc; ++p) {
        const float* src = A + p * lda;
        vst1q_f32(dst, vld1q_f32(src));
        vst1q_f32(dst + 4, vld1q_f32(src + 4));
        dst += 8;
      }
    } else {
      for (sd::LongType p = 0; p < kc; ++p) {
        const float* src = A + p * lda;
        sd::LongType i = 0;
        for (; i < mr; ++i) dst[i] = src[i];
        for (; i < 8; ++i) dst[i] = 0.0f;
        dst += 8;
      }
    }
  }
}

static SD_INLINE void packBMicro12(const float* B, sd::LongType ldb, sd::LongType kc, sd::LongType nr,
                                   bool transB, float* dst) {
  if (!transB) {
    if (nr == 12) {
      for (sd::LongType p = 0; p < kc; ++p) {
        const float* src = B + p * ldb;
        vst1q_f32(dst, vld1q_f32(src));
        vst1q_f32(dst + 4, vld1q_f32(src + 4));
        vst1q_f32(dst + 8, vld1q_f32(src + 8));
        dst += 12;
      }
    } else {
      for (sd::LongType p = 0; p < kc; ++p) {
        const float* src = B + p * ldb;
        sd::LongType j = 0;
        for (; j < nr; ++j) dst[j] = src[j];
        for (; j < 12; ++j) dst[j] = 0.0f;
        dst += 12;
      }
    }
  } else {
    if (nr == 12) {
      sd::LongType p = 0;
      for (; p + 4 <= kc; p += 4) {
        for (int blk = 0; blk < 3; ++blk) {
          const float* c0 = B + (blk * 4 + 0) * ldb + p;
          const float* c1 = B + (blk * 4 + 1) * ldb + p;
          const float* c2 = B + (blk * 4 + 2) * ldb + p;
          const float* c3 = B + (blk * 4 + 3) * ldb + p;
          const float32x4_t v0 = vld1q_f32(c0);
          const float32x4_t v1 = vld1q_f32(c1);
          const float32x4_t v2 = vld1q_f32(c2);
          const float32x4_t v3 = vld1q_f32(c3);
          const float32x4_t t0 = vtrn1q_f32(v0, v1);
          const float32x4_t t1 = vtrn2q_f32(v0, v1);
          const float32x4_t t2 = vtrn1q_f32(v2, v3);
          const float32x4_t t3 = vtrn2q_f32(v2, v3);
          vst1q_f32(dst + 0 * 12 + blk * 4, vcombine_f32(vget_low_f32(t0), vget_low_f32(t2)));
          vst1q_f32(dst + 1 * 12 + blk * 4, vcombine_f32(vget_low_f32(t1), vget_low_f32(t3)));
          vst1q_f32(dst + 2 * 12 + blk * 4, vcombine_f32(vget_high_f32(t0), vget_high_f32(t2)));
          vst1q_f32(dst + 3 * 12 + blk * 4, vcombine_f32(vget_high_f32(t1), vget_high_f32(t3)));
        }
        dst += 48;
      }
      for (; p < kc; ++p) {
        for (sd::LongType j = 0; j < 12; ++j) dst[j] = B[j * ldb + p];
        dst += 12;
      }
    } else {
      for (sd::LongType p = 0; p < kc; ++p) {
        sd::LongType j = 0;
        for (; j < nr; ++j) dst[j] = B[j * ldb + p];
        for (; j < 12; ++j) dst[j] = 0.0f;
        dst += 12;
      }
    }
  }
}

static void microKernel8x12(sd::LongType kc, const float* __restrict ap, const float* __restrict bp,
                            float* __restrict C, sd::LongType ldc, sd::LongType mr, sd::LongType nr,
                            float alpha, float beta) {
  float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f);
  float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f);
  float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f);
  float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f);
  float32x4_t c40 = vdupq_n_f32(0.0f), c41 = vdupq_n_f32(0.0f), c42 = vdupq_n_f32(0.0f);
  float32x4_t c50 = vdupq_n_f32(0.0f), c51 = vdupq_n_f32(0.0f), c52 = vdupq_n_f32(0.0f);
  float32x4_t c60 = vdupq_n_f32(0.0f), c61 = vdupq_n_f32(0.0f), c62 = vdupq_n_f32(0.0f);
  float32x4_t c70 = vdupq_n_f32(0.0f), c71 = vdupq_n_f32(0.0f), c72 = vdupq_n_f32(0.0f);

  sd::LongType k = 0;
  for (; k + 4 <= kc; k += 4) {
    __builtin_prefetch(ap + 64, 0, 0);
    __builtin_prefetch(bp + 96, 0, 0);
    for (int u = 0; u < 4; ++u) {
      const float32x4_t a0 = vld1q_f32(ap);
      const float32x4_t a1 = vld1q_f32(ap + 4);
      const float32x4_t b0 = vld1q_f32(bp);
      const float32x4_t b1 = vld1q_f32(bp + 4);
      const float32x4_t b2 = vld1q_f32(bp + 8);
      c00 = vfmaq_laneq_f32(c00, b0, a0, 0);
      c01 = vfmaq_laneq_f32(c01, b1, a0, 0);
      c02 = vfmaq_laneq_f32(c02, b2, a0, 0);
      c10 = vfmaq_laneq_f32(c10, b0, a0, 1);
      c11 = vfmaq_laneq_f32(c11, b1, a0, 1);
      c12 = vfmaq_laneq_f32(c12, b2, a0, 1);
      c20 = vfmaq_laneq_f32(c20, b0, a0, 2);
      c21 = vfmaq_laneq_f32(c21, b1, a0, 2);
      c22 = vfmaq_laneq_f32(c22, b2, a0, 2);
      c30 = vfmaq_laneq_f32(c30, b0, a0, 3);
      c31 = vfmaq_laneq_f32(c31, b1, a0, 3);
      c32 = vfmaq_laneq_f32(c32, b2, a0, 3);
      c40 = vfmaq_laneq_f32(c40, b0, a1, 0);
      c41 = vfmaq_laneq_f32(c41, b1, a1, 0);
      c42 = vfmaq_laneq_f32(c42, b2, a1, 0);
      c50 = vfmaq_laneq_f32(c50, b0, a1, 1);
      c51 = vfmaq_laneq_f32(c51, b1, a1, 1);
      c52 = vfmaq_laneq_f32(c52, b2, a1, 1);
      c60 = vfmaq_laneq_f32(c60, b0, a1, 2);
      c61 = vfmaq_laneq_f32(c61, b1, a1, 2);
      c62 = vfmaq_laneq_f32(c62, b2, a1, 2);
      c70 = vfmaq_laneq_f32(c70, b0, a1, 3);
      c71 = vfmaq_laneq_f32(c71, b1, a1, 3);
      c72 = vfmaq_laneq_f32(c72, b2, a1, 3);
      ap += 8;
      bp += 12;
    }
  }
  for (; k < kc; ++k) {
    const float32x4_t a0 = vld1q_f32(ap);
    const float32x4_t a1 = vld1q_f32(ap + 4);
    const float32x4_t b0 = vld1q_f32(bp);
    const float32x4_t b1 = vld1q_f32(bp + 4);
    const float32x4_t b2 = vld1q_f32(bp + 8);
    c00 = vfmaq_laneq_f32(c00, b0, a0, 0);
    c01 = vfmaq_laneq_f32(c01, b1, a0, 0);
    c02 = vfmaq_laneq_f32(c02, b2, a0, 0);
    c10 = vfmaq_laneq_f32(c10, b0, a0, 1);
    c11 = vfmaq_laneq_f32(c11, b1, a0, 1);
    c12 = vfmaq_laneq_f32(c12, b2, a0, 1);
    c20 = vfmaq_laneq_f32(c20, b0, a0, 2);
    c21 = vfmaq_laneq_f32(c21, b1, a0, 2);
    c22 = vfmaq_laneq_f32(c22, b2, a0, 2);
    c30 = vfmaq_laneq_f32(c30, b0, a0, 3);
    c31 = vfmaq_laneq_f32(c31, b1, a0, 3);
    c32 = vfmaq_laneq_f32(c32, b2, a0, 3);
    c40 = vfmaq_laneq_f32(c40, b0, a1, 0);
    c41 = vfmaq_laneq_f32(c41, b1, a1, 0);
    c42 = vfmaq_laneq_f32(c42, b2, a1, 0);
    c50 = vfmaq_laneq_f32(c50, b0, a1, 1);
    c51 = vfmaq_laneq_f32(c51, b1, a1, 1);
    c52 = vfmaq_laneq_f32(c52, b2, a1, 1);
    c60 = vfmaq_laneq_f32(c60, b0, a1, 2);
    c61 = vfmaq_laneq_f32(c61, b1, a1, 2);
    c62 = vfmaq_laneq_f32(c62, b2, a1, 2);
    c70 = vfmaq_laneq_f32(c70, b0, a1, 3);
    c71 = vfmaq_laneq_f32(c71, b1, a1, 3);
    c72 = vfmaq_laneq_f32(c72, b2, a1, 3);
    ap += 8;
    bp += 12;
  }

  if (alpha != 1.0f) {
    c00 = vmulq_n_f32(c00, alpha); c01 = vmulq_n_f32(c01, alpha); c02 = vmulq_n_f32(c02, alpha);
    c10 = vmulq_n_f32(c10, alpha); c11 = vmulq_n_f32(c11, alpha); c12 = vmulq_n_f32(c12, alpha);
    c20 = vmulq_n_f32(c20, alpha); c21 = vmulq_n_f32(c21, alpha); c22 = vmulq_n_f32(c22, alpha);
    c30 = vmulq_n_f32(c30, alpha); c31 = vmulq_n_f32(c31, alpha); c32 = vmulq_n_f32(c32, alpha);
    c40 = vmulq_n_f32(c40, alpha); c41 = vmulq_n_f32(c41, alpha); c42 = vmulq_n_f32(c42, alpha);
    c50 = vmulq_n_f32(c50, alpha); c51 = vmulq_n_f32(c51, alpha); c52 = vmulq_n_f32(c52, alpha);
    c60 = vmulq_n_f32(c60, alpha); c61 = vmulq_n_f32(c61, alpha); c62 = vmulq_n_f32(c62, alpha);
    c70 = vmulq_n_f32(c70, alpha); c71 = vmulq_n_f32(c71, alpha); c72 = vmulq_n_f32(c72, alpha);
  }

  if (mr == 8 && nr == 12) {
    auto storeRow = [&](sd::LongType r, float32x4_t v0, float32x4_t v1, float32x4_t v2) {
      float* cr = C + r * ldc;
      if (beta == 0.0f) {
        vst1q_f32(cr, v0);
        vst1q_f32(cr + 4, v1);
        vst1q_f32(cr + 8, v2);
      } else if (beta == 1.0f) {
        vst1q_f32(cr, vaddq_f32(vld1q_f32(cr), v0));
        vst1q_f32(cr + 4, vaddq_f32(vld1q_f32(cr + 4), v1));
        vst1q_f32(cr + 8, vaddq_f32(vld1q_f32(cr + 8), v2));
      } else {
        vst1q_f32(cr, vfmaq_n_f32(v0, vld1q_f32(cr), beta));
        vst1q_f32(cr + 4, vfmaq_n_f32(v1, vld1q_f32(cr + 4), beta));
        vst1q_f32(cr + 8, vfmaq_n_f32(v2, vld1q_f32(cr + 8), beta));
      }
    };
    storeRow(0, c00, c01, c02);
    storeRow(1, c10, c11, c12);
    storeRow(2, c20, c21, c22);
    storeRow(3, c30, c31, c32);
    storeRow(4, c40, c41, c42);
    storeRow(5, c50, c51, c52);
    storeRow(6, c60, c61, c62);
    storeRow(7, c70, c71, c72);
    return;
  }

  alignas(16) float tmp[8][12];
  vst1q_f32(tmp[0], c00); vst1q_f32(tmp[0] + 4, c01); vst1q_f32(tmp[0] + 8, c02);
  vst1q_f32(tmp[1], c10); vst1q_f32(tmp[1] + 4, c11); vst1q_f32(tmp[1] + 8, c12);
  vst1q_f32(tmp[2], c20); vst1q_f32(tmp[2] + 4, c21); vst1q_f32(tmp[2] + 8, c22);
  vst1q_f32(tmp[3], c30); vst1q_f32(tmp[3] + 4, c31); vst1q_f32(tmp[3] + 8, c32);
  vst1q_f32(tmp[4], c40); vst1q_f32(tmp[4] + 4, c41); vst1q_f32(tmp[4] + 8, c42);
  vst1q_f32(tmp[5], c50); vst1q_f32(tmp[5] + 4, c51); vst1q_f32(tmp[5] + 8, c52);
  vst1q_f32(tmp[6], c60); vst1q_f32(tmp[6] + 4, c61); vst1q_f32(tmp[6] + 8, c62);
  vst1q_f32(tmp[7], c70); vst1q_f32(tmp[7] + 4, c71); vst1q_f32(tmp[7] + 8, c72);
  for (sd::LongType r = 0; r < mr; ++r) {
    float* cr = C + r * ldc;
    if (beta == 0.0f) {
      std::memcpy(cr, tmp[r], static_cast<size_t>(nr) * sizeof(float));
    } else if (beta == 1.0f) {
      for (sd::LongType j = 0; j < nr; ++j) cr[j] += tmp[r][j];
    } else {
      for (sd::LongType j = 0; j < nr; ++j) cr[j] = beta * cr[j] + tmp[r][j];
    }
  }
}

static bool sgemmSingleThreadF32(char transA, char transB, sd::LongType M, sd::LongType N, sd::LongType K,
                                 float alpha, const float* A, sd::LongType lda, const float* B, sd::LongType ldb,
                                 float beta, float* C, sd::LongType ldc) {
  if (M <= 0 || N <= 0) return true;
  if (K <= 0 || alpha == 0.0f) {
    for (sd::LongType i = 0; i < M; ++i) {
      float* cr = C + i * ldc;
      if (beta == 0.0f) {
        std::memset(cr, 0, static_cast<size_t>(N) * sizeof(float));
      } else if (beta != 1.0f) {
        for (sd::LongType j = 0; j < N; ++j) cr[j] *= beta;
      }
    }
    return true;
  }

  const bool tA = (transA == 'T' || transA == 't');
  const bool tB = (transB == 'T' || transB == 't');

  static thread_local std::vector<float> s_packA;
  static thread_local std::vector<float> s_packB;
  const size_t needA = static_cast<size_t>(((kMC + kMR - 1) / kMR) * kMR * kKC);
  const size_t needB = static_cast<size_t>(((kNC + kNR - 1) / kNR) * kNR * kKC);
  if (s_packA.size() < needA) s_packA.resize(needA);
  if (s_packB.size() < needB) s_packB.resize(needB);
  float* packA = s_packA.data();
  float* packB = s_packB.data();

  for (sd::LongType jc = 0; jc < N; jc += kNC) {
    const sd::LongType nc = std::min(kNC, N - jc);
    for (sd::LongType pc = 0; pc < K; pc += kKC) {
      const sd::LongType kc = std::min(kKC, K - pc);
      const float curBeta = (pc == 0) ? beta : 1.0f;

      // Pack B[pc..pc+kc, jc..jc+nc] into contiguous 12-col micro-panels.
      for (sd::LongType jr = 0; jr < nc; jr += kNR) {
        const sd::LongType nr = std::min(kNR, nc - jr);
        const float* bSrc = tB ? (B + (jc + jr) * ldb + pc) : (B + pc * ldb + (jc + jr));
        packBMicro12(bSrc, ldb, kc, nr, tB, packB + jr * kc);
      }

      for (sd::LongType ic = 0; ic < M; ic += kMC) {
        const sd::LongType mc = std::min(kMC, M - ic);
        // Pack A[ic..ic+mc, pc..pc+kc] into contiguous 8-row micro-panels.
        for (sd::LongType ir = 0; ir < mc; ir += kMR) {
          const sd::LongType mr = std::min(kMR, mc - ir);
          const float* aSrc = tA ? (A + pc * lda + (ic + ir)) : (A + (ic + ir) * lda + pc);
          packAMicro8(aSrc, lda, mr, kc, tA, packA + ir * kc);
        }

        for (sd::LongType jr = 0; jr < nc; jr += kNR) {
          const sd::LongType nr = std::min(kNR, nc - jr);
          const float* bp = packB + jr * kc;
          for (sd::LongType ir = 0; ir < mc; ir += kMR) {
            const sd::LongType mr = std::min(kMR, mc - ir);
            microKernel8x12(kc, packA + ir * kc, bp, C + (ic + ir) * ldc + (jc + jr), ldc, mr, nr, alpha, curBeta);
          }
        }
      }
    }
  }
  return true;
}

}  // namespace arm64_sgemm
#endif  // defined(__aarch64__)

#if HAVE_ONEDNN || defined(__aarch64__)
static SD_INLINE bool fastSingleThreadSgemmF32(char transA, char transB, sd::LongType M, sd::LongType N,
                                               sd::LongType K, float alpha, const float* A, sd::LongType lda,
                                               const float* B, sd::LongType ldb, float beta, float* C,
                                               sd::LongType ldc) {
#if defined(__aarch64__)
  return arm64_sgemm::sgemmSingleThreadF32(transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
#elif DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_THREADPOOL
  class SingleThreadPool final : public dnnl::threadpool_interop::threadpool_iface {
   public:
    int get_num_threads() const override { return 1; }
    bool get_in_parallel() const override { return true; }
    uint64_t get_flags() const override { return 0; }
    void parallel_for(int n, const std::function<void(int, int)>& fn) override {
      for (int i = 0; i < n; ++i) fn(i, n);
    }
  };
  static SingleThreadPool s_singlePool;
  return dnnl::threadpool_interop::sgemm(transA, transB, static_cast<dnnl_dim_t>(M), static_cast<dnnl_dim_t>(N),
                                         static_cast<dnnl_dim_t>(K), alpha, A, static_cast<dnnl_dim_t>(lda), B,
                                         static_cast<dnnl_dim_t>(ldb), beta, C, static_cast<dnnl_dim_t>(ldc),
                                         &s_singlePool) == dnnl::status::success;
#else
  return dnnl_sgemm(transA, transB, static_cast<dnnl_dim_t>(M), static_cast<dnnl_dim_t>(N),
                    static_cast<dnnl_dim_t>(K), alpha, A, static_cast<dnnl_dim_t>(lda), B,
                    static_cast<dnnl_dim_t>(ldb), beta, C, static_cast<dnnl_dim_t>(ldc)) == dnnl_success;
#endif
}
#endif

}  // namespace detail
}  // namespace sd

#endif  // LIBND4J_ONEDNN_FAST_SGEMM_H
