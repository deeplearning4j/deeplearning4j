#include <array/NDArrayFactory.h>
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
/* Copyright 2016 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

//
//  @author sgazeos@gmail.com
//
#include <execution/Threads.h>
#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/image_resize.h>
#include <system/Environment.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "../cross.h"
#include <system/selective_rendering.h>
#if NOT_EXCLUDED(OP_image_resize) || NOT_EXCLUDED(OP_resize_images) || NOT_EXCLUDED(OP_resize_bilinear) || \
    NOT_EXCLUDED(OP_resize_bicubic) || NOT_EXCLUDED(OP_resize_area) || NOT_EXCLUDED(OP_resize_nearest_neighbor)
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
static void imgResizeRunSpinOrParallel_(LongType totalTasks, LongType totalWork, Fn&& fn) {
  if (totalTasks <= 0) return;
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physMax = std::min(16, envMax);
  if (totalTasks <= 1 || physMax <= 1 || totalWork < 16384) {
    fn(0, totalTasks);
    return;
  }
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    LongType total;
    int workers;
  };
  auto spinFn = +[](int tid, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->total / c->workers;
    const LongType rem = c->total % c->workers;
    const LongType s = tid * base + (tid < rem ? tid : rem);
    const LongType e = s + base + (tid < rem ? 1 : 0);
    if (s < e) (*c->fn)(s, e);
  };
  if (totalWork < 262144) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {totalTasks, static_cast<LongType>(cap), std::max<LongType>(2, totalWork / 16384)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, totalTasks, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {totalTasks, static_cast<LongType>(cap), std::max<LongType>(2, totalWork / 32768)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, totalTasks, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, totalTasks, 1, std::min<LongType>(totalTasks, physMax));
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static __attribute__((target("avx2,fma"))) void imgResize1dLinearUpsampleCh1Avx2Fma_(
    const float* __restrict inRow, float* __restrict outRow, sd::LongType inputWidth,
    sd::LongType xStart, sd::LongType xStop, float invScale) {
  const float maxU = static_cast<float>(inputWidth - 1);
  const __m256 vInvScale = _mm256_set1_ps(invScale);
  const __m256 vOff = _mm256_setr_ps(0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f, 7.5f);
  const __m256 vHalf = _mm256_set1_ps(0.5f);
  sd::LongType x = xStart;
  for (; x + 8 <= xStop; x += 8) {
    const float u0 = (static_cast<float>(x) + 0.5f) * invScale - 0.5f;
    const float u7 = (static_cast<float>(x + 7) + 0.5f) * invScale - 0.5f;
    if (u7 <= 0.0f) {
      _mm256_storeu_ps(outRow + x, _mm256_set1_ps(inRow[0]));
      continue;
    }
    if (u0 >= maxU) {
      _mm256_storeu_ps(outRow + x, _mm256_set1_ps(inRow[inputWidth - 1]));
      continue;
    }
    if (u0 >= 0.0f && u7 < maxU) {
      const sd::LongType i0 = static_cast<sd::LongType>(std::floor(u0));
      const sd::LongType i7 = static_cast<sd::LongType>(std::floor(u7));
      if (i0 == i7 && i0 + 1 < inputWidth) {
        const __m256 vx = _mm256_add_ps(_mm256_set1_ps(static_cast<float>(x)), vOff);
        const __m256 vu = _mm256_fmsub_ps(vx, vInvScale, vHalf);
        const __m256 vFrac = _mm256_sub_ps(vu, _mm256_set1_ps(static_cast<float>(i0)));
        const float a = inRow[i0];
        const float b = inRow[i0 + 1];
        _mm256_storeu_ps(outRow + x, _mm256_fmadd_ps(vFrac, _mm256_set1_ps(b - a), _mm256_set1_ps(a)));
        continue;
      }
    }
    for (sd::LongType k = 0; k < 8; ++k) {
      const float u = (static_cast<float>(x + k) + 0.5f) * invScale - 0.5f;
      if (u <= 0.0f) {
        outRow[x + k] = inRow[0];
      } else if (u >= maxU) {
        outRow[x + k] = inRow[inputWidth - 1];
      } else {
        const sd::LongType idx = static_cast<sd::LongType>(std::floor(u));
        const float frac = u - static_cast<float>(idx);
        outRow[x + k] = inRow[idx] + frac * (inRow[idx + 1] - inRow[idx]);
      }
    }
  }
  for (; x < xStop; ++x) {
    const float u = (static_cast<float>(x) + 0.5f) * invScale - 0.5f;
    if (u <= 0.0f) {
      outRow[x] = inRow[0];
    } else if (u >= maxU) {
      outRow[x] = inRow[inputWidth - 1];
    } else {
      const sd::LongType idx = static_cast<sd::LongType>(std::floor(u));
      const float frac = u - static_cast<float>(idx);
      outRow[x] = inRow[idx] + frac * (inRow[idx + 1] - inRow[idx]);
    }
  }
}
#elif defined(__aarch64__)
static void imgResize1dLinearUpsampleCh1Neon_(
    const float* __restrict inRow, float* __restrict outRow, sd::LongType inputWidth,
    sd::LongType xStart, sd::LongType xStop, float invScale) {
  const float maxU = static_cast<float>(inputWidth - 1);
  const float32x4_t vInvScale = vdupq_n_f32(invScale);
  const float offArr[4] = {0.5f, 1.5f, 2.5f, 3.5f};
  const float32x4_t vOff = vld1q_f32(offArr);
  const float32x4_t vHalf = vdupq_n_f32(0.5f);
  sd::LongType x = xStart;
  for (; x + 4 <= xStop; x += 4) {
    const float u0 = (static_cast<float>(x) + 0.5f) * invScale - 0.5f;
    const float u3 = (static_cast<float>(x + 3) + 0.5f) * invScale - 0.5f;
    if (u3 <= 0.0f) {
      vst1q_f32(outRow + x, vdupq_n_f32(inRow[0]));
      continue;
    }
    if (u0 >= maxU) {
      vst1q_f32(outRow + x, vdupq_n_f32(inRow[inputWidth - 1]));
      continue;
    }
    if (u0 >= 0.0f && u3 < maxU) {
      const sd::LongType i0 = static_cast<sd::LongType>(std::floor(u0));
      const sd::LongType i3 = static_cast<sd::LongType>(std::floor(u3));
      if (i0 == i3 && i0 + 1 < inputWidth) {
        const float32x4_t vx = vaddq_f32(vdupq_n_f32(static_cast<float>(x)), vOff);
        const float32x4_t vu = vsubq_f32(vmulq_f32(vx, vInvScale), vHalf);
        const float32x4_t vFrac = vsubq_f32(vu, vdupq_n_f32(static_cast<float>(i0)));
        const float a = inRow[i0];
        const float b = inRow[i0 + 1];
        vst1q_f32(outRow + x, vfmaq_f32(vdupq_n_f32(a), vFrac, vdupq_n_f32(b - a)));
        continue;
      }
    }
    for (sd::LongType k = 0; k < 4; ++k) {
      const float u = (static_cast<float>(x + k) + 0.5f) * invScale - 0.5f;
      if (u <= 0.0f) {
        outRow[x + k] = inRow[0];
      } else if (u >= maxU) {
        outRow[x + k] = inRow[inputWidth - 1];
      } else {
        const sd::LongType idx = static_cast<sd::LongType>(std::floor(u));
        const float frac = u - static_cast<float>(idx);
        outRow[x + k] = inRow[idx] + frac * (inRow[idx + 1] - inRow[idx]);
      }
    }
  }
  for (; x < xStop; ++x) {
    const float u = (static_cast<float>(x) + 0.5f) * invScale - 0.5f;
    if (u <= 0.0f) {
      outRow[x] = inRow[0];
    } else if (u >= maxU) {
      outRow[x] = inRow[inputWidth - 1];
    } else {
      const sd::LongType idx = static_cast<sd::LongType>(std::floor(u));
      const float frac = u - static_cast<float>(idx);
      outRow[x] = inRow[idx] + frac * (inRow[idx + 1] - inRow[idx]);
    }
  }
}
#endif
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static __attribute__((target("avx2,fma"))) void imgResize1dLinearUpsampleMultiChAvx2_(
    const float* __restrict inBatch, float* __restrict outBatch, sd::LongType inputWidth,
    sd::LongType channels, sd::LongType inW, sd::LongType inC, sd::LongType outW,
    sd::LongType xStart, sd::LongType xStop, float invScale) {
  const float maxU = static_cast<float>(inputWidth - 1);
  float v0[64];
  float v1[64];
  sd::LongType curI0 = -1;
  sd::LongType curI1 = -1;
  for (sd::LongType x = xStart; x < xStop; ++x) {
    const float u = (static_cast<float>(x) + 0.5f) * invScale - 0.5f;
    sd::LongType i0 = 0;
    sd::LongType i1 = 0;
    float frac = 0.0f;
    if (u <= 0.0f) {
      i0 = 0;
      i1 = 0;
    } else if (u >= maxU) {
      i0 = inputWidth - 1;
      i1 = inputWidth - 1;
    } else {
      i0 = static_cast<sd::LongType>(std::floor(u));
      i1 = i0 + 1;
      frac = u - static_cast<float>(i0);
    }
    if (i0 != curI0 || i1 != curI1) {
      const float* p0 = inBatch + i0 * inW;
      const float* p1 = inBatch + i1 * inW;
      if (inC == 1) {
        std::memcpy(v0, p0, static_cast<size_t>(channels) * sizeof(float));
        std::memcpy(v1, p1, static_cast<size_t>(channels) * sizeof(float));
      } else {
        for (sd::LongType c = 0; c < channels; ++c) {
          v0[c] = p0[c * inC];
          v1[c] = p1[c * inC];
        }
      }
      curI0 = i0;
      curI1 = i1;
    }
    const float w0 = 1.0f - frac;
    float* outPix = outBatch + x * outW;
    const __m256 vw0 = _mm256_set1_ps(w0);
    const __m256 vf = _mm256_set1_ps(frac);
    sd::LongType c = 0;
    for (; c + 8 <= channels; c += 8) {
      const __m256 a0 = _mm256_loadu_ps(v0 + c);
      const __m256 a1 = _mm256_loadu_ps(v1 + c);
      _mm256_storeu_ps(outPix + c, _mm256_add_ps(_mm256_mul_ps(vw0, a0), _mm256_mul_ps(vf, a1)));
    }
    for (; c < channels; ++c) {
      outPix[c] = w0 * v0[c] + frac * v1[c];
    }
  }
}
#elif defined(__aarch64__)
static void imgResize1dLinearUpsampleMultiChNeon_(
    const float* __restrict inBatch, float* __restrict outBatch, sd::LongType inputWidth,
    sd::LongType channels, sd::LongType inW, sd::LongType inC, sd::LongType outW,
    sd::LongType xStart, sd::LongType xStop, float invScale) {
  const float maxU = static_cast<float>(inputWidth - 1);
  float v0[64];
  float v1[64];
  sd::LongType curI0 = -1;
  sd::LongType curI1 = -1;
  for (sd::LongType x = xStart; x < xStop; ++x) {
    const float u = (static_cast<float>(x) + 0.5f) * invScale - 0.5f;
    sd::LongType i0 = 0;
    sd::LongType i1 = 0;
    float frac = 0.0f;
    if (u <= 0.0f) {
      i0 = 0;
      i1 = 0;
    } else if (u >= maxU) {
      i0 = inputWidth - 1;
      i1 = inputWidth - 1;
    } else {
      i0 = static_cast<sd::LongType>(std::floor(u));
      i1 = i0 + 1;
      frac = u - static_cast<float>(i0);
    }
    if (i0 != curI0 || i1 != curI1) {
      const float* p0 = inBatch + i0 * inW;
      const float* p1 = inBatch + i1 * inW;
      if (inC == 1) {
        std::memcpy(v0, p0, static_cast<size_t>(channels) * sizeof(float));
        std::memcpy(v1, p1, static_cast<size_t>(channels) * sizeof(float));
      } else {
        for (sd::LongType c = 0; c < channels; ++c) {
          v0[c] = p0[c * inC];
          v1[c] = p1[c * inC];
        }
      }
      curI0 = i0;
      curI1 = i1;
    }
    const float w0 = 1.0f - frac;
    float* outPix = outBatch + x * outW;
    const float32x4_t vw0 = vdupq_n_f32(w0);
    const float32x4_t vf = vdupq_n_f32(frac);
    sd::LongType c = 0;
    for (; c + 4 <= channels; c += 4) {
      const float32x4_t a0 = vld1q_f32(v0 + c);
      const float32x4_t a1 = vld1q_f32(v1 + c);
      vst1q_f32(outPix + c, vaddq_f32(vmulq_f32(vw0, a0), vmulq_f32(vf, a1)));
    }
    for (; c < channels; ++c) {
      outPix[c] = w0 * v0[c] + frac * v1[c];
    }
  }
}
#endif
}  // namespace

template <class Scaler, typename C>
static inline void computeInterpolationWeights(sd::LongType outSize, sd::LongType inSize, C scale,
                                               BilinearInterpolationData* interpolationData) {
  interpolationData[outSize].bottomIndex = 0;
  interpolationData[outSize].topIndex = 0;

  imgResizeRunSpinOrParallel_(outSize, outSize * 4, [=](sd::LongType start, sd::LongType stop) {
    for (sd::LongType i = start; i < stop; ++i) {
      sd::LongType bottomIndex, topIndex;
      C interpolarValue;
      computeBilinearAxisTap<Scaler>(i, scale, inSize, bottomIndex, topIndex, interpolarValue);
      interpolationData[i].bottomIndex = bottomIndex;
      interpolationData[i].topIndex = topIndex;
      interpolationData[i].interpolarValue = interpolarValue;
    }
  });
}

/**
 * Computes the bilinear interpolation from the appropriate 4 double points
 * and the linear interpolation weights.
 */
//    static void
//    resizeImage(NDArray *images, sd::LongType batchSize, sd::LongType inHeight, sd::LongType inWidth,
//    sd::LongType outHeight,
//                sd::LongType outWidth, sd::LongType channels,
//                std::vector<BilinearInterpolationData> const& xs,
//                std::vector<BilinearInterpolationData> const& ys,
//                NDArray *output);

// The images are read and written through the strides of their arrays (from the buffer pointers of the arrays, which
// include the offset of a view): views and arrays of any order work. The x weights hold offsets along the input's
// width axis, the y weights plain row indices.
// Bilinear is DOUBLE for every storage type on every artifact (ADR-0134): the sample cascade runs in C = double.
template <typename T, typename Z, typename C = double>
static void resizeImage_(T const* pInputBuf, sd::LongType batchSize, sd::LongType outHeight, sd::LongType outWidth,
                         sd::LongType channels, sd::LongType inBatchStride, sd::LongType inRowStride,
                         sd::LongType inChannelStride, sd::LongType outBatchStride, sd::LongType outRowStride,
                         sd::LongType outColumnStride, sd::LongType outChannelStride,
                         std::vector<BilinearInterpolationData> const& xs,
                         std::vector<BilinearInterpolationData> const& ys, Z* pOutputBuf) {
  BilinearInterpolationData const* xsPtr = xs.data();
  BilinearInterpolationData const* ysPtr = ys.data();

  auto computeBilinear = [](C topLeft, C topRight, C bottomLeft, C bottomRight, C xVal,
                            C yVal) {
    const C top = imageResizeLerp<C>(topLeft, topRight, xVal);
    const C bottom = imageResizeLerp<C>(bottomLeft, bottomRight, xVal);
    return imageResizeLerp<C>(top, bottom, yVal);
  };

  const sd::LongType totalRows = batchSize * outHeight;
  const sd::LongType totalWork = totalRows * outWidth * channels * 4;
  const bool unitChan = (inChannelStride == 1 && outChannelStride == 1);

  imgResizeRunSpinOrParallel_(totalRows, totalWork, [=](sd::LongType start, sd::LongType stop) {
    for (sd::LongType row = start; row < stop; ++row) {
      const sd::LongType batch = row / outHeight;
      const sd::LongType y = row % outHeight;
      const T* pInput = pInputBuf + batch * inBatchStride;
      Z* pOutput = pOutputBuf + batch * outBatchStride + y * outRowStride;
      const T* ysInputLowerPtr = pInput + ysPtr[y].bottomIndex * inRowStride;
      const T* ysInputUpperPtr = pInput + ysPtr[y].topIndex * inRowStride;
      const C yVal = ysPtr[y].interpolarValue;
      if (unitChan) {
        for (sd::LongType x = 0; x < outWidth; ++x) {
          const sd::LongType xsBottom = xsPtr[x].bottomIndex;
          const sd::LongType xsTop = xsPtr[x].topIndex;
          const C xVal = xsPtr[x].interpolarValue;
          const T* tlPtr = ysInputLowerPtr + xsBottom;
          const T* trPtr = ysInputLowerPtr + xsTop;
          const T* blPtr = ysInputUpperPtr + xsBottom;
          const T* brPtr = ysInputUpperPtr + xsTop;
          Z* dst = pOutput + x * outColumnStride;
          for (sd::LongType c = 0; c < channels; ++c) {
            dst[c] = computeBilinear(C(tlPtr[c]), C(trPtr[c]), C(blPtr[c]), C(brPtr[c]), xVal, yVal);
          }
        }
      } else {
        for (sd::LongType x = 0; x < outWidth; ++x) {
          const sd::LongType xsBottom = xsPtr[x].bottomIndex;
          const sd::LongType xsTop = xsPtr[x].topIndex;
          const C xVal = xsPtr[x].interpolarValue;
          Z* dst = pOutput + x * outColumnStride;
          for (sd::LongType c = 0; c < channels; ++c) {
            const sd::LongType channelOffset = c * inChannelStride;
            C topLeft(ysInputLowerPtr[xsBottom + channelOffset]);
            C topRight(ysInputLowerPtr[xsTop + channelOffset]);
            C bottomLeft(ysInputUpperPtr[xsBottom + channelOffset]);
            C bottomRight(ysInputUpperPtr[xsTop + channelOffset]);
            dst[c * outChannelStride] =
                computeBilinear(topLeft, topRight, bottomLeft, bottomRight, xVal, yVal);
          }
        }
      }
    }
  });
}

// Bilinear's scales, positions and weights are DOUBLE for every storage type, as its cascade is (ADR-0134).
template <typename X, typename Z, typename C = double>
static sd::Status resizeBilinearFunctor_(NDArray * images, int const width, int const height,
                                         bool const alignCorners, bool const halfPixelCenter, NDArray* output) {
  ImageResizerStateT<C> st(alignCorners, halfPixelCenter);
  auto status = st.validateAndCalculateOutputSize(images, width, height);
  if (status != sd::Status::OK) return status;

  const sd::LongType batchSize = images->sizeAt(0);
  const sd::LongType inHeight = images->sizeAt(1);
  const sd::LongType inWidth = images->sizeAt(2);
  const sd::LongType channels = images->sizeAt(3);

  const sd::LongType outHeight = output->sizeAt(1);
  const sd::LongType outWidth = output->sizeAt(2);

  // Handle no-op resizes efficiently.
  if (outHeight == inHeight && outWidth == inWidth) {
    output->assign(images);
    return sd::Status::OK;
  }

  std::vector<BilinearInterpolationData> ys(outHeight + 1);
  std::vector<BilinearInterpolationData> xs(outWidth + 1);
  if (halfPixelCenter) {
    computeInterpolationWeights<HalfPixelScaler>(outHeight, inHeight, st.heightScale, ys.data());
    computeInterpolationWeights<HalfPixelScaler>(outWidth, inWidth, st.widthScale, xs.data());

  } else {
    // Compute the cached interpolation weights on the x and y dimensions.
    computeInterpolationWeights<LegacyScaler>(outHeight, inHeight, st.heightScale, ys.data());
    computeInterpolationWeights<LegacyScaler>(outWidth, inWidth, st.widthScale, xs.data());
  }
  const sd::LongType xsSize = static_cast<sd::LongType>(xs.size());
  // Scale x interpolation weights to offsets along the input's width axis, to avoid a multiplication during iteration.
  const sd::LongType inColumnStride = images->strideAt(2);
  for (sd::LongType i = 0; i < xsSize; ++i) {
    xs[i].bottomIndex *= inColumnStride;
    xs[i].topIndex *= inColumnStride;
  }

  resizeImage_<X, Z, C>(images->bufferAsT<X>(), batchSize, outHeight, outWidth, channels, images->strideAt(0),
                     images->strideAt(1), images->strideAt(3), output->strideAt(0), output->strideAt(1),
                     output->strideAt(2), output->strideAt(3), xs, ys, output->bufferAsT<Z>());
  return sd::Status::OK;
}

template <class Scaler, typename T, typename Z, typename C = ResizeWorkType<Z>>
void resizeNeighborImpl(ImageResizerStateT<C> const& st, NDArray * images, NearestMode nearestMode, NDArray* output) {
  const sd::LongType batchSize = st.batchSize;
  const sd::LongType inHeight = st.inHeight;
  const sd::LongType inWidth = st.inWidth;
  const sd::LongType channels = st.channels;

  const sd::LongType outHeight = st.outHeight;
  const sd::LongType outWidth = st.outWidth;
  const T* input = images->bufferAsT<T>();
  Z* target = output->bufferAsT<Z>();
  const auto inB = images->strideAt(0), inH = images->strideAt(1), inW = images->strideAt(2), inC = images->strideAt(3);
  const auto outB = output->strideAt(0), outH = output->strideAt(1), outW = output->strideAt(2), outC = output->strideAt(3);

  const sd::LongType totalRows = batchSize * outHeight;
  const sd::LongType totalWork = totalRows * outWidth * channels;
  const bool unitChan = (inC == 1 && outC == 1);

  if (totalRows == 1 && outWidth > 1) {
    const sd::LongType inY = resizeNearestAxisIndex<Scaler>(0, st.heightScale, nearestMode, inHeight, outHeight);
    const T* srcRow = input + inY * inH;
    Z* dstRow = target;
    imgResizeRunSpinOrParallel_(outWidth, totalWork, [=](sd::LongType xStart, sd::LongType xStop) {
      const sd::LongType runHint = (inWidth > 0) ? std::max<sd::LongType>(1, outWidth / inWidth) : 1;
      auto findRunEnd = [&](sd::LongType x, sd::LongType idx) -> sd::LongType {
        sd::LongType xEnd = x + 1;
        if (xEnd >= xStop) return xStop;
        const sd::LongType probe = std::min<sd::LongType>(xStop, x + runHint);
        if (resizeNearestAxisIndex<Scaler>(probe - 1, st.widthScale, nearestMode, inWidth, outWidth) == idx) {
          xEnd = probe;
          while (xEnd < xStop &&
                 resizeNearestAxisIndex<Scaler>(xEnd, st.widthScale, nearestMode, inWidth, outWidth) == idx) {
            ++xEnd;
          }
        } else {
          sd::LongType lo = x + 1;
          sd::LongType hi = probe - 1;
          while (lo < hi) {
            const sd::LongType mid = lo + ((hi - lo) >> 1);
            if (resizeNearestAxisIndex<Scaler>(mid, st.widthScale, nearestMode, inWidth, outWidth) == idx) {
              lo = mid + 1;
            } else {
              hi = mid;
            }
          }
          xEnd = lo;
        }
        return xEnd;
      };
      if (channels == 1 && outW == 1) {
        if constexpr (std::is_same<T, Z>::value) {
          if (runHint >= 2) {
            for (sd::LongType x = xStart; x < xStop;) {
              const sd::LongType idx = resizeNearestAxisIndex<Scaler>(x, st.widthScale, nearestMode, inWidth, outWidth);
              const sd::LongType xEnd = findRunEnd(x, idx);
              std::fill_n(dstRow + x, xEnd - x, srcRow[idx * inW]);
              x = xEnd;
            }
            return;
          }
          for (sd::LongType x = xStart; x < xStop; ++x) {
            const sd::LongType inXOff =
                resizeNearestAxisIndex<Scaler>(x, st.widthScale, nearestMode, inWidth, outWidth) * inW;
            dstRow[x] = srcRow[inXOff];
          }
          return;
        }
      }
      if (unitChan) {
        for (sd::LongType x = xStart; x < xStop; ++x) {
          const sd::LongType inXOff =
              resizeNearestAxisIndex<Scaler>(x, st.widthScale, nearestMode, inWidth, outWidth) * inW;
          const T* srcPix = srcRow + inXOff;
          Z* dstPix = dstRow + x * outW;
          if constexpr (std::is_same<T, Z>::value) {
            std::memcpy(dstPix, srcPix, static_cast<size_t>(channels) * sizeof(T));
          } else {
            for (sd::LongType e = 0; e < channels; ++e) dstPix[e] = static_cast<Z>(srcPix[e]);
          }
        }
      } else if (outC == 1) {
        if constexpr (std::is_same<T, Z>::value) {
          if (runHint >= 2) {
            const size_t chanBytes = static_cast<size_t>(channels) * sizeof(Z);
            for (sd::LongType x = xStart; x < xStop;) {
              const sd::LongType idx = resizeNearestAxisIndex<Scaler>(x, st.widthScale, nearestMode, inWidth, outWidth);
              const sd::LongType xEnd = findRunEnd(x, idx);
              const T* srcPix = srcRow + idx * inW;
              Z* firstDst = dstRow + x * outW;
              for (sd::LongType e = 0; e < channels; ++e) {
                firstDst[e] = srcPix[e * inC];
              }
              for (sd::LongType xr = x + 1; xr < xEnd; ++xr) {
                std::memcpy(dstRow + xr * outW, firstDst, chanBytes);
              }
              x = xEnd;
            }
            return;
          }
        }
        for (sd::LongType x = xStart; x < xStop; ++x) {
          const sd::LongType inXOff =
              resizeNearestAxisIndex<Scaler>(x, st.widthScale, nearestMode, inWidth, outWidth) * inW;
          const T* srcPix = srcRow + inXOff;
          Z* dstPix = dstRow + x * outW;
          for (sd::LongType e = 0; e < channels; ++e) {
            dstPix[e] = static_cast<Z>(srcPix[e * inC]);
          }
        }
      } else {
        for (sd::LongType x = xStart; x < xStop; ++x) {
          const sd::LongType inXOff =
              resizeNearestAxisIndex<Scaler>(x, st.widthScale, nearestMode, inWidth, outWidth) * inW;
          const T* srcPix = srcRow + inXOff;
          Z* dstPix = dstRow + x * outW;
          for (sd::LongType e = 0; e < channels; ++e) {
            dstPix[e * outC] = static_cast<Z>(srcPix[e * inC]);
          }
        }
      }
    });
    return;
  }

  // Precompute x source offsets once for multi-row images (eliminates batch * outHeight redundant coord math).
  std::vector<sd::LongType> inXOffsets(static_cast<size_t>(outWidth));
  for (sd::LongType x = 0; x < outWidth; ++x) {
    inXOffsets[static_cast<size_t>(x)] =
        resizeNearestAxisIndex<Scaler>(x, st.widthScale, nearestMode, inWidth, outWidth) * inW;
  }
  const sd::LongType* inXOffPtr = inXOffsets.data();

  imgResizeRunSpinOrParallel_(totalRows, totalWork, [=](sd::LongType start, sd::LongType stop) {
    for (sd::LongType row = start; row < stop; ++row) {
      const sd::LongType b = row / outHeight;
      const sd::LongType y = row % outHeight;
      const sd::LongType inY = resizeNearestAxisIndex<Scaler>(y, st.heightScale, nearestMode, inHeight, outHeight);
      const T* srcRow = input + b * inB + inY * inH;
      Z* dstRow = target + b * outB + y * outH;
      if (unitChan) {
        for (sd::LongType x = 0; x < outWidth; ++x) {
          const T* srcPix = srcRow + inXOffPtr[x];
          Z* dstPix = dstRow + x * outW;
          if constexpr (std::is_same<T, Z>::value) {
            std::memcpy(dstPix, srcPix, static_cast<size_t>(channels) * sizeof(T));
          } else {
            for (sd::LongType e = 0; e < channels; ++e) dstPix[e] = static_cast<Z>(srcPix[e]);
          }
        }
      } else {
        for (sd::LongType x = 0; x < outWidth; ++x) {
          const T* srcPix = srcRow + inXOffPtr[x];
          Z* dstPix = dstRow + x * outW;
          for (sd::LongType e = 0; e < channels; ++e) {
            dstPix[e * outC] = static_cast<Z>(srcPix[e * inC]);
          }
        }
      }
    }
  });
}

template <typename T, typename Z, typename C = ResizeWorkType<Z>>
sd::Status resizeNeighborFunctor_(NDArray * images, int const width, int const height,
                                  CoordinateTransformationMode coorMode, NearestMode nearestMode, bool alignCorner,
                                  NDArray* output, double explicitHeightScale = 0.0, double explicitWidthScale = 0.0) {
  ImageResizerStateT<C> st(alignCorner, (coorMode == HALF_PIXEL_NN));
  auto status = st.validateAndCalculateOutputSize(images, width, height, explicitHeightScale, explicitWidthScale);
  if (status != sd::Status::OK) return status;

  // Handle no-op resizes efficiently when no non-unit explicit scale overrides coordinates.
  const bool explicitNonUnitScale =
      (explicitHeightScale > 0.0 && explicitHeightScale != 1.0) ||
      (explicitWidthScale > 0.0 && explicitWidthScale != 1.0);
  if (!explicitNonUnitScale && output->sizeAt(1) == images->sizeAt(1) && output->sizeAt(2) == images->sizeAt(2)) {
    output->assign(images);
    return sd::Status::OK;
  }

  switch (coorMode) {
    case ASYMMETRIC:
      resizeNeighborImpl<LegacyScaler, T, Z>(st, images, nearestMode, output);
      break;
    case HALF_PIXEL:
      resizeNeighborImpl<HalfPixelScaler, T, Z>(st, images, nearestMode, output);
      break;
    case HALF_PIXEL_NN:
      resizeNeighborImpl<HalfPixelScalerNN, T, Z>(st, images, nearestMode, output);
      break;
    case PYTORCH_HALF_PIXEL:
      resizeNeighborImpl<PyTorchHalfPixelScaler, T, Z>(st, images, nearestMode, output);
      break;
    default:
      resizeNeighborImpl<HalfPixelScaler, T, Z>(st, images, nearestMode, output);
      break;
  };
  return sd::Status::OK;
}



sd::Status resizeBilinearFunctor(sd::LaunchContext* context, NDArray * images, int const width, int const height,
                                 bool const alignCorners, bool const halfPixelCenter, NDArray* output) {

  if (!imageResizeTypesValid(images, output))
    return Logger::logStatusMsg(Status::BAD_INPUT, "resize_bilinear: invalid input/output dtype pair");
  BUILD_DOUBLE_SELECTOR(images->dataType(), output->dataType(), return resizeBilinearFunctor_,
                        (images, width, height, alignCorners, halfPixelCenter, output), SD_NUMERIC_TYPES,
                        SD_FLOAT_TYPES);
  // reached only for a type the selector rejected (its default throws where exceptions are enabled)
  return Logger::logStatusMsg(Status::VALIDATION, "helpers::resizeBilinear: unsupported data type.");
}

sd::Status resizeNeighborFunctor(sd::LaunchContext* context, NDArray * images, int const width, int const height,
                                 CoordinateTransformationMode coorMode, NearestMode nearestMode, bool alignCorner,
                                 NDArray* output, double explicitHeightScale, double explicitWidthScale) {
  if (!imageResizeTypesValid(images, output, true))
    return Logger::logStatusMsg(Status::BAD_INPUT, "resize_nearest_neighbor: invalid input/output dtype pair");
  // A copy: an integer image also resizes into integer storage (its own type by default), exactly.
  if (output->isZ()) {
    BUILD_DOUBLE_SELECTOR(images->dataType(), output->dataType(), return resizeNeighborFunctor_,
                          (images, width, height, coorMode, nearestMode, alignCorner, output,
                           explicitHeightScale, explicitWidthScale),
                          SD_INTEGER_TYPES, SD_INTEGER_TYPES);
  } else {
    BUILD_DOUBLE_SELECTOR(images->dataType(), output->dataType(), return resizeNeighborFunctor_,
                          (images, width, height, coorMode, nearestMode, alignCorner, output,
                           explicitHeightScale, explicitWidthScale),
                          SD_NUMERIC_TYPES, SD_FLOAT_TYPES);
  }
  return Logger::logStatusMsg(Status::VALIDATION, "helpers::resizeNeighbor: unsupported data type.");
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// ------------------------------------------------------------------------------------------------------------------ //
// Bicubic interpolation
// ------------------------------------------------------------------------------------------------------------------ //

template <typename T>
std::vector<T> initCoeffsTable(const T a) {
  // Allocate and initialize coefficients table using Bicubic
  // convolution algorithm.
  // https://en.wikipedia.org/wiki/Bicubic_interpolation
  KeysCubicKernelFunc<T> kernel(static_cast<T>(a));
  std::vector<T> coeffsTableStorage((kTableSize + 1) * 2);
  T* coeffsTable = coeffsTableStorage.data();
  auto func = PRAGMA_THREADS_FOR {
    for (auto i = start; i < stop; ++i) {
      T x = static_cast<T>(i) / static_cast<T>(kTableSize);
      coeffsTable[i * 2] = kernel.calc_less1pt0(x);
      x += T(1);
      coeffsTable[i * 2 + 1] = kernel.calc_less2pt0(x);
    }
  };
  samediff::Threads::parallel_for(func, 0, kTableSize + 1);
  return coeffsTableStorage;
}

// The legacy bicubic resize of resize_images (it wrote nothing at all): the coordinates of the ASYMMETRIC mode, the
// border pixels repeated and the ordinary (OpenCV) coefficient, as resize_bicubic does without half pixel centers.
// (The two flags are the resize_images arguments: align corners, and antialias, which does not apply to this resize.)
sd::Status resizeBicubicFunctor(sd::LaunchContext* context, NDArray * image, int width, int height,
                                bool alignCorners, bool antialias, NDArray* output) {
  return resizeBicubicFunctorA(context, image, width, height, alignCorners, CoordinateTransformationMode::ASYMMETRIC,
                               false, KeysCubicKernelFunc<float>::ORDINARY_COEF, output);
}
// ------------------------------------------------------------------------------------------------------------------ //

template <typename Scaler, typename C>
static void computeXWeightsAndIndices(const ImageResizerStateT<C>& resizer_state, const C* coeffs_table,
                                      std::vector<WeightsAndIndicesT<C>>* x_wais, bool exclude_outside) {
  CachedInterpolationCalculator calc;
  for (auto x = 0; x < resizer_state.outWidth; ++x) {
    WeightsAndIndicesT<C>& x_wai = (*x_wais)[x];
    ;
    getWeightsAndIndices<Scaler>(coeffs_table, resizer_state.widthScale, x, resizer_state.inWidth, &x_wai,
                                 exclude_outside, resizer_state.outWidth);
    x_wai._advance = calc.Advance(x_wai._index0, x_wai._index1, x_wai._index2, x_wai._index3);
    (*x_wais)[x]._index0 *= resizer_state.wStride;
    (*x_wais)[x]._index1 *= resizer_state.wStride;
    (*x_wais)[x]._index2 *= resizer_state.wStride;
    (*x_wais)[x]._index3 *= resizer_state.wStride;
  }
}

template <typename T, typename F, typename Scaler, typename C = ResizeWorkType<F>>
static void bicubicInterpolateWithCaching(NDArray * image, ImageResizerStateT<C> const& resizerState,
                                          const double coefficient, bool exclude_outside, NDArray* output) {
  std::vector<WeightsAndIndicesT<C>> xWais(resizerState.outWidth);
  const std::vector<C> coeffs_table_storage = initCoeffsTable<C>(coefficient);
  const C* coeffs_table = coeffs_table_storage.data();

  computeXWeightsAndIndices<Scaler>(resizerState, coeffs_table, &xWais, exclude_outside);

  const auto numChannels = resizerState.channels;
  const auto batchNum = resizerState.batchSize;
  const auto outHeight = resizerState.outHeight;
  const auto outWidth = resizerState.outWidth;
  const auto batchStride = image->strideAt(0);
  const auto hStride = image->strideAt(1);
  const auto cStride = image->strideAt(3);
  // the output is written through its own strides
  const auto outBatchStride = output->strideAt(0);
  const auto outRowStride = output->strideAt(1);
  const auto outColumnStride = output->strideAt(2);
  const auto outChannelStride = output->strideAt(3);

  const T* inputPtr = image->bufferAsT<T>();
  F* pOutputY = output->bufferAsT<F>();
  std::vector<C> cache(batchNum * 4 * numChannels);
  auto func = PRAGMA_THREADS_FOR {
    for (auto b = start; b < stop; ++b) {
      C* cachedValue = cache.data() + b * 4 * numChannels;
      auto pInput = inputPtr + b * batchStride;
      for (sd::LongType y = 0; y < outHeight; ++y) {
        auto pOutput = &pOutputY[b * outBatchStride + y * outRowStride];

        WeightsAndIndicesT<C> yWai;
        getWeightsAndIndices<Scaler>(coeffs_table, resizerState.heightScale, y, resizerState.inHeight, &yWai,
                                     exclude_outside, resizerState.outHeight);
        // Make pointers represent offsets of data in inputBPtr.
        const T* y_ptr_0 = pInput + yWai._index0 * hStride;
        const T* y_ptr_1 = pInput + yWai._index1 * hStride;
        const T* y_ptr_2 = pInput + yWai._index2 * hStride;
        const T* y_ptr_3 = pInput + yWai._index3 * hStride;

        if (numChannels == 3) {
          // Manually unroll case of 3 channels.
          C cached_value_0[4] = {0};
          C cached_value_1[4] = {0};
          C cached_value_2[4] = {0};
          for (sd::LongType x = 0; x < resizerState.outWidth; ++x) {
            const WeightsAndIndicesT<C>& xWai = xWais[x];
            // Shift values in cached_value_* to fill first '_advance' values.
            switch (xWai._advance) {
              case 3:
                cached_value_0[0] = cached_value_0[1];
                cached_value_0[1] = cached_value_0[2];
                cached_value_0[2] = cached_value_0[3];
                cached_value_1[0] = cached_value_1[1];
                cached_value_1[1] = cached_value_1[2];
                cached_value_1[2] = cached_value_1[3];
                cached_value_2[0] = cached_value_2[1];
                cached_value_2[1] = cached_value_2[2];
                cached_value_2[2] = cached_value_2[3];
                break;
              case 2:
                cached_value_0[0] = cached_value_0[2];
                cached_value_0[1] = cached_value_0[3];
                cached_value_1[0] = cached_value_1[2];
                cached_value_1[1] = cached_value_1[3];
                cached_value_2[0] = cached_value_2[2];
                cached_value_2[1] = cached_value_2[3];
                break;
              case 1: {
                cached_value_0[0] = cached_value_0[3];
                cached_value_1[0] = cached_value_1[3];
                cached_value_2[0] = cached_value_2[3];
                break;
              }
            }

            // Set the remaining '4-_advance' values by computing.
            switch (xWai._advance) {
              case 0:
                cached_value_0[0] = computeYInterpolation(0, 0, yWai, y_ptr_0, y_ptr_1, y_ptr_2, y_ptr_3, xWai);
                cached_value_1[0] = computeYInterpolation(0, cStride, yWai, y_ptr_0, y_ptr_1, y_ptr_2, y_ptr_3, xWai);
                cached_value_2[0] =
                    computeYInterpolation(0, 2 * cStride, yWai, y_ptr_0, y_ptr_1, y_ptr_2, y_ptr_3, xWai);

              case 1:
                cached_value_0[1] = computeYInterpolation(1, 0, yWai, y_ptr_0, y_ptr_1, y_ptr_2, y_ptr_3, xWai);
                cached_value_1[1] = computeYInterpolation(1, cStride, yWai, y_ptr_0, y_ptr_1, y_ptr_2, y_ptr_3, xWai);
                cached_value_2[1] =
                    computeYInterpolation(1, 2 * cStride, yWai, y_ptr_0, y_ptr_1, y_ptr_2, y_ptr_3, xWai);

              case 2:
                cached_value_0[2] = computeYInterpolation(2, 0, yWai, y_ptr_0, y_ptr_1, y_ptr_2, y_ptr_3, xWai);
                cached_value_1[2] = computeYInterpolation(2, cStride, yWai, y_ptr_0, y_ptr_1, y_ptr_2, y_ptr_3, xWai);
                cached_value_2[2] =
                    computeYInterpolation(2, 2 * cStride, yWai, y_ptr_0, y_ptr_1, y_ptr_2, y_ptr_3, xWai);

              case 3:
                cached_value_0[3] = computeYInterpolation(3, 0, yWai, y_ptr_0, y_ptr_1, y_ptr_2, y_ptr_3, xWai);
                cached_value_1[3] = computeYInterpolation(3, cStride, yWai, y_ptr_0, y_ptr_1, y_ptr_2, y_ptr_3, xWai);
                cached_value_2[3] =
                    computeYInterpolation(3, 2 * cStride, yWai, y_ptr_0, y_ptr_1, y_ptr_2, y_ptr_3, xWai);
                break;
            }
            pOutput[x * outColumnStride + 0 * outChannelStride] =
                static_cast<F>(compute(cached_value_0, xWai._weight0, xWai._weight1, xWai._weight2, xWai._weight3));
            pOutput[x * outColumnStride + 1 * outChannelStride] =
                static_cast<F>(compute(cached_value_1, xWai._weight0, xWai._weight1, xWai._weight2, xWai._weight3));
            pOutput[x * outColumnStride + 2 * outChannelStride] =
                static_cast<F>(compute(cached_value_2, xWai._weight0, xWai._weight1, xWai._weight2, xWai._weight3));
          }
        } else {
          for (sd::LongType x = 0; x < resizerState.outWidth; ++x) {
            const WeightsAndIndicesT<C>& xWai = xWais[x];
            // Shift values in cachedValue to fill first '_advance' values.
            switch (xWai._advance) {
              case 3:
                for (auto c = 0; c < numChannels; ++c) {
                  cachedValue[4 * c + 0] = cachedValue[4 * c + 1];
                  cachedValue[4 * c + 1] = cachedValue[4 * c + 2];
                  cachedValue[4 * c + 2] = cachedValue[4 * c + 3];
                }
                break;
              case 2:
                for (auto c = 0; c < numChannels; ++c) {
                  cachedValue[4 * c + 0] = cachedValue[4 * c + 2];
                  cachedValue[4 * c + 1] = cachedValue[4 * c + 3];
                }
                break;
              case 1: {
                for (auto c = 0; c < numChannels; ++c) {
                  cachedValue[4 * c + 0] = cachedValue[4 * c + 3];
                }
                break;
              }
            }

            // Set the remaining '4-_advance' values by computing.
            switch (xWai._advance) {
              case 0:
                for (auto c = 0; c < numChannels; ++c) {
                  cachedValue[4 * c + 0] =
                      computeYInterpolation(0, c * cStride, yWai, y_ptr_0, y_ptr_1, y_ptr_2, y_ptr_3, xWai);
                }
              case 1:
                for (auto c = 0; c < numChannels; ++c) {
                  cachedValue[4 * c + 1] =
                      computeYInterpolation(1, c * cStride, yWai, y_ptr_0, y_ptr_1, y_ptr_2, y_ptr_3, xWai);
                }
              case 2:
                for (auto c = 0; c < numChannels; ++c) {
                  cachedValue[4 * c + 2] =
                      computeYInterpolation(2, c * cStride, yWai, y_ptr_0, y_ptr_1, y_ptr_2, y_ptr_3, xWai);
                }
              case 3:
                for (auto c = 0; c < numChannels; ++c) {
                  cachedValue[4 * c + 3] =
                      computeYInterpolation(3, c * cStride, yWai, y_ptr_0, y_ptr_1, y_ptr_2, y_ptr_3, xWai);
                }
                break;
            }
            for (auto c = 0; c < numChannels; ++c) {
              pOutput[x * outColumnStride + c * outChannelStride] = static_cast<F>(
                  compute(&cachedValue[4 * c], xWai._weight0, xWai._weight1, xWai._weight2, xWai._weight3));
            }
          }
        }
      }
    }
  };
  samediff::Threads::parallel_tad(func, 0, batchNum);
}

// simplified bicubic resize without antialiasing, into an output of type F
//
template <typename T, typename F, typename C = ResizeWorkType<F>>
static sd::Status resizeBicubicByMode(NDArray * image, ImageResizerStateT<C> const& st,
                                      CoordinateTransformationMode coorMode, bool exclude_outside, double coefficient,
                                      NDArray* output) {
  switch (coorMode) {
    case ASYMMETRIC:
      bicubicInterpolateWithCaching<T, F, LegacyScaler>(image, st, coefficient, exclude_outside, output);
      return sd::Status::OK;
    case HALF_PIXEL:
      bicubicInterpolateWithCaching<T, F, HalfPixelScaler>(image, st, coefficient, exclude_outside, output);
      return sd::Status::OK;
    case HALF_PIXEL_NN:
      bicubicInterpolateWithCaching<T, F, HalfPixelScalerNN>(image, st, coefficient, exclude_outside, output);
      return sd::Status::OK;
    case PYTORCH_HALF_PIXEL:
      bicubicInterpolateWithCaching<T, F, PyTorchHalfPixelScaler>(image, st, coefficient, exclude_outside, output);
      return sd::Status::OK;
  }
  return Logger::logStatusMsg(Status::BAD_INPUT, "resize_bicubic: Wrong coordinate transformation mode");
}

template <typename T, typename Z, typename C = ResizeWorkType<Z>>
sd::Status resizeBicubicFunctorA_(sd::LaunchContext* context, NDArray * image, int const width, int const height,
                                  bool const alignCorners, CoordinateTransformationMode coorMode, bool exclude_outside,
                                  double coefficient, NDArray* output,
                                  double explicitHeightScale = 0.0, double explicitWidthScale = 0.0) {
  ImageResizerStateT<C> st(alignCorners, coorMode == HALF_PIXEL || coorMode == PYTORCH_HALF_PIXEL);  // align_corners, half_pixel_align
  auto res = st.validateAndCreateOutput(image, width, height, explicitHeightScale, explicitWidthScale);
  if (res == sd::Status::OK) {
    res = resizeBicubicByMode<T, Z>(image, st, coorMode, exclude_outside, coefficient, output);
  }

  return res;
}
sd::Status resizeBicubicFunctorA(sd::LaunchContext* context, NDArray * image, int const width, int const height,
                                 bool const alignCorners, CoordinateTransformationMode coorMode, bool exclude_outside,
                                 double coefficient, NDArray* output,
                                 double explicitHeightScale, double explicitWidthScale) {
  if (!imageResizeTypesValid(image, output))
    return Logger::logStatusMsg(Status::BAD_INPUT, "resize_bicubic: invalid input/output dtype pair");
  BUILD_DOUBLE_SELECTOR(image->dataType(), output->dataType(), return resizeBicubicFunctorA_,
                        (context, image, width, height, alignCorners, coorMode, exclude_outside, coefficient, output,
                         explicitHeightScale, explicitWidthScale),
                        SD_NUMERIC_TYPES, SD_FLOAT_TYPES);
  return Logger::logStatusMsg(Status::VALIDATION, "helpers::resizeBicubic: unsupported data type.");
}
// ------------------------------------------------------------------------------------------------------------------ //

template <typename T, typename Z, typename C = ResizeWorkType<Z>>
static void resizeArea(ImageResizerStateT<C> const& st, std::vector<CachedInterpolationT<C, LongType>> const& caches,
                       NDArray * input, NDArray* output) {
  T const* inputPtr = input->bufferAsT<T>();
  const C scale = 1.f / (st.heightScale * st.widthScale);
  Z* outputPtr = output->bufferAsT<Z>();
  const auto cacheStride = sd::sd_cast<C, sd::LongType>(std::ceil(st.heightScale)) + 2;
  const CachedInterpolationT<C, LongType>* cachesPtr = caches.data();
  const sd::LongType totalRows = st.batchSize * st.outHeight;
  const sd::LongType totalWork = totalRows * st.outWidth * st.channels * std::max<sd::LongType>(1, cacheStride);

  imgResizeRunSpinOrParallel_(totalRows, totalWork, [=](sd::LongType start, sd::LongType stop) {
    static thread_local std::vector<ScaleCache<T, C>> tlCache;
    if (static_cast<sd::LongType>(tlCache.size()) < cacheStride) {
      tlCache.resize(static_cast<size_t>(cacheStride));
    }
    ScaleCache<T, C>* yCachesPtr = tlCache.data();

    for (sd::LongType row = start; row < stop; ++row) {
      const sd::LongType batch = row / st.outHeight;
      const sd::LongType y = row % st.outHeight;
      const C inY = y * st.heightScale;
      const C inY1 = (y + 1) * st.heightScale;
      sd::LongType yStart, yEnd;
      resizeAreaAxisSpan(y, st.heightScale, yStart, yEnd);

      const sd::LongType yCachesSize = yEnd - yStart;
      for (sd::LongType i = yStart, k = 0; i < yEnd; ++i, ++k) {
        ScaleCache<T, C> scaleCache;
        scaleCache.yScale = resizeAreaSpanWeight(i, st.heightScale, inY, inY1);
        scaleCache.yPtr = inputPtr + (batch * st.bStride + bound(i, st.inHeight) * st.hStride);
        yCachesPtr[k] = scaleCache;
      }
      Z* outRow = outputPtr + row * st.channels * st.outWidth;

      if (st.channels == 3) {
        for (sd::LongType x = 0; x < st.outWidth; ++x) {
          computePatchSumOf3Channels<T>(scale, st, yCachesPtr, yCachesSize, cachesPtr[x], outRow);
          outRow += st.channels;
        }
      } else {
        for (sd::LongType x = 0; x < st.outWidth; ++x) {
          computePatchSum<T>(scale, st, yCachesPtr, yCachesSize, cachesPtr[x], outRow);
          outRow += st.channels;
        }
      }
    }
  });
}

// true when the elements of the array lie as in a dense C-order array (axes of size one may have any stride): its
// buffer pointer plus the linear logical index addresses them
static bool isDenseCOrder(NDArray* array) {
  sd::LongType expected = 1;
  for (int d = array->rankOf() - 1; d >= 0; d--) {
    const sd::LongType extent = array->sizeAt(d);
    if (extent != 1 && array->strideAt(d) != expected) return false;
    expected *= extent;
  }
  return true;
}

template <typename X, typename Z, typename C = ResizeWorkType<Z>>
sd::Status resizeAreaFunctor_(sd::LaunchContext* context, NDArray * image, int const width, int const height,
                              bool const alignCorners, NDArray* output) {
  ImageResizerStateT<C> st(alignCorners, false);  // Create resize info
  auto res = st.validateAndCalculateOutputSize(image, width, height);
  // resizeArea writes the output as a dense C-order array: other layouts go through a dense copy
  NDArray* staged = nullptr;
  if (Status::OK == res && output->lengthOf() > 0 && !isDenseCOrder(output)) {
    staged = NDArrayFactory::create('c', {output->sizeAt(0), output->sizeAt(1), output->sizeAt(2), output->sizeAt(3)},
                                    output->dataType(), context);
  }
  if (Status::OK == res) {
    std::vector<CachedInterpolationT<C, LongType>> xCached(st.outWidth);
    auto cachingProcedure = PRAGMA_THREADS_FOR {
      for (auto x = start; x < stop; x++) {
        xCached[x] = resizeAreaAxisCache(x, st.widthScale, st.inWidth);
      }
    };
    samediff::Threads::parallel_for(cachingProcedure, 0, xCached.size(), 1);

    if (staged != nullptr) {
      resizeArea<X, Z>(st, xCached, image, staged);
      output->assign(staged);
      delete staged;
    } else {
      resizeArea<X, Z>(st, xCached, image, output);
    }
  }
  return res;
}

sd::Status resizeAreaFunctor(sd::LaunchContext* context, NDArray * image, int const width, int const height,
                             bool const alignCorners, NDArray* output) {
  if (!imageResizeTypesValid(image, output))
    return Logger::logStatusMsg(Status::BAD_INPUT, "resize_area: invalid input/output dtype pair");
  BUILD_DOUBLE_SELECTOR(image->dataType(), output->dataType(), return resizeAreaFunctor_,
                        (context, image, width, height, alignCorners, output), SD_NUMERIC_TYPES, SD_FLOAT_TYPES);
  return Logger::logStatusMsg(Status::VALIDATION, "helpers::resizeArea: unsupported data type.");
}

template <typename C>
static sd::Status computeSpans(IKernelFunc<C>* kernel, sd::LongType const outSize, sd::LongType const inSize,
                               C const scale, C const translate, bool const antialias,
                               CoordinateTransformationMode coorMode, Spans& spans) {
  // When sampling, we need the inverse scale and translation, to map from an
  // output to an input pixel.
  C const invScale = 1.f / scale;
  C const invTranslate = -invScale * translate;
  // When downsampling the kernel should be scaled since we want to low pass
  // filter and interpolate, but when upsampling it should not be since we only
  // want to interpolate.
  C const kernelScale = antialias ? math::sd_max(invScale, 1.f) : 1.f;
  spans._spanSize =
      math::sd_min(2 * sd::sd_cast<C, int>(std::ceil(kernel->radius() * kernelScale)) + 1, static_cast<int>(inSize));
  auto starts = NDArrayFactory::create<int>('c', {outSize});
  auto weights = NDArrayFactory::create<C>('c', {outSize, spans._spanSize});
  spans._starts = starts;
  spans._weights = weights;

  auto startsVec = spans._starts->bufferAsT<int>();
  auto weightsVector = spans._weights->bufferAsT<C>();
  spans._weights->nullify();

  const C invKernelScale = 1.f / kernelScale;
  int maxSpanSize = 0;
  std::vector<C> tempWeights;

  // return value if within bounds or bounds otherwise
  auto boundsAmp = [](sd::LongType const low, sd::LongType const high, sd::LongType const value) {
    if (high < value) return high;
    if (value < low) return low;
    return value;
  };

  for (auto x = 0LL; x < outSize; ++x) {
    C sampleFloat;
    if (coorMode == PYTORCH_HALF_PIXEL && outSize <= 1) {
      sampleFloat = static_cast<C>(0.5f);
    } else if (coorMode == ASYMMETRIC) {
      C xOrig = static_cast<C>(x) * invScale;
      if (xOrig < C(0)) xOrig = C(0);
      if (xOrig > static_cast<C>(inSize - 1)) xOrig = static_cast<C>(inSize - 1);
      sampleFloat = xOrig + static_cast<C>(0.5f);
    } else {
      const C columnFloat = x + 0.5f;
      sampleFloat = columnFloat * invScale + invTranslate;
    }

    // Don't sample when the sampling location is outside the source image.
    if (sampleFloat < 0 || sampleFloat > inSize) {
      // Add an empty span.
      startsVec[x] = 0;
      continue;
    }
    sd::LongType spanStart = math::sd_ceil<C, C>(sampleFloat - kernel->radius() * kernelScale - 0.5f);
    sd::LongType spanEnd = math::sd_floor<C, C>(sampleFloat + kernel->radius() * kernelScale - 0.5f);
    spanStart = boundsAmp(0LL, inSize - 1, spanStart);
    spanEnd = boundsAmp(0LL, inSize - 1, spanEnd) + 1;
    int const spanSize = spanEnd - spanStart;
    if (spanSize > spans._spanSize) {
      return Logger::logStatusMsg(
          Status::BAD_INPUT,
          "Span is too large: ");  // + spanSize + " vs " + spans._spanSize);//, spanSize, spans._spanSize));
    }
    C totalWeightSum = 0.f;
    tempWeights.clear();
    for (int source = spanStart; source < spanEnd; ++source) {
      C kernelPos = static_cast<C>(source) + 0.5f - sampleFloat;
      C weight = (*kernel)(kernelPos * invKernelScale);
      totalWeightSum += weight;
      tempWeights.push_back(weight);
    }
    maxSpanSize = std::max(maxSpanSize, spanSize);
    if (math::sd_abs<C,C>(totalWeightSum) >= 1000.f * DataTypeUtils::min<C>()) {  //
      auto totalWeightSumInverted = 1.0f / totalWeightSum;
      auto outIndex = spans._spanSize * x;
      for (auto weight : tempWeights) {
        weightsVector[outIndex] = weight * totalWeightSumInverted;
        ++outIndex;
      }
    }
    startsVec[x] = spanStart;
  }

  return sd::Status::OK;
}

template <typename X, typename Z, typename C = ResizeWorkType<Z>>
static void gatherSpans(int const rowSpanSize, NDArray& rowStarts, NDArray& rowWeights,
                        int const colSpanSize, NDArray& columnStarts, NDArray& columnWeights,
                        NDArray * images, NDArray& intermediate, NDArray* output) {
  auto batchSize = images->sizeAt(0);
  auto inputHeight = images->sizeAt(1);
  auto inputWidth = images->sizeAt(2);
  auto channels = images->sizeAt(3);

  auto outputHeight = output->sizeAt(1);
  auto outputWidth = output->sizeAt(2);

  auto inputPixPerBatch = images->strideAt(0);
  auto intermediatePixPerBatch = inputWidth * outputHeight * channels;
  auto outputPixPerBatch = output->strideAt(0);
  C* intermediatePtr = intermediate.bufferAsT<C>();
  auto inRowStride = images->strideAt(1);
  auto wStride = images->strideAt(2);
  auto cStride = images->strideAt(3);
  const X* imagePtr = images->bufferAsT<X>();
  Z* outPtr = output->bufferAsT<Z>();
  for (int b = 0; b < batchSize;
       ++b, imagePtr += inputPixPerBatch, intermediatePtr += intermediatePixPerBatch, outPtr += outputPixPerBatch) {
    gatherRows<X, C>(rowSpanSize, rowStarts.bufferAsT<int>(), rowWeights.bufferAsT<C>(), imagePtr, inputHeight,
                     inputWidth, outputHeight, inputWidth, channels, intermediatePtr, inRowStride, wStride,
                     cStride);
    gatherColumns<Z>(colSpanSize, columnStarts.bufferAsT<int>(), columnWeights.bufferAsT<C>(), intermediatePtr,
                     outputHeight, inputWidth, outputHeight, outputWidth, channels, outPtr,
                     output->strideAt(1), output->strideAt(2), output->strideAt(3));
  }
}

template <typename X, typename Z, typename C = ResizeWorkType<Z>>
static sd::Status resizeKernel(ImageResizeMethods method, double coefficient, NDArray * input,
                               sd::LongType outWidth, sd::LongType outHeight, bool antialias,
                               CoordinateTransformationMode coorMode, double explicitHeightScale,
                               double explicitWidthScale, NDArray* output) {
  TriangleKernelFunc<C> triangle;
  KeysCubicKernelFunc<C> cubic(static_cast<C>(coefficient));
  LanczosKernelFunc<C> lanczos3(C(3)), lanczos5(C(5));
  GaussianKernelFunc<C> gaussian;
  MitchellCubicKernelFunc<C> mitchell;
  IKernelFunc<C>* transformationKernel;
  switch (method) {
    case kResizeBilinear: transformationKernel = &triangle; break;
    case kResizeBicubic: transformationKernel = &cubic; break;
    case kResizeLanczos3: transformationKernel = &lanczos3; break;
    case kResizeLanczos5: transformationKernel = &lanczos5; break;
    case kResizeGaussian: transformationKernel = &gaussian; break;
    case kResizeMitchellcubic: transformationKernel = &mitchell; break;
    default: return Logger::logStatusMsg(Status::BAD_INPUT, "resize: invalid separable filter");
  }
  sd::LongType const batchSize = input->sizeAt(0);
  sd::LongType const inputHeight = input->sizeAt(1);
  sd::LongType const inputWidth = input->sizeAt(2);
  sd::LongType const channels = input->sizeAt(3);

  C rowScale = explicitHeightScale > 0.0 ? static_cast<C>(explicitHeightScale)
                                         : static_cast<C>(outHeight) / inputHeight;
  C columnScale = explicitWidthScale > 0.0 ? static_cast<C>(explicitWidthScale)
                                           : static_cast<C>(outWidth) / inputWidth;

  // Return if the output is empty.
  if (output->lengthOf() == 0) return sd::Status::OK;

  // Fused zero-allocation 1D horizontal triangle/bilinear upsampling/resampling
  // (inputHeight == 1 && outHeight == 1 && kResizeBilinear && !antialias, e.g. Kokoro F0/audio upsampling):
  // computes the <= 3 triangle span weights on stack inside the spin-pool parallel loop,
  // eliminating computeSpans()'s multi-MB starts/weights NDArrays and single-threaded virtual loop.
  const bool halfPixel1d = (coorMode == HALF_PIXEL || (coorMode == PYTORCH_HALF_PIXEL && outWidth > 1));
  if (halfPixel1d && inputHeight == 1 && outHeight == 1 && method == kResizeBilinear && !antialias &&
      inputWidth > 0 && outWidth > 0) {
    const C invScale = C(1) / columnScale;
    const C minWeight = C(1000) * DataTypeUtils::min<C>();
    const X* imagePtr = input->template bufferAsT<X>();
    Z* outPtr = output->template bufferAsT<Z>();
    const sd::LongType inB = input->strideAt(0);
    const sd::LongType inW = input->strideAt(2);
    const sd::LongType inC = input->strideAt(3);
    const sd::LongType outB = output->strideAt(0);
    const sd::LongType outW = output->strideAt(2);
    const sd::LongType outC = output->strideAt(3);
    const sd::LongType totalWork = batchSize * outWidth * channels * 4;
    // Wave 112 CPU: Exact zero-division 1D linear upsampling fast path (columnScale >= 1, invScale <= 1):
    // every interior sample has spanLen <= 2 with w0 + w1 == 1 identically, eliminating ceil/floor/abs/div.
    if (columnScale >= C(1)) {
      if constexpr (std::is_same<X, float>::value && std::is_same<Z, float>::value) {
        if (channels == 1 && inW == 1 && outW == 1) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
          static const bool hasAvx2Fma = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
          if (hasAvx2Fma) {
            const float invScaleF = static_cast<float>(invScale);
            imgResizeRunSpinOrParallel_(outWidth, totalWork, [=](sd::LongType xStart, sd::LongType xStop) {
              for (sd::LongType b = 0; b < batchSize; ++b) {
                imgResize1dLinearUpsampleCh1Avx2Fma_(imagePtr + b * inB, outPtr + b * outB, inputWidth,
                                                     xStart, xStop, invScaleF);
              }
            });
            return sd::Status::OK;
          }
#elif defined(__aarch64__)
          const float invScaleF = static_cast<float>(invScale);
          imgResizeRunSpinOrParallel_(outWidth, totalWork, [=](sd::LongType xStart, sd::LongType xStop) {
            for (sd::LongType b = 0; b < batchSize; ++b) {
              imgResize1dLinearUpsampleCh1Neon_(imagePtr + b * inB, outPtr + b * outB, inputWidth,
                                                xStart, xStop, invScaleF);
            }
          });
          return sd::Status::OK;
#endif
        } else if (channels > 1 && channels <= 64 && outC == 1) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
          static const bool hasAvx2Fma = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
          if (hasAvx2Fma) {
            const float invScaleF = static_cast<float>(invScale);
            imgResizeRunSpinOrParallel_(outWidth, totalWork, [=](sd::LongType xStart, sd::LongType xStop) {
              for (sd::LongType b = 0; b < batchSize; ++b) {
                imgResize1dLinearUpsampleMultiChAvx2_(imagePtr + b * inB, outPtr + b * outB, inputWidth,
                                                      channels, inW, inC, outW, xStart, xStop, invScaleF);
              }
            });
            return sd::Status::OK;
          }
#elif defined(__aarch64__)
          const float invScaleF = static_cast<float>(invScale);
          imgResizeRunSpinOrParallel_(outWidth, totalWork, [=](sd::LongType xStart, sd::LongType xStop) {
            for (sd::LongType b = 0; b < batchSize; ++b) {
              imgResize1dLinearUpsampleMultiChNeon_(imagePtr + b * inB, outPtr + b * outB, inputWidth,
                                                    channels, inW, inC, outW, xStart, xStop, invScaleF);
            }
          });
          return sd::Status::OK;
#endif
        }
      }
      const C maxU = static_cast<C>(inputWidth - 1);
      imgResizeRunSpinOrParallel_(outWidth, totalWork, [=](sd::LongType xStart, sd::LongType xStop) {
        for (sd::LongType x = xStart; x < xStop; ++x) {
          const C u = (static_cast<C>(x) + C(0.5)) * invScale - C(0.5);
          sd::LongType i0 = 0;
          sd::LongType i1 = 0;
          C frac = C(0);
          if (u <= C(0)) {
            i0 = 0;
            i1 = 0;
          } else if (u >= maxU) {
            i0 = inputWidth - 1;
            i1 = inputWidth - 1;
          } else {
            i0 = static_cast<sd::LongType>(math::sd_floor<C, C>(u));
            i1 = i0 + 1;
            frac = u - static_cast<C>(i0);
          }
          const C w0 = C(1) - frac;
          if (channels == 1) {
            for (sd::LongType b = 0; b < batchSize; ++b) {
              const X* base = imagePtr + b * inB;
              outPtr[b * outB + x * outW] =
                  static_cast<Z>(w0 * static_cast<C>(base[i0 * inW]) + frac * static_cast<C>(base[i1 * inW]));
            }
          } else if (inC == 1 && outC == 1) {
            for (sd::LongType b = 0; b < batchSize; ++b) {
              const X* in0 = imagePtr + b * inB + i0 * inW;
              const X* in1 = imagePtr + b * inB + i1 * inW;
              Z* outPix = outPtr + b * outB + x * outW;
              PRAGMA_OMP_SIMD
              for (sd::LongType c = 0; c < channels; ++c) {
                outPix[c] = static_cast<Z>(w0 * static_cast<C>(in0[c]) + frac * static_cast<C>(in1[c]));
              }
            }
          } else if (outC == 1) {
            for (sd::LongType b = 0; b < batchSize; ++b) {
              const X* in0 = imagePtr + b * inB + i0 * inW;
              const X* in1 = imagePtr + b * inB + i1 * inW;
              Z* outPix = outPtr + b * outB + x * outW;
              for (sd::LongType c = 0; c < channels; ++c) {
                outPix[c] = static_cast<Z>(w0 * static_cast<C>(in0[c * inC]) + frac * static_cast<C>(in1[c * inC]));
              }
            }
          } else {
            for (sd::LongType b = 0; b < batchSize; ++b) {
              const X* in0 = imagePtr + b * inB + i0 * inW;
              const X* in1 = imagePtr + b * inB + i1 * inW;
              Z* outPix = outPtr + b * outB + x * outW;
              for (sd::LongType c = 0; c < channels; ++c) {
                outPix[c * outC] =
                    static_cast<Z>(w0 * static_cast<C>(in0[c * inC]) + frac * static_cast<C>(in1[c * inC]));
              }
            }
          }
        }
      });
      return sd::Status::OK;
    }
    imgResizeRunSpinOrParallel_(outWidth, totalWork, [=](sd::LongType xStart, sd::LongType xStop) {
      for (sd::LongType x = xStart; x < xStop; ++x) {
        const C sampleFloat = (static_cast<C>(x) + C(0.5)) * invScale;
        if (sampleFloat < C(0) || sampleFloat > static_cast<C>(inputWidth)) {
          for (sd::LongType b = 0; b < batchSize; ++b) {
            Z* outPix = outPtr + b * outB + x * outW;
            for (sd::LongType c = 0; c < channels; ++c) outPix[c * outC] = static_cast<Z>(0);
          }
          continue;
        }
        sd::LongType spanStart = static_cast<sd::LongType>(math::sd_ceil<C, C>(sampleFloat - C(1.5)));
        sd::LongType spanEnd = static_cast<sd::LongType>(math::sd_floor<C, C>(sampleFloat + C(0.5)));
        if (spanStart < 0) spanStart = 0;
        else if (spanStart > inputWidth - 1) spanStart = inputWidth - 1;
        if (spanEnd < 0) spanEnd = 0;
        else if (spanEnd > inputWidth - 1) spanEnd = inputWidth - 1;
        spanEnd += 1;
        const int spanLen = static_cast<int>(spanEnd - spanStart);
        C w[3] = {C(0), C(0), C(0)};
        C totalWeightSum = C(0);
        for (int k = 0; k < spanLen; ++k) {
          const C pos = math::sd_abs<C, C>(static_cast<C>(spanStart + k) + C(0.5) - sampleFloat);
          const C wk = pos < C(1) ? (C(1) - pos) : C(0);
          w[k] = wk;
          totalWeightSum += wk;
        }
        if (math::sd_abs<C, C>(totalWeightSum) >= minWeight) {
          const C invSum = C(1) / totalWeightSum;
          for (int k = 0; k < spanLen; ++k) w[k] *= invSum;
        } else {
          for (int k = 0; k < spanLen; ++k) w[k] = C(0);
        }
        if (channels == 1) {
          for (sd::LongType b = 0; b < batchSize; ++b) {
            const X* inBase = imagePtr + b * inB + spanStart * inW;
            C sum = C(0);
            for (int k = 0; k < spanLen; ++k) sum += w[k] * static_cast<C>(inBase[k * inW]);
            outPtr[b * outB + x * outW] = static_cast<Z>(sum);
          }
        } else {
          for (sd::LongType b = 0; b < batchSize; ++b) {
            const X* inBase = imagePtr + b * inB + spanStart * inW;
            Z* outPix = outPtr + b * outB + x * outW;
            for (sd::LongType c = 0; c < channels; ++c) {
              C sum = C(0);
              const X* pixel = inBase + c * inC;
              for (int k = 0; k < spanLen; ++k) sum += w[k] * static_cast<C>(pixel[k * inW]);
              outPix[c * outC] = static_cast<Z>(sum);
            }
          }
        }
      }
    });
    return sd::Status::OK;
  }

  Spans colSpans;

  auto res = computeSpans(transformationKernel, outWidth, inputWidth, columnScale, C(0), antialias, coorMode, colSpans);
  if (res != sd::Status::OK) return res;

  // 1D horizontal-only resize (inputHeight == 1 && outHeight == 1, e.g. Kokoro audio upsampling):
  // the vertical span has size 1 with normalized weight 1.0, so intermediate[b,0,x,c] == static_cast<C>(input[b,0,x,c]).
  // Skip intermediate allocation and gatherRows completely, and parallelize directly across batchSize * outWidth.
  if (inputHeight == 1 && outHeight == 1) {
    const int spanSize = colSpans._spanSize;
    const int* colStarts = colSpans._starts->template bufferAsT<int>();
    const C* colWeights = colSpans._weights->template bufferAsT<C>();
    const X* imagePtr = input->template bufferAsT<X>();
    Z* outPtr = output->template bufferAsT<Z>();
    const sd::LongType inB = input->strideAt(0);
    const sd::LongType inW = input->strideAt(2);
    const sd::LongType inC = input->strideAt(3);
    const sd::LongType outB = output->strideAt(0);
    const sd::LongType outW = output->strideAt(2);
    const sd::LongType outC = output->strideAt(3);
    const sd::LongType totalCols = batchSize * outWidth;
    const sd::LongType totalWork = totalCols * channels * std::max<sd::LongType>(1, spanSize);
    imgResizeRunSpinOrParallel_(totalCols, totalWork, [=](sd::LongType start, sd::LongType stop) {
      for (sd::LongType idx = start; idx < stop; ++idx) {
        const sd::LongType b = idx / outWidth;
        const sd::LongType x = idx % outWidth;
        const int xStart = colStarts[x];
        const int realSpanSize = math::sd_min(xStart + spanSize, static_cast<int>(inputWidth)) - xStart;
        const C* weightsStart = colWeights + x * spanSize;
        const C* weightsEnd = weightsStart + realSpanSize;
        const X* inBase = imagePtr + b * inB + static_cast<sd::LongType>(xStart) * inW;
        Z* outPix = outPtr + b * outB + x * outW;
        for (sd::LongType c = 0; c < channels; ++c) {
          C sum = C(0);
          const X* pixel = inBase + c * inC;
          for (const C* wPtr = weightsStart; wPtr != weightsEnd; ++wPtr, pixel += inW) {
            sum += *wPtr * static_cast<C>(*pixel);
          }
          outPix[c * outC] = static_cast<Z>(sum);
        }
      }
    });
    return sd::Status::OK;
  }

  Spans rowSpans;
  res = computeSpans(transformationKernel, outHeight, inputHeight, rowScale, C(0), antialias, coorMode, rowSpans);

  if (res != sd::Status::OK) return res;
  NDArray *intermediate = NDArrayFactory::create<C>('c', {batchSize, outHeight, inputWidth, channels});

  // const functor::Spans& const_row_spans = row_spans;
  // typename TTypes<int32, 1>::ConstTensor row_starts(
  // const_row_spans.starts.tensor<int32, 1>());
  auto rowStarts = *rowSpans._starts;       // shape {outWidth}
  auto rowWeights = *rowSpans._weights;     // shape {outWidth, numSpans}
  auto columnStarts = *colSpans._starts;    // shape {outHeights}
  auto columnWeights = *colSpans._weights;  // shape {outHeights, numSpans}

  gatherSpans<X, Z>(rowSpans._spanSize, rowStarts, rowWeights, colSpans._spanSize, columnStarts, columnWeights, input,
                    *intermediate, output);
  delete intermediate;
  return res;
}
static sd::Status resizeBilinear(sd::LaunchContext* context, NDArray * image, int const width, int const height,
                                 bool const antialias, CoordinateTransformationMode coorMode,
                                 double explicitHeightScale, double explicitWidthScale, NDArray* output) {

  auto imageDType = image->dataType();
  auto outputDtype = output->dataType();
  BUILD_DOUBLE_SELECTOR(image->dataType(), output->dataType(), return resizeKernel,
                        (kResizeBilinear, 0.0, image, (sd::LongType)width, (sd::LongType)height, antialias, coorMode,
                         explicitHeightScale, explicitWidthScale, output),
                        SD_NUMERIC_TYPES, SD_FLOAT_TYPES);
  return Logger::logStatusMsg(Status::VALIDATION, "helpers::resizeBilinear: Unknown error occured.");
}

static sd::Status resizeBicubicA(sd::LaunchContext* context, NDArray * image, int const width, int const height,
                                 CoordinateTransformationMode coorMode, bool exclude_outside, double coefficient,
                                 double explicitHeightScale, double explicitWidthScale, NDArray* output) {
  constexpr bool alignCorners = false;
  return resizeBicubicFunctorA(context, image, width, height, alignCorners, coorMode, exclude_outside, coefficient,
                               output, explicitHeightScale, explicitWidthScale);
}

static sd::Status resizeBicubicAntialias(sd::LaunchContext* context, NDArray * image, int const width,
                                         int const height, bool const antialias, double coefficient,
                                         CoordinateTransformationMode coorMode, double explicitHeightScale,
                                         double explicitWidthScale, NDArray* output) {
  // coorMode is HALF_PIXEL/PYTORCH_HALF_PIXEL and exclude_outside is True

  auto imageDType = image->dataType();
  auto outputDtype = output->dataType();
  BUILD_DOUBLE_SELECTOR(image->dataType(), output->dataType(), return resizeKernel,
                        (kResizeBicubic, coefficient, image, (sd::LongType)width, (sd::LongType)height, antialias,
                         coorMode, explicitHeightScale, explicitWidthScale, output),
                        SD_NUMERIC_TYPES, SD_FLOAT_TYPES);
  return Logger::logStatusMsg(Status::VALIDATION, "helpers::resizeBicubicAntialias: unsupported data type.");
}

static sd::Status resizeArea(sd::LaunchContext* context, NDArray * image, int const width, int const height,
                             bool const antialias, NDArray* output) {
  return resizeAreaFunctor(context, image, width, height, false, output);
}
static sd::Status resizeLanczos3(sd::LaunchContext* context, NDArray * image, int const width, int const height,
                                 bool const antialias, CoordinateTransformationMode coorMode,
                                 double explicitHeightScale, double explicitWidthScale, NDArray* output) {

  auto imageDType = image->dataType();
  auto outputDtype = output->dataType();
  BUILD_DOUBLE_SELECTOR(image->dataType(), output->dataType(), return resizeKernel,
                        (kResizeLanczos3, 0.0, image, (sd::LongType)width, (sd::LongType)height, antialias, coorMode,
                         explicitHeightScale, explicitWidthScale, output),
                        SD_NUMERIC_TYPES, SD_FLOAT_TYPES);
  return Logger::logStatusMsg(Status::VALIDATION, "helpers::resizeLanczos3: Unknown error occured.");
}

static sd::Status resizeLanczos5(sd::LaunchContext* context, NDArray * image, int const width, int const height,
                                 bool const antialias, CoordinateTransformationMode coorMode,
                                 double explicitHeightScale, double explicitWidthScale, NDArray* output) {

  auto imageDType = image->dataType();
  auto outputDtype = output->dataType();
  BUILD_DOUBLE_SELECTOR(image->dataType(), output->dataType(), return resizeKernel,
                        (kResizeLanczos5, 0.0, image, (sd::LongType)width, (sd::LongType)height, antialias, coorMode,
                         explicitHeightScale, explicitWidthScale, output),
                        SD_NUMERIC_TYPES, SD_FLOAT_TYPES);
  return Logger::logStatusMsg(Status::VALIDATION, "helpers::resizeLanczos5: Unknown error occured.");
}

static sd::Status resizeGaussian(sd::LaunchContext* context, NDArray * image, int const width, int const height,
                                 bool const antialias, CoordinateTransformationMode coorMode,
                                 double explicitHeightScale, double explicitWidthScale, NDArray* output) {

  auto imageDType = image->dataType();
  auto outputDtype = output->dataType();
  BUILD_DOUBLE_SELECTOR(image->dataType(), output->dataType(), return resizeKernel,
                        (kResizeGaussian, 0.0, image, (sd::LongType)width, (sd::LongType)height, antialias, coorMode,
                         explicitHeightScale, explicitWidthScale, output),
                        SD_NUMERIC_TYPES, SD_FLOAT_TYPES);
  return Logger::logStatusMsg(Status::VALIDATION, "helpers::resizeGaussian: Unknown error occured.");
}

static sd::Status resizeMitchellcubic(sd::LaunchContext* context, NDArray * image, int const width,
                                      int const height, bool const antialias, CoordinateTransformationMode coorMode,
                                      double explicitHeightScale, double explicitWidthScale, NDArray* output) {

  auto imageDType = image->dataType();
  auto outputDtype = output->dataType();
  BUILD_DOUBLE_SELECTOR(image->dataType(), output->dataType(), return resizeKernel,
                        (kResizeMitchellcubic, 0.0, image, (sd::LongType)width, (sd::LongType)height, antialias,
                         coorMode, explicitHeightScale, explicitWidthScale, output),
                        SD_NUMERIC_TYPES, SD_FLOAT_TYPES);
  return Logger::logStatusMsg(Status::VALIDATION, "helpers::ResizeMitchellcubic: Unknown error occured.");
}
// ------------------------------------------------------------------------------------------------------------------ //
sd::Status resizeImagesFunctor(sd::LaunchContext* context, NDArray * image, int const width, int const height,
                               ImageResizeMethods method, bool alignCorners, NDArray* output) {
  switch (method) {
    case kResizeBilinear:
      return resizeBilinearFunctor(context, image, width, height, alignCorners, false, output);
    case kResizeNearest:
      return resizeNeighborFunctor(context, image, width, height, CoordinateTransformationMode::ASYMMETRIC,
                                   alignCorners ? NearestMode::ROUND_PREFER_CEIL : NearestMode::FLOOR, alignCorners,
                                   output);
    case kResizeBicubic:
      return resizeBicubicFunctor(context, image, width, height, alignCorners, false, output);
    case kResizeArea:
      return resizeAreaFunctor(context, image, width, height, alignCorners, output);
    case kResizeGaussian:
      break;
    case kResizeLanczos3:
      break;
    case kResizeLanczos5:
      break;
    case kResizeMitchellcubic:
      break;
  }
  sd_printf("helper::resizeImagesFunctor: Wrong resize method %i\n", (int)method);
  return Logger::logStatusMsg(Status::BAD_INPUT, "helper::resizeImagesFunctor: Wrong resize method");
}
// ------------------------------------------------------------------------------------------------------------------ //
sd::Status resizeFunctor(sd::LaunchContext* context, NDArray * image, int const width, int const height,
                         ImageResizeMethods method, CoordinateTransformationMode coorMode, bool exclude_outside,
                         NearestMode nearestMode, double coefficient, bool antialias, NDArray* output,
                         double explicitHeightScale, double explicitWidthScale) {
  if (!imageResizeTypesValid(image, output, method == kResizeNearest))
    return Logger::logStatusMsg(Status::BAD_INPUT, "image_resize: invalid input/output dtype pair");
  switch (method) {
    case kResizeNearest:
      return resizeNeighborFunctor(context, image, width, height, coorMode, nearestMode, false, output,
                                   explicitHeightScale, explicitWidthScale);
    case kResizeArea:
      return resizeArea(context, image, width, height, antialias, output);
    case kResizeBilinear:
      return resizeBilinear(context, image, width, height, antialias, coorMode, explicitHeightScale,
                            explicitWidthScale, output);
    case kResizeBicubic: {
      // if antialias then coorMode is HALF_PIXEL/PYTORCH_HALF_PIXEL and exclude_outside is true
      if (antialias) {
        return resizeBicubicAntialias(context, image, width, height, antialias, coefficient, coorMode,
                                      explicitHeightScale, explicitWidthScale, output);
      } else {
        // use modified v1
        return resizeBicubicA(context, image, width, height, coorMode, exclude_outside, coefficient,
                              explicitHeightScale, explicitWidthScale, output);
      }
    }
    case kResizeLanczos3:
      return resizeLanczos3(context, image, width, height, antialias, coorMode, explicitHeightScale,
                            explicitWidthScale, output);
    case kResizeLanczos5:
      return resizeLanczos5(context, image, width, height, antialias, coorMode, explicitHeightScale,
                            explicitWidthScale, output);
    case kResizeGaussian:
      return resizeGaussian(context, image, width, height, antialias, coorMode, explicitHeightScale,
                            explicitWidthScale, output);
    case kResizeMitchellcubic:
      return resizeMitchellcubic(context, image, width, height, antialias, coorMode, explicitHeightScale,
                                 explicitWidthScale, output);
  }
  sd_printf("helper::resizeFunctor: Wrong resize method %i\n", (int)method);
  return Logger::logStatusMsg(Status::BAD_INPUT, "helper::resizeFunctor: Wrong resize method");
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif