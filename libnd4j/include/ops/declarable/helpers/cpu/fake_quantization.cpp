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
//  @author sgazeos@gmail.com
//
#include <algorithm>
#include <array/NDArrayFactory.h>
#include <execution/Threads.h>
#include <ops/declarable/helpers/fake_quantization.h>
#include <system/Environment.h>
#include <vector>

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
void runFakeQuantRange_(sd::LongType n, sd::LongType inlineThresh, sd::LongType minChunk, Fn&& fn) {
  if (n <= 0) return;
  if (n <= inlineThresh) {
    fn(0, n);
    return;
  }
  const int maxT = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physCap = std::min(16, maxT);
  const sd::LongType byChunk = std::max<sd::LongType>(1, (n + minChunk - 1) / minChunk);
  const int workers = static_cast<int>(std::min<sd::LongType>(physCap, byChunk));
  if (workers <= 1) {
    fn(0, n);
    return;
  }
  struct Ctx {
    sd::LongType n;
    int workers;
    Fn* fn;
  };
  Ctx ctx{n, workers, &fn};
  auto task = [](int tid, void* raw) {
    const auto* c = static_cast<const Ctx*>(raw);
    const sd::LongType s = (static_cast<sd::LongType>(tid) * c->n) / c->workers;
    const sd::LongType e = (static_cast<sd::LongType>(tid + 1) * c->n) / c->workers;
    if (s < e) (*c->fn)(s, e);
  };
  const bool ran = (workers <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                       ? sd::detail::tryRunCpuDecodeSpinTasks(workers, task, &ctx)
                       : (workers <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                          sd::detail::tryRunCpuWideSpinTasks(workers, task, &ctx));
  if (!ran) {
    auto fallback = PRAGMA_THREADS_FOR {
      for (sd::LongType tid = start; tid < stop; ++tid) {
        task(static_cast<int>(tid), &ctx);
      }
    };
    samediff::Threads::parallel_tad(fallback, 0, workers);
  }
}
}  // namespace

//
// nudge - nudged min max over scale
// scale = (Max - Min) / (quantMax - quantMin)
// quantMin = 0 or 1, quantMax = 2^b - 1 == (1 << b) - 1
//
template <typename T>
static void nudge(T min, T max, int quantMin, int quantMax, T* scale, T* nudgedMin, T* nudgedMax) {
  // floating point instead integers
  T quantMaxF = static_cast<T>(quantMax);
  T quantMinF = static_cast<T>(quantMin);
  // compute scale
  *scale = (max - min) / (quantMaxF - quantMinF);
  // compute left bound point
  auto zeroPointFromMin = quantMinF - min / *scale;
  // bound zero point to conform with range [0 or 1, 2^b - 1]
  uint16_t const nudged_zero_point = [zeroPointFromMin, quantMin, quantMax, quantMaxF, quantMinF] {
    if (zeroPointFromMin < quantMinF) {
      return static_cast<uint16_t>(quantMin);
    }
    if (zeroPointFromMin > quantMaxF) {
      return static_cast<uint16_t>(quantMax);
    }
    return (uint16_t)sd::math::sd_round<T, int>(zeroPointFromMin);
  }();
  // compute nudged min and max with computed nudged zero point
  *nudgedMin = (quantMinF - nudged_zero_point) * (*scale);
  *nudgedMax = (quantMaxF - nudged_zero_point) * (*scale);
}

template <typename T>
void fakeQuantWithMinMaxVarsPerChannel_(NDArray* input, NDArray* min, NDArray* max, int numBits, bool narrowed,
                                        NDArray* output) {
  const int lowIntBound = narrowed ? 1 : 0;      // 0 or 1
  const int upperIntBound = (1 << numBits) - 1;  // 2^b - 1
  const sd::LongType len = input->lengthOf();
  const sd::LongType channels = input->sizeAt(-1);  // last dimension
  if (len <= 0 || channels <= 0) return;

  std::vector<T> scales(static_cast<size_t>(channels));
  std::vector<T> nudgedMins(static_cast<size_t>(channels));
  std::vector<T> nudgedMaxs(static_cast<size_t>(channels));
  for (sd::LongType c = 0; c < channels; ++c) {
    nudge<T>(min->t<T>(c), max->t<T>(c), lowIntBound, upperIntBound, &scales[c], &nudgedMins[c], &nudgedMaxs[c]);
  }

  if (input->dataType() == output->dataType() && len == output->lengthOf() &&
      shape::isDenseRowMajor(input->shapeInfo()) && shape::isDenseRowMajor(output->shapeInfo())) {
    const T* inBuf = input->bufferAsT<T>();
    T* outBuf = output->bufferAsT<T>();
    const sd::LongType rows = len / channels;
    const T* scPtr = scales.data();
    const T* minPtr = nudgedMins.data();
    const T* maxPtr = nudgedMaxs.data();
    if (rows == 1) {
      runFakeQuantRange_(channels, 4096, 8192, [&](sd::LongType c0, sd::LongType c1) {
        for (sd::LongType c = c0; c < c1; ++c) {
          T val = inBuf[c];
          const T nMin = minPtr[c];
          const T nMax = maxPtr[c];
          if (val <= nMin)
            val = nMin;
          else if (val >= nMax)
            val = nMax;
          const T sc = scPtr[c];
          outBuf[c] = math::sd_floor<T, T>((val - nMin) / sc + T(0.5)) * sc + nMin;
        }
      });
    } else {
      const sd::LongType inlineRows = (len <= 4096) ? rows : 0;
      const sd::LongType minRowChunk = std::max<sd::LongType>(1, 8192 / channels);
      runFakeQuantRange_(rows, inlineRows, minRowChunk, [&](sd::LongType r0, sd::LongType r1) {
        for (sd::LongType r = r0; r < r1; ++r) {
          const T* inRow = inBuf + r * channels;
          T* outRow = outBuf + r * channels;
          for (sd::LongType c = 0; c < channels; ++c) {
            T val = inRow[c];
            const T nMin = minPtr[c];
            const T nMax = maxPtr[c];
            if (val <= nMin)
              val = nMin;
            else if (val >= nMax)
              val = nMax;
            const T sc = scPtr[c];
            outRow[c] = math::sd_floor<T, T>((val - nMin) / sc + T(0.5)) * sc + nMin;
          }
        }
      });
    }
    return;
  }

  const sd::LongType inlineCh = (len <= 4096) ? channels : 0;
  runFakeQuantRange_(channels, inlineCh, 1, [&](sd::LongType c0, sd::LongType c1) {
    for (sd::LongType i = c0; i < c1; ++i) {
      const T scale = scales[static_cast<size_t>(i)];
      const T nudged_min = nudgedMins[static_cast<size_t>(i)];
      const T nudged_max = nudgedMaxs[static_cast<size_t>(i)];
      for (sd::LongType e = 0; e < len; e += channels) {
        T val = input->t<T>(e + i);
        if (val <= nudged_min)
          val = nudged_min;
        else if (val >= nudged_max)
          val = nudged_max;
        output->r<T>(e + i) = math::sd_floor<T, T>((val - nudged_min) / scale + T(0.5)) * scale + nudged_min;
      }
    }
  });
}
//
// const auto clamped = inputs.cwiseMin(nudged_max).cwiseMax(nudged_min);
//    const auto clamped_shifted = clamped - nudged_min;
//    outputs.device(d) = (clamped_shifted / nudged_scale_repl + 0.5f).floor() *
//                            nudged_scale_repl +
//                        nudged_min;
//
template <typename T>
void fakeQuantWithMinMaxVars_(NDArray* input, NDArray* min, NDArray* max, int numBits, bool narrowed, NDArray* output) {
  int lowIntBound = narrowed ? 1 : 0;
  int upperIntBound = (1 << numBits) - 1;

  T nudgedMin, nudgedMax, scale;
  // nudge with given min and max and compute scale and nudged min and max
  nudge<T>(min->t<T>(0), max->t<T>(0), lowIntBound, upperIntBound, &scale, &nudgedMin, &nudgedMax);

  const sd::LongType len = input->lengthOf();
  if (len <= 0) return;

  if (input->dataType() == output->dataType() && len == output->lengthOf() &&
      shape::isDenseRowMajor(input->shapeInfo()) && shape::isDenseRowMajor(output->shapeInfo())) {
    const T* inBuf = input->bufferAsT<T>();
    T* outBuf = output->bufferAsT<T>();
    runFakeQuantRange_(len, 4096, 8192, [&](sd::LongType s, sd::LongType e) {
      for (sd::LongType i = s; i < e; ++i) {
        T val = inBuf[i];
        if (val < nudgedMin) {
          val = nudgedMin;
        } else if (val > nudgedMax) {
          val = nudgedMax;
        }
        val -= nudgedMin;
        outBuf[i] = sd::math::sd_floor<T, T>(val / scale + T(0.5f)) * scale + nudgedMin;
      }
    });
    return;
  }

  // quantization as one
  auto fakeQuantizationWithMinMax = LAMBDA_T(x, nudgedMin, nudgedMax, scale) {
    T val = x;  // boundign value between nudged min and max
    if (val < nudgedMin) {
      val = nudgedMin;
    } else if (val > nudgedMax)
      val = nudgedMax;
    // converse value with scale and shifted with nudged min
    val -= nudgedMin;
    return (sd::math::sd_floor<T, T>(val / scale + T(0.5f)) * scale + nudgedMin);
  });

  input->applyLambda<T>(fakeQuantizationWithMinMax, output);
}

void fakeQuantWithMinMaxVars(NDArray* input, NDArray* min, NDArray* max, int numBits, bool narrowed, NDArray* output) {
  BUILD_SINGLE_SELECTOR(input->dataType(), fakeQuantWithMinMaxVars_, (input, min, max, numBits, narrowed, output),
                        SD_FLOAT_TYPES);
}
void fakeQuantWithMinMaxVarsPerChannel(LaunchContext* context, NDArray* input, NDArray* min, NDArray* max, int numBits,
                                       bool narrowed, NDArray* output) {
  BUILD_SINGLE_SELECTOR(input->dataType(), fakeQuantWithMinMaxVarsPerChannel_,
                        (input, min, max, numBits, narrowed, output), SD_FLOAT_TYPES);
}

BUILD_SINGLE_TEMPLATE( void fakeQuantWithMinMaxVars_,
                      (NDArray * input, NDArray* min, NDArray* max, int numBits, bool narrowed, NDArray* output),
                      SD_FLOAT_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
