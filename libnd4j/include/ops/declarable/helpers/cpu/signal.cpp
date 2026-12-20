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
// @author Adam Gibson
//

#include <algorithm>
#include <cmath>
#include <execution/Threads.h>
#include <ops/declarable/helpers/signal.h>
#include <system/Environment.h>
#include <type_traits>
#include <vector>
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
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
void runSignalRange_(sd::LongType n, sd::LongType itemWork, Fn&& fn) {
  if (n <= 0) return;
  if (n == 1 || n * itemWork <= 4096) {
    fn(0, n);
    return;
  }
  const int maxT = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physCap = std::min(16, maxT);
  const sd::LongType minChunk = std::max<sd::LongType>(1, 4096 / std::max<sd::LongType>(1, itemWork));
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

template <typename T>
static void dft_(LaunchContext* context, NDArray* input, int axis,
                  bool inverse, bool onesided, NDArray* output) {
    const auto inputShape = input->shapeOf();
    const auto inputRank = input->rankOf();

    // Normalize axis
    if (axis < 0) axis += inputRank;

    const auto N = input->sizeAt(axis);
    const auto M = onesided ? N / 2 + 1 : N;

    auto inputPtr = input->bufferAsT<T>();
    auto outputPtr = output->bufferAsT<T>();

    // Calculate strides for the complex dimension
    sd::LongType outerSize = 1;
    sd::LongType innerSize = 1;
    for (int i = 0; i < axis; i++) outerSize *= inputShape[i];
    for (int i = axis + 1; i < inputRank - 1; i++) innerSize *= inputShape[i];  // -1 for complex dim

    const T sign = inverse ? static_cast<T>(1.0) : static_cast<T>(-1.0);
    const T scale = inverse ? static_cast<T>(1.0 / N) : static_cast<T>(1.0);

    const sd::LongType totalTasks = outerSize * M;
    const bool useTwiddle = (outerSize * innerSize > 1) && (M * N <= 262144);
    std::vector<T> cosTab;
    std::vector<T> sinTab;
    if (useTwiddle) {
        cosTab.resize(static_cast<size_t>(M * N));
        sinTab.resize(static_cast<size_t>(M * N));
        runSignalRange_(M, N * 8, [&](sd::LongType k0, sd::LongType k1) {
            for (sd::LongType k = k0; k < k1; ++k) {
                T* cRow = cosTab.data() + k * N;
                T* sRow = sinTab.data() + k * N;
                for (sd::LongType n = 0; n < N; ++n) {
                    const T angle = sign * static_cast<T>(2.0 * M_PI * k * n / N);
                    cRow[n] = std::cos(angle);
                    sRow[n] = std::sin(angle);
                }
            }
        });
    }

    const T* cosData = useTwiddle ? cosTab.data() : nullptr;
    const T* sinData = useTwiddle ? sinTab.data() : nullptr;
    runSignalRange_(totalTasks, innerSize * N * (useTwiddle ? 2 : 16), [&](sd::LongType t0, sd::LongType t1) {
        for (sd::LongType t = t0; t < t1; ++t) {
            const sd::LongType outer = t / M;
            const sd::LongType k = t % M;
            const sd::LongType inOuterBase = outer * N * innerSize * 2;
            const sd::LongType outBase = (outer * M + k) * innerSize * 2;
            if (useTwiddle) {
                const T* cRow = cosData + k * N;
                const T* sRow = sinData + k * N;
                for (sd::LongType inner = 0; inner < innerSize; ++inner) {
                    T sumReal = 0;
                    T sumImag = 0;
                    const T* inCol = inputPtr + inOuterBase + inner * 2;
                    const sd::LongType step = innerSize * 2;
                    for (sd::LongType n = 0; n < N; ++n) {
                        const T inReal = inCol[n * step];
                        const T inImag = inCol[n * step + 1];
                        const T cosVal = cRow[n];
                        const T sinVal = sRow[n];
                        sumReal += inReal * cosVal - inImag * sinVal;
                        sumImag += inReal * sinVal + inImag * cosVal;
                    }
                    outputPtr[outBase + inner * 2] = sumReal * scale;
                    outputPtr[outBase + inner * 2 + 1] = sumImag * scale;
                }
            } else {
                for (sd::LongType inner = 0; inner < innerSize; ++inner) {
                    T sumReal = 0;
                    T sumImag = 0;
                    const T* inCol = inputPtr + inOuterBase + inner * 2;
                    const sd::LongType step = innerSize * 2;
                    for (sd::LongType n = 0; n < N; ++n) {
                        const T inReal = inCol[n * step];
                        const T inImag = inCol[n * step + 1];
                        const T angle = sign * static_cast<T>(2.0 * M_PI * k * n / N);
                        const T cosVal = std::cos(angle);
                        const T sinVal = std::sin(angle);
                        sumReal += inReal * cosVal - inImag * sinVal;
                        sumImag += inReal * sinVal + inImag * cosVal;
                    }
                    outputPtr[outBase + inner * 2] = sumReal * scale;
                    outputPtr[outBase + inner * 2 + 1] = sumImag * scale;
                }
            }
        }
    });
}

void dft(LaunchContext* context, NDArray* input, int axis,
         bool inverse, bool onesided, NDArray* output) {
    BUILD_SINGLE_SELECTOR(input->dataType(), dft_, (context, input, axis, inverse, onesided, output),
                          SD_FLOAT_TYPES);
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
static bool sigHasAvx2_() {
  static const bool supported = __builtin_cpu_supports("avx2");
  return supported;
}

static __attribute__((target("avx2"))) void stftRangeAvx2F32_(
    const float* signalPtr, const float* windowPtr, const float* cosData, const float* sinData,
    float* outputPtr, sd::LongType signalLength, sd::LongType numFrames, int frameStep,
    int frameLength, sd::LongType numBins, sd::LongType t0, sd::LongType t1) {
  std::vector<float> fb(static_cast<size_t>(frameLength) * 8);
  float* fbPtr = fb.data();
  const float* sigRows[8];
  float* outPtrs[8];
  alignas(32) float rOut[8];
  alignas(32) float iOut[8];

  sd::LongType t = t0;
  for (; t + 8 <= t1; t += 8) {
    for (int lane = 0; lane < 8; ++lane) {
      const sd::LongType tl = t + lane;
      const sd::LongType b = tl / numFrames;
      const sd::LongType f = tl % numFrames;
      sigRows[lane] = signalPtr + b * signalLength + f * frameStep;
      outPtrs[lane] = outputPtr + (b * numFrames + f) * numBins * 2;
    }
    if (windowPtr != nullptr) {
      for (int n = 0; n < frameLength; ++n) {
        const float w = windowPtr[n];
        float* dst = fbPtr + static_cast<size_t>(n) * 8;
        for (int lane = 0; lane < 8; ++lane) {
          dst[lane] = sigRows[lane][n] * w;
        }
      }
    } else {
      for (int n = 0; n < frameLength; ++n) {
        float* dst = fbPtr + static_cast<size_t>(n) * 8;
        for (int lane = 0; lane < 8; ++lane) {
          dst[lane] = sigRows[lane][n];
        }
      }
    }
    for (sd::LongType k = 0; k < numBins; ++k) {
      const float* cRow = cosData + k * frameLength;
      const float* sRow = sinData + k * frameLength;
      __m256 vReal = _mm256_setzero_ps();
      __m256 vImag = _mm256_setzero_ps();
      for (int n = 0; n < frameLength; ++n) {
        const __m256 vFn = _mm256_loadu_ps(fbPtr + static_cast<size_t>(n) * 8);
        vReal = _mm256_add_ps(vReal, _mm256_mul_ps(vFn, _mm256_set1_ps(cRow[n])));
        vImag = _mm256_add_ps(vImag, _mm256_mul_ps(vFn, _mm256_set1_ps(sRow[n])));
      }
      _mm256_store_ps(rOut, vReal);
      _mm256_store_ps(iOut, vImag);
      for (int lane = 0; lane < 8; ++lane) {
        outPtrs[lane][k * 2] = rOut[lane];
        outPtrs[lane][k * 2 + 1] = iOut[lane];
      }
    }
  }
  for (; t < t1; ++t) {
    const sd::LongType b = t / numFrames;
    const sd::LongType f = t % numFrames;
    const float* sigRow = signalPtr + b * signalLength + f * frameStep;
    for (int i = 0; i < frameLength; ++i) {
      fbPtr[i] = windowPtr != nullptr ? (sigRow[i] * windowPtr[i]) : sigRow[i];
    }
    float* outFrame = outputPtr + (b * numFrames + f) * numBins * 2;
    for (sd::LongType k = 0; k < numBins; ++k) {
      const float* cRow = cosData + k * frameLength;
      const float* sRow = sinData + k * frameLength;
      float sumReal = 0.0f;
      float sumImag = 0.0f;
      for (int n = 0; n < frameLength; ++n) {
        const float fn = fbPtr[n];
        sumReal += fn * cRow[n];
        sumImag += fn * sRow[n];
      }
      outFrame[k * 2] = sumReal;
      outFrame[k * 2 + 1] = sumImag;
    }
  }
}
#elif defined(__aarch64__)
static void stftRangeNeonF32_(
    const float* signalPtr, const float* windowPtr, const float* cosData, const float* sinData,
    float* outputPtr, sd::LongType signalLength, sd::LongType numFrames, int frameStep,
    int frameLength, sd::LongType numBins, sd::LongType t0, sd::LongType t1) {
  std::vector<float> fb(static_cast<size_t>(frameLength) * 4);
  float* fbPtr = fb.data();
  const float* sigRows[4];
  float* outPtrs[4];
  alignas(16) float rOut[4];
  alignas(16) float iOut[4];

  sd::LongType t = t0;
  for (; t + 4 <= t1; t += 4) {
    for (int lane = 0; lane < 4; ++lane) {
      const sd::LongType tl = t + lane;
      const sd::LongType b = tl / numFrames;
      const sd::LongType f = tl % numFrames;
      sigRows[lane] = signalPtr + b * signalLength + f * frameStep;
      outPtrs[lane] = outputPtr + (b * numFrames + f) * numBins * 2;
    }
    if (windowPtr != nullptr) {
      for (int n = 0; n < frameLength; ++n) {
        const float w = windowPtr[n];
        float* dst = fbPtr + static_cast<size_t>(n) * 4;
        for (int lane = 0; lane < 4; ++lane) {
          dst[lane] = sigRows[lane][n] * w;
        }
      }
    } else {
      for (int n = 0; n < frameLength; ++n) {
        float* dst = fbPtr + static_cast<size_t>(n) * 4;
        for (int lane = 0; lane < 4; ++lane) {
          dst[lane] = sigRows[lane][n];
        }
      }
    }
    for (sd::LongType k = 0; k < numBins; ++k) {
      const float* cRow = cosData + k * frameLength;
      const float* sRow = sinData + k * frameLength;
      float32x4_t vReal = vdupq_n_f32(0.0f);
      float32x4_t vImag = vdupq_n_f32(0.0f);
      for (int n = 0; n < frameLength; ++n) {
        const float32x4_t vFn = vld1q_f32(fbPtr + static_cast<size_t>(n) * 4);
        vReal = vaddq_f32(vReal, vmulq_f32(vFn, vdupq_n_f32(cRow[n])));
        vImag = vaddq_f32(vImag, vmulq_f32(vFn, vdupq_n_f32(sRow[n])));
      }
      vst1q_f32(rOut, vReal);
      vst1q_f32(iOut, vImag);
      for (int lane = 0; lane < 4; ++lane) {
        outPtrs[lane][k * 2] = rOut[lane];
        outPtrs[lane][k * 2 + 1] = iOut[lane];
      }
    }
  }
  for (; t < t1; ++t) {
    const sd::LongType b = t / numFrames;
    const sd::LongType f = t % numFrames;
    const float* sigRow = signalPtr + b * signalLength + f * frameStep;
    for (int i = 0; i < frameLength; ++i) {
      fbPtr[i] = windowPtr != nullptr ? (sigRow[i] * windowPtr[i]) : sigRow[i];
    }
    float* outFrame = outputPtr + (b * numFrames + f) * numBins * 2;
    for (sd::LongType k = 0; k < numBins; ++k) {
      const float* cRow = cosData + k * frameLength;
      const float* sRow = sinData + k * frameLength;
      float sumReal = 0.0f;
      float sumImag = 0.0f;
      for (int n = 0; n < frameLength; ++n) {
        const float fn = fbPtr[n];
        sumReal += fn * cRow[n];
        sumImag += fn * sRow[n];
      }
      outFrame[k * 2] = sumReal;
      outFrame[k * 2 + 1] = sumImag;
    }
  }
}
#endif

template <typename T>
static void stft_(LaunchContext* context, NDArray* signal, int frameStep,
                   NDArray* window, int frameLength, bool onesided, NDArray* output) {
    // [signalLength], [batch, signalLength] or [batch, signalLength, 1]: a trailing axis of 1 leaves the flat layout alone
    const auto batchSize = signal->rankOf() == 1 ? static_cast<sd::LongType>(1) : signal->sizeAt(0);
    const auto signalLength = signal->rankOf() == 1 ? signal->sizeAt(0) : signal->sizeAt(1);
    const auto numFrames = (signalLength - frameLength) / frameStep + 1;
    const auto numBins = onesided ? frameLength / 2 + 1 : frameLength;

    auto signalPtr = signal->bufferAsT<T>();
    auto outputPtr = output->bufferAsT<T>();
    const T* windowPtr = window ? window->bufferAsT<T>() : nullptr;

    const sd::LongType totalFrames = batchSize * numFrames;
    const bool useTwiddle = (totalFrames > 1) && (static_cast<sd::LongType>(numBins) * frameLength <= 262144);
    std::vector<T> cosTab;
    std::vector<T> sinTab;
    const T* cosData = nullptr;
    const T* sinData = nullptr;
    if (useTwiddle) {
        if constexpr (std::is_same<T, float>::value) {
            thread_local int cachedFrameLen = -1;
            thread_local sd::LongType cachedNumBins = -1;
            thread_local std::vector<float> cachedCos;
            thread_local std::vector<float> cachedSin;
            if (cachedFrameLen != frameLength || cachedNumBins != numBins) {
                cachedCos.resize(static_cast<size_t>(numBins) * static_cast<size_t>(frameLength));
                cachedSin.resize(static_cast<size_t>(numBins) * static_cast<size_t>(frameLength));
                runSignalRange_(numBins, frameLength * 8, [&](sd::LongType k0, sd::LongType k1) {
                    for (sd::LongType k = k0; k < k1; ++k) {
                        float* cRow = cachedCos.data() + k * frameLength;
                        float* sRow = cachedSin.data() + k * frameLength;
                        for (int n = 0; n < frameLength; ++n) {
                            const float angle = static_cast<float>(-2.0 * M_PI * k * n / frameLength);
                            cRow[n] = std::cos(angle);
                            sRow[n] = std::sin(angle);
                        }
                    }
                });
                cachedFrameLen = frameLength;
                cachedNumBins = numBins;
            }
            cosData = cachedCos.data();
            sinData = cachedSin.data();
        } else {
            cosTab.resize(static_cast<size_t>(numBins) * static_cast<size_t>(frameLength));
            sinTab.resize(static_cast<size_t>(numBins) * static_cast<size_t>(frameLength));
            runSignalRange_(numBins, frameLength * 8, [&](sd::LongType k0, sd::LongType k1) {
                for (sd::LongType k = k0; k < k1; ++k) {
                    T* cRow = cosTab.data() + k * frameLength;
                    T* sRow = sinTab.data() + k * frameLength;
                    for (int n = 0; n < frameLength; ++n) {
                        const T angle = static_cast<T>(-2.0 * M_PI * k * n / frameLength);
                        cRow[n] = std::cos(angle);
                        sRow[n] = std::sin(angle);
                    }
                }
            });
            cosData = cosTab.data();
            sinData = sinTab.data();
        }
    }

    if constexpr (std::is_same<T, float>::value) {
        if (useTwiddle) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
            if (sigHasAvx2_()) {
                runSignalRange_(totalFrames, static_cast<sd::LongType>(numBins) * frameLength * 2,
                                [&](sd::LongType t0, sd::LongType t1) {
                    stftRangeAvx2F32_(signalPtr, windowPtr, cosData, sinData, outputPtr,
                                      signalLength, numFrames, frameStep, frameLength, numBins, t0, t1);
                });
                return;
            }
#elif defined(__aarch64__)
            runSignalRange_(totalFrames, static_cast<sd::LongType>(numBins) * frameLength * 2,
                            [&](sd::LongType t0, sd::LongType t1) {
                stftRangeNeonF32_(signalPtr, windowPtr, cosData, sinData, outputPtr,
                                  signalLength, numFrames, frameStep, frameLength, numBins, t0, t1);
            });
            return;
#endif
        }
    }
    runSignalRange_(totalFrames, static_cast<sd::LongType>(numBins) * frameLength * (useTwiddle ? 2 : 16),
                    [&](sd::LongType t0, sd::LongType t1) {
        std::vector<T> frame(static_cast<size_t>(frameLength));
        T* frameBuf = frame.data();
        for (sd::LongType t = t0; t < t1; ++t) {
            const sd::LongType b = t / numFrames;
            const sd::LongType f = t % numFrames;
            const T* sigRow = signalPtr + b * signalLength + f * frameStep;
            if (windowPtr != nullptr) {
                for (int i = 0; i < frameLength; ++i) {
                    frameBuf[i] = sigRow[i] * windowPtr[i];
                }
            } else {
                for (int i = 0; i < frameLength; ++i) {
                    frameBuf[i] = sigRow[i];
                }
            }

            T* outFrame = outputPtr + (b * numFrames + f) * numBins * 2;
            if (useTwiddle) {
                for (int k = 0; k < numBins; ++k) {
                    const T* cRow = cosData + static_cast<sd::LongType>(k) * frameLength;
                    const T* sRow = sinData + static_cast<sd::LongType>(k) * frameLength;
                    T sumReal = 0;
                    T sumImag = 0;
                    for (int n = 0; n < frameLength; ++n) {
                        const T fn = frameBuf[n];
                        sumReal += fn * cRow[n];
                        sumImag += fn * sRow[n];
                    }
                    outFrame[k * 2] = sumReal;
                    outFrame[k * 2 + 1] = sumImag;
                }
            } else {
                for (int k = 0; k < numBins; ++k) {
                    T sumReal = 0;
                    T sumImag = 0;
                    for (int n = 0; n < frameLength; ++n) {
                        const T angle = static_cast<T>(-2.0 * M_PI * k * n / frameLength);
                        // the factors in T, as the table above holds them: a float16 / bfloat16 frame times the
                        // float std::cos returns would fold in float, which is not what the table path folds
                        const T cosVal = std::cos(angle);
                        const T sinVal = std::sin(angle);
                        sumReal += frameBuf[n] * cosVal;
                        sumImag += frameBuf[n] * sinVal;
                    }
                    outFrame[k * 2] = sumReal;
                    outFrame[k * 2 + 1] = sumImag;
                }
            }
        }
    });
}

void stft(LaunchContext* context, NDArray* signal, int frameStep,
          NDArray* window, int frameLength, bool onesided, NDArray* output) {
    BUILD_SINGLE_SELECTOR(signal->dataType(), stft_, (context, signal, frameStep, window, frameLength, onesided, output),
                          SD_FLOAT_TYPES);
}

template <typename T>
static void hannWindow_(LaunchContext* context, int size, bool periodic, NDArray* output) {
    auto outputPtr = output->bufferAsT<T>();
    const int denom = periodic ? size : size - 1;
    runSignalRange_(size, 8, [&](sd::LongType start, sd::LongType stop) {
        for (sd::LongType i = start; i < stop; ++i) {
            outputPtr[i] = denom > 0 ? static_cast<T>(0.5 * (1.0 - std::cos(2.0 * M_PI * i / denom)))
                                     : static_cast<T>(1.0);
        }
    });
}

void hannWindow(LaunchContext* context, int size, bool periodic, NDArray* output) {
    BUILD_SINGLE_SELECTOR(output->dataType(), hannWindow_, (context, size, periodic, output),
                          SD_FLOAT_TYPES);
}

template <typename T>
static void hammingWindow_(LaunchContext* context, int size, bool periodic, NDArray* output) {
    auto outputPtr = output->bufferAsT<T>();
    const int denom = periodic ? size : size - 1;
    runSignalRange_(size, 8, [&](sd::LongType start, sd::LongType stop) {
        for (sd::LongType i = start; i < stop; ++i) {
            outputPtr[i] = denom > 0 ? static_cast<T>(0.54 - 0.46 * std::cos(2.0 * M_PI * i / denom))
                                     : static_cast<T>(1.0);
        }
    });
}

void hammingWindow(LaunchContext* context, int size, bool periodic, NDArray* output) {
    BUILD_SINGLE_SELECTOR(output->dataType(), hammingWindow_, (context, size, periodic, output),
                          SD_FLOAT_TYPES);
}

template <typename T>
static void blackmanWindow_(LaunchContext* context, int size, bool periodic, NDArray* output) {
    auto outputPtr = output->bufferAsT<T>();
    const int denom = periodic ? size : size - 1;
    runSignalRange_(size, 12, [&](sd::LongType start, sd::LongType stop) {
        for (sd::LongType i = start; i < stop; ++i) {
            outputPtr[i] = denom > 0 ? static_cast<T>(0.42 - 0.5 * std::cos(2.0 * M_PI * i / denom) +
                                                      0.08 * std::cos(4.0 * M_PI * i / denom))
                                     : static_cast<T>(1.0);
        }
    });
}

void blackmanWindow(LaunchContext* context, int size, bool periodic, NDArray* output) {
    BUILD_SINGLE_SELECTOR(output->dataType(), blackmanWindow_, (context, size, periodic, output),
                          SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
