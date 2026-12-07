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
// @author Oleh Semeniv (oleg.semeniv@gmail.com)
// @author AbdelRauf    (rauf@konduit.ai)
//

#include <execution/Threads.h>
#include <helpers/ConstantTadHelper.h>
#include <ops/declarable/helpers/adjust_hue.h>
#include <ops/declarable/helpers/imagesHelpers.h>
#include <system/Environment.h>
#include <algorithm>
#include <type_traits>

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
static void imgRunSpinOrParallel_(sd::LongType numPixels, sd::LongType elemPerPixel, Fn&& fn) {
  if (numPixels <= 0) return;
  const sd::LongType totalElems = numPixels * elemPerPixel;
  if (numPixels <= 1 || totalElems <= 8192) {
    fn(0, numPixels);
    return;
  }
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physMax = std::min(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    sd::LongType total;
    int workers;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const sd::LongType base = c->total / c->workers;
    const sd::LongType rem = c->total % c->workers;
    const sd::LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const sd::LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (totalElems <= 131072) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {numPixels, static_cast<sd::LongType>(cap), std::max<sd::LongType>(2, totalElems / 8192)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, numPixels, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {numPixels, static_cast<sd::LongType>(cap), std::max<sd::LongType>(2, totalElems / 32768)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, numPixels, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, numPixels, 1, std::min<sd::LongType>(numPixels, physMax));
}
}  // namespace

/**
 * Check if an NDArray is C-order contiguous by verifying strides.
 * Replaces ews()==1 checks which can be unreliable for views.
 */
static bool isCContiguous(NDArray& arr) {
  auto rank = arr.rankOf();
  auto shape = arr.shapeOf();
  auto strides = arr.stridesOf();
  sd::LongType expected = 1;
  for (int i = rank - 1; i >= 0; --i) {
    if (shape[i] == 1) continue;
    if (strides[i] != expected) return false;
    expected *= shape[i];
  }
  return true;
}

template <typename T>
static void rgbToGrs_(NDArray& input, NDArray& output, const int dimC) {
  const T* x = input.bufferAsT<T>();
  T* z = output.bufferAsT<T>();
  const int rank = input.rankOf();
  const sd::LongType outLen = output.lengthOf();

  if (dimC == rank - 1 && 'c' == input.ordering() && isCContiguous(input) && 'c' == output.ordering() &&
      isCContiguous(output)) {
    imgRunSpinOrParallel_(outLen, 3, [=](sd::LongType start, sd::LongType stop) {
      for (sd::LongType i = start; i < stop; ++i) {
        const sd::LongType xStep = i * 3;
        z[i] = 0.2989f * x[xStep] + 0.5870f * x[xStep + 1] + 0.1140f * x[xStep + 2];
      }
    });
    return;
  }

  sd::LongType* outputShape = shape::shapeOf(output.shapeInfo());
  sd::LongType* outputStride = shape::stride(output.shapeInfo());
  sd::LongType* inputStride = shape::stride(input.shapeInfo());
  imgRunSpinOrParallel_(outLen, 3, [=](sd::LongType start, sd::LongType stop) {
    sd::LongType coords[SD_MAX_RANK];
    for (sd::LongType i = start; i < stop; ++i) {
      INDEX2COORDS(i, rank, outputShape, coords);
      sd::LongType zOffset, xOffset0, xOffset1, xOffset2;
      COORDS2INDEX(rank, outputStride, coords, zOffset);
      COORDS2INDEX(rank, inputStride, coords, xOffset0);
      coords[dimC]++;
      COORDS2INDEX(rank, inputStride, coords, xOffset1);
      coords[dimC]++;
      COORDS2INDEX(rank, inputStride, coords, xOffset2);
      z[zOffset] = 0.2989f * x[xOffset0] + 0.5870f * x[xOffset1] + 0.1140f * x[xOffset2];
    }
  });
}

void transformRgbGrs(sd::LaunchContext* context, NDArray& input, NDArray& output, const int dimC) {
  BUILD_SINGLE_SELECTOR(input.dataType(), rgbToGrs_, (input, output, dimC), SD_NUMERIC_TYPES);
}

template <typename T>
SD_INLINE static void tripleTransformer(NDArray* input, NDArray* output, const int dimC, T (&tr)[3][3]) {
  const int rank = input->rankOf();

  const T* x = input->bufferAsT<T>();
  T* z = output->bufferAsT<T>();
  const T t00 = tr[0][0], t01 = tr[0][1], t02 = tr[0][2];
  const T t10 = tr[1][0], t11 = tr[1][1], t12 = tr[1][2];
  const T t20 = tr[2][0], t21 = tr[2][1], t22 = tr[2][2];

  if (dimC == rank - 1 && isCContiguous(*input) && isCContiguous(*output) && input->ordering() == 'c' &&
      output->ordering() == 'c') {
    const sd::LongType numPixels = input->lengthOf() / 3;
    imgRunSpinOrParallel_(numPixels, 3, [=](sd::LongType start, sd::LongType stop) {
      for (sd::LongType p = start; p < stop; ++p) {
        const sd::LongType i = p * 3;
        const T x0 = x[i];
        const T x1 = x[i + 1];
        const T x2 = x[i + 2];
        z[i] = x0 * t00 + x1 * t10 + x2 * t20;
        z[i + 1] = x0 * t01 + x1 * t11 + x2 * t21;
        z[i + 2] = x0 * t02 + x1 * t12 + x2 * t22;
      }
    });
  } else {
    auto packX = sd::ConstantTadHelper::getInstance().tadForDimensions(input->shapeInfo(), dimC);
    auto packZ = sd::ConstantTadHelper::getInstance().tadForDimensions(output->shapeInfo(), dimC);

    const sd::LongType numOfTads = packX->numberOfTads();
    const sd::LongType* xOffsets = packX->platformOffsets();
    const sd::LongType* zOffsets = packZ->platformOffsets();
    const sd::LongType xDimCstride = input->stridesOf()[dimC];
    const sd::LongType zDimCstride = output->stridesOf()[dimC];

    imgRunSpinOrParallel_(numOfTads, 3, [=](sd::LongType start, sd::LongType stop) {
      for (sd::LongType i = start; i < stop; ++i) {
        const T* xTad = x + xOffsets[i];
        T* zTad = z + zOffsets[i];
        const T x0 = xTad[0];
        const T x1 = xTad[xDimCstride];
        const T x2 = xTad[2 * xDimCstride];
        zTad[0] = x0 * t00 + x1 * t10 + x2 * t20;
        zTad[zDimCstride] = x0 * t01 + x1 * t11 + x2 * t21;
        zTad[2 * zDimCstride] = x0 * t02 + x1 * t12 + x2 * t22;
      }
    });
  }
}

template <typename T>
SD_INLINE static void rgbYiq(NDArray* input, NDArray* output, const int dimC) {
  T arr[3][3] = {{(T)0.299, (T)0.59590059, (T)0.2115},
                 {(T)0.587, (T)-0.27455667, (T)-0.52273617},
                 {(T)0.114, (T)-0.32134392, (T)0.31119955}};
  return tripleTransformer<T>(input, output, dimC, arr);
}

template <typename T>
SD_INLINE static void yiqRgb(NDArray* input, NDArray* output, const int dimC) {
  T arr[3][3] = {{(T)1, (T)1, (T)1},
                 {(T)0.95598634, (T)-0.27201283, (T)-1.10674021},
                 {(T)0.6208248, (T)-0.64720424, (T)1.70423049}};
  return tripleTransformer<T>(input, output, dimC, arr);
}

template <typename T>
SD_INLINE static void hsvRgb(NDArray* input, NDArray* output, const int dimC) {
  const int rank = input->rankOf();

  const T* x = input->bufferAsT<T>();
  T* z = output->bufferAsT<T>();

  if (dimC == rank - 1 && isCContiguous(*input) && isCContiguous(*output) && input->ordering() == 'c' &&
      output->ordering() == 'c') {
    const sd::LongType numPixels = input->lengthOf() / 3;
    imgRunSpinOrParallel_(numPixels, 3, [=](sd::LongType start, sd::LongType stop) {
      for (sd::LongType p = start; p < stop; ++p) {
        const sd::LongType i = p * 3;
        const T h = x[i], s = x[i + 1], v = x[i + 2];
        sd::ops::helpers::hsvToRgb<T>(h, s, v, z[i], z[i + 1], z[i + 2]);
      }
    });
  } else {
    auto packX = sd::ConstantTadHelper::getInstance().tadForDimensions(input->shapeInfo(), dimC);
    auto packZ = sd::ConstantTadHelper::getInstance().tadForDimensions(output->shapeInfo(), dimC);

    const sd::LongType numOfTads = packX->numberOfTads();
    const sd::LongType* xOffsets = packX->platformOffsets();
    const sd::LongType* zOffsets = packZ->platformOffsets();
    const sd::LongType xDimCstride = input->stridesOf()[dimC];
    const sd::LongType zDimCstride = output->stridesOf()[dimC];

    imgRunSpinOrParallel_(numOfTads, 3, [=](sd::LongType start, sd::LongType stop) {
      for (sd::LongType i = start; i < stop; ++i) {
        const T* xTad = x + xOffsets[i];
        T* zTad = z + zOffsets[i];
        const T h = xTad[0], s = xTad[xDimCstride], v = xTad[2 * xDimCstride];
        sd::ops::helpers::hsvToRgb<T>(h, s, v, zTad[0], zTad[zDimCstride], zTad[2 * zDimCstride]);
      }
    });
  }
}

template <typename T>
SD_INLINE static void rgbHsv(NDArray* input, NDArray* output, const int dimC) {
  const int rank = input->rankOf();

  const T* x = input->bufferAsT<T>();
  T* z = output->bufferAsT<T>();

  if (dimC == rank - 1 && isCContiguous(*input) && isCContiguous(*output) && input->ordering() == 'c' &&
      output->ordering() == 'c') {
    const sd::LongType numPixels = input->lengthOf() / 3;
    imgRunSpinOrParallel_(numPixels, 3, [=](sd::LongType start, sd::LongType stop) {
      for (sd::LongType p = start; p < stop; ++p) {
        const sd::LongType i = p * 3;
        const T r = x[i], g = x[i + 1], b = x[i + 2];
        sd::ops::helpers::rgbToHsv<T>(r, g, b, z[i], z[i + 1], z[i + 2]);
      }
    });
  } else {
    auto packX = sd::ConstantTadHelper::getInstance().tadForDimensions(input->shapeInfo(), dimC);
    auto packZ = sd::ConstantTadHelper::getInstance().tadForDimensions(output->shapeInfo(), dimC);

    const sd::LongType numOfTads = packX->numberOfTads();
    const sd::LongType* xOffsets = packX->platformOffsets();
    const sd::LongType* zOffsets = packZ->platformOffsets();
    const sd::LongType xDimCstride = input->stridesOf()[dimC];
    const sd::LongType zDimCstride = output->stridesOf()[dimC];

    imgRunSpinOrParallel_(numOfTads, 3, [=](sd::LongType start, sd::LongType stop) {
      for (sd::LongType i = start; i < stop; ++i) {
        const T* xTad = x + xOffsets[i];
        T* zTad = z + zOffsets[i];
        const T r = xTad[0], g = xTad[xDimCstride], b = xTad[2 * xDimCstride];
        sd::ops::helpers::rgbToHsv<T>(r, g, b, zTad[0], zTad[zDimCstride], zTad[2 * zDimCstride]);
      }
    });
  }
}

template <typename T>
SD_INLINE static void rgbYuv_(NDArray& input, NDArray& output, const int dimC) {
  const T* x = input.bufferAsT<T>();
  T* z = output.bufferAsT<T>();
  const int rank = input.rankOf();
  bool bSimple = (dimC == rank - 1 && 'c' == input.ordering() && isCContiguous(input) && 'c' == output.ordering() &&
                  isCContiguous(output));

  if (bSimple) {
    const sd::LongType numPixels = input.lengthOf() / 3;
    imgRunSpinOrParallel_(numPixels, 3, [=](sd::LongType start, sd::LongType stop) {
      for (sd::LongType p = start; p < stop; ++p) {
        const sd::LongType i = p * 3;
        const T r = x[i], g = x[i + 1], b = x[i + 2];
        sd::ops::helpers::rgbYuv<T>(r, g, b, z[i], z[i + 1], z[i + 2]);
      }
    });
    return;
  }

  auto packX = sd::ConstantTadHelper::getInstance().tadForDimensions(input.shapeInfo(), dimC);
  auto packZ = sd::ConstantTadHelper::getInstance().tadForDimensions(output.shapeInfo(), dimC);

  const sd::LongType numOfTads = packX->numberOfTads();
  const sd::LongType* xOffsets = packX->platformOffsets();
  const sd::LongType* zOffsets = packZ->platformOffsets();
  const sd::LongType xDimCstride = input.stridesOf()[dimC];
  const sd::LongType zDimCstride = output.stridesOf()[dimC];

  imgRunSpinOrParallel_(numOfTads, 3, [=](sd::LongType start, sd::LongType stop) {
    for (sd::LongType i = start; i < stop; ++i) {
      const T* xTad = x + xOffsets[i];
      T* zTad = z + zOffsets[i];
      const T r = xTad[0], g = xTad[xDimCstride], b = xTad[2 * xDimCstride];
      sd::ops::helpers::rgbYuv<T>(r, g, b, zTad[0], zTad[zDimCstride], zTad[2 * zDimCstride]);
    }
  });
}

template <typename T>
SD_INLINE static void yuvRgb_(NDArray& input, NDArray& output, const int dimC) {
  const T* x = input.bufferAsT<T>();
  T* z = output.bufferAsT<T>();
  const int rank = input.rankOf();
  bool bSimple = (dimC == rank - 1 && 'c' == input.ordering() && isCContiguous(input) && 'c' == output.ordering() &&
                  isCContiguous(output));

  if (bSimple) {
    const sd::LongType numPixels = input.lengthOf() / 3;
    imgRunSpinOrParallel_(numPixels, 3, [=](sd::LongType start, sd::LongType stop) {
      for (sd::LongType p = start; p < stop; ++p) {
        const sd::LongType i = p * 3;
        const T y = x[i], u = x[i + 1], v = x[i + 2];
        sd::ops::helpers::yuvRgb<T>(y, u, v, z[i], z[i + 1], z[i + 2]);
      }
    });
    return;
  }

  auto packX = sd::ConstantTadHelper::getInstance().tadForDimensions(input.shapeInfo(), dimC);
  auto packZ = sd::ConstantTadHelper::getInstance().tadForDimensions(output.shapeInfo(), dimC);

  const sd::LongType numOfTads = packX->numberOfTads();
  const sd::LongType* xOffsets = packX->platformOffsets();
  const sd::LongType* zOffsets = packZ->platformOffsets();
  const sd::LongType xDimCstride = input.stridesOf()[dimC];
  const sd::LongType zDimCstride = output.stridesOf()[dimC];

  imgRunSpinOrParallel_(numOfTads, 3, [=](sd::LongType start, sd::LongType stop) {
    for (sd::LongType i = start; i < stop; ++i) {
      const T* xTad = x + xOffsets[i];
      T* zTad = z + zOffsets[i];
      const T y = xTad[0], u = xTad[xDimCstride], v = xTad[2 * xDimCstride];
      sd::ops::helpers::yuvRgb<T>(y, u, v, zTad[0], zTad[zDimCstride], zTad[2 * zDimCstride]);
    }
  });
}

void transformRgbYuv(sd::LaunchContext* context, NDArray& input, NDArray& output, const int dimC) {
  BUILD_SINGLE_SELECTOR(input.dataType(), rgbYuv_, (input, output, dimC), SD_FLOAT_TYPES);
}

void transformYuvRgb(sd::LaunchContext* context, NDArray& input, NDArray& output, const int dimC) {
  BUILD_SINGLE_SELECTOR(input.dataType(), yuvRgb_, (input, output, dimC), SD_FLOAT_TYPES);
}

void transformHsvRgb(sd::LaunchContext* context, NDArray* input, NDArray* output, const int dimC) {
  BUILD_SINGLE_SELECTOR(input->dataType(), hsvRgb, (input, output, dimC), SD_FLOAT_TYPES);
}

void transformRgbHsv(sd::LaunchContext* context, NDArray* input, NDArray* output, const int dimC) {
  BUILD_SINGLE_SELECTOR(input->dataType(), rgbHsv, (input, output, dimC), SD_FLOAT_TYPES);
}

void transformYiqRgb(sd::LaunchContext* context, NDArray* input, NDArray* output, const int dimC) {
  BUILD_SINGLE_SELECTOR(input->dataType(), yiqRgb, (input, output, dimC), SD_FLOAT_TYPES);
}

void transformRgbYiq(sd::LaunchContext* context, NDArray* input, NDArray* output, const int dimC) {
  BUILD_SINGLE_SELECTOR(input->dataType(), rgbYiq, (input, output, dimC), SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
