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
#include <execution/Threads.h>
#include <helpers/ConstantTadHelper.h>
#include <ops/declarable/helpers/adjust_hue.h>
#include <ops/declarable/helpers/adjust_saturation.h>
#include <system/Environment.h>
#include <types/saturating_cast.h>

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
void adjSatRunSpinOrParallel_(sd::LongType numPixels, Fn&& fn) {
  if (numPixels <= 0) return;
  if (numPixels <= 1024) {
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
  if (numPixels <= 32768) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(
        std::min<sd::LongType>({numPixels, static_cast<sd::LongType>(cap), std::max<sd::LongType>(2, numPixels / 1024)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, numPixels, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(
        std::min<sd::LongType>({numPixels, static_cast<sd::LongType>(cap), std::max<sd::LongType>(2, numPixels / 4096)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, numPixels, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto func = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(func, 0, numPixels, 1, std::min<sd::LongType>(numPixels, physMax));
}
}  // namespace

template <typename T>
static void adjustSaturation_(NDArray *input, NDArray *factorScalarArr, NDArray *output, const sd::LongType dimC) {
  using ComputeT = typename std::conditional<std::is_integral<T>::value, float, T>::type;
  const ComputeT factor = factorScalarArr->e<ComputeT>(0);
  const int rank = input->rankOf();

  const T *x = input->bufferAsT<T>();
  T *z = output->bufferAsT<T>();

  if (dimC == rank - 1 && shape::strideDescendingCAscendingF(input->shapeInfo()) &&
      shape::strideDescendingCAscendingF(output->shapeInfo()) && input->ordering() == 'c' &&
      output->ordering() == 'c') {
    const sd::LongType numPixels = input->lengthOf() / 3;
    adjSatRunSpinOrParallel_(numPixels, [=](sd::LongType start, sd::LongType stop) {
      for (sd::LongType p = start; p < stop; ++p) {
        const sd::LongType i = p * 3;
        ComputeT h, s, v;
        rgbToHsv<ComputeT>(static_cast<ComputeT>(x[i]), static_cast<ComputeT>(x[i + 1]),
                           static_cast<ComputeT>(x[i + 2]), h, s, v);
        s *= factor;
        if (s > (ComputeT)1.f)
          s = (ComputeT)1.f;
        else if (s < (ComputeT)0.f)
          s = (ComputeT)0.f;
        ComputeT r, g, b;
        hsvToRgb<ComputeT>(h, s, v, r, g, b);
        z[i] = sd::sd_cast<ComputeT, T>(r);
        z[i + 1] = sd::sd_cast<ComputeT, T>(g);
        z[i + 2] = sd::sd_cast<ComputeT, T>(b);
      }
    });
  } else {
    auto packX = sd::ConstantTadHelper::getInstance().tadForDimensions(input->shapeInfo(), dimC);
    auto packZ = sd::ConstantTadHelper::getInstance().tadForDimensions(output->shapeInfo(), dimC);

    const sd::LongType numOfTads = packX->numberOfTads();
    const sd::LongType xDimCstride = input->stridesOf()[dimC];
    const sd::LongType zDimCstride = output->stridesOf()[dimC];
    const sd::LongType *xOffs = packX->platformOffsets();
    const sd::LongType *zOffs = packZ->platformOffsets();

    adjSatRunSpinOrParallel_(numOfTads, [=](sd::LongType start, sd::LongType stop) {
      for (sd::LongType i = start; i < stop; ++i) {
        const T *xTad = x + xOffs[i];
        T *zTad = z + zOffs[i];
        ComputeT h, s, v;
        rgbToHsv<ComputeT>(static_cast<ComputeT>(xTad[0]), static_cast<ComputeT>(xTad[xDimCstride]),
                           static_cast<ComputeT>(xTad[2 * xDimCstride]), h, s, v);
        s *= factor;
        if (s > (ComputeT)1.f)
          s = (ComputeT)1.f;
        else if (s < (ComputeT)0.f)
          s = (ComputeT)0.f;
        ComputeT r, g, b;
        hsvToRgb<ComputeT>(h, s, v, r, g, b);
        zTad[0] = sd::sd_cast<ComputeT, T>(r);
        zTad[zDimCstride] = sd::sd_cast<ComputeT, T>(g);
        zTad[2 * zDimCstride] = sd::sd_cast<ComputeT, T>(b);
      }
    });
  }
}

void adjustSaturation(sd::LaunchContext *context, NDArray *input, NDArray *factorScalarArr, NDArray *output,
                      const sd::LongType dimC) {
  BUILD_SINGLE_SELECTOR(input->dataType(), adjustSaturation_, (input, factorScalarArr, output, dimC),
                        SD_COMMON_TYPES);
}


}  // namespace helpers
}  // namespace ops
}  // namespace sd
