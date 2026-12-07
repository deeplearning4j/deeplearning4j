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
#include <execution/Threads.h>
#include <ops/declarable/helpers/convolutions.h>
#include <ops/declarable/helpers/max_fold_seed.h>
#include <ops/op_types.h>
#include <system/Environment.h>
#include <algorithm>
#include <stdexcept>
#include <type_traits>
namespace sd {
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {

namespace {
template <typename Fn>
static void pool2dRunSpinOrParallel_(LongType totalRows, LongType totalOps, Fn&& fn) {
  if (totalRows <= 0) return;
  if (totalRows <= 1 || totalOps <= 8192) {
    fn(0, totalRows);
    return;
  }
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physMax = std::min(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    LongType total;
    int workers;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->total / c->workers;
    const LongType rem = c->total % c->workers;
    const LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (totalOps <= 131072) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {totalRows, static_cast<LongType>(cap), std::max<LongType>(2, totalOps / 8192)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, totalRows, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {totalRows, static_cast<LongType>(cap), std::max<LongType>(2, totalOps / 32768)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, totalRows, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, totalRows, 1, std::min<LongType>(totalRows, physMax));
}
}  // namespace

//////////////////////////////////////////////////////////////////////////
template <typename T>
static void pooling2d_(sd::graph::Context& block, NDArray& input, NDArray& output, const LongType kH, const LongType kW,
                       const LongType sH, const LongType sW, const LongType pH, const LongType pW, const LongType dH, const LongType dW,
                       const int poolingMode, const int extraParam0) {
  // Cache shape information
  const auto inShapeInfo = input.shapeInfo();
  const auto outShapeInfo = output.shapeInfo();
  
  // Cache input dimensions
  const auto* inShape = shape::shapeOf(inShapeInfo);
  const LongType bS = inShape[0];
  const LongType iC = inShape[1];
  const LongType iH = inShape[2];
  const LongType iW = inShape[3];
  
  // Cache output dimensions
  const auto* outShape = shape::shapeOf(outShapeInfo);
  const LongType oH = outShape[2];
  const LongType oW = outShape[3];
  
  // Cache strides
  const auto* inStride = shape::stride(inShapeInfo);
  const auto* outStride = shape::stride(outShapeInfo);
  
  const sd::LongType iStride0 = inStride[0];
  const sd::LongType iStride1 = inStride[1];
  const sd::LongType iStride2 = inStride[2];
  const sd::LongType iStride3 = inStride[3];
  const sd::LongType oStride0 = outStride[0];
  const sd::LongType oStride1 = outStride[1];
  const sd::LongType oStride2 = outStride[2];
  const sd::LongType oStride3 = outStride[3];

  T* out = output.bufferAsT<T>();
  T* in = const_cast<NDArray&>(input).bufferAsT<T>();

  const int kHEff = kH + (kH - 1) * (dH - 1);
  const int kWEff = kW + (kW - 1) * (dW - 1);

  const sd::LongType iStep2 = dH * iStride2;
  const sd::LongType iStep3 = dW * iStride3;
  const int kProd = kH * kW;

  const LongType coH = iC * oH;
  const LongType totalRows = bS * coH;
  const LongType totalOps = totalRows * oW * std::max<LongType>(1, static_cast<LongType>(kProd));
  if (bS <= 0 || iC <= 0 || oH <= 0 || oW <= 0) return;

  if (poolingMode == 0) {  // max
    pool2dRunSpinOrParallel_(totalRows, totalOps, [=](LongType start, LongType stop) {
      for (LongType row = start; row < stop; ++row) {
        const LongType b = row / coH;
        const LongType rem = row % coH;
        const LongType c = rem / oH;
        const LongType oh = rem % oH;

        const T* pIn = in + b * iStride0 + c * iStride1;
        T* pOut = out + b * oStride0 + c * oStride1 + oh * oStride2;

        sd::LongType hstart = oh * sH - pH;
        sd::LongType hend = hstart + kHEff;
        if (hstart < 0) hstart += dH * ((-hstart + dH - 1) / dH);
        if (hend > iH) hend -= dH * ((hend - iH + dH - 1) / dH);
        const sd::LongType hstartOff = hstart * iStride2;
        const sd::LongType hendOff = hend * iStride2;

        for (LongType ow = 0; ow < oW; ++ow) {
          sd::LongType wstart = ow * sW - pW;
          sd::LongType wend = wstart + kWEff;
          if (wstart < 0) wstart += dW * ((-wstart + dW - 1) / dW);
          if (wend > iW) wend -= dW * ((wend - iW + dW - 1) / dW);
          const sd::LongType wstartOff = wstart * iStride3;
          const sd::LongType wendOff = wend * iStride3;

          helpers::WindowMaxFold<T> fold;
          sd::LongType tap = 0;
          for (sd::LongType kh = hstartOff; kh < hendOff; kh += iStep2)
            for (sd::LongType kw = wstartOff; kw < wendOff; kw += iStep3)
              fold.offer(pIn[kh + kw], tap++);
          pOut[ow * oStride3] = fold.empty() ? static_cast<T>(0.f) : fold.value;
        }
      }
    });
  } else if (poolingMode == 1) {  // avg
    if constexpr (std::is_same<T, bool>::value) {
      THROW_EXCEPTION("ConvolutionUtils::pooling2d: AVG pooling does not support BOOL input");
    } else {
      using AccT = typename simdOps::AggregateType<T>::type;
      pool2dRunSpinOrParallel_(totalRows, totalOps, [=](LongType start, LongType stop) {
        for (LongType row = start; row < stop; ++row) {
          const LongType b = row / coH;
          const LongType rem = row % coH;
          const LongType c = rem / oH;
          const LongType oh = rem % oH;

          const T* pIn = in + b * iStride0 + c * iStride1;
          T* pOut = out + b * oStride0 + c * oStride1 + oh * oStride2;

          sd::LongType hstart = oh * sH - pH;
          sd::LongType hend = hstart + kHEff;
          if (hstart < 0) hstart += dH * ((-hstart + dH - 1) / dH);
          if (hend > iH) hend -= dH * ((hend - iH + dH - 1) / dH);
          const sd::LongType hTaps = helpers::poolWindowTaps(hstart, hend, dH);
          const sd::LongType hstartOff = hstart * iStride2;
          const sd::LongType hendOff = hend * iStride2;

          for (LongType ow = 0; ow < oW; ++ow) {
            sd::LongType wstart = ow * sW - pW;
            sd::LongType wend = wstart + kWEff;
            if (wstart < 0) wstart += dW * ((-wstart + dW - 1) / dW);
            if (wend > iW) wend -= dW * ((wend - iW + dW - 1) / dW);
            const sd::LongType wTaps = helpers::poolWindowTaps(wstart, wend, dW);
            const sd::LongType wstartOff = wstart * iStride3;
            const sd::LongType wendOff = wend * iStride3;

            AccT sum = static_cast<AccT>(0.f);
            for (sd::LongType kh = hstartOff; kh < hendOff; kh += iStep2)
              for (sd::LongType kw = wstartOff; kw < wendOff; kw += iStep3)
                sum += static_cast<AccT>(pIn[kh + kw]);

            if (extraParam0 == 0) {
              const sd::LongType taps = hTaps * wTaps;
              if (taps > 0) sum /= static_cast<AccT>(taps);
            } else if (extraParam0 == 1) {
              sum /= static_cast<AccT>(kProd);
            }

            pOut[ow * oStride3] = static_cast<T>(sum);
          }
        }
      });
    }
  } else if (poolingMode == 2) {  // pnorm
    if constexpr (std::is_same<T, bool>::value) {
      THROW_EXCEPTION("ConvolutionUtils::pooling2d: PNORM pooling does not support BOOL input");
    } else {
      using AccT = typename simdOps::AggregateType<T>::type;
      const AccT pExp = static_cast<AccT>(extraParam0);
      const AccT invPExp = static_cast<AccT>((AccT)1.f) / pExp;
      pool2dRunSpinOrParallel_(totalRows, totalOps, [=](LongType start, LongType stop) {
        for (LongType row = start; row < stop; ++row) {
          const LongType b = row / coH;
          const LongType rem = row % coH;
          const LongType c = rem / oH;
          const LongType oh = rem % oH;

          const T* pIn = in + b * iStride0 + c * iStride1;
          T* pOut = out + b * oStride0 + c * oStride1 + oh * oStride2;

          sd::LongType hstart = oh * sH - pH;
          sd::LongType hend = hstart + kHEff;
          if (hstart < 0) hstart += dH * ((-hstart + dH - 1) / dH);
          if (hend > iH) hend -= dH * ((hend - iH + dH - 1) / dH);
          const sd::LongType hstartOff = hstart * iStride2;
          const sd::LongType hendOff = hend * iStride2;

          for (LongType ow = 0; ow < oW; ++ow) {
            sd::LongType wstart = ow * sW - pW;
            sd::LongType wend = wstart + kWEff;
            if (wstart < 0) wstart += dW * ((-wstart + dW - 1) / dW);
            if (wend > iW) wend -= dW * ((wend - iW + dW - 1) / dW);
            const sd::LongType wstartOff = wstart * iStride3;
            const sd::LongType wendOff = wend * iStride3;

            AccT sum = static_cast<AccT>(0.f);
            for (sd::LongType kh = hstartOff; kh < hendOff; kh += iStep2)
              for (sd::LongType kw = wstartOff; kw < wendOff; kw += iStep3)
                sum += sd::math::sd_pow<AccT, AccT, AccT>(
                    static_cast<AccT>(sd::math::sd_abs<T, T>(pIn[kh + kw])), pExp);

            sum = sd::math::sd_pow<AccT, AccT, AccT>(sum, invPExp);
            pOut[ow * oStride3] = static_cast<T>(sum);
          }
        }
      });
    }
  } else {
    char errorMsg[512];
    snprintf(errorMsg, sizeof(errorMsg),
        "ConvolutionUtils::pooling2d: pooling mode argument can take three values only: 0, 1, 2, but got %i instead!",
        poolingMode);
    THROW_EXCEPTION(errorMsg);
  }
}

void ConvolutionUtils::pooling2d(sd::graph::Context& block, NDArray& input, NDArray& output, const LongType kH,
                                 const LongType kW, const LongType sH, const LongType sW, const LongType pH, const LongType pW, const LongType dH,
                                 const LongType dW, const PoolingType poolingMode, const int extraParam0) {
  // SD_COMMON_TYPES = BOOL + SD_NUMERIC_TYPES: maxpool2d's own DECLARE_TYPES admits BOOL (max-fold
  // over bool is a well-defined logical OR, see WindowMaxFold<bool>); avg/pnorm modes reject BOOL
  // explicitly inside pooling2d_ above since they have no well-defined meaning over it.
  BUILD_SINGLE_SELECTOR(input.dataType(), pooling2d_,
                        (block, input, output, kH, kW, sH, sW, pH, pW, dH, dW, poolingMode, extraParam0),
                        SD_COMMON_TYPES);
}

}  // namespace ops
}  // namespace sd