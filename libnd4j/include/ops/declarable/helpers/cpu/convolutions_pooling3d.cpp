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
#include <type_traits>

namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
int cpuDecodeSpinPoolMaxThreads();
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
int cpuWideSpinPoolMaxThreads();
}  // namespace detail

namespace ops {

namespace {
template <typename Fn>
inline void pool3dRunSpinOrParallel_(LongType totalTasks, LongType totalOps, Fn&& fn) {
  if (totalTasks <= 0) return;
  const int physMax = std::max(1, Environment::getInstance().maxMasterThreads());
  if (totalTasks <= 1 || physMax <= 1 || totalOps < 16384) {
    fn(0, totalTasks);
    return;
  }
  struct SpinCtx {
    Fn* fn;
    LongType total;
    int workers;
  };
  auto spinFn = [](int tid, void* raw) {
    auto* c = static_cast<SpinCtx*>(raw);
    const LongType s = (c->total * tid) / c->workers;
    const LongType e = (c->total * (tid + 1)) / c->workers;
    if (s < e) (*c->fn)(s, e);
  };
  if (totalOps < 262144) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {totalTasks, static_cast<LongType>(cap), std::max<LongType>(2, totalOps / 16384)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, totalTasks, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {totalTasks, static_cast<LongType>(cap), std::max<LongType>(2, totalOps / 32768)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, totalTasks, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, totalTasks, 1, std::min<LongType>(totalTasks, physMax));
}
}  // namespace

//////////////////////////////////////////////////////////////////////////
template <typename T>
static void pooling3d_(sd::graph::Context& block, NDArray& input, NDArray& output, const LongType kD, const LongType kH,
                       const LongType kW, const LongType sD, const LongType sH, const LongType sW, const LongType pD, const LongType pH, const LongType pW,
                       const LongType dD, const LongType dH, const LongType dW, const LongType poolingMode, const int extraParam0) {
  // input is  [bS, iC, iD, iH, iW]
  // output is [bS, iC, oD, oH, oW]
  T* out = output.bufferAsT<T>();
  const T* in = const_cast<NDArray&>(input).bufferAsT<T>();

  const LongType kDEff = kD + (kD - 1) * (dD - 1);
  const LongType kHEff = kH + (kH - 1) * (dH - 1);
  const LongType kWEff = kW + (kW - 1) * (dW - 1);

  const LongType bS = input.sizeAt(0);
  const LongType iC = input.sizeAt(1);
  const LongType iD = input.sizeAt(2);
  const LongType iH = input.sizeAt(3);
  const LongType iW = input.sizeAt(4);
  const LongType oD = output.sizeAt(2);
  const LongType oH = output.sizeAt(3);
  const LongType oW = output.sizeAt(4);

  const sd::LongType iStride0 = input.stridesOf()[0];
  const sd::LongType iStride1 = input.stridesOf()[1];
  const sd::LongType iStride2 = input.stridesOf()[2];
  const sd::LongType iStride3 = input.stridesOf()[3];
  const sd::LongType iStride4 = input.stridesOf()[4];
  const sd::LongType oStride0 = output.stridesOf()[0];
  const sd::LongType oStride1 = output.stridesOf()[1];
  const sd::LongType oStride2 = output.stridesOf()[2];
  const sd::LongType oStride3 = output.stridesOf()[3];
  const sd::LongType oStride4 = output.stridesOf()[4];
  const sd::LongType iStep2 = dD * iStride2;
  const sd::LongType iStep3 = dH * iStride3;
  const sd::LongType iStep4 = dW * iStride4;
  const LongType kProd = kD * kH * kW;

  const LongType coD = iC * oD;
  const LongType totalSlices = bS * coD;
  if (totalSlices <= 0 || oH <= 0 || oW <= 0) return;
  const LongType totalOps = totalSlices * oH * oW * std::max<LongType>(1, kProd);

  if (poolingMode == 0) {  // max
    pool3dRunSpinOrParallel_(totalSlices, totalOps, [=](LongType start, LongType stop) {
      for (LongType slice = start; slice < stop; ++slice) {
        const LongType b = slice / coD;
        const LongType rem = slice % coD;
        const LongType c = rem / oD;
        const LongType od = rem % oD;

        const T* pIn = in + b * iStride0 + c * iStride1;
        T* pOutD = out + b * oStride0 + c * oStride1 + od * oStride2;

        sd::LongType dstart = od * sD - pD;
        sd::LongType dend = dstart + kDEff;
        if (dstart < 0) dstart += dD * ((-dstart + dD - 1) / dD);
        if (dend > iD) dend -= dD * ((dend - iD + dD - 1) / dD);
        const sd::LongType dstartOff = dstart * iStride2;
        const sd::LongType dendOff = dend * iStride2;

        for (LongType oh = 0; oh < oH; ++oh) {
          T* pOutH = pOutD + oh * oStride3;
          sd::LongType hstart = oh * sH - pH;
          sd::LongType hend = hstart + kHEff;
          if (hstart < 0) hstart += dH * ((-hstart + dH - 1) / dH);
          if (hend > iH) hend -= dH * ((hend - iH + dH - 1) / dH);
          const sd::LongType hstartOff = hstart * iStride3;
          const sd::LongType hendOff = hend * iStride3;

          for (LongType ow = 0; ow < oW; ++ow) {
            sd::LongType wstart = ow * sW - pW;
            sd::LongType wend = wstart + kWEff;
            if (wstart < 0) wstart += dW * ((-wstart + dW - 1) / dW);
            if (wend > iW) wend -= dW * ((wend - iW + dW - 1) / dW);
            const sd::LongType wstartOff = wstart * iStride4;
            const sd::LongType wendOff = wend * iStride4;

            helpers::WindowMaxFold<T> fold;
            sd::LongType tap = 0;
            for (sd::LongType kd = dstartOff; kd < dendOff; kd += iStep2)
              for (sd::LongType kh = hstartOff; kh < hendOff; kh += iStep3)
                for (sd::LongType kw = wstartOff; kw < wendOff; kw += iStep4)
                  fold.offer(pIn[kd + kh + kw], tap++);
            pOutH[ow * oStride4] = fold.empty() ? static_cast<T>(0.f) : fold.value;
          }
        }
      }
    });
  }
  /*************************************************************************/
  else if (poolingMode == 1) {  // avg
    if constexpr (std::is_same<T, bool>::value) {
      THROW_EXCEPTION("ConvolutionUtils::pooling3d: AVG pooling does not support BOOL input");
    } else {
      using AccT = typename simdOps::AggregateType<T>::type;
      const AccT kProdAcc = static_cast<AccT>(kProd);
      pool3dRunSpinOrParallel_(totalSlices, totalOps, [=](LongType start, LongType stop) {
        for (LongType slice = start; slice < stop; ++slice) {
          const LongType b = slice / coD;
          const LongType rem = slice % coD;
          const LongType c = rem / oD;
          const LongType od = rem % oD;

          const T* pIn = in + b * iStride0 + c * iStride1;
          T* pOutD = out + b * oStride0 + c * oStride1 + od * oStride2;

          sd::LongType dstart = od * sD - pD;
          sd::LongType dend = dstart + kDEff;
          if (dstart < 0) dstart += dD * ((-dstart + dD - 1) / dD);
          if (dend > iD) dend -= dD * ((dend - iD + dD - 1) / dD);
          const sd::LongType dTaps = helpers::poolWindowTaps(dstart, dend, dD);
          const sd::LongType dstartOff = dstart * iStride2;
          const sd::LongType dendOff = dend * iStride2;

          for (LongType oh = 0; oh < oH; ++oh) {
            T* pOutH = pOutD + oh * oStride3;
            sd::LongType hstart = oh * sH - pH;
            sd::LongType hend = hstart + kHEff;
            if (hstart < 0) hstart += dH * ((-hstart + dH - 1) / dH);
            if (hend > iH) hend -= dH * ((hend - iH + dH - 1) / dH);
            const sd::LongType hTaps = helpers::poolWindowTaps(hstart, hend, dH);
            const sd::LongType dhTaps = dTaps * hTaps;
            const sd::LongType hstartOff = hstart * iStride3;
            const sd::LongType hendOff = hend * iStride3;

            for (LongType ow = 0; ow < oW; ++ow) {
              sd::LongType wstart = ow * sW - pW;
              sd::LongType wend = wstart + kWEff;
              if (wstart < 0) wstart += dW * ((-wstart + dW - 1) / dW);
              if (wend > iW) wend -= dW * ((wend - iW + dW - 1) / dW);
              const sd::LongType wTaps = helpers::poolWindowTaps(wstart, wend, dW);
              const sd::LongType wstartOff = wstart * iStride4;
              const sd::LongType wendOff = wend * iStride4;

              AccT sum = static_cast<AccT>(0.);
              for (sd::LongType kd = dstartOff; kd < dendOff; kd += iStep2)
                for (sd::LongType kh = hstartOff; kh < hendOff; kh += iStep3)
                  for (sd::LongType kw = wstartOff; kw < wendOff; kw += iStep4)
                    sum += static_cast<AccT>(pIn[kd + kh + kw]);

              if (extraParam0 == 0) {  // Exclude padding
                const sd::LongType taps = dhTaps * wTaps;
                if (taps > 0) sum /= static_cast<AccT>(taps);
              } else if (extraParam0 == 1)  // Include padding
                sum /= kProdAcc;

              pOutH[ow * oStride4] = static_cast<T>(sum);
            }
          }
        }
      });
    }
  }
  /*************************************************************************/
  else if (poolingMode == 2) {  // pnorm
    if constexpr (std::is_same<T, bool>::value) {
      THROW_EXCEPTION("ConvolutionUtils::pooling3d: PNORM pooling does not support BOOL input");
    } else {
      using AccT = typename simdOps::AggregateType<T>::type;
      const AccT pAcc = static_cast<AccT>(extraParam0);
      const AccT invP = static_cast<AccT>(1.f) / pAcc;
      pool3dRunSpinOrParallel_(totalSlices, totalOps, [=](LongType start, LongType stop) {
        for (LongType slice = start; slice < stop; ++slice) {
          const LongType b = slice / coD;
          const LongType rem = slice % coD;
          const LongType c = rem / oD;
          const LongType od = rem % oD;

          const T* pIn = in + b * iStride0 + c * iStride1;
          T* pOutD = out + b * oStride0 + c * oStride1 + od * oStride2;

          sd::LongType dstart = od * sD - pD;
          sd::LongType dend = dstart + kDEff;
          if (dstart < 0) dstart += dD * ((-dstart + dD - 1) / dD);
          if (dend > iD) dend -= dD * ((dend - iD + dD - 1) / dD);
          const sd::LongType dstartOff = dstart * iStride2;
          const sd::LongType dendOff = dend * iStride2;

          for (LongType oh = 0; oh < oH; ++oh) {
            T* pOutH = pOutD + oh * oStride3;
            sd::LongType hstart = oh * sH - pH;
            sd::LongType hend = hstart + kHEff;
            if (hstart < 0) hstart += dH * ((-hstart + dH - 1) / dH);
            if (hend > iH) hend -= dH * ((hend - iH + dH - 1) / dH);
            const sd::LongType hstartOff = hstart * iStride3;
            const sd::LongType hendOff = hend * iStride3;

            for (LongType ow = 0; ow < oW; ++ow) {
              sd::LongType wstart = ow * sW - pW;
              sd::LongType wend = wstart + kWEff;
              if (wstart < 0) wstart += dW * ((-wstart + dW - 1) / dW);
              if (wend > iW) wend -= dW * ((wend - iW + dW - 1) / dW);
              const sd::LongType wstartOff = wstart * iStride4;
              const sd::LongType wendOff = wend * iStride4;

              AccT sum = static_cast<AccT>(0.);
              for (sd::LongType kd = dstartOff; kd < dendOff; kd += iStep2)
                for (sd::LongType kh = hstartOff; kh < hendOff; kh += iStep3)
                  for (sd::LongType kw = wstartOff; kw < wendOff; kw += iStep4)
                    sum += sd::math::sd_pow<AccT, AccT, AccT>(
                        static_cast<AccT>(sd::math::sd_abs<T, T>(pIn[kd + kh + kw])), pAcc);

              sum = sd::math::sd_pow<AccT, AccT, AccT>(sum, invP);
              pOutH[ow * oStride4] = static_cast<T>(sum);
            }
          }
        }
      });
    }
  } else {
    sd_printf(
        "ConvolutionUtils::pooling3d: pooling mode argument can take three values only: 0, 1, 2, but got %i instead "
        "!\n",
        poolingMode);
    THROW_EXCEPTION("Incorrect poooling3d mode");
  }
}

void ConvolutionUtils::pooling3d(sd::graph::Context& block, NDArray& input, NDArray& output, const LongType kD,
                                 const LongType kH, const LongType kW, const LongType sD, const LongType sH, const LongType sW, const LongType pD,
                                 const LongType pH, const LongType pW, const LongType dD, const LongType dH, const LongType dW,
                                 const int poolingMode, const int extraParam0) {
  // SD_COMMON_TYPES = BOOL + SD_NUMERIC_TYPES: maxpool3dnew's own DECLARE_TYPES admits BOOL
  // (max-fold over bool is a well-defined logical OR, see WindowMaxFold<bool>); avg/pnorm modes
  // reject BOOL explicitly inside pooling3d_ above since they have no well-defined meaning over it.
  BUILD_SINGLE_SELECTOR(
      input.dataType(), pooling3d_,
      (block, input, output, kD, kH, kW, sD, sH, sW, pD, pH, pW, dD, dH, dW, poolingMode, extraParam0), SD_COMMON_TYPES);
}

}  // namespace ops
}  // namespace sd
