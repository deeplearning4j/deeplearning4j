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
#include <vector>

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
inline void pool2dBpRunSpinOrParallel_(LongType totalTasks, LongType totalOps, Fn&& fn) {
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

// A window with zero in-range taps in some dimension lies entirely in the padding (pooling ADR 0181 rule 1): its forward
// value is +0 and does not depend on the input, so it contributes no gradient. The tap count is
// helpers::poolWindowTaps, taken from the logical (unscaled) bounds, so stride units never enter it.

//////////////////////////////////////////////////////////////////////////
template <typename T>
static void pooling2dBP_(sd::graph::Context& block, NDArray& input, NDArray& gradO, NDArray& gradI,
                         const LongType kH, const LongType kW, const LongType sH, const LongType sW, const LongType pH, const LongType pW,
                         const LongType dH, const LongType dW, const int poolingMode, const int extraParam0, const double epsilon) {
  // input [bS, iC, iH, iW]
  // gradI [bS, iC, iH, iW] -> gradI is output in this function
  // gradO [bS, iC, oH, oW]

  const T* in = const_cast<NDArray&>(input).bufferAsT<T>();
  const T* gO = const_cast<NDArray&>(gradO).bufferAsT<T>();
  T* gI = gradI.bufferAsT<T>();

  // A gradI element can receive several window contributions. The running sum is held in AccT = AggregateType<T>
  // (float for HALF/BFLOAT16, a 32-bit integer for the 8/16-bit integer types, T otherwise) in a dense per-(b, c)
  // plane, folded in ascending (oh, ow) order, and cast to T once when the plane is stored through gradI's strides.
  using AccT = typename simdOps::AggregateType<T>::type;

  const LongType kHEff = kH + (kH - 1) * (dH - 1);
  const LongType kWEff = kW + (kW - 1) * (dW - 1);

  const LongType bS = gradI.sizeAt(0);
  const LongType iC = gradI.sizeAt(1);
  const LongType iH = gradI.sizeAt(2);
  const LongType iW = gradI.sizeAt(3);
  const LongType oH = gradO.sizeAt(2);
  const LongType oW = gradO.sizeAt(3);

  const sd::LongType iStride0 = input.stridesOf()[0];
  const sd::LongType iStride1 = input.stridesOf()[1];
  const sd::LongType iStride2 = input.stridesOf()[2];
  const sd::LongType iStride3 = input.stridesOf()[3];
  const sd::LongType gIStride0 = gradI.stridesOf()[0];
  const sd::LongType gIStride1 = gradI.stridesOf()[1];
  const sd::LongType gIStride2 = gradI.stridesOf()[2];
  const sd::LongType gIStride3 = gradI.stridesOf()[3];
  const sd::LongType oStride0 = gradO.stridesOf()[0];
  const sd::LongType oStride1 = gradO.stridesOf()[1];
  const sd::LongType oStride2 = gradO.stridesOf()[2];
  const sd::LongType oStride3 = gradO.stridesOf()[3];
  const LongType kProd = kH * kW;

  const LongType totalBC = bS * iC;
  const LongType planeSize = iH * iW;
  if (totalBC <= 0 || planeSize <= 0) return;
  const LongType totalOps = totalBC * (oH * oW * std::max<LongType>(1, kProd) + planeSize);

  auto storePlane = [=](LongType b, LongType c, const AccT* planeData) {
    T* pGi = gI + b * gIStride0 + c * gIStride1;
    if (gIStride3 == 1 && gIStride2 == iW) {
      for (LongType idx = 0; idx < planeSize; ++idx) pGi[idx] = static_cast<T>(planeData[idx]);
    } else if (gIStride3 == 1) {
      for (LongType ih = 0; ih < iH; ++ih) {
        T* pRow = pGi + ih * gIStride2;
        const AccT* sRow = planeData + ih * iW;
        for (LongType iw = 0; iw < iW; ++iw) pRow[iw] = static_cast<T>(sRow[iw]);
      }
    } else {
      for (LongType ih = 0; ih < iH; ++ih) {
        T* pRow = pGi + ih * gIStride2;
        const AccT* sRow = planeData + ih * iW;
        for (LongType iw = 0; iw < iW; ++iw) pRow[iw * gIStride3] = static_cast<T>(sRow[iw]);
      }
    }
  };

  if (poolingMode == 0) {  // max
    pool2dBpRunSpinOrParallel_(totalBC, totalOps, [=](LongType start, LongType stop) {
      std::vector<AccT> plane(static_cast<size_t>(planeSize));
      AccT* planeData = plane.data();

      for (LongType bc = start; bc < stop; ++bc) {
        const LongType b = bc / iC;
        const LongType c = bc % iC;
        std::fill_n(planeData, planeSize, static_cast<AccT>(0));
        const T* pIn = in + b * iStride0 + c * iStride1;
        const T* pGo = gO + b * oStride0 + c * oStride1;

        for (LongType oh = 0; oh < oH; ++oh) {
          LongType hstart = oh * sH - pH;
          LongType hend = hstart + kHEff;
          if (hstart < 0) hstart += dH * ((-hstart + dH - 1) / dH);
          if (hend > iH) hend -= dH * ((hend - iH + dH - 1) / dH);
          if (helpers::poolWindowTaps(hstart, hend, dH) == 0) continue;

          const T* pGoRow = pGo + oh * oStride2;
          for (LongType ow = 0; ow < oW; ++ow) {
            LongType wstart = ow * sW - pW;
            LongType wend = wstart + kWEff;
            if (wstart < 0) wstart += dW * ((-wstart + dW - 1) / dW);
            if (wend > iW) wend -= dW * ((wend - iW + dW - 1) / dW);
            if (helpers::poolWindowTaps(wstart, wend, dW) == 0) continue;

            const T valO = pGoRow[ow * oStride3];
            helpers::WindowMaxFold<T> fold;
            for (sd::LongType kh = hstart; kh < hend; kh += dH) {
              const T* pInRow = pIn + kh * iStride2;
              const LongType planeRow = kh * iW;
              for (sd::LongType kw = wstart; kw < wend; kw += dW)
                fold.offer(pInRow[kw * iStride3], planeRow + kw);
            }
            planeData[fold.index] += static_cast<AccT>(valO);
          }
        }
        storePlane(b, c, planeData);
      }
    });
  }
  /*************************************************************************/
  else if (poolingMode == 1) {  // avg
    const AccT kProdAcc = static_cast<AccT>(kProd);
    pool2dBpRunSpinOrParallel_(totalBC, totalOps, [=](LongType start, LongType stop) {
      std::vector<AccT> plane(static_cast<size_t>(planeSize));
      AccT* planeData = plane.data();

      for (LongType bc = start; bc < stop; ++bc) {
        const LongType b = bc / iC;
        const LongType c = bc % iC;
        std::fill_n(planeData, planeSize, static_cast<AccT>(0));
        const T* pGo = gO + b * oStride0 + c * oStride1;

        for (LongType oh = 0; oh < oH; ++oh) {
          LongType hstart = oh * sH - pH;
          LongType hend = hstart + kHEff;
          if (hstart < 0) hstart += dH * ((-hstart + dH - 1) / dH);
          if (hend > iH) hend -= dH * ((hend - iH + dH - 1) / dH);
          const sd::LongType hTaps = helpers::poolWindowTaps(hstart, hend, dH);
          if (hTaps == 0) continue;

          const T* pGoRow = pGo + oh * oStride2;
          for (LongType ow = 0; ow < oW; ++ow) {
            LongType wstart = ow * sW - pW;
            LongType wend = wstart + kWEff;
            if (wstart < 0) wstart += dW * ((-wstart + dW - 1) / dW);
            if (wend > iW) wend -= dW * ((wend - iW + dW - 1) / dW);
            const sd::LongType wTaps = helpers::poolWindowTaps(wstart, wend, dW);
            if (wTaps == 0) continue;

            const sd::LongType taps = hTaps * wTaps;
            AccT addend = static_cast<AccT>(pGoRow[ow * oStride3]);
            if (extraParam0 == 0)  // Exclude padding
              addend /= static_cast<AccT>(taps);
            else if (extraParam0 == 1)  // Include padding
              addend /= kProdAcc;

            if (dW == 1) {
              for (sd::LongType ih = hstart; ih < hend; ih += dH) {
                AccT* pRow = planeData + ih * iW;
                for (sd::LongType iw = wstart; iw < wend; ++iw) pRow[iw] += addend;
              }
            } else {
              for (sd::LongType ih = hstart; ih < hend; ih += dH) {
                AccT* pRow = planeData + ih * iW;
                for (sd::LongType iw = wstart; iw < wend; iw += dW) pRow[iw] += addend;
              }
            }
          }
        }
        storePlane(b, c, planeData);
      }
    });
  }
  /*************************************************************************/
  else if (poolingMode == 2) {  // pnorm
    const AccT pAcc = static_cast<AccT>(extraParam0);
    const AccT pMinus1Acc = static_cast<AccT>(extraParam0 - 1);
    pool2dBpRunSpinOrParallel_(totalBC, totalOps, [=](LongType start, LongType stop) {
      std::vector<AccT> plane(static_cast<size_t>(planeSize));
      AccT* planeData = plane.data();

      for (LongType bc = start; bc < stop; ++bc) {
        const LongType b = bc / iC;
        const LongType c = bc % iC;
        std::fill_n(planeData, planeSize, static_cast<AccT>(0));
        const T* pIn = in + b * iStride0 + c * iStride1;
        const T* pGo = gO + b * oStride0 + c * oStride1;

        for (LongType oh = 0; oh < oH; ++oh) {
          LongType hstart = oh * sH - pH;
          LongType hend = hstart + kHEff;
          if (hstart < 0) hstart += dH * ((-hstart + dH - 1) / dH);
          if (hend > iH) hend -= dH * ((hend - iH + dH - 1) / dH);
          if (helpers::poolWindowTaps(hstart, hend, dH) == 0) continue;

          const T* pGoRow = pGo + oh * oStride2;
          for (LongType ow = 0; ow < oW; ++ow) {
            LongType wstart = ow * sW - pW;
            LongType wend = wstart + kWEff;
            if (wstart < 0) wstart += dW * ((-wstart + dW - 1) / dW);
            if (wend > iW) wend -= dW * ((wend - iW + dW - 1) / dW);
            if (helpers::poolWindowTaps(wstart, wend, dW) == 0) continue;

            AccT sum = static_cast<AccT>(0.f);
            for (sd::LongType kh = hstart; kh < hend; kh += dH) {
              const T* pInRow = pIn + kh * iStride2;
              for (sd::LongType kw = wstart; kw < wend; kw += dW)
                sum += sd::math::sd_pow<AccT, AccT, AccT>(
                    static_cast<AccT>(sd::math::sd_abs<T, T>(pInRow[kw * iStride3])), pAcc);
            }

            // Keep scale and tap contribution in AccT (e.g. f32 for HALF/BF16) and guard zero taps so
            // small-epsilon pnorm scales never overflow HALF to +Inf and turn (+Inf) * 0 into NaN.
            const AccT valO = static_cast<AccT>(pGoRow[ow * oStride3]) *
                              ConvolutionUtils::pnormPoolScale<AccT>(sum, extraParam0, epsilon);

            for (sd::LongType kh = hstart; kh < hend; kh += dH) {
              const T* pInRow = pIn + kh * iStride2;
              AccT* pRow = planeData + kh * iW;
              for (sd::LongType kw = wstart; kw < wend; kw += dW) {
                const T inVal = pInRow[kw * iStride3];
                if (inVal == static_cast<T>(0)) continue;
                const AccT absIn = static_cast<AccT>(sd::math::sd_abs<T, T>(inVal));
                pRow[kw] += valO * sd::math::sd_pow<AccT, AccT, AccT>(absIn, pMinus1Acc) *
                            static_cast<AccT>(sd::math::sd_sgn<T, T>(inVal));
              }
            }
          }
        }
        storePlane(b, c, planeData);
      }
    });
  } else {
    sd_printf(
        "ConvolutionUtils::pooling2dBP: pooling mode argument can take three values only: 0, 1, 2, but got %i instead "
        "!\n",
        poolingMode);
    THROW_EXCEPTION("Incorrect pooling2dBP mode");
  }
}

void ConvolutionUtils::pooling2dBP(sd::graph::Context& block, NDArray& input, NDArray& gradO,
                                   NDArray& gradI, const LongType kH, const LongType kW, const LongType sH, const LongType sW, const LongType pH,
                                   const LongType pW, const LongType dH, const LongType dW, const int poolingMode,
                                   const int extraParam0, const double epsilon) {
  BUILD_SINGLE_SELECTOR(input.dataType(), pooling2dBP_,
                        (block, input, gradO, gradI, kH, kW, sH, sW, pH, pW, dH, dW, poolingMode, extraParam0, epsilon),
                        SD_NUMERIC_TYPES);
}

}  // namespace ops
}  // namespace sd
