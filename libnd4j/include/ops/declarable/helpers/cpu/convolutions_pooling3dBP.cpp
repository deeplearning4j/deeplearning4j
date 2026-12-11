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
#include <stdexcept>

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
inline void pool3dBpRunSpinOrParallel_(LongType totalTasks, LongType totalOps, Fn&& fn) {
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

// Zero in-range taps in some dimension (helpers::poolWindowTaps, taken from the logical, unscaled bounds): the window lies
// entirely in the padding (pooling ADR 0181 rule 1), its forward value is +0, and it contributes no gradient.

//////////////////////////////////////////////////////////////////////////
template <typename T>
static void pooling3dBP_(sd::graph::Context& block, NDArray& input, NDArray& gradO, NDArray& gradI,
                         const LongType kD, const LongType kH, const LongType kW, const LongType sD, const LongType sH, const LongType sW,
                         const LongType pD, const LongType pH, const LongType pW, const LongType dD, const LongType dH, const LongType dW,
                         const int poolingMode, const int extraParam0, const double epsilon) {
  // input [bS, iC, iD, iH, iW]
  // gradI [bS, iC, iD, iH, iW] -> gradI is output in this function
  // gradO [bS, iC, oD, oH, oW]

  const T* in = const_cast<NDArray&>(input).bufferAsT<T>();
  const T* gO = const_cast<NDArray&>(gradO).bufferAsT<T>();
  T* gI = gradI.bufferAsT<T>();

  // Running sum per gradI element in AccT = AggregateType<T>, in a dense per-(b, c) plane folded in ascending
  // (od, oh, ow) order; one cast to T per element when the plane is stored through gradI's strides.
  using AccT = typename simdOps::AggregateType<T>::type;

  const LongType kDEff = kD + (kD - 1) * (dD - 1);
  const LongType kHEff = kH + (kH - 1) * (dH - 1);
  const LongType kWEff = kW + (kW - 1) * (dW - 1);

  const LongType bS = gradI.sizeAt(0);
  const LongType iC = gradI.sizeAt(1);
  const LongType iD = gradI.sizeAt(2);
  const LongType iH = gradI.sizeAt(3);
  const LongType iW = gradI.sizeAt(4);
  const LongType oD = gradO.sizeAt(2);
  const LongType oH = gradO.sizeAt(3);
  const LongType oW = gradO.sizeAt(4);
  const sd::LongType iHW = iH * iW;
  const sd::LongType planeSize = iD * iHW;

  const sd::LongType iStride0 = input.stridesOf()[0];
  const sd::LongType iStride1 = input.stridesOf()[1];
  const sd::LongType iStride2 = input.stridesOf()[2];
  const sd::LongType iStride3 = input.stridesOf()[3];
  const sd::LongType iStride4 = input.stridesOf()[4];
  const sd::LongType gIStride0 = gradI.stridesOf()[0];
  const sd::LongType gIStride1 = gradI.stridesOf()[1];
  const sd::LongType gIStride2 = gradI.stridesOf()[2];
  const sd::LongType gIStride3 = gradI.stridesOf()[3];
  const sd::LongType gIStride4 = gradI.stridesOf()[4];
  const sd::LongType oStride0 = gradO.stridesOf()[0];
  const sd::LongType oStride1 = gradO.stridesOf()[1];
  const sd::LongType oStride2 = gradO.stridesOf()[2];
  const sd::LongType oStride3 = gradO.stridesOf()[3];
  const sd::LongType oStride4 = gradO.stridesOf()[4];
  const LongType kProd = kD * kH * kW;

  const LongType totalBC = bS * iC;
  if (totalBC <= 0 || planeSize <= 0) return;
  const LongType totalOps = totalBC * (oD * oH * oW * std::max<LongType>(1, kProd) + planeSize);

  auto storePlane = [=](LongType b, LongType c, const AccT* planeData) {
    T* pGi = gI + b * gIStride0 + c * gIStride1;
    if (gIStride4 == 1 && gIStride3 == iW && gIStride2 == iHW) {
      for (LongType idx = 0; idx < planeSize; ++idx) pGi[idx] = static_cast<T>(planeData[idx]);
    } else if (gIStride4 == 1) {
      for (LongType id = 0; id < iD; ++id) {
        T* pGiD = pGi + id * gIStride2;
        const AccT* sD = planeData + id * iHW;
        for (LongType ih = 0; ih < iH; ++ih) {
          T* pGiH = pGiD + ih * gIStride3;
          const AccT* sH = sD + ih * iW;
          for (LongType iw = 0; iw < iW; ++iw) pGiH[iw] = static_cast<T>(sH[iw]);
        }
      }
    } else {
      for (LongType id = 0; id < iD; ++id) {
        T* pGiD = pGi + id * gIStride2;
        const AccT* sD = planeData + id * iHW;
        for (LongType ih = 0; ih < iH; ++ih) {
          T* pGiH = pGiD + ih * gIStride3;
          const AccT* sH = sD + ih * iW;
          for (LongType iw = 0; iw < iW; ++iw) pGiH[iw * gIStride4] = static_cast<T>(sH[iw]);
        }
      }
    }
  };

  if (poolingMode == 0) {  // max
    pool3dBpRunSpinOrParallel_(totalBC, totalOps, [=](LongType start, LongType stop) {
      std::vector<AccT> plane(static_cast<size_t>(planeSize));
      AccT* planeData = plane.data();

      for (LongType bc = start; bc < stop; ++bc) {
        const LongType b = bc / iC;
        const LongType c = bc % iC;
        std::fill_n(planeData, planeSize, static_cast<AccT>(0));
        const T* pIn = in + b * iStride0 + c * iStride1;
        const T* pGo = gO + b * oStride0 + c * oStride1;

        for (LongType od = 0; od < oD; ++od) {
          LongType dstart = od * sD - pD;
          LongType dend = dstart + kDEff;
          if (dstart < 0) dstart += dD * ((-dstart + dD - 1) / dD);
          if (dend > iD) dend -= dD * ((dend - iD + dD - 1) / dD);
          if (helpers::poolWindowTaps(dstart, dend, dD) == 0) continue;

          const T* pGoD = pGo + od * oStride2;
          for (LongType oh = 0; oh < oH; ++oh) {
            LongType hstart = oh * sH - pH;
            LongType hend = hstart + kHEff;
            if (hstart < 0) hstart += dH * ((-hstart + dH - 1) / dH);
            if (hend > iH) hend -= dH * ((hend - iH + dH - 1) / dH);
            if (helpers::poolWindowTaps(hstart, hend, dH) == 0) continue;

            const T* pGoH = pGoD + oh * oStride3;
            for (LongType ow = 0; ow < oW; ++ow) {
              LongType wstart = ow * sW - pW;
              LongType wend = wstart + kWEff;
              if (wstart < 0) wstart += dW * ((-wstart + dW - 1) / dW);
              if (wend > iW) wend -= dW * ((wend - iW + dW - 1) / dW);
              if (helpers::poolWindowTaps(wstart, wend, dW) == 0) continue;

              const T valO = pGoH[ow * oStride4];
              helpers::WindowMaxFold<T> fold;
              for (sd::LongType kd = dstart; kd < dend; kd += dD) {
                const T* pInD = pIn + kd * iStride2;
                const LongType pDIdx = kd * iHW;
                for (sd::LongType kh = hstart; kh < hend; kh += dH) {
                  const T* pInH = pInD + kh * iStride3;
                  const LongType pHIdx = pDIdx + kh * iW;
                  for (sd::LongType kw = wstart; kw < wend; kw += dW)
                    fold.offer(pInH[kw * iStride4], pHIdx + kw);
                }
              }
              planeData[fold.index] += static_cast<AccT>(valO);
            }
          }
        }
        storePlane(b, c, planeData);
      }
    });
  }
  /*************************************************************************/
  else if (poolingMode == 1) {  // avg
    const AccT kProdAcc = static_cast<AccT>(kProd);
    pool3dBpRunSpinOrParallel_(totalBC, totalOps, [=](LongType start, LongType stop) {
      std::vector<AccT> plane(static_cast<size_t>(planeSize));
      AccT* planeData = plane.data();

      for (LongType bc = start; bc < stop; ++bc) {
        const LongType b = bc / iC;
        const LongType c = bc % iC;
        std::fill_n(planeData, planeSize, static_cast<AccT>(0));
        const T* pGo = gO + b * oStride0 + c * oStride1;

        for (LongType od = 0; od < oD; ++od) {
          LongType dstart = od * sD - pD;
          LongType dend = dstart + kDEff;
          if (dstart < 0) dstart += dD * ((-dstart + dD - 1) / dD);
          if (dend > iD) dend -= dD * ((dend - iD + dD - 1) / dD);
          const sd::LongType dTaps = helpers::poolWindowTaps(dstart, dend, dD);
          if (dTaps == 0) continue;

          const T* pGoD = pGo + od * oStride2;
          for (LongType oh = 0; oh < oH; ++oh) {
            LongType hstart = oh * sH - pH;
            LongType hend = hstart + kHEff;
            if (hstart < 0) hstart += dH * ((-hstart + dH - 1) / dH);
            if (hend > iH) hend -= dH * ((hend - iH + dH - 1) / dH);
            const sd::LongType hTaps = helpers::poolWindowTaps(hstart, hend, dH);
            if (hTaps == 0) continue;
            const sd::LongType dhTaps = dTaps * hTaps;

            const T* pGoH = pGoD + oh * oStride3;
            for (LongType ow = 0; ow < oW; ++ow) {
              LongType wstart = ow * sW - pW;
              LongType wend = wstart + kWEff;
              if (wstart < 0) wstart += dW * ((-wstart + dW - 1) / dW);
              if (wend > iW) wend -= dW * ((wend - iW + dW - 1) / dW);
              const sd::LongType wTaps = helpers::poolWindowTaps(wstart, wend, dW);
              if (wTaps == 0) continue;

              const sd::LongType taps = dhTaps * wTaps;
              AccT addend = static_cast<AccT>(pGoH[ow * oStride4]);
              if (extraParam0 == 0)  // Exclude padding
                addend /= static_cast<AccT>(taps);
              else if (extraParam0 == 1)  // Include padding
                addend /= kProdAcc;

              if (dW == 1) {
                for (sd::LongType id = dstart; id < dend; id += dD) {
                  AccT* pDPlane = planeData + id * iHW;
                  for (sd::LongType ih = hstart; ih < hend; ih += dH) {
                    AccT* pRow = pDPlane + ih * iW;
                    for (sd::LongType iw = wstart; iw < wend; ++iw) pRow[iw] += addend;
                  }
                }
              } else {
                for (sd::LongType id = dstart; id < dend; id += dD) {
                  AccT* pDPlane = planeData + id * iHW;
                  for (sd::LongType ih = hstart; ih < hend; ih += dH) {
                    AccT* pRow = pDPlane + ih * iW;
                    for (sd::LongType iw = wstart; iw < wend; iw += dW) pRow[iw] += addend;
                  }
                }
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
    pool3dBpRunSpinOrParallel_(totalBC, totalOps, [=](LongType start, LongType stop) {
      std::vector<AccT> plane(static_cast<size_t>(planeSize));
      AccT* planeData = plane.data();

      for (LongType bc = start; bc < stop; ++bc) {
        const LongType b = bc / iC;
        const LongType c = bc % iC;
        std::fill_n(planeData, planeSize, static_cast<AccT>(0));
        const T* pIn = in + b * iStride0 + c * iStride1;
        const T* pGo = gO + b * oStride0 + c * oStride1;

        for (LongType od = 0; od < oD; ++od) {
          LongType dstart = od * sD - pD;
          LongType dend = dstart + kDEff;
          if (dstart < 0) dstart += dD * ((-dstart + dD - 1) / dD);
          if (dend > iD) dend -= dD * ((dend - iD + dD - 1) / dD);
          if (helpers::poolWindowTaps(dstart, dend, dD) == 0) continue;

          const T* pGoD = pGo + od * oStride2;
          for (LongType oh = 0; oh < oH; ++oh) {
            LongType hstart = oh * sH - pH;
            LongType hend = hstart + kHEff;
            if (hstart < 0) hstart += dH * ((-hstart + dH - 1) / dH);
            if (hend > iH) hend -= dH * ((hend - iH + dH - 1) / dH);
            if (helpers::poolWindowTaps(hstart, hend, dH) == 0) continue;

            const T* pGoH = pGoD + oh * oStride3;
            for (LongType ow = 0; ow < oW; ++ow) {
              LongType wstart = ow * sW - pW;
              LongType wend = wstart + kWEff;
              if (wstart < 0) wstart += dW * ((-wstart + dW - 1) / dW);
              if (wend > iW) wend -= dW * ((wend - iW + dW - 1) / dW);
              if (helpers::poolWindowTaps(wstart, wend, dW) == 0) continue;

              AccT sum = static_cast<AccT>(0.);
              for (sd::LongType kd = dstart; kd < dend; kd += dD) {
                const T* pInD = pIn + kd * iStride2;
                for (sd::LongType kh = hstart; kh < hend; kh += dH) {
                  const T* pInH = pInD + kh * iStride3;
                  for (sd::LongType kw = wstart; kw < wend; kw += dW)
                    sum += sd::math::sd_pow<AccT, AccT, AccT>(
                        static_cast<AccT>(sd::math::sd_abs<T, T>(pInH[kw * iStride4])), pAcc);
                }
              }

              const AccT valO = static_cast<AccT>(pGoH[ow * oStride4]) *
                                ConvolutionUtils::pnormPoolScale<AccT>(sum, extraParam0, epsilon);
              const AccT pMinus1Acc = static_cast<AccT>(extraParam0 - 1);

              for (sd::LongType kd = dstart; kd < dend; kd += dD) {
                const T* pInD = pIn + kd * iStride2;
                AccT* pDPlane = planeData + kd * iHW;
                for (sd::LongType kh = hstart; kh < hend; kh += dH) {
                  const T* pInH = pInD + kh * iStride3;
                  AccT* pRow = pDPlane + kh * iW;
                  for (sd::LongType kw = wstart; kw < wend; kw += dW) {
                    const T inVal = pInH[kw * iStride4];
                    if (inVal == static_cast<T>(0)) continue;
                    const AccT absIn = static_cast<AccT>(sd::math::sd_abs<T, T>(inVal));
                    pRow[kw] += valO * sd::math::sd_pow<AccT, AccT, AccT>(absIn, pMinus1Acc) *
                                static_cast<AccT>(sd::math::sd_sgn<T, T>(inVal));
                  }
                }
              }
            }
          }
        }
        storePlane(b, c, planeData);
      }
    });
  } else {
    char errorMsg[512];
    snprintf(errorMsg, sizeof(errorMsg),
        "ConvolutionUtils::pooling3dBP: pooling mode argument can take three values only: 0, 1, 2, but got %i instead!",
        poolingMode);
    THROW_EXCEPTION(errorMsg);
  }
}

void ConvolutionUtils::pooling3dBP(sd::graph::Context& block, NDArray& input, NDArray& gradO,
                                   NDArray& gradI, const LongType kD, const LongType kH, const LongType kW, const LongType sD, const LongType sH,
                                   const LongType sW, const LongType pD, const LongType pH, const LongType pW, const LongType dD, const LongType dH,
                                   const LongType dW, const int poolingMode, const int extraParam0, const double epsilon) {
  BUILD_SINGLE_SELECTOR(
      input.dataType(), pooling3dBP_,
      (block, input, gradO, gradI, kD, kH, kW, sD, sH, sW, pD, pH, pW, dD, dH, dW, poolingMode, extraParam0, epsilon),
      SD_NUMERIC_TYPES);
}
}  // namespace ops
}  // namespace sd
