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
#include <stdexcept>

#include <algorithm>
#include <vector>

namespace sd {
namespace ops {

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

  // initial zeroing of gradI
  gradI.nullify();

  T* in = const_cast<NDArray&>(input).bufferAsT<T>();
  T* gO = const_cast<NDArray&>(gradO).bufferAsT<T>();
  T* gI = gradI.bufferAsT<T>();

  // Running sum per gradI element in AccT = AggregateType<T>, in a dense per-(b, c) plane folded in ascending
  // (od, oh, ow) order; one cast to T per element when the plane is stored through gradI's strides.
  using AccT = typename simdOps::AggregateType<T>::type;

  const int kDEff = kD + (kD - 1) * (dD - 1);
  const int kHEff = kH + (kH - 1) * (dH - 1);
  const int kWEff = kW + (kW - 1) * (dW - 1);

  const int bS = gradI.sizeAt(0);
  const int iC = gradI.sizeAt(1);
  const int iD = gradI.sizeAt(2);
  const int iH = gradI.sizeAt(3);
  const int iW = gradI.sizeAt(4);
  const int oC = gradO.sizeAt(1);
  const int oD = gradO.sizeAt(2);
  const int oH = gradO.sizeAt(3);
  const int oW = gradO.sizeAt(4);
  const sd::LongType iHW = static_cast<sd::LongType>(iH) * iW;

  sd_debug("MKL-DNN is not used for pooling3d_bp!\n", 0);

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
  const int kProd = kD * kH * kW;

  if (poolingMode == 0) {  // max
    auto func = PRAGMA_THREADS_FOR_2D {
      sd::LongType dstart, hstart, wstart, dend, hend, wend;
      T valO, *pIn;

      std::vector<AccT> plane(static_cast<size_t>(iD) * static_cast<size_t>(iHW));

      for (int b = start_x; b < stop_x; b++) {
        for (int c = start_y; c < stop_y; c++) {
          std::fill(plane.begin(), plane.end(), static_cast<AccT>(0));
          pIn = in + b * iStride0 + c * iStride1;

          for (int od = 0; od < oD; od++) {
            for (int oh = 0; oh < oH; ++oh) {
              for (int ow = 0; ow < oW; ++ow) {
                dstart = od * sD - pD;
                hstart = oh * sH - pH;
                wstart = ow * sW - pW;
                dend = dstart + kDEff;
                hend = hstart + kHEff;
                wend = wstart + kWEff;

                if (dstart < 0) dstart += dD * ((-dstart + dD - 1) / dD);
                if (hstart < 0) hstart += dH * ((-hstart + dH - 1) / dH);
                if (wstart < 0) wstart += dW * ((-wstart + dW - 1) / dW);
                if (dend > iD) dend -= dD * ((dend - iD + dD - 1) / dD);
                if (hend > iH) hend -= dH * ((hend - iH + dH - 1) / dH);
                if (wend > iW) wend -= dW * ((wend - iW + dW - 1) / dW);

                // window entirely in the padding: no in-range tap, no gradient
                if (helpers::poolWindowTaps(dstart, dend, dD) * helpers::poolWindowTaps(hstart, hend, dH) *
                        helpers::poolWindowTaps(wstart, wend, dW) ==
                    0)
                  continue;

                valO = gO[b * oStride0 + c * oStride1 + od * oStride2 + oh * oStride3 + ow * oStride4];

                // ADR 0181 rule 5, the same WindowMaxFold the forward uses (so forward and backward agree on the
                // winner): the first in-range tap seeds the fold, the first NaN wins, a tie keeps the first tap.
                // The tap identifier is the dense plane index of the tap, so the winner addresses the plane directly.
                helpers::WindowMaxFold<T> fold;
                for (sd::LongType kd = dstart; kd < dend; kd += dD)
                  for (sd::LongType kh = hstart; kh < hend; kh += dH)
                    for (sd::LongType kw = wstart; kw < wend; kw += dW)
                      fold.offer(pIn[kd * iStride2 + kh * iStride3 + kw * iStride4], kd * iHW + kh * iW + kw);

                plane[fold.index] += static_cast<AccT>(valO);
              }
            }
          }

          for (sd::LongType id = 0; id < iD; ++id)
            for (sd::LongType ih = 0; ih < iH; ++ih)
              for (sd::LongType iw = 0; iw < iW; ++iw)
                gI[b * gIStride0 + c * gIStride1 + id * gIStride2 + ih * gIStride3 + iw * gIStride4] =
                    static_cast<T>(plane[id * iHW + ih * iW + iw]);
        }
      }
    };

    samediff::Threads::parallel_for(func, 0, bS, 1, 0, iC, 1);
  }
  /*************************************************************************/
  else if (poolingMode == 1) {  // avg
    auto func = PRAGMA_THREADS_FOR_2D {
      sd::LongType dstart, hstart, wstart, dend, hend, wend;
      T valO;

      std::vector<AccT> plane(static_cast<size_t>(iD) * static_cast<size_t>(iHW));

      for (int b = start_x; b < stop_x; b++) {
        for (int c = start_y; c < stop_y; c++) {
          std::fill(plane.begin(), plane.end(), static_cast<AccT>(0));

          for (int od = 0; od < oD; od++) {
            for (int oh = 0; oh < oH; ++oh) {
              for (int ow = 0; ow < oW; ++ow) {
                dstart = od * sD - pD;
                hstart = oh * sH - pH;
                wstart = ow * sW - pW;
                dend = dstart + kDEff;
                hend = hstart + kHEff;
                wend = wstart + kWEff;

                if (dstart < 0) dstart += dD * ((-dstart + dD - 1) / dD);
                if (hstart < 0) hstart += dH * ((-hstart + dH - 1) / dH);
                if (wstart < 0) wstart += dW * ((-wstart + dW - 1) / dW);
                if (dend > iD) dend -= dD * ((dend - iD + dD - 1) / dD);
                if (hend > iH) hend -= dH * ((hend - iH + dH - 1) / dH);
                if (wend > iW) wend -= dW * ((wend - iW + dW - 1) / dW);

                const sd::LongType taps = helpers::poolWindowTaps(dstart, dend, dD) *
                                          helpers::poolWindowTaps(hstart, hend, dH) *
                                          helpers::poolWindowTaps(wstart, wend, dW);
                // window entirely in the padding: no in-range tap, no gradient (and never gradO / 0)
                if (taps == 0) continue;

                valO = gO[b * oStride0 + c * oStride1 + od * oStride2 + oh * oStride3 + ow * oStride4];

                AccT addend = static_cast<AccT>(valO);
                if (extraParam0 == 0)  // Exclude padding
                  addend /= static_cast<AccT>(taps);
                else if (extraParam0 == 1)  // Include padding
                  addend /= static_cast<AccT>(kProd);

                for (sd::LongType id = dstart; id < dend; id += dD)
                  for (sd::LongType ih = hstart; ih < hend; ih += dH)
                    for (sd::LongType iw = wstart; iw < wend; iw += dW) plane[id * iHW + ih * iW + iw] += addend;
              }
            }
          }

          for (sd::LongType id = 0; id < iD; ++id)
            for (sd::LongType ih = 0; ih < iH; ++ih)
              for (sd::LongType iw = 0; iw < iW; ++iw)
                gI[b * gIStride0 + c * gIStride1 + id * gIStride2 + ih * gIStride3 + iw * gIStride4] =
                    static_cast<T>(plane[id * iHW + ih * iW + iw]);
        }
      }
    };

    samediff::Threads::parallel_for(func, 0, bS, 1, 0, iC, 1);
  }
  /*************************************************************************/
  else if (poolingMode == 2) {  // pnorm
    auto func = PRAGMA_THREADS_FOR_2D {
      sd::LongType dstart, hstart, wstart, dend, hend, wend;
      AccT sum;
      T valO, *pIn;

      std::vector<AccT> plane(static_cast<size_t>(iD) * static_cast<size_t>(iHW));

      for (int b = start_x; b < stop_x; b++) {
        for (int c = start_y; c < stop_y; c++) {
          std::fill(plane.begin(), plane.end(), static_cast<AccT>(0));
          pIn = in + b * iStride0 + c * iStride1;

          for (int od = 0; od < oD; od++) {
            for (int oh = 0; oh < oH; ++oh) {
              for (int ow = 0; ow < oW; ++ow) {
                dstart = od * sD - pD;
                hstart = oh * sH - pH;
                wstart = ow * sW - pW;
                dend = dstart + kDEff;
                hend = hstart + kHEff;
                wend = wstart + kWEff;

                if (dstart < 0) dstart += dD * ((-dstart + dD - 1) / dD);
                if (hstart < 0) hstart += dH * ((-hstart + dH - 1) / dH);
                if (wstart < 0) wstart += dW * ((-wstart + dW - 1) / dW);
                if (dend > iD) dend -= dD * ((dend - iD + dD - 1) / dD);
                if (hend > iH) hend -= dH * ((hend - iH + dH - 1) / dH);
                if (wend > iW) wend -= dW * ((wend - iW + dW - 1) / dW);

                // window entirely in the padding: no in-range tap, no gradient
                if (helpers::poolWindowTaps(dstart, dend, dD) * helpers::poolWindowTaps(hstart, hend, dH) *
                        helpers::poolWindowTaps(wstart, wend, dW) ==
                    0)
                  continue;

                sum = static_cast<AccT>(0.);
                valO = gO[b * oStride0 + c * oStride1 + od * oStride2 + oh * oStride3 + ow * oStride4];

                for (sd::LongType kd = dstart; kd < dend; kd += dD)
                  for (sd::LongType kh = hstart; kh < hend; kh += dH)
                    for (sd::LongType kw = wstart; kw < wend; kw += dW)
                      sum += sd::math::sd_pow<AccT, AccT, AccT>(
                          static_cast<AccT>(sd::math::sd_abs<T, T>(pIn[kd * iStride2 + kh * iStride3 + kw * iStride4])),
                          static_cast<AccT>(extraParam0));

                valO *= static_cast<T>(ConvolutionUtils::pnormPoolScale<AccT>(sum, extraParam0, epsilon));

                for (sd::LongType kd = dstart; kd < dend; kd += dD)
                  for (sd::LongType kh = hstart; kh < hend; kh += dH)
                    for (sd::LongType kw = wstart; kw < wend; kw += dW) {
                      const T inVal = pIn[kd * iStride2 + kh * iStride3 + kw * iStride4];
                      plane[kd * iHW + kh * iW + kw] += static_cast<AccT>(
                          valO *
                          sd::math::sd_pow<T, T, T>(sd::math::sd_abs<T, T>(inVal),
                                                    static_cast<T>(extraParam0) - static_cast<T>(1.f)) *
                          sd::math::sd_sgn<T, T>(inVal));
                    }
              }
            }
          }

          for (sd::LongType id = 0; id < iD; ++id)
            for (sd::LongType ih = 0; ih < iH; ++ih)
              for (sd::LongType iw = 0; iw < iW; ++iw)
                gI[b * gIStride0 + c * gIStride1 + id * gIStride2 + ih * gIStride3 + iw * gIStride4] =
                    static_cast<T>(plane[id * iHW + ih * iW + iw]);
        }
      }
    };

    samediff::Threads::parallel_for(func, 0, bS, 1, 0, iC, 1);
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
