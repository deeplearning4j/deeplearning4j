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

#include <algorithm>
#include <vector>

namespace sd {
namespace ops {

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

  // initial zeroing of gradI
  gradI.nullify();

  T* in = const_cast<NDArray&>(input).bufferAsT<T>();
  T* gO = const_cast<NDArray&>(gradO).bufferAsT<T>();
  T* gI = gradI.bufferAsT<T>();

  // A gradI element can receive several window contributions. The running sum is held in AccT = AggregateType<T>
  // (float for HALF/BFLOAT16, a 32-bit integer for the 8/16-bit integer types, T otherwise) in a dense per-(b, c)
  // plane, folded in ascending (oh, ow) order, and cast to T once when the plane is stored through gradI's strides.
  using AccT = typename simdOps::AggregateType<T>::type;

  const int kHEff = kH + (kH - 1) * (dH - 1);
  const int kWEff = kW + (kW - 1) * (dW - 1);

  const int bS = gradI.sizeAt(0);
  const int iC = gradI.sizeAt(1);
  const int iH = gradI.sizeAt(2);
  const int iW = gradI.sizeAt(3);
  const int oC = gradO.sizeAt(1);
  const int oH = gradO.sizeAt(2);
  const int oW = gradO.sizeAt(3);

  // sd_debug("MKL-DNN is not used for pooling2d_bp!\n", 0);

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
  const int kProd = kH * kW;

  if (poolingMode == 0) {  // max
    auto func = PRAGMA_THREADS_FOR_2D {
      sd::LongType hstart, wstart, hend, wend;
      T valO, *pIn;

      // dense [iH, iW] accumulation plane of one (b, c) pair, allocated once per invocation of this lambda
      std::vector<AccT> plane(static_cast<size_t>(iH) * static_cast<size_t>(iW));

      for (int b = start_x; b < stop_x; b += inc_x) {
        for (int c = start_y; c < stop_y; c += inc_y) {
          std::fill(plane.begin(), plane.end(), static_cast<AccT>(0));
          pIn = in + b * iStride0 + c * iStride1;

          for (int oh = 0; oh < oH; ++oh) {
            for (int ow = 0; ow < oW; ++ow) {
              hstart = oh * sH - pH;
              wstart = ow * sW - pW;
              hend = hstart + kHEff;
              wend = wstart + kWEff;

              if (hstart < 0) hstart += dH * ((-hstart + dH - 1) / dH);
              if (wstart < 0) wstart += dW * ((-wstart + dW - 1) / dW);
              if (hend > iH) hend -= dH * ((hend - iH + dH - 1) / dH);
              if (wend > iW) wend -= dW * ((wend - iW + dW - 1) / dW);

              // window entirely in the padding: no in-range tap, no gradient
              if (helpers::poolWindowTaps(hstart, hend, dH) * helpers::poolWindowTaps(wstart, wend, dW) == 0) continue;

              valO = gO[b * oStride0 + c * oStride1 + oh * oStride2 + ow * oStride3];

              // ADR 0181 rule 5, the same WindowMaxFold the forward uses (so forward and backward agree on the
              // winner): the first in-range tap seeds the fold, the first NaN wins, a tie keeps the first tap.
              // The tap identifier is the dense plane index of the tap, so the winner addresses the plane directly.
              // The ascending (kh, kw) scan goes through the input's own strides.
              helpers::WindowMaxFold<T> fold;
              for (sd::LongType kh = hstart; kh < hend; kh += dH)
                for (sd::LongType kw = wstart; kw < wend; kw += dW)
                  fold.offer(pIn[kh * iStride2 + kw * iStride3], kh * iW + kw);

              plane[fold.index] += static_cast<AccT>(valO);
            }
          }

          // one cast to T per gradI element, through gradI's own strides
          for (sd::LongType ih = 0; ih < iH; ++ih)
            for (sd::LongType iw = 0; iw < iW; ++iw)
              gI[b * gIStride0 + c * gIStride1 + ih * gIStride2 + iw * gIStride3] = static_cast<T>(plane[ih * iW + iw]);
        }
      }
    };

    samediff::Threads::parallel_for(func, 0, bS, 1, 0, iC, 1);
  }
  /*************************************************************************/
  else if (poolingMode == 1) {  // avg
    auto func = PRAGMA_THREADS_FOR_2D {
      sd::LongType hstart, wstart, hend, wend;
      T valO;

      std::vector<AccT> plane(static_cast<size_t>(iH) * static_cast<size_t>(iW));

      for (int b = start_x; b < stop_x; b += inc_x) {
        for (int c = start_y; c < stop_y; c += inc_y) {
          std::fill(plane.begin(), plane.end(), static_cast<AccT>(0));

          for (int oh = 0; oh < oH; ++oh) {
            for (int ow = 0; ow < oW; ++ow) {
              hstart = oh * sH - pH;
              wstart = ow * sW - pW;
              hend = hstart + kHEff;
              wend = wstart + kWEff;

              if (hstart < 0) hstart += dH * ((-hstart + dH - 1) / dH);
              if (wstart < 0) wstart += dW * ((-wstart + dW - 1) / dW);
              if (hend > iH) hend -= dH * ((hend - iH + dH - 1) / dH);
              if (wend > iW) wend -= dW * ((wend - iW + dW - 1) / dW);

              const sd::LongType taps = helpers::poolWindowTaps(hstart, hend, dH) * helpers::poolWindowTaps(wstart, wend, dW);
              // window entirely in the padding: no in-range tap, no gradient (and never gradO / 0)
              if (taps == 0) continue;

              valO = gO[b * oStride0 + c * oStride1 + oh * oStride2 + ow * oStride3];

              // addend in AccT: AccT(gradO) / AccT(divisor); the divisor is the exact integer the forward divides by
              // (exclude-pad: in-range taps; include-pad: kProd). extraParam0 outside {0, 1}: no division.
              AccT addend = static_cast<AccT>(valO);
              if ((int)extraParam0 == 0)  // Exclude padding
                addend /= static_cast<AccT>(taps);
              else if ((int)extraParam0 == 1)  // Include padding
                addend /= static_cast<AccT>(kProd);

              for (sd::LongType ih = hstart; ih < hend; ih += dH)
                for (sd::LongType iw = wstart; iw < wend; iw += dW) plane[ih * iW + iw] += addend;
            }
          }

          for (sd::LongType ih = 0; ih < iH; ++ih)
            for (sd::LongType iw = 0; iw < iW; ++iw)
              gI[b * gIStride0 + c * gIStride1 + ih * gIStride2 + iw * gIStride3] = static_cast<T>(plane[ih * iW + iw]);
        }
      }
    };

    samediff::Threads::parallel_for(func, 0, bS, 1, 0, iC, 1);
  }
  /*************************************************************************/
  else if (poolingMode == 2) {  // pnorm
    auto func = PRAGMA_THREADS_FOR_2D {
      sd::LongType hstart, wstart, hend, wend;
      AccT sum;
      T valO, *pIn;

      std::vector<AccT> plane(static_cast<size_t>(iH) * static_cast<size_t>(iW));

      for (int b = start_x; b < stop_x; b += inc_x) {
        for (int c = start_y; c < stop_y; c += inc_y) {
          std::fill(plane.begin(), plane.end(), static_cast<AccT>(0));
          pIn = in + b * iStride0 + c * iStride1;

          for (int oh = 0; oh < oH; ++oh) {
            for (int ow = 0; ow < oW; ++ow) {
              hstart = oh * sH - pH;
              wstart = ow * sW - pW;
              hend = hstart + kHEff;
              wend = wstart + kWEff;

              if (hstart < 0) hstart += dH * ((-hstart + dH - 1) / dH);
              if (wstart < 0) wstart += dW * ((-wstart + dW - 1) / dW);
              if (hend > iH) hend -= dH * ((hend - iH + dH - 1) / dH);
              if (wend > iW) wend -= dW * ((wend - iW + dW - 1) / dW);

              // window entirely in the padding: no in-range tap, no gradient
              if (helpers::poolWindowTaps(hstart, hend, dH) * helpers::poolWindowTaps(wstart, wend, dW) == 0) continue;

              sum = static_cast<AccT>(0.f);
              valO = gO[b * oStride0 + c * oStride1 + oh * oStride2 + ow * oStride3];

              for (sd::LongType kh = hstart; kh < hend; kh += dH)
                for (sd::LongType kw = wstart; kw < wend; kw += dW)
                  sum += sd::math::sd_pow<AccT, AccT, AccT>(
                      static_cast<AccT>(sd::math::sd_abs<T, T>(pIn[kh * iStride2 + kw * iStride3])),
                      static_cast<AccT>(extraParam0));

              valO *= static_cast<T>(ConvolutionUtils::pnormPoolScale<AccT>(sum, extraParam0, epsilon));

              // per-tap addend stays in T (ruling covers avg only; bp-avg §2.1); only the running sum is AccT
              for (sd::LongType kh = hstart; kh < hend; kh += dH)
                for (sd::LongType kw = wstart; kw < wend; kw += dW) {
                  const T inVal = pIn[kh * iStride2 + kw * iStride3];
                  plane[kh * iW + kw] += static_cast<AccT>(
                      valO *
                      sd::math::sd_pow<T, T, T>(sd::math::sd_abs<T, T>(inVal),
                                                static_cast<T>(extraParam0) - static_cast<T>(1.f)) *
                      sd::math::sd_sgn<T, T>(inVal));
                }
            }
          }

          for (sd::LongType ih = 0; ih < iH; ++ih)
            for (sd::LongType iw = 0; iw < iW; ++iw)
              gI[b * gIStride0 + c * gIStride1 + ih * gIStride2 + iw * gIStride3] = static_cast<T>(plane[ih * iW + iw]);
        }
      }
    };

    samediff::Threads::parallel_for(func, 0, bS, 1, 0, iC, 1);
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
