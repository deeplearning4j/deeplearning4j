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
#include <type_traits>

namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
template <typename T>
static void pooling3d_(sd::graph::Context& block, NDArray& input, NDArray& output, const LongType kD, const LongType kH,
                       const LongType kW, const LongType sD, const LongType sH, const LongType sW, const LongType pD, const LongType pH, const LongType pW,
                       const LongType dD, const LongType dH, const LongType dW, const LongType poolingMode, const int extraParam0) {
  // input is  [bS, iC, iD, iH, iW]
  // output is [bS, iC, oD, oH, oW]
  T* out = output.bufferAsT<T>();
  T* in = const_cast<NDArray&>(input).bufferAsT<T>();

  const int kDEff = kD + (kD - 1) * (dD - 1);
  const int kHEff = kH + (kH - 1) * (dH - 1);
  const int kWEff = kW + (kW - 1) * (dW - 1);

  const int bS = input.sizeAt(0);
  const int iC = input.sizeAt(1);
  const int iD = input.sizeAt(2);
  const int iH = input.sizeAt(3);
  const int iW = input.sizeAt(4);
  const int oC = output.sizeAt(1);
  const int oD = output.sizeAt(2);
  const int oH = output.sizeAt(3);
  const int oW = output.sizeAt(4);

  sd_debug("MKL-DNN is not used for pooling3d!\n", 0);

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
  const int kProd = kD * kH * kW;

  if (poolingMode == 0) {  // max
    auto func = PRAGMA_THREADS_FOR_3D {
      sd::LongType dstart, hstart, wstart, dend, hend, wend;
      T *pIn;

      for (int b = start_x; b < stop_x; b += inc_x) {
        for (int c = start_y; c < stop_y; c += inc_y) {
          for (int od = start_z; od < stop_z; od += inc_z) {
            for (int oh = 0; oh < oH; ++oh) {
              for (int ow = 0; ow < oW; ++ow) {
                pIn = in + b * iStride0 + c * iStride1;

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

                dstart *= iStride2;
                dend *= iStride2;
                hstart *= iStride3;
                hend *= iStride3;
                wstart *= iStride4;
                wend *= iStride4;

                // Pooling ADR 0181 rule 5: the first tap seeds the fold, the first NaN wins, a tie keeps the
                // first tap. An all-padding window offers no tap and pools to +0 (rule 1).
                helpers::WindowMaxFold<T> fold;
                sd::LongType tap = 0;

                for (sd::LongType kd = dstart; kd < dend; kd += iStep2)
                  for (sd::LongType kh = hstart; kh < hend; kh += iStep3)
                    for (sd::LongType kw = wstart; kw < wend; kw += iStep4) fold.offer(pIn[kd + kh + kw], tap++);

                out[b * oStride0 + c * oStride1 + od * oStride2 + oh * oStride3 + ow * oStride4] =
                    fold.empty() ? static_cast<T>(0.f) : fold.value;
              }
            }
          }
        }
      }
    };

    samediff::Threads::parallel_for(func, 0, bS, 1, 0, iC, 1, 0, oD, 1);
  }
  /*************************************************************************/
  else if (poolingMode == 1) {  // avg
    // maxpool3dnew's own selector now admits BOOL (max-over-bool is a well-defined logical OR
    // via WindowMaxFold's strict > above), but avgpool3d never declares BOOL support and
    // AggregateType<bool> intentionally stays bool, so an averaging division has no well-defined
    // meaning here. Reject rather than silently compute a meaningless value if ever reached.
    if constexpr (std::is_same<T, bool>::value) {
      THROW_EXCEPTION("ConvolutionUtils::pooling3d: AVG pooling does not support BOOL input");
    } else {
    using AccT = typename simdOps::AggregateType<T>::type;
    auto func = PRAGMA_THREADS_FOR_3D {
      sd::LongType dstart, hstart, wstart, dend, hend, wend;
      AccT sum;
      T *pIn;

      for (int b = start_x; b < stop_x; b += inc_x) {
        for (int c = start_y; c < stop_y; c += inc_y) {
          for (int od = start_z; od < stop_z; od += inc_z) {
            for (int oh = 0; oh < oH; ++oh) {
              for (int ow = 0; ow < oW; ++ow) {
                pIn = in + b * iStride0 + c * iStride1;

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

                // In-range taps per dimension (ADR 0181 rule 1), taken on the clamped, unscaled bounds; 0 when
                // the window lies in the padding.
                const sd::LongType dTaps = helpers::poolWindowTaps(dstart, dend, dD);
                const sd::LongType hTaps = helpers::poolWindowTaps(hstart, hend, dH);
                const sd::LongType wTaps = helpers::poolWindowTaps(wstart, wend, dW);

                dstart *= iStride2;
                dend *= iStride2;
                hstart *= iStride3;
                hend *= iStride3;
                wstart *= iStride4;
                wend *= iStride4;

                sum = static_cast<AccT>(0.);

                for (sd::LongType kd = dstart; kd < dend; kd += iStep2)
                  for (sd::LongType kh = hstart; kh < hend; kh += iStep3)
                    for (sd::LongType kw = wstart; kw < wend; kw += iStep4) sum += static_cast<AccT>(pIn[kd + kh + kw]);

                if (extraParam0 == 0) {  // Exclude padding
                  // taps == 0 is the empty sum: `sum` is still its +0 seed and is never divided (rule 1).
                  const sd::LongType taps = dTaps * hTaps * wTaps;  // Accounts for dilation
                  if (taps > 0) sum /= static_cast<AccT>(taps);
                } else if (extraParam0 == 1)  // Include padding
                  sum /= static_cast<AccT>(kProd);

                out[b * oStride0 + c * oStride1 + od * oStride2 + oh * oStride3 + ow * oStride4] = static_cast<T>(sum);
              }
            }
          }
        }
      }
    };

    samediff::Threads::parallel_for(func, 0, bS, 1, 0, iC, 1, 0, oD, 1);
    }
  }
  /*************************************************************************/
  else if (poolingMode == 2) {  // pnorm
    // Same reasoning as the AVG branch above: pnorm pooling never declares BOOL support and
    // has no well-defined meaning over bool (sd_pow/sd_abs assume a numeric domain), so reject
    // rather than silently compute a meaningless value if this branch is ever reached.
    if constexpr (std::is_same<T, bool>::value) {
      THROW_EXCEPTION("ConvolutionUtils::pooling3d: PNORM pooling does not support BOOL input");
    } else {
    using AccT = typename simdOps::AggregateType<T>::type;
    auto func = PRAGMA_THREADS_FOR_3D {
      sd::LongType dstart, hstart, wstart, dend, hend, wend;
      AccT sum;
      T *pIn;

      for (int b = start_x; b < stop_x; b += inc_x) {
        for (int c = start_y; c < stop_y; c += inc_y) {
          for (int od = start_z; od < stop_z; od += inc_z) {
            for (int oh = 0; oh < oH; ++oh) {
              for (int ow = 0; ow < oW; ++ow) {
                pIn = in + b * iStride0 + c * iStride1;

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

                dstart *= iStride2;
                dend *= iStride2;
                hstart *= iStride3;
                hend *= iStride3;
                wstart *= iStride4;
                wend *= iStride4;

                sum = static_cast<AccT>(0.);

                for (sd::LongType kd = dstart; kd < dend; kd += iStep2)
                  for (sd::LongType kh = hstart; kh < hend; kh += iStep3)
                    for (sd::LongType kw = wstart; kw < wend; kw += iStep4)
                      sum += sd::math::sd_pow<AccT, AccT, AccT>(static_cast<AccT>(sd::math::sd_abs<T,T>(pIn[kd + kh + kw])), static_cast<AccT>(extraParam0));

                sum = sd::math::sd_pow<AccT, AccT, AccT>(sum, static_cast<AccT>(1.f) / static_cast<AccT>(extraParam0));

                out[b * oStride0 + c * oStride1 + od * oStride2 + oh * oStride3 + ow * oStride4] = static_cast<T>(sum);
              }
            }
          }
        }
      }
    };

    samediff::Threads::parallel_for(func, 0, bS, 1, 0, iC, 1, 0, oD, 1);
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
