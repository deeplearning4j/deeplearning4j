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
#include <type_traits>
namespace sd {
namespace ops {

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

  if (poolingMode == 0) {  // max
    auto func = PRAGMA_THREADS_FOR_2D {
      sd::LongType hstart, wstart, hend, wend;
      T* pIn;

      for (int b = start_x; b < stop_x; b += inc_x) {
        for (int c = start_y; c < stop_y; c += inc_y) {
          for (int oh = 0; oh < oH; ++oh) {
            for (int ow = 0; ow < oW; ++ow) {
              pIn = in + b * iStride0 + c * iStride1;

              hstart = oh * sH - pH;
              wstart = ow * sW - pW;
              hend = hstart + kHEff;
              wend = wstart + kWEff;

              if (hstart < 0)
                hstart += dH * ((-hstart + dH - 1) / dH);
              if (wstart < 0)
                wstart += dW * ((-wstart + dW - 1) / dW);
              if (hend > iH)
                hend -= dH * ((hend - iH + dH - 1) / dH);
              if (wend > iW)
                wend -= dW * ((wend - iW + dW - 1) / dW);

              hstart *= iStride2;
              hend *= iStride2;
              wstart *= iStride3;
              wend *= iStride3;

              // Pooling ADR 0181 rule 5: the first tap seeds the fold, the first NaN wins, a tie keeps the first
              // tap. An all-padding window offers no tap and pools to +0 (rule 1).
              helpers::WindowMaxFold<T> fold;
              sd::LongType tap = 0;

              for (sd::LongType kh = hstart; kh < hend; kh += iStep2)
                for (sd::LongType kw = wstart; kw < wend; kw += iStep3)
                  fold.offer(pIn[kh + kw], tap++);
              out[b * oStride0 + c * oStride1 + oh * oStride2 + ow * oStride3] =
                  fold.empty() ? static_cast<T>(0.f) : fold.value;
            }
          }
        }
      }
    };

    samediff::Threads::parallel_for(func, 0, bS, 1, 0, iC, 1);
  }
  /*************************************************************************/
  else if (poolingMode == 1) {  // avg
    // maxpool2d's own selector now admits BOOL (max-over-bool is a well-defined logical OR via
    // WindowMaxFold's strict > above), but avgpool2d never declares BOOL support and AggregateType<bool>
    // intentionally stays bool, so an averaging division has no well-defined meaning here. Reject
    // rather than silently compute a truncated/meaningless value if this branch is ever reached.
    if constexpr (std::is_same<T, bool>::value) {
      THROW_EXCEPTION("ConvolutionUtils::pooling2d: AVG pooling does not support BOOL input");
    } else {
    using AccT = typename simdOps::AggregateType<T>::type;
    auto func = PRAGMA_THREADS_FOR_2D {
      sd::LongType hstart, wstart, hend, wend;
      T* pIn;

      for (int b = start_x; b < stop_x; b += inc_x) {
        for (int c = start_y; c < stop_y; c += inc_y) {
          for (int oh = 0; oh < oH; ++oh) {
            for (int ow = 0; ow < oW; ++ow) {
              pIn = in + b * iStride0 + c * iStride1;

              hstart = oh * sH - pH;
              wstart = ow * sW - pW;
              hend = hstart + kHEff;
              wend = wstart + kWEff;

              if (hstart < 0)
                hstart += dH * ((-hstart + dH - 1) / dH);
              if (wstart < 0)
                wstart += dW * ((-wstart + dW - 1) / dW);
              if (hend > iH)
                hend -= dH * ((hend - iH + dH - 1) / dH);
              if (wend > iW)
                wend -= dW * ((wend - iW + dW - 1) / dW);

              // In-range taps per dimension (ADR 0181 rule 1), taken on the clamped, unscaled bounds; 0 when the
              // window lies in the padding.
              const sd::LongType hTaps = helpers::poolWindowTaps(hstart, hend, dH);
              const sd::LongType wTaps = helpers::poolWindowTaps(wstart, wend, dW);

              hstart *= iStride2;
              hend *= iStride2;
              wstart *= iStride3;
              wend *= iStride3;

              // Accumulate the window sum in AccT (the central AggregateType<T>
              // accumulator policy from op_types.h) so INT8/UINT8/INT16/UINT16
              // storage cannot wrap before the single final cast back to T.
              AccT sum = static_cast<AccT>(0.f);

              for (sd::LongType kh = hstart; kh < hend; kh += iStep2)
                for (sd::LongType kw = wstart; kw < wend; kw += iStep3)
                  sum += static_cast<AccT>(pIn[kh + kw]);

              if (extraParam0 == 0) {  // Exclude padding
                // taps == 0 is the empty sum: `sum` is still its +0 seed and is never divided (rule 1).
                const sd::LongType taps = hTaps * wTaps;  //  Accounts for dilation
                if (taps > 0) sum /= static_cast<AccT>(taps);
              } else if (extraParam0 == 1)     // Include padding
                sum /= static_cast<AccT>(kProd);

              out[b * oStride0 + c * oStride1 + oh * oStride2 + ow * oStride3] = static_cast<T>(sum);
            }
          }
        }
      }
    };

    samediff::Threads::parallel_for(func, 0, bS, 1, 0, iC, 1);
    }
  }
  /*************************************************************************/
  else if (poolingMode == 2) {  // pnorm
    // Same reasoning as the AVG branch above: pnorm pooling never declares BOOL support and
    // has no well-defined meaning over bool (sd_pow/sd_abs assume a numeric domain), so reject
    // rather than silently compute a meaningless value if this branch is ever reached.
    if constexpr (std::is_same<T, bool>::value) {
      THROW_EXCEPTION("ConvolutionUtils::pooling2d: PNORM pooling does not support BOOL input");
    } else {
    using AccT = typename simdOps::AggregateType<T>::type;
    auto func = PRAGMA_THREADS_FOR_2D {
      sd::LongType hstart, wstart, hend, wend;
      T* pIn;

      for (int b = start_x; b < stop_x; b += inc_x) {
        for (int c = start_y; c < stop_y; c += inc_y) {
          for (int oh = 0; oh < oH; ++oh) {
            for (int ow = 0; ow < oW; ++ow) {
              pIn = in + b * iStride0 + c * iStride1;

              hstart = oh * sH - pH;
              wstart = ow * sW - pW;
              hend = hstart + kHEff;
              wend = wstart + kWEff;

              if (hstart < 0)
                hstart += dH * ((-hstart + dH - 1) / dH);
              if (wstart < 0)
                wstart += dW * ((-wstart + dW - 1) / dW);
              if (hend > iH)
                hend -= dH * ((hend - iH + dH - 1) / dH);
              if (wend > iW)
                wend -= dW * ((wend - iW + dW - 1) / dW);

              hstart *= iStride2;
              hend *= iStride2;
              wstart *= iStride3;
              wend *= iStride3;

              // Accumulate the power-sum in AccT so the per-tap pow() terms
              // cannot wrap the storage width before the single final cast.
              AccT sum = static_cast<AccT>(0.f);

              for (sd::LongType kh = hstart; kh < hend; kh += iStep2)
                for (sd::LongType kw = wstart; kw < wend; kw += iStep3)
                  sum += sd::math::sd_pow<AccT, AccT, AccT>(static_cast<AccT>(sd::math::sd_abs<T,T>(pIn[kh + kw])), static_cast<AccT>(extraParam0));

              sum = sd::math::sd_pow<AccT, AccT, AccT>(sum, static_cast<AccT>((AccT)1.f) / static_cast<AccT>(extraParam0));

              out[b * oStride0 + c * oStride1 + oh * oStride2 + ow * oStride3] = static_cast<T>(sum);
            }
          }
        }
      }
    };

    samediff::Threads::parallel_for(func, 0, bS, 1, 0, iC, 1);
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