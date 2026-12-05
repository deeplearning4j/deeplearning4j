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
//  @author raver119@gmail.com
//
#include <execution/Threads.h>
#include <ops/declarable/helpers/convolutions.h>
#include <ops/declarable/helpers/max_fold_seed.h>
#include <ops/declarable/helpers/max_pooling.h>

namespace sd {
namespace ops {
namespace helpers {

template <typename T, typename Y>
static void maxPoolingFunctor_(sd::graph::Context& block, NDArray* input, NDArray* values,
                               const std::vector<LongType>& params, NDArray* indices, bool includeBatchInIndex) {
  LongType kY = params[0];
  LongType kX = params[1];

  LongType sY = params[2];
  LongType sX = params[3];

  sd::LongType  pY = params[4];
  sd::LongType  pX = params[5];

  LongType dY = params[6];
  LongType dX = params[7];

  LongType oY = 0;
  LongType oX = 0;

  const LongType bSize = input->sizeAt(0);
  const LongType inD = input->sizeAt(1);
  const LongType inY = input->sizeAt(2);
  const LongType inX = input->sizeAt(3);

  const bool isSameMode = params[8] != 0;

  ConvolutionUtils::calcOutSizePool2D(oY, oX, kY, kX, sY, sX, pY, pX, dY, dX, inY, inX, isSameMode);

  if (isSameMode)
    ConvolutionUtils::calcPadding2D(pY, pX, oY, oX, inY, inX, params[0], params[1], params[2], params[3], params[6],
                                    params[7]);

  if (nullptr == indices) {
    // 0,1 - kernel Height/Width; 2,3 - stride Height/Width; 4,5 - pad Height/Width; 6,7 - dilation Height/Width; 8 -
    // poolingMode; 9 - divisor;
    ConvolutionUtils::pooling2d(block, *input, *values, kY, kX, sY, sX, pY, pX, dY, dX, PoolingType::MAX_POOL, 1);
    return;
  }

  const auto inShapeInfo = input->shapeInfo();
  const auto valShapeInfo = values->shapeInfo();
  const auto idxShapeInfo = indices->shapeInfo();

  const auto inStride = shape::stride(inShapeInfo);
  const auto valStride = shape::stride(valShapeInfo);
  const auto idxStride = shape::stride(idxShapeInfo);

  const sd::LongType iStride0 = inStride[0], iStride1 = inStride[1], iStride2 = inStride[2], iStride3 = inStride[3];
  const sd::LongType vStride0 = valStride[0], vStride1 = valStride[1], vStride2 = valStride[2], vStride3 = valStride[3];
  const sd::LongType xStride0 = idxStride[0], xStride1 = idxStride[1], xStride2 = idxStride[2], xStride3 = idxStride[3];

  const T* in = input->bufferAsT<T>();
  T* out = values->bufferAsT<T>();
  Y* idx = indices->bufferAsT<Y>();

  const LongType kYEff = kY + (kY - 1) * (dY - 1);
  const LongType kXEff = kX + (kX - 1) * (dX - 1);

  // NHWC-logical flat size of one example, per the TensorFlow MaxPoolWithArgmax index contract: H*W*C regardless of
  // this op's own NCHW/NHWC storage layout (the generic op permutes to this NCHW view before calling in).
  const LongType perImageSize = inY * inX * inD;

  auto func = PRAGMA_THREADS_FOR_2D {
    for (auto b = start_x; b < stop_x; b += inc_x) {
      for (auto c = start_y; c < stop_y; c += inc_y) {
        const T* pIn = in + b * iStride0 + c * iStride1;

        for (LongType oh = 0; oh < oY; oh++) {
          for (LongType ow = 0; ow < oX; ow++) {
            LongType hstart = oh * sY - pY;
            LongType wstart = ow * sX - pX;
            LongType hend = hstart + kYEff;
            LongType wend = wstart + kXEff;

            if (hstart < 0) hstart += dY * ((-hstart + dY - 1) / dY);
            if (wstart < 0) wstart += dX * ((-wstart + dX - 1) / dX);
            if (hend > inY) hend -= dY * ((hend - inY + dY - 1) / dY);
            if (wend > inX) wend -= dX * ((wend - inX + dX - 1) / dX);

            // ADR 0181 rule 5 / ADR 0182 (WindowMaxFold): ascending (kh, kw) taps, the first in-range tap seeds the
            // fold, the first NaN wins with its own bits, a tie keeps the first tap. A window with no in-range tap
            // pools to +0 (rule 1); its index stays at the clamped window start.
            WindowMaxFold<T> fold;
            LongType maxH = hstart;
            LongType maxW = wstart;
            LongType tap = 0;
            for (LongType kh = hstart; kh < hend; kh += dY) {
              for (LongType kw = wstart; kw < wend; kw += dX) {
                const LongType prior = fold.index;
                fold.offer(pIn[kh * iStride2 + kw * iStride3], tap);
                if (fold.index != prior) {
                  maxH = kh;
                  maxW = kw;
                }
                tap++;
              }
            }
            const T maxVal = fold.empty() ? static_cast<T>(0) : fold.value;

            LongType flatIndex = (maxH * inX + maxW) * inD + c;
            if (includeBatchInIndex) flatIndex += b * perImageSize;

            out[b * vStride0 + c * vStride1 + oh * vStride2 + ow * vStride3] = maxVal;
            idx[b * xStride0 + c * xStride1 + oh * xStride2 + ow * xStride3] = static_cast<Y>(flatIndex);
          }
        }
      }
    }
  };

  samediff::Threads::parallel_for(func, 0, bSize, 1, 0, inD, 1);
}

void maxPoolingFunctor(sd::LaunchContext* context, sd::graph::Context& block, NDArray* input, NDArray* values,
                       const std::vector<LongType>& params, NDArray* indices, bool includeBatchInIndex) {
  auto yType = indices == nullptr ? INT64 : indices->dataType();
  BUILD_DOUBLE_SELECTOR(input->dataType(), yType, maxPoolingFunctor_,
                        (block, input, values, params, indices, includeBatchInIndex), SD_COMMON_TYPES,
                        SD_INDEXING_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
