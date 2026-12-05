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
#include <math/templatemath.h>
#include <ops/declarable/helpers/convolutions.h>
#include <ops/op_types.h>

namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
// [bS, iC, kD, kH, kW, oD, oH, oW] is de-convoluted to [bS, iC, iD, iH, iW]. Every volume element is written: it is
// the sum, in AggregateType<T>, of the column entries vol2col reads from it (0 when no window covers it), so the
// result depends neither on what the volume held before nor on either array's layout. The sum runs over the windows
// in row-major order, as col2im's and the CUDA kernel's do.
template <typename T>
static void col2vol_(NDArray& columns, NDArray& volume, const LongType sD, const LongType sH, const LongType sW, const LongType pD,
                     const LongType pH, const LongType pW, const LongType dD, const LongType dH, const LongType dW) {
  // AggregateType<T> in its wrapping twin (math/WrappingArithmetic.h via templatemath.h): an integer window sum
  // wraps modulo 2^bits, never a signed overflow.
  using AccT = sd::WrappingArithmeticOf<typename simdOps::AggregateType<T>::type>;

  const T* colBuff = columns.bufferAsT<T>();
  T* volBuff = volume.bufferAsT<T>();
  const LongType* colShape = shape::shapeOf(columns.shapeInfo());
  const LongType* colStride = shape::stride(columns.shapeInfo());
  const LongType* volShape = shape::shapeOf(volume.shapeInfo());
  const LongType* volStride = shape::stride(volume.shapeInfo());

  const LongType bS = volShape[0];
  const LongType iC = volShape[1];
  const LongType iD = volShape[2];
  const LongType iH = volShape[3];
  const LongType iW = volShape[4];
  const LongType kD = colShape[2];
  const LongType kH = colShape[3];
  const LongType kW = colShape[4];
  const LongType oD = colShape[5];
  const LongType oH = colShape[6];
  const LongType oW = colShape[7];
  // extent of a dilated window
  const LongType ekD = dD * (kD - 1) + 1;
  const LongType ekH = dH * (kH - 1) + 1;
  const LongType ekW = dW * (kW - 1) + 1;

  auto func = PRAGMA_THREADS_FOR {
    for (auto plane = start; plane < stop; plane += increment) {
      const LongType b = plane / iC;
      const LongType c = plane % iC;
      const T* colPlane = colBuff + b * colStride[0] + c * colStride[1];
      T* volPlane = volBuff + b * volStride[0] + c * volStride[1];
      for (LongType d = 0; d < iD; ++d) {
        // windows colD that cover padded depth d + pD: colD * sD <= d + pD < colD * sD + ekD; none before the padding
        const LongType volD = d + pD;
        const LongType colDstart = volD < ekD ? 0 : (volD - ekD) / sD + 1;
        const LongType colDend = volD < 0 ? 0 : sd::math::sd_min<LongType>(volD / sD + 1, oD);
        for (LongType h = 0; h < iH; ++h) {
          const LongType volH = h + pH;
          const LongType colHstart = volH < ekH ? 0 : (volH - ekH) / sH + 1;
          const LongType colHend = volH < 0 ? 0 : sd::math::sd_min<LongType>(volH / sH + 1, oH);
          for (LongType w = 0; w < iW; ++w) {
            const LongType volW = w + pW;
            const LongType colWstart = volW < ekW ? 0 : (volW - ekW) / sW + 1;
            const LongType colWend = volW < 0 ? 0 : sd::math::sd_min<LongType>(volW / sW + 1, oW);
            AccT sum = static_cast<AccT>(0);
            for (LongType colD = colDstart; colD < colDend; ++colD) {
              const LongType kDepOffset = volD - colD * sD;
              if (kDepOffset % dD != 0) continue;
              const T* colDep = colPlane + (kDepOffset / dD) * colStride[2] + colD * colStride[5];
              for (LongType colH = colHstart; colH < colHend; ++colH) {
                const LongType kRowOffset = volH - colH * sH;
                if (kRowOffset % dH != 0) continue;
                const T* colRow = colDep + (kRowOffset / dH) * colStride[3] + colH * colStride[6];
                for (LongType colW = colWstart; colW < colWend; ++colW) {
                  const LongType kColOffset = volW - colW * sW;
                  if (kColOffset % dW != 0) continue;
                  sum += static_cast<AccT>(colRow[(kColOffset / dW) * colStride[4] + colW * colStride[7]]);
                }
              }
            }
            volPlane[d * volStride[2] + h * volStride[3] + w * volStride[4]] = static_cast<T>(sum);
          }
        }
      }
    }
  };

  samediff::Threads::parallel_for(func, 0, bS * iC);
}

void ConvolutionUtils::col2vol(sd::graph::Context& block, NDArray& columns, NDArray& volume, const LongType sD,
                               const LongType sH, const LongType sW, const LongType pD, const LongType pH, const LongType pW, const LongType dD,
                               const LongType dH, const LongType dW) {
  // conv3dnew_bp's gradI inherits the ANY-typed input: col2vol sums every storage, BOOL included.
  BUILD_SINGLE_SELECTOR(volume.dataType(), col2vol_, (columns, volume, sD, sH, sW, pD, pH, pW, dD, dH, dW),
                        SD_COMMON_TYPES);
}

}  // namespace ops
}  // namespace sd
