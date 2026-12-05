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
#include <ops/declarable/helpers/convolutions.h>
#include <ops/declarable/helpers/max_fold_seed.h>
#include <ops/declarable/helpers/max_pooling.h>
#include <execution/cuda/LaunchDims.h>

#include "helpers/DebugHelper.h"


namespace sd {
namespace ops {
namespace helpers {

// One thread per (b, c, oh, ow) output element: scans its own dilated/padded window in ascending (kh, kw) order,
// writes the pooled max to `values` and the TensorFlow MaxPoolWithArgmax flat index to `indices`. `input` is always
// the NCHW-canonical view the generic op already permuted, so inY/inX/inD are the logical H/W/C regardless of this
// op's own storage layout.
template <typename T, typename Y>
static SD_KERNEL void maxPoolingWithArgmaxCuda(const void* vx, const LongType* xShapeInfo, void* vz,
                                               const LongType* zShapeInfo, void* vi, const LongType* iShapeInfo,
                                               const LongType kY, const LongType kX, const LongType sY,
                                               const LongType sX, const LongType pY, const LongType pX,
                                               const LongType dY, const LongType dX, const LongType bSize,
                                               const LongType inD, const LongType inY, const LongType inX,
                                               const LongType oY, const LongType oX, const bool includeBatchInIndex) {
  const auto x = reinterpret_cast<const T*>(vx);
  auto z = reinterpret_cast<T*>(vz);
  auto idx = reinterpret_cast<Y*>(vi);

  __shared__ LongType xStride0, xStride1, xStride2, xStride3;
  __shared__ LongType zStride0, zStride1, zStride2, zStride3;
  __shared__ LongType iStride0, iStride1, iStride2, iStride3;
  __shared__ LongType kYEff, kXEff, perImageSize, total;

  if (threadIdx.x == 0) {
    auto xs = shape::stride(xShapeInfo);
    xStride0 = xs[0];
    xStride1 = xs[1];
    xStride2 = xs[2];
    xStride3 = xs[3];

    auto zs = shape::stride(zShapeInfo);
    zStride0 = zs[0];
    zStride1 = zs[1];
    zStride2 = zs[2];
    zStride3 = zs[3];

    auto is = shape::stride(iShapeInfo);
    iStride0 = is[0];
    iStride1 = is[1];
    iStride2 = is[2];
    iStride3 = is[3];

    kYEff = kY + (kY - 1) * (dY - 1);
    kXEff = kX + (kX - 1) * (dX - 1);
    perImageSize = inY * inX * inD;
    total = bSize * inD * oY * oX;
  }
  __syncthreads();

  for (LongType linear = blockIdx.x * blockDim.x + threadIdx.x; linear < total; linear += blockDim.x * gridDim.x) {
    LongType rem = linear;
    const LongType ow = rem % oX;
    rem /= oX;
    const LongType oh = rem % oY;
    rem /= oY;
    const LongType c = rem % inD;
    rem /= inD;
    const LongType b = rem;

    LongType hstart = oh * sY - pY;
    LongType wstart = ow * sX - pX;
    LongType hend = hstart + kYEff;
    LongType wend = wstart + kXEff;

    if (hstart < 0) hstart += dY * ((-hstart + dY - 1) / dY);
    if (wstart < 0) wstart += dX * ((-wstart + dX - 1) / dX);
    if (hend > inY) hend -= dY * ((hend - inY + dY - 1) / dY);
    if (wend > inX) wend -= dX * ((wend - inX + dX - 1) / dX);

    const T* pIn = x + b * xStride0 + c * xStride1;
    // ADR 0181 rule 5 / ADR 0182 (WindowMaxFold, the same as the CPU helper): ascending (kh, kw) taps, the first
    // in-range tap seeds the fold, the first NaN wins with its own bits, a tie keeps the first tap. A window with no
    // in-range tap pools to +0 (rule 1); its index stays at the clamped window start.
    WindowMaxFold<T> fold;
    LongType maxH = hstart;
    LongType maxW = wstart;
    LongType tap = 0;
    for (LongType kh = hstart; kh < hend; kh += dY) {
      for (LongType kw = wstart; kw < wend; kw += dX) {
        const LongType prior = fold.index;
        fold.offer(pIn[kh * xStride2 + kw * xStride3], tap);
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

    z[b * zStride0 + c * zStride1 + oh * zStride2 + ow * zStride3] = maxVal;
    idx[b * iStride0 + c * iStride1 + oh * iStride2 + ow * iStride3] = static_cast<Y>(flatIndex);
  }
}

template <typename T, typename Y>
static void maxPoolingFunctor_(graph::Context& block, NDArray* input, NDArray* values,
                               std::vector<LongType> const& params, NDArray* indices, bool includeBatchInIndex) {
  LongType kY = params[0];
  LongType kX = params[1];

  LongType sY = params[2];
  LongType sX = params[3];

  LongType pY = params[4];
  LongType pX = params[5];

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
    // 0,1 - kernel Height/Width; 2,3 - stride Height/Width; 4,5 - pad Height/Width; 6,7 - dilation Height/Width;
    // poolingMode; 9 - divisor;
    ConvolutionUtils::pooling2d(block, *input, *values, kY, kX, sY, sX, pY, pX, dY, dX, MAX_POOL, 1);
    return;
  }

  dim3 maxPoolIndicesFillerDims = getLaunchDims("maxPoolIndicesFiller");
  maxPoolingWithArgmaxCuda<T, Y><<<maxPoolIndicesFillerDims.x, maxPoolIndicesFillerDims.y,
                                   maxPoolIndicesFillerDims.z, *block.launchContext()->getCudaStream()>>>(
      input->specialBuffer(), input->specialShapeInfo(), values->specialBuffer(), values->specialShapeInfo(),
      indices->specialBuffer(), indices->specialShapeInfo(), kY, kX, sY, sX, pY, pX, dY, dX, bSize, inD, inY, inX, oY,
      oX, includeBatchInIndex);

  sd::DebugHelper::checkErrorCode(block.launchContext()->getCudaStream(), "maxPoolingWithArgmaxCuda failed");
}

void maxPoolingFunctor(LaunchContext* context, graph::Context& block, NDArray* input, NDArray* values,
                       std::vector<LongType> const& params, NDArray* indices, bool includeBatchInIndex) {
  NDArray::prepareSpecialUse({values, indices}, {input});
  auto yType = indices == nullptr ? INT64 : indices->dataType();
  BUILD_DOUBLE_SELECTOR(input->dataType(), yType, maxPoolingFunctor_,
                        (block, input, values, params, indices, includeBatchInIndex), SD_COMMON_TYPES,
                        SD_INDEXING_TYPES);
  NDArray::registerSpecialUse({values, indices}, {input});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
