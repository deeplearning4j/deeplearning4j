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
#include <system/Environment.h>
#include <algorithm>

namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
int cpuDecodeSpinPoolMaxThreads();
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
int cpuWideSpinPoolMaxThreads();
}  // namespace detail

namespace ops {
namespace helpers {

namespace {
template <typename Fn>
inline void maxPoolArgmaxRunSpinOrParallel_(LongType totalRows, LongType totalOps, Fn&& fn) {
  if (totalRows <= 0) return;
  const int physMax = std::max(1, Environment::getInstance().maxMasterThreads());
  if (totalRows <= 1 || physMax <= 1 || totalOps < 16384) {
    fn(0, totalRows);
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
        {totalRows, static_cast<LongType>(cap), std::max<LongType>(2, totalOps / 16384)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, totalRows, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {totalRows, static_cast<LongType>(cap), std::max<LongType>(2, totalOps / 32768)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, totalRows, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, totalRows, 1, std::min<LongType>(totalRows, physMax));
}
}  // namespace

template <typename T, typename Y>
static void maxPoolingFunctor_(sd::graph::Context& block, NDArray* input, NDArray* values,
                               const std::vector<LongType>& params, NDArray* indices, bool includeBatchInIndex) {
  LongType kY = params[0];
  LongType kX = params[1];

  LongType sY = params[2];
  LongType sX = params[3];

  sd::LongType pY = params[4];
  sd::LongType pX = params[5];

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
  const LongType perImageSize = inY * inX * inD;

  const LongType coY = inD * oY;
  const LongType totalRows = bSize * coY;
  if (totalRows <= 0 || oX <= 0) return;
  const LongType totalOps = totalRows * oX * std::max<LongType>(1, kY * kX);

  maxPoolArgmaxRunSpinOrParallel_(totalRows, totalOps, [=](LongType start, LongType stop) {
    for (LongType row = start; row < stop; ++row) {
      const LongType b = row / coY;
      const LongType rem = row % coY;
      const LongType c = rem / oY;
      const LongType oh = rem % oY;

      const T* pIn = in + b * iStride0 + c * iStride1;
      T* pOut = out + b * vStride0 + c * vStride1 + oh * vStride2;
      Y* pIdx = idx + b * xStride0 + c * xStride1 + oh * xStride2;
      const LongType batchIdxBase = includeBatchInIndex ? (b * perImageSize + c) : c;

      LongType hstart = oh * sY - pY;
      LongType hend = hstart + kYEff;
      if (hstart < 0) hstart += dY * ((-hstart + dY - 1) / dY);
      if (hend > inY) hend -= dY * ((hend - inY + dY - 1) / dY);

      for (LongType ow = 0; ow < oX; ++ow) {
        LongType wstart = ow * sX - pX;
        LongType wend = wstart + kXEff;
        if (wstart < 0) wstart += dX * ((-wstart + dX - 1) / dX);
        if (wend > inX) wend -= dX * ((wend - inX + dX - 1) / dX);

        WindowMaxFold<T> fold;
        LongType maxH = hstart;
        LongType maxW = wstart;
        LongType tap = 0;
        for (LongType kh = hstart; kh < hend; kh += dY) {
          const T* pInRow = pIn + kh * iStride2;
          for (LongType kw = wstart; kw < wend; kw += dX) {
            const LongType prior = fold.index;
            fold.offer(pInRow[kw * iStride3], tap);
            if (fold.index != prior) {
              maxH = kh;
              maxW = kw;
            }
            ++tap;
          }
        }
        const T maxVal = fold.empty() ? static_cast<T>(0) : fold.value;
        const LongType flatIndex = (maxH * inX + maxW) * inD + batchIdxBase;

        pOut[ow * vStride3] = maxVal;
        pIdx[ow * xStride3] = static_cast<Y>(flatIndex);
      }
    }
  });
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
