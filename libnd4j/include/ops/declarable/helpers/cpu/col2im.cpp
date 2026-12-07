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
// Created by raver119 on 30.11.17.
//

#include <execution/Threads.h>
#include <math/WrappingArithmetic.h>
#include <ops/declarable/helpers/col2im.h>
#include <ops/op_types.h>
#include <system/Environment.h>
#include <algorithm>
#include <type_traits>
#if NOT_EXCLUDED(OP_col2im)

namespace sd {
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {
template <typename Fn>
static void col2imRunSpinOrParallel_(LongType totalRows, LongType totalWork, Fn&& fn) {
  if (totalRows <= 0) return;
  if (totalRows <= 1 || totalWork <= 8192) {
    fn(0, totalRows);
    return;
  }
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physMax = std::min(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    LongType total;
    int workers;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->total / c->workers;
    const LongType rem = c->total % c->workers;
    const LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (totalWork <= 131072) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {totalRows, static_cast<LongType>(cap), std::max<LongType>(2, totalWork / 8192)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, totalRows, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {totalRows, static_cast<LongType>(cap), std::max<LongType>(2, totalWork / 32768)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, totalRows, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, totalRows, 1, std::min<LongType>(totalRows, physMax));
}
}  // namespace

// [bS, iC, kH, kW, oH, oW] is de-convoluted to [bS, iC, iH, iW]. Every image element is written: it is the sum, in
// AggregateType<T>, of the column entries im2col reads from it (0 when no window covers it), so the result does not
// depend on what the output held before (conv2d_bp passes its gradI output uninitialized). The sum runs over the
// windows in row-major order, as the CUDA kernel's does.
template <typename T>
static void col2im_(sd::LaunchContext& context, NDArray* input, NDArray* output, const LongType sH, const LongType sW,
                    const LongType pH, const LongType pW, const LongType iH, const LongType iW, const LongType dH, const LongType dW) {
  if(input->rankOf() != 6) {
    THROW_EXCEPTION("ops::helpers::col2im: input array must have rank = 6");
  }

  if(output->rankOf() != 4) {
    THROW_EXCEPTION("ops::helpers::col2im: output array must have rank = 4");
  }

  if (output->sizeAt(2) != iH || output->sizeAt(3) != iW) {
    THROW_EXCEPTION("ops::helpers::col2im: the image size must equal the output's height and width");
  }

  // AggregateType<T> in its wrapping twin: an integer window sum wraps modulo 2^bits, never a signed overflow.
  using AccT = sd::WrappingArithmeticOf<typename simdOps::AggregateType<T>::type>;

  NDArray::preparePrimaryUse({output}, {input});

  const T* colBuff = input->bufferAsT<T>();
  T* imBuff = output->bufferAsT<T>();
  const LongType* colShape = shape::shapeOf(input->shapeInfo());
  const LongType* colStride = shape::stride(input->shapeInfo());
  const LongType* imShape = shape::shapeOf(output->shapeInfo());
  const LongType* imStride = shape::stride(output->shapeInfo());

  const LongType bS = imShape[0];
  const LongType iC = imShape[1];
  const LongType kH = colShape[2];
  const LongType kW = colShape[3];
  const LongType oH = colShape[4];
  const LongType oW = colShape[5];
  if (bS <= 0 || iC <= 0 || iH <= 0 || iW <= 0) {
    NDArray::registerPrimaryUse({output}, {input});
    return;
  }

  const LongType colS0 = colStride[0];
  const LongType colS1 = colStride[1];
  const LongType colS2 = colStride[2];
  const LongType colS3 = colStride[3];
  const LongType colS4 = colStride[4];
  const LongType colS5 = colStride[5];
  const LongType imS0 = imStride[0];
  const LongType imS1 = imStride[1];
  const LongType imS2 = imStride[2];
  const LongType imS3 = imStride[3];

  // extent of a dilated window
  const LongType ekH = dH * (kH - 1) + 1;
  const LongType ekW = dW * (kW - 1) + 1;

  const LongType planeRows = iC * iH;
  const LongType totalRows = bS * planeRows;
  const LongType totalWork = totalRows * iW * std::max<LongType>(1, kH * kW);

  if (dH == 1 && dW == 1) {
    const LongType colHStep = colS4 - sH * colS2;
    const LongType colWStep = colS5 - sW * colS3;
    col2imRunSpinOrParallel_(totalRows, totalWork, [=](LongType start, LongType stop) {
      for (LongType row = start; row < stop; ++row) {
        const LongType b = row / planeRows;
        const LongType rem = row % planeRows;
        const LongType c = rem / iH;
        const LongType h = rem % iH;
        const T* colPlane = colBuff + b * colS0 + c * colS1;
        T* imRow = imBuff + b * imS0 + c * imS1 + h * imS2;

        const LongType imH = h + pH;
        const LongType colHstart = imH < ekH ? 0 : (imH - ekH) / sH + 1;
        const LongType colHend = sd::math::sd_min<LongType>(imH / sH + 1, oH);
        const T* colHBase = colPlane + (imH - colHstart * sH) * colS2 + colHstart * colS4;

        for (LongType w = 0; w < iW; ++w) {
          const LongType imW = w + pW;
          const LongType colWstart = imW < ekW ? 0 : (imW - ekW) / sW + 1;
          const LongType colWend = sd::math::sd_min<LongType>(imW / sW + 1, oW);
          const LongType colWInitOff = (imW - colWstart * sW) * colS3 + colWstart * colS5;
          AccT sum = static_cast<AccT>(0);
          const T* colRow = colHBase;
          for (LongType colH = colHstart; colH < colHend; ++colH, colRow += colHStep) {
            const T* colPtr = colRow + colWInitOff;
            for (LongType colW = colWstart; colW < colWend; ++colW, colPtr += colWStep) {
              sum += static_cast<AccT>(*colPtr);
            }
          }
          imRow[w * imS3] = static_cast<T>(sum);
        }
      }
    });
  } else {
    col2imRunSpinOrParallel_(totalRows, totalWork, [=](LongType start, LongType stop) {
      for (LongType row = start; row < stop; ++row) {
        const LongType b = row / planeRows;
        const LongType rem = row % planeRows;
        const LongType c = rem / iH;
        const LongType h = rem % iH;
        const T* colPlane = colBuff + b * colS0 + c * colS1;
        T* imRow = imBuff + b * imS0 + c * imS1 + h * imS2;

        const LongType imH = h + pH;
        const LongType colHstart = imH < ekH ? 0 : (imH - ekH) / sH + 1;
        const LongType colHend = sd::math::sd_min<LongType>(imH / sH + 1, oH);
        for (LongType w = 0; w < iW; ++w) {
          const LongType imW = w + pW;
          const LongType colWstart = imW < ekW ? 0 : (imW - ekW) / sW + 1;
          const LongType colWend = sd::math::sd_min<LongType>(imW / sW + 1, oW);
          AccT sum = static_cast<AccT>(0);
          for (LongType colH = colHstart; colH < colHend; ++colH) {
            const LongType kRowOffset = imH - colH * sH;
            if (kRowOffset % dH != 0) continue;
            const T* colRow = colPlane + (kRowOffset / dH) * colS2 + colH * colS4;
            for (LongType colW = colWstart; colW < colWend; ++colW) {
              const LongType kColOffset = imW - colW * sW;
              if (kColOffset % dW != 0) continue;
              sum += static_cast<AccT>(colRow[(kColOffset / dW) * colS3 + colW * colS5]);
            }
          }
          imRow[w * imS3] = static_cast<T>(sum);
        }
      }
    });
  }

  NDArray::registerPrimaryUse({output}, {input});
}
void col2im(LaunchContext& context,  NDArray* input, NDArray* output, const LongType sH, const LongType sW, const LongType pH,
            const LongType pW, const LongType iH, const LongType iW, const LongType dH, const LongType dW) {
  // col2im admits ANY input (DECLARE_TYPES): every storage, BOOL included, sums in its AggregateType.
  BUILD_SINGLE_SELECTOR(input->dataType(), col2im_, (context, input, output, sH, sW, pH, pW, iH, iW, dH, dW),
                        SD_COMMON_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif