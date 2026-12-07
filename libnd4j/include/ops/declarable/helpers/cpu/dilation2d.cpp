/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
//  @autkhor raver119@gmail.com
//
#include <array/DataTypeUtils.h>
#include <execution/Threads.h>
#include <ops/declarable/helpers/dilation2d.h>
#include <ops/declarable/helpers/max_fold_seed.h>
#include <system/Environment.h>

#include <algorithm>
#include <type_traits>
#if NOT_EXCLUDED(OP_dilation2d)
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
void dilation2dRunSpinOrParallel_(sd::LongType workItems, sd::LongType totalOps, Fn&& fn) {
  if (workItems <= 0) return;
  if (workItems <= 1 || totalOps <= 4096) {
    fn(0, workItems);
    return;
  }
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physMax = std::min(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    sd::LongType total;
    int workers;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const sd::LongType base = c->total / c->workers;
    const sd::LongType rem = c->total % c->workers;
    const sd::LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const sd::LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (totalOps <= 131072) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {workItems, static_cast<sd::LongType>(cap), std::max<sd::LongType>(2, totalOps / 4096)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {workItems, static_cast<sd::LongType>(cap), std::max<sd::LongType>(2, totalOps / 16384)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto func = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(func, 0, workItems, 1, std::min<sd::LongType>(workItems, physMax));
}

}  // namespace

//////////////////////////////////////////////////////////////////////

template <typename X, typename Z>
static void dilation2d_(NDArray* input, NDArray* weights, NDArray* output, const sd::LongType sH, const sd::LongType sW, const sd::LongType pH,
                        const sd::LongType pW, const sd::LongType dH, const sd::LongType dW) {
  // input   [bS, iH, iW, iC]
  // weights [kH, kW, iC]
  // output  [bS, oH, oW, iC]

  const sd::LongType bS = input->sizeAt(0);
  const sd::LongType iH = input->sizeAt(1);
  const sd::LongType iW = input->sizeAt(2);
  const sd::LongType iC = input->sizeAt(3);
  const sd::LongType kH = weights->sizeAt(0);
  const sd::LongType kW = weights->sizeAt(1);
  const sd::LongType oH = output->sizeAt(1);
  const sd::LongType oW = output->sizeAt(2);
  if (bS <= 0 || oH <= 0 || oW <= 0 || iC <= 0) return;

  const X* x = input->bufferAsT<X>();
  const X* y = weights->bufferAsT<X>();
  Z* z = output->bufferAsT<Z>();

  const sd::LongType* xStr = shape::stride(input->shapeInfo());
  const sd::LongType* yStr = shape::stride(weights->shapeInfo());
  const sd::LongType* zStr = shape::stride(output->shapeInfo());
  const sd::LongType xs0 = xStr[0], xs1 = xStr[1], xs2 = xStr[2], xs3 = xStr[3];
  const sd::LongType ys0 = yStr[0], ys1 = yStr[1], ys2 = yStr[2];
  const sd::LongType zs0 = zStr[0], zs1 = zStr[1], zs2 = zStr[2], zs3 = zStr[3];
  const X seed = maxFoldSeed<X>();

  const sd::LongType totalRows = bS * oH;
  const sd::LongType totalOps = totalRows * oW * iC * std::max<sd::LongType>(1, kH * kW);

  dilation2dRunSpinOrParallel_(totalRows, totalOps, [=](sd::LongType start, sd::LongType stop) {
    for (sd::LongType bh = start; bh < stop; ++bh) {
      const sd::LongType b = bh / oH;
      const sd::LongType oh = bh % oH;
      const sd::LongType xB = b * xs0;
      const sd::LongType zBH = b * zs0 + oh * zs1;
      for (sd::LongType ow = 0; ow < oW; ++ow) {
        const sd::LongType zBHW = zBH + ow * zs2;
        for (sd::LongType c = 0; c < iC; ++c) {
          // ADR 0182 NaN-first max fold (WindowMaxFold): the first in-range tap seeds the fold, the first NaN wins,
          // a tie keeps the first tap.
          WindowMaxFold<X> fold;
          sd::LongType tap = 0;
          const sd::LongType xBC = xB + c * xs3;
          const sd::LongType yC = c * ys2;

          for (sd::LongType kh = 0; kh < kH; ++kh) {
            const sd::LongType ih = oh * sH - pH + kh * dH;
            if (ih < 0 || ih >= iH) continue;
            const sd::LongType xBHC = xBC + ih * xs1;
            const sd::LongType yHC = kh * ys0 + yC;

            for (sd::LongType kw = 0; kw < kW; ++kw) {
              const sd::LongType iw = ow * sW - pW + kw * dW;
              if (iw < 0 || iw >= iW) continue;
              fold.offer(static_cast<X>(x[xBHC + iw * xs2] + y[yHC + kw * ys1]), tap++);
            }
          }
          const X max = fold.empty() ? seed : fold.value;
          z[zBHW + c * zs3] = static_cast<Z>(max);
        }
      }
    }
  });
}


void dilation2d(sd::LaunchContext* context, NDArray* input, NDArray* weights, NDArray* output, const sd::LongType sH,
                const sd::LongType sW, const sd::LongType pH, const sd::LongType pW, const sd::LongType dH, const sd::LongType dW) {
  BUILD_SINGLE_SELECTOR_TWICE(input->dataType(), dilation2d_, (input, weights, output, sH, sW, pH, pW, dH, dW),
                              SD_COMMON_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif