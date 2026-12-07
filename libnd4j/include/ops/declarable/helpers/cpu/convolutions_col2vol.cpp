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
#include <system/Environment.h>
#include <algorithm>
#include <type_traits>

namespace sd {
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {

namespace {
template <typename Fn>
static void c2vRunSpinOrParallel_(LongType totalSlices, LongType totalWork, Fn&& fn) {
  if (totalSlices <= 0) return;
  if (totalSlices <= 1 || totalWork <= 8192) {
    fn(0, totalSlices);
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
        {totalSlices, static_cast<LongType>(cap), std::max<LongType>(2, totalWork / 8192)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, totalSlices, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {totalSlices, static_cast<LongType>(cap), std::max<LongType>(2, totalWork / 32768)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, totalSlices, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, totalSlices, 1, std::min<LongType>(totalSlices, physMax));
}
}  // namespace

//////////////////////////////////////////////////////////////////////////
template <typename T>
static void col2vol_(NDArray& columns, NDArray& volume, const LongType sD, const LongType sH, const LongType sW, const LongType pD,
                     const LongType pH, const LongType pW, const LongType dD, const LongType dH, const LongType dW) {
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
  if (bS <= 0 || iC <= 0 || iD <= 0 || iH <= 0 || iW <= 0) return;

  const LongType cS0 = colStride[0], cS1 = colStride[1], cS2 = colStride[2], cS3 = colStride[3],
                 cS4 = colStride[4], cS5 = colStride[5], cS6 = colStride[6], cS7 = colStride[7];
  const LongType vS0 = volStride[0], vS1 = volStride[1], vS2 = volStride[2], vS3 = volStride[3], vS4 = volStride[4];

  const LongType ekD = dD * (kD - 1) + 1;
  const LongType ekH = dH * (kH - 1) + 1;
  const LongType ekW = dW * (kW - 1) + 1;

  const LongType ciD = iC * iD;
  const LongType totalSlices = bS * ciD;
  const LongType totalWork = totalSlices * iH * iW * std::max<LongType>(1, kD * kH * kW);

  if (dD == 1 && dH == 1 && dW == 1) {
    const LongType colDStep = cS5 - sD * cS2;
    const LongType colHStep = cS6 - sH * cS3;
    const LongType colWStep = cS7 - sW * cS4;
    c2vRunSpinOrParallel_(totalSlices, totalWork, [=](LongType start, LongType stop) {
      for (LongType slice = start; slice < stop; ++slice) {
        const LongType b = slice / ciD;
        const LongType rem = slice % ciD;
        const LongType c = rem / iD;
        const LongType d = rem % iD;
        const T* colPlane = colBuff + b * cS0 + c * cS1;
        T* volSlice = volBuff + b * vS0 + c * vS1 + d * vS2;

        const LongType volD = d + pD;
        const LongType colDstart = volD < ekD ? 0 : (volD - ekD) / sD + 1;
        const LongType colDend = volD < 0 ? 0 : sd::math::sd_min<LongType>(volD / sD + 1, oD);
        const T* colDBase = colPlane + (volD - colDstart * sD) * cS2 + colDstart * cS5;

        for (LongType h = 0; h < iH; ++h) {
          const LongType volH = h + pH;
          const LongType colHstart = volH < ekH ? 0 : (volH - ekH) / sH + 1;
          const LongType colHend = volH < 0 ? 0 : sd::math::sd_min<LongType>(volH / sH + 1, oH);
          const LongType colHInitOff = (volH - colHstart * sH) * cS3 + colHstart * cS6;
          T* volRow = volSlice + h * vS3;

          for (LongType w = 0; w < iW; ++w) {
            const LongType volW = w + pW;
            const LongType colWstart = volW < ekW ? 0 : (volW - ekW) / sW + 1;
            const LongType colWend = volW < 0 ? 0 : sd::math::sd_min<LongType>(volW / sW + 1, oW);
            const LongType colWInitOff = (volW - colWstart * sW) * cS4 + colWstart * cS7;
            AccT sum = static_cast<AccT>(0);
            const T* colDep = colDBase;
            for (LongType colD = colDstart; colD < colDend; ++colD, colDep += colDStep) {
              const T* colRow = colDep + colHInitOff;
              for (LongType colH = colHstart; colH < colHend; ++colH, colRow += colHStep) {
                const T* colPtr = colRow + colWInitOff;
                for (LongType colW = colWstart; colW < colWend; ++colW, colPtr += colWStep) {
                  sum += static_cast<AccT>(*colPtr);
                }
              }
            }
            volRow[w * vS4] = static_cast<T>(sum);
          }
        }
      }
    });
    return;
  }

  c2vRunSpinOrParallel_(totalSlices, totalWork, [=](LongType start, LongType stop) {
    for (LongType slice = start; slice < stop; ++slice) {
      const LongType b = slice / ciD;
      const LongType rem = slice % ciD;
      const LongType c = rem / iD;
      const LongType d = rem % iD;
      const T* colPlane = colBuff + b * cS0 + c * cS1;
      T* volSlice = volBuff + b * vS0 + c * vS1 + d * vS2;

      const LongType volD = d + pD;
      const LongType colDstart = volD < ekD ? 0 : (volD - ekD) / sD + 1;
      const LongType colDend = volD < 0 ? 0 : sd::math::sd_min<LongType>(volD / sD + 1, oD);
      for (LongType h = 0; h < iH; ++h) {
        const LongType volH = h + pH;
        const LongType colHstart = volH < ekH ? 0 : (volH - ekH) / sH + 1;
        const LongType colHend = volH < 0 ? 0 : sd::math::sd_min<LongType>(volH / sH + 1, oH);
        T* volRow = volSlice + h * vS3;
        for (LongType w = 0; w < iW; ++w) {
          const LongType volW = w + pW;
          const LongType colWstart = volW < ekW ? 0 : (volW - ekW) / sW + 1;
          const LongType colWend = volW < 0 ? 0 : sd::math::sd_min<LongType>(volW / sW + 1, oW);
          AccT sum = static_cast<AccT>(0);
          for (LongType colD = colDstart; colD < colDend; ++colD) {
            const LongType kDepOffset = volD - colD * sD;
            if (kDepOffset % dD != 0) continue;
            const T* colDep = colPlane + (kDepOffset / dD) * cS2 + colD * cS5;
            for (LongType colH = colHstart; colH < colHend; ++colH) {
              const LongType kRowOffset = volH - colH * sH;
              if (kRowOffset % dH != 0) continue;
              const T* colRow = colDep + (kRowOffset / dH) * cS3 + colH * cS6;
              for (LongType colW = colWstart; colW < colWend; ++colW) {
                const LongType kColOffset = volW - colW * sW;
                if (kColOffset % dW != 0) continue;
                sum += static_cast<AccT>(colRow[(kColOffset / dW) * cS4 + colW * cS7]);
              }
            }
          }
          volRow[w * vS4] = static_cast<T>(sum);
        }
      }
    }
  });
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
