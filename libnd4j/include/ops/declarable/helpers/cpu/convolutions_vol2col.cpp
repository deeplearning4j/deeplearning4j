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
#include <system/Environment.h>
#include <algorithm>
#include <cstring>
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
static void v2cRunSpinOrParallel_(LongType totalSlices, LongType totalElems, Fn&& fn) {
  if (totalSlices <= 0) return;
  if (totalSlices <= 1 || totalElems <= 8192) {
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
  if (totalElems <= 131072) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {totalSlices, static_cast<LongType>(cap), std::max<LongType>(2, totalElems / 8192)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, totalSlices, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {totalSlices, static_cast<LongType>(cap), std::max<LongType>(2, totalElems / 32768)}));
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
// [bS, iC, iD, iH, iW] is convoluted to [bS, iC, kD, kH, kW, oD, oH, oW]
template <typename T>
static void vol2col_(NDArray* volume, NDArray* columns, const int sD, const int sH, const int sW, const int pD,
                     const int pH, const int pW, const int dD, const int dH, const int dW) {
  const LongType bS = volume->sizeAt(0);
  const LongType iC = volume->sizeAt(1);
  const LongType iD = volume->sizeAt(2);
  const LongType iH = volume->sizeAt(3);
  const LongType iW = volume->sizeAt(4);
  const LongType kD = columns->sizeAt(2);
  const LongType kH = columns->sizeAt(3);
  const LongType kW = columns->sizeAt(4);
  const LongType oD = columns->sizeAt(5);
  const LongType oH = columns->sizeAt(6);
  const LongType oW = columns->sizeAt(7);
  if (bS <= 0 || iC <= 0 || kD <= 0 || kH <= 0 || kW <= 0 || oD <= 0 || oH <= 0 || oW <= 0) return;

  const LongType* colStr = columns->stridesOf();
  const LongType* volStr = volume->stridesOf();
  const LongType colStride0 = colStr[0], colStride1 = colStr[1], colStride2 = colStr[2], colStride3 = colStr[3],
                 colStride4 = colStr[4], colStride5 = colStr[5], colStride6 = colStr[6], colStride7 = colStr[7];
  const LongType volStride0 = volStr[0], volStride1 = volStr[1], volStride2 = volStr[2], volStride3 = volStr[3],
                 volStride4 = volStr[4];
  T* colBuff = columns->bufferAsT<T>();
  const T* volBuff = volume->bufferAsT<T>();

  const T zeroVal = static_cast<T>(0.);
  const LongType kHkW = kH * kW;
  const LongType kDkHkW = kD * kHkW;
  const LongType cK = iC * kDkHkW;
  const LongType totalSlices = bS * cK;
  const LongType totalElems = totalSlices * oD * oH * oW;
  const bool denseColRow = (colStride7 == 1);
  const bool denseRowCopy = (sW == 1 && colStride7 == 1 && volStride4 == 1);

  v2cRunSpinOrParallel_(totalSlices, totalElems, [=](LongType start, LongType stop) {
    for (LongType slice = start; slice < stop; ++slice) {
      const LongType b = slice / cK;
      const LongType rem0 = slice % cK;
      const LongType c = rem0 / kDkHkW;
      const LongType rem1 = rem0 % kDkHkW;
      const LongType kDep = rem1 / kHkW;
      const LongType rem2 = rem1 % kHkW;
      const LongType kRow = rem2 / kW;
      const LongType kCol = rem2 % kW;

      T* colSlice = colBuff + b * colStride0 + c * colStride1 + kDep * colStride2 + kRow * colStride3 + kCol * colStride4;
      const T* volPlane = volBuff + b * volStride0 + c * volStride1;

      const LongType baseD = -pD + kDep * dD;
      const LongType baseH = -pH + kRow * dH;
      const LongType baseW = -pW + kCol * dW;

      LongType colWStart = 0;
      LongType colWEnd = oW;
      if (sW > 0) {
        colWStart = baseW >= 0 ? 0 : (-baseW + sW - 1) / sW;
        colWEnd = (iW - 1 - baseW) < 0 ? 0 : (iW - 1 - baseW) / sW + 1;
        if (colWStart < 0) colWStart = 0;
        if (colWStart > oW) colWStart = oW;
        if (colWEnd < colWStart) colWEnd = colWStart;
        if (colWEnd > oW) colWEnd = oW;
      }

      for (LongType colD = 0; colD < oD; ++colD) {
        T* colDepPtr = colSlice + colD * colStride5;
        const LongType volDep = baseD + colD * sD;
        if (volDep < 0 || volDep >= iD) {
          for (LongType colH = 0; colH < oH; ++colH) {
            T* colRowPtr = colDepPtr + colH * colStride6;
            if (denseColRow) {
              std::fill_n(colRowPtr, oW, zeroVal);
            } else {
              for (LongType colW = 0; colW < oW; ++colW) colRowPtr[colW * colStride7] = zeroVal;
            }
          }
          continue;
        }
        const T* volDepPtr = volPlane + volDep * volStride2;
        for (LongType colH = 0; colH < oH; ++colH) {
          T* colRowPtr = colDepPtr + colH * colStride6;
          const LongType volRow = baseH + colH * sH;
          if (volRow < 0 || volRow >= iH) {
            if (denseColRow) {
              std::fill_n(colRowPtr, oW, zeroVal);
            } else {
              for (LongType colW = 0; colW < oW; ++colW) colRowPtr[colW * colStride7] = zeroVal;
            }
            continue;
          }
          const T* volRowPtr = volDepPtr + volRow * volStride3;
          if (sW > 0) {
            if (denseColRow) {
              if (colWStart > 0) std::fill_n(colRowPtr, colWStart, zeroVal);
              const LongType validCount = colWEnd - colWStart;
              if (validCount > 0) {
                if (denseRowCopy) {
                  std::memcpy(colRowPtr + colWStart, volRowPtr + (baseW + colWStart),
                              static_cast<size_t>(validCount) * sizeof(T));
                } else {
                  const LongType vStep = sW * volStride4;
                  const T* src = volRowPtr + (baseW + colWStart * sW) * volStride4;
                  T* dst = colRowPtr + colWStart;
                  for (LongType j = 0; j < validCount; ++j, src += vStep) dst[j] = *src;
                }
              }
              if (colWEnd < oW) std::fill_n(colRowPtr + colWEnd, oW - colWEnd, zeroVal);
            } else {
              for (LongType colW = 0; colW < colWStart; ++colW) colRowPtr[colW * colStride7] = zeroVal;
              const LongType vStep = sW * volStride4;
              const T* src = volRowPtr + (baseW + colWStart * sW) * volStride4;
              for (LongType colW = colWStart; colW < colWEnd; ++colW, src += vStep) {
                colRowPtr[colW * colStride7] = *src;
              }
              for (LongType colW = colWEnd; colW < oW; ++colW) colRowPtr[colW * colStride7] = zeroVal;
            }
          } else {
            for (LongType colW = 0; colW < oW; ++colW) {
              const LongType volCol = baseW + colW * sW;
              colRowPtr[colW * colStride7] =
                  (volCol < 0 || volCol >= iW) ? zeroVal : volRowPtr[volCol * volStride4];
            }
          }
        }
      }
    }
  });
}

void ConvolutionUtils::vol2col(graph::Context& block, NDArray* vol, NDArray* col, const LongType sD, const LongType sH,
                               const LongType sW, const LongType pD, const LongType pH, const LongType pW,
                               const LongType dD, const LongType dH, const LongType dW) {
  // conv3dnew admits ANY input: vol2col copies every storage, BOOL included.
  BUILD_SINGLE_SELECTOR(vol->dataType(), vol2col_, (vol, col, sD, sH, sW, pD, pH, pW, dD, dH, dW),
                        SD_COMMON_TYPES);
}

}  // namespace ops
}  // namespace sd
