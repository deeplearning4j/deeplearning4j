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
static void up3dRunSpinOrParallel_(LongType totalSlices, LongType totalElems, Fn&& fn) {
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
template <typename T>
static void upsampling3d_(NDArray& input, NDArray& output, const LongType factorD, const LongType factorH,
                          const LongType factorW, const bool isNCDHW) {
  const T* x = input.bufferAsT<T>();
  T* z = output.bufferAsT<T>();

  const sd::LongType dimID = isNCDHW ? 2 : 1;
  const sd::LongType dimIC = isNCDHW ? 1 : 4;

  const sd::LongType bS = input.sizeAt(0);
  const sd::LongType iC = input.sizeAt(dimIC);
  const sd::LongType iW = input.sizeAt(dimID + 2);
  const sd::LongType oD = output.sizeAt(dimID);
  const sd::LongType oH = output.sizeAt(dimID + 1);
  const sd::LongType oW = output.sizeAt(dimID + 2);
  if (bS <= 0 || iC <= 0 || oD <= 0 || oH <= 0 || oW <= 0) return;

  const sd::LongType xStride0 = input.stridesOf()[0];
  const sd::LongType xStride1 = input.stridesOf()[dimIC];
  const sd::LongType xStride2 = input.stridesOf()[dimID];
  const sd::LongType xStride3 = input.stridesOf()[dimID + 1];
  const sd::LongType xStride4 = input.stridesOf()[dimID + 2];

  const sd::LongType zStride0 = output.stridesOf()[0];
  const sd::LongType zStride1 = output.stridesOf()[dimIC];
  const sd::LongType zStride2 = output.stridesOf()[dimID];
  const sd::LongType zStride3 = output.stridesOf()[dimID + 1];
  const sd::LongType zStride4 = output.stridesOf()[dimID + 2];

  const LongType coD = iC * oD;
  const LongType totalSlices = bS * coD;
  const LongType totalElems = totalSlices * oH * oW;
  const bool denseW = (zStride4 == 1 && xStride4 == 1 && factorW > 0 && oW == iW * factorW);

  up3dRunSpinOrParallel_(totalSlices, totalElems, [=](LongType start, LongType stop) {
    for (LongType slice = start; slice < stop; ++slice) {
      const LongType b = slice / coD;
      const LongType rem = slice % coD;
      const LongType c = rem / oD;
      const LongType d = rem % oD;
      const LongType xCoord2 = d / factorD;

      const T* xPlane = x + b * xStride0 + c * xStride1 + xCoord2 * xStride2;
      T* zPlane = z + b * zStride0 + c * zStride1 + d * zStride2;

      for (LongType h = 0; h < oH; ++h) {
        const LongType xCoord3 = h / factorH;
        const T* xRow = xPlane + xCoord3 * xStride3;
        T* zRow = zPlane + h * zStride3;
        if (denseW) {
          if (factorW == 1) {
            std::memcpy(zRow, xRow, static_cast<size_t>(oW) * sizeof(T));
          } else {
            for (LongType iw = 0; iw < iW; ++iw) {
              std::fill_n(zRow + iw * factorW, factorW, xRow[iw]);
            }
          }
        } else {
          for (LongType w = 0; w < oW; ++w) {
            zRow[w * zStride4] = xRow[(w / factorW) * xStride4];
          }
        }
      }
    }
  });
}

void ConvolutionUtils::upsampling3d(sd::graph::Context& block, NDArray& input, NDArray& output, const LongType factorD,
                                    const LongType factorH, const LongType factorW, const bool isNCDHW) {
  BUILD_SINGLE_SELECTOR(input.dataType(), upsampling3d_, (input, output, factorD, factorH, factorW, isNCDHW),
                        SD_COMMON_TYPES);
}

}  // namespace ops
}  // namespace sd
