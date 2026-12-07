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
static void up2dRunSpinOrParallel_(LongType totalRows, LongType totalElems, Fn&& fn) {
  if (totalRows <= 0) return;
  if (totalRows <= 1 || totalElems <= 8192) {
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
  if (totalElems <= 131072) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {totalRows, static_cast<LongType>(cap), std::max<LongType>(2, totalElems / 8192)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, totalRows, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {totalRows, static_cast<LongType>(cap), std::max<LongType>(2, totalElems / 32768)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, totalRows, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, totalRows, 1, std::min<LongType>(totalRows, physMax));
}
}  // namespace

//////////////////////////////////////////////////////////////////////////
template <typename T>
static void upsampling2d_(NDArray& input, NDArray& output, const LongType factorH, const LongType factorW,
                          const bool isNCHW) {
  const T* x = input.bufferAsT<T>();
  T* z = output.bufferAsT<T>();

  const sd::LongType dimIH = isNCHW ? 2 : 1;
  const sd::LongType dimIC = isNCHW ? 1 : 3;

  const sd::LongType bS = input.sizeAt(0);
  const sd::LongType iC = input.sizeAt(dimIC);
  const sd::LongType iH = input.sizeAt(dimIH);
  const sd::LongType iW = input.sizeAt(dimIH + 1);
  const sd::LongType oH = output.sizeAt(dimIH);
  const sd::LongType oW = output.sizeAt(dimIH + 1);
  if (bS <= 0 || iC <= 0 || oH <= 0 || oW <= 0) return;

  const sd::LongType xStride0 = input.stridesOf()[0];
  const sd::LongType xStride1 = input.stridesOf()[dimIC];
  const sd::LongType xStride2 = input.stridesOf()[dimIH];
  const sd::LongType xStride3 = input.stridesOf()[dimIH + 1];

  const sd::LongType zStride0 = output.stridesOf()[0];
  const sd::LongType zStride1 = output.stridesOf()[dimIC];
  const sd::LongType zStride2 = output.stridesOf()[dimIH];
  const sd::LongType zStride3 = output.stridesOf()[dimIH + 1];

  const LongType totalElems = bS * iC * oH * oW;

  // Fast path: contiguous W (standard NCHW C-order) — zero per-pixel integer division, fill_n + row memcpy!
  if (zStride3 == 1 && xStride3 == 1 && factorH > 0 && factorW > 0 && oH == iH * factorH && oW == iW * factorW) {
    const LongType ciH = iC * iH;
    const LongType totalInRows = bS * ciH;
    const size_t oRowBytes = static_cast<size_t>(oW) * sizeof(T);
    up2dRunSpinOrParallel_(totalInRows, totalElems, [=](LongType start, LongType stop) {
      for (LongType row = start; row < stop; ++row) {
        const LongType b = row / ciH;
        const LongType rem = row % ciH;
        const LongType c = rem / iH;
        const LongType ih = rem % iH;
        const T* xRow = x + b * xStride0 + c * xStride1 + ih * xStride2;
        T* zBase = z + b * zStride0 + c * zStride1 + (ih * factorH) * zStride2;
        if (factorW == 1) {
          std::memcpy(zBase, xRow, oRowBytes);
        } else if (factorW == 2) {
          for (LongType iw = 0; iw < iW; ++iw) {
            const T v = xRow[iw];
            zBase[iw * 2] = v;
            zBase[iw * 2 + 1] = v;
          }
        } else {
          for (LongType iw = 0; iw < iW; ++iw) {
            std::fill_n(zBase + iw * factorW, factorW, xRow[iw]);
          }
        }
        for (LongType fh = 1; fh < factorH; ++fh) {
          std::memcpy(zBase + fh * zStride2, zBase, oRowBytes);
        }
      }
    });
    return;
  }

  // Fast path: contiguous C (standard NHWC C-order) — memcpy pixel chunks + repeat rows!
  if (!isNCHW && zStride1 == 1 && xStride1 == 1 && zStride3 == iC && xStride3 == iC &&
      factorH > 0 && factorW > 0 && oH == iH * factorH && oW == iW * factorW) {
    const LongType totalInRows = bS * iH;
    const size_t pxBytes = static_cast<size_t>(iC) * sizeof(T);
    const size_t rowBytes = static_cast<size_t>(oW * iC) * sizeof(T);
    up2dRunSpinOrParallel_(totalInRows, totalElems, [=](LongType start, LongType stop) {
      for (LongType row = start; row < stop; ++row) {
        const LongType b = row / iH;
        const LongType ih = row % iH;
        const T* xRow = x + b * xStride0 + ih * xStride2;
        T* zBase = z + b * zStride0 + (ih * factorH) * zStride2;
        for (LongType iw = 0; iw < iW; ++iw) {
          const T* srcPx = xRow + iw * iC;
          T* dstBase = zBase + (iw * factorW) * iC;
          for (LongType fw = 0; fw < factorW; ++fw) {
            std::memcpy(dstBase + fw * iC, srcPx, pxBytes);
          }
        }
        for (LongType fh = 1; fh < factorH; ++fh) {
          std::memcpy(zBase + fh * zStride2, zBase, rowBytes);
        }
      }
    });
    return;
  }

  // General strided path (hoisted h / factorH outside w loop).
  const LongType coH = iC * oH;
  const LongType totalRows = bS * coH;
  up2dRunSpinOrParallel_(totalRows, totalElems, [=](LongType start, LongType stop) {
    for (LongType row = start; row < stop; ++row) {
      const LongType b = row / coH;
      const LongType rem = row % coH;
      const LongType c = rem / oH;
      const LongType h = rem % oH;
      const LongType xCoord2 = h / factorH;
      const T* xRow = x + b * xStride0 + c * xStride1 + xCoord2 * xStride2;
      T* zRow = z + b * zStride0 + c * zStride1 + h * zStride2;
      for (LongType w = 0; w < oW; ++w) {
        zRow[w * zStride3] = xRow[(w / factorW) * xStride3];
      }
    }
  });
}

void ConvolutionUtils::upsampling2d(sd::graph::Context& block, NDArray& input, NDArray& output, const LongType factorH,
                                    const LongType factorW, const bool isNCHW) {
  BUILD_SINGLE_SELECTOR(input.dataType(), upsampling2d_, (input, output, factorH, factorW, isNCHW), SD_COMMON_TYPES);
}

}  // namespace ops
}  // namespace sd
