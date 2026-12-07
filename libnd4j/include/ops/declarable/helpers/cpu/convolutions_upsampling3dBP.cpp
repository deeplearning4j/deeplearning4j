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
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <ops/declarable/helpers/convolutions.h>
#include <ops/op_types.h>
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

namespace {
template <typename Fn>
inline void up3dBpRunSpinOrParallel_(LongType totalSlices, LongType totalOps, Fn&& fn) {
  if (totalSlices <= 0) return;
  const int physMax = std::max(1, Environment::getInstance().maxMasterThreads());
  if (totalSlices <= 1 || physMax <= 1 || totalOps < 16384) {
    fn(0, totalSlices);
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
        {totalSlices, static_cast<LongType>(cap), std::max<LongType>(2, totalOps / 16384)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, totalSlices, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {totalSlices, static_cast<LongType>(cap), std::max<LongType>(2, totalOps / 32768)}));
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
template <typename X, typename Z>
static void upsampling3dBP_(NDArray& gradO, NDArray& gradI, const bool isNCDHW) {
  using AccT = kernelspec::ExactDoubleOrFloat32AccT<X, Z>;
  const X* x = gradO.bufferAsT<X>();
  Z* z = gradI.bufferAsT<Z>();

  const sd::LongType dimID = isNCDHW ? 2 : 1;
  const sd::LongType dimIC = isNCDHW ? 1 : 4;

  const sd::LongType bS = gradI.sizeAt(0);
  const sd::LongType iC = gradI.sizeAt(dimIC);
  const sd::LongType iD = gradI.sizeAt(dimID);
  const sd::LongType iH = gradI.sizeAt(dimID + 1);
  const sd::LongType iW = gradI.sizeAt(dimID + 2);
  if (bS <= 0 || iC <= 0 || iD <= 0 || iH <= 0 || iW <= 0) return;

  const sd::LongType factorD = gradO.sizeAt(dimID) / iD;
  const sd::LongType factorH = gradO.sizeAt(dimID + 1) / iH;
  const sd::LongType factorW = gradO.sizeAt(dimID + 2) / iW;

  const sd::LongType xStride0 = gradO.stridesOf()[0];
  const sd::LongType xStride1 = gradO.stridesOf()[dimIC];
  const sd::LongType xStride2 = gradO.stridesOf()[dimID];
  const sd::LongType xStride3 = gradO.stridesOf()[dimID + 1];
  const sd::LongType xStride4 = gradO.stridesOf()[dimID + 2];

  const sd::LongType zStride0 = gradI.stridesOf()[0];
  const sd::LongType zStride1 = gradI.stridesOf()[dimIC];
  const sd::LongType zStride2 = gradI.stridesOf()[dimID];
  const sd::LongType zStride3 = gradI.stridesOf()[dimID + 1];
  const sd::LongType zStride4 = gradI.stridesOf()[dimID + 2];

  const LongType ciD = iC * iD;
  const LongType totalSlices = bS * ciD;
  const LongType totalOps = totalSlices * iH * iW * std::max<LongType>(1, factorD * factorH * factorW);

  up3dBpRunSpinOrParallel_(totalSlices, totalOps, [=](LongType start, LongType stop) {
    for (LongType slice = start; slice < stop; ++slice) {
      const LongType b = slice / ciD;
      const LongType rem = slice % ciD;
      const LongType c = rem / iD;
      const LongType d = rem % iD;

      const X* pXBaseD = x + b * xStride0 + c * xStride1 + (d * factorD) * xStride2;
      Z* pZBaseD = z + b * zStride0 + c * zStride1 + d * zStride2;

      if (xStride4 == 1 && zStride4 == 1) {
        for (sd::LongType h = 0; h < iH; ++h) {
          const X* pXBaseH = pXBaseD + (h * factorH) * xStride3;
          Z* pZRow = pZBaseD + h * zStride3;
          for (sd::LongType w = 0; w < iW; ++w) {
            const X* pXWin = pXBaseH + (w * factorW);
            AccT sum = static_cast<AccT>(0);
            for (sd::LongType dd = 0; dd < factorD; ++dd) {
              const X* pXD = pXWin + dd * xStride2;
              for (sd::LongType dh = 0; dh < factorH; ++dh) {
                const X* pXH = pXD + dh * xStride3;
                for (sd::LongType dw = 0; dw < factorW; ++dw) sum += static_cast<AccT>(pXH[dw]);
              }
            }
            pZRow[w] = static_cast<Z>(sum);
          }
        }
      } else {
        for (sd::LongType h = 0; h < iH; ++h) {
          const X* pXBaseH = pXBaseD + (h * factorH) * xStride3;
          Z* pZRow = pZBaseD + h * zStride3;
          for (sd::LongType w = 0; w < iW; ++w) {
            const X* pXWin = pXBaseH + (w * factorW) * xStride4;
            AccT sum = static_cast<AccT>(0);
            for (sd::LongType dd = 0; dd < factorD; ++dd) {
              const X* pXD = pXWin + dd * xStride2;
              for (sd::LongType dh = 0; dh < factorH; ++dh) {
                const X* pXH = pXD + dh * xStride3;
                for (sd::LongType dw = 0; dw < factorW; ++dw) sum += static_cast<AccT>(pXH[dw * xStride4]);
              }
            }
            pZRow[w * zStride4] = static_cast<Z>(sum);
          }
        }
      }
    }
  });
}

void ConvolutionUtils::upsampling3dBP(sd::graph::Context& block, NDArray& gradO, NDArray& gradI,
                                      const bool isNCHW) {
  BUILD_DOUBLE_SELECTOR(gradO.dataType(), gradI.dataType(), upsampling3dBP_, (gradO, gradI, isNCHW), SD_COMMON_TYPES,
                        SD_FLOAT_TYPES);
}

}  // namespace ops
}  // namespace sd
