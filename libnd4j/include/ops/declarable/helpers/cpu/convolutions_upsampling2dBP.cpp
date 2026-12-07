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
inline void up2dBpRunSpinOrParallel_(LongType totalRows, LongType totalOps, Fn&& fn) {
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

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
static void upsampling2dBP_(NDArray& gradO, NDArray& gradI, const bool isNCHW) {
  // gradO has shape [bS, iC, factorH*iH, factorW*iW ] (NCHW) or [bS, factorH*iH, factorW*iW, iC] (NHWC)
  // gradI has shape [bS, iC, iH, iW] (NCHW) or [bS, iH, iW, iC] (NHWC)

  using AccT = kernelspec::ExactDoubleOrFloat32AccT<X, Z>;
  const X* x = gradO.bufferAsT<X>();
  Z* z = gradI.bufferAsT<Z>();

  const sd::LongType dimIH = isNCHW ? 2 : 1;
  const sd::LongType dimIC = isNCHW ? 1 : 3;

  const sd::LongType bS = gradI.sizeAt(0);
  const sd::LongType iC = gradI.sizeAt(dimIC);
  const sd::LongType iH = gradI.sizeAt(dimIH);
  const sd::LongType iW = gradI.sizeAt(dimIH + 1);
  if (bS <= 0 || iC <= 0 || iH <= 0 || iW <= 0) return;

  const sd::LongType factorH = gradO.sizeAt(dimIH) / iH;
  const sd::LongType factorW = gradO.sizeAt(dimIH + 1) / iW;

  const sd::LongType xStride0 = gradO.stridesOf()[0];
  const sd::LongType xStride1 = gradO.stridesOf()[dimIC];
  const sd::LongType xStride2 = gradO.stridesOf()[dimIH];
  const sd::LongType xStride3 = gradO.stridesOf()[dimIH + 1];

  const sd::LongType zStride0 = gradI.stridesOf()[0];
  const sd::LongType zStride1 = gradI.stridesOf()[dimIC];
  const sd::LongType zStride2 = gradI.stridesOf()[dimIH];
  const sd::LongType zStride3 = gradI.stridesOf()[dimIH + 1];

  const LongType ciH = iC * iH;
  const LongType totalRows = bS * ciH;
  const LongType totalOps = totalRows * iW * std::max<LongType>(1, factorH * factorW);

  up2dBpRunSpinOrParallel_(totalRows, totalOps, [=](LongType start, LongType stop) {
    for (LongType row = start; row < stop; ++row) {
      const LongType b = row / ciH;
      const LongType rem = row % ciH;
      const LongType c = rem / iH;
      const LongType h = rem % iH;

      const X* pXBase = x + b * xStride0 + c * xStride1 + (h * factorH) * xStride2;
      Z* pZRow = z + b * zStride0 + c * zStride1 + h * zStride2;

      if (xStride3 == 1 && zStride3 == 1) {
        for (sd::LongType w = 0; w < iW; ++w) {
          const X* pXWin = pXBase + (w * factorW);
          AccT sum = static_cast<AccT>(0);
          for (sd::LongType dh = 0; dh < factorH; ++dh) {
            const X* pRow = pXWin + dh * xStride2;
            for (sd::LongType dw = 0; dw < factorW; ++dw) sum += static_cast<AccT>(pRow[dw]);
          }
          pZRow[w] = static_cast<Z>(sum);
        }
      } else {
        for (sd::LongType w = 0; w < iW; ++w) {
          const X* pXWin = pXBase + (w * factorW) * xStride3;
          AccT sum = static_cast<AccT>(0);
          for (sd::LongType dh = 0; dh < factorH; ++dh) {
            const X* pRow = pXWin + dh * xStride2;
            for (sd::LongType dw = 0; dw < factorW; ++dw) sum += static_cast<AccT>(pRow[dw * xStride3]);
          }
          pZRow[w * zStride3] = static_cast<Z>(sum);
        }
      }
    }
  });
}

void ConvolutionUtils::upsampling2dBP(sd::graph::Context& block, NDArray& gradO, NDArray& gradI,
                                      const bool isNCHW) {
  BUILD_DOUBLE_SELECTOR(gradO.dataType(), gradI.dataType(), upsampling2dBP_, (gradO, gradI, isNCHW), SD_COMMON_TYPES,
                        SD_FLOAT_TYPES);
}

}  // namespace ops
}  // namespace sd
