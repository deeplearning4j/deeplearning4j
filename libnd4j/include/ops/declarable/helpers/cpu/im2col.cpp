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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 19.09.2018
//
#include <execution/Threads.h>
#include <ops/declarable/helpers/im2col.h>
#include <system/Environment.h>
#include <algorithm>
#include <cstring>
#include <type_traits>
#if NOT_EXCLUDED(OP_im2col)
namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {
template <typename Fn>
static void im2colRunSpinOrParallel_(LongType totalRows, LongType totalElems, Fn&& fn) {
  if (totalRows <= 1 || totalElems <= 8192) {
    if (totalRows > 0) fn(0, totalRows);
    return;
  }
  const LongType envMax = std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads()));
  const LongType physMax = std::min<LongType>(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    LongType totalRows;
    int numTasks;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->totalRows / c->numTasks;
    const LongType rem = c->totalRows % c->numTasks;
    const LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (totalElems <= 65536) {
    const int numTasks = static_cast<int>(std::min<LongType>({totalRows, physMax, 8}));
    if (numTasks > 1) {
      SpinCtx ctx{&fn, totalRows, numTasks};
      if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  } else {
    const int numTasks = static_cast<int>(std::min<LongType>(totalRows, physMax));
    if (numTasks > 1) {
      SpinCtx ctx{&fn, totalRows, numTasks};
      if (sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_tad(work, 0, totalRows, 1, std::min<LongType>(totalRows, physMax));
}
}  // namespace

//////////////////////////////////////////////////////////////////////////
template <typename T>
static void im2col_(sd::LaunchContext& context, NDArray& input, NDArray& output, const LongType kH,
                    const LongType kW, const LongType sH, const LongType sW, const LongType pH, const LongType pW,
                    const LongType dH, const LongType dW, NDArray& arrZeroPadVal) {
  // input [bS, iC, iH, iW] is convoluted to output [bS, iC, kH, kW, oH, oW]
  if(input.rankOf() != 4) {
    THROW_EXCEPTION("ops::helpers::im2col: input array must have rank = 4");
  }

  if(output.rankOf() != 6) {
    THROW_EXCEPTION("ops::helpers::im2col: output array must have rank = 6");
  }




  auto imBuff = static_cast<T const*>(input.buffer());
  auto colBuff = static_cast<T*>(output.buffer());
  auto imShapeBuffer = input.shapeInfo();
  auto colShapeBuffer = output.shapeInfo();
  auto colShape = shape::shapeOf(colShapeBuffer);
  auto colStride = shape::stride(colShapeBuffer);
  auto imShape = shape::shapeOf(imShapeBuffer);
  auto imStride = shape::stride(imShapeBuffer);

  const T zeroPadVal = arrZeroPadVal.e<T>(0);

  const LongType bS = imShape[0];
  const LongType iC = imShape[1];
  const LongType iH = imShape[2];
  const LongType iW = imShape[3];
  const LongType oH = colShape[4];
  const LongType oW = colShape[5];
  const sd::LongType colStride0 = colStride[0];
  const sd::LongType colStride1 = colStride[1];
  const sd::LongType colStride2 = colStride[2];
  const sd::LongType colStride3 = colStride[3];
  const sd::LongType colStride4 = colStride[4];
  const sd::LongType colStride5 = colStride[5];
  const sd::LongType imStride0 = imStride[0];
  const sd::LongType imStride1 = imStride[1];
  const sd::LongType imStride2 = imStride[2];
  const sd::LongType imStride3 = imStride[3];

  const LongType totalSlices = bS * iC * kH * kW;
  const LongType totalElems = totalSlices * oH * oW;
  if (totalSlices <= 0 || oH <= 0 || oW <= 0) return;

  const LongType khkw = kH * kW;
  const LongType cKhKw = iC * khkw;
  const bool denseRowCopy = (sW == 1 && colStride5 == 1 && imStride3 == 1);
  const bool denseColRow = (colStride5 == 1);

  im2colRunSpinOrParallel_(totalSlices, totalElems, [=](LongType start, LongType stop) {
    for (LongType slice = start; slice < stop; ++slice) {
      const LongType b = slice / cKhKw;
      const LongType rem0 = slice % cKhKw;
      const LongType c = rem0 / khkw;
      const LongType rem1 = rem0 % khkw;
      const LongType kRow = rem1 / kW;
      const LongType kCol = rem1 % kW;

      T* colSlice = colBuff + b * colStride0 + c * colStride1 + kRow * colStride2 + kCol * colStride3;
      const T* imPlane = imBuff + b * imStride0 + c * imStride1;
      const LongType baseH = -pH + kRow * dH;
      const LongType baseW = -pW + kCol * dW;

      // Compute valid colW range [colWStart, colWEnd) where 0 <= baseW + colW * sW < iW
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

      for (LongType colH = 0; colH < oH; ++colH) {
        T* colRow = colSlice + colH * colStride4;
        const LongType imRow = baseH + colH * sH;
        if (imRow < 0 || imRow >= iH) {
          if (denseColRow) {
            std::fill_n(colRow, oW, zeroPadVal);
          } else {
            for (LongType colW = 0; colW < oW; ++colW) colRow[colW * colStride5] = zeroPadVal;
          }
          continue;
        }
        const T* imRowPtr = imPlane + imRow * imStride2;
        if (sW > 0) {
          if (denseColRow) {
            if (colWStart > 0) std::fill_n(colRow, colWStart, zeroPadVal);
            const LongType validCount = colWEnd - colWStart;
            if (validCount > 0) {
              if (denseRowCopy) {
                std::memcpy(colRow + colWStart, imRowPtr + (baseW + colWStart),
                            static_cast<size_t>(validCount) * sizeof(T));
              } else {
                const LongType imStep = sW * imStride3;
                const T* src = imRowPtr + (baseW + colWStart * sW) * imStride3;
                T* dst = colRow + colWStart;
                for (LongType j = 0; j < validCount; ++j, src += imStep) dst[j] = *src;
              }
            }
            if (colWEnd < oW) std::fill_n(colRow + colWEnd, oW - colWEnd, zeroPadVal);
          } else {
            for (LongType colW = 0; colW < colWStart; ++colW) colRow[colW * colStride5] = zeroPadVal;
            const LongType imStep = sW * imStride3;
            const T* src = imRowPtr + (baseW + colWStart * sW) * imStride3;
            for (LongType colW = colWStart; colW < colWEnd; ++colW, src += imStep) {
              colRow[colW * colStride5] = *src;
            }
            for (LongType colW = colWEnd; colW < oW; ++colW) colRow[colW * colStride5] = zeroPadVal;
          }
        } else {
          for (LongType colW = 0; colW < oW; ++colW) {
            const LongType imCol = baseW + colW * sW;
            colRow[colW * colStride5] =
                (imCol < 0 || imCol >= iW) ? zeroPadVal : imRowPtr[imCol * imStride3];
          }
        }
      }
    }
  });
}

void im2col(sd::LaunchContext& context, NDArray& im, NDArray& col, const LongType kH, const LongType kW,
            const LongType sH, const LongType sW, const LongType pH, const LongType pW, const LongType dH,
            const LongType dW, NDArray& arrZeroPadVal) {

  // col is always allocated with im's own dtype (conv2d_/depthwiseConv2d_ create it that way), so an
  // integer input needs im2col_<int> too: it only copies/zero-pads elements, no arithmetic that would
  // need widening. The float cast for the convolution product happens later, in MmulHelper's mixed-type
  // GEMM/tensorDot.
  BUILD_SINGLE_SELECTOR(im.dataType(), im2col_, (context, im, col, kH, kW, sH, sW, pH, pW, dH, dW, arrZeroPadVal),
                        SD_COMMON_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif