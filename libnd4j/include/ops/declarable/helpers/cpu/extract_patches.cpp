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
//  @author sgazeos@gmail.com
//
#include <execution/Threads.h>
#include <ops/declarable/helpers/axis.h>
#include <system/Environment.h>

#include <algorithm>
#include <cstring>

#if NOT_EXCLUDED(OP_extract_image_patches)
namespace sd {
namespace detail {
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail

namespace ops {
namespace helpers {

template <typename T>
static void _extractPatches(NDArray* images, NDArray* output, int sizeRow, int sizeCol, int strideRow, int strideCol,
                            int rateRow, int rateCol, bool theSame) {
  const int ksizeRowsEffective = sizeRow + (sizeRow - 1) * (rateRow - 1);
  const int ksizeColsEffective = sizeCol + (sizeCol - 1) * (rateCol - 1);
  const sd::LongType batchCount = images->sizeAt(0);
  const sd::LongType rowDim = images->sizeAt(1);
  const sd::LongType colDim = images->sizeAt(2);
  const sd::LongType lastDim = images->sizeAt(3);
  const sd::LongType outRowDim = output->sizeAt(1);
  const sd::LongType outColDim = output->sizeAt(2);
  if (batchCount <= 0 || outRowDim <= 0 || outColDim <= 0 || lastDim <= 0) return;

  // SAME's leading pad (TF's extract_image_patches / conv SAME): the total pad that makes the shape
  // function's ceil(in / stride) output windows fit, split with the smaller half first.
  const sd::LongType rowCast =
      sd::math::sd_max<sd::LongType>(0, (outRowDim - 1) * strideRow + ksizeRowsEffective - rowDim) / 2;
  const sd::LongType colCast =
      sd::math::sd_max<sd::LongType>(0, (outColDim - 1) * strideCol + ksizeColsEffective - colDim) / 2;

  const T* inPtr = images->bufferAsT<T>();
  T* outPtr = output->bufferAsT<T>();
  const sd::LongType inS0 = images->strideAt(0);
  const sd::LongType inS1 = images->strideAt(1);
  const sd::LongType inS2 = images->strideAt(2);
  const sd::LongType inS3 = images->strideAt(3);
  const sd::LongType outS0 = output->strideAt(0);
  const sd::LongType outS1 = output->strideAt(1);
  const sd::LongType outS2 = output->strideAt(2);
  const sd::LongType outS3 = output->strideAt(3);
  const bool contigLast = (inS3 == 1 && outS3 == 1);
  const sd::LongType totalRows = batchCount * outRowDim;

  auto runRange = [&](sd::LongType startRow, sd::LongType stopRow) {
    for (sd::LongType br = startRow; br < stopRow; ++br) {
      const sd::LongType batch = br / outRowDim;
      const sd::LongType i = br - batch * outRowDim;
      const T* inBatch = inPtr + batch * inS0;
      T* outRowPtr = outPtr + batch * outS0 + i * outS1;

      const sd::LongType rowStart = i * strideRow - (theSame ? rowCast : 0);
      const sd::LongType rowEnd = theSame ? (rowStart + static_cast<sd::LongType>(sizeRow) * rateRow)
                                          : math::sd_min<sd::LongType>(rowStart + static_cast<sd::LongType>(sizeRow) * rateRow, rowDim);

      for (sd::LongType j = 0; j < outColDim; ++j) {
        T* outCell = outRowPtr + j * outS2;
        const sd::LongType colStart = j * strideCol - (theSame ? colCast : 0);
        const sd::LongType colEnd = theSame ? (colStart + static_cast<sd::LongType>(sizeCol) * rateCol)
                                            : math::sd_min<sd::LongType>(colStart + static_cast<sd::LongType>(sizeCol) * rateCol, colDim);
        sd::LongType pos = 0;
        for (sd::LongType row = rowStart; row < rowEnd; row += rateRow) {
          const bool rowValid = !theSame || (row >= 0 && row < rowDim);
          if (!rowValid) {
            const sd::LongType colSteps = (colEnd > colStart) ? ((colEnd - colStart + rateCol - 1) / rateCol) : 0;
            pos += colSteps * lastDim;
            continue;
          }
          const T* inRow = inBatch + row * inS1;
          for (sd::LongType col = colStart; col < colEnd; col += rateCol) {
            const bool colValid = !theSame || (col >= 0 && col < colDim);
            if (colValid) {
              const T* srcPix = inRow + col * inS2;
              if (contigLast) {
                std::memcpy(outCell + pos, srcPix, static_cast<size_t>(lastDim) * sizeof(T));
              } else {
                for (sd::LongType pixel = 0; pixel < lastDim; ++pixel) {
                  outCell[(pos + pixel) * outS3] = srcPix[pixel * inS3];
                }
              }
            }
            pos += lastDim;
          }
        }
      }
    }
  };

  const sd::LongType totalElems = output->lengthOf();
  const int maxMaster = std::max(1, static_cast<int>(sd::Environment::getInstance().maxMasterThreads()));
  if (totalRows <= 1 || totalElems < 4096 || maxMaster <= 1) {
    runRange(0, totalRows);
    return;
  }
  const bool useWide = (totalElems >= 65536);
  const int poolMax = useWide ? sd::detail::cpuWideSpinPoolMaxThreads() : 8;
  const int nW = static_cast<int>(std::min<sd::LongType>(
      totalRows, std::min<sd::LongType>(maxMaster, std::min<int>(useWide ? 16 : 8, std::max(1, poolMax)))));
  if (nW >= 2) {
    struct SpinCtx {
      decltype(runRange)* fn;
      sd::LongType total;
      int workers;
    } ctx{&runRange, totalRows, nW};
    auto spinFn = +[](int tid, void* raw) {
      auto* c = static_cast<SpinCtx*>(raw);
      const sd::LongType s0 = (static_cast<sd::LongType>(tid) * c->total) / c->workers;
      const sd::LongType s1 = (static_cast<sd::LongType>(tid + 1) * c->total) / c->workers;
      if (s0 < s1) (*c->fn)(s0, s1);
    };
    const bool ran = useWide ? sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &ctx)
                             : sd::detail::tryRunCpuDecodeSpinTasks(nW, spinFn, &ctx);
    if (ran) return;
  }

  auto func = PRAGMA_THREADS_FOR { runRange(static_cast<sd::LongType>(start), static_cast<sd::LongType>(stop)); };
  samediff::Threads::parallel_tad(func, 0, totalRows);
}

void extractPatches(sd::LaunchContext* context, NDArray* images, NDArray* output, int sizeRow, int sizeCol,
                    int stradeRow, int stradeCol, int rateRow, int rateCol, bool theSame) {
  auto xType = images->dataType();

  // the op admits ANY input type (same-mode output) and the CUDA helper dispatches SD_COMMON_TYPES, so the
  // pure data movement here covers BOOL as well, not just SD_NUMERIC_TYPES
  BUILD_SINGLE_SELECTOR(xType, _extractPatches,
                        (images, output, sizeRow, sizeCol, stradeRow, stradeCol, rateRow, rateCol, theSame),
                        SD_COMMON_TYPES);
}

BUILD_SINGLE_TEMPLATE( void _extractPatches,
                      (NDArray * input, NDArray* output, int sizeRow, int sizeCol, int stradeRow, int stradeCol,
                       int rateRow, int rateCol, bool theSame),
                      SD_COMMON_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif