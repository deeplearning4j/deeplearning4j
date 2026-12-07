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
//  @author George A. Shulinok <sgazeos@gmail.com>
//
#include <execution/KernelStatusRecord.h>
#include <execution/Threads.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/matrix_band.h>
#include <system/Environment.h>

#include <algorithm>
#include <cstring>
#include <type_traits>
#if NOT_EXCLUDED(OP_matrix_band_part)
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

inline bool matrixBandDenseC_(const sd::LongType* shapeInfo) {
  return shape::strideDescendingCAscendingF(const_cast<sd::LongType*>(shapeInfo)) &&
         (shape::rank(shapeInfo) <= 1 || shape::order(shapeInfo) == 'c');
}

template <typename Fn>
void matrixBandRunSpinOrParallel_(LongType workItems, size_t totalBytes, Fn&& fn) {
  if (workItems <= 0) return;
  if (workItems <= 1 || totalBytes <= 65536) {
    fn(0, workItems);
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
  if (totalBytes <= 1048576) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {workItems, static_cast<LongType>(cap),
         std::max<LongType>(2, static_cast<LongType>(totalBytes / 32768))}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {workItems, static_cast<LongType>(cap),
         std::max<LongType>(2, static_cast<LongType>(totalBytes / 65536))}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto func = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(func, 0, workItems, 1, std::min<LongType>(workItems, physMax));
}

}  // namespace

// Every element is read and written through its own operand's strides, so
// views, F-order and in-place (input == output) all take the same path. The
// last two coordinates are the matrix row and column; leading ones are batch.
// Threads split the C-order element range, sized by element count like any
// element-wise op, so a few long rows or many short ones use the whole pool.
// Each thread decodes a row's leading coordinates once per row it touches and
// walks that row's columns by each operand's last-axis stride.
template <typename T>
static void matrixBandPart_(NDArray* input, NDArray* output, LongType lowerBand, LongType upperBand) {
  const LongType length = input->lengthOf();
  if (length == 0) return;
  const T* x = input->bufferAsT<T>();
  T* z = output->bufferAsT<T>();

  const int rank = input->rankOf();
  const auto shape = input->shapeOf();
  const LongType columns = shape[rank - 1];
  const size_t totalBytes = static_cast<size_t>(length) * sizeof(T) * 2;

  // Dense C-order fast path: zero-fill outside band and memcpy kept band span per row.
  if (rank >= 2 && matrixBandDenseC_(input->shapeInfo()) && matrixBandDenseC_(output->shapeInfo())) {
    const LongType rows = shape[rank - 2];
    const LongType numRows = length / columns;
    const bool inPlace = (x == z);
    const T zero = static_cast<T>(0);

    matrixBandRunSpinOrParallel_(numRows, totalBytes, [=](LongType start, LongType stop) {
      for (LongType rIdx = start; rIdx < stop; ++rIdx) {
        const LongType row = rIdx % rows;
        LongType cStart = lowerBand >= 0 ? std::max<LongType>(0, row - lowerBand) : 0;
        LongType cEnd = upperBand >= 0 ? std::min<LongType>(columns, row + upperBand + 1) : columns;
        if (cStart > columns) cStart = columns;
        if (cEnd < 0) cEnd = 0;
        if (cStart > cEnd) cStart = cEnd;

        T* zRow = z + rIdx * columns;
        if (cStart > 0) std::fill_n(zRow, cStart, zero);
        if (!inPlace && cEnd > cStart) {
          const T* xRow = x + rIdx * columns;
          std::memcpy(zRow + cStart, xRow + cStart, static_cast<size_t>(cEnd - cStart) * sizeof(T));
        }
        if (cEnd < columns) std::fill_n(zRow + cEnd, columns - cEnd, zero);
      }
    });
    return;
  }

  const auto xStrides = input->stridesOf();
  const auto zStrides = output->stridesOf();
  const LongType xColumnStride = xStrides[rank - 1];
  const LongType zColumnStride = zStrides[rank - 1];

  matrixBandRunSpinOrParallel_(length, totalBytes, [=](LongType start, LongType stop) {
    LongType coords[SD_MAX_RANK] = {};
    LongType linear = start;
    while (linear < stop) {
      const LongType rowIndex = linear / columns;
      const LongType firstColumn = linear % columns;
      const LongType lastColumn = stop - linear < columns - firstColumn ? firstColumn + (stop - linear) : columns;
      LongType xOffset = 0;
      LongType zOffset = 0;
      INDEX2COORDS(rowIndex, rank - 1, shape, coords);
      COORDS2INDEX(rank - 1, xStrides, coords, xOffset);
      COORDS2INDEX(rank - 1, zStrides, coords, zOffset);

      const LongType row = coords[rank - 2];
      for (LongType column = firstColumn; column < lastColumn; ++column) {
        const bool outsideLower = lowerBand >= 0 && row - column > lowerBand;
        const bool outsideUpper = upperBand >= 0 && column - row > upperBand;
        z[zOffset + column * zColumnStride] =
            outsideLower || outsideUpper ? static_cast<T>(0) : x[xOffset + column * xColumnStride];
      }
      linear += lastColumn - firstColumn;
    }
  });
}

void matrixBandPart(LaunchContext* context, NDArray* input, NDArray* output, LongType lowerBand,
                    LongType upperBand) {
  BUILD_SINGLE_SELECTOR(input->dataType(), matrixBandPart_, (input, output, lowerBand, upperBand), SD_COMMON_TYPES);
}

[[noreturn]] static void refuseBandBound(int32_t code, LongType bound, LongType limit) {
  KernelStatusReport report;
  report.code = code;
  report.position = bound;
  report.limit = limit;
  throwKernelStatus(report);
}

// Every CPU buffer is the host's: the bounds are read there, through their own dtype, and a refused one throws at the
// call with the text the CUDA record renders.
void matrixBandPart(LaunchContext* context, NDArray* input, NDArray* output, NDArray* lowerBand, NDArray* upperBand) {
  const LongType lower = integerScalarAsLong(lowerBand->buffer(), lowerBand->dataType());
  const LongType upper = integerScalarAsLong(upperBand->buffer(), upperBand->dataType());
  const LongType rows = input->sizeAt(-2);
  const LongType columns = input->sizeAt(-1);
  if (!matrixBandBoundAdmits(lower, rows)) refuseBandBound(KERNEL_STATUS_MATRIX_BAND_LOWER, lower, rows);
  if (!matrixBandBoundAdmits(upper, columns)) refuseBandBound(KERNEL_STATUS_MATRIX_BAND_UPPER, upper, columns);
  matrixBandPart(context, input, output, lower, upper);
}

BUILD_SINGLE_TEMPLATE(void matrixBandPart_,
                      (NDArray * input, NDArray* output, LongType lowerBand, LongType upperBand),
                      SD_COMMON_TYPES);
}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
