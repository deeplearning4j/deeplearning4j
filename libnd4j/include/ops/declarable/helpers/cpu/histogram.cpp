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
// @author raver119@gmail.com
//
#include <execution/Threads.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/histogram.h>
#include <system/Environment.h>
#include <system/selective_rendering.h>

#include <algorithm>
#include <cstring>
#include <vector>
#if NOT_EXCLUDED(OP_histogram)
namespace sd {
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

// Each worker counts a contiguous share of the elements into a histogram of its own, so no two workers touch a bin;
// the histograms are added up afterwards. Workers are kept to this many counters in all, so a histogram with very many
// bins is counted by few workers (one, from this many bins on) instead of by a table of partial histograms.
static constexpr LongType HISTOGRAM_MAX_PARTIAL_COUNTERS = static_cast<LongType>(1) << 22;

// counts[b] += the number of elements of the input in bin b; counts is dense and holds numBins counters
template <typename X>
static void histogram_(NDArray &input, LongType numBins, double low, double high, LongType *counts) {
  const LongType length = input.lengthOf();
  if (length <= 0) return;
  const double binWidth = histogramBinWidth(low, high, numBins);

  const X *x = input.bufferAsT<X>();
  auto xShapeInfo = input.shapeInfo();
  const LongType rank = shape::rank(xShapeInfo);
  const LongType *xShape = shape::shapeOf(xShapeInfo);
  const LongType *xStride = shape::stride(xShapeInfo);
  // packed elements (C or F order, a view of them too) are the buffer's first length entries: the order a histogram
  // counts them in does not matter. Any other layout is walked through its strides.
  const bool packed = shape::strideDescendingCAscendingF(xShapeInfo);

  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physMax = std::min(16, envMax);
  const LongType maxByBins = std::max<LongType>(1, HISTOGRAM_MAX_PARTIAL_COUNTERS / numBins);
  const size_t totalBytes = static_cast<size_t>(length) * sizeof(X);

  int workers = 1;
  if (length > 8192 && maxByBins > 1) {
    if (totalBytes <= 524288) {
      const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
      workers = static_cast<int>(
          std::min<LongType>({static_cast<LongType>(cap), maxByBins, std::max<LongType>(2, length / 8192)}));
    } else {
      const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
      workers = static_cast<int>(
          std::min<LongType>({static_cast<LongType>(cap), maxByBins, std::max<LongType>(2, length / 16384)}));
    }
  }

  auto countRange = [&](LongType from, LongType to, LongType *mine) {
    if (packed) {
      for (LongType i = from; i < to; i++) mine[histogramBin(static_cast<double>(x[i]), low, binWidth, numBins)]++;
    } else {
      LongType coords[SD_MAX_RANK];
      for (LongType i = from; i < to; i++) {
        LongType xOffset;
        INDEX2COORDS(i, rank, xShape, coords);
        COORDS2INDEX(rank, xStride, coords, xOffset);
        mine[histogramBin(static_cast<double>(x[xOffset]), low, binWidth, numBins)]++;
      }
    }
  };

  if (workers <= 1) {
    countRange(0, length, counts);
    return;
  }

  // worker 0 counts into counts itself, the others into their rows of partial
  std::vector<LongType> partial(static_cast<size_t>(workers - 1) * static_cast<size_t>(numBins), 0);
  using CountFnT = decltype(countRange);
  struct SpinCtx {
    CountFnT *fn;
    LongType length;
    LongType numBins;
    int workers;
    LongType *counts;
    LongType *partial;
  };
  SpinCtx ctx{&countRange, length, numBins, workers, counts, partial.data()};
  auto spinFn = +[](int taskId, void *raw) {
    const auto *c = static_cast<const SpinCtx *>(raw);
    LongType *mine = taskId == 0 ? c->counts : c->partial + static_cast<size_t>(taskId - 1) * c->numBins;
    const LongType from = c->length * taskId / c->workers;
    const LongType to = c->length * (taskId + 1) / c->workers;
    if (from < to) (*c->fn)(from, to, mine);
  };
  bool ran = (totalBytes <= 524288) ? sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)
                                    : sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx);
  if (!ran) {
    auto func = PRAGMA_THREADS_DO { spinFn(static_cast<int>(thread_id), &ctx); };
    samediff::Threads::parallel_do(func, workers);
  }

  for (int w = 1; w < workers; w++) {
    const LongType *row = partial.data() + static_cast<size_t>(w - 1) * static_cast<size_t>(numBins);
    for (LongType b = 0; b < numBins; b++) counts[b] += row[b];
  }
}

// The counts go to the output through assign: it casts them to the output's integer type and stores each through the
// output's own strides.
void histogramHelper(sd::LaunchContext *context, NDArray &input, NDArray &output) {
  const LongType numBins = output.lengthOf();
  if (numBins == 0) return;
  if (input.lengthOf() == 0) {
    output.nullify();
    return;
  }

  NDArray *min = input.reduceNumber(reduce::SameOps::Min);
  NDArray *max = input.reduceNumber(reduce::SameOps::Max);
  const double minValue = min->e<double>(0);
  const double maxValue = max->e<double>(0);
  delete min;
  delete max;

  const bool outDenseC = shape::strideDescendingCAscendingF(output.shapeInfo()) &&
                         (output.rankOf() <= 1 || output.ordering() == 'c');
  if (outDenseC && output.dataType() == DataType::INT64) {
    LongType *outCounts = output.bufferAsT<LongType>();
    std::fill_n(outCounts, numBins, static_cast<LongType>(0));
    BUILD_SINGLE_SELECTOR(input.dataType(), histogram_,
                          (input, numBins, minValue, maxValue, outCounts), SD_NUMERIC_TYPES);
    return;
  }

  std::vector<LongType> countsVec(static_cast<size_t>(numBins), 0);
  BUILD_SINGLE_SELECTOR(input.dataType(), histogram_,
                        (input, numBins, minValue, maxValue, countsVec.data()), SD_NUMERIC_TYPES);
  if (outDenseC && output.dataType() == DataType::INT32) {
    int *outBuf = output.bufferAsT<int>();
    for (LongType b = 0; b < numBins; ++b) outBuf[b] = static_cast<int>(countsVec[b]);
    return;
  }

  // Fallback for strided or other integer output types.
  std::vector<LongType> countsShape(shape::shapeOf(output.shapeInfo()),
                                    shape::shapeOf(output.shapeInfo()) + shape::rank(output.shapeInfo()));
  NDArray counts('c', countsShape, DataType::INT64, context);
  std::memcpy(counts.bufferAsT<LongType>(), countsVec.data(), static_cast<size_t>(numBins) * sizeof(LongType));
  output.assign(&counts);
}
}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
