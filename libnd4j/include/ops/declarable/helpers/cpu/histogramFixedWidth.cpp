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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 31.08.2018
//
#include <execution/Threads.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/histogramFixedWidth.h>
#include <system/Environment.h>

#include <algorithm>
#include <type_traits>
#include <vector>
#if NOT_EXCLUDED(OP_histogram_fixed_width)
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

inline bool hfwDenseC_(const sd::LongType* shapeInfo) {
  return shape::strideDescendingCAscendingF(const_cast<sd::LongType*>(shapeInfo)) &&
         (shape::rank(shapeInfo) <= 1 || shape::order(shapeInfo) == 'c');
}

template <typename T>
inline sd::LongType hfwFloatBin_(T value, T leftEdge, T binWidth, T secondEdge, T lastButOneEdge, int nbins) {
  if (value < secondEdge) return 0;
  if (value >= lastButOneEdge) return nbins - 1;
  return static_cast<sd::LongType>((value - leftEdge) / binWidth);
}

}  // namespace

template <typename T>
void histogramFixedWidth_(NDArray& input, NDArray& range, NDArray& output) {
  const int nbins = static_cast<int>(output.lengthOf());
  if (nbins <= 0) return;

  // The edges in T, as the CUDA launcher reads them: exact for integer storage (a double rounds an INT64 edge above
  // 2^53), and the same value as before for float storage.
  const T leftEdge = range.e<T>(0);
  const T rightEdge = range.e<T>(1);

  const sd::LongType inputLength = input.lengthOf();
  std::vector<sd::LongType> counts(static_cast<size_t>(nbins), 0);

  if (inputLength > 0) {
    const T* x = input.bufferAsT<T>();
    const sd::LongType* xSI = input.shapeInfo();
    // Histogram counts are order-independent: any packed layout (C or F) reads x[0..inputLength) directly.
    const bool packed = shape::strideDescendingCAscendingF(const_cast<sd::LongType*>(xSI));
    const int xRank = shape::rank(xSI);
    const sd::LongType* xShape = shape::shapeOf(xSI);
    const sd::LongType* xStride = shape::stride(xSI);

    auto accumulateRange = [&](sd::LongType start, sd::LongType stop, sd::LongType* dst) {
      if constexpr (std::is_integral<T>::value && !std::is_same<T, bool>::value) {
        if (packed) {
          for (sd::LongType i = start; i < stop; ++i) {
            ++dst[histogramFixedWidthIntegerBin<T>(x[i], leftEdge, rightEdge, nbins)];
          }
        } else {
          sd::LongType coords[SD_MAX_RANK];
          for (sd::LongType i = start; i < stop; ++i) {
            sd::LongType off;
            INDEX2COORDS(i, xRank, xShape, coords);
            COORDS2INDEX(xRank, xStride, coords, off);
            ++dst[histogramFixedWidthIntegerBin<T>(x[off], leftEdge, rightEdge, nbins)];
          }
        }
      } else {
        const T binWidth = (rightEdge - leftEdge) / nbins;
        const T secondEdge = leftEdge + binWidth;
        const T lastButOneEdge = rightEdge - binWidth;
        if (packed) {
          for (sd::LongType i = start; i < stop; ++i) {
            ++dst[hfwFloatBin_<T>(x[i], leftEdge, binWidth, secondEdge, lastButOneEdge, nbins)];
          }
        } else {
          sd::LongType coords[SD_MAX_RANK];
          for (sd::LongType i = start; i < stop; ++i) {
            sd::LongType off;
            INDEX2COORDS(i, xRank, xShape, coords);
            COORDS2INDEX(xRank, xStride, coords, off);
            ++dst[hfwFloatBin_<T>(x[off], leftEdge, binWidth, secondEdge, lastButOneEdge, nbins)];
          }
        }
      }
    };

    const size_t totalBytes = static_cast<size_t>(inputLength) * sizeof(T);
    const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
    const int physMax = std::min(16, envMax);
    const sd::LongType maxWorkersByBins = std::max<sd::LongType>(1, (static_cast<sd::LongType>(1) << 20) / nbins);

    int workers = 1;
    if (inputLength > 8192 && maxWorkersByBins > 1) {
      if (totalBytes <= 524288) {
        const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
        workers = static_cast<int>(std::min<sd::LongType>(
            {static_cast<sd::LongType>(cap), maxWorkersByBins, std::max<sd::LongType>(2, inputLength / 8192)}));
      } else {
        const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
        workers = static_cast<int>(std::min<sd::LongType>(
            {static_cast<sd::LongType>(cap), maxWorkersByBins, std::max<sd::LongType>(2, inputLength / 16384)}));
      }
    }

    if (workers <= 1) {
      accumulateRange(0, inputLength, counts.data());
    } else {
      std::vector<sd::LongType> partial(static_cast<size_t>(workers - 1) * static_cast<size_t>(nbins), 0);
      using AccFnT = decltype(accumulateRange);
      struct SpinCtx {
        AccFnT* acc;
        sd::LongType length;
        int workers;
        int nbins;
        sd::LongType* counts;
        sd::LongType* partial;
      };
      SpinCtx ctx{&accumulateRange, inputLength, workers, nbins, counts.data(), partial.data()};
      auto spinFn = +[](int taskId, void* raw) {
        const auto* c = static_cast<const SpinCtx*>(raw);
        const sd::LongType base = c->length / c->workers;
        const sd::LongType rem = c->length % c->workers;
        const sd::LongType st = taskId * base + (taskId < rem ? taskId : rem);
        const sd::LongType en = st + base + (taskId < rem ? 1 : 0);
        if (st < en) {
          sd::LongType* mine = taskId == 0 ? c->counts : c->partial + static_cast<size_t>(taskId - 1) * c->nbins;
          (*c->acc)(st, en, mine);
        }
      };
      bool ran = (totalBytes <= 524288) ? sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)
                                        : sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx);
      if (!ran) {
        auto func = PRAGMA_THREADS_DO { spinFn(static_cast<int>(thread_id), &ctx); };
        samediff::Threads::parallel_do(func, workers);
      }
      for (int w = 1; w < workers; ++w) {
        const sd::LongType* row = partial.data() + static_cast<size_t>(w - 1) * static_cast<size_t>(nbins);
        for (int b = 0; b < nbins; ++b) counts[b] += row[b];
      }
    }
  }

  // Write the final bin counts once.
  if (hfwDenseC_(output.shapeInfo())) {
    if (output.dataType() == DataType::INT64) {
      sd::LongType* outBuf = output.bufferAsT<sd::LongType>();
      for (int b = 0; b < nbins; ++b) outBuf[b] = counts[b];
      return;
    }
    if (output.dataType() == DataType::INT32) {
      int* outBuf = output.bufferAsT<int>();
      for (int b = 0; b < nbins; ++b) outBuf[b] = static_cast<int>(counts[b]);
      return;
    }
  }
  for (int b = 0; b < nbins; ++b) {
    output.p<sd::LongType>(b, counts[b]);
  }
}

void histogramFixedWidth(sd::LaunchContext* context, NDArray& input, NDArray& range, NDArray& output) {
  BUILD_SINGLE_SELECTOR(input.dataType(), histogramFixedWidth_, (input, range, output), SD_COMMON_TYPES);
}
BUILD_SINGLE_TEMPLATE( void histogramFixedWidth_, (NDArray& input, NDArray& range, NDArray& output),
                      SD_COMMON_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif