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
#include <ops/declarable/helpers/hamming.h>
#include <ops/declarable/helpers/helpers.h>
#include <system/Environment.h>
#include <system/selective_rendering.h>

#include <algorithm>
#include <type_traits>
namespace sd {
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

static SD_INLINE sd::LongType hamming_distance(unsigned long long x, unsigned long long y) {
#if defined(__GNUC__) || defined(__clang__)
  return static_cast<sd::LongType>(__builtin_popcountll(x ^ y));
#else
  sd::LongType dist = 0;
  for (unsigned long long val = x ^ y; val > 0; val >>= 1) {
    dist += static_cast<sd::LongType>(val & 1ULL);
  }
  return dist;
#endif
}

template <typename X, typename Z>
static void _hamming(LaunchContext *context, NDArray &x, NDArray &y, NDArray &z) {
  const auto lengthOf = x.lengthOf();
  if (lengthOf <= 0) {
    z.p(0, static_cast<sd::LongType>(0));
    return;
  }
  const X *xBuffer = x.bufferAsT<X>();
  const X *yBuffer = y.bufferAsT<X>();

  const bool xDenseC = shape::strideDescendingCAscendingF(x.shapeInfo()) && (x.rankOf() <= 1 || x.ordering() == 'c');
  const bool yDenseC = shape::strideDescendingCAscendingF(y.shapeInfo()) && (y.rankOf() <= 1 || y.ordering() == 'c');
  const bool bothDenseC = xDenseC && yDenseC;

  const auto xRank = x.rankOf();
  const auto yRank = y.rankOf();
  const auto xShape = x.shapeOf();
  const auto yShape = y.shapeOf();
  const auto xStride = x.stridesOf();
  const auto yStride = y.stridesOf();

  auto sumRange = [&](sd::LongType start, sd::LongType stop) -> sd::LongType {
    sd::LongType local = 0;
    if (bothDenseC) {
      for (sd::LongType e = start; e < stop; ++e) {
        const auto vx = static_cast<unsigned long long>(xBuffer[e]);
        const auto vy = static_cast<unsigned long long>(yBuffer[e]);
        local += hamming_distance(vx, vy);
      }
    } else {
      sd::LongType xCoords[SD_MAX_RANK];
      sd::LongType yCoords[SD_MAX_RANK];
      for (sd::LongType e = start; e < stop; ++e) {
        INDEX2COORDS(e, xRank, xShape, xCoords);
        INDEX2COORDS(e, yRank, yShape, yCoords);
        sd::LongType xOffset, yOffset;
        COORDS2INDEX(xRank, xStride, xCoords, xOffset);
        COORDS2INDEX(yRank, yStride, yCoords, yOffset);
        const auto vx = static_cast<unsigned long long>(xBuffer[xOffset]);
        const auto vy = static_cast<unsigned long long>(yBuffer[yOffset]);
        local += hamming_distance(vx, vy);
      }
    }
    return local;
  };

  const size_t totalBytes = static_cast<size_t>(lengthOf) * sizeof(X) * 2;
  sd::LongType distance = 0;

  if (lengthOf <= 8192 || totalBytes <= 65536) {
    distance = sumRange(0, lengthOf);
  } else {
    const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
    const int physMax = std::min(16, envMax);
    const bool useDecode = (totalBytes <= 1048576);
    const int cap = std::min(
        physMax,
        std::max(1, useDecode ? sd::detail::cpuDecodeSpinPoolMaxThreads() : sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {lengthOf, static_cast<sd::LongType>(cap),
         std::max<sd::LongType>(2, static_cast<sd::LongType>(totalBytes / (useDecode ? 32768 : 65536)))}));

    // Cache-line padded per-worker accumulators to eliminate false sharing.
    struct alignas(64) PaddedAcc {
      sd::LongType value = 0;
    };
    PaddedAcc partials[32];
    using SumFnT = decltype(sumRange);
    struct SpinCtx {
      SumFnT *fn;
      sd::LongType length;
      int workers;
      PaddedAcc *partials;
    };
    SpinCtx ctx{&sumRange, lengthOf, workers, partials};
    auto spinFn = +[](int taskId, void *raw) {
      const auto *c = static_cast<const SpinCtx *>(raw);
      const sd::LongType base = c->length / c->workers;
      const sd::LongType rem = c->length % c->workers;
      const sd::LongType st = taskId * base + (taskId < rem ? taskId : rem);
      const sd::LongType en = st + base + (taskId < rem ? 1 : 0);
      c->partials[taskId].value = (st < en) ? (*c->fn)(st, en) : 0;
    };
    bool ran = useDecode ? sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)
                         : sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx);
    if (!ran) {
      auto func = PRAGMA_THREADS_DO { spinFn(static_cast<int>(thread_id), &ctx); };
      samediff::Threads::parallel_do(func, workers);
    }
    for (int w = 0; w < workers; ++w) distance += partials[w].value;
  }

  z.p(0, distance);
}

void hamming(LaunchContext *context, NDArray &x, NDArray &y, NDArray &output) {
  auto xDType = x.dataType();
  auto outputDType = output.dataType();
  BUILD_DOUBLE_SELECTOR(x.dataType(), output.dataType(), _hamming, (context, x, y, output), SD_INTEGER_TYPES, SD_INTEGER_TYPES);
}
}  // namespace helpers
}  // namespace ops
}  // namespace sd
