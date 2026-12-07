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
#include <ops/declarable/helpers/hashcode.h>
#include <system/Environment.h>

#include <algorithm>
#include <type_traits>
#include <vector>
#if NOT_EXCLUDED(OP_hashcode)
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
template <typename Fn>
static void hcRunSpinOrParallel_(LongType numBlocks, LongType totalElems, Fn&& fn) {
  if (numBlocks <= 0) return;
  if (numBlocks <= 1 || totalElems <= 8192) {
    fn(0, numBlocks);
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
        {numBlocks, static_cast<LongType>(cap), std::max<LongType>(2, totalElems / 8192)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, numBlocks, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {numBlocks, static_cast<LongType>(cap), std::max<LongType>(2, totalElems / 32768)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, numBlocks, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, numBlocks, 1, std::min<LongType>(numBlocks, physMax));
}
}  // namespace

template <typename T>
static void hashCode_(LaunchContext *context, NDArray &array, NDArray &result) {
  const LongType blockSize = 32;
  const LongType length = array.lengthOf();

  if (length == 0) {
    result.p(0, static_cast<LongType>(1));
    return;
  }

  const LongType numBlocks = length / blockSize + ((length % blockSize == 0) ? 0 : 1);
  std::vector<LongType> levelA(static_cast<size_t>(numBlocks));
  std::vector<LongType> levelB(static_cast<size_t>(numBlocks / blockSize + ((numBlocks % blockSize == 0) ? 0 : 1)));

  const T *buffer = array.bufferAsT<T>();
  const LongType rank = array.rankOf();
  const LongType *xShape = shape::shapeOf(array.shapeInfo());
  const LongType *xStride = shape::stride(array.shapeInfo());
  const bool dense = shape::isDenseRowMajor(array.shapeInfo());

  LongType *current = levelA.data();
  LongType *next = levelB.data();

  if (dense) {
    hcRunSpinOrParallel_(numBlocks, length, [=](LongType start, LongType stop) {
      for (LongType b = start; b < stop; ++b) {
        const LongType first = b * blockSize;
        const LongType last = std::min(first + blockSize, length);
        LongType r = 1;
        for (LongType e = first; e < last; ++e) r = hashCodeStep(r, longBytes<T>(buffer[e]));
        current[b] = r;
      }
    });
  } else {
    hcRunSpinOrParallel_(numBlocks, length, [=](LongType start, LongType stop) {
      LongType coords[SD_MAX_RANK];
      for (LongType b = start; b < stop; ++b) {
        const LongType first = b * blockSize;
        const LongType last = std::min(first + blockSize, length);
        LongType r = 1;
        for (LongType e = first; e < last; ++e) {
          LongType offset = 0;
          INDEX2COORDS(e, rank, xShape, coords);
          COORDS2INDEX(rank, xStride, coords, offset);
          r = hashCodeStep(r, longBytes<T>(buffer[offset]));
        }
        current[b] = r;
      }
    });
  }

  LongType count = numBlocks;
  while (count > 1) {
    const LongType numMerged = count / blockSize + ((count % blockSize == 0) ? 0 : 1);
    hcRunSpinOrParallel_(numMerged, count, [=](LongType start, LongType stop) {
      for (LongType b = start; b < stop; ++b) {
        const LongType first = b * blockSize;
        const LongType last = std::min(first + blockSize, count);
        LongType r = 1;
        for (LongType e = first; e < last; ++e) r = hashCodeStep(r, current[e]);
        next[b] = r;
      }
    });
    std::swap(current, next);
    count = numMerged;
  }

  result.p(0, current[0]);
}

void hashCode(LaunchContext *context, NDArray &array, NDArray &result) {
  BUILD_SINGLE_SELECTOR(array.dataType(), hashCode_, (context, array, result), SD_COMMON_TYPES);
}
}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
