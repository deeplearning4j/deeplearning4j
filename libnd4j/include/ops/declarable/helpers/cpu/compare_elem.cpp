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
#include <execution/Threads.h>
#include <ops/declarable/helpers/compare_elem.h>
#include <system/Environment.h>
#include <algorithm>
#include <atomic>

namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
int cpuDecodeSpinPoolMaxThreads();
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
int cpuWideSpinPoolMaxThreads();
}  // namespace detail

namespace ops {
namespace helpers {

namespace {
inline bool cmpElemIsDenseC_(const LongType* shapeInfo) {
  if (shape::order(shapeInfo) != 'c' || !shape::strideDescendingCAscendingF(const_cast<LongType*>(shapeInfo))) return false;
  const int rank = shape::rank(shapeInfo);
  const LongType* shp = shape::shapeOf(shapeInfo);
  const LongType* str = shape::stride(shapeInfo);
  LongType expected = 1;
  for (int d = rank - 1; d >= 0; --d) {
    if (shp[d] > 1 && str[d] != expected) return false;
    expected *= shp[d];
  }
  return true;
}

template <typename Fn>
inline void cmpElemRunSpinOrParallel_(LongType total, Fn&& fn) {
  if (total <= 0) return;
  const int physMax = std::max(1, Environment::getInstance().maxMasterThreads());
  if (total < 16384 || physMax <= 1) {
    fn(0, total);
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
  if (total < 262144) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {total, static_cast<LongType>(cap), std::max<LongType>(2, total / 16384)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, total, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {total, static_cast<LongType>(cap), std::max<LongType>(2, total / 32768)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, total, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, total, 1, std::min<LongType>(total, physMax));
}
}  // namespace

template <typename T>
static void _compare_elem(NDArray* input, bool isStrictlyIncreasing, bool& output) {
  const LongType length = shape::length(input->shapeInfo());
  if (length <= 1) {
    output = true;
    return;
  }
  const LongType pairs = length - 1;
  std::atomic<bool> violated{false};

  if (cmpElemIsDenseC_(input->shapeInfo())) {
    const T* buf = input->bufferAsT<T>();
    if (isStrictlyIncreasing) {
      cmpElemRunSpinOrParallel_(pairs, [&](LongType start, LongType stop) {
        for (LongType i = start; i < stop; ++i) {
          if (buf[i] >= buf[i + 1]) {
            violated.store(true, std::memory_order_relaxed);
            return;
          }
          if (((i - start) & 1023) == 1023 && violated.load(std::memory_order_relaxed)) return;
        }
      });
    } else {
      cmpElemRunSpinOrParallel_(pairs, [&](LongType start, LongType stop) {
        for (LongType i = start; i < stop; ++i) {
          if (buf[i] > buf[i + 1]) {
            violated.store(true, std::memory_order_relaxed);
            return;
          }
          if (((i - start) & 1023) == 1023 && violated.load(std::memory_order_relaxed)) return;
        }
      });
    }
    output = !violated.load(std::memory_order_relaxed);
    return;
  }

  if (isStrictlyIncreasing) {
    cmpElemRunSpinOrParallel_(pairs, [&](LongType start, LongType stop) {
      for (LongType i = start; i < stop; ++i) {
        if (input->t<T>(i) >= input->t<T>(i + 1)) {
          violated.store(true, std::memory_order_relaxed);
          return;
        }
        if (((i - start) & 255) == 255 && violated.load(std::memory_order_relaxed)) return;
      }
    });
  } else {
    cmpElemRunSpinOrParallel_(pairs, [&](LongType start, LongType stop) {
      for (LongType i = start; i < stop; ++i) {
        if (input->t<T>(i) > input->t<T>(i + 1)) {
          violated.store(true, std::memory_order_relaxed);
          return;
        }
        if (((i - start) & 255) == 255 && violated.load(std::memory_order_relaxed)) return;
      }
    });
  }
  output = !violated.load(std::memory_order_relaxed);
}

void compare_elem(sd::LaunchContext* context, NDArray* input, bool isStrictlyIncreasing, bool& output) {
  auto xType = input->dataType();

  BUILD_SINGLE_SELECTOR(xType, _compare_elem, (input, isStrictlyIncreasing, output), SD_COMMON_TYPES);
}

BUILD_SINGLE_TEMPLATE( void _compare_elem, (NDArray * A, bool isStrictlyIncreasing, bool& output);
                      , SD_COMMON_TYPES);
}  // namespace helpers
}  // namespace ops
}  // namespace sd
