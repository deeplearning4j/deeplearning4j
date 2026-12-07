/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
// @author Yurii Shyrma (iuriish@yahoo.com)
//
#include <execution/Threads.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/gammaMathFunc.h>
#include <system/Environment.h>
#include <algorithm>
#include <type_traits>
#if NOT_EXCLUDED(OP_digamma)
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
static inline bool dgIsDenseC_(NDArray& arr) {
  return !arr.isEmpty() && arr.ordering() == 'c' &&
         shape::strideDescendingCAscendingF(const_cast<LongType*>(arr.shapeInfo()));
}

template <typename Fn>
static void dgRunSpinOrParallel_(LongType len, Fn&& fn) {
  if (len <= 0) return;
  if (len <= 2048) {
    fn(0, len);
    return;
  }
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physMax = std::min(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx { FnT* fn; LongType total; int workers; };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->total / c->workers;
    const LongType rem = c->total % c->workers;
    const LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  const int cap = len <= 32768 ? std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()))
                               : std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
  const int workers = static_cast<int>(std::min<LongType>({len, static_cast<LongType>(cap), std::max<LongType>(2, len / 2048)}));
  if (workers > 1) {
    SpinCtx ctx{&fn, len, workers};
    if (len <= 32768 ? sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)
                     : sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx))
      return;
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, len, 1, std::min<LongType>(len, physMax));
}
}  // namespace

template <typename T>
static void diGamma_(NDArray& x, NDArray& z) {
  const LongType len = x.lengthOf();
  if (dgIsDenseC_(x) && dgIsDenseC_(z) && x.dataType() == z.dataType()) {
    const T* xBuf = x.bufferAsT<T>();
    T* zBuf = z.bufferAsT<T>();
    dgRunSpinOrParallel_(len, [=](LongType start, LongType stop) {
      for (LongType i = start; i < stop; ++i) zBuf[i] = diGammaScalar<T>(xBuf[i]);
    });
    return;
  }
  dgRunSpinOrParallel_(len, [&](LongType start, LongType stop) {
    for (LongType i = start; i < stop; ++i) z.p(i, diGammaScalar<T>(x.e<T>(i)));
  });
}

void diGamma(sd::LaunchContext* context, NDArray& x, NDArray& z) {
  BUILD_SINGLE_SELECTOR(x.dataType(), diGamma_, (x, z), SD_FLOAT_TYPES);
}

BUILD_SINGLE_TEMPLATE( void diGamma_, (NDArray& x, NDArray& z), SD_FLOAT_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif