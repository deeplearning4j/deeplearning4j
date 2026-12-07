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
// Created by Yurii Shyrma on 12.12.2017
//
#include <execution/Threads.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/zeta.h>
#include <system/Environment.h>
#include <algorithm>
#include <type_traits>
#if NOT_EXCLUDED(OP_zeta)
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
static inline bool zetaIsDenseC_(NDArray& arr) {
  return !arr.isEmpty() && arr.ordering() == 'c' &&
         shape::strideDescendingCAscendingF(const_cast<LongType*>(arr.shapeInfo()));
}

template <typename Fn>
static void zetaRunSpinOrParallel_(LongType len, Fn&& fn) {
  if (len <= 0) return;
  if (len <= 1024) {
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
  const int workers = static_cast<int>(std::min<LongType>({len, static_cast<LongType>(cap), std::max<LongType>(2, len / 1024)}));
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

const int maxIter = 1000000;  // max number of loop iterations

//////////////////////////////////////////////////////////////////////////
// slow implementation
template <typename T>
static SD_INLINE T zetaScalarSlow(const T x, const T q) {
  const T precision = (T)1e-7;  // function stops the calculation of series when next item is <= precision

  // if (x <= (T)1.)
  //     throw("zeta function: x must be > 1 !");

  // if (q <= (T)0.)
  //     throw("zeta function: q must be > 0 !");

  T item;
  T result = (T)0.;
  for (int i = 0; i < maxIter; ++i) {
    item = math::sd_pow((q + i), -x);
    result += item;

    if (item <= precision) break;
  }

  return result;
}

//////////////////////////////////////////////////////////////////////////
// calculate the Hurwitz zeta function for arrays
template <typename T>
static void zeta_(sd::LaunchContext* context, NDArray& x, NDArray& q, NDArray& z) {
  const LongType xLen = x.lengthOf();
  if (zetaIsDenseC_(x) && zetaIsDenseC_(q) && zetaIsDenseC_(z) &&
      x.dataType() == q.dataType() && x.dataType() == z.dataType()) {
    const T* xBuf = x.bufferAsT<T>();
    const T* qBuf = q.bufferAsT<T>();
    T* zBuf = z.bufferAsT<T>();
    zetaRunSpinOrParallel_(xLen, [=](LongType start, LongType stop) {
      for (LongType i = start; i < stop; ++i) zBuf[i] = zetaScalar<T>(xBuf[i], qBuf[i]);
    });
    return;
  }
  zetaRunSpinOrParallel_(xLen, [&](LongType start, LongType stop) {
    for (LongType i = start; i < stop; ++i) z.p(i, zetaScalar<T>(x.e<T>(i), q.e<T>(i)));
  });
}

void zeta(sd::LaunchContext* context, NDArray& x, NDArray& q, NDArray& z) {
  BUILD_SINGLE_SELECTOR(x.dataType(), zeta_, (context, x, q, z), SD_FLOAT_TYPES);
}

BUILD_SINGLE_TEMPLATE(  void zeta_,
                      (sd::LaunchContext * context, NDArray& x, NDArray& q, NDArray& z), SD_FLOAT_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif