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
// Created by Yurii Shyrma on 11.12.2017
//
#include <array/DataTypeUtils.h>
#include <array/NDArrayFactory.h>
#include <execution/Threads.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/betaInc.h>
#include <system/Environment.h>

#include <algorithm>
#include <cmath>
#include <type_traits>
#if NOT_EXCLUDED(OP_betainc)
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
static inline bool biIsDenseC_(NDArray& arr) {
  return !arr.isEmpty() && arr.ordering() == 'c' &&
         shape::strideDescendingCAscendingF(const_cast<LongType*>(arr.shapeInfo()));
}

template <typename Fn>
static void biRunSpinOrParallel_(LongType len, Fn&& fn) {
  if (len <= 0) return;
  if (len <= 512) {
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
  const int cap = len <= 16384 ? std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()))
                               : std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
  const int workers = static_cast<int>(std::min<LongType>({len, static_cast<LongType>(cap), std::max<LongType>(2, len / 512)}));
  if (workers > 1) {
    SpinCtx ctx{&fn, len, workers};
    if (len <= 16384 ? sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)
                     : sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx))
      return;
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, len, 1, std::min<LongType>(len, physMax));
}
}  // namespace

///////////////////////////////////////////////////////////////////
// modified Lentz’s algorithm for continued fractions,
// reference: Lentz, W.J. 1976, “Generating Bessel Functions in Mie Scattering Calculations Using Continued Fractions”

template <typename T>
static T continuedFraction(const T a, const T b, const T x) {
  const T min = DataTypeUtils::min<T>() / static_cast<T>(DataTypeUtils::eps<T>());
  const T aPlusb = a + b;
  T val, aPlus2i;

  T t2 = static_cast<T>(1);
  T t1 = static_cast<T>(1) - aPlusb * x / (a + static_cast<T>(1));
  if (math::sd_abs<T,T>(t1) < min) t1 = min;
  t1 = static_cast<T>(1) / t1;
  T result = t1;

  for (sd::LongType i = 1; i <= maxIter; ++i) {
    aPlus2i = a + static_cast<T>(2 * i);
    val = i * (b - i) * x / ((aPlus2i - static_cast<T>(1)) * aPlus2i);
    // t1
    t1 = static_cast<T>(1) + val * t1;
    if (math::sd_abs<T,T>(t1) < min) t1 = min;
    t1 = static_cast<T>(1) / t1;
    // t2
    t2 = static_cast<T>(1) + val / t2;
    if (math::sd_abs<T,T>(t2) < min) t2 = min;
    // result
    result *= t2 * t1;
    val = -(a + i) * (aPlusb + i) * x / ((aPlus2i + static_cast<T>(1)) * aPlus2i);
    // t1
    t1 = static_cast<T>(1) + val * t1;
    if (math::sd_abs<T,T>(t1) < min) t1 = min;
    t1 = static_cast<T>(1) / t1;
    // t2
    t2 = static_cast<T>(1) + val / t2;
    if (math::sd_abs<T,T>(t2) < min) t2 = min;
    // result
    val = t2 * t1;
    result *= val;

    // condition to stop loop
    if (math::sd_abs<T,T>(val - static_cast<T>(1)) <= DataTypeUtils::eps<T>()) return result;
  }

  return DataTypeUtils::infinityOrMax<T>();  // no convergence, more iterations is required, return infinity
}

///////////////////////////////////////////////////////////////////
// evaluates incomplete beta function for positive a and b, and x between 0 and 1.
// Instantiated for double only: betaIncForArray widens every storage type to double and narrows the result once
// (helpers/cuda/betaInc.cu and the betainc KernelSpec row's DOUBLE compute signature are the same contract). In T,
// the symmetry branch's 1 - front * cf / b cancels and amplifies every T rounding, lgamma's included.
template <typename T>
static T betaIncCore(T a, T b, T x) {
  // t^{n-1} * (1 - t)^{n-1} is symmetric function with respect to x = 0.5
  if (a == b && x == static_cast<T>(0.5)) return static_cast<T>(0.5);

  if (x == static_cast<T>(0) || x == static_cast<T>(1)) return x;

  // sd_lgamma, the lgamma op's own leaf (helpers/cpu/lgamma.cpp), not the libm lgamma overload set
  const T gammaPart = math::sd_lgamma<T, T>(a) + math::sd_lgamma<T, T>(b) - math::sd_lgamma<T, T>(a + b);
  const T front = math::sd_exp<T, T>(math::sd_log<T, T>(x) * a + math::sd_log<T, T>(1.f - x) * b - gammaPart);

  if (x <= (a + static_cast<T>(1)) / (a + b + static_cast<T>(2)))
    return front * continuedFraction<T>(a, b, x) / a;
  else  // symmetry relation
    return static_cast<T>(1) - front * continuedFraction<T>(b, a, static_cast<T>(1) - x) / b;
}

///////////////////////////////////////////////////////////////////
template <typename T>
static void betaIncForArray(sd::LaunchContext* context, NDArray& a, NDArray& b, NDArray& x,
                            NDArray& output) {
  const LongType xLen = x.lengthOf();
  if (biIsDenseC_(a) && biIsDenseC_(b) && biIsDenseC_(x) && biIsDenseC_(output) &&
      a.dataType() == b.dataType() && a.dataType() == x.dataType() && a.dataType() == output.dataType()) {
    const T* aBuf = a.bufferAsT<T>();
    const T* bBuf = b.bufferAsT<T>();
    const T* xBuf = x.bufferAsT<T>();
    T* oBuf = output.bufferAsT<T>();
    biRunSpinOrParallel_(xLen, [=](LongType start, LongType stop) {
      for (LongType i = start; i < stop; ++i) {
        oBuf[i] = static_cast<T>(betaIncCore<double>(static_cast<double>(aBuf[i]),
                                                     static_cast<double>(bBuf[i]),
                                                     static_cast<double>(xBuf[i])));
      }
    });
    return;
  }

  biRunSpinOrParallel_(xLen, [&](LongType start, LongType stop) {
    for (LongType i = start; i < stop; ++i) {
      output.r<T>(i) = static_cast<T>(betaIncCore<double>(static_cast<double>(a.t<T>(i)),
                                                          static_cast<double>(b.t<T>(i)),
                                                          static_cast<double>(x.t<T>(i))));
    }
  });
}

///////////////////////////////////////////////////////////////////
// overload betaInc for arrays, shapes of a, b and x must be the same !!!
void betaInc(sd::LaunchContext* context, NDArray& a, NDArray& b, NDArray& x, NDArray& output) {
  auto xType = a.dataType();
  BUILD_SINGLE_SELECTOR(xType, betaIncForArray, (context, a, b, x, output), SD_FLOAT_TYPES);
}

BUILD_SINGLE_TEMPLATE( void betaIncForArray,
                      (sd::LaunchContext * context, NDArray& a, NDArray& b, NDArray& x,
                       NDArray& output),
                      SD_FLOAT_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif