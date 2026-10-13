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
// Apple Accelerate framework - legacy reduce3 Dot (legacy_ops.h REDUCE3_OPS (3, Dot)),
// reached from NativeOpExecutioner::execReduce3Scalar via
// OpRegistrator::tryInvokeHelperLegacyReduce3. There is no declarable op named
// "dot"; the only dot product in the op set is this legacy reduce3 functor
// (ops.h: DECLARE_DISTANCE_OP_WITH_BOOL_SUPPORT(Dot, ..., d1 * d2, 0.0f)).
//
// Native Reduce3<X, X>::execScalar (loops/cpu/reduce3.hpp) splits [0, n) with
// samediff::Threads::parallel_for(func, 0, n, 1, min(64, env_maxThreads())),
// sums x[i] * y[i] serially in Z inside each chunk (a loop-carried dependency the
// compiler may not reassociate), then merges the chunk partials serially in
// thread order starting from 0. This helper keeps that chunking and that merge
// and replaces only the per-chunk serial loop with cblas_sdot/cblas_ddot (vecLib,
// multi-lane SIMD accumulation in the same precision), so it differs from native
// only by in-chunk summation order: the same rounding spread native itself shows
// across env_maxThreads values.
//
// Perf: the helper preempts native whenever its CHECK passes. Both split the array
// over the same threads, so the saving per call is (native serial add chain, ~1 ns
// per element, minus SIMD cblas, ~0.1 ns) times the elements of ONE chunk, against
// a fixed dispatch cost of about 1-2 us. The CHECK therefore admits only chunks of
// at least kAccelerateDotMinElementsPerThread elements (accelerateUtils.h).
// PlatformLegacyHelperPerfTests measures it against native on an Accelerate build.
//

#include <execution/Threads.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/PlatformHelper.h>
#include <system/env_functions.h>
#include <system/platform_boilerplate.h>

#include "accelerateUtils.h"

#ifdef HAVE_ACCELERATE

namespace sd {
namespace ops {
namespace platforms {

template <typename T>
static T chunkDot(const T* x, const T* y, int n);

template <>
float chunkDot<float>(const float* x, const float* y, int n) {
  return cblas_sdot(n, x, 1, y, 1);
}

template <>
double chunkDot<double>(const double* x, const double* y, int n) {
  return cblas_ddot(n, x, 1, y, 1);
}

template <typename T>
static void accelerateDot(const T* x, const T* y, T* z, LongType length) {
  // Same partition and merge as native Reduce3::execScalar.
  T partials[64];
  int maxThreads = sd::math::sd_min<int>(64, sd::env_maxThreads());
  for (int e = 0; e < maxThreads; e++) partials[e] = static_cast<T>(0);
  auto func = PRAGMA_THREADS_FOR {
    // Admission bounds length by INT_MAX, so every chunk fits cblas's int count.
    partials[thread_id] = chunkDot<T>(x + start, y + start, static_cast<int>(stop - start));
  };
  maxThreads = samediff::Threads::parallel_for(func, 0, length, 1, maxThreads);
  T result = static_cast<T>(0);
  for (int e = 0; e < maxThreads; e++) result = result + partials[e];
  z[0] = result;
}

PLATFORM_REDUCE3_IMPL(Dot, ENGINE_ACCELERATE) {
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);
  auto z = OUTPUT_VARIABLE(0);

  if (x->dataType() == DataType::FLOAT32) {
    accelerateDot<float>(x->bufferAsT<float>(), y->bufferAsT<float>(), z->bufferAsT<float>(), x->lengthOf());
  } else {
    accelerateDot<double>(x->bufferAsT<double>(), y->bufferAsT<double>(), z->bufferAsT<double>(), x->lengthOf());
  }
  return Status::OK;
}

PLATFORM_REDUCE3_CHECK(Dot, ENGINE_ACCELERATE) {
  // tryInvokeHelperLegacyReduce3 already proved: host buffers; FLOAT32/DOUBLE x, y, z
  // of one dtype; x and y packed with the same shape and order; non-empty; length
  // <= INT_MAX; scalar z disjoint from x and y. The vendor gate and the work
  // threshold remain: each native chunk must be long enough for cblas to win.
  auto x = INPUT_VARIABLE(0);
  auto z = OUTPUT_VARIABLE(0);
  Requirements reqs("DOT ACCELERATE");
  accelerateUtils::checkAccelerateRequirements(reqs, block, x, z);
  reqs.expectTrue(accelerateUtils::isAccelerateSupported(x->dataType()), TYPE_MSG_INPUT0);
  reqs.expectGreaterEq(
      makeInfoVariable(accelerateElementsPerNativeThread(x->lengthOf(), sd::math::sd_min<int>(64, sd::env_maxThreads())),
                       "elementsPerNativeChunk"),
      kAccelerateDotMinElementsPerThread);
  reqs.logTheSuccess();
  return reqs;
}

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // HAVE_ACCELERATE
