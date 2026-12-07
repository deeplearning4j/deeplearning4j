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
// @author GS (sgazeos@gmail.com), created on 10/1/2018
//

#include <helpers/ShapeUtils.h>
#include <helpers/shape.h>
#include <ops/declarable/CustomOperations.h>
#include <ops/declarable/helpers/cross.h>
#include <system/Environment.h>
#include <algorithm>
#include <type_traits>
#if NOT_EXCLUDED(OP_cross)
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
static inline bool crossIsDenseC_(NDArray* arr) {
  if (arr == nullptr || arr->isEmpty()) return false;
  if (arr->ordering() != 'c') return false;
  return shape::strideDescendingCAscendingF(const_cast<LongType*>(arr->shapeInfo()));
}

template <typename Fn>
static void crossRunSpinOrParallel_(LongType numVecs, Fn&& fn) {
  if (numVecs <= 0) return;
  const LongType totalElems = numVecs * 3;
  if (numVecs <= 1 || totalElems <= 8192) {
    fn(0, numVecs);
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
        {numVecs, static_cast<LongType>(cap), std::max<LongType>(2, totalElems / 8192)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, numVecs, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {numVecs, static_cast<LongType>(cap), std::max<LongType>(2, totalElems / 32768)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, numVecs, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, numVecs, 1, std::min<LongType>(numVecs, physMax));
}

template <typename T>
static void crossBatchedDenseC_(NDArray* a, NDArray* b, NDArray* o) {
  const T* aBuf = a->bufferAsT<T>();
  const T* bBuf = b->bufferAsT<T>();
  T* oBuf = o->bufferAsT<T>();
  const LongType numVecs = a->lengthOf() / 3;
  crossRunSpinOrParallel_(numVecs, [=](LongType start, LongType stop) {
    for (LongType v = start; v < stop; ++v) {
      const LongType idx = v * 3;
      const T a0 = aBuf[idx], a1 = aBuf[idx + 1], a2 = aBuf[idx + 2];
      const T b0 = bBuf[idx], b1 = bBuf[idx + 1], b2 = bBuf[idx + 2];
      oBuf[idx] = static_cast<T>(crossComponent<T>(a1, b2, a2, b1));
      oBuf[idx + 1] = static_cast<T>(crossComponent<T>(a2, b0, a0, b2));
      oBuf[idx + 2] = static_cast<T>(crossComponent<T>(a0, b1, a1, b0));
    }
  });
}
}  // namespace

void crossBatched(sd::LaunchContext *context, NDArray *a, NDArray *b, NDArray *o) {
  if (a->dataType() == b->dataType() && a->dataType() == o->dataType() &&
      crossIsDenseC_(a) && crossIsDenseC_(b) && crossIsDenseC_(o)) {
    BUILD_SINGLE_SELECTOR(a->dataType(), crossBatchedDenseC_, (a, b, o), SD_NUMERIC_TYPES);
    return;
  }

  std::vector<sd::LongType> lastAxis = {a->rankOf() - 1};
  auto tadsA = a->allTensorsAlongDimension(lastAxis);
  auto tadsB = b->allTensorsAlongDimension(lastAxis);
  auto tadsO = o->allTensorsAlongDimension(lastAxis);

  const LongType tads = static_cast<LongType>(tadsA.size());
  crossRunSpinOrParallel_(tads, [&](LongType start, LongType stop) {
    for (LongType e = start; e < stop; ++e) {
      helpers::cross(context, tadsA.at(e), tadsB.at(e), tadsO.at(e));
    }
  });
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif