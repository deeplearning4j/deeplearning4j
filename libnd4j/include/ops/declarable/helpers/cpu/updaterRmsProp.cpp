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
// @author Oleh Semeniv (oleg.semeniv@gmail.com)
//
#include <algorithm>
#include <execution/Threads.h>
#include <math/MaterializedArithmetic.h>
#include <math/platformmath.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/updatersHelpers.h>
#include <system/Environment.h>
#if NOT_EXCLUDED(OP_rms_prop_updater)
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
void runRmsPropUpdaterRange_(sd::LongType n, Fn&& fn) {
  if (n <= 0) return;
  if (n <= 4096) {
    fn(0, n);
    return;
  }
  const int maxT = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physCap = std::min(16, maxT);
  const sd::LongType byChunk = std::max<sd::LongType>(1, (n + 8191) / 8192);
  const int workers = static_cast<int>(std::min<sd::LongType>(physCap, byChunk));
  if (workers <= 1) {
    fn(0, n);
    return;
  }
  struct Ctx {
    sd::LongType n;
    int workers;
    Fn* fn;
  };
  Ctx ctx{n, workers, &fn};
  auto task = [](int tid, void* raw) {
    const auto* c = static_cast<const Ctx*>(raw);
    const sd::LongType s = (static_cast<sd::LongType>(tid) * c->n) / c->workers;
    const sd::LongType e = (static_cast<sd::LongType>(tid + 1) * c->n) / c->workers;
    if (s < e) (*c->fn)(s, e);
  };
  const bool ran = (workers <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                       ? sd::detail::tryRunCpuDecodeSpinTasks(workers, task, &ctx)
                       : (workers <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                          sd::detail::tryRunCpuWideSpinTasks(workers, task, &ctx));
  if (!ran) {
    auto fallback = PRAGMA_THREADS_FOR {
      for (sd::LongType tid = start; tid < stop; ++tid) {
        task(static_cast<int>(tid), &ctx);
      }
    };
    samediff::Threads::parallel_tad(fallback, 0, workers);
  }
}
}  // namespace

template <typename T>
static void rmsPropUpdater_(NDArray& gradient, NDArray& initState, NDArray& update, NDArray& stateG,
                            const double dLr, const double dRmsDecay, const double dEpsilon) {
  const sd::LongType len = gradient.lengthOf();
  if (len <= 0) return;

  const T* grad = gradient.bufferAsT<T>();
  const T* init = initState.bufferAsT<T>();

  T* up = update.bufferAsT<T>();
  T* st = stateG.bufferAsT<T>();

  const T lr = static_cast<T>(dLr);
  const T rmsDecay = static_cast<T>(dRmsDecay);
  const T epsilon = static_cast<T>(dEpsilon);

  const auto gradientShapeInfo = gradient.shapeInfo();
  bool bXZsame = shape::haveSameShapeAndStrides(gradientShapeInfo, update.shapeInfo());
  bool bXInSame = shape::haveSameShapeAndStrides(gradientShapeInfo, initState.shapeInfo());
  bool bXStSame = shape::haveSameShapeAndStrides(gradientShapeInfo, stateG.shapeInfo());

  const bool allSame = bXZsame && bXInSame && bXStSame;
  const bool isDense = allSame && (shape::isDenseRowMajor(gradientShapeInfo) ||
                                   shape::strideDescendingCAscendingF(const_cast<sd::LongType*>(gradientShapeInfo)));
  if (isDense) {
    runRmsPropUpdaterRange_(len, [&](sd::LongType start, sd::LongType stop) {
      for (sd::LongType i = start; i < stop; ++i) {
        const T g = grad[i];
        const T s = math::sd_add_materialized(init[i] * rmsDecay, g * g * (1 - rmsDecay));
        st[i] = s;
        up[i] = (lr * g) / (math::sd_sqrt<T, T>(s) + epsilon);
      }
    });
    return;
  }

  sd::LongType gradRank = shape::rank(gradientShapeInfo);
  sd::LongType initStateRank = shape::rank(initState.shapeInfo());
  sd::LongType updateRank = shape::rank(update.shapeInfo());

  sd::LongType *gradShape = shape::shapeOf(gradientShapeInfo);
  sd::LongType *gradStride = shape::stride(gradientShapeInfo);
  sd::LongType *updateStride = shape::stride(update.shapeInfo());
  sd::LongType *initStateStride = shape::stride(initState.shapeInfo());

  sd::LongType *stateGStride = shape::stride(stateG.shapeInfo());
  sd::LongType stateGRank = shape::rank(stateG.shapeInfo());

  runRmsPropUpdaterRange_(len, [&](sd::LongType start, sd::LongType stop) {
    sd::LongType coords[SD_MAX_RANK];
    for (sd::LongType i = start; i < stop; i++) {
      INDEX2COORDS(i, gradRank, gradShape, coords);
      sd::LongType xOffset, zOffset, initOffset, stOffset;
      COORDS2INDEX(gradRank,gradStride, coords, xOffset);
      if (bXZsame) {
        zOffset = xOffset;
      } else {
        COORDS2INDEX(updateRank,updateStride, coords, zOffset);
      }
      if (bXInSame) {
        initOffset = xOffset;
      } else {
        COORDS2INDEX(initStateRank, initStateStride, coords, initOffset);
      }
      if (bXStSame) {
        stOffset = xOffset;
      } else {
        COORDS2INDEX(stateGRank, stateGStride, coords, stOffset);
      }

      // See updaterRmsProp.cu's identical comment: two independent products,
      // same math::sd_add_materialized boundary the central KernelSpec
      // contract for rms_prop_updater now states via addMaterialized.
      st[stOffset] = math::sd_add_materialized(init[initOffset] * rmsDecay,
                                                grad[xOffset] * grad[xOffset] * (1 - rmsDecay));
      up[zOffset] = (lr * grad[xOffset]) / (math::sd_sqrt<T, T>(st[stOffset]) + epsilon);
    }
  });
  return;
}

void updaterRmsProp(sd::LaunchContext* context, NDArray& gradient, NDArray& initState, NDArray& update,
                    NDArray& stateG, const double dLr, const double dRmsDecay, const double dEpsilon) {
  BUILD_SINGLE_SELECTOR(gradient.dataType(), rmsPropUpdater_,
                        (gradient, initState, update, stateG, dLr, dRmsDecay, dEpsilon), SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif