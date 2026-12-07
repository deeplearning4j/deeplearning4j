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
#if NOT_EXCLUDED(OP_nesterovs_updater)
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
void runNesterovsUpdaterRange_(sd::LongType n, Fn&& fn) {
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

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
template <typename T>
static void nesterovsUpdater_(NDArray& gradient, NDArray& initState, NDArray& update, NDArray& stateV,
                              const double dLr, const double dMomentum) {
  const sd::LongType len = gradient.lengthOf();
  if (len <= 0) return;

  const T* grad = gradient.bufferAsT<T>();
  const T* init = initState.bufferAsT<T>();

  T* up = update.bufferAsT<T>();
  T* st = stateV.bufferAsT<T>();

  const T lr = static_cast<T>(dLr);
  const T momentum = static_cast<T>(dMomentum);
  const T momentumT = (-momentum - 1);

  const auto gradientShapeInfo = gradient.shapeInfo();
  bool bXZsame = shape::haveSameShapeAndStrides(gradientShapeInfo, update.shapeInfo());
  bool bXInSame = shape::haveSameShapeAndStrides(gradientShapeInfo, initState.shapeInfo());
  bool bXStSame = shape::haveSameShapeAndStrides(gradientShapeInfo, stateV.shapeInfo());

  const bool allSame = bXZsame && bXInSame && bXStSame;
  const bool isDense = allSame && (shape::isDenseRowMajor(gradientShapeInfo) ||
                                   shape::strideDescendingCAscendingF(const_cast<sd::LongType*>(gradientShapeInfo)));
  if (isDense) {
    runNesterovsUpdaterRange_(len, [&](sd::LongType start, sd::LongType stop) {
      for (sd::LongType i = start; i < stop; ++i) {
        const T prevState = momentum * init[i];
        const T s = math::sd_add_materialized(prevState, -(lr * grad[i]));
        st[i] = s;
        up[i] = math::sd_add_materialized(prevState, momentumT * s);
      }
    });
    return;
  }

  const sd::LongType gradRank = gradient.rankOf();
  const sd::LongType updateRank = update.rankOf();
  const sd::LongType initRank = initState.rankOf();
  const sd::LongType stateVRank = stateV.rankOf();
  sd::LongType *gradShape = shape::shapeOf(gradientShapeInfo);
  sd::LongType *gradStride = shape::stride(gradientShapeInfo);
  sd::LongType *updateStride = shape::stride(update.shapeInfo());
  sd::LongType *initStateStride = shape::stride(initState.shapeInfo());
  sd::LongType *stateVStride = shape::stride(stateV.shapeInfo());

  runNesterovsUpdaterRange_(len, [&](sd::LongType start, sd::LongType stop) {
    sd::LongType coords[SD_MAX_RANK];
    for (sd::LongType i = start; i < stop; i++) {
      INDEX2COORDS(i, gradRank, gradShape, coords);

      sd::LongType xOffset;
      COORDS2INDEX(gradRank, gradStride, coords, xOffset);

      sd::LongType zOffset;
      if (bXZsame) {
        zOffset = xOffset;
      } else {
        COORDS2INDEX(updateRank, updateStride, coords, zOffset);
      }

      sd::LongType initOffset;
      if (bXInSame) {
        initOffset = xOffset;
      } else {
        COORDS2INDEX(initRank, initStateStride, coords, initOffset);
      }

      sd::LongType stOffset;
      if (bXStSame) {
        stOffset = xOffset;
      } else {
        COORDS2INDEX(stateVRank, stateVStride, coords, stOffset);
      }

      T prevState = momentum * init[initOffset];
      // See updaterNesterovs.cu's identical comment: both sums below are two
      // independent products (prevState is momentum*init held in this named
      // local -- not a contraction barrier by itself) and need the same
      // explicit math::sd_add_materialized boundary the central KernelSpec
      // contract for nesterovs_updater now states via addMaterialized/
      // subMaterialized.
      st[stOffset] = math::sd_add_materialized(prevState, -(lr * grad[xOffset]));
      up[zOffset] = math::sd_add_materialized(prevState, momentumT * st[stOffset]);
    }
  });
  return;
}

void updaterNesterovs(sd::LaunchContext* context, NDArray& gradient, NDArray& initState, NDArray& update,
                      NDArray& stateV, const double dLr, const double dMomentum) {
  BUILD_SINGLE_SELECTOR(gradient.dataType(), nesterovsUpdater_, (gradient, initState, update, stateV, dLr, dMomentum),
                        SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif