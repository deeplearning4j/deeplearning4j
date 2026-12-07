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
#if NOT_EXCLUDED(OP_adadelta_updater)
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
void runAdaDeltaUpdaterRange_(sd::LongType n, Fn&& fn) {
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
static void adaDeltaUpdater_(NDArray& gradient, NDArray& initStateMsg, NDArray& initStateMsdx,
                             NDArray& update, NDArray& stateMsg, NDArray& stateMsdx, const double dRho,
                             const double dEpsilon) {
  const sd::LongType len = gradient.lengthOf();
  if (len <= 0) return;

  // Cache shape information
  const auto gradientShapeInfo = gradient.shapeInfo();
  const auto updateShapeInfo = update.shapeInfo();
  const auto initStateMsgShapeInfo = initStateMsg.shapeInfo();
  const auto stateMsgShapeInfo = stateMsg.shapeInfo();
  const auto initStateMsdxShapeInfo = initStateMsdx.shapeInfo();
  const auto stateMsdxShapeInfo = stateMsdx.shapeInfo();
  
  const auto gradRank = shape::rank(gradientShapeInfo);
  const auto* gradShape = shape::shapeOf(gradientShapeInfo);
  const auto* gradStride = shape::stride(gradientShapeInfo);
  const auto* updateStride = shape::stride(updateShapeInfo);
  const auto* initStateMsgStride = shape::stride(initStateMsgShapeInfo);
  const auto* stateMsgStride = shape::stride(stateMsgShapeInfo);
  const auto* initStateMsdxStride = shape::stride(initStateMsdxShapeInfo);
  const auto* stateMsdxStride = shape::stride(stateMsdxShapeInfo);

  const T* grad = gradient.bufferAsT<T>();
  const T* initMsg = initStateMsg.bufferAsT<T>();
  const T* initMsdx = initStateMsdx.bufferAsT<T>();

  T* up = update.bufferAsT<T>();
  T* stMsg = stateMsg.bufferAsT<T>();
  T* stMsdx = stateMsdx.bufferAsT<T>();

  const T rho = static_cast<T>(dRho);
  T epsilon = static_cast<T>(dEpsilon);
  //fp16 to prevent underflow
  if(epsilon == 0.0) {
    epsilon = static_cast<T>(1e-7);
  }
  const T rhoT = (1 - rho);

  bool bXZsame = shape::haveSameShapeAndStrides(gradientShapeInfo, updateShapeInfo);
  bool bXInMsgSame = shape::haveSameShapeAndStrides(gradientShapeInfo, initStateMsgShapeInfo);
  bool bXStMsgSame = shape::haveSameShapeAndStrides(gradientShapeInfo, stateMsgShapeInfo);
  bool bXInMsdxSame = shape::haveSameShapeAndStrides(gradientShapeInfo, initStateMsdxShapeInfo);
  bool bXStMsdxSame = shape::haveSameShapeAndStrides(gradientShapeInfo, stateMsdxShapeInfo);

  const bool allSame = bXZsame && bXInMsgSame && bXStMsgSame && bXInMsdxSame && bXStMsdxSame;
  const bool isDense = allSame && (shape::isDenseRowMajor(gradientShapeInfo) ||
                                   shape::strideDescendingCAscendingF(const_cast<sd::LongType*>(gradientShapeInfo)));
  if (isDense) {
    runAdaDeltaUpdaterRange_(len, [&](sd::LongType start, sd::LongType stop) {
      for (sd::LongType i = start; i < stop; ++i) {
        const T g = grad[i];
        const T prevMsdx = initMsdx[i];
        const T msg = sd::math::sd_add_materialized(rho * initMsg[i], g * g * rhoT);
        stMsg[i] = msg;
        const T u = g * (sd::math::sd_sqrt<T, T>(prevMsdx + epsilon) / sd::math::sd_sqrt<T, T>(msg + epsilon));
        up[i] = u;
        stMsdx[i] = sd::math::sd_add_materialized(rho * prevMsdx, u * u * rhoT);
      }
    });
    return;
  }

  runAdaDeltaUpdaterRange_(len, [&](sd::LongType start, sd::LongType stop) {
    sd::LongType coords[SD_MAX_RANK];
    for (sd::LongType i = start; i < stop; i++) {
      INDEX2COORDS(i, gradRank, gradShape, coords);

      sd::LongType xOffset;
      COORDS2INDEX(gradRank, gradStride, coords, xOffset);

      sd::LongType zOffset;
      if (bXZsame) {
        zOffset = xOffset;
      } else {
        COORDS2INDEX(gradRank, updateStride, coords, zOffset);
      }

      sd::LongType initMsgOffset;
      if (bXInMsgSame) {
        initMsgOffset = xOffset;
      } else {
        COORDS2INDEX(gradRank, initStateMsgStride, coords, initMsgOffset);
      }

      sd::LongType stMsgOffset;
      if (bXStMsgSame) {
        stMsgOffset = xOffset;
      } else {
        COORDS2INDEX(gradRank, stateMsgStride, coords, stMsgOffset);
      }

      sd::LongType initMsdxOffset;
      if (bXInMsdxSame) {
        initMsdxOffset = xOffset;
      } else {
        COORDS2INDEX(gradRank, initStateMsdxStride, coords, initMsdxOffset);
      }

      sd::LongType stMsdxOffset;
      if (bXStMsdxSame) {
        stMsdxOffset = xOffset;
      } else {
        COORDS2INDEX(gradRank, stateMsdxStride, coords, stMsdxOffset);
      }

      // See updaterAdaDelta.cu's identical comment: two independent products
      // each, same math::sd_add_materialized boundary the central KernelSpec
      // contract for ada_delta_updater now states via addMaterialized.
      stMsg[stMsgOffset] = sd::math::sd_add_materialized(rho * initMsg[initMsgOffset],
                                                          grad[xOffset] * grad[xOffset] * rhoT);

      up[zOffset] = grad[xOffset] * (sd::math::sd_sqrt<T, T>(initMsdx[initMsdxOffset] + epsilon) /
                                     sd::math::sd_sqrt<T, T>(stMsg[stMsgOffset] + epsilon));

      stMsdx[stMsdxOffset] = sd::math::sd_add_materialized(rho * initMsdx[initMsdxOffset],
                                                            up[zOffset] * up[zOffset] * rhoT);
    }
  });
  return;
}

void updaterAdaDelta(sd::LaunchContext* context, NDArray& gradient, NDArray& initStateMsg,
                     NDArray& initStateMsdx, NDArray& update, NDArray& stateMsg, NDArray& stateMsdx,
                     const double dRho, const double dEpsilon) {
  BUILD_SINGLE_SELECTOR(gradient.dataType(), adaDeltaUpdater_,
                        (gradient, initStateMsg, initStateMsdx, update, stateMsg, stateMsdx, dRho, dEpsilon),
                        SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif