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
#if NOT_EXCLUDED(OP_amsgrad_updater)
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
void runAmsGradUpdaterRange_(sd::LongType n, Fn&& fn) {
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
static void amsGradUpdater_(NDArray& gradient, NDArray& initStateV, NDArray& initStateM,
                            NDArray& initStateH, NDArray& update, NDArray& stateV, NDArray& stateM,
                            NDArray& stateH, const double dLr, const double dBeta1, const double dBeta2,
                            const double dEpsilon, const int nIteration) {
  const sd::LongType len = gradient.lengthOf();
  if (len <= 0) return;

  const T* grad = gradient.bufferAsT<T>();
  const T* initV = initStateV.bufferAsT<T>();
  const T* initM = initStateM.bufferAsT<T>();
  const T* initH = initStateH.bufferAsT<T>();

  T* up = update.bufferAsT<T>();
  T* stV = stateV.bufferAsT<T>();
  T* stM = stateM.bufferAsT<T>();
  T* stH = stateH.bufferAsT<T>();

  const T lr = static_cast<T>(dLr);
  const T beta1 = static_cast<T>(dBeta1);
  const T beta2 = static_cast<T>(dBeta2);
  T epsilon = static_cast<T>(dEpsilon);
  //fp16 to prevent underflow
  if(epsilon == 0.0) {
    epsilon = static_cast<T>(1e-7);
  }
  const T iteration = static_cast<T>(nIteration);

  T epsilonT = lr * sd::math::sd_sqrt<T, T>(1.0 - sd::math::sd_pow<T, T, T>(beta2, (iteration + 1))) /
               (1.0 - sd::math::sd_pow<T, T, T>(beta1, (iteration + 1)));

  if (sd::math::sd_isnan(epsilonT) || 0 == epsilonT || sd::math::sd_isinf(epsilonT)) epsilonT = epsilon;

  const T mbeta1 = (1 - beta1);
  const T mbeta2 = (1 - beta2);

  // Cache shape information
  const auto gradientShapeInfo = gradient.shapeInfo();
  const auto updateShapeInfo = update.shapeInfo();
  const auto initStateVShapeInfo = initStateV.shapeInfo();
  const auto stateVShapeInfo = stateV.shapeInfo();
  const auto initStateMShapeInfo = initStateM.shapeInfo();
  const auto stateMShapeInfo = stateM.shapeInfo();
  const auto initStateHShapeInfo = initStateH.shapeInfo();
  const auto stateHShapeInfo = stateH.shapeInfo();

  const auto gradRank = shape::rank(gradientShapeInfo);
  const auto* gradShape = shape::shapeOf(gradientShapeInfo);
  const auto* gradStride = shape::stride(gradientShapeInfo);
  const auto* updateStride = shape::stride(updateShapeInfo);
  const auto* initStateVStride = shape::stride(initStateVShapeInfo);
  const auto* stateVStride = shape::stride(stateVShapeInfo);
  const auto* initStateMStride = shape::stride(initStateMShapeInfo);
  const auto* stateMStride = shape::stride(stateMShapeInfo);
  const auto* initStateHStride = shape::stride(initStateHShapeInfo);
  const auto* stateHStride = shape::stride(stateHShapeInfo);

  bool bXZsame = shape::haveSameShapeAndStrides(gradientShapeInfo, updateShapeInfo);
  bool bXInVSame = shape::haveSameShapeAndStrides(gradientShapeInfo, initStateVShapeInfo);
  bool bXStVSame = shape::haveSameShapeAndStrides(gradientShapeInfo, stateVShapeInfo);
  bool bXInMSame = shape::haveSameShapeAndStrides(gradientShapeInfo, initStateMShapeInfo);
  bool bXStMSame = shape::haveSameShapeAndStrides(gradientShapeInfo, stateMShapeInfo);
  bool bXInHSame = shape::haveSameShapeAndStrides(gradientShapeInfo, initStateHShapeInfo);
  bool bXStHSame = shape::haveSameShapeAndStrides(gradientShapeInfo, stateHShapeInfo);

  const bool allSame = bXZsame && bXInVSame && bXStVSame && bXInMSame && bXStMSame && bXInHSame && bXStHSame;
  const bool isDense = allSame && (shape::isDenseRowMajor(gradientShapeInfo) ||
                                   shape::strideDescendingCAscendingF(const_cast<sd::LongType*>(gradientShapeInfo)));
  if (isDense) {
    runAmsGradUpdaterRange_(len, [&](sd::LongType start, sd::LongType stop) {
      for (sd::LongType i = start; i < stop; ++i) {
        const T g = grad[i];
        const T m = sd::math::sd_add_materialized(beta1 * initM[i], g * mbeta1);
        const T v = sd::math::sd_add_materialized(beta2 * initV[i], g * g * mbeta2);
        const T h = sd::math::sd_max(initH[i], v);
        stM[i] = m;
        stV[i] = v;
        stH[i] = h;
        up[i] = epsilonT * m / (sd::math::sd_sqrt<T, T>(h) + epsilon);
      }
    });
    return;
  }

  runAmsGradUpdaterRange_(len, [&](sd::LongType start, sd::LongType stop) {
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

      sd::LongType initVOffset;
      if (bXInVSame) {
        initVOffset = xOffset;
      } else {
        COORDS2INDEX(gradRank, initStateVStride, coords, initVOffset);
      }

      sd::LongType stVOffset;
      if (bXStVSame) {
        stVOffset = xOffset;
      } else {
        COORDS2INDEX(gradRank, stateVStride, coords, stVOffset);
      }

      sd::LongType initMOffset;
      if (bXInMSame) {
        initMOffset = xOffset;
      } else {
        COORDS2INDEX(gradRank, initStateMStride, coords, initMOffset);
      }

      sd::LongType stMOffset;
      if (bXStMSame) {
        stMOffset = xOffset;
      } else {
        COORDS2INDEX(gradRank, stateMStride, coords, stMOffset);
      }

      sd::LongType initHOffset;
      if (bXInHSame) {
        initHOffset = xOffset;
      } else {
        COORDS2INDEX(gradRank, initStateHStride, coords, initHOffset);
      }

      sd::LongType stHOffset;
      if (bXStHSame) {
        stHOffset = xOffset;
      } else {
        COORDS2INDEX(gradRank, stateHStride, coords, stHOffset);
      }

      // See updaterAmsGrad.cu's identical comment: two independent products
      // each, same math::sd_add_materialized boundary.
      stM[stMOffset] = sd::math::sd_add_materialized(beta1 * initM[initMOffset], grad[xOffset] * mbeta1);
      stV[stVOffset] =
          sd::math::sd_add_materialized(beta2 * initV[initVOffset], grad[xOffset] * grad[xOffset] * mbeta2);
      stH[stHOffset] = sd::math::sd_max(initH[initHOffset], stV[stVOffset]);

      up[zOffset] = epsilonT * stM[stMOffset] / (sd::math::sd_sqrt<T, T>(stH[stHOffset]) + epsilon);
    }
  });
  return;
}

void updaterAmsGrad(sd::LaunchContext* context, NDArray& gradient, NDArray& initStateV,
                    NDArray& initStateM, NDArray& initStateH, NDArray& update, NDArray& stateV,
                    NDArray& stateM, NDArray& stateH, const double dLr, const double dBeta1, const double dBeta2,
                    const double dEpsilon, const int nIteration) {
  BUILD_SINGLE_SELECTOR(gradient.dataType(), amsGradUpdater_,
                        (gradient, initStateV, initStateM, initStateH, update, stateV, stateM, stateH, dLr, dBeta1,
                            dBeta2, dEpsilon, nIteration),
                        SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif