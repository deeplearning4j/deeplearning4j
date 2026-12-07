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
// @author Yurii Shyrma (iuriish@yahoo.com)
//

#include <execution/Threads.h>
#include <helpers/OmpLaunchHelper.h>
#include <helpers/ShapeUtils.h>
#include <ops/declarable/helpers/batchnorm.h>
#include <ops/declarable/helpers/batchnorm_scale.h>
#include <system/Environment.h>
#include <algorithm>
#include <vector>

#if NOT_EXCLUDED(OP_batchnorm)
namespace sd {
namespace detail {
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
}  // namespace sd

namespace sd {
namespace ops {
namespace helpers {

namespace {

static bool bnIsDenseC_(NDArray* arr) {
  if (arr == nullptr || arr->ordering() != 'c') return false;
  LongType* info = arr->shapeInfo();
  if (!shape::strideDescendingCAscendingF(info)) return false;
  const int rank = shape::rank(info);
  const LongType* shp = shape::shapeOf(info);
  const LongType* str = shape::stride(info);
  LongType expected = 1;
  for (int d = rank - 1; d >= 0; --d) {
    if (shp[d] > 1 && str[d] != expected) return false;
    expected *= shp[d];
  }
  return true;
}

template <typename Fn>
static void bnRunSpinOrParallel_(LongType numItems, LongType workElems, Fn&& runRange) {
  if (numItems <= 0) return;
  if (numItems == 1 || workElems < 4096) {
    runRange(0, numItems);
    return;
  }
  const bool preferWide = workElems > 65536;
  const LongType physMax = std::min<LongType>(
      preferWide ? 16 : 8,
      std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));
  const int nW = static_cast<int>(std::min<LongType>(physMax, numItems));
  if (nW >= 2) {
    struct SpinCtx {
      Fn* fn;
      LongType total;
      int workers;
    } ctx{&runRange, numItems, nW};
    auto spinFn = +[](int taskId, void* raw) {
      auto* c = static_cast<SpinCtx*>(raw);
      const LongType r0 = (static_cast<LongType>(taskId) * c->total) / c->workers;
      const LongType r1 = (static_cast<LongType>(taskId + 1) * c->total) / c->workers;
      if (r0 < r1) (*c->fn)(r0, r1);
    };
    const bool ran = preferWide
                         ? (nW <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                            sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &ctx))
                         : sd::detail::tryRunCpuDecodeSpinTasks(nW, spinFn, &ctx);
    if (ran) return;
  }
  auto work = PRAGMA_THREADS_FOR { runRange(start, stop); };
  samediff::Threads::parallel_tad(work, 0, numItems, 1, std::min<LongType>(numItems, physMax));
}

}  // namespace

//////////////////////////////////////////////////////////////////////////
template <typename T>
static void batchnorm_(NDArray* input, NDArray* mean, NDArray* variance, NDArray* gamma,
                       NDArray* beta, NDArray* output, const std::vector<LongType>& axes, const double epsilon) {
  // formula: output = gamma * ((input - mean) / sqrt(variance + epsilon)) + beta

  const T* x = input->bufferAsT<T>();
  T* z = output->bufferAsT<T>();
  const T* m = mean->bufferAsT<T>();
  const T* v = variance->bufferAsT<T>();
  const T* g = gamma == nullptr ? nullptr : gamma->bufferAsT<T>();
  const T* b = beta == nullptr ? nullptr : beta->bufferAsT<T>();

  const bool xzSameOffset = shape::haveSameShapeAndStrides(input->shapeInfo(), output->shapeInfo());

  bool paramSameOffset = shape::haveSameShapeAndStrides(mean->shapeInfo(), variance->shapeInfo());
  if (paramSameOffset && gamma != nullptr)
    paramSameOffset &= shape::haveSameShapeAndStrides(mean->shapeInfo(), gamma->shapeInfo());
  if (paramSameOffset && beta != nullptr)
    paramSameOffset &= shape::haveSameShapeAndStrides(mean->shapeInfo(), beta->shapeInfo());

  const sd::LongType lenBig = input->lengthOf();
  const sd::LongType lenSmall = mean->lengthOf();
  if (lenBig == 0 || lenSmall == 0) return;

  // Dense C-order single-axis fast path (covers NCHW axis=1, NHWC axis=rank-1, and 2D [N, C]):
  // precomputes per-channel (mean, sigmaInvGam, beta) once with zero per-thread xOffsets/zOffsets
  // allocation or outerArrayOffsets coordinate sweeps, preserving exact scalar T arithmetic.
  if (axes.size() == 1 && axes[0] >= 0 && axes[0] < input->rankOf() &&
      input->sizeAt(static_cast<int>(axes[0])) == lenSmall && bnIsDenseC_(input) && bnIsDenseC_(output)) {
    const int rank = input->rankOf();
    const int axis = static_cast<int>(axes[0]);
    const LongType C = lenSmall;
    LongType outer = 1;
    for (int d = 0; d < axis; ++d) outer *= input->sizeAt(d);
    LongType inner = 1;
    for (int d = axis + 1; d < rank; ++d) inner *= input->sizeAt(d);

    std::vector<T> meanVec(static_cast<size_t>(C));
    std::vector<T> scaleVec(static_cast<size_t>(C));
    std::vector<T> betaVec(static_cast<size_t>(C));
    const LongType meanRank = shape::rank(mean->shapeInfo());
    const LongType varianceRank = shape::rank(variance->shapeInfo());
    const LongType gammaRank = gamma == nullptr ? 0 : shape::rank(gamma->shapeInfo());
    const LongType betaRank = beta == nullptr ? 0 : shape::rank(beta->shapeInfo());
    const LongType* meanShape = shape::shapeOf(mean->shapeInfo());
    const LongType* varianceShape = shape::shapeOf(variance->shapeInfo());
    const LongType* gammaShape = gamma == nullptr ? nullptr : shape::shapeOf(gamma->shapeInfo());
    const LongType* betaShape = beta == nullptr ? nullptr : shape::shapeOf(beta->shapeInfo());
    const LongType* meanStride = shape::stride(mean->shapeInfo());
    const LongType* varianceStride = shape::stride(variance->shapeInfo());
    const LongType* gammaStride = gamma == nullptr ? nullptr : shape::stride(gamma->shapeInfo());
    const LongType* betaStride = beta == nullptr ? nullptr : shape::stride(beta->shapeInfo());
    LongType coords[SD_MAX_RANK];
    for (LongType j = 0; j < C; ++j) {
      LongType meanOffset = 0;
      INDEX2COORDS(j, meanRank, meanShape, coords);
      COORDS2INDEX(meanRank, meanStride, coords, meanOffset);
      LongType varOffset = paramSameOffset ? meanOffset : 0;
      if (!paramSameOffset) {
        INDEX2COORDS(j, varianceRank, varianceShape, coords);
        COORDS2INDEX(varianceRank, varianceStride, coords, varOffset);
      }
      meanVec[static_cast<size_t>(j)] = m[meanOffset];
      T sigmaInvGam =
          static_cast<T>(1) / sd::math::sd_sqrt<T, T>(batchnormVariancePlusEpsilon<T>(v[varOffset], epsilon));
      if (g != nullptr) {
        LongType gammaOffset = paramSameOffset ? meanOffset : 0;
        if (!paramSameOffset) {
          INDEX2COORDS(j, gammaRank, gammaShape, coords);
          COORDS2INDEX(gammaRank, gammaStride, coords, gammaOffset);
        }
        sigmaInvGam *= g[gammaOffset];
      }
      scaleVec[static_cast<size_t>(j)] = sigmaInvGam;
      T betaVal = static_cast<T>(0);
      if (b != nullptr) {
        LongType betaOffset = paramSameOffset ? meanOffset : 0;
        if (!paramSameOffset) {
          INDEX2COORDS(j, betaRank, betaShape, coords);
          COORDS2INDEX(betaRank, betaStride, coords, betaOffset);
        }
        betaVal = b[betaOffset];
      }
      betaVec[static_cast<size_t>(j)] = betaVal;
    }

    const T* meanPtr = meanVec.data();
    const T* scalePtr = scaleVec.data();
    const T* betaPtr = betaVec.data();
    if (inner > 1) {
      const LongType totalPlanes = outer * C;
      bnRunSpinOrParallel_(totalPlanes, lenBig, [&](LongType p0, LongType p1) {
        for (LongType p = p0; p < p1; ++p) {
          const LongType c = p % C;
          const T mv = meanPtr[c];
          const T sv = scalePtr[c];
          const T bv = betaPtr[c];
          const T* xPlane = x + p * inner;
          T* zPlane = z + p * inner;
          PRAGMA_OMP_SIMD
          for (LongType i = 0; i < inner; ++i) {
            zPlane[i] = (xPlane[i] - mv) * sv + bv;
          }
        }
      });
    } else {
      bnRunSpinOrParallel_(outer, lenBig, [&](LongType r0, LongType r1) {
        for (LongType r = r0; r < r1; ++r) {
          const T* xRow = x + r * C;
          T* zRow = z + r * C;
          PRAGMA_OMP_SIMD
          for (LongType c = 0; c < C; ++c) {
            zRow[c] = (xRow[c] - meanPtr[c]) * scalePtr[c] + betaPtr[c];
          }
        }
      });
    }
    return;
  }

  const sd::LongType steps = lenBig / lenSmall;
  std::vector<sd::LongType> *dimsToExclude = ShapeUtils::evalDimsToExclude(input->rankOf(), axes.size(),axes.data());

  OmpLaunchHelper info(lenBig, lenSmall);

  auto func = PRAGMA_THREADS_DO {
    sd::LongType* xOffsets = nullptr;
    ALLOCATE(xOffsets, nullptr, steps, sd::LongType);
    sd::LongType* zOffsets = nullptr;
    if (xzSameOffset) {
      zOffsets = xOffsets;
    } else {
      ALLOCATE(zOffsets, nullptr, steps, sd::LongType);
    }
    sd::LongType* auxBuff = nullptr;
    ALLOCATE(auxBuff, nullptr, 2 * input->rankOf(), sd::LongType);

    sd::LongType meanRank = shape::rank(mean->shapeInfo());
    sd::LongType varianceRank = shape::rank(variance->shapeInfo());
    sd::LongType gammaRank = gamma == nullptr ? 0 : shape::rank(gamma->shapeInfo());
    sd::LongType betaRank = beta == nullptr ? 0 : shape::rank(beta->shapeInfo());
    sd::LongType *meanShape = shape::shapeOf(mean->shapeInfo());
    sd::LongType *varianceShape = shape::shapeOf(variance->shapeInfo());
    sd::LongType *gammaShape = gamma == nullptr ? nullptr : shape::shapeOf(gamma->shapeInfo());
    sd::LongType *betaShape = beta == nullptr ? nullptr : shape::shapeOf(beta->shapeInfo());
    sd::LongType *meanStride = shape::stride(mean->shapeInfo());
    sd::LongType *varianceStride = shape::stride(variance->shapeInfo());
    sd::LongType *gammaStride = gamma == nullptr ? nullptr : shape::stride(gamma->shapeInfo());
    sd::LongType *betaStride = beta == nullptr ? nullptr : shape::stride(beta->shapeInfo());


    for (sd::LongType j = 0; j < lenSmall; ++j) {
      const bool isOwner = (j < info._numThreads) ? thread_id == j : thread_id == (j % info._numThreads);

      if (!isOwner) continue;

      LongType meanCoords[SD_MAX_RANK];
      LongType varCoords[SD_MAX_RANK];
      LongType gammaCoords[SD_MAX_RANK];
      LongType betaCoords[SD_MAX_RANK];
      LongType meanOffset;
      LongType varOffset;
      LongType gammaOffset;
      LongType betaOffset;

      INDEX2COORDS(j, meanRank, meanShape, meanCoords);
      COORDS2INDEX(meanRank, meanStride, meanCoords, meanOffset);
      varOffset = paramSameOffset ? meanOffset : 0;
      if (!paramSameOffset) {
        INDEX2COORDS(j, varianceRank, varianceShape, varCoords);
        COORDS2INDEX(varianceRank, varianceStride, varCoords, varOffset);
      }

      const auto meanVal = m[meanOffset];
      // t1 through the one definition the oneDNN batchnorm primitive's native prologue also calls
      // (batchnorm_scale.h): the DOUBLE epsilon is added in double and rounded once to T.
      auto sigmaInvGam =
          static_cast<T>(1) / sd::math::sd_sqrt<T, T>(batchnormVariancePlusEpsilon<T>(v[varOffset], epsilon));

      if (g != nullptr) {
        gammaOffset = paramSameOffset ? meanOffset : 0;
        if (!paramSameOffset) {
          INDEX2COORDS(j, gammaRank, gammaShape, gammaCoords);
          COORDS2INDEX(gammaRank, gammaStride, gammaCoords, gammaOffset);
        }
        sigmaInvGam *= g[gammaOffset];
      }

      T betaVal = static_cast<T>(0);
      if (b != nullptr) {
        betaOffset = paramSameOffset ? meanOffset : 0;
        if (!paramSameOffset) {
          INDEX2COORDS(j, betaRank, betaShape, betaCoords);
          COORDS2INDEX(betaRank, betaStride, betaCoords, betaOffset);
        }
        betaVal = b[betaOffset];
      }

      // calculate offsets for input and output
      shape::outerArrayOffsets(xOffsets, j, input->shapeInfo(), mean->shapeInfo(), auxBuff, dimsToExclude->data());
      if (!xzSameOffset)
        shape::outerArrayOffsets(zOffsets, j, output->shapeInfo(), mean->shapeInfo(), auxBuff, dimsToExclude->data());

          PRAGMA_OMP_SIMD
      for (sd::LongType i = 0; i < steps; ++i) z[zOffsets[i]] = (x[xOffsets[i]] - meanVal) * sigmaInvGam + betaVal;
    }

    RELEASE(auxBuff, nullptr);
    RELEASE(xOffsets, nullptr);
    if (!xzSameOffset) RELEASE(zOffsets, nullptr);
  };

  samediff::Threads::parallel_do(func, info._numThreads);

  delete dimsToExclude;
}
//////////////////////////////////////////////////////////////////////////
template <typename T>
static void batchnorm2_(NDArray* input, NDArray* mean, NDArray* variance, NDArray* gamma,
                        NDArray* beta, NDArray* output, const std::vector<int>& axes, const double epsilon) {
  // formula: output = gamma * ((input - mean) / sqrt(variance + epsilon)) + beta

  const auto x = input->bufferAsT<T>();
  auto z = output->bufferAsT<T>();
  const auto m = mean->bufferAsT<T>();
  const auto v = variance->bufferAsT<T>();
  const auto g = gamma == nullptr ? nullptr : gamma->bufferAsT<T>();
  const auto b = beta == nullptr ? nullptr : beta->bufferAsT<T>();

  // xRank == zRank, minRank = meanRank = varianceRank = gammaRank = betaRank
  const sd::LongType xRank = input->rankOf();
  const sd::LongType minRank = mean->rankOf();
  const sd::LongType numAxes = axes.size();

  const bool xzSameOffset = shape::haveSameShapeAndStrides(input->shapeInfo(), output->shapeInfo());

  bool paramSameOffset = shape::haveSameShapeAndStrides(mean->shapeInfo(), variance->shapeInfo());
  if (paramSameOffset && gamma != nullptr)
    paramSameOffset &= shape::haveSameShapeAndStrides(mean->shapeInfo(), gamma->shapeInfo());
  if (paramSameOffset && beta != nullptr)
    paramSameOffset &= shape::haveSameShapeAndStrides(mean->shapeInfo(), beta->shapeInfo());

  auto func = PRAGMA_THREADS_FOR {
    sd::LongType xzCoords[SD_MAX_RANK], minCoords[SD_MAX_RANK];

    for (sd::LongType i = 0, j = 0; i < xRank; ++i)
      if (j < numAxes && i != axes[j])
        minCoords[i] = 0;
      else
        ++j;

    sd::LongType *inputShape = input->shapeOf();
    sd::LongType *inputStride = input->stridesOf();

    sd::LongType *outputShape = output->shapeOf();
    sd::LongType *outputStride = output->stridesOf();

    sd::LongType *meanShape = mean->shapeOf();
    sd::LongType *varianceShape = variance->shapeOf();
    sd::LongType *gammaShape = gamma == nullptr ? nullptr : gamma->shapeOf();
    sd::LongType *betaShape = beta == nullptr ? nullptr : beta->shapeOf();

    sd::LongType *meanStride = mean->stridesOf();
    sd::LongType *varianceStride = variance->stridesOf();

    sd::LongType *gammaStride = gamma == nullptr ? nullptr : gamma->stridesOf();
    sd::LongType *betaStride = beta == nullptr ? nullptr : beta->stridesOf();
    for (sd::LongType i = start; i < stop; i++) {
      INDEX2COORDS(i, xRank, inputShape, xzCoords);

      sd::LongType xOffset;
      COORDS2INDEX(xRank, inputStride, xzCoords, xOffset);
      sd::LongType zOffset = xzSameOffset ? xOffset : 0;
      if (!xzSameOffset) {
        COORDS2INDEX(xRank,outputStride, xzCoords, zOffset);
      }

      if (minRank == xRank) {
        for (sd::LongType j = 0; j < numAxes; ++j) minCoords[axes[j]] = xzCoords[axes[j]];
      } else  // minRank = numAxes = 1 in this case
        minCoords[0] = xzCoords[axes[0]];

      sd::LongType meanOffset, varianceOffset;
      COORDS2INDEX(minRank, meanStride, minCoords, meanOffset);
      varianceOffset = paramSameOffset ? meanOffset : 0;
      if (!paramSameOffset) {
        COORDS2INDEX(minRank, varianceStride, minCoords, varianceOffset);
      }

      T sigmaInvGam = 1. / sd::math::sd_sqrt<T, T>(v[varianceOffset] + epsilon);

      if (g != nullptr) {
        sd::LongType gammaOffset = paramSameOffset ? meanOffset : 0;
        if (!paramSameOffset) {
          COORDS2INDEX(minRank,gammaStride, minCoords, gammaOffset);
        }
        sigmaInvGam *= g[gammaOffset];
      }

      z[zOffset] = (x[xOffset] - m[meanOffset]) * sigmaInvGam;

      if (b != nullptr) {
        sd::LongType betaOffset = paramSameOffset ? meanOffset : 0;
        if (!paramSameOffset) {
          COORDS2INDEX(minRank,betaStride, minCoords, betaOffset);
        }
        z[zOffset] += b[betaOffset];
      }
    }
  };

  samediff::Threads::parallel_for(func, 0, input->lengthOf());
}
//////////////////////////////////////////////////////////////////////////
void batchnorm(NDArray* input, NDArray* mean, NDArray* variance, NDArray* gamma,
               NDArray* beta, NDArray* output, const std::vector<LongType>& axes, const double epsilon) {
  // batchnorm2_ is still slower ?
  BUILD_SINGLE_SELECTOR(input->dataType(), batchnorm_, (input, mean, variance, gamma, beta, output, axes, epsilon),
                        SD_FLOAT_TYPES);
}

BUILD_SINGLE_TEMPLATE( void batchnorm_,
                      (NDArray* input, NDArray* mean, NDArray* variance, NDArray* gamma,
                          NDArray* beta, NDArray* output, const std::vector<sd::LongType>& axes, const double epsilon),
                      SD_FLOAT_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
