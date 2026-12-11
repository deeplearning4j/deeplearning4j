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

#pragma once

// @author raver119@gmail.com
// @author Yurii Shyrma (iuriish@yahoo.com), created on 19.11.2018

#include <execution/Threads.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/Loops.h>
#include <loops/legacy_ops.h>
#include <loops/reduce3.h>
#include <system/op_boilerplate.h>
#include <types/types.h>
#include <system/env_functions.h>

using namespace simdOps;

namespace functions {
namespace reduce3 {



//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
template <typename OpType>
void Reduce3<X, Z>::execScalar(const void *vx, const sd::LongType *xShapeInfo, void *vextraParams, const void *vy,
                               const sd::LongType *yShapeInfo, void *vz, const sd::LongType *zShapeInfo) {
  auto x = reinterpret_cast<const X *>(vx);
  auto y = reinterpret_cast<const X *>(vy);
  auto z = reinterpret_cast<Z *>(vz);
  auto extraParams = reinterpret_cast<Z *>(vextraParams);

  auto length = shape::length(xShapeInfo);

  if (sd::ArrayOptions::arrayType(xShapeInfo) == sd::ArrayType::EMPTY ||
      sd::ArrayOptions::arrayType(yShapeInfo) == sd::ArrayType::EMPTY) {
    if (sd::ArrayOptions::arrayType(zShapeInfo) == sd::ArrayType::EMPTY) return;
    using InterType = typename OpType::InterType;
    InterType extraParamsVals[3] = {(InterType)0.0f, (InterType)0.0f, (InterType)0.0f};
    if constexpr (std::is_same_v<OpType, simdOps::EqualsWithEps<X, Z>>) {
      if (extraParams != nullptr) extraParamsVals[2] = static_cast<InterType>(extraParams[2]);
    }
    const auto zLen = shape::length(zShapeInfo);
    const Z emptyResult = OpType::postProcessInter(OpType::startingValueInter(x), 0, extraParamsVals);
    for (sd::LongType i = 0; i < zLen; i++) z[i] = emptyResult;
    return;
  }

  // Cache shape-related values
  sd::LongType xRank = shape::rank(xShapeInfo);
  sd::LongType yRank = shape::rank(yShapeInfo);
  sd::LongType *xShape = shape::shapeOf(xShapeInfo);
  sd::LongType *yShape = shape::shapeOf(yShapeInfo);
  sd::LongType *xStride = shape::stride(xShapeInfo);
  sd::LongType *yStride = shape::stride(yShapeInfo);

  // HALF/BFLOAT16 accumulate the running sum and the two extraParams (sum-of-squares etc.)
  // in InterType (float), narrowing to Z only once at the final postProcessInter store below.
  using InterType = typename OpType::InterType;
  InterType extraParamsVals[3] = {(InterType)0.0f, (InterType)0.0f, (InterType)0.0f};
  InterType startingVal = OpType::startingValueInter(x);
  int maxThreads = sd::math::sd_min<int>(64, sd::env_maxThreads());
  InterType intermediate[64];
  InterType extraParamsLocal[3 * 64];

  PRAGMA_OMP_SIMD
  for (int e = 0; e < maxThreads; e++) intermediate[e] = startingVal;

  // Norm accumulators are local to each worker; epsilon is immutable, not scratch.
  if constexpr (std::is_same_v<OpType, simdOps::EqualsWithEps<X, Z>>) {
    if (extraParams != nullptr) extraParamsVals[2] = static_cast<InterType>(extraParams[2]);
  }
  PRAGMA_OMP_SIMD
  for (int e = 0; e < maxThreads; e++) {
    extraParamsLocal[3 * e] = (InterType)0;
    extraParamsLocal[3 * e + 1] = (InterType)0;
    extraParamsLocal[3 * e + 2] = extraParamsVals[2];
  }

  // Check if both arrays are contiguous with same shape
  bool isContiguous = (xRank == yRank);
  if (isContiguous && xRank > 0) {
    sd::LongType expectedStride = 1;
    for (int i = xRank - 1; i >= 0; --i) {
      if (xShape[i] == 1) continue;
      if (xStride[i] != expectedStride || yStride[i] != expectedStride || xShape[i] != yShape[i]) {
        isContiguous = false;
        break;
      }
      expectedStride *= xShape[i];
    }
  }

  auto func = PRAGMA_THREADS_FOR {
    if (isContiguous) {
      // Fast path: direct indexing for contiguous arrays
      for (auto i = start; i < stop; i++) {
        intermediate[thread_id] = OpType::updateInter(intermediate[thread_id],
                                                 OpType::opInter(x[i], y[i], extraParamsLocal + 3 * thread_id),
                                                 extraParamsLocal + 3 * thread_id);
      }
    } else {
      // General path with coordinate calculation
      for (auto i = start; i < stop; i++) {
        sd::LongType xCoords[SD_MAX_RANK];
        sd::LongType yCoords[SD_MAX_RANK];

        INDEX2COORDS(i, xRank, xShape, xCoords);
        INDEX2COORDS(i, yRank, yShape, yCoords);
        sd::LongType xOffset = 0, yOffset = 0;
        COORDS2INDEX(xRank, xStride, xCoords, xOffset);
        COORDS2INDEX(yRank, yStride, yCoords, yOffset);

        intermediate[thread_id] = OpType::updateInter(intermediate[thread_id],
                                                 OpType::opInter(x[xOffset], y[yOffset], extraParamsLocal + 3 * thread_id),
                                                 extraParamsLocal + 3 * thread_id);
      }
    }
  };

  maxThreads = samediff::Threads::parallel_for(func, 0, length, 1, maxThreads);


  // merge step
  for (int e = 0; e < maxThreads; e++) OpType::aggregateExtraParamsInter(extraParamsVals, extraParamsLocal + 3 * e);

  for (int e = 0; e < maxThreads; e++) startingVal = OpType::updateInter(startingVal, intermediate[e], extraParamsVals);

  // writing out result
  z[0] = OpType::postProcessInter(startingVal, length, extraParamsVals);
}

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
void Reduce3<X, Z>::execScalar(const int opNum, const void *vx, const sd::LongType *xShapeInfo, void *extraParamsVals,
                               const void *vy, const sd::LongType *yShapeInfo, void *vz,
                               const sd::LongType *zShapeInfo) {
  DISPATCH_BY_OPNUM_TT(execScalar, PARAMS(vx, xShapeInfo, extraParamsVals, vy, yShapeInfo, vz, zShapeInfo),
                       REDUCE3_OPS);
}

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
template <typename OpType>
void Reduce3<X, Z>::exec(const void *vx, const sd::LongType *xShapeInfo, void *vextraParams, const void *vy,
                         const sd::LongType *yShapeInfo, void *vz, const sd::LongType *zShapeInfo,
                         sd::LongType *dimension,
                         sd::LongType dimensionLength, sd::LongType start, sd::LongType stop) {
  auto x = reinterpret_cast<const X *>(vx);
  auto y = reinterpret_cast<const X *>(vy);
  auto z = reinterpret_cast<Z *>(vz);
  auto extraParams = reinterpret_cast<Z *>(vextraParams);

  if (shape::isScalar(zShapeInfo)) {
    execScalar<OpType>(vx, xShapeInfo, vextraParams, vy, yShapeInfo, vz, zShapeInfo);
    return;
  }

#ifdef SD_LOOPS_INLINED
  sd::Reduction3Loops<X, Z>::template loopReduce3<OpType>(x, xShapeInfo, y, yShapeInfo, z, zShapeInfo, dimension,
                                                          dimensionLength, extraParams, start, stop);
#else
  sd::Reduction3Loops<X, Z>::template innerloopReduce3<OpType>(x, xShapeInfo, y, yShapeInfo, z, zShapeInfo, dimension,
                                                               dimensionLength, extraParams, start, stop);
#endif
}

//////////////////////////////////////////////////////////////////////////
// Rest of the functions remain the same as they primarily dispatch to other functions
// or use the Reduction3Loops class which handles its own shape caching internally

template <typename X, typename Z>
template <typename OpType>
void Reduce3<X, Z>::exec(const void *vx, const sd::LongType *xShapeInfo, void *vextraParams, const void *vy,
                         const sd::LongType *yShapeInfo, void *vz, const sd::LongType *zShapeInfo,
                         sd::LongType *dimension,
                         sd::LongType dimensionLength, const sd::LongType *tadShapeInfo, const sd::LongType *tadOffsets,
                         sd::LongType start, sd::LongType stop) {
  auto x = reinterpret_cast<const X *>(vx);
  auto y = reinterpret_cast<const X *>(vy);
  auto z = reinterpret_cast<Z *>(vz);
  auto extraParams = reinterpret_cast<Z *>(vextraParams);
#ifdef SD_LOOPS_INLINED
  sd::Reduction3Loops<X, Z>::template loopReduce3<OpType>(x, xShapeInfo, y, yShapeInfo, z, zShapeInfo, dimension,
                                                          dimensionLength, extraParams, start, stop);
#else
  sd::Reduction3Loops<X, Z>::template innerloopReduce3<OpType>(x, xShapeInfo, y, yShapeInfo, z, zShapeInfo, dimension,
                                                               dimensionLength, extraParams, start, stop);
#endif
}

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
template <typename OpType>
void Reduce3<X, Z>::execAll(const void *vx, const sd::LongType *xShapeInfo, void *vextraParams, const void *vy,
                            const sd::LongType *yShapeInfo, void *vz, const sd::LongType *zShapeInfo,
                            sd::LongType *dimension,
                            sd::LongType dimensionLength, const sd::LongType *xTadShapeInfo, const sd::LongType *xOffsets,
                            const sd::LongType *yTadShapeInfo, const sd::LongType *yOffsets, sd::LongType start,
                            sd::LongType stop) {
  auto x = reinterpret_cast<const X *>(vx);
  auto y = reinterpret_cast<const X *>(vy);
  auto z = reinterpret_cast<Z *>(vz);
  auto extraParams = reinterpret_cast<Z *>(vextraParams);

#ifdef SD_LOOPS_INLINED
  sd::Reduction3Loops<X, Z>::template loopReduce3All<OpType>(x, xShapeInfo, y, yShapeInfo, z, zShapeInfo, xTadShapeInfo,
                                                             xOffsets, yTadShapeInfo, yOffsets, extraParams, start,
                                                             stop);
#else
  sd::Reduction3Loops<X, Z>::template innerloopReduce3All<OpType>(x, xShapeInfo, y, yShapeInfo, z, zShapeInfo,
                                                                  xTadShapeInfo, xOffsets, yTadShapeInfo, yOffsets,
                                                                  extraParams, start, stop);
#endif
}

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
void Reduce3<X, Z>::exec(int opNum, const void *vx, const sd::LongType *xShapeInfo, void *extraParamsVals,
                         const void *vy, const sd::LongType *yShapeInfo, void *vz, const sd::LongType *zShapeInfo,
                         sd::LongType *dimension, sd::LongType dimensionLength, sd::LongType start, sd::LongType stop) {
  DISPATCH_BY_OPNUM_TT(
      exec,
      PARAMS(vx, xShapeInfo, extraParamsVals, vy, yShapeInfo, vz, zShapeInfo, dimension, dimensionLength, start, stop),
      REDUCE3_OPS);
}

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
void Reduce3<X, Z>::exec(int opNum, const void *vx, const sd::LongType *xShapeInfo, void *extraParamsVals,
                         const void *vy, const sd::LongType *yShapeInfo, void *vz, const sd::LongType *zShapeInfo,
                         sd::LongType *dimension, sd::LongType dimensionLength, const sd::LongType *tadShapeInfo,
                         const sd::LongType *tadOffsets, sd::LongType start, sd::LongType stop) {
  DISPATCH_BY_OPNUM_TT(exec,
                       PARAMS(vx, xShapeInfo, extraParamsVals, vy, yShapeInfo, vz, zShapeInfo, dimension,
                              dimensionLength, tadShapeInfo, tadOffsets, start, stop),
                       REDUCE3_OPS);
}

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
void Reduce3<X, Z>::execAll(int opNum, const void *vx, const sd::LongType *xShapeInfo, void *extraParamsVals,
                            const void *vy, const sd::LongType *yShapeInfo, void *vz, const sd::LongType *zShapeInfo,
                            sd::LongType *dimension, sd::LongType dimensionLength, const sd::LongType *xTadShapeInfo,
                            const sd::LongType *xOffsets, const sd::LongType *yTadShapeInfo,
                            const sd::LongType *yOffsets, sd::LongType start, sd::LongType stop) {
  DISPATCH_BY_OPNUM_TT(execAll,
                       PARAMS(vx, xShapeInfo, extraParamsVals, vy, yShapeInfo, vz, zShapeInfo, dimension,
                              dimensionLength, xTadShapeInfo, xOffsets, yTadShapeInfo, yOffsets, start, stop),
                       REDUCE3_OPS);
}

}  // namespace reduce3
}  // namespace functions