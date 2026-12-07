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
// Created by raver119 on 18.12.17.
//
#include <execution/Threads.h>
#include <helpers/ConstantTadHelper.h>

#include <helpers/shape.h>
#include <loops/summarystatsreduce.h>
#include <ops/ops.h>
#include <system/Environment.h>
#include <system/op_boilerplate.h>
#include <types/types.h>
#include <algorithm>

using namespace simdOps;

namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
int cpuDecodeSpinPoolMaxThreads();
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
int cpuWideSpinPoolMaxThreads();
}  // namespace detail
}  // namespace sd

namespace functions {
namespace summarystats {

namespace {
inline bool summaryIsDenseC_(const sd::LongType *shapeInfo) {
  if (shape::order(shapeInfo) != 'c' ||
      !shape::strideDescendingCAscendingF(const_cast<sd::LongType *>(shapeInfo))) {
    return false;
  }
  const int rank = shape::rank(shapeInfo);
  const sd::LongType *shp = shape::shapeOf(shapeInfo);
  const sd::LongType *str = shape::stride(shapeInfo);
  sd::LongType expected = 1;
  for (int d = rank - 1; d >= 0; --d) {
    if (shp[d] > 1 && str[d] != expected) return false;
    expected *= shp[d];
  }
  return true;
}

template <typename Fn>
inline void summaryRunSpinOrParallel_(sd::LongType totalTads, sd::LongType totalElems, Fn &&fn) {
  if (totalTads <= 0) return;
  const int physMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  if (totalTads <= 1 || physMax <= 1 || totalElems < 16384) {
    fn(0, totalTads);
    return;
  }
  struct SpinCtx {
    Fn *fn;
    sd::LongType total;
    int workers;
  };
  auto spinFn = [](int tid, void *raw) {
    auto *c = static_cast<SpinCtx *>(raw);
    const sd::LongType s = (c->total * tid) / c->workers;
    const sd::LongType e = (c->total * (tid + 1)) / c->workers;
    if (s < e) (*c->fn)(s, e);
  };
  if (totalElems < 262144) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {totalTads, static_cast<sd::LongType>(cap), std::max<sd::LongType>(2, totalElems / 16384)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, totalTads, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {totalTads, static_cast<sd::LongType>(cap), std::max<sd::LongType>(2, totalElems / 32768)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, totalTads, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_tad(work, 0, totalTads, 1, std::min<sd::LongType>(totalTads, physMax));
}
}  // namespace

template <typename X, typename Z>
Z SummaryStatsReduce<X, Z>::execScalar(const int opNum, const bool biasCorrected,  void *x,
                                       sd::LongType *xShapeInfo, void *extraParams) {
 RETURNING_DISPATCH_BY_OPNUM_TT(execScalar, PARAMS(biasCorrected, x, xShapeInfo, extraParams), SUMMARY_STATS_OPS);
}

template <typename X, typename Z>
void SummaryStatsReduce<X, Z>::execScalar(const int opNum, const bool biasCorrected,  void *x,
                                          sd::LongType *xShapeInfo, void *extraParams, void *z,
                                          sd::LongType *zShapeInfo) {
 DISPATCH_BY_OPNUM_TT(execScalar, PARAMS(biasCorrected, x, xShapeInfo, extraParams, z, zShapeInfo), SUMMARY_STATS_OPS);
}

template <typename X, typename Z>
void SummaryStatsReduce<X, Z>::exec(int opNum, bool biasCorrected,  void *x,
                                    sd::LongType *xShapeInfo, void *extraParams, void *z,
                                    sd::LongType *zShapeInfo,
                                   sd::LongType *dimension, sd::LongType dimensionLength) {
 DISPATCH_BY_OPNUM_TT(exec,
                      PARAMS(biasCorrected, x, xShapeInfo, extraParams, z, zShapeInfo, dimension, dimensionLength),
                      SUMMARY_STATS_OPS);
}

template <typename X, typename Z>
template <typename OpType>
void SummaryStatsReduce<X, Z>::execScalar(const bool biasCorrected,  void *vx,  sd::LongType *xShapeInfo,
                                         void *vextraParams, void *vz,  sd::LongType *zShapeInfo) {
 auto z = reinterpret_cast<Z *>(vz);
 z[0] = execScalar<OpType>(biasCorrected, vx, xShapeInfo, vextraParams);
}

template <typename X, typename Z>
template <typename OpType>
Z SummaryStatsReduce<X, Z>::execScalar(const bool biasCorrected,  void *vx,  sd::LongType *xShapeInfo,
                                      void *vextraParams) {
 auto x = reinterpret_cast<const X *>(vx);
 auto extraParams = reinterpret_cast<Z *>(vextraParams);

 SummaryStatsData<X> startingIndex;
 startingIndex.initialize();
 const sd::LongType length = shape::length(xShapeInfo);

 if (summaryIsDenseC_(xShapeInfo)) {
   for (sd::LongType i = 0; i < length; ++i) {
     SummaryStatsData<X> curr;
     curr.initWithValue(x[i]);
     startingIndex = update(startingIndex, curr, extraParams);
   }
   return OpType::getValue(biasCorrected, startingIndex);
 }

 // Cache shape-related values
 sd::LongType xRank = shape::rank(xShapeInfo);
 sd::LongType *xShape = shape::shapeOf(xShapeInfo);
 sd::LongType *xStride = shape::stride(xShapeInfo);
 sd::LongType coords[SD_MAX_RANK];

 for (sd::LongType i = 0; i < length; i++) {
   INDEX2COORDS(i, xRank, xShape, coords);
   sd::LongType xOffset;
   COORDS2INDEX(xRank, xStride, coords, xOffset);

   SummaryStatsData<X> curr;
   curr.initWithValue(x[xOffset]);
   startingIndex = update(startingIndex, curr, extraParams);
 }

 return OpType::getValue(biasCorrected, startingIndex);
}

template <typename X, typename Z>
template <typename OpType>
void SummaryStatsReduce<X, Z>::exec(bool biasCorrected,  void *vx,  sd::LongType *xShapeInfo,
                                   void *vextraParams, void *vz,  sd::LongType *zShapeInfo,
                                   sd::LongType *dimension, sd::LongType dimensionLength) {
 auto x = reinterpret_cast< X *>(vx);
 auto z = reinterpret_cast<Z *>(vz);
 auto extraParams = reinterpret_cast<Z *>(vextraParams);
 auto resultLength = shape::length(zShapeInfo);

 if (sd::ArrayOptions::arrayType(xShapeInfo) == sd::ArrayType::EMPTY) {
   if (sd::ArrayOptions::arrayType(zShapeInfo) == sd::ArrayType::EMPTY) return;
   SummaryStatsData<X> comp;
   comp.initialize();
   const Z emptyVal = OpType::getValue(biasCorrected, comp);
   if (summaryIsDenseC_(zShapeInfo)) {
     for (sd::LongType i = 0; i < resultLength; ++i) z[i] = emptyVal;
   } else {
     const sd::LongType zRank = shape::rank(zShapeInfo);
     const sd::LongType *zShape = shape::shapeOf(zShapeInfo);
     const sd::LongType *zStride = shape::stride(zShapeInfo);
     sd::LongType coords[SD_MAX_RANK];
     for (sd::LongType i = 0; i < resultLength; ++i) {
       INDEX2COORDS(i, zRank, zShape, coords);
       sd::LongType zOffset;
       COORDS2INDEX(zRank, zStride, coords, zOffset);
       z[zOffset] = emptyVal;
     }
   }
   return;
 }

 if (shape::isScalar(zShapeInfo)) {
   z[0] = execScalar<OpType>(biasCorrected, (void *)x, xShapeInfo, extraParams);
   return;
 }

 if (dimensionLength < 1) return;

 auto tadPack = sd::ConstantTadHelper::getInstance().tadForDimensions(const_cast<sd::LongType*>(xShapeInfo), dimension, dimensionLength);
 if (resultLength == 1 || dimensionLength == shape::rank(xShapeInfo) || tadPack->numberOfTads() == 1) {
   z[0] = execScalar<OpType>(biasCorrected, x, xShapeInfo, extraParams);
   return;
 }

 auto tadShapeShapeInfo = tadPack->primaryShapeInfo();
 const sd::LongType *tadOffsets = tadPack->primaryOffsets();
 const sd::LongType tadLength = shape::length(tadShapeShapeInfo);
 const bool denseTad = summaryIsDenseC_(tadShapeShapeInfo);
 const bool denseZ = summaryIsDenseC_(zShapeInfo);
 const sd::LongType zRank = shape::rank(zShapeInfo);
 const sd::LongType *zShape = shape::shapeOf(zShapeInfo);
 const sd::LongType *zStride = shape::stride(zShapeInfo);

 // Cache TAD shape-related values
 const sd::LongType tadRank = shape::rank(tadShapeShapeInfo);
 const sd::LongType *tadShape = shape::shapeOf(tadShapeShapeInfo);
 const sd::LongType *tadStride = shape::stride(tadShapeShapeInfo);

 if (denseTad && denseZ) {
   summaryRunSpinOrParallel_(resultLength, resultLength * tadLength, [=](sd::LongType start, sd::LongType stop) {
     for (sd::LongType r = start; r < stop; ++r) {
       const X *tx = x + tadOffsets[r];
       SummaryStatsData<X> comp;
       comp.initWithValue(tx[0]);
       for (sd::LongType i = 1; i < tadLength; ++i) {
         SummaryStatsData<X> indexVal2;
         indexVal2.initWithValue(tx[i]);
         comp = update(comp, OpType::op(indexVal2, extraParams), extraParams);
       }
       z[r] = OpType::getValue(biasCorrected, comp);
     }
   });
   return;
 }

 summaryRunSpinOrParallel_(resultLength, resultLength * tadLength, [=](sd::LongType start, sd::LongType stop) {
   sd::LongType coords[SD_MAX_RANK];
   for (sd::LongType r = start; r < stop; ++r) {
     const X *tx = x + tadOffsets[r];
     SummaryStatsData<X> comp;
     comp.initWithValue(tx[0]);

     if (denseTad) {
       for (sd::LongType i = 1; i < tadLength; ++i) {
         SummaryStatsData<X> indexVal2;
         indexVal2.initWithValue(tx[i]);
         comp = update(comp, OpType::op(indexVal2, extraParams), extraParams);
       }
     } else {
       for (sd::LongType i = 1; i < tadLength; ++i) {
         INDEX2COORDS(i, tadRank, tadShape, coords);
         sd::LongType xOffset;
         COORDS2INDEX(tadRank, tadStride, coords, xOffset);

         SummaryStatsData<X> indexVal2;
         indexVal2.initWithValue(tx[xOffset]);
         comp = update(comp, OpType::op(indexVal2, extraParams), extraParams);
       }
     }

     const Z val = OpType::getValue(biasCorrected, comp);
     if (denseZ) {
       z[r] = val;
     } else {
       INDEX2COORDS(r, zRank, zShape, coords);
       sd::LongType zOffset;
       COORDS2INDEX(zRank, zStride, coords, zOffset);
       z[zOffset] = val;
     }
   }
 });
}

BUILD_DOUBLE_TEMPLATE( class SummaryStatsReduce, , SD_COMMON_TYPES, SD_FLOAT_TYPES);
}  // namespace summarystats
}  // namespace functions