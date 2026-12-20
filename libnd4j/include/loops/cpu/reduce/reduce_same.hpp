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
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See
 * the License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
#pragma once

//
//  @author raver119@gmail.com
//  @author Yurii Shyrma (iuriish@yahoo.com)
//
#include <helpers/ConstantTadHelper.h>
#include <helpers/Loops.h>
#include <helpers/OmpLaunchHelper.h>
#include <loops/legacy_ops.h>
#include <loops/reduce_same.h>
#include <system/op_boilerplate.h>
#include <types/types.h>
#include <system/env_functions.h>

#include <algorithm>
#include <chrono>

using namespace simdOps;

namespace functions {
namespace reduce {
template <typename X>
template <typename OpType>
void SD_HOST ReduceSameFunction<X>::execScalar(const void *vx, const sd::LongType *xShapeInfo, void *vextraParams,
                                               void *vz, const sd::LongType *zShapeInfo) {
  auto x = reinterpret_cast<const X *>(vx);
  auto z = reinterpret_cast<X *>(vz);
  auto extraParams = reinterpret_cast<X *>(vextraParams);

  const auto length = shape::length(xShapeInfo);

  if (shape::isEmptyConst(xShapeInfo)) {
    z[0] = OpType::startingValue(x);
    return;
  }

  if (sd::ArrayOptions::arrayType(xShapeInfo) == sd::ArrayType::EMPTY) {
    if (sd::ArrayOptions::arrayType(zShapeInfo) == sd::ArrayType::EMPTY) return;
    const auto startingVal = OpType::startingValue(x);

    for (sd::LongType i = 0; i < length; i++) {
      z[i] = startingVal;
    }
    return;
  }

  // Accumulate in InterType (float for X=HALF/BF16): HALF-typed accumulation
  // saturates the fp16 mantissa and overflows at 65504. Matches the CUDA kernels.
  using InterType = typename OpType::InterType;
  auto startingValue = OpType::startingValueInter(x);
  int maxThreads = sd::math::sd_min<int>(64, sd::env_maxThreads());
  InterType intermediate[64];

  PRAGMA_OMP_SIMD
  for (auto e = 0; e < maxThreads; e++) {
    intermediate[e] = startingValue;
  }

  sd::LongType xRank = shape::rank(xShapeInfo);
  sd::LongType* xShape = shape::shapeOf(xShapeInfo);
  sd::LongType* xStride = shape::stride(xShapeInfo);

  // The stride-aware walk counts i over the LOGICAL C-order index (INDEX2COORDS always unravels C-order); the direct x[i] walk counts over
  // memory. The two visit the same elements in the same order only for a C-order dense array, and the view flag says neither (a strided
  // array need not carry it, a dense view does), so the order and strides decide. Every op here folds in the logical order: a positional
  // op (Max, Min, AMax, AMin: ADR-0182) folds the index with the value, and Sum, Prod and ASum round in their visit order. That is the
  // order reduce_float and reduce_long take for every layout, the order the CUDA scalar kernels unravel (loops/cuda/reduce/reduce_same.cu),
  // and the order every lane reproduces (kernelspec nativeCpuReduceOrder: threadRange chunks over the logical index of a ReduceContract,
  // which carries shapes, not strides). An F-order or strided array, flagged or not, therefore takes the stride-aware walk.
  const bool strideAwareWalk = shape::order(xShapeInfo) != 'c' || !sd::isContiguousLayoutForLoops(xShapeInfo);

  if (strideAwareWalk) {
    auto func = PRAGMA_THREADS_FOR {
      InterType acc = startingValue;
      for (auto i = start; i < stop; i++) {
        sd::LongType coords[SD_MAX_RANK];
        INDEX2COORDS(i, xRank, xShape, coords);
        sd::LongType indexOffset;
        COORDS2INDEX(xRank, xStride, coords, indexOffset);
        acc = OpType::updateInter(acc, simdOps::reduceOpInterAt<OpType>(x[indexOffset], i, extraParams), extraParams);
      }
      intermediate[thread_id] = acc;
    };
    maxThreads = samediff::Threads::parallel_for(func, 0, length, 1, maxThreads);
  } else {
    auto func = PRAGMA_THREADS_FOR {
      InterType acc = startingValue;
      for (auto i = start; i < stop; i++) {
        acc = OpType::updateInter(acc, simdOps::reduceOpInterAt<OpType>(x[i], i, extraParams), extraParams);
      }
      intermediate[thread_id] = acc;
    };
    maxThreads = samediff::Threads::parallel_for(func, 0, length, 1, maxThreads);
  }

  // Merge the per-thread partials into intermediate[0]. A positional merge is a loop-carried select, so it runs as a plain loop (an
  // `omp simd` directive over it would license reordering a dependent chain; INC-5d5ab7ac4f51). Every other op keeps its simd merge.
  if constexpr (simdOps::hasOpInterAt<OpType>::value) {
    for (int e = 1; e < maxThreads; e++) {
      intermediate[0] = OpType::mergeInter(intermediate[0], intermediate[e], extraParams);
    }
  } else {
    PRAGMA_OMP_SIMD
    for (int e = 1; e < maxThreads; e++) {
      intermediate[0] = OpType::updateInter(intermediate[0], intermediate[e], extraParams);
    }
  }

  z[0] = OpType::postProcessInter(intermediate[0], length, extraParams);
}

template <typename X>
template <typename OpType>
X SD_HOST ReduceSameFunction<X>::execScalar(const void *vx, const sd::LongType *xShapeInfo, void *vextraParams) {
  auto x = reinterpret_cast<const X *>(vx);
  auto extraParams = reinterpret_cast<X *>(vextraParams);

  const sd::LongType length = shape::length(xShapeInfo);

  if (shape::isEmptyConst(xShapeInfo)) {
    return OpType::startingValue(x);
  }

  auto startingValue = OpType::startingValueInter(x);
  const bool strideAwareWalk = shape::order(xShapeInfo) != 'c' || !sd::isContiguousLayoutForLoops(xShapeInfo);
  if (!strideAwareWalk) {
    for (sd::LongType i = 0; i < length; i++) {
      startingValue = OpType::updateInter(startingValue, simdOps::reduceOpInterAt<OpType>(x[i], i, extraParams), extraParams);
    }
    return OpType::postProcessInter(startingValue, length, extraParams);
  }
  sd::LongType xRank = shape::rank(xShapeInfo);
  sd::LongType* xShape = shape::shapeOf(xShapeInfo);
  sd::LongType* xStride = shape::stride(xShapeInfo);

  for (sd::LongType i = 0; i < length; i++) {
    sd::LongType coords[SD_MAX_RANK];
    INDEX2COORDS(i, xRank, xShape, coords);
    sd::LongType indexOffset;
    COORDS2INDEX(xRank, xStride, coords, indexOffset);
    startingValue = OpType::updateInter(startingValue, simdOps::reduceOpInterAt<OpType>(x[indexOffset], i, extraParams), extraParams);
  }
  return OpType::postProcessInter(startingValue, length, extraParams);
}

template <typename X>
X ReduceSameFunction<X>::execScalar(const int opNum, const void *x, const sd::LongType *xShapeInfo, void *extraParams) {
  RETURNING_DISPATCH_BY_OPNUM_T(execScalar, PARAMS(x, xShapeInfo, extraParams), REDUCE_SAME_OPS);
}

template <typename X>
void ReduceSameFunction<X>::execScalar(const int opNum, const void *x, const sd::LongType *xShapeInfo,
                                       void *extraParams, void *z, const sd::LongType *zShapeInfo) {
  DISPATCH_BY_OPNUM_T(execScalar, PARAMS(x, xShapeInfo, extraParams, z, zShapeInfo), REDUCE_SAME_OPS);
}

template <typename X>
template <typename OpType>
void SD_HOST ReduceSameFunction<X>::exec(const void *x, const sd::LongType *xShapeInfo, void *extraParams, void *vz,
                                         const sd::LongType *zShapeInfo) {
  auto z = reinterpret_cast<X *>(vz);
  z[0] = execScalar<OpType>(x, xShapeInfo, extraParams);
}

template <typename X>
template <typename OpType>
void SD_HOST ReduceSameFunction<X>::exec(sd::memory::Workspace *workspace, const void *vx,
                                         const sd::LongType *xShapeInfo, void *vextraParams, void *vz,
                                         const sd::LongType *zShapeInfo, const sd::LongType *dims) {
  const X *x = reinterpret_cast<const X *>(vx);
  X *z = reinterpret_cast<X *>(vz);
  X *extraParams = reinterpret_cast<X *>(vextraParams);

  const sd::LongType xRank = shape::rank(xShapeInfo);
  const sd::LongType zRank = shape::rank(zShapeInfo);

  if (sd::ArrayOptions::arrayType(xShapeInfo) == sd::ArrayType::EMPTY) {
    const auto startingVal = OpType::startingValue(x);
    const auto zLen = shape::length(zShapeInfo);
    if (z != nullptr) {
      for (sd::LongType i = 0; i < zLen; i++) {
        z[i] = startingVal;
      }
    }
    return;
  }

  if (shape::length(zShapeInfo) == 1) {
    z[0] = execScalar<OpType>(x, xShapeInfo, extraParams);
    return;
  }

  if (OpType::requiresSpecialAccumulation) {
    OpType::execSpecial(x, xShapeInfo, extraParams, z, zShapeInfo, const_cast<sd::LongType *>(dims) + zRank,
                        xRank - zRank, nullptr, nullptr);
    return;
  }

  // A positional op (Max, Min, AMax, AMin; ADR-0182) numbers an element by its logical C-order index inside the reduced slice, with the
  // reduced axes taken in ASCENDING order whatever order the caller listed them in: a reduction over an axis set is order-independent, so
  // the caller's order must not choose a different first NaN or tie. The kept axes dims[0..zRank) and every other op's order are untouched.
  // Host-only: a fixed-size stack copy, no heap allocation, no device or stream operation.
  const sd::LongType *canonicalDims = dims;
  sd::LongType sortedDims[SD_MAX_RANK];
  if constexpr (simdOps::hasOpInterAt<OpType>::value) {
    for (sd::LongType d = 0; d < xRank; d++) sortedDims[d] = dims[d];
    std::sort(sortedDims + zRank, sortedDims + xRank);
    canonicalDims = sortedDims;
  }
#ifdef SD_LOOPS_INLINED
  sd::ReductionLoops<X, X, X>::template loopReduce<OpType>(workspace, x, xShapeInfo, z, zShapeInfo, canonicalDims, extraParams);
#else
  sd::ReductionSameLoops<X>::template innerloopReduce<OpType>(workspace, x, xShapeInfo, z, zShapeInfo, canonicalDims, extraParams);
#endif
}

template <typename X>
void ReduceSameFunction<X>::exec(int opNum, sd::memory::Workspace *workspace, const void *vx,
                                 const sd::LongType *xShapeInfo, void *vextraParams, void *vz,
                                 const sd::LongType *zShapeInfo, const sd::LongType *dims) {
  DISPATCH_BY_OPNUM_T(exec, PARAMS(workspace, vx, xShapeInfo, vextraParams, vz, zShapeInfo, dims), REDUCE_SAME_OPS);
}


}  // namespace reduce
}  // namespace functions
