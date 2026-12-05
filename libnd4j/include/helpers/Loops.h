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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 14.03.2019
//

#ifndef LIBND4J_LOOPS_H
#define LIBND4J_LOOPS_H
#include <array/DataTypeUtils.h>
#include <execution/Threads.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/LoopKind.h>
#include <helpers/OmpLaunchHelper.h>
#include <helpers/shape.h>
#include <loops/indexreduce.h>
#include <ops/ops.h>

#include <cstring>
#include <functional>
#include <type_traits>

namespace sd {

// Helper to check if array has contiguous (packed) memory layout without using EWS
static inline bool isContiguousLayoutForLoops(const LongType* shapeInfo) {
  const int rank = shape::rank(shapeInfo);
  if (rank == 0) return true;  // Scalar is contiguous

  const LongType* shapePtr = shape::shapeOf(shapeInfo);
  const LongType* stridePtr = shape::stride(shapeInfo);
  const char order = shape::order(shapeInfo);

  if (order == 'c') {
    LongType expectedStride = 1;
    for (int i = rank - 1; i >= 0; --i) {
      if (shapePtr[i] == 1) continue;
      if (stridePtr[i] != expectedStride) return false;
      expectedStride *= shapePtr[i];
    }
  } else {
    LongType expectedStride = 1;
    for (int i = 0; i < rank; ++i) {
      if (shapePtr[i] == 1) continue;
      if (stridePtr[i] != expectedStride) return false;
      expectedStride *= shapePtr[i];
    }
  }
  return true;
}

template <typename X, typename Z, typename E>
class  ReductionLoops {
 protected:
 public:
  template <typename OpType>
  static SD_INLINE void loopReduce(memory::Workspace* workspace, const X* x, const LongType* xShapeInfo, Z* z,
                                   const LongType* zShapeInfo, const LongType* dims, E* extraParams);
};

template <typename X, typename Z>
class SD_LIB_HIDDEN ReductionFloatLoops : public ReductionLoops<X, Z, Z> {
 public:
  static void wrapper(int opNum, memory::Workspace* workspace, const X* x, const LongType* xShapeInfo, Z* z,
                      const LongType* zShapeInfo, const LongType* dims, Z* extraParams);

  template <typename OpType>
  static void innerloopReduce(memory::Workspace* workspace, const X* x, const LongType* xShapeInfo, Z* z,
                              const LongType* zShapeInfo, const LongType* dims, Z* extraParams);
};

template <typename X, typename Z>
class SD_LIB_HIDDEN ReductionBoolLoops : public ReductionLoops<X, Z, X> {
 public:
  static void wrapper(int opNum, memory::Workspace* workspace, const X* x, const LongType* xShapeInfo, Z* z,
                      const LongType* zShapeInfo, const LongType* dims, X* extraParams);

  template <typename OpType>
  static void innerloopReduce(memory::Workspace* workspace, const X* x, const LongType* xShapeInfo, Z* z,
                              const LongType* zShapeInfo, const LongType* dims, X* extraParams);
};

template <typename X, typename Z>
class SD_LIB_HIDDEN ReductionLongLoops : public ReductionLoops<X, Z, X> {
 public:
  static void wrapper(int opNum, memory::Workspace* workspace, const X* x, const LongType* xShapeInfo, Z* z,
                      const LongType* zShapeInfo, const LongType* dims, X* extraParams);

  template <typename OpType>
  static void innerloopReduce(memory::Workspace* workspace, const X* x, const LongType* xShapeInfo, Z* z,
                              const LongType* zShapeInfo, const LongType* dims, X* extraParams);
};

template <typename X>
class  ReductionSameLoops : public ReductionLoops<X, X, X> {
 public:
  static void wrapper(int opNum, memory::Workspace* workspace, const X* x, const LongType* xShapeInfo, X* z,
                      const LongType* zShapeInfo, const LongType* dims, X* extraParams);

  template <typename OpType>
  static void innerloopReduce(memory::Workspace* workspace, const X* x, const LongType* xShapeInfo, X* z,
                              const LongType* zShapeInfo, const LongType* dims, X* extraParams);
};

template <typename X, typename Z>
class  IndexReductionLoops {
 public:
  static void wrapIndexReduce(int opNum, const void* x, const LongType* xShapeInfo, void* z,
                              const LongType* zShapeInfo, const LongType* tadShapeInfo,
                              const LongType* tadOffsets, void* extraParams);

  template <typename OpType>
  static void loopIndexReduce(X* x, const LongType* xShapeInfo, Z* z, const LongType* zShapeInfo,
                              const LongType* tadShapeInfo, const LongType* tadOffsets, void* extraParams);
};

template <typename X, typename Z, typename E>
class SD_LIB_HIDDEN TransformLoops {
 public:
  template <typename OpType>
  static SD_INLINE void loopTransform(const X* x, const LongType* xShapeInfo, Z* z, const LongType* zShapeInfo,
                                      E* extraParams, LongType threadId, LongType numThreads);
};

template <typename X, typename Z>
class  Reduction3Loops {
 public:
  template <typename OpType>
  static SD_INLINE void loopReduce3(const X* x, const LongType* xShapeInfo, const X* y,
                                    const LongType* yShapeInfo, Z* z, const LongType* zShapeInfo,
                                    LongType* dims,
                                    int dimsLen, Z* extraParams, int64_t start, int64_t stop);

  template <typename OpType>
  static SD_INLINE void loopReduce3All(const X* x, const LongType* xShapeInfo, const X* y,
                                       const LongType* yShapeInfo, Z* z, const LongType* zShapeInfo,
                                       const LongType* xTadShapeInfo, const LongType* xTadOffsets,
                                       const LongType* yTadShapeInfo, const LongType* yTadOffsets,
                                       Z* extraParams, int64_t start, int64_t stop);

  static void wrapper(int opNum, const X* x, const LongType* xShapeInfo, const X* y, const LongType* yShapeInfo,
                      Z* z, const LongType* zShapeInfo, LongType* dims, int dimsLen, Z* extraParams, int64_t start,
                      int64_t stop);

  static void wrapperAll(int opNum, const X* x, const LongType* xShapeInfo, const X* y,
                         const LongType* yShapeInfo, Z* z, const LongType* zShapeInfo,
                         const LongType* xTadShapeInfo, const LongType* xTadOffsets,
                         const LongType* yTadShapeInfo, const LongType* yTadOffsets, Z* extraParams,
                         int64_t start, int64_t stop);

  template <typename OpType>
  static void innerloopReduce3(const X* x, const LongType* xShapeInfo, const X* y, const LongType* yShapeInfo,
                               Z* z, const LongType* zShapeInfo, LongType* dims, int dimsLen, Z* extraParams,
                               int64_t start, int64_t stop);

  template <typename OpType>
  static void innerloopReduce3All(const X* x, const LongType* xShapeInfo, const X* y,
                                  const LongType* yShapeInfo, Z* z, const LongType* zShapeInfo,
                                  const LongType* xTadShapeInfo, const LongType* xTadOffsets,
                                  const LongType* yTadShapeInfo, const LongType* yTadOffsets, Z* extraParams,
                                  int64_t start, int64_t stop);
};

//////////////////////////////////////////////////////////////////////////
// Reduction accumulation. Reduce-same ops declare update() over X, so folding a
// HALF/BF16 reduction through it rounds the running value to storage precision
// on every element (a bf16 sum stops growing once its ulp exceeds the addend).
// Those ops expose an InterType (float) accumulation API, which the scalar CPU
// kernels and the CUDA kernels use; every other reduce family already declares
// update() over InterType, so it keeps its own API.
template <typename OpType, typename = void>
struct ReduceAccumulatesInter : std::false_type {};

template <typename OpType>
struct ReduceAccumulatesInter<OpType, std::void_t<decltype(&OpType::startingValueInter),
                                                 decltype(&OpType::opInter),
                                                 decltype(&OpType::updateInter),
                                                 decltype(&OpType::postProcessInter)>>
    : std::true_type {};

// Overloading any of the Inter functions would silently drop the trait back to X accumulation.
static_assert(ReduceAccumulatesInter<simdOps::Sum<float16>>::value,
              "reduce-same ops must expose the InterType accumulation API");

// A positional op (Max, Min, AMax, AMin, NormMax; ADR-0182) folds every element together with its LOGICAL C-order index inside the
// reduced slice (simdOps::hasOpInterAt, ops/op_macros_reduce.h). It defines startingValueInter / opInterAt / updateInter /
// postProcessInter and deliberately no opInter, so it is not a ReduceAccumulatesInter and the position-blind reduceStep below does
// not compile for it: every loop must call reduceStepAt. Both facts are pinned here, where the op classes are complete.
static_assert(simdOps::hasOpInterAt<simdOps::Max<float16>>::value && simdOps::hasOpInterAt<simdOps::Min<float16>>::value &&
                  simdOps::hasOpInterAt<simdOps::AMax<float16>>::value && simdOps::hasOpInterAt<simdOps::AMin<float16>>::value &&
                  simdOps::hasOpInterAt<simdOps::NormMax<float16, float>>::value && !simdOps::hasOpInterAt<simdOps::Sum<float16>>::value,
              "Max, Min, AMax, AMin and NormMax are the positional reduce ops; Sum is not");
static_assert(!ReduceAccumulatesInter<simdOps::Max<float16>>::value,
              "a positional reduce op must not expose opInter");

template <typename OpType, typename X>
SD_INLINE typename OpType::InterType reduceStart(const X* x) {
  if constexpr (simdOps::hasOpInterAt<OpType>::value || ReduceAccumulatesInter<OpType>::value) {
    return OpType::startingValueInter(x);
  } else {
    return static_cast<typename OpType::InterType>(OpType::startingValue(x));
  }
}

template <typename OpType, typename X, typename E>
SD_INLINE typename OpType::InterType reduceStep(typename OpType::InterType accumulated, X value, E* extraParams) {
  if constexpr (ReduceAccumulatesInter<OpType>::value) {
    return OpType::updateInter(accumulated, OpType::opInter(value, extraParams), extraParams);
  } else {
    return OpType::update(accumulated, OpType::op(value, extraParams), extraParams);
  }
}

// Position-aware step. `position` is the element's LOGICAL C-order index inside the reduced slice (the mixed-radix value of the
// loop coordinates over the reduced axes, in the order the dims tail lists them), NEVER the buffer offset, so the winner does not
// depend on the loop nest or on the strides. A non-positional op ignores it and takes reduceStep unchanged.
template <typename OpType, typename X, typename E>
SD_INLINE typename OpType::InterType reduceStepAt(typename OpType::InterType accumulated, X value, LongType position,
                                                  E* extraParams) {
  if constexpr (simdOps::hasOpInterAt<OpType>::value) {
    return OpType::updateInter(accumulated, OpType::opInterAt(value, position, extraParams), extraParams);
  } else {
    return reduceStep<OpType>(accumulated, value, extraParams);
  }
}

template <typename OpType, typename E>
SD_INLINE auto reduceFinish(typename OpType::InterType accumulated, LongType length, E* extraParams) {
  if constexpr (simdOps::hasOpInterAt<OpType>::value || ReduceAccumulatesInter<OpType>::value) {
    return OpType::postProcessInter(accumulated, length, extraParams);
  } else {
    return OpType::postProcess(accumulated, length, extraParams);
  }
}

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z, typename E, typename OpType>
static void reduceExec21(const X* x, const LongType* xShapeInfo, Z* z, const LongType* zShapeInfo,
                         const LongType* dims, E* extraParams) {
  const LongType xAxis0 = shape::sizeAt(xShapeInfo, dims[0]);
  const LongType xStrd0 = shape::strideAt(xShapeInfo, dims[0]);
  const LongType zStrd0 = shape::strideAt(zShapeInfo, static_cast<LongType>(0));

  const LongType xAxis1 = shape::sizeAt(xShapeInfo, dims[1]);
  const LongType xStrd1 = shape::strideAt(xShapeInfo, dims[1]);

  // Reduction wrappers already normalize extra params to the correct type E.
  auto compatibleExtraParams = extraParams;

  auto func = PRAGMA_THREADS_FOR {
    for (auto i0 = start; i0 < stop; ++i0) {
      auto x0 = x + i0 * xStrd0;
      auto z0 = z + i0 * zStrd0;

      auto s = reduceStart<OpType>(x0);

      if (xStrd1 == 1)
        for (LongType i1 = 0; i1 < xAxis1; ++i1) {
          s = reduceStepAt<OpType>(s, x0[i1], i1, compatibleExtraParams);
        }
      else
        for (LongType i1 = 0; i1 < xAxis1; ++i1) {
          s = reduceStepAt<OpType>(s, x0[i1 * xStrd1], i1, compatibleExtraParams);
        }

      *z0 = reduceFinish<OpType>(s, static_cast<LongType>(xAxis1), compatibleExtraParams);
    }
  };

  samediff::Threads::parallel_for(func, 0, xAxis0);
}
//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z, typename E, typename OpType>
static void reduceExec31(const X* x, const LongType* xShapeInfo, Z* z, const LongType* zShapeInfo,
                         const LongType* dims, E* extraParams) {
  const LongType xAxis0 = shape::sizeAt(xShapeInfo, dims[0]);
  const LongType xStrd0 = shape::strideAt(xShapeInfo, dims[0]);
  const LongType zStrd0 = shape::strideAt(zShapeInfo, static_cast<LongType>(0));

  const LongType xAxis1 = shape::sizeAt(xShapeInfo, dims[1]);
  const LongType xStrd1 = shape::strideAt(xShapeInfo, dims[1]);

  const LongType xAxis2 = shape::sizeAt(xShapeInfo, dims[2]);
  const LongType xStrd2 = shape::strideAt(xShapeInfo, dims[2]);

  const LongType tadLen = static_cast<LongType>(xAxis1 * xAxis2);
  const LongType lStrd1 = xAxis2;

  auto compatibleExtraParams = extraParams;

  auto func = PRAGMA_THREADS_FOR {
    for (auto i0 = start; i0 < stop; ++i0) {
      auto x0 = x + i0 * xStrd0;
      auto z0 = z + i0 * zStrd0;

      auto s = reduceStart<OpType>(x0);

      if (xStrd1 == 1)
        for (LongType i2 = 0; i2 < xAxis2; ++i2)
          for (LongType i1 = 0; i1 < xAxis1; ++i1) {
#if defined(PRINT_INDICES)
            shape::printShapeInfo(xShapeInfo);
            shape::printShapeInfo(zShapeInfo);
            printf("Index i0,i1,i2 is %lld,%lld,%lld reduceExec31\n", i0,i1,i2);
#endif
            s = reduceStepAt<OpType>(s, x0[i1 + i2 * xStrd2], i1 * lStrd1 + i2, compatibleExtraParams);
          }
      else if (xStrd2 == 1)
        for (LongType i1 = 0; i1 < xAxis1; ++i1)
          for (LongType i2 = 0; i2 < xAxis2; ++i2) {
#if defined(PRINT_INDICES)
            shape::printShapeInfo(xShapeInfo);
            shape::printShapeInfo(zShapeInfo);
            printf("Index i0,i1,i2 is %lld,%lld,%lld offset  is %lld reduceExec31\n", i0,i1,i2,i1 * xStrd1 + i2);
#endif
            s = reduceStepAt<OpType>(s, x0[i1 * xStrd1 + i2], i1 * lStrd1 + i2, compatibleExtraParams);
          }
      else
        for (LongType i1 = 0; i1 < xAxis1; ++i1)
          for (LongType i2 = 0; i2 < xAxis2; ++i2) {
#if defined(PRINT_INDICES)
            shape::printShapeInfo(xShapeInfo);
            shape::printShapeInfo(zShapeInfo);
            printf("Index i0,i1,i2 is %lld,%lld,%lld offset is %lld reduceExec31\n", i0,i1,i2,i1 * xStrd1 + i2 * xStrd2);
#endif

            s = reduceStepAt<OpType>(s, x0[i1 * xStrd1 + i2 * xStrd2], i1 * lStrd1 + i2, compatibleExtraParams);
          }

      *z0 = reduceFinish<OpType>(s, tadLen, compatibleExtraParams);
    }
  };

  samediff::Threads::parallel_for(func, 0, xAxis0);
}


//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z, typename E, typename OpType>
SD_LIB_HIDDEN void reduceExec32(const X* x, const LongType* xShapeInfo, Z* z, const LongType* zShapeInfo,
                                const LongType* dims, E* extraParams) {

  const LongType xAxis0 = shape::sizeAt(xShapeInfo, shape::order(zShapeInfo) == 'c' ? dims[0] : dims[1]);
  const LongType xStrd0 = shape::strideAt(xShapeInfo, shape::order(zShapeInfo) == 'c' ? dims[0] : dims[1]);
  const LongType zStrd0 = shape::strideAt(zShapeInfo, shape::order(zShapeInfo) == 'c' ? static_cast<LongType>(0) : static_cast<LongType>(1));

  const LongType xAxis1 = shape::sizeAt(xShapeInfo, shape::order(zShapeInfo) == 'c' ? dims[1] : dims[0]);
  const LongType xStrd1 = shape::strideAt(xShapeInfo, shape::order(zShapeInfo) == 'c' ? dims[1] : dims[0]);
  const LongType zStrd1 = shape::strideAt(zShapeInfo, shape::order(zShapeInfo) == 'c' ? static_cast<LongType>(1) : static_cast<LongType>(0));

  const LongType xAxis2 = shape::sizeAt(xShapeInfo, dims[2]);
  const LongType xStrd2 = shape::strideAt(xShapeInfo, dims[2]);


  auto compatibleExtraParams = extraParams;

  auto func = PRAGMA_THREADS_FOR_2D {
    for (auto i0 = start_x; i0 < stop_x; ++i0) {
      for (auto i1 = start_y; i1 < stop_y; ++i1) {
        auto x1 = x + i0 * xStrd0 + i1 * xStrd1;
        auto z1 = z + i0 * zStrd0 + i1 * zStrd1;

        auto s = reduceStart<OpType>(x1);

        if (xStrd2 == 1)
          for (LongType i2 = 0; i2 < xAxis2; ++i2) {
#if defined(PRINT_INDICES)
            shape::printShapeInfo(xShapeInfo);
            shape::printShapeInfo(zShapeInfo);
            printf("Index i0,i1,i2 is %lld,%lld,%lld reduceExec32\n", i0,i1,i2);
#endif
            s = reduceStepAt<OpType>(s, x1[i2], i2, compatibleExtraParams);
          }
        else
          for (LongType i2 = 0; i2 < xAxis2; ++i2) {
#if defined(PRINT_INDICES)
            shape::printShapeInfo(xShapeInfo);
            shape::printShapeInfo(zShapeInfo);
            printf("Index i0,i1,i2 is %lld,%lld,%lld reduceExec32\n", i0,i1,i2);
#endif
            s = reduceStepAt<OpType>(s, x1[i2 * xStrd2], i2, compatibleExtraParams);
          }
        *z1 = reduceFinish<OpType>(s, static_cast<LongType>(xAxis2), compatibleExtraParams);
      }
    }
  };

  samediff::Threads::parallel_for(func, 0, xAxis0, 1, 0, xAxis1, 1);
}

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z, typename E, typename OpType>
SD_LIB_HIDDEN void reduceExec41(const X* x,
                                const LongType* xShapeInfo,
                                Z* z, const
                                LongType* zShapeInfo,
                                const LongType* dims,
                                E* extraParams) {
  LongType xRank = shape::rank(xShapeInfo);
  LongType zRank = shape::rank(zShapeInfo);

  const LongType xAxis0 = shape::sizeAt(xShapeInfo, dims[0]);
  const LongType xStrd0 = shape::strideAt(xShapeInfo, dims[0]);
  const LongType zStrd0 = shape::strideAt(zShapeInfo, static_cast<LongType>(0));

  const LongType xAxis1 = shape::sizeAt(xShapeInfo, dims[1]);
  const LongType xStrd1 = shape::strideAt(xShapeInfo, dims[1]);

  const LongType xAxis2 = shape::sizeAt(xShapeInfo, dims[2]);
  const LongType xStrd2 = shape::strideAt(xShapeInfo, dims[2]);

  const LongType xAxis3 = shape::sizeAt(xShapeInfo, dims[3]);
  const LongType xStrd3 = shape::strideAt(xShapeInfo, dims[3]);

  const LongType tadLen = static_cast<LongType>(xAxis1 * xAxis2 * xAxis3);
  const LongType lStrd1 = xAxis2 * xAxis3;
  const LongType lStrd2 = xAxis3;

  auto compatibleExtraParams = extraParams;

  auto func = PRAGMA_THREADS_FOR {
    for (auto i0 = start; i0 < stop; ++i0) {
      auto x0 = x + i0 * xStrd0;
      auto z0 = z + i0 * zStrd0;

      auto s = reduceStart<OpType>(x0);

      if (xStrd1 == 1)
        for (LongType i3 = 0; i3 < xAxis3; ++i3)
          for (LongType i2 = 0; i2 < xAxis2; ++i2)
            for (LongType i1 = 0; i1 < xAxis1; ++i1) {
#if defined(PRINT_INDICES)
              shape::printShapeInfo(xShapeInfo);
              shape::printShapeInfo(zShapeInfo);
              printf("Index i0,i1,i2,i3 is %lld,%lld,%lld,%lld offset is %lld reduceExec41\n", i0,i1,i2,i3,i1 + i2 * xStrd2 + i3 * xStrd3);
#endif
              s = reduceStepAt<OpType>(s, x0[i1 + i2 * xStrd2 + i3 * xStrd3], i1 * lStrd1 + i2 * lStrd2 + i3, compatibleExtraParams);
            }
      else if (xStrd2 == 1)
        for (LongType i1 = 0; i1 < xAxis1; ++i1)
          for (LongType i3 = 0; i3 < xAxis3; ++i3)
            for (LongType i2 = 0; i2 < xAxis2; ++i2) {
#if defined(PRINT_INDICES)
              shape::printShapeInfo(xShapeInfo);
              shape::printShapeInfo(zShapeInfo);
              printf("Index i0,i1,i2,i3 is %lld,%lld,%lld,%lld offset is %lld reduceExec41\n", i0,i1,i2,i3,i1 * xStrd1 + i2 + i3 * xStrd3);
#endif
              s = reduceStepAt<OpType>(s, x0[i1 * xStrd1 + i2 + i3 * xStrd3], i1 * lStrd1 + i2 * lStrd2 + i3, compatibleExtraParams);
            }

      else if (xStrd3 == 1)
        for (LongType i1 = 0; i1 < xAxis1; ++i1)
          for (LongType i2 = 0; i2 < xAxis2; ++i2)
            for (LongType i3 = 0; i3 < xAxis3; ++i3) {
#if defined(PRINT_INDICES)
              shape::printShapeInfo(xShapeInfo);
              shape::printShapeInfo(zShapeInfo);
              printf("Index i0,i1,i2,i3 is %lld,%lld,%lld,%lld offset is %lld reduceExec41\n", i0,i1,i2,i3,i1 * xStrd1 + i2 * xStrd2 + i3);
#endif
              s = reduceStepAt<OpType>(s, x0[i1 * xStrd1 + i2 * xStrd2 + i3], i1 * lStrd1 + i2 * lStrd2 + i3, compatibleExtraParams);
            }
      else
        for (LongType i1 = 0; i1 < xAxis1; ++i1)
          for (LongType i2 = 0; i2 < xAxis2; ++i2)
            for (LongType i3 = 0; i3 < xAxis3; ++i3) {
#if defined(PRINT_INDICES)
              shape::printShapeInfo(xShapeInfo);
              shape::printShapeInfo(zShapeInfo);
              printf("Index i0,i1,i2,i3 is %lld,%lld,%lld,%lld offset is %lld reduceExec41\n", i0,i1,i2,i3,i1 * xStrd1 + i2 * xStrd2 + i3 * xStrd3);
#endif
              s = reduceStepAt<OpType>(s, x0[i1 * xStrd1 + i2 * xStrd2 + i3 * xStrd3], i1 * lStrd1 + i2 * lStrd2 + i3, compatibleExtraParams);
            }
      *z0 = reduceFinish<OpType>(s, tadLen, compatibleExtraParams);
    }
  };

  samediff::Threads::parallel_for(func, 0, xAxis0);
}

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z, typename E, typename OpType>
SD_LIB_HIDDEN void reduceExec42(const X* x, const LongType* xShapeInfo, Z* z, const LongType* zShapeInfo,
                                const LongType* dims, E* extraParams) {
  const LongType xAxis0 = shape::sizeAt(xShapeInfo, shape::order(zShapeInfo) == 'c' ? dims[0] : dims[1]);
  const LongType xStrd0 = shape::strideAt(xShapeInfo, shape::order(zShapeInfo) == 'c' ? dims[0] : dims[1]);
  const LongType zStrd0 = shape::strideAt(zShapeInfo, shape::order(zShapeInfo) == 'c' ? static_cast<LongType>(0) : static_cast<LongType>(1));

  const LongType xAxis1 = shape::sizeAt(xShapeInfo, shape::order(zShapeInfo) == 'c' ? dims[1] : dims[0]);
  const LongType xStrd1 = shape::strideAt(xShapeInfo, shape::order(zShapeInfo) == 'c' ? dims[1] : dims[0]);
  const LongType zStrd1 = shape::strideAt(zShapeInfo, shape::order(zShapeInfo) == 'c' ? static_cast<LongType>(1) : static_cast<LongType>(0));

  const LongType xAxis2 = shape::sizeAt(xShapeInfo, dims[2]);
  const LongType xStrd2 = shape::strideAt(xShapeInfo, dims[2]);

  const LongType xAxis3 = shape::sizeAt(xShapeInfo, dims[3]);
  const LongType xStrd3 = shape::strideAt(xShapeInfo, dims[3]);

  const LongType tadLen = static_cast<LongType>(xAxis2 * xAxis3);
  const LongType lStrd2 = xAxis3;

  LongType xRank = shape::rank(xShapeInfo);

  auto compatibleExtraParams = extraParams;

  auto func = PRAGMA_THREADS_FOR_2D {
    for (auto i0 = start_x; i0 < stop_x; ++i0) {
      for (auto i1 = start_y; i1 < stop_y; ++i1) {
        auto x1 = x + i0 * xStrd0 + i1 * xStrd1;
        auto z1 = z + i0 * zStrd0 + i1 * zStrd1;

        auto s = reduceStart<OpType>(x1);

        if (xStrd2 == 1)
          for (LongType i3 = 0; i3 < xAxis3; ++i3)
            for (LongType i2 = 0; i2 < xAxis2; ++i2) {
#if defined(PRINT_INDICES)
              shape::printShapeInfo(xShapeInfo);
              shape::printShapeInfo(zShapeInfo);
              printf("Index i0,i1,i2,i3 is %lld,%lld,%lld,%lld reduceExec42\n", i0,i1,i2,i3);
#endif
              s = reduceStepAt<OpType>(s, x1[i2 + i3 * xStrd3], i2 * lStrd2 + i3, compatibleExtraParams);
            }
        else if (xStrd3 == 1)
          for (LongType i2 = 0; i2 < xAxis2; ++i2)
            for (LongType i3 = 0; i3 < xAxis3; ++i3) {
#if defined(PRINT_INDICES)
              shape::printShapeInfo(xShapeInfo);
              shape::printShapeInfo(zShapeInfo);
              printf("Index i0,i1,i2,i3 is %lld,%lld,%lld,%lld offset %lld reduceExec42\n", i0,i1,i2,i3,i2 * xStrd2 + i3);
#endif
              s = reduceStepAt<OpType>(s, x1[i2 * xStrd2 + i3], i2 * lStrd2 + i3, compatibleExtraParams);
            }
        else
          for (LongType i2 = 0; i2 < xAxis2; ++i2)
            for (LongType i3 = 0; i3 < xAxis3; ++i3) {
#if defined(PRINT_INDICES)
              shape::printShapeInfo(xShapeInfo);
              shape::printShapeInfo(zShapeInfo);
              printf("Index i0,i1,i2,i3 is %lld,%lld,%lld,%lld offset %lld reduceExec42\n", i0,i1,i2,i3,i2 * xStrd2 + i3 * xStrd3);
#endif
              s = reduceStepAt<OpType>(s, x1[i2 * xStrd2 + i3 * xStrd3], i2 * lStrd2 + i3, compatibleExtraParams);
            }

        *z1 = reduceFinish<OpType>(s, tadLen, compatibleExtraParams);
      }
    }
  };

  samediff::Threads::parallel_for(func, 0, xAxis0, 1, 0, xAxis1, 1);
}


//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z, typename E, typename OpType>
SD_LIB_HIDDEN void reduceExec43(const X* x, const LongType* xShapeInfo, Z* z, const LongType* zShapeInfo,
                                const LongType* dims, E* extraParams) {
  const LongType xAxis0 = shape::sizeAt(xShapeInfo, shape::order(zShapeInfo) == 'c' ? dims[0] : dims[2]);
  const LongType xStrd0 = shape::strideAt(xShapeInfo, shape::order(zShapeInfo) == 'c' ? dims[0] : dims[2]);
  const LongType zStrd0 = shape::strideAt(zShapeInfo, shape::order(zShapeInfo) == 'c' ? static_cast<LongType>(0) : static_cast<LongType>(2));

  const LongType xAxis1 = shape::sizeAt(xShapeInfo, dims[1]);
  const LongType xStrd1 = shape::strideAt(xShapeInfo, dims[1]);
  const LongType zStrd1 = shape::strideAt(zShapeInfo, static_cast<LongType>(1));

  const LongType xAxis2 = shape::sizeAt(xShapeInfo, shape::order(zShapeInfo) == 'c' ? dims[2] : dims[0]);
  const LongType xStrd2 = shape::strideAt(xShapeInfo, shape::order(zShapeInfo) == 'c' ? dims[2] : dims[0]);
  const LongType zStrd2 = shape::strideAt(zShapeInfo, shape::order(zShapeInfo) == 'c' ? static_cast<LongType>(2) : static_cast<LongType>(0));

  const LongType xAxis3 = shape::sizeAt(xShapeInfo, dims[3]);
  const LongType xStrd3 = shape::strideAt(xShapeInfo, dims[3]);
  LongType xRank = shape::rank(xShapeInfo);

  auto compatibleExtraParams = extraParams;

  auto func = PRAGMA_THREADS_FOR_3D {
    for (auto i0 = start_x; i0 < stop_x; ++i0) {
      for (auto i1 = start_y; i1 < stop_y; ++i1) {
        for (auto i2 = start_z; i2 < stop_z; ++i2) {
          auto x2 = x + i0 * xStrd0 + i1 * xStrd1 + i2 * xStrd2;
          auto z2 = z + i0 * zStrd0 + i1 * zStrd1 + i2 * zStrd2;

          auto s = reduceStart<OpType>(x2);

          if (xStrd3 == 1)
            for (LongType i3 = 0; i3 < xAxis3; ++i3) {
#if defined(PRINT_INDICES)
              shape::printShapeInfo(xShapeInfo);
              shape::printShapeInfo(zShapeInfo);
              printf("Index i0,i1,i2,i3 is %lld,%lld,%lld,%lld reduceExec43\n", i0,i1,i2,i3);
#endif
              s = reduceStepAt<OpType>(s, x2[i3], i3, compatibleExtraParams);
            }
          else
            for (LongType i3 = 0; i3 < xAxis3; ++i3) {
#if defined(PRINT_INDICES)
              shape::printShapeInfo(xShapeInfo);
              shape::printShapeInfo(zShapeInfo);
              printf("Index i0,i1,i2,i3 is %lld,%lld,%lld,%lld reduceExec43\n", i0,i1,i2,i3);
#endif
              s = reduceStepAt<OpType>(s, x2[i3 * xStrd3], i3, compatibleExtraParams);
            }

          *z2 = reduceFinish<OpType>(s, static_cast<LongType>(xAxis3), compatibleExtraParams);
        }
      }
    }
  };

  samediff::Threads::parallel_for(func, 0, xAxis0, 1, 0, xAxis1, 1, 0, xAxis2, 1);
}

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z, typename E, typename OpType>
SD_LIB_HIDDEN void reduceExec51(const X* x, const LongType* xShapeInfo, Z* z, const LongType* zShapeInfo,
                                const LongType* dims, E* extraParams) {
  const LongType xAxis0 = shape::sizeAt(xShapeInfo, dims[0]);
  const LongType xStrd0 = shape::strideAt(xShapeInfo, dims[0]);
  const LongType zStrd0 = shape::strideAt(zShapeInfo, static_cast<LongType>(0));

  const LongType xAxis1 = shape::sizeAt(xShapeInfo, dims[1]);
  const LongType xStrd1 = shape::strideAt(xShapeInfo, dims[1]);

  const LongType xAxis2 = shape::sizeAt(xShapeInfo, dims[2]);
  const LongType xStrd2 = shape::strideAt(xShapeInfo, dims[2]);

  const LongType xAxis3 = shape::sizeAt(xShapeInfo, dims[3]);
  const LongType xStrd3 = shape::strideAt(xShapeInfo, dims[3]);

  const LongType xAxis4 = shape::sizeAt(xShapeInfo, dims[4]);
  const LongType xStrd4 = shape::strideAt(xShapeInfo, dims[4]);

  const LongType tadLen = static_cast<LongType>(xAxis1 * xAxis2 * xAxis3 * xAxis4);
  const LongType lStrd1 = xAxis2 * xAxis3 * xAxis4;
  const LongType lStrd2 = xAxis3 * xAxis4;
  const LongType lStrd3 = xAxis4;

  LongType xRank = shape::rank(xShapeInfo);

  auto compatibleExtraParams = extraParams;

  auto func = PRAGMA_THREADS_FOR {
    for (auto i0 = start; i0 < stop; ++i0) {
      auto x0 = x + i0 * xStrd0;
      auto z0 = z + i0 * zStrd0;

      auto s = reduceStart<OpType>(x0);

      if (xStrd1 == 1)
        for (LongType i4 = 0; i4 < xAxis4; ++i4)
          for (LongType i3 = 0; i3 < xAxis3; ++i3)
            for (LongType i2 = 0; i2 < xAxis2; ++i2)
              for (LongType i1 = 0; i1 < xAxis1; ++i1) {
#if defined(PRINT_INDICES)
                shape::printShapeInfo(xShapeInfo);
                shape::printShapeInfo(zShapeInfo);
                printf("Index i0,i1,i2,i3,i4 is %lld,%lld,%lld,%lld,%lld reduceExec51\n", i0,i1,i2,i3,i4);
#endif
                s = reduceStepAt<OpType>(s, x0[i1 + i2 * xStrd2 + i3 * xStrd3 + i4 * xStrd4], i1 * lStrd1 + i2 * lStrd2 + i3 * lStrd3 + i4, compatibleExtraParams);
              }
      else if (xStrd2 == 1)
        for (LongType i4 = 0; i4 < xAxis4; ++i4)
          for (LongType i3 = 0; i3 < xAxis3; ++i3)
            for (LongType i1 = 0; i1 < xAxis1; ++i1)
              for (LongType i2 = 0; i2 < xAxis2; ++i2) {
#if defined(PRINT_INDICES)
                shape::printShapeInfo(xShapeInfo);
                shape::printShapeInfo(zShapeInfo);
                printf("Index i0,i1,i2,i3,i4 is %lld,%lld,%lld,%lld,%lld  offset %lldreduceExec51\n", i0,i1,i2,i3,i4,i1 * xStrd1 + i2 + i3 * xStrd3 + i4 * xStrd4);
#endif
                s = reduceStepAt<OpType>(s, x0[i1 * xStrd1 + i2 + i3 * xStrd3 + i4 * xStrd4], i1 * lStrd1 + i2 * lStrd2 + i3 * lStrd3 + i4, compatibleExtraParams);
              }
      else if (xStrd3 == 1)
        for (LongType i1 = 0; i1 < xAxis1; ++i1)
          for (LongType i2 = 0; i2 < xAxis2; ++i2)
            for (LongType i4 = 0; i4 < xAxis4; ++i4)
              for (LongType i3 = 0; i3 < xAxis3; ++i3) {
#if defined(PRINT_INDICES)
                printf("Index i0,i1,i2,i3,i4 is %lld,%lld,%lld,%lld,%lld  offset %lld reduceExec51\n", i0,i1,i2,i3,i4,i1 * xStrd1 + i2 * xStrd2 + i3 + i4 * xStrd4);
#endif
                s = reduceStepAt<OpType>(s, x0[i1 * xStrd1 + i2 * xStrd2 + i3 + i4 * xStrd4], i1 * lStrd1 + i2 * lStrd2 + i3 * lStrd3 + i4, compatibleExtraParams);
              }
      else if (xStrd4 == 1)
        for (LongType i1 = 0; i1 < xAxis1; ++i1)
          for (LongType i2 = 0; i2 < xAxis2; ++i2)
            for (LongType i3 = 0; i3 < xAxis3; ++i3)
              for (LongType i4 = 0; i4 < xAxis4; ++i4) {
#if defined(PRINT_INDICES)
                printf("Index i0,i1,i2,i3,i4 is %lld,%lld,%lld,%lld,%lld  offset %lld reduceExec51\n", i0,i1,i2,i3,i4,i1 * xStrd1 + i2 * xStrd2 + i3 * xStrd3 + i4);
#endif
                s = reduceStepAt<OpType>(s, x0[i1 * xStrd1 + i2 * xStrd2 + i3 * xStrd3 + i4], i1 * lStrd1 + i2 * lStrd2 + i3 * lStrd3 + i4, compatibleExtraParams);
              }
      else
        for (LongType i1 = 0; i1 < xAxis1; ++i1)
          for (LongType i2 = 0; i2 < xAxis2; ++i2)
            for (LongType i3 = 0; i3 < xAxis3; ++i3)
              for (LongType i4 = 0; i4 < xAxis4; ++i4) {
#if defined(PRINT_INDICES)
                printf("Index i0,i1,i2,i3,i4 is %lld,%lld,%lld,%lld,%lld  offset %lld reduceExec51\n", i0,i1,i2,i3,i4,i1 * xStrd1 + i2 * xStrd2 + i3 * xStrd3 + i4 * xStrd4);
#endif
                s = reduceStepAt<OpType>(s, x0[i1 * xStrd1 + i2 * xStrd2 + i3 * xStrd3 + i4 * xStrd4], i1 * lStrd1 + i2 * lStrd2 + i3 * lStrd3 + i4, compatibleExtraParams);
              }
      *z0 = reduceFinish<OpType>(s, tadLen, compatibleExtraParams);
    }
  };

  samediff::Threads::parallel_for(func, 0, xAxis0);
}

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z, typename E, typename OpType>
SD_LIB_HIDDEN void reduceExec52(const X* x, const LongType* xShapeInfo, Z* z, const LongType* zShapeInfo,
                                const LongType* dims, E* extraParams) {
  const LongType xAxis0 = shape::sizeAt(xShapeInfo, shape::order(zShapeInfo) == 'c' ? dims[0] : dims[1]);
  const LongType xStrd0 = shape::strideAt(xShapeInfo, shape::order(zShapeInfo) == 'c' ? dims[0] : dims[1]);
  const LongType zStrd0 = shape::strideAt(zShapeInfo, shape::order(zShapeInfo) == 'c' ? static_cast<LongType>(0) : static_cast<LongType>(1));

  const LongType xAxis1 = shape::sizeAt(xShapeInfo, shape::order(zShapeInfo) == 'c' ? dims[1] : dims[0]);
  const LongType xStrd1 = shape::strideAt(xShapeInfo, shape::order(zShapeInfo) == 'c' ? dims[1] : dims[0]);
  const LongType zStrd1 = shape::strideAt(zShapeInfo, shape::order(zShapeInfo) == 'c' ? static_cast<LongType>(1) : static_cast<LongType>(0));

  const LongType xAxis2 = shape::sizeAt(xShapeInfo, dims[2]);
  const LongType xStrd2 = shape::strideAt(xShapeInfo, dims[2]);

  const LongType xAxis3 = shape::sizeAt(xShapeInfo, dims[3]);
  const LongType xStrd3 = shape::strideAt(xShapeInfo, dims[3]);

  const LongType xAxis4 = shape::sizeAt(xShapeInfo, dims[4]);
  const LongType xStrd4 = shape::strideAt(xShapeInfo, dims[4]);

  const LongType tadLen = static_cast<LongType>(xAxis2 * xAxis3 * xAxis4);
  const LongType lStrd2 = xAxis3 * xAxis4;
  const LongType lStrd3 = xAxis4;

  LongType xRank = shape::rank(xShapeInfo);

  auto compatibleExtraParams = extraParams;

  auto func = PRAGMA_THREADS_FOR_2D {
    for (auto i0 = start_x; i0 < stop_x; ++i0) {
      for (auto i1 = start_y; i1 < stop_y; ++i1) {
        auto x1 = x + i0 * xStrd0 + i1 * xStrd1;
        auto z1 = z + i0 * zStrd0 + i1 * zStrd1;

        auto s = reduceStart<OpType>(x1);

        if (xStrd2 == 1)
          for (LongType i4 = 0; i4 < xAxis4; ++i4)
            for (LongType i3 = 0; i3 < xAxis3; ++i3)
              for (LongType i2 = 0; i2 < xAxis2; ++i2) {
#if defined(PRINT_INDICES)
                shape::printShapeInfo(xShapeInfo);
                shape::printShapeInfo(zShapeInfo);
                printf("Index i0,i1,i2,i3,i4 is %lld,%lld,%lld,%lld,%lld offset %lld reduceExec52\n", i0,i1,i2,i3,i4,i2 + i3 * xStrd3 + i4 * xStrd4);
#endif
                s = reduceStepAt<OpType>(s, x1[i2 + i3 * xStrd3 + i4 * xStrd4], i2 * lStrd2 + i3 * lStrd3 + i4, compatibleExtraParams);
              }
        else if (xStrd3 == 1)
          for (LongType i2 = 0; i2 < xAxis2; ++i2)
            for (LongType i4 = 0; i4 < xAxis4; ++i4)
              for (LongType i3 = 0; i3 < xAxis3; ++i3) {
#if defined(PRINT_INDICES)
                shape::printShapeInfo(xShapeInfo);
                shape::printShapeInfo(zShapeInfo);
                printf("Index i0,i1,i2,i3,i4 is %lld,%lld,%lld,%lld,%lld offset %lld reduceExec52\n", i0,i1,i2,i3,i4,i2 + i3 * xStrd3 + i4 * xStrd4);
#endif
                s = reduceStepAt<OpType>(s, x1[i2 * xStrd2 + i3 + i4 * xStrd4], i2 * lStrd2 + i3 * lStrd3 + i4, compatibleExtraParams);
              }
        else if (xStrd4 == 1)
          for (LongType i2 = 0; i2 < xAxis2; ++i2)
            for (LongType i3 = 0; i3 < xAxis3; ++i3)
              for (LongType i4 = 0; i4 < xAxis4; ++i4) {
#if defined(PRINT_INDICES)
                shape::printShapeInfo(xShapeInfo);
                shape::printShapeInfo(zShapeInfo);
                printf("Index i0,i1,i2,i3,i4 is %lld,%lld,%lld,%lld,%lld offset %lld reduceExec52\n", i0,i1,i2,i3,i4,i2 * xStrd2 + i3 + i4 * xStrd4);
#endif
                s = reduceStepAt<OpType>(s, x1[i2 * xStrd2 + i3 * xStrd3 + i4], i2 * lStrd2 + i3 * lStrd3 + i4, compatibleExtraParams);
              }
        else
          for (LongType i2 = 0; i2 < xAxis2; ++i2)
            for (LongType i3 = 0; i3 < xAxis3; ++i3)
              for (LongType i4 = 0; i4 < xAxis4; ++i4) {
#if defined(PRINT_INDICES)
                printf("Index i0,i1,i2,i3,i4 is %lld,%lld,%lld,%lld,%lld offset %lld reduceExec52\n", i0,i1,i2,i3,i4,i2 * xStrd2 + i3 * xStrd3 + i4 * xStrd4);
#endif
                s = reduceStepAt<OpType>(s, x1[i2 * xStrd2 + i3 * xStrd3 + i4 * xStrd4], i2 * lStrd2 + i3 * lStrd3 + i4, compatibleExtraParams);
              }

        *z1 = reduceFinish<OpType>(s, tadLen, compatibleExtraParams);
      }
    }
  };

  samediff::Threads::parallel_for(func, 0, xAxis0, 1, 0, xAxis1, 1);
}

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z, typename E, typename OpType>
SD_LIB_HIDDEN void reduceExec53(const X* x, const LongType* xShapeInfo, Z* z, const LongType* zShapeInfo,
                                const LongType* dims, E* extraParams) {
  const LongType xAxis0 = shape::sizeAt(xShapeInfo, shape::order(zShapeInfo) == 'c' ? dims[0] : dims[2]);
  const LongType xStrd0 = shape::strideAt(xShapeInfo, shape::order(zShapeInfo) == 'c' ? dims[0] : dims[2]);
  const LongType zStrd0 = shape::strideAt(zShapeInfo, shape::order(zShapeInfo) == 'c' ? static_cast<LongType>(0) : static_cast<LongType>(2));

  const LongType xAxis1 = shape::sizeAt(xShapeInfo, dims[1]);
  const LongType xStrd1 = shape::strideAt(xShapeInfo, dims[1]);
  const LongType zStrd1 = shape::strideAt(zShapeInfo, static_cast<LongType>(1));

  const LongType xAxis2 = shape::sizeAt(xShapeInfo, shape::order(zShapeInfo) == 'c' ? dims[2] : dims[0]);
  const LongType xStrd2 = shape::strideAt(xShapeInfo, shape::order(zShapeInfo) == 'c' ? dims[2] : dims[0]);
  const LongType zStrd2 = shape::strideAt(zShapeInfo, shape::order(zShapeInfo) == 'c' ? static_cast<LongType>(2) : static_cast<LongType>(0));

  const LongType xAxis3 = shape::sizeAt(xShapeInfo, dims[3]);
  const LongType xStrd3 = shape::strideAt(xShapeInfo, dims[3]);

  const LongType xAxis4 = shape::sizeAt(xShapeInfo, dims[4]);
  const LongType xStrd4 = shape::strideAt(xShapeInfo, dims[4]);

  const LongType tadLen = static_cast<LongType>(xAxis3 * xAxis4);
  const LongType lStrd3 = xAxis4;

  LongType xRank = shape::rank(xShapeInfo);

  auto compatibleExtraParams = extraParams;

  auto func = PRAGMA_THREADS_FOR_3D {
    for (auto i0 = start_x; i0 < stop_x; ++i0) {
      for (auto i1 = start_y; i1 < stop_y; ++i1) {
        for (auto i2 = start_z; i2 < stop_z; ++i2) {
          auto x2 = x + i0 * xStrd0 + i1 * xStrd1 + i2 * xStrd2;
          auto z2 = z + i0 * zStrd0 + i1 * zStrd1 + i2 * zStrd2;

          auto s = reduceStart<OpType>(x2);

          if (xStrd3 == 1)
            for (LongType i4 = 0; i4 < xAxis4; ++i4)
              for (LongType i3 = 0; i3 < xAxis3; ++i3) {
#if defined(PRINT_INDICES)
                shape::printShapeInfo(xShapeInfo);
                shape::printShapeInfo(zShapeInfo);
                printf("Index i0,i1,i2,i3,i4 is %lld,%lld,%lld,%lld,%lld offset %lld reduceExec53\n", i0,i1,i2,i3,i4,i3 + i4 * xStrd4);
#endif
                s = reduceStepAt<OpType>(s, x2[i3 + i4 * xStrd4], i3 * lStrd3 + i4, compatibleExtraParams);
              }
          else if (xStrd4 == 1)
            for (LongType i3 = 0; i3 < xAxis3; ++i3)
              for (LongType i4 = 0; i4 < xAxis4; ++i4) {
#if defined(PRINT_INDICES)
                shape::printShapeInfo(xShapeInfo);
                shape::printShapeInfo(zShapeInfo);
                printf("Index i0,i1,i2,i3,i4 is %lld,%lld,%lld,%lld,%lld offset %lld reduceExec53\n", i0,i1,i2,i3,i4,i3 * xStrd3 + i4);
#endif
                s = reduceStepAt<OpType>(s, x2[i3 * xStrd3 + i4], i3 * lStrd3 + i4, compatibleExtraParams);
              }
          else
            for (LongType i3 = 0; i3 < xAxis3; ++i3)
              for (LongType i4 = 0; i4 < xAxis4; ++i4) {
#if defined(PRINT_INDICES)
                printf("Index i0,i1,i2,i3,i4 is %lld,%lld,%lld,%lld,%lld offset %lld reduceExec53\n", i0,i1,i2,i3,i4,i3 * xStrd3 + i4 * xStrd4);
#endif
                s = reduceStepAt<OpType>(s, x2[i3 * xStrd3 + i4 * xStrd4], i3 * lStrd3 + i4, compatibleExtraParams);
              }
          *z2 = reduceFinish<OpType>(s, tadLen, compatibleExtraParams);
        }
      }
    }
  };

  samediff::Threads::parallel_for(func, 0, xAxis0, 1, 0, xAxis1, 1, 0, xAxis2, 1);
}


//////////////////////////////////////////////////////////////////////////
template <typename X, typename Z, typename E, typename OpType>
SD_LIB_HIDDEN void reduceExec54(const X* x, const LongType* xShapeInfo, Z* z, const LongType* zShapeInfo,
                                const LongType* dims, E* extraParams) {
  const LongType xAxis0 = shape::sizeAt(xShapeInfo, shape::order(zShapeInfo) == 'c' ? dims[0] : dims[3]);
  const LongType xStrd0 = shape::strideAt(xShapeInfo, shape::order(zShapeInfo) == 'c' ? dims[0] : dims[3]);
  const LongType zStrd0 = shape::strideAt(zShapeInfo, shape::order(zShapeInfo) == 'c' ? static_cast<LongType>(0) : static_cast<LongType>(3));

  const LongType xAxis1 = shape::sizeAt(xShapeInfo, shape::order(zShapeInfo) == 'c' ? dims[1] : dims[2]);
  const LongType xStrd1 = shape::strideAt(xShapeInfo, shape::order(zShapeInfo) == 'c' ? dims[1] : dims[2]);
  const LongType zStrd1 = shape::strideAt(zShapeInfo, shape::order(zShapeInfo) == 'c' ? static_cast<LongType>(1) : static_cast<LongType>(2));

  const LongType xAxis2 = shape::sizeAt(xShapeInfo, shape::order(zShapeInfo) == 'c' ? dims[2] : dims[1]);
  const LongType xStrd2 = shape::strideAt(xShapeInfo, shape::order(zShapeInfo) == 'c' ? dims[2] : dims[1]);
  const LongType zStrd2 = shape::strideAt(zShapeInfo, shape::order(zShapeInfo) == 'c' ? static_cast<LongType>(2) : static_cast<LongType>(1));

  const LongType xAxis3 = shape::sizeAt(xShapeInfo, shape::order(zShapeInfo) == 'c' ? dims[3] : dims[0]);
  const LongType xStrd3 = shape::strideAt(xShapeInfo, shape::order(zShapeInfo) == 'c' ? dims[3] : dims[0]);
  const LongType zStrd3 = shape::strideAt(zShapeInfo, shape::order(zShapeInfo) == 'c' ? static_cast<LongType>(3) : static_cast<LongType>(0));

  const LongType xAxis4 = shape::sizeAt(xShapeInfo, dims[4]);
  const LongType xStrd4 = shape::strideAt(xShapeInfo, dims[4]);

  LongType xRank = shape::rank(xShapeInfo);

  auto compatibleExtraParams = extraParams;

  auto func = PRAGMA_THREADS_FOR_3D {
    for (auto i0 = start_x; i0 < stop_x; ++i0) {
      for (auto i1 = start_y; i1 < stop_y; ++i1) {
        for (auto i2 = start_z; i2 < stop_z; ++i2) {
          for (auto i3 = 0; i3 < xAxis3; ++i3) {
            auto x3 = x + i0 * xStrd0 + i1 * xStrd1 + i2 * xStrd2 + i3 * xStrd3;
            auto z3 = z + i0 * zStrd0 + i1 * zStrd1 + i2 * zStrd2 + i3 * zStrd3;

            auto s = reduceStart<OpType>(x3);

            if (xStrd4 == 1)
              for (LongType i4 = 0; i4 < xAxis4; ++i4) {
#if defined(PRINT_INDICES)
                shape::printShapeInfo(xShapeInfo);
                shape::printShapeInfo(zShapeInfo);
#endif
                s = reduceStepAt<OpType>(s, x3[i4], i4, compatibleExtraParams);
              }
            else
              for (LongType i4 = 0; i4 < xAxis4; ++i4) {
#if defined(PRINT_INDICES)
                shape::printShapeInfo(xShapeInfo);
                shape::printShapeInfo(zShapeInfo);
#endif
                s = reduceStepAt<OpType>(s, x3[i4 * xStrd4], i4, compatibleExtraParams);
              }
            *z3 = reduceFinish<OpType>(s, static_cast<LongType>(xAxis4), compatibleExtraParams);
          }
        }
      }
    }
  };

  samediff::Threads::parallel_for(func, 0, xAxis0, 1, 0, xAxis1, 1, 0, xAxis2, 1);
}

////////////////////////////////////////////////////////////////////////
template <typename X, typename Z, typename E, typename OpType>
SD_LIB_HIDDEN void reduceDefault(memory::Workspace* workspace, const X* x, const LongType* xShapeInfo, Z* z,
                                 const LongType* zShapeInfo, const LongType* dims, E* extraParams) {
  const int zRank = shape::rank(zShapeInfo);
  const int tadRank = shape::rank(xShapeInfo) - zRank;

  // allocated from the workspace the RELEASEs below return them to
  LongType* outerXTadShapeInfo = ShapeBuilders::createSubArrShapeInfo(xShapeInfo, dims, zRank, workspace);
  LongType* innerXTadShapeInfo = ShapeBuilders::createSubArrShapeInfo(xShapeInfo, dims + zRank, tadRank, workspace);

  const bool sameOffsets1 = shape::haveSameShapeAndStrides(zShapeInfo, outerXTadShapeInfo);
  const bool sameOffsets2 = shape::haveSameShapeAndStrides(zShapeInfo, innerXTadShapeInfo);

  const LongType zLen = shape::length(zShapeInfo);
  const LongType tadLen = shape::length(innerXTadShapeInfo);

  LongType* zOffsets = nullptr;
  ALLOCATE(zOffsets, workspace, zLen, sd::LongType);
  shape::calcOffsets(zShapeInfo, zOffsets);

  LongType* outerXTadOffsets = zOffsets;
  if (!sameOffsets1) {
    ALLOCATE(outerXTadOffsets, workspace, zLen, sd::LongType);
    shape::calcOffsets(outerXTadShapeInfo, outerXTadOffsets);
  }

  LongType* innerXTadOffsets = zOffsets;
  if (!sameOffsets2) {
    ALLOCATE(innerXTadOffsets, workspace, tadLen, sd::LongType);
    shape::calcOffsets(innerXTadShapeInfo, innerXTadOffsets);
  }

  LongType xRank = shape::rank(xShapeInfo);

  auto compatibleExtraParams = extraParams;

  auto func = PRAGMA_THREADS_FOR {
    for (auto i = start; i < stop; ++i) {
      const auto tad = x + outerXTadOffsets[i];
      auto s = reduceStart<OpType>(tad);

      for (LongType j = 0; j < tadLen; j++) {
#if defined(PRINT_INDICES)
        shape::printShapeInfo(outerXTadShapeInfo);
        shape::printShapeInfo(innerXTadShapeInfo);
        printf("Index i,j is %lld,%lld  offset %lld reduceDefault\n", i,j,innerXTadOffsets[j]);
#endif
        s = reduceStepAt<OpType>(s, tad[innerXTadOffsets[j]], j, compatibleExtraParams);
      }
      z[zOffsets[i]] = reduceFinish<OpType>(s, tadLen, compatibleExtraParams);
    }
  };

  samediff::Threads::parallel_for(func, 0, shape::length(zShapeInfo));

  RELEASE(outerXTadShapeInfo, workspace);
  RELEASE(innerXTadShapeInfo, workspace);
  RELEASE(zOffsets, workspace);
  if (!sameOffsets1) RELEASE(outerXTadOffsets, workspace);
  if (!sameOffsets2) RELEASE(innerXTadOffsets, workspace);
}

//////////////////////////////////////////////////////////////////////////////
template <typename X, typename Z, typename E>
template <typename OpType>
SD_LIB_HIDDEN void ReductionLoops<X, Z, E>::loopReduce(memory::Workspace* workspace, const X* x,
                                                       const LongType* xShapeInfo, Z* z,
                                                       const LongType* zShapeInfo, const LongType* dims,
                                                       E* extraParams) {
  const LongType xRank = shape::rank(xShapeInfo);
  const LongType zRank = shape::rank(zShapeInfo);

  if (xRank == 2 && zRank == 1)
    reduceExec21<X, Z, E, OpType>(x, xShapeInfo, z, zShapeInfo, dims, extraParams);
  else if (xRank == 3 && zRank == 1)
    reduceExec31<X, Z, E, OpType>(x, xShapeInfo, z, zShapeInfo, dims, extraParams);
  else if (xRank == 3 && zRank == 2)
    reduceExec32<X, Z, E, OpType>(x, xShapeInfo, z, zShapeInfo, dims, extraParams);
  else if (xRank == 4 && zRank == 1)
    reduceExec41<X, Z, E, OpType>(x, xShapeInfo, z, zShapeInfo, dims, extraParams);
  else if (xRank == 4 && zRank == 2)
    reduceExec42<X, Z, E, OpType>(x, xShapeInfo, z, zShapeInfo, dims, extraParams);
  else if (xRank == 4 && zRank == 3)
    reduceExec43<X, Z, E, OpType>(x, xShapeInfo, z, zShapeInfo, dims, extraParams);
  else if (xRank == 5 && zRank == 1)
    reduceExec51<X, Z, E, OpType>(x, xShapeInfo, z, zShapeInfo, dims, extraParams);
  else if (xRank == 5 && zRank == 2)
    reduceExec52<X, Z, E, OpType>(x, xShapeInfo, z, zShapeInfo, dims, extraParams);
  else if (xRank == 5 && zRank == 3)
    reduceExec53<X, Z, E, OpType>(x, xShapeInfo, z, zShapeInfo, dims, extraParams);
  else if (xRank == 5 && zRank == 4)
    reduceExec54<X, Z, E, OpType>(x, xShapeInfo, z, zShapeInfo, dims, extraParams);
  else
    reduceDefault<X, Z, E, OpType>(workspace, x, xShapeInfo, z, zShapeInfo, dims, extraParams);
}


template <typename X, typename Z, typename E>
template <typename OpType>
SD_LIB_HIDDEN void TransformLoops<X, Z, E>::loopTransform(const X* x,
                                                          const LongType* xShapeInfo, Z* z,
                                                          const LongType* zShapeInfo,
                                                          E* extraParams,
                                                          LongType threadId, LongType numThreads) {
  // Basic validation
  if(xShapeInfo == nullptr) {
    THROW_EXCEPTION("TransformLoops::loopTransform: Input x shape info was null!");
  }
  if(zShapeInfo == nullptr) {
    THROW_EXCEPTION("TransformLoops::loopTransform: Input z shape info was null!");
  }
  if(x == nullptr) {
    THROW_EXCEPTION("TransformLoops::loopTransform: Input x buffer was null!");
  }
  if(z == nullptr) {
    THROW_EXCEPTION("TransformLoops::loopTransform: Output z buffer was null!");
  }
  if(xShapeInfo[0] > SD_MAX_RANK || xShapeInfo[0] < 0) {
    THROW_EXCEPTION("TransformLoops::loopTransform: x shape info appears to be corrupt (invalid rank).");
  }
  if(zShapeInfo[0] > SD_MAX_RANK || zShapeInfo[0] < 0) {
    THROW_EXCEPTION("TransformLoops::loopTransform: z shape info appears to be corrupt (invalid rank).");
  }

  // Get basic shape information
  const LongType zLen = shape::length(zShapeInfo);
  const LongType xLen = shape::length(xShapeInfo);
  const LongType xRank = shape::rank(xShapeInfo);
  const LongType zRank = shape::rank(zShapeInfo);

  // For element-wise transforms (like Assign), input and output lengths must match
  // This validation catches mismatched TAD shapes that could cause out-of-bounds access
  if (xLen != zLen) {
    std::string error = "TransformLoops::loopTransform: input length ";
    error += std::to_string(xLen);
    error += " != output length ";
    error += std::to_string(zLen);
    error += ". This indicates a shape mismatch between input and output arrays.";
    THROW_EXCEPTION(error.c_str());
  }

  // OPTIMIZATION: Fast path for Assign operation with contiguous same-type arrays
  // Use memcpy when both arrays are contiguous, same type, AND same order
  constexpr bool isAssignOp = std::is_same_v<OpType, simdOps::Assign<X, Z>>;
  if constexpr (isAssignOp && std::is_same_v<X, Z>) {
    bool sameOrder = (shape::order(xShapeInfo) == shape::order(zShapeInfo));
    // A memory copy pairs the elements in memory order, the loop below in logical (C) order: they agree for
    // C-contiguous arrays, but for F-contiguous ones only when the shapes are equal
    bool memoryOrderIsLogical = shape::order(xShapeInfo) == 'c' || shape::shapeEquals(xShapeInfo, zShapeInfo);
    if (sameOrder && memoryOrderIsLogical && isContiguousLayoutForLoops(xShapeInfo) &&
        isContiguousLayoutForLoops(zShapeInfo)) {
      // Calculate this thread's portion of the data
      auto span = samediff::Span::build(threadId, numThreads, 0, zLen, 1);
      const LongType startIdx = span.startX();
      const LongType stopIdx = span.stopX();
      const LongType copyLen = stopIdx - startIdx;
      if (copyLen > 0) {
        std::memcpy(z + startIdx, x + startIdx, copyLen * sizeof(Z));
      }
      return;
    }
  }

  const LongType* xShape = shape::shapeOf(const_cast<LongType*>(xShapeInfo));
  const LongType* zShape = shape::shapeOf(const_cast<LongType*>(zShapeInfo));
  const LongType* xStride = shape::stride(const_cast<LongType*>(xShapeInfo));
  const LongType* zStride = shape::stride(const_cast<LongType*>(zShapeInfo));

  // Determine thread work span
  auto span = samediff::Span::build(threadId, numThreads, 0, zLen, 1);

  // Process each element
  for (auto i = span.startX(); i < span.stopX(); i++) {
    // Calculate coordinates and offsets
    LongType xCoords[SD_MAX_RANK];
    LongType zCoords[SD_MAX_RANK];

    INDEX2COORDS(i, xRank, xShape, xCoords);
    INDEX2COORDS(i, zRank, zShape, zCoords);

    LongType xOffset;
    LongType zOffset;
    COORDS2INDEX(xRank, xStride, xCoords, xOffset);
    COORDS2INDEX(zRank, zStride, zCoords, zOffset);


    Z result;

    // One storage type for input, output and params: the op's params pointer is E* whether it is
    // declared X* or Z*, so the caller's params bind for every op, BOOL included
    if constexpr (std::is_same_v<X, Z> && std::is_same_v<E, X>) {
      result = OpType::op(x[xOffset], extraParams);
    }
    // For X -> bool transformations (any input type to bool output)
    else if constexpr (std::is_same_v<Z, bool>) {
      // Operations that expect X* (input type pointer)
      constexpr bool expects_x_ptr =
          std::is_same_v<OpType, simdOps::IsInf<X, Z>> ||
          std::is_same_v<OpType, simdOps::IsNan<X, Z>> ||
          std::is_same_v<OpType, simdOps::MatchConditionBool<X, Z>> ||
          std::is_same_v<OpType, simdOps::IsPositive<X, Z>> ||
          std::is_same_v<OpType, simdOps::Not<X, Z>> ||
          std::is_same_v<OpType, simdOps::IsNegative<X, Z>> ||
          std::is_same_v<OpType, simdOps::Assign<X, Z>>;

      if constexpr (expects_x_ptr) {
        result = OpType::op(x[xOffset], reinterpret_cast<X*>(extraParams));
      } else {
        // Operations that expect Z* (bool*): IsFinite, IsInfOrNan, etc.
        result = OpType::op(x[xOffset], static_cast<Z*>(nullptr));
      }
    }
    // Same-type transforms whose params arrive in another storage type
    else if constexpr (std::is_same_v<X, Z>) {
      result = OpType::op(x[xOffset], static_cast<X*>(nullptr));
    }
    // Default: try with extraParams if types match, otherwise check for operations that expect Z*
    else {
      // Operations that typically expect Z* (output type pointer)
      constexpr bool expects_z_ptr =
          std::is_same_v<OpType, simdOps::Sqrt<X, Z>> ||
          std::is_same_v<OpType, simdOps::RSqrt<X, Z>>;  // Added RSqrt here

      if constexpr (expects_z_ptr) {
        result = OpType::op(x[xOffset], static_cast<Z*>(nullptr));
      } else if constexpr (std::is_same_v<E, X>) {
        result = OpType::op(x[xOffset], extraParams);
      } else {
        result = OpType::op(x[xOffset], static_cast<X*>(nullptr));
      }
    }

    z[zOffset] = result;
  }
}


//////////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
template <typename OpType>
void Reduction3Loops<X, Z>::loopReduce3(const X* x, const LongType* xShapeInfo, const X* y,
                                        const LongType* yShapeInfo, Z* z, const LongType* zShapeInfo,
                                        LongType* dims, int dimsLen, Z* extraParameters, int64_t start, int64_t stop) {
  // both tads have same shape, however strides and ews may differ

  // HALF/BFLOAT16 accumulate in InterType (float), narrowing to Z only once at the
  // final postProcessInter store below.
  using InterType = typename OpType::InterType;
  InterType param0(OpType::startingValueInter(x)), param1(OpType::startingValueInter(x)),
      param2(OpType::startingValueInter(x));
  if constexpr (std::is_same_v<OpType, simdOps::EqualsWithEps<X, Z>>) {
    param2 = extraParameters == nullptr ? InterType(0) : static_cast<InterType>(extraParameters[2]);
  }

  const LongType xLen = shape::length(xShapeInfo);
  const LongType yLen = shape::length(yShapeInfo);

  const LongType *xTadShapeInfo = nullptr, *yTadShapeInfo = nullptr, *xTadOffsets = nullptr, *yTadOffsets = nullptr;
  std::shared_ptr<TadPack> tadPackX, tadPackY;
  std::vector<LongType> zeroOffsets;

  if (xLen == yLen) {
    tadPackX = ConstantTadHelper::getInstance().tadForDimensions(const_cast<sd::LongType*>(xShapeInfo), dims, dimsLen);
    tadPackY = ConstantTadHelper::getInstance().tadForDimensions(const_cast<sd::LongType*>(yShapeInfo), dims, dimsLen);
    xTadShapeInfo = tadPackX->primaryShapeInfo();
    yTadShapeInfo = tadPackY->primaryShapeInfo();
    xTadOffsets = tadPackX->primaryOffsets();
    yTadOffsets = tadPackY->primaryOffsets();
  } else if (yLen > xLen) {
    tadPackY = ConstantTadHelper::getInstance().tadForDimensions(const_cast<sd::LongType*>(yShapeInfo), dims, dimsLen);
    xTadShapeInfo = xShapeInfo;
    yTadShapeInfo = tadPackY->primaryShapeInfo();
    yTadOffsets = tadPackY->primaryOffsets();
  } else {
    tadPackX = ConstantTadHelper::getInstance().tadForDimensions(const_cast<sd::LongType*>(xShapeInfo), dims, dimsLen);
    yTadShapeInfo = yShapeInfo;
    xTadShapeInfo = tadPackX->primaryShapeInfo();
    xTadOffsets = tadPackX->primaryOffsets();
  }

  const auto zLen = shape::length(zShapeInfo);
  const auto tadLen = shape::length(xTadShapeInfo);

  const auto tadShape = shape::shapeOf(xTadShapeInfo);
  const auto xTadStride = shape::stride(xTadShapeInfo);
  const auto yTadStride = shape::stride(yTadShapeInfo);

  int numThreads = OmpLaunchHelper::tadThreads(tadLen, zLen);

  LongType castXTadShapeInfo[SD_MAX_RANK];
  const bool canCastXTad = DataTypeUtils::castShapeInfo<LongType>(xTadShapeInfo, castXTadShapeInfo);
  LongType castYTadShapeInfo[SD_MAX_RANK];
  const bool canCastYTad = DataTypeUtils::castShapeInfo<LongType>(yTadShapeInfo, castYTadShapeInfo);

  sd::LongType zRank = shape::rank(zShapeInfo);
  sd::LongType *zShape = shape::shapeOf(zShapeInfo);
  sd::LongType *zStride = shape::stride(zShapeInfo);
  InterType extraParams[3];
  for (auto i = start; i < stop; i++) {
    extraParams[0] = param0;
    extraParams[1] = param1;
    extraParams[2] = param2;

    const auto xTad = xTadOffsets ? x + xTadOffsets[i] : x;
    const auto yTad = yTadOffsets ? y + yTadOffsets[i] : y;
    auto s = OpType::startingValueInter(xTad);

    // Calculate z coordinates for this iteration
    LongType zCoords[SD_MAX_RANK];
    INDEX2COORDS(i,zRank, zShape, zCoords);
    LongType zOffset;
    COORDS2INDEX(zRank, zStride, zCoords, zOffset);

    sd::LongType xTadRank = shape::rank(xTadShapeInfo);
    sd::LongType yTadRank = shape::rank(yTadShapeInfo);
    sd::LongType *xTadShape = shape::shapeOf(xTadShapeInfo);
    sd::LongType *yTadShape = shape::shapeOf(yTadShapeInfo);

    for (LongType j = 0; j < tadLen; ++j) {
      LongType coords[SD_MAX_RANK];
      LongType  yCoords[SD_MAX_RANK];
      INDEX2COORDS(j, xTadRank, xTadShape, coords);
      INDEX2COORDS(j, yTadRank,yTadShape, yCoords);
      LongType xTadOffset, yTadOffset;
      COORDS2INDEX(xTadRank, xTadStride, coords, xTadOffset);
      COORDS2INDEX(yTadRank,yTadStride, yCoords, yTadOffset);

#if defined(PRINT_INDICES)
      shape::printShapeInfo(xTadShapeInfo);
      shape::printShapeInfo(yTadShapeInfo);
#endif
      s = OpType::updateInter(s, OpType::opInter(xTad[xTadOffset], yTad[yTadOffset], extraParams), extraParams);
    }

    z[zOffset] = OpType::postProcessInter(s, tadLen, extraParams);
  };
}

//////////////////////////////////////////////////////////////////////////////
template <typename X, typename Z>
template <typename OpType>
void Reduction3Loops<X, Z>::loopReduce3All(const X* x, const LongType* xShapeInfo, const X* y,
                                           const LongType* yShapeInfo, Z* z, const LongType* zShapeInfo,
                                           const LongType* xTadShapeInfo, const LongType* xTadOffsets,
                                           const LongType* yTadShapeInfo, const LongType* yTadOffsets,
                                           Z* extraParameters, int64_t start, int64_t stop) {
  // both tads have same shape, however strides and ews may differ

  // HALF/BFLOAT16 accumulate in InterType (float), narrowing to Z only once at the
  // final postProcessInter store below.
  using InterType = typename OpType::InterType;
  InterType param0(OpType::startingValueInter(x)), param1(OpType::startingValueInter(x)),
      param2(OpType::startingValueInter(x));
  if constexpr (std::is_same_v<OpType, simdOps::EqualsWithEps<X, Z>>) {
    param2 = extraParameters == nullptr ? InterType(0) : static_cast<InterType>(extraParameters[2]);
  }



  const auto zLen = shape::length(zShapeInfo);
  const auto tadLen = shape::length(xTadShapeInfo);

  const auto numXTads = shape::length(xShapeInfo) / tadLen;
  const auto numYTads = shape::length(yShapeInfo) / tadLen;

  const auto tadShape = shape::shapeOf(xTadShapeInfo);
  const auto xTadStride = shape::stride(xTadShapeInfo);
  const auto yTadStride = shape::stride(yTadShapeInfo);

  const auto startVal = OpType::startingValueInter(x);

  int numThreads = OmpLaunchHelper::tadThreads(tadLen, numXTads * numYTads);

  //*********************************************//
  LongType castXTadShapeInfo[SD_MAX_RANK];
  LongType castYTadShapeInfo[SD_MAX_RANK];
  const bool canCastYTad = DataTypeUtils::castShapeInfo<LongType>(yTadShapeInfo, castYTadShapeInfo);

  InterType extraParams[3];
  sd::LongType *xTadShape = shape::shapeOf(xTadShapeInfo);
  sd::LongType *yTadShape = shape::shapeOf(yTadShapeInfo);
  sd::LongType xTadRank = shape::rank(xTadShapeInfo);
  sd::LongType zRank = shape::rank(zShapeInfo);
  sd::LongType *zShape = shape::shapeOf(zShapeInfo);
  sd::LongType *zStride = shape::stride(zShapeInfo);
  sd::LongType yTadRank = shape::rank(yTadShapeInfo);

  for (LongType ix = start; ix < stop; ix++) {
    for (LongType iy = 0; iy < numYTads; iy++) {
      extraParams[0] = param0;
      extraParams[1] = param1;
      extraParams[2] = param2;

      const auto xTad = x + xTadOffsets[ix];
      const auto yTad = y + yTadOffsets[iy];
      auto s = startVal;

      for (LongType j = 0; j < tadLen; ++j) {
        LongType xCoords[SD_MAX_RANK], yCoords[SD_MAX_RANK];
        INDEX2COORDS(j, xTadRank, xTadShape, xCoords);
        INDEX2COORDS(j, yTadRank, yTadShape, yCoords);
        LongType xTadOffset, yTadOffset;
        COORDS2INDEX(xTadRank, xTadStride, xCoords, xTadOffset);
        COORDS2INDEX(yTadRank, yTadStride, yCoords, yTadOffset);
#if defined(PRINT_INDICES)
        shape::printShapeInfo(xTadShapeInfo);
        shape::printShapeInfo(yTadShapeInfo);
        printf("Index is %lld offset is %lld loop kind: default Reduction3Loops<X, Z>::loopReduce3All\n", ix * numYTads + iy, j);
#endif
        s = OpType::updateInter(s, OpType::opInter(xTad[xTadOffset], yTad[yTadOffset], extraParams), extraParams);
      }
      // Pair coordinates are logical C-order, independent of the destination layout.
      LongType zCoords[SD_MAX_RANK], zOffset;
      INDEX2COORDS(ix * numYTads + iy, zRank, zShape, zCoords);
      COORDS2INDEX(zRank, zStride, zCoords, zOffset);
      z[zOffset] = OpType::postProcessInter(s, tadLen, extraParams);
    }
  }

}

}  // namespace sd

// Include implementation for ReductionLongLoops to make innerloopReduce visible for inlining
#ifdef SD_LOOPS_INLINED
#include <helpers/cpu/loops/ReductionLoops_long.cpp>
#endif

#endif  // LIBND4J_LOOPS_H
