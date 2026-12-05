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

//
//  @author raver119@gmail.com, created on 15.12.17.
//  @author Yurii Shyrma (iuriish@yahoo.com)
//
#include <helpers/OmpLaunchHelper.h>
#include <loops/random.h>
#include <system/op_boilerplate.h>
#include <types/types.h>

using namespace randomOps;

namespace functions {
namespace random {

template <typename X>
template <typename OpClass>
void RandomFunction<X>::execTransform(sd::Pointer state, const void *vx, const sd::LongType *xShapeInfo, const void *vy,
                                      const sd::LongType *yShapeInfo, void *vz, const sd::LongType *zShapeInfo,
                                      void *vextraArguments) {
  auto x = reinterpret_cast<const X *>(vx);
  auto y = reinterpret_cast<const X *>(vy);
  auto z = reinterpret_cast<X *>(vz);
  auto extraArguments = reinterpret_cast<X *>(vextraArguments);

  if constexpr (OpClass::requiresSpecial) {
    OpClass::specialOp(state, x, xShapeInfo, y, yShapeInfo, z, zShapeInfo, extraArguments);
    return;
  } else if constexpr (randomOps::traits::HasOpXY_v<OpClass, X>) {
    // Cache shape-related values
    sd::LongType xRank = shape::rank(xShapeInfo);
    sd::LongType yRank = shape::rank(yShapeInfo);
    sd::LongType zRank = shape::rank(zShapeInfo);
    sd::LongType *xShape = shape::shapeOf(xShapeInfo);
    sd::LongType *yShape = shape::shapeOf(yShapeInfo);
    sd::LongType *zShape = shape::shapeOf(zShapeInfo);
    sd::LongType *xStride = shape::stride(xShapeInfo);
    sd::LongType *yStride = shape::stride(yShapeInfo);
    sd::LongType *zStride = shape::stride(zShapeInfo);

    auto length = shape::length(zShapeInfo);
    sd::graph::RandomGenerator *rng = reinterpret_cast<sd::graph::RandomGenerator *>(state);

    // Element i draws at index i in logical (C) order: only dense row-major arrays have element i at memory offset i
    // (same-stride 'f' arrays or strided views do not).
    if (shape::isDenseRowMajor(xShapeInfo) && shape::haveSameShapeAndStrides(xShapeInfo, yShapeInfo) &&
        shape::haveSameShapeAndStrides(xShapeInfo, zShapeInfo)) {
      auto func = PRAGMA_THREADS_FOR {
        // Do NOT use PRAGMA_OMP_SIMD here: relativeT<T> uses union-based type punning
        // (u._u32 / u._f32) which is undefined behaviour when the compiler SIMD-vectorises
        // the loop.  Scalar execution via parallel_for is sufficient.
        for (auto i = start; i < stop; i++) {
          z[i] = OpClass::op(x[i], y[i], i, length, rng, extraArguments);
        }
      };
      samediff::Threads::parallel_for(func, 0, length, 1);
    } else {
      auto func = PRAGMA_THREADS_FOR {
        sd::LongType coords[SD_MAX_RANK];
        for (auto i = start; i < stop; i++) {
          INDEX2COORDS(i, xRank, xShape, coords);
          sd::LongType xOffset, yOffset, zOffset;
          COORDS2INDEX(xRank, xStride, coords, xOffset);
          COORDS2INDEX(yRank, yStride, coords, yOffset);
          COORDS2INDEX(zRank, zStride, coords, zOffset);
          z[zOffset] = OpClass::op(x[xOffset], y[yOffset], i, length, rng, extraArguments);
        }
      };
      samediff::Threads::parallel_for(func, 0, length, 1);
    }
  }
  // else: OpClass implements neither specialOp nor the two-operand op() overload. The host entry
  // point (NativeOpExecutioner::execRandom) validates the operand set against
  // kernelspec::describeRandomGenerationOperands before ever reaching this template, so this
  // branch is unreachable for a correct caller and is therefore not instantiated.
}

template <typename X>
template <typename OpClass>
void RandomFunction<X>::execTransform(sd::Pointer state, const void *vx, const sd::LongType *xShapeInfo, void *vz,
                                      const sd::LongType *zShapeInfo, void *vextraArguments) {
  auto x = reinterpret_cast<const X *>(vx);
  auto z = reinterpret_cast<X *>(vz);
  auto extraArguments = reinterpret_cast<X *>(vextraArguments);

  // A sampler with its own schedule takes the operands the host wiring passed
  // (requireRandomGenerationWiring); the y it was not given is null.
  if constexpr (OpClass::requiresSpecial) {
    OpClass::specialOp(state, x, xShapeInfo, nullptr, nullptr, z, zShapeInfo, extraArguments);
    return;
  }

  // Cache shape-related values
  sd::LongType xRank = shape::rank(xShapeInfo);
  sd::LongType zRank = shape::rank(zShapeInfo);
  sd::LongType *xShape = shape::shapeOf(xShapeInfo);
  sd::LongType *zShape = shape::shapeOf(zShapeInfo);
  sd::LongType *xStride = shape::stride(xShapeInfo);
  sd::LongType *zStride = shape::stride(zShapeInfo);

  auto length = shape::length(zShapeInfo);
  sd::graph::RandomGenerator *rng = reinterpret_cast<sd::graph::RandomGenerator *>(state);

  if constexpr (randomOps::traits::HasOpX_v<OpClass, X>) {
    if (shape::haveSameShapeAndStrides(xShapeInfo, zShapeInfo)) {
      auto func = PRAGMA_THREADS_FOR {
        sd::LongType coords[SD_MAX_RANK];
        for (auto i = start; i < stop; i++) {
          INDEX2COORDS(i, xRank, xShape, coords);
          sd::LongType offset;
          COORDS2INDEX(xRank, xStride, coords, offset);
          z[offset] = OpClass::op(x[offset], i, length, rng, extraArguments);
        }
      };
      samediff::Threads::parallel_for(func, 0, length, 1);
    } else {
      auto func = PRAGMA_THREADS_FOR {
        sd::LongType coords[SD_MAX_RANK];
        for (auto i = start; i < stop; i++) {
          INDEX2COORDS(i, xRank, xShape, coords);
          sd::LongType xOffset, zOffset;
          COORDS2INDEX(xRank, xStride, coords, xOffset);
          COORDS2INDEX(zRank, zStride, coords, zOffset);
          z[zOffset] = OpClass::op(x[xOffset], i, length, rng, extraArguments);
        }
      };
      samediff::Threads::parallel_for(func, 0, length, 1);
    }
  }
  // else: OpClass does not implement the one-operand op() overload. The host entry point
  // (NativeOpExecutioner::execRandom) validates the operand set against
  // kernelspec::describeRandomGenerationOperands before ever reaching this template, so this
  // branch is unreachable for a correct caller and is therefore not instantiated.
}

template <typename X>
template <typename OpClass>
void RandomFunction<X>::execTransform(sd::Pointer state, void *vz, const sd::LongType *zShapeInfo,
                                      void *vextraArguments) {
  auto z = reinterpret_cast<X *>(vz);
  auto extraArguments = reinterpret_cast<X *>(vextraArguments);

  // A sampler with its own schedule, given neither x nor y by the host wiring.
  if constexpr (OpClass::requiresSpecial) {
    OpClass::specialOp(state, nullptr, nullptr, nullptr, nullptr, z, zShapeInfo, extraArguments);
    return;
  }

  // Cache shape-related values
  sd::LongType zRank = shape::rank(zShapeInfo);
  sd::LongType *zShape = shape::shapeOf(zShapeInfo);
  sd::LongType *zStride = shape::stride(zShapeInfo);

  auto length = shape::length(zShapeInfo);
  sd::graph::RandomGenerator *rng = reinterpret_cast<sd::graph::RandomGenerator *>(state);

  if constexpr (randomOps::traits::HasOpIdx_v<OpClass, X>) {
    auto func = PRAGMA_THREADS_FOR {
      sd::LongType coords[SD_MAX_RANK];
      for (auto i = start; i < stop; i++) {
        INDEX2COORDS(i, zRank, zShape, coords);
        sd::LongType offset;
        COORDS2INDEX(zRank, zStride, coords, offset);
        z[offset] = OpClass::op(i, length, rng, extraArguments);
      }
    };

    samediff::Threads::parallel_for(func, 0, length, 1);
  }
  // else: OpClass does not implement the no-operand op() overload. The host entry point
  // (NativeOpExecutioner::execRandom) validates the operand set against
  // kernelspec::describeRandomGenerationOperands before ever reaching this template, so this
  // branch is unreachable for a correct caller and is therefore not instantiated.
}

// Dispatch functions remain unchanged as they just route to the optimized implementations
template <typename X>
void RandomFunction<X>::execTransform(int opNum, sd::Pointer state, const void *x, const sd::LongType *xShapeInfo,
                                      void *z, const sd::LongType *zShapeInfo, void *extraArguments) {
  DISPATCH_BY_OPNUM_T(execTransform, PARAMS(state, x, xShapeInfo, z, zShapeInfo, extraArguments), RANDOM_OPS)
}

template <typename X>
void RandomFunction<X>::execTransform(int opNum, sd::Pointer state, const void *x, const sd::LongType *xShapeInfo,
                                      const void *y, const sd::LongType *yShapeInfo, void *z,
                                      const sd::LongType *zShapeInfo, void *extraArguments) {
  DISPATCH_BY_OPNUM_T(execTransform, PARAMS(state, x, xShapeInfo, y, yShapeInfo, z, zShapeInfo, extraArguments),
                      RANDOM_OPS)
}

template <typename X>
void RandomFunction<X>::execTransform(int opNum, sd::Pointer state, void *z, const sd::LongType *zShapeInfo,
                                      void *extraArguments) {
  DISPATCH_BY_OPNUM_T(execTransform, PARAMS(state, z, zShapeInfo, extraArguments), RANDOM_OPS)
}

}  // namespace random
}  // namespace functions