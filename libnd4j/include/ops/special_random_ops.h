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

#ifndef LIBND4J_SPECIAL_RANDOM_OPS_H
#define LIBND4J_SPECIAL_RANDOM_OPS_H
#include <execution/Threads.h>
#include <graph/RandomGenerator.h>
#include <helpers/shape.h>
#include <ops/op_types.h>
#include <ops/random_ops.h>
#include <ops/specials_cuda.h>
#include <system/env_functions.h>

namespace randomOps {

//////////////////////////////////////////////////////////////////////
// X = source/output dtype (widens to any SD_COMMON_TYPES member: BOOL/INT*/UINT*/FLOAT*).
// P = probabilities dtype, defaulted to X so every existing single-type caller (the
// RANDOM_OPS/RandomFunction<X> harness, which always instantiates `Choice<X>` with one
// argument) keeps compiling unchanged; LegacyRandomOp's own mixed-type entry point
// (loops/random.h's execChoice) is the only caller that supplies a different P (a float
// type) than X. The CDF walk (prob/cumProb/relProb) runs in P; x/z stay X-typed copies.
template <typename X, typename P = X>
class Choice {
 public:
  // No op() overload at all: every draw happens in specialOp/specialOpCuda below. Choice cannot
  // run without both x (source) and y (cumulative probabilities);
  // kernelspec::describeRandomGenerationOperands(Choice) requires both and the host entry point
  // refuses any call missing either before this op is ever reached.
  static const bool requiresSpecial = true;

#ifdef __CUDACC__
  static SD_INLINE SD_DEVICE void specialOpCuda(sd::Pointer state, X const *x, sd::LongType const *xShapeBuffer,
                                                P const *y, sd::LongType const *yShapeBuffer, X *z,
                                                sd::LongType const *zShapeBuffer, X *extraArguments) {
    sd::LongType zLength = shape::length(zShapeBuffer);
    sd::LongType yLength = shape::length(yShapeBuffer);

    sd::LongType zRank = shape::rank(zShapeBuffer);
    sd::LongType *zShape = shape::shapeOf(zShapeBuffer);
    sd::LongType *zStride = shape::stride(zShapeBuffer);
    sd::LongType yRank = y != nullptr ? shape::rank(yShapeBuffer) : 0;
    sd::LongType *yShape = y != nullptr ? shape::shapeOf(yShapeBuffer) : nullptr;
    sd::LongType *yStride = y != nullptr ? shape::stride(yShapeBuffer) : nullptr;
    sd::LongType *xShape = shape::shapeOf(xShapeBuffer);
    sd::LongType xRank = shape::rank(xShapeBuffer);
    sd::LongType *xStride = shape::stride(xShapeBuffer);
    sd::graph::RandomGenerator *rng = reinterpret_cast<sd::graph::RandomGenerator *>(state);

    sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    sd::LongType step = static_cast<sd::LongType>(blockDim.x) * gridDim.x;

    for (sd::LongType e = tid; e < zLength; e += step) {
      sd::LongType coords[SD_MAX_RANK];
      INDEX2COORDS(e, zRank, zShape, coords);
      sd::LongType zOffset;
      COORDS2INDEX(zRank, zStride, coords, zOffset);
      P prob = rng->relativeT<P>(e);
      P cumProb = (P)0.0f;
      for (sd::LongType f = 0; f < yLength; f++) {
        sd::LongType yCoords[SD_MAX_RANK];
        INDEX2COORDS(f, yRank, yShape, yCoords);
        sd::LongType yOffset;
        COORDS2INDEX(yRank, yStride, yCoords, yOffset);
        P relProb = y[yOffset];
        cumProb += relProb;

        if (prob <= cumProb || f == yLength - 1) {
          sd::LongType xCoords[SD_MAX_RANK];
          INDEX2COORDS(f, xRank, xShape, xCoords);
          sd::LongType xOffset;
          COORDS2INDEX(xRank, xStride, xCoords, xOffset);
          z[zOffset] = x[xOffset];
          break;
        }
      }
    }
  }
#endif

  static inline void specialOp(sd::Pointer state, const X *x, const sd::LongType *xShapeBuffer, const P *y,
                               const sd::LongType *yShapeBuffer, X *z, const sd::LongType *zShapeBuffer,
                               X *extraArguments) {
    sd::LongType zLength = shape::length(zShapeBuffer);
    sd::LongType yLength = shape::length(yShapeBuffer);

    int elementsPerThread = zLength / TAD_THRESHOLD;
    int _threads = sd::math::sd_max(1, elementsPerThread);
    _threads = sd::math::sd_min(_threads, sd::env_maxThreads());
    sd::LongType zRank = shape::rank(zShapeBuffer);
    sd::LongType *zShape = shape::shapeOf(zShapeBuffer);
    sd::LongType *zStride = shape::stride(zShapeBuffer);
    sd::LongType yRank = y != nullptr ? shape::rank(yShapeBuffer) : 0;
    sd::LongType *yShape = y != nullptr ? shape::shapeOf(yShapeBuffer) : nullptr;
    sd::LongType *yStride = y != nullptr ? shape::stride(yShapeBuffer) : nullptr;
    sd::LongType  *xShape = shape::shapeOf(xShapeBuffer);
    sd::LongType xRank = shape::rank(xShapeBuffer);
    sd::LongType *xStride = shape::stride(xShapeBuffer);
    sd::graph::RandomGenerator *rng = reinterpret_cast<sd::graph::RandomGenerator *>(state);
    auto func = PRAGMA_THREADS_FOR {
      for (auto e = start; e < stop; e++) {
        sd::LongType coords[SD_MAX_RANK];
        INDEX2COORDS(e, zRank, zShape, coords);
        sd::LongType zOffset;
        COORDS2INDEX(zRank, zStride, coords, zOffset);
        P prob = rng->relativeT<P>(e);
        P cumProb = (P)0.0f;
        for (sd::LongType f = 0; f < yLength; f++) {
          sd::LongType yCoords[SD_MAX_RANK];
          INDEX2COORDS(f, yRank, yShape, yCoords);
          sd::LongType yOffset;
          COORDS2INDEX(yRank, yStride, yCoords, yOffset);
          P relProb = y[yOffset];
          cumProb += relProb;

          if (prob <= cumProb || f == yLength - 1) {
            sd::LongType xCoords[SD_MAX_RANK];
            INDEX2COORDS(f, xRank, xShape, xCoords);
            sd::LongType xOffset;
            COORDS2INDEX(xRank,xStride , xCoords, xOffset);
            z[zOffset] = x[xOffset];
            break;
          }
        }
      }
    };

    samediff::Threads::parallel_for(func, 0, zLength, 1, _threads);
  }
};

//////////////////////////////////////////////////////////////////////
template <typename T>
class GaussianDistribution {
 public:
  // No op() overload at all: every draw happens in specialOp/specialOpCuda below.
  static const bool requiresSpecial = true;

#ifdef __CUDACC__
  static SD_INLINE SD_DEVICE void specialOpCuda(sd::Pointer state, T const *x, sd::LongType const *xShapeBuffer,
                                                T const *y, sd::LongType const *yShapeBuffer, T *z,
                                                sd::LongType const *zShapeBuffer, T *extraArguments) {
    const T two_pi = static_cast<T>(2.0f) * static_cast<T>(3.14159265358979323846);

    sd::LongType zLength = shape::length(zShapeBuffer);
    sd::LongType middle = zLength % 2 + zLength / 2;

    sd::graph::RandomGenerator *rng = reinterpret_cast<sd::graph::RandomGenerator *>(state);
    const T mean = extraArguments[0];
    const T stddev = extraArguments[1];
    const T epsilon = static_cast<T>(1e-5);

    sd::LongType zRank = shape::rank(zShapeBuffer);
    sd::LongType *zShape = shape::shapeOf(zShapeBuffer);
    sd::LongType *zStride = shape::stride(zShapeBuffer);
    // y is the per-element mean when the host wiring passes one (requireRandomGenerationWiring);
    // otherwise it is null and the extra argument is the mean.
    const sd::LongType yRank = y != nullptr ? shape::rank(yShapeBuffer) : 0;
    const sd::LongType *yStride = y != nullptr ? shape::stride(yShapeBuffer) : nullptr;

    sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    sd::LongType step = static_cast<sd::LongType>(blockDim.x) * gridDim.x;

    for (sd::LongType e = tid; e < middle; e += step) {
      sd::LongType coords[SD_MAX_RANK];
      INDEX2COORDS(e, zRank, zShape, coords);
      sd::LongType zOffset;
      COORDS2INDEX(zRank, zStride, coords, zOffset);
      sd::LongType epm = e + middle;

      // we need to get random values
      T r0 = rng->relativeT<T>(e, epsilon, static_cast<T>(1.0f));
      T r1 = rng->relativeT<T>(epm, epsilon, static_cast<T>(1.0f));

      sd::LongType yOffset = 0;
      if (y != nullptr) COORDS2INDEX(yRank, yStride, coords, yOffset);
      T realMean0 = y == nullptr ? mean : y[yOffset];

      z[zOffset] = (sd::math::sd_sqrt<T, T>(static_cast<T>(-2.0f) * sd::math::sd_log<T, T>(r0)) *
                    sd::math::sd_cos<T, T>(two_pi * r1)) * stddev + realMean0;

      if (epm < zLength) {
        INDEX2COORDS(epm, zRank, zShape, coords);
        COORDS2INDEX(zRank, zStride, coords, zOffset);
        if (y != nullptr) COORDS2INDEX(yRank, yStride, coords, yOffset);
        T realMean1 = y == nullptr ? mean : y[yOffset];
        z[zOffset] = (sd::math::sd_sqrt<T, T>(static_cast<T>(-2.0f) * sd::math::sd_log<T, T>(r0)) *
                      sd::math::sd_sin<T, T>(two_pi * r1)) * stddev + realMean1;
      }
    }
  }
#endif

  static inline void specialOp(sd::Pointer state, const T *x, const sd::LongType *xShapeBuffer, const T *y,
                               const sd::LongType *yShapeBuffer, T *z, const sd::LongType *zShapeBuffer,
                               T *extraArguments) {
    const T two_pi = static_cast<T>(2.0f) * static_cast<T>(3.14159265358979323846);

    sd::LongType zLength = shape::length(zShapeBuffer);
    auto middle = zLength % 2 + zLength / 2;

    int elementsPerThread = middle / TAD_THRESHOLD;
    int _threads = sd::math::sd_max(1, elementsPerThread);
    _threads = sd::math::sd_min(_threads, sd::env_maxThreads());

    sd::graph::RandomGenerator *rng = reinterpret_cast<sd::graph::RandomGenerator *>(state);
    const T mean = extraArguments[0];
    const T stddev = extraArguments[1];

    const T epsilon = static_cast<T>(1e-5);
    sd::LongType zRank = shape::rank(zShapeBuffer);
    sd::LongType *zShape = shape::shapeOf(zShapeBuffer);
    sd::LongType *zStride = shape::stride(zShapeBuffer);
    // y is the per-element mean when the host wiring passes one; otherwise it is null.
    const sd::LongType yRank = y != nullptr ? shape::rank(yShapeBuffer) : 0;
    const sd::LongType *yStride = y != nullptr ? shape::stride(yShapeBuffer) : nullptr;
    auto func = PRAGMA_THREADS_FOR {
      for (auto e = start; e < stop; e++) {
        sd::LongType coords[SD_MAX_RANK];
        INDEX2COORDS(e, zRank, zShape, coords);
        sd::LongType zOffset;
        COORDS2INDEX(zRank, zStride, coords, zOffset);
        auto epm = e + middle;

        // we need to get random values
        T r0 = rng->relativeT<T>(e, epsilon, static_cast<T>(1.0f));
        T r1 = rng->relativeT<T>(epm, epsilon, static_cast<T>(1.0f));

        sd::LongType yOffset = 0;
        if (y != nullptr) COORDS2INDEX(yRank, yStride, coords, yOffset);
        T realMean0 = y == nullptr ? mean : y[yOffset];

        z[zOffset] = (sd::math::sd_sqrt<T, T>(static_cast<T>(-2.0f) * sd::math::sd_log<T, T>(r0)) *
                      sd::math::sd_cos<T, T>(two_pi * r1)) * stddev + realMean0;

        if (epm < zLength) {
          INDEX2COORDS(epm, zRank, zShape, coords);
          COORDS2INDEX(zRank, zStride, coords, zOffset);
          if (y != nullptr) COORDS2INDEX(yRank, yStride, coords, yOffset);
          T realMean1 = y == nullptr ? mean : y[yOffset];
          z[zOffset] = (sd::math::sd_sqrt<T, T>(static_cast<T>(-2.0f) * sd::math::sd_log<T, T>(r0)) *
                        sd::math::sd_sin<T, T>(two_pi * r1)) * stddev + realMean1;
        }
      }
    };

    samediff::Threads::parallel_for(func, 0, middle, 1, _threads);
  }
};

//////////////////////////////////////////////////////////////////////
template <typename T>
class BinomialDistribution {
 public:
  // No op() overload at all: every draw happens in specialOp/specialOpCuda below.
  static const bool requiresSpecial = true;

  // Trial t (1-based) of element e: its uniform draw is index e * trials + t - 1, one per draw
  // ((e + 1) * t gave element 0's second trial element 1's first draw), and its probability is
  // element t - 1 of y when y holds one probability per trial (Java's BinomialDistribution(z,
  // trials, probabilities)); a null y means the extra argument. y used to be read at z's
  // coordinates, past its end once z is longer than trials.
#ifdef __CUDACC__
  static SD_INLINE SD_DEVICE void specialOpCuda(sd::Pointer state, T const *x, sd::LongType const *xShapeBuffer,
                                                T const *y, sd::LongType const *yShapeBuffer, T *z,
                                                sd::LongType const *zShapeBuffer, T *extraArguments) {
    int trials = (int)extraArguments[0];
    T prob = extraArguments[1];

    sd::LongType zLength = shape::length(zShapeBuffer);
    sd::LongType zRank = shape::rank(zShapeBuffer);
    sd::LongType *zShape = shape::shapeOf(zShapeBuffer);
    sd::LongType *zStride = shape::stride(zShapeBuffer);
    sd::LongType yRank = y != nullptr ? shape::rank(yShapeBuffer) : 0;
    sd::LongType *yShape = y != nullptr ? shape::shapeOf(yShapeBuffer) : nullptr;
    sd::LongType *yStride = y != nullptr ? shape::stride(yShapeBuffer) : nullptr;
    sd::graph::RandomGenerator *rng = reinterpret_cast<sd::graph::RandomGenerator *>(state);

    sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    sd::LongType step = static_cast<sd::LongType>(blockDim.x) * gridDim.x;

    for (sd::LongType e = tid; e < zLength; e += step) {
      sd::LongType coords[SD_MAX_RANK];
      INDEX2COORDS(e, zRank, zShape, coords);
      sd::LongType zOffset;
      COORDS2INDEX(zRank, zStride, coords, zOffset);
      int success = 0;
      for (int t = 1; t <= trials; t++) {
        T trialProb = prob;
        if (y != nullptr) {
          sd::LongType yCoords[SD_MAX_RANK];
          INDEX2COORDS(t - 1, yRank, yShape, yCoords);
          sd::LongType yOffset;
          COORDS2INDEX(yRank, yStride, yCoords, yOffset);
          trialProb = y[yOffset];
        }
        if (rng->relativeT<T>(e * trials + t - 1) < trialProb) success++;
      }
      z[zOffset] = static_cast<T>(success);
    }
  }
#endif

  static inline void specialOp(sd::Pointer state, const T *x, const sd::LongType *xShapeBuffer, const T *y,
                               const sd::LongType *yShapeBuffer, T *z, const sd::LongType *zShapeBuffer,
                               T *extraArguments) {
    int trials = (int)extraArguments[0];

    sd::LongType zLength = shape::length(zShapeBuffer);

    int elementsPerThread = zLength / TAD_THRESHOLD;
    int _threads = sd::math::sd_max(1, elementsPerThread);
    _threads = sd::math::sd_min(_threads, sd::env_maxThreads());

    const T prob = extraArguments[1];
    sd::LongType zRank = shape::rank(zShapeBuffer);
    sd::LongType *zShape = shape::shapeOf(zShapeBuffer);
    sd::LongType *zStride = shape::stride(zShapeBuffer);
    sd::LongType yRank = y != nullptr ? shape::rank(yShapeBuffer) : 0;
    sd::LongType *yShape = y != nullptr ? shape::shapeOf(yShapeBuffer) : nullptr;
    sd::LongType *yStride = y != nullptr ? shape::stride(yShapeBuffer) : nullptr;
    sd::graph::RandomGenerator *rng = reinterpret_cast<sd::graph::RandomGenerator *>(state);
    auto func = PRAGMA_THREADS_FOR {
      for (auto e = start; e < stop; e++) {
        sd::LongType coords[SD_MAX_RANK];
        INDEX2COORDS(e,zRank, zShape, coords);
        sd::LongType zOffset;
        COORDS2INDEX(zRank, zStride, coords, zOffset);
        int success = 0;
        for (int t = 1; t <= trials; t++) {
          T trialProb = prob;
          if (y != nullptr) {
            sd::LongType yCoords[SD_MAX_RANK];
            INDEX2COORDS(t - 1, yRank, yShape, yCoords);
            sd::LongType yOffset;
            COORDS2INDEX(yRank, yStride, yCoords, yOffset);
            trialProb = y[yOffset];
          }
          if (rng->relativeT<T>(e * trials + t - 1) < trialProb) success++;
        }

        // if trials is set to 0, effectively we just have successful memset
        z[zOffset] = static_cast<T>(success);
      }
    };

    samediff::Threads::parallel_for(func, 0, zLength, 1, _threads);
  }
};

//////////////////////////////////////////////////////////////////////
template <typename T>
class BinomialDistributionEx {
 public:
  // No op() overload at all: every draw happens in specialOp/specialOpCuda below.
  static const bool requiresSpecial = true;

  // As BinomialDistribution, but y holds one probability per element (Java checks that its length
  // is z's): element e's probability is y's linear element e, read through y's own shape and
  // strides rather than z's coordinates.
#ifdef __CUDACC__
  static SD_INLINE SD_DEVICE void specialOpCuda(sd::Pointer state, T const *x, sd::LongType const *xShapeBuffer,
                                                T const *y, sd::LongType const *yShapeBuffer, T *z,
                                                sd::LongType const *zShapeBuffer, T *extraArguments) {
    int trials = (int)extraArguments[0];
    T prob = extraArguments[1];

    sd::LongType zLength = shape::length(zShapeBuffer);
    sd::LongType zRank = shape::rank(zShapeBuffer);
    sd::LongType *zShape = shape::shapeOf(zShapeBuffer);
    sd::LongType *zStride = shape::stride(zShapeBuffer);
    sd::LongType yRank = y != nullptr ? shape::rank(yShapeBuffer) : 0;
    sd::LongType *yShape = y != nullptr ? shape::shapeOf(yShapeBuffer) : nullptr;
    sd::LongType *yStride = y != nullptr ? shape::stride(yShapeBuffer) : nullptr;
    sd::graph::RandomGenerator *rng = reinterpret_cast<sd::graph::RandomGenerator *>(state);

    sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    sd::LongType step = static_cast<sd::LongType>(blockDim.x) * gridDim.x;

    for (sd::LongType e = tid; e < zLength; e += step) {
      sd::LongType coords[SD_MAX_RANK];
      INDEX2COORDS(e, zRank, zShape, coords);
      sd::LongType zOffset;
      COORDS2INDEX(zRank, zStride, coords, zOffset);
      T elementProb = prob;
      if (y != nullptr) {
        sd::LongType yCoords[SD_MAX_RANK];
        INDEX2COORDS(e, yRank, yShape, yCoords);
        sd::LongType yOffset;
        COORDS2INDEX(yRank, yStride, yCoords, yOffset);
        elementProb = y[yOffset];
      }
      int success = 0;
      for (int t = 1; t <= trials; t++) {
        if (rng->relativeT<T>(e * trials + t - 1) < elementProb) success++;
      }
      z[zOffset] = static_cast<T>(success);
    }
  }
#endif

  static inline void specialOp(sd::Pointer state, const T *x, const sd::LongType *xShapeBuffer, const T *y,
                               const sd::LongType *yShapeBuffer, T *z, const sd::LongType *zShapeBuffer,
                               T *extraArguments) {
    int trials = (int)extraArguments[0];

    sd::LongType zLength = shape::length(zShapeBuffer);

    int elementsPerThread = zLength / TAD_THRESHOLD;
    int _threads = sd::math::sd_max(1, elementsPerThread);
    _threads = sd::math::sd_min(_threads, sd::env_maxThreads());
    sd::LongType zRank = shape::rank(zShapeBuffer);
    sd::LongType *zShape = shape::shapeOf(zShapeBuffer);
    sd::LongType *zStride = shape::stride(zShapeBuffer);
    sd::LongType yRank = y != nullptr ? shape::rank(yShapeBuffer) : 0;
    sd::LongType *yShape = y != nullptr ? shape::shapeOf(yShapeBuffer) : nullptr;
    sd::LongType *yStride = y != nullptr ? shape::stride(yShapeBuffer) : nullptr;
    const T prob = extraArguments[1];

    auto rng = reinterpret_cast<sd::graph::RandomGenerator *>(state);
    auto func = PRAGMA_THREADS_FOR {
      for (auto e = start; e < stop; e++) {
        sd::LongType coords[SD_MAX_RANK];
        INDEX2COORDS(e,zRank, zShape, coords);
        sd::LongType zOffset;
        COORDS2INDEX(zRank, zStride, coords, zOffset);
        T elementProb = prob;
        if (y != nullptr) {
          sd::LongType yCoords[SD_MAX_RANK];
          INDEX2COORDS(e, yRank, yShape, yCoords);
          sd::LongType yOffset;
          COORDS2INDEX(yRank, yStride, yCoords, yOffset);
          elementProb = y[yOffset];
        }
        int success = 0;
        for (int t = 1; t <= trials; t++) {
          if (rng->relativeT<T>(e * trials + t - 1) < elementProb) success++;
        }

        // if trials is set to 0, effectively we just have successful memset
        z[zOffset] = static_cast<T>(success);
      }
    };

    samediff::Threads::parallel_for(func, 0, zLength, 1, _threads);
  }
};

//////////////////////////////////////////////////////////////////////
template <typename T>
class TruncatedNormalDistribution {
 public:
  // Upper bound on fresh redraws per element. Each draw lands outside +-2 sigma with probability ~0.0455,
  // so exhausting the budget has probability ~0.0455^32 (< 1e-42).
  static constexpr int kMaxRedraws = 32;

  /**
   * One truncated-normal sample for linear element e; the canonical definition that the CPU loop and the
   * CUDA kernel call directly (this template is SD_HOST_DEVICE and instantiated for both). Vulkan, Triton,
   * CPU-MLIR, NVRTC/PTX, MLX and StableHLO cannot call host/device C++ templates from their own graph
   * lowerings, so every one of them lowers legacy op 11 against the ONE lane-agnostic schedule,
   * sd::kernelspec::describeRandomGenerationSchedule() (graph/kernelspec/impl/RandomGenerationContract.cpp),
   * interpreted generically by emitRandomGenerationSchedule<Lane>() (graph/kernelspec/RandomGenerationContract.h,
   * ADR-0126, ADR-0141 RNG contract) -- there is no per-lane copy of this formula. Every r0/r1 in this
   * function (the base draw and every redraw) goes through the schedule's shared rangedDraw step, which
   * builds the Contract's Phase A ExprGraph (buildPhiloxBlock) and Phase B bridge
   * (relativeFloatFromShiftedCast/relativeDoubleFromShiftedCast) plus the eps clamp (buildEpsClamped) via
   * sd::kernelspec::emitExpr against each lane's own expression table (vulkanExprTable() for Vulkan),
   * never a parallel reimplementation. The redraw LOOP's own control flow (ExprGraph has no loop
   * primitive) is the schedule's repeat() instruction, materialized as each lane's own native bounded-
   * count loop construct (scf.for for the SPIR-V lanes, TensorOp::LOOP), carrying the loop's running
   * state (attempt k, accepted value, rejected flag) itself, exactly mirroring this function's own
   * k-indexed counter arithmetic. The per-attempt POST-PROCESSING of each draw -- the radius/trig
   * Box-Muller combine and the accept test below -- is equally Contract-routed: every value goes
   * through buildTruncatedNormalValue (the same builder GaussianDistribution's own pair uses, since
   * the formula is identical) and every accept test through buildTruncatedNormalOutOfBounds. No
   * lane, including Vulkan, hand-writes any of this math.
   *
   * The first draw is exactly GaussianDistribution's value for element e (cos branch of Box-Muller pair e
   * for e < middle, sin branch of pair e - middle otherwise). Every rejection then draws a FRESH normal
   * from counters no other draw of this op touches: attempt k (k >= 1) uses
   *   r0 = relativeT(2k * stride + e), r1 = relativeT((2k + 1) * stride + e), stride = 2 * middle,
   * and keeps the cos branch. The Gaussian pass only reads counters below stride, and the attempt
   * ranges [2k*stride, (2k+2)*stride) are disjoint, so a redraw can never repeat the rejected value.
   * A value is accepted when it lies within [realMean - 2|stddev|, realMean + 2|stddev|].
   */
  static SD_INLINE SD_HOST_DEVICE T sample(sd::graph::RandomGenerator *rng, sd::LongType e, sd::LongType middle,
                                           T realMean, T stddev, T ds) {
    const T two_pi = static_cast<T>(2.0f) * static_cast<T>(3.14159265358979323846);
    const T epsilon = static_cast<T>(1e-5);
    const T one = static_cast<T>(1.0f);
    const T minusTwo = static_cast<T>(-2.0f);

    const bool sinBranch = e >= middle;
    const sd::LongType pair = sinBranch ? e - middle : e;
    T r0 = rng->relativeT<T>(pair, epsilon, one);
    T r1 = rng->relativeT<T>(pair + middle, epsilon, one);
    T radius = sd::math::sd_sqrt<T, T>(minusTwo * sd::math::sd_log<T, T>(r0));
    T value = (radius * (sinBranch ? sd::math::sd_sin<T, T>(two_pi * r1) : sd::math::sd_cos<T, T>(two_pi * r1))) *
                  stddev +
              realMean;

    const sd::LongType stride = middle * 2;
    for (int k = 1; k <= kMaxRedraws && (value > realMean + ds || value < realMean - ds); k++) {
      const sd::LongType base = static_cast<sd::LongType>(2 * k) * stride + e;
      T q0 = rng->relativeT<T>(base, epsilon, one);
      T q1 = rng->relativeT<T>(base + stride, epsilon, one);
      value = (sd::math::sd_sqrt<T, T>(minusTwo * sd::math::sd_log<T, T>(q0)) *
               sd::math::sd_cos<T, T>(two_pi * q1)) *
                  stddev +
              realMean;
    }
    if (value > realMean + ds || value < realMean - ds) value = realMean;
    return value;
  }

  // No op() overload at all: every draw happens in specialOp/specialOpCuda below.
  static const bool requiresSpecial = true;

  // y, when it is not z, holds each element's mean (Java's TruncatedNormalDistribution(z, means, stddev)),
  // read through its own shape and strides; otherwise the extra argument is the mean of every element.
#ifdef __CUDACC__
  static SD_INLINE SD_DEVICE void specialOpCuda(sd::Pointer state, T const *x, sd::LongType const *xShapeBuffer,
                                                T const *y, sd::LongType const *yShapeBuffer, T *z,
                                                sd::LongType const *zShapeBuffer, T *extraArguments) {
    // Single pass, no cross-thread dependency. The former two-phase form ran
    // GaussianDistribution::specialOpCuda and then re-read z after __syncthreads(), but the
    // Gaussian pass writes element e + middle from the thread that owns pair e, which can be in
    // another block; __syncthreads() is block-local, so the fix-up pass raced those writes: it
    // could read stale contents and have an untruncated Gaussian value land after it. Here each
    // thread computes its own element through sample(), the same counter-based draw/redraw
    // schedule the CPU loop and the Vulkan lowering use.
    sd::LongType zLength = shape::length(zShapeBuffer);
    sd::graph::RandomGenerator *rng = reinterpret_cast<sd::graph::RandomGenerator *>(state);
    T mean = extraArguments[0];
    T stddev = extraArguments[1];
    T ds = sd::math::sd_abs<T, T>(stddev) * (T)2.0f;
    sd::LongType middle = zLength / 2 + (zLength % 2);

    sd::LongType zRank = shape::rank(zShapeBuffer);
    sd::LongType *zShape = shape::shapeOf(zShapeBuffer);
    sd::LongType *zStride = shape::stride(zShapeBuffer);
    sd::LongType yRank = y != nullptr ? shape::rank(yShapeBuffer) : 0;
    sd::LongType *yStride = y != nullptr ? shape::stride(yShapeBuffer) : nullptr;

    const sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const sd::LongType gridStep = static_cast<sd::LongType>(blockDim.x) * gridDim.x;

    for (sd::LongType e = tid; e < zLength; e += gridStep) {
      sd::LongType coords[SD_MAX_RANK];
      INDEX2COORDS(e, zRank, zShape, coords);
      sd::LongType zOffset;
      COORDS2INDEX(zRank, zStride, coords, zOffset);
      sd::LongType yOffset = 0;
      if (y != nullptr) COORDS2INDEX(yRank, yStride, coords, yOffset);
      T realMean = y == nullptr ? mean : y[yOffset];
      z[zOffset] = sample(rng, e, middle, realMean, stddev, ds);
    }
  }
#endif

  static inline void specialOp(sd::Pointer state, const T *x, const sd::LongType *xShapeBuffer, const T *y,
                               const sd::LongType *yShapeBuffer, T *z, const sd::LongType *zShapeBuffer,
                               T *extraArguments) {
    // Single pass through sample(), the draw/redraw schedule shared with CUDA and Vulkan. The former
    // Gaussian fill + fix-up re-evaluated pair e's cos draw for every rejected e < middle, i.e. it
    // regenerated the very value it had just rejected and collapsed ~2.3% of all samples onto
    // mean + min_positive.
    sd::LongType zLength = shape::length(zShapeBuffer);
    auto rng = reinterpret_cast<sd::graph::RandomGenerator *>(state);
    T mean = extraArguments[0];
    T stddev = extraArguments[1];
    T ds = sd::math::sd_abs<T,T>(stddev) * (T)2.0f;
    sd::LongType middle = zLength / 2 + (zLength % 2);
    int elementsPerThread = zLength / TAD_THRESHOLD;
    int _threads = sd::math::sd_max(1, elementsPerThread);
    _threads = sd::math::sd_min(_threads, sd::env_maxThreads());
    sd::LongType zRank = shape::rank(zShapeBuffer);
    sd::LongType *zShape = shape::shapeOf(zShapeBuffer);
    sd::LongType *zStride = shape::stride(zShapeBuffer);
    sd::LongType yRank = y != nullptr ? shape::rank(yShapeBuffer) : 0;
    sd::LongType *yStride = y != nullptr ? shape::stride(yShapeBuffer) : nullptr;

    auto func = PRAGMA_THREADS_FOR {
      for (auto e = start; e < stop; e++) {
        sd::LongType coords[SD_MAX_RANK];
        INDEX2COORDS(e, zRank, zShape, coords);
        sd::LongType zOffset;
        COORDS2INDEX(zRank, zStride, coords, zOffset);
        T realMean = mean;
        if (y != nullptr) {
          sd::LongType yOffset;
          COORDS2INDEX(yRank, yStride, coords, yOffset);
          realMean = y[yOffset];
        }
        z[zOffset] = sample(rng, e, middle, realMean, stddev, ds);
      }
    };

    samediff::Threads::parallel_for(func, 0, zLength, 1, _threads);
  }
};

//////////////////////////////////////////////////////////////////////
template <typename T>
class LogNormalDistribution {
 public:
  // No op() overload at all: every draw happens in specialOp/specialOpCuda below.
  static const bool requiresSpecial = true;

#ifdef __CUDACC__
  static SD_INLINE SD_DEVICE void specialOpCuda(sd::Pointer state, T const *x, sd::LongType const *xShapeBuffer,
                                                T const *y, sd::LongType const *yShapeBuffer, T *z,
                                                sd::LongType const *zShapeBuffer, T *extraArguments) {
    __shared__ T epsilon;
    __shared__ T two_pi;

    __shared__ sd::LongType zLength;
    __shared__ T mean;
    __shared__ T stddev;
    __shared__ sd::LongType step;

    __shared__ T *tZ;

    __shared__ sd::graph::RandomGenerator *rng;
    __shared__ unsigned char *cB;
    __shared__ unsigned char *dB;
    __shared__ sd::graph::RandomGenerator *devRng;
    __shared__ sd::LongType yRank;
    __shared__ sd::LongType *yShape;
    __shared__ sd::LongType *yStride;
    __shared__ sd::LongType *zShape;
    __shared__ sd::LongType *zStride;
    __shared__ sd::LongType zRank;


    if (threadIdx.x == 0) {
      extern __shared__ unsigned char shmem[];
      rng = reinterpret_cast<sd::graph::RandomGenerator *>(state);
      cB = shmem;
      devRng = reinterpret_cast<sd::graph::RandomGenerator *>(state);

      dB = reinterpret_cast<unsigned char *>(state);

      tZ = reinterpret_cast<T *>(shmem + sizeof(sd::graph::RandomGenerator));

      zLength = shape::length(zShapeBuffer);

      epsilon = static_cast<T>(1e-5);
      two_pi = static_cast<T>(2.0f) * static_cast<T>(3.14159265358979323846);

      mean = extraArguments[0];
      stddev = extraArguments[1];

      step = static_cast<sd::LongType>(blockDim.x) * gridDim.x;
      yRank = y != nullptr ? shape::rank(yShapeBuffer) : 0;
      yShape = y != nullptr ? shape::shapeOf(yShapeBuffer) : nullptr;
      yStride = y != nullptr ? shape::stride(yShapeBuffer) : nullptr;
      zRank = shape::rank(zShapeBuffer);
      zShape = shape::shapeOf(zShapeBuffer);
      zStride = shape::stride(zShapeBuffer);

    }
    __syncthreads();

    // using this loop instead of memcpy
    for (int e = threadIdx.x; e < sizeof(sd::graph::RandomGenerator); e += blockDim.x) cB[e] = dB[e];

    __syncthreads();

    const sd::LongType tid = static_cast<sd::LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

    const sd::LongType middle = zLength % 2 == 0 ? zLength / 2 : zLength / 2 + 1;

    for (sd::LongType e = tid; e < middle; e += step) {
      auto epm = e + middle;

      // we need to get random values
      T r0 = rng->relativeT<T>(e, epsilon, static_cast<T>(1.0f));
      T r1 = rng->relativeT<T>(epm, epsilon, static_cast<T>(1.0f));
      sd::LongType coords[SD_MAX_RANK];
      sd::LongType yCoords[SD_MAX_RANK];
      sd::LongType yOffset = 0;
      if (y != nullptr) {
        INDEX2COORDS(e, yRank, yShape, yCoords);
        COORDS2INDEX(yRank, yStride, yCoords, yOffset);
      }
      sd::LongType zOffset;
      INDEX2COORDS(e, zRank, zShape, coords);
      COORDS2INDEX(zRank, zStride, coords, zOffset);
      T realMean = y == nullptr ? mean : y[yOffset];
      z[zOffset] =
          sd::math::sd_exp<T, T>((sd::math::sd_sqrt<T, T>(static_cast<T>(-2.0f) * sd::math::sd_log<T, T>(r0)) *
                                  sd::math::sd_cos<T, T>(two_pi * r1)) *
                                     stddev +
                                 realMean);

      if (epm < zLength) {
        // Compute proper coordinate-based offsets for epm (not epm + offset-of-e)
        sd::LongType epmCoords[SD_MAX_RANK];
        sd::LongType yEpmOffset = 0;
        sd::LongType zEpmOffset;
        if (y != nullptr) {
          INDEX2COORDS(epm, yRank, yShape, epmCoords);
          COORDS2INDEX(yRank, yStride, epmCoords, yEpmOffset);
        }
        INDEX2COORDS(epm, zRank, zShape, epmCoords);
        COORDS2INDEX(zRank, zStride, epmCoords, zEpmOffset);
        realMean = y == nullptr ? mean : y[yEpmOffset];
        z[zEpmOffset] =
            sd::math::sd_exp<T, T>((sd::math::sd_sqrt<T, T>(static_cast<T>(-2.0f) * sd::math::sd_log<T, T>(r0)) *
                                    sd::math::sd_sin<T, T>(two_pi * r1)) *
                                       stddev +
                                   realMean);
      }
    }
  }
#endif

  static inline void specialOp(sd::Pointer state, const T *x, const sd::LongType *xShapeBuffer, const T *y,
                               const sd::LongType *yShapeBuffer, T *z, const sd::LongType *zShapeBuffer,
                               T *extraArguments) {
    const T two_pi = static_cast<T>(2.0f) * static_cast<T>(3.14159265358979323846);

    sd::LongType zLength = shape::length(zShapeBuffer);
    auto middle = zLength % 2 == 0 ? zLength / 2 : zLength / 2 + 1;

    int elementsPerThread = middle / TAD_THRESHOLD;
    int _threads = sd::math::sd_max(1, elementsPerThread);
    _threads = sd::math::sd_min(_threads, sd::env_maxThreads());

    auto rng = reinterpret_cast<sd::graph::RandomGenerator *>(state);

    const T mean = extraArguments[0];
    const T stddev = extraArguments[1];
    const T epsilon = static_cast<T>(1e-5);

    sd::LongType zRank = shape::rank(zShapeBuffer);
    sd::LongType *zShape = shape::shapeOf(zShapeBuffer);
    sd::LongType *zStride = shape::stride(zShapeBuffer);
    sd::LongType yRank = y != nullptr ? shape::rank(yShapeBuffer) : 0;
    sd::LongType *yStride = y != nullptr ? shape::stride(yShapeBuffer) : nullptr;

    auto func = PRAGMA_THREADS_FOR {
      for (auto e = start; e < stop; e++) {
        sd::LongType coords[SD_MAX_RANK];
        INDEX2COORDS(e, zRank, zShape, coords);
        sd::LongType zOffset;
        COORDS2INDEX(zRank, zStride, coords, zOffset);
        auto epm = e + middle;

        // we need to get random values
        T r0 = rng->relativeT<T>(e, epsilon, static_cast<T>(1.0f));
        T r1 = rng->relativeT<T>(epm, epsilon, static_cast<T>(1.0f));

        sd::LongType yOffset = 0;
        if (y != nullptr) COORDS2INDEX(yRank, yStride, coords, yOffset);
        T realMean = y == nullptr ? mean : y[yOffset];

        z[zOffset] =
            sd::math::sd_exp<T, T>((sd::math::sd_sqrt<T, T>(static_cast<T>(-2.0f) * sd::math::sd_log<T, T>(r0)) *
                                    sd::math::sd_cos<T, T>(two_pi * r1)) *
                                   stddev +
                                   realMean);

        if (epm < zLength) {
          INDEX2COORDS(epm,zRank, zShape, coords);
          COORDS2INDEX(zRank, zStride, coords, zOffset);
          if (y != nullptr) COORDS2INDEX(yRank, yStride, coords, yOffset);
          realMean = y == nullptr ? mean : y[yOffset];
          z[zOffset] =
              sd::math::sd_exp<T, T>((sd::math::sd_sqrt<T, T>(static_cast<T>(-2.0f) * sd::math::sd_log<T, T>(r0)) *
                                      sd::math::sd_sin<T, T>(two_pi * r1)) *
                                     stddev +
                                     realMean);
        }
      }
    };

    samediff::Threads::parallel_for(func, 0, middle, 1, _threads);
  }
};

}  // namespace randomOps

#endif  // LIBND4J_SPECIAL_RANDOM_OPS_H