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
// @author raver119@gmail.com
//

#ifndef LIBND4J_RANDOM_OPS_H
#define LIBND4J_RANDOM_OPS_H
#include <type_traits>
#include <utility>

#include <array/DataTypeUtils.h>
#include <graph/RandomGenerator.h>
#include <helpers/helper_generator.h>
#include <ops/declarable/helpers/random_samplers.h>

namespace randomOps {

// Every legacy random op class below declares ONLY the op() overload(s) it actually
// implements (no-operand "idx" form, one-operand "X" form, two-operand "XY" form) plus,
// for the specialOp family in special_random_ops.h, requiresSpecial/specialOp/specialOpCuda.
// There is no longer a universal fallback body: the CPU loop (loops/cpu/random.hpp) and the
// CUDA device template (loops/cuda/random_impl_gen.h) select which overload to call at
// compile time with the detection traits below (if constexpr), so an op class that does not
// implement a given arity never has that arity's op() call instantiated for it -- there is no
// runtime sentinel path. The host entry points (NativeOpExecutioner::execRandom on CPU/CUDA,
// matching Vulkan's own executeRandom) are responsible for refusing a caller's operand set
// against kernelspec::describeRandomGenerationOperands BEFORE ever reaching these templates,
// so the "else" branch of each if constexpr below is unreachable in a correct caller and is
// therefore not instantiated rather than given a dead-but-compiled body.
namespace traits {

template <typename OpClass, typename T, typename = void>
struct HasOpIdx : std::false_type {};
template <typename OpClass, typename T>
struct HasOpIdx<OpClass, T,
                decltype((void)OpClass::op(std::declval<sd::LongType>(), std::declval<sd::LongType>(),
                                           std::declval<sd::graph::RandomGenerator *>(), std::declval<T *>()))>
    : std::true_type {};
template <typename OpClass, typename T>
constexpr bool HasOpIdx_v = HasOpIdx<OpClass, T>::value;

template <typename OpClass, typename T, typename = void>
struct HasOpX : std::false_type {};
template <typename OpClass, typename T>
struct HasOpX<OpClass, T,
             decltype((void)OpClass::op(std::declval<T>(), std::declval<sd::LongType>(), std::declval<sd::LongType>(),
                                        std::declval<sd::graph::RandomGenerator *>(), std::declval<T *>()))>
    : std::true_type {};
template <typename OpClass, typename T>
constexpr bool HasOpX_v = HasOpX<OpClass, T>::value;

template <typename OpClass, typename T, typename = void>
struct HasOpXY : std::false_type {};
template <typename OpClass, typename T>
struct HasOpXY<OpClass, T,
               decltype((void)OpClass::op(std::declval<T>(), std::declval<T>(), std::declval<sd::LongType>(),
                                          std::declval<sd::LongType>(), std::declval<sd::graph::RandomGenerator *>(),
                                          std::declval<T *>()))>
    : std::true_type {};
template <typename OpClass, typename T>
constexpr bool HasOpXY_v = HasOpXY<OpClass, T>::value;

}  // namespace traits

/**
 * This Op merges two arrays per-element, if probability meets threshold
 */
template <typename T>
class ProbablisticMerge {
 public:
  static const bool requiresSpecial = false;

  // Only the two-operand (x and y) form is implemented: a merge genuinely needs both arrays,
  // so kernelspec::describeRandomGenerationOperands(ProbablisticMerge) requires both and the
  // host entry point refuses any call missing either before this op is ever reached.
  static SD_INLINE SD_HOST_DEVICE T
      op(T valueX, T valueY, sd::LongType idx, sd::LongType length, sd::graph::RandomGenerator *helper,
         T *extraParams) {
    T threshold = extraParams[0];
    T randVal = helper->relativeT<T>(idx);

    return randVal <= threshold ? valueY : valueX;
  }
};

/**
 * This Op produces random values within specified boundaries. Disribution is uniform
 */
template <typename T>
class UniformDistribution {
 public:
  static const bool requiresSpecial = false;

  // No-operand (idx) form only: a uniform draw needs no input tensor, only its [from, to) bounds.
  static SD_INLINE SD_HOST_DEVICE T
      op(sd::LongType idx, sd::LongType length, sd::graph::RandomGenerator *helper, T *extraParams) {
    return helper->relativeT<T>(idx, extraParams[0], extraParams[1]);
  }
};

/**
 * This op produces single bernoulli trial
 */
template <typename T>
class BernoulliDistribution {
 public:
  static const bool requiresSpecial = false;

  // Both the no-operand (scalar p) and one-operand (per-element p via x) forms are implemented;
  // x is optional.
  static SD_INLINE SD_HOST_DEVICE T
      op(sd::LongType idx, sd::LongType length, sd::graph::RandomGenerator *helper, T *extraParams) {
    return extraParams[0] >= helper->relativeT<T>(idx) ? (T)1.0f : (T)0.0f;
  }

  static SD_INLINE SD_HOST_DEVICE T op(T valueX, sd::LongType idx, sd::LongType length,
                                       sd::graph::RandomGenerator *helper, T *extraParams) {
    return valueX >= helper->relativeT<T>(idx) ? (T)1.0f : (T)0.0f;
  }
};

/**
 * This op produces single bernoulli trial
 */
template <typename T>
class ExponentialDistribution {
 public:
  static const bool requiresSpecial = false;

  // Both the no-operand and one-operand (x) forms are implemented; x is optional.
  static SD_INLINE SD_HOST_DEVICE T
      op(sd::LongType idx, sd::LongType length, sd::graph::RandomGenerator *helper, T *extraParams) {
    T lambda = extraParams[0];
    T x = helper->relativeT<T>(idx, sd::DataTypeUtils::min_positive<T>(),
                               T(1.f) - sd::DataTypeUtils::template min_positive<T>());  // x from (0, 1) without bounds
    T xVal = -sd::math::sd_log<T, T>(x);

    return xVal <= (T)0.f ? (T)0.f : xVal / lambda;  // pow<T, T, T>((T) M_E, -(lambda * x));
  }

  static SD_INLINE SD_HOST_DEVICE T op(T valueX, sd::LongType idx, sd::LongType length,
                                       sd::graph::RandomGenerator *helper, T *extraParams) {
    T lambda = extraParams[0];
    return valueX <= (T)0.f ? (T)0.f : (T)(valueX / lambda);  // 1.f - sd::math::sd_exp<T,T>(-lambda * valueX); //pow<T, T, T>((T) M_E, -(lambda * valueX));
  }
};

/**
 * Counter-based Poisson and Gamma samplers: the single definition behind legacy random ops 15
 * (PoissonDistribution) and 16 (GammaDistribution) on the CPU loop and the CUDA kernel (both call
 * op() below), mirrored operation for operation by the Vulkan lowering (VulkanOpLowerings.cpp,
 * RANDOM_GENERIC ops 15/16) and by the Java mirror CounterSamplingMirror (platform-tests, used by
 * PoissonGammaStreamTest and VulkanF64MathExpansionTest). Change all of them together.
 *
 * These replace the former "samplers", which drew x uniformly from [-max/10, max/10] and returned
 * igammac(floor(x), lambda) / igamma(alpha, beta * x): with |x| ~ 1e37 those are 0 for x <= 0 and
 * ~1 otherwise, so the output was a fair coin in {0, 1} whatever lambda/alpha/beta were (mean ~0.5,
 * never lambda or alpha / beta).
 *
 * Draws: element e of an n-element output takes its j-th uniform from counter j * n + e (only the
 * low 32 bits of a counter reach the generator, so the i32 counters of the Vulkan lowering wrap to
 * the same values). Every uniform is the open uniform relativeT<float>(c) + 2^-24, exactly
 * representable in float and double and strictly inside (0, 1). Math runs in double for double
 * outputs and in float for every other output type (float, half, bfloat16, integers), so half
 * types round once on the way out.
 */
struct CounterSampling {
  // Poisson: Knuth's product method for lambda < 10, Hoermann's PTRS above it.
  static constexpr int kPoissonKnuthDraws = 64;
  static constexpr int kPoissonPtrsAttempts = 32;
  // Gamma: Marsaglia-Tsang attempts; the alpha < 1 boost draws from counter 3 * attempts * n + e.
  static constexpr int kGammaAttempts = 16;

  template <typename C>
  static SD_INLINE SD_HOST_DEVICE C openUniform(sd::graph::RandomGenerator *rng, sd::LongType counter) {
    return static_cast<C>(rng->relativeT<float>(counter)) + static_cast<C>(5.9604644775390625e-08);  // 2^-24
  }

  // log1p(d) via Goldberg's log(w) * d / (w - 1), w = 1 + d: a few ulp given an accurate log.
  template <typename C>
  static SD_INLINE SD_HOST_DEVICE C log1pOf(C d) {
    const C w = static_cast<C>(1) + d;
    if (w == static_cast<C>(1)) return d;
    return sd::math::sd_log<C, C>(w) * (d / (w - static_cast<C>(1)));
  }

  // log(k!) for integer-valued 0 <= k < 10.
  template <typename C>
  static SD_INLINE SD_HOST_DEVICE C logFactorialSmall(C k) {
    switch (static_cast<int>(k)) {
      case 2: return static_cast<C>(0.69314718055994530942);
      case 3: return static_cast<C>(1.79175946922805500081);
      case 4: return static_cast<C>(3.17805383034794561964);
      case 5: return static_cast<C>(4.78749174278204599425);
      case 6: return static_cast<C>(6.57925121201010099506);
      case 7: return static_cast<C>(8.52516136106541430017);
      case 8: return static_cast<C>(10.6046029027452502284);
      case 9: return static_cast<C>(12.8018274800814696112);
      default: return static_cast<C>(0);
    }
  }

  /**
   * PTRS log-acceptance bound -lambda + k log(lambda) - log(k!) for integer-valued k >= 0. For k >= 10
   * log(k!) = lgamma(x0), x0 = k + 1, is numpy's random_loggam Stirling series, and the bound is
   * rearranged to k * log1p((lambda - x0) / x0) + (x0 - lambda) - log(x0) / 2 - log(2 pi) / 2 - s / x0
   * so the O(lambda log lambda) terms cancel analytically rather than in floating point.
   */
  template <typename C>
  static SD_INLINE SD_HOST_DEVICE C poissonLogBound(C k, C lambda, C logLambda) {
    if (k < static_cast<C>(10)) return -lambda + k * logLambda - logFactorialSmall<C>(k);
    const C x0 = k + static_cast<C>(1);
    const C x2 = static_cast<C>(1) / (x0 * x0);
    C series = static_cast<C>(-1.39243221690590e+00);
    series = series * x2 + static_cast<C>(1.796443723688307e-01);
    series = series * x2 + static_cast<C>(-2.955065359477124e-02);
    series = series * x2 + static_cast<C>(6.410256410256410e-03);
    series = series * x2 + static_cast<C>(-1.917526917526918e-03);
    series = series * x2 + static_cast<C>(8.417508417508418e-04);
    series = series * x2 + static_cast<C>(-5.952380952380952e-04);
    series = series * x2 + static_cast<C>(7.936507936507937e-04);
    series = series * x2 + static_cast<C>(-2.777777777777778e-03);
    series = series * x2 + static_cast<C>(8.333333333333333e-02);
    return k * log1pOf<C>((lambda - x0) / x0) + (x0 - lambda) -
           static_cast<C>(0.5) * sd::math::sd_log<C, C>(x0) - static_cast<C>(0.91893853320467274178) - series / x0;
  }

  /**
   * Poisson(lambda) for element e of n. lambda <= 0 or NaN gives 0.
   * lambda < 10: Knuth. Draw j = 0..63 multiplies the running product by u(j * n + e); the result is
   * the number of products still above exp(-lambda) before the first one that is not (63 draws for
   * lambda just under 10 have tail probability < 1e-30).
   * lambda >= 10: PTRS (Hoermann 1993, numpy's random_poisson_ptrs). Attempt k = 0..31 reads
   * U = u(2k * n + e) - 0.5 and V = u((2k + 1) * n + e); if every attempt rejects (probability far
   * below 1e-20) the result is floor(lambda).
   */
  template <typename C>
  static SD_INLINE SD_HOST_DEVICE C poissonSample(sd::graph::RandomGenerator *rng, sd::LongType e, sd::LongType n,
                                                  C lambda) {
    if (!(lambda > static_cast<C>(0))) return static_cast<C>(0);
    if (lambda < static_cast<C>(10)) {
      const C limit = sd::math::sd_exp_unclamped<C, C>(-lambda);
      C product = static_cast<C>(1);
      C count = static_cast<C>(0);
      for (int j = 0; j < kPoissonKnuthDraws; j++) {
        product = product * openUniform<C>(rng, static_cast<sd::LongType>(j) * n + e);
        if (!(product > limit)) break;
        count = count + static_cast<C>(1);
      }
      return count;
    }
    const C slam = sd::math::sd_sqrt<C, C>(lambda);
    const C logLambda = sd::math::sd_log<C, C>(lambda);
    const C b = static_cast<C>(0.931) + static_cast<C>(2.53) * slam;
    const C a = static_cast<C>(-0.059) + static_cast<C>(0.02483) * b;
    const C twoA = static_cast<C>(2) * a;
    const C logInvAlpha =
        sd::math::sd_log<C, C>(static_cast<C>(1.1239) + static_cast<C>(1.1328) / (b - static_cast<C>(3.4)));
    const C vr = static_cast<C>(0.9277) - static_cast<C>(3.6224) / (b - static_cast<C>(2));
    for (int k = 0; k < kPoissonPtrsAttempts; k++) {
      const sd::LongType base = static_cast<sd::LongType>(2 * k) * n + e;
      const C U = openUniform<C>(rng, base) - static_cast<C>(0.5);
      const C V = openUniform<C>(rng, base + n);
      const C us = static_cast<C>(0.5) - sd::math::sd_abs<C, C>(U);
      const C kk = sd::math::sd_floor<C, C>((twoA / us + b) * U + lambda + static_cast<C>(0.43));
      if (us >= static_cast<C>(0.07) && V <= vr) return kk;
      if (kk < static_cast<C>(0) || (us < static_cast<C>(0.013) && V > us)) continue;
      if (sd::math::sd_log<C, C>(V) + logInvAlpha - sd::math::sd_log<C, C>(a / (us * us) + b) <=
          poissonLogBound<C>(kk, lambda, logLambda))
        return kk;
    }
    return sd::math::sd_floor<C, C>(lambda);
  }

  /**
   * Gamma(alpha, rate beta) for element e of n (mean alpha / beta, variance alpha / beta^2, the
   * distribution whose CDF is the igamma(alpha, beta * x) the former op returned). alpha <= 0 or NaN
   * gives 0; beta <= 0 or NaN gives NaN. Marsaglia-Tsang on a = alpha (alpha >= 1) or a = alpha + 1
   * (alpha < 1): d = a - 1/3, c = 1 / sqrt(9d). Attempt k = 0..15 reads r0 = u(3k * n + e),
   * r1 = u((3k + 1) * n + e), u = u((3k + 2) * n + e); the normal is sqrt(-2 log r0) cos(2 pi r1),
   * v = (1 + c * normal)^3 must be positive, and the draw is accepted when
   * u < 1 - 0.0331 normal^4 or log u < normal^2 / 2 + d (1 - v + log v). If every attempt rejects
   * (probability far below 1e-20) the value is d. For alpha < 1 the value is multiplied by
   * exp(log(u(48 * n + e)) / alpha). The result is divided by beta.
   */
  template <typename C>
  static SD_INLINE SD_HOST_DEVICE C gammaSample(sd::graph::RandomGenerator *rng, sd::LongType e, sd::LongType n,
                                                C alpha, C beta) {
    if (!(beta > static_cast<C>(0))) return sd::DataTypeUtils::nanOrZero<C>();
    if (!(alpha > static_cast<C>(0))) return static_cast<C>(0);
    const bool boost = alpha < static_cast<C>(1);
    const C shape = boost ? alpha + static_cast<C>(1) : alpha;
    const C d = shape - static_cast<C>(1) / static_cast<C>(3);
    const C c = static_cast<C>(1) / sd::math::sd_sqrt<C, C>(static_cast<C>(9) * d);
    const C twoPi = static_cast<C>(6.283185307179586);
    C value = d;
    for (int k = 0; k < kGammaAttempts; k++) {
      const sd::LongType base = static_cast<sd::LongType>(3 * k) * n + e;
      const C r0 = openUniform<C>(rng, base);
      const C r1 = openUniform<C>(rng, base + n);
      const C u = openUniform<C>(rng, base + 2 * n);
      const C normal = sd::math::sd_sqrt<C, C>(static_cast<C>(-2) * sd::math::sd_log<C, C>(r0)) *
                       sd::math::sd_cos<C, C>(twoPi * r1);
      const C root = static_cast<C>(1) + c * normal;
      if (!(root > static_cast<C>(0))) continue;
      const C v = root * root * root;
      const C n2 = normal * normal;
      if (u < static_cast<C>(1) - static_cast<C>(0.0331) * (n2 * n2) ||
          sd::math::sd_log<C, C>(u) <
              static_cast<C>(0.5) * n2 + d * ((static_cast<C>(1) - v) + sd::math::sd_log<C, C>(v))) {
        value = d * v;
        break;
      }
    }
    if (boost) {
      const C ub = openUniform<C>(rng, static_cast<sd::LongType>(3 * kGammaAttempts) * n + e);
      value = value * sd::math::sd_exp_unclamped<C, C>(sd::math::sd_log<C, C>(ub) / alpha);
    }
    return value / beta;
  }
};

/**
 * Poisson(lambda) samples. lambda is extraParams[0], or x[e] per element when an input array is given
 * (as BernoulliDistribution takes p). See CounterSampling::poissonSample for the exact draw schedule.
 */
template <typename T>
class PoissonDistribution {
 public:
  using C = sd::ops::helpers::RandomComputeT<T>;

  static const bool requiresSpecial = false;

  // Both the no-operand and one-operand (x) forms are implemented; x is optional.
  static SD_INLINE SD_HOST_DEVICE T
      op(sd::LongType idx, sd::LongType length, sd::graph::RandomGenerator *helper, T *extraParams) {
    return static_cast<T>(CounterSampling::poissonSample<C>(helper, idx, length, static_cast<C>(extraParams[0])));
  }

  static SD_INLINE SD_HOST_DEVICE T op(T valueX, sd::LongType idx, sd::LongType length,
                                       sd::graph::RandomGenerator *helper, T *extraParams) {
    return static_cast<T>(CounterSampling::poissonSample<C>(helper, idx, length, static_cast<C>(valueX)));
  }
};

/**
 * Gamma(alpha, rate beta) samples. alpha is extraParams[0], or x[e] per element when an input array is
 * given; beta is extraParams[1]. A third overload takes alpha from x and beta from y element-wise. See
 * CounterSampling::gammaSample for the exact draw schedule.
 */
template <typename T>
class GammaDistribution {
 public:
  using C = sd::ops::helpers::RandomComputeT<T>;

  static const bool requiresSpecial = false;

  // All three forms (no-operand, one-operand x, two-operand x+y) are implemented; x and y are
  // each independently optional.
  static SD_INLINE SD_HOST_DEVICE T
      op(sd::LongType idx, sd::LongType length, sd::graph::RandomGenerator *helper, T *extraParams) {
    return static_cast<T>(CounterSampling::gammaSample<C>(helper, idx, length, static_cast<C>(extraParams[0]),
                                                    static_cast<C>(extraParams[1])));
  }

  static SD_INLINE SD_HOST_DEVICE T op(T valueX, sd::LongType idx, sd::LongType length,
                                       sd::graph::RandomGenerator *helper, T *extraParams) {
    return static_cast<T>(CounterSampling::gammaSample<C>(helper, idx, length, static_cast<C>(valueX),
                                                    static_cast<C>(extraParams[1])));
  }

  static SD_INLINE SD_HOST_DEVICE T op(T valueX, T valueY, sd::LongType idx, sd::LongType length,
                                       sd::graph::RandomGenerator *helper, T *extraParams) {
    return static_cast<T>(CounterSampling::gammaSample<C>(helper, idx, length, static_cast<C>(valueX),
                                                    static_cast<C>(valueY)));
  }
};

/**
 * Basic DropOut/DropConnect Op
 */
template <typename T>
class DropOut {
 public:
  static const bool requiresSpecial = false;

  // One-operand (x) form only: DropOut cannot run without an input to drop from.
  // kernelspec::describeRandomGenerationOperands(DropOut) requires x and the host entry point
  // refuses any call missing it before this op is ever reached.
  //
  // please note: prob is chance to retain original value
  static SD_INLINE SD_HOST_DEVICE T
      op(T valueX, sd::LongType idx, sd::LongType length, sd::graph::RandomGenerator *helper, T *extraParams) {
    T randVal = helper->relativeT<T>(idx);
    return randVal >= extraParams[0] ? (T)0.0f : valueX;
  }
};

template <typename T>
class AlphaDropOut {
 public:
  static const bool requiresSpecial = false;

  // One-operand (x) form only: AlphaDropOut cannot run without an input to drop from.
  // kernelspec::describeRandomGenerationOperands(AlphaDropOut) requires x and the host entry
  // point refuses any call missing it before this op is ever reached.
  //
  // please note: prob is chance to retain original value
  static SD_INLINE SD_HOST_DEVICE T
      op(T valueX, sd::LongType idx, sd::LongType length, sd::graph::RandomGenerator *helper, T *extraParams) {
    T randVal = helper->relativeT<T>(idx);
    // extraParams[0] == p
    // [1] = a
    // [2] = b
    // [3] = alphaPrime
    return randVal >= extraParams[0] ? (T)extraParams[1] * extraParams[3] + extraParams[2]
                                     : extraParams[1] * valueX + extraParams[2];
  }
};

/**
 * Inverted DropOut implementation, used in DL4j
 */
template <typename T>
class DropOutInverted {
 public:
  static const bool requiresSpecial = false;

  // One-operand (x) form only: DropOutInverted cannot run without an input to drop from.
  // kernelspec::describeRandomGenerationOperands(DropOutInverted) requires x and the host
  // entry point refuses any call missing it before this op is ever reached.
  //
  // please note: prob is chance to retain original value
  static SD_INLINE SD_HOST_DEVICE T
      op(T valueX, sd::LongType idx, sd::LongType length, sd::graph::RandomGenerator *helper, T *extraParams) {
    T prob = extraParams[0];
    T randVal = helper->relativeT<T>(idx);
    return randVal >= prob ? (T)0.0f : valueX / prob;
  }
};

template <typename T>
class Linspace {
 public:
  static const bool requiresSpecial = false;

  // No-operand (idx) form only: Linspace is deterministic and never reads x or y.
  static SD_INLINE SD_HOST_DEVICE T
      op(sd::LongType idx, sd::LongType length, sd::graph::RandomGenerator *helper, T *extraParams) {
    T from = extraParams[0];
    T to = extraParams[1];
    T step = extraParams[2];

    if (step == static_cast<T>(0.0f)) {
      step = (T)idx / ((T)length - (T)1.0f);
      return from * ((T)1.0f - step) + step * to;
    }
    return from + (idx * step);
  }
};

template <typename T>
class ExponentialDistributionInv {  // inverse exponential distribution
 public:
  static const bool requiresSpecial = false;

  // Both the no-operand and one-operand (x) forms are implemented; x is optional.
  static SD_INLINE SD_HOST_DEVICE T
      op(sd::LongType idx, sd::LongType length, sd::graph::RandomGenerator *helper, T *extraParams) {
    // For integer types, we need to use float for intermediate calculations
    // since exponential distribution requires floating point math
    if constexpr (std::is_integral<T>::value && !std::is_same<bool, T>::value) {
      float lambdaFloat = 1.0f;  // Default lambda for integer types
      if (extraParams != nullptr && sizeof(T) >= sizeof(float)) {
        lambdaFloat = static_cast<float>(extraParams[0]);
      }
      if (lambdaFloat == 0.0f) lambdaFloat = 1.0f;  // Avoid division by zero
      
      // Get a float random value in (0, 1)
      float x = helper->relativeT<float>(idx);
      // Ensure x is in the valid range for log
      if (x <= 0.0f) x = sd::DataTypeUtils::min_positive<float>();
      if (x >= 1.0f) x = 1.0f - sd::DataTypeUtils::min_positive<float>();
      
      float result = -sd::math::sd_log<float, float>(1.0f - x) / lambdaFloat;
      
      // Scale the result to fit in the integer type's range
      // Map [0, inf) to [0, max(T)]
      if (result < 0.0f) result = 0.0f;
      float maxVal = static_cast<float>(sd::DataTypeUtils::max<T>());
      if (result > maxVal) result = maxVal;
      
      return static_cast<T>(result);
    } else if constexpr (std::is_same<bool, T>::value) {
      // For bool type, use float intermediate and return based on threshold
      float x = helper->relativeT<float>(idx);
      if (x <= 0.0f) x = sd::DataTypeUtils::min_positive<float>();
      if (x >= 1.0f) x = 1.0f - sd::DataTypeUtils::min_positive<float>();
      
      float result = -sd::math::sd_log<float, float>(1.0f - x);
      // For bool, return true if result > 0.5, false otherwise
      return result > 0.5f;
    } else if constexpr (std::is_same<float16, T>::value || std::is_same<bfloat16, T>::value) {
      // For half precision types, use float for calculation
      float lambda = extraParams != nullptr ? static_cast<float>(extraParams[0]) : 1.0f;
      if (lambda == 0.0f) lambda = 1.0f;
      
      float x = helper->relativeT<float>(idx);
      if (x <= 0.0f) x = sd::DataTypeUtils::min_positive<float>();
      if (x >= 1.0f) x = 1.0f - sd::DataTypeUtils::min_positive<float>();
      
      float result = -sd::math::sd_log<float, float>(1.0f - x) / lambda;
      return static_cast<T>(result);
    } else {
      // For floating point types (float, double), use the original implementation
      T lambda = extraParams[0];
      if (lambda == static_cast<T>(0)) lambda = static_cast<T>(1);  // Avoid division by zero
      
      T x = helper->relativeT<T>(idx, 
                                  sd::DataTypeUtils::min_positive<T>(),
                                  static_cast<T>(1) - sd::DataTypeUtils::min_positive<T>());
      return -sd::math::sd_log<T, T>(static_cast<T>(1) - x) / lambda;
    }
  }
  
  static SD_INLINE SD_HOST_DEVICE T op(T valueX, sd::LongType idx, sd::LongType length,
                                       sd::graph::RandomGenerator *helper, T *extraParams) {
    if constexpr (std::is_integral<T>::value && !std::is_same<bool, T>::value) {
      float lambdaFloat = 1.0f;
      if (extraParams != nullptr && sizeof(T) >= sizeof(float)) {
        lambdaFloat = static_cast<float>(extraParams[0]);
      }
      if (lambdaFloat == 0.0f) lambdaFloat = 1.0f;
      
      float floatValueX = static_cast<float>(valueX) / static_cast<float>(sd::DataTypeUtils::max<T>());
      // Ensure value is in valid range
      if (floatValueX <= 0.0f) floatValueX = sd::DataTypeUtils::min_positive<float>();
      if (floatValueX >= 1.0f) floatValueX = 1.0f - sd::DataTypeUtils::min_positive<float>();
      
      float result = -sd::math::sd_log<float, float>(1.0f - floatValueX) / lambdaFloat;
      
      if (result < 0.0f) result = 0.0f;
      float maxVal = static_cast<float>(sd::DataTypeUtils::max<T>());
      if (result > maxVal) result = maxVal;
      
      return static_cast<T>(result);
    } else if constexpr (std::is_same<bool, T>::value) {
      float floatValueX = valueX ? 1.0f : 0.0f;
      if (floatValueX <= 0.0f) floatValueX = sd::DataTypeUtils::min_positive<float>();
      if (floatValueX >= 1.0f) floatValueX = 1.0f - sd::DataTypeUtils::min_positive<float>();
      
      float result = -sd::math::sd_log<float, float>(1.0f - floatValueX);
      return result > 0.5f;
    } else if constexpr (std::is_same<float16, T>::value || std::is_same<bfloat16, T>::value) {
      float lambda = extraParams != nullptr ? static_cast<float>(extraParams[0]) : 1.0f;
      if (lambda == 0.0f) lambda = 1.0f;
      
      float floatValueX = static_cast<float>(valueX);
      if (floatValueX <= 0.0f) floatValueX = sd::DataTypeUtils::min_positive<float>();
      if (floatValueX >= 1.0f) floatValueX = 1.0f - sd::DataTypeUtils::min_positive<float>();
      
      float result = -sd::math::sd_log<float, float>(1.0f - floatValueX) / lambda;
      return static_cast<T>(result);
    } else {
      T lambda = extraParams[0];
      if (lambda == static_cast<T>(0)) lambda = static_cast<T>(1);
      return -sd::math::sd_log<T, T>(static_cast<T>(1) - valueX) / lambda;
    }
  }
};
}  // namespace randomOps

#endif  // LIBND4J_RANDOM_OPS_H