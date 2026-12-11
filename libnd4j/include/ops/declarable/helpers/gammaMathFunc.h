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
// @author Yurii Shyrma (iuriish@yahoo.com)
//

#ifndef LIBND4J_GAMMAMATHFUNC_H
#define LIBND4J_GAMMAMATHFUNC_H
#include <math/KernelMathConstants.h>
#include <ops/declarable/helpers/helpers.h>
#include <ops/declarable/helpers/zeta.h>
#include <ops/op_types.h>

#include "array/NDArray.h"

namespace sd {
namespace ops {
namespace helpers {

// calculate the digamma function for each element for array
SD_LIB_HIDDEN void diGamma(LaunchContext* context, NDArray& x, NDArray& z);

// calculate the polygamma function
SD_LIB_HIDDEN void polyGamma(LaunchContext* context, NDArray& n, NDArray& x, NDArray& z);

// calculate the digamma function for one element
// implementation is based on serial representation written in terms of the Hurwitz zeta function as polygamma =
// (-1)^{n+1} * n! * zeta(n+1, x)
//
// Computed in AccT (simdOps::AggregateType<T>::type: float for float16/bfloat16, T itself for
// float/double) rather than in T's own storage width. This function recurses on itself many
// times (the x<5 recurrence walks up to 5 levels, the x<=0 reflection adds one more), and
// templating every local on T directly means every recursion level rounds its intermediate
// result down to T's mantissa (10 bits for float16, 7 for bfloat16) before feeding it back into
// the next level -- many roundings, compounding error far beyond a single-rounding-at-store
// implementation. Every step, the reflection's pi * x, pi / tan and difference included, evaluates
// in AccT, which is the compute type of the KernelExpr NATIVE_FLOAT contract the shared composed
// graph (KernelExprMath.cpp, composeDigammaCore and its helpers) runs under -- so that graph
// declares no node precision of its own, and every lane composes the same arithmetic.
// Exact range-reduced cot(pi * x) in AccT, mirroring sinPiReduced / composeCotPiReduced:
// reduces x = n/2 + r with |r| <= 1/4 so |pi * r| <= pi/4 and exact half-integers
// return exact -0.0 with no cancellation. For |x| >= 2^52 (or +-inf/NaN), returns x - x (NaN).
template <typename AccT>
SD_HOST_DEVICE AccT cotPiReduced(AccT x) {
  if (!(math::sd_abs<AccT, AccT>(x) < static_cast<AccT>(4503599627370496.0))) return x - x;
  const AccT n = math::sd_rint<AccT, AccT>(x * static_cast<AccT>(2.0));
  const AccT r = x - n * static_cast<AccT>(0.5);
  const AccT quadrant = n - math::sd_floor<AccT, AccT>(n * static_cast<AccT>(0.25)) * static_cast<AccT>(4.0);
  const AccT angle = r * static_cast<AccT>(math::kernel::kPi);
  const AccT sinA = math::sd_sin<AccT, AccT>(angle);
  const AccT cosA = math::sd_cos<AccT, AccT>(angle);
  return (quadrant == static_cast<AccT>(0.0) || quadrant == static_cast<AccT>(2.0)) ? (cosA / sinA) : (-sinA / cosA);
}

template <typename AccT>
SD_HOST_DEVICE AccT diGammaScalarAcc(AccT x) {
  if (x <= 0) {
    if (math::sd_isfin<AccT>(x) && x == math::sd_floor<AccT, AccT>(x))
      return DataTypeUtils::infinityOrMax<AccT>();
    // reflection formula psi(1-x) = psi(x) + pi*cot(pi*x), with exact range reduction
    const AccT pi = static_cast<AccT>(math::kernel::kPi);
    return diGammaScalarAcc<AccT>(static_cast<AccT>(1) - x) - pi * cotPiReduced<AccT>(x);
  }

  constexpr AccT kInt32SafeBound = static_cast<AccT>(2000000000.0);
  const int xInt = (x < kInt32SafeBound) ? static_cast<int>(x) : 0;

  // positive integer
  if (x == xInt &&
      xInt <= 20) {
    AccT result = static_cast<AccT>(math::kernel::kNegativeEulerGamma);
    for (LongType i = 1; i <= xInt - 1; ++i) {
      result += static_cast<AccT>(1) / i;
    }
    return result;
  }

  // positive half-integer
  if (x - xInt == 0.5 && xInt <= 20) {
    AccT result = static_cast<AccT>(math::kernel::kNegativeEulerGamma -
                                    static_cast<AccT>(2) * math::sd_log<AccT, AccT>(static_cast<AccT>(2)));
    for (LongType i = 1; i <= xInt; ++i) {
      result += static_cast<AccT>(2) / (2 * i - 1);
    }
    return result;
  }

  // positive, smaller than 10: shift up via psi(x) = psi(x+1) - 1/x so the
  // 7-term Bernoulli asymptotic series reaches full binary64 accuracy (~1e-16).
  // Evaluate right-to-left to match composeDigammaPositive bit for bit.
  AccT shiftedXs[10];
  int steps = 0;
  while (x < static_cast<AccT>(10) && steps < 10) {
    shiftedXs[steps++] = x;
    x = x + static_cast<AccT>(1);
  }

  AccT result;
  if (x >= (sizeof(AccT) > 4 ? static_cast<AccT>(1.e16) : static_cast<AccT>(1.e8))) {
    result = math::sd_log<AccT, AccT>(x);
  } else {
    constexpr auto coeffs = math::kernel::digammaCoefficients<AccT>();
    const AccT x2Inv = static_cast<AccT>(1) / (x * x);
    AccT poly = static_cast<AccT>(0);
    for (int i = 6; i >= 0; --i) poly = (poly + coeffs[i]) * x2Inv;
    result = poly + math::sd_log<AccT, AccT>(x) - static_cast<AccT>(0.5) / x;
  }

  for (int i = steps - 1; i >= 0; --i) {
    result = result - static_cast<AccT>(1) / shiftedXs[i];
  }
  return result;
}

template <typename T>
SD_HOST_DEVICE T diGammaScalar(T x) {
  return static_cast<T>(diGammaScalarAcc<double>(static_cast<double>(x)));
}

// polygamma(n, x) = (-1)^(n+1) * n! * zeta(n+1, x) for an integer order n >= 1, digamma for n == 0,
// NaN for a fractional order (the op validates n >= 0 and x > 0). The one scalar both the CPU and
// CUDA helpers evaluate, in AccT for the same reason as diGammaScalar: in float16/bfloat16 the
// Euler-Maclaurin coefficients and n! leave the storage range and the zeta tail turns into NaN.
// The composed graph (KernelExprMath.cpp, composePolygamma) carries the same three arms.
template <typename T>
SD_HOST_DEVICE T polyGammaScalar(T order, T x) {
  using AccT = typename simdOps::AggregateType<T>::type;
  const AccT n = static_cast<AccT>(order);
  const AccT xAcc = static_cast<AccT>(x);
  // the order test runs in AccT like the rest; AccT's NaN narrows to T's canonical NaN
  if (n != math::sd_floor<AccT, AccT>(n)) return static_cast<T>(DataTypeUtils::nanOrZero<AccT>());
  if (n == static_cast<AccT>(0))
    return static_cast<T>(static_cast<AccT>(diGammaScalarAcc<double>(static_cast<double>(xAcc))));
  AccT factorial = static_cast<AccT>(1);
  for (int k = 2; k <= n; ++k) factorial *= static_cast<AccT>(k);
  const AccT half = n * static_cast<AccT>(0.5);
  const AccT sign = half != math::sd_floor<AccT, AccT>(half) ? static_cast<AccT>(1) : static_cast<AccT>(-1);
  return static_cast<T>(sign * factorial * zetaScalar<AccT>(n + static_cast<AccT>(1), xAcc));
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_GAMMAMATHFUNC_H
