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
template <typename AccT>
SD_HOST_DEVICE AccT diGammaScalarAcc(AccT x) {
  // negative and zero: a genuine pole (Gamma has a simple pole at every
  // non-positive integer) is any FINITE x equal to its own floor --
  // magnitude-safe and exact at every sign. This replaces a former
  // `static_cast<int>(x) == x` truncating-cast test, which was undefined
  // behavior for any |x| beyond int32's representable range (~2.1e9) and
  // silently misclassified large-but-finite integer poles (e.g. x = -3e38,
  // whose UB-cast xInt typically lands on INT_MIN on x86) as non-poles,
  // routing them into the reflection formula below where M_PI * x then
  // overflows AccT's finite range to +-infinity and the resulting
  // tan(+-infinity) yields NaN -- the wrong answer for what is actually a
  // genuine, well-defined pole (true infinity). x = -infinity is
  // deliberately EXCLUDED here (sd_isfin is false there): unlike
  // +infinity, where psi(x) ~ log(x) legitimately converges to +infinity,
  // digamma has no limit as x -> -infinity (it oscillates through
  // infinitely many poles on the way), so falling through to the
  // reflection formula -- whose tan(+-infinity) term naturally yields NaN
  // -- is the mathematically correct answer there, matching the composed
  // graph's own finiteness-gated pole check (KernelExprMath.cpp,
  // composeDigammaCore's isIntAny).
  if (x <= 0) {
    if (math::sd_isfin<AccT>(x) && x == math::sd_floor<AccT, AccT>(x))
      return DataTypeUtils::infinityOrMax<AccT>();
    // reflection formula psi(1-x) = psi(x) + pi*cot(pi*x), every step in AccT
    const AccT pi = static_cast<AccT>(math::kernel::kPi);
    return diGammaScalarAcc<AccT>(1 - x) - pi / math::sd_tan<AccT, AccT>(pi * x);
  }

  // positive integer / half-integer special cases below only ever match
  // when x <= 20 (the `xInt <= 20` guards), but x itself can still be
  // arbitrarily large here (e.g. x = 3e38 falls through every special
  // case into the asymptotic branch far below). Gate the cast itself on a
  // safe-for-int32 range rather than casting unconditionally: casting an
  // out-of-int32-range float to int is undefined behavior regardless of
  // whether the result is later discarded by the `xInt <= 20` guard. The
  // sentinel 0 used outside that range can never falsely satisfy either
  // special-case condition below, because `x == xInt` (x huge, xInt = 0)
  // and `x - xInt == 0.5` both correctly evaluate false for any x this
  // large, so the asymptotic path below is reached exactly as before.
  constexpr AccT kInt32SafeBound = static_cast<AccT>(2000000000.0);
  const int xInt = (x < kInt32SafeBound) ? static_cast<int>(x) : 0;

  // positive integer
  if (x == xInt &&
      xInt <= 20) {  // psi(n) = -Euler_Mascheroni_const + sum_from_k=1_to_n-1( 1/k ), for n = 1,2,3,...inf, we use this
                     // formula only for n <= 20 to avoid time consuming sum calculation for bigger n
    AccT result = static_cast<AccT>(math::kernel::kNegativeEulerGamma);
    for (LongType i = 1; i <= xInt - 1; ++i) {
      result += static_cast<AccT>(1) / i;
    }
    return result;
  }

  // positive half-integer
  if (x - xInt == 0.5 && xInt <= 20) {  // psi(n+0.5) = -Euler_Mascheroni_const - 2*ln(2) + sum_from_k=1_to_n( 2/(2*k-1)
                                        // )    , for n = 1,2,3,...inf, we use this formula only for n <= 20 to avoid
                                        // time consuming sum calculation for bigger n
    AccT result = static_cast<AccT>(math::kernel::kNegativeEulerGamma - static_cast<AccT>(2) * math::sd_log<AccT, AccT>(static_cast<AccT>(2)));
    for (LongType i = 1; i <= xInt; ++i) {
      result += static_cast<AccT>(2) / (2 * i - 1);
    }
    return result;
  }

  // positive, smaller then 5; we should use number > 5 in order to have satisfactory accuracy in asymptotic expansion
  if (x < 5) return diGammaScalarAcc<AccT>(1 + x) - static_cast<AccT>(1) / x;  // recurrence formula  psi(x) = psi(x+1) - 1/x.

  // *** other positive **** //

  // truncated expansion formula (from wiki)
  // psi(x) = log(x) - 1/(2*x) - 1/(12*x^2) + 1/(120*x^4) - 1/(252*x^6) + 1/(240*x^8) - 5/(660*x^10) + 691/(32760*x^12)
  // - 1/(12*x^14) + ...

  if (x >= (sizeof(AccT) > 4 ? 1.e16 : 1.e8))  // if x is too big take into account only log(x)
    return math::sd_log<AccT, AccT>(x);

  // coefficients used in truncated asymptotic expansion formula
  constexpr auto coeffs = math::kernel::digammaCoefficients<AccT>();

  const AccT x2Inv = static_cast<AccT>(1) / (x * x);
  AccT result = static_cast<AccT>(0);

  for (int i = 6; i >= 0; --i) result = (result + coeffs[i]) * x2Inv;
  return result + math::sd_log<AccT, AccT>(x) - static_cast<AccT>(0.5) / x;
}

template <typename T>
SD_HOST_DEVICE T diGammaScalar(T x) {
  using AccT = typename simdOps::AggregateType<T>::type;
  return static_cast<T>(diGammaScalarAcc<AccT>(static_cast<AccT>(x)));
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
  if (n == static_cast<AccT>(0)) return static_cast<T>(diGammaScalarAcc<AccT>(xAcc));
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
