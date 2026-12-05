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
// Created by Yurii Shyrma on 12.12.2017.
//

#ifndef LIBND4J_ZETA_H
#define LIBND4J_ZETA_H
#include <math/KernelMathConstants.h>
#include <ops/declarable/helpers/helpers.h>

#include "array/NDArray.h"

namespace sd {
namespace ops {
namespace helpers {

// calculate the Hurwitz zeta function for arrays
SD_LIB_HIDDEN void zeta(LaunchContext* context, NDArray& x, NDArray& q, NDArray& output);

// calculate the Hurwitz zeta function for scalars
// fast implementation, it is based on Euler-Maclaurin summation formula
template <typename T>
SD_LIB_HIDDEN SD_HOST_DEVICE T zetaScalar(const T x, const T q) {
  const T machep = T(math::kernel::kZetaMachep);

  // expansion coefficients for Euler-Maclaurin summation formula (2k)! / B2k, where B2k are Bernoulli numbers
  const auto coeffZeta = math::kernel::zetaCoefficients<T>();

  T a, b = T(0.0), k, s, t, w;

  s = math::sd_pow<T, T, T>(q, -x);
  a = q;
  int i = 0;

  while (i < 9 || a <= T(9.0)) {
    i += 1;
    a += T(1.0);
    b = math::sd_pow<T, T, T>(a, -x);
    s += b;
    if (math::sd_abs<T,T>(b / s) < machep) return s;
  }

  w = a;
  s += b * (w / (x - T(1.0)) - T(0.5));
  a = T(1.0);
  k = T(0.0);

  for (i = 0; i < 12; ++i) {
    a *= x + k;
    b /= w;
    t = a * b / coeffZeta[i];
    s += t;
    t = math::sd_abs<T,T>(t / s);

    if (t < machep) return s;

    k += T(1.0);
    a *= x + k;
    b /= w;
    k += T(1.0);
  }

  return s;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_ZETA_H
