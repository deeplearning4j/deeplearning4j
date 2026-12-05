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

#ifndef LIBND4J_KERNELSPEC_NUMERICSPERMISSION_H
#define LIBND4J_KERNELSPEC_NUMERICSPERMISSION_H

// The numerics TOLERANCE policy: how far a vendor kernel, a library-order
// fold or a composed primitive may sit from native before a parity test
// calls the difference significant.
//
// It is never an admission input. A route runs whenever its program exists
// (compiled lanes) or its vendor implements the op (delegation backends);
// precision, fold order, a flushed subnormal or a vendor's libm never
// decline a route. The former approximate-transcendental and
// reassociated-folds permissions (ADR-0155 Section 9 item 5, ADR-0180) and
// the preservesSubnormals decline were removed on 2026-11-25 for that
// reason. A mapping's accuracy facts (ProgramApiMapping::approximateTranscendental,
// preservesSubnormals, fmaPolicy) are reports that tell a parity test which
// tolerance to apply; nothing admits or declines on them.

#include <graph/kernelspec/RuntimeOracles.h>
#include <system/common.h>

#include <string>

namespace sd {
namespace kernelspec {

// Thresholds (the one place they are declared; cite this comment, do not
// restate the numbers elsewhere):
//   - FLOAT32 / DOUBLE compute: <= kNotSignificantUlpWide ULP.
//   - HALF / BFLOAT16 OUTPUT storage: <= kNotSignificantUlpNarrow ULP,
//     measured after rounding to storage (the format's own ULP is already
//     coarse; this is not the wide bound reused at a smaller number).
// A kernel with no measured bound passes kUnboundedDeviation; a parity test
// then compares it against the vendor's own declared accuracy, not these
// thresholds.
constexpr double kUnboundedDeviation = -1.0;
constexpr double kNotSignificantUlpWide = 2.0;    // FLOAT32 / DOUBLE compute
constexpr double kNotSignificantUlpNarrow = 1.0;  // HALF / BFLOAT16 storage, post-round

// True when `declaredUlpBound` (the kernel's own reviewed or measured
// worst-case ULP distance from native, in its compute dtype;
// kUnboundedDeviation when no such bound is established) sits inside the
// not-significant threshold for `narrowStorage` (HALF/BFLOAT16 output) vs.
// every wider dtype.
inline bool ulpDeviationNotSignificant(double declaredUlpBound, bool narrowStorage) {
  if (declaredUlpBound < 0.0) return false;
  return declaredUlpBound <= (narrowStorage ? kNotSignificantUlpNarrow : kNotSignificantUlpWide);
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_NUMERICSPERMISSION_H
