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

#ifndef LIBND4J_KERNELSPEC_INTEGRALRANGEFOLD_H
#define LIBND4J_KERNELSPEC_INTEGRALRANGEFOLD_H

#include <array/DataType.h>
#include <graph/kernelspec/KernelExpr.h>

#include <cstdint>
#include <vector>

// The one authority for which SELECT arms an INTEGRAL body never takes at a
// storage type whose own range decides the arm's condition (an unsigned value
// is never < 0). Registration (KernelSpec.cpp: validate()'s constant-fits
// check and resolveComputedIntegralDescription) asks which nodes stay
// reachable at that storage; emission (KernelExprMath.cpp:
// composeIntegralPromotionGraph) collapses the same arms out of the body every
// lane walks. Both read the same predicate, so a storage type registration
// describes is exactly the body emission renders.
//
// Only a direct comparison of one of the row's own INPUT leaves against a
// CONST_F literal is decided: a leaf read in the storage type is bounded by
// that type's range, a derived subexpression is not.

namespace sd {
namespace kernelspec {

// [lo, hiExclusive) for a storage type whose own range governs an INTEGRAL
// comparison directly -- UINT32 / UINT64, the unsigned types INTEGRAL compute
// never promotes away from. False for every other type: the narrow integral
// types compute promoted to INT32 (composeIntegralPromotionGraph), where the
// storage range no longer bounds the compared value's representation.
bool storageRangeDecidesComparisons(DataType storage, double& lo, double& hiExclusive);

// The child of SELECT `select` that [lo, hiExclusive) proves dead -- `b`
// (onTrue) when the condition always reads false, `c` (onFalse) when it always
// reads true -- or -1 when nothing is provable.
int32_t deadSelectBranchInRange(const ExprGraph& body, const ExprNode& select, double lo, double hiExclusive);

// `baseReachable` (planExprWalk's storage-agnostic reachability) minus every
// node only a dead SELECT arm kept reachable at [lo, hiExclusive),
// reference-counted over every live edge and declared output. Only ever
// shrinks the set.
std::vector<uint8_t> rangeFoldedReachability(const ExprGraph& body, const std::vector<uint8_t>& baseReachable,
                                             double lo, double hiExclusive);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_INTEGRALRANGEFOLD_H
