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

#ifndef LIBND4J_KERNELSPEC_NAN_FIRST_POSITION_H
#define LIBND4J_KERNELSPEC_NAN_FIRST_POSITION_H

// ADR-0182 NaN-first position, composed once for every lane that decides a reduce position over a whole tensor
// row with its own library primitives (MLX, OpenVINO): ARGMAX / ARGMIN report it, and MAX / MIN gather their value
// at the same position.
//
// Contract, per row of `flat` (the reduced axes already merged into its last axis); one position per row,
// keepdims-shaped (a size-1 last axis):
//   - a row holding a NaN gives the position of its FIRST NaN in C order. MAX / MIN gather that element, so its
//     exact bits (payload, sign) come back untouched;
//   - otherwise the first strict extreme: the lowest position of the maximum (MAX / ARGMAX) or minimum
//     (MIN / ARGMIN), so a tie (including -0 vs +0) keeps the earlier position;
//   - an all-NaN row gives position 0 (its first NaN);
//   - a dtype with no NaN (integral, BOOL) has nothing to mask: the plain pick is the answer.
// The rule is sd::math::sd_nanFirstMaxIndexReplaces / sd_nanFirstMinIndexReplaces (templatemath.h) and
// LibraryNanRule::FIRST_NAN_EXACT (ReduceContract.h). holdsNan is kernelspec::reduceMonoidNanMaskApplies
// (KernelLaneTables.h).
//
// Composition:
//   if !holdsNan(flat):  return pick(flat)
//   nan   = isNan(flat)
//   plain = pick(maskForPick(flat, nan))   // the library pick need not be NaN-safe: a row with a NaN discards it
//   return where(anyTrue(nan), firstTrue(nan), plain)
//
// Ops is a lane policy over its own tensor primitives, `using Value = ...;` and const members:
//   bool  holdsNan(const Value& flat) const;
//   Value isNan(const Value& flat) const;
//   Value maskForPick(const Value& flat, const Value& nan, bool argmax) const;  // identity when pick is NaN-safe
//   Value pick(const Value& x, bool argmax) const;          // library arg-extreme, last axis, keepdims, lowest on tie
//   Value firstTrue(const Value& mask) const;               // first true position, last axis, keepdims
//   Value anyTrue(const Value& mask) const;                 // any true, last axis, keepdims
//   Value where(const Value& cond, const Value& a, const Value& b) const;    // elementwise cond ? a : b
//
// Header-only and dependency-free: no vendor (mlx, openvino) or runtime header.

namespace sd {
namespace kernelspec {

template <class Ops>
typename Ops::Value composeNanFirstPosition(const Ops& ops, const typename Ops::Value& flat, bool argmax) {
  if (!ops.holdsNan(flat)) return ops.pick(flat, argmax);
  const typename Ops::Value nan = ops.isNan(flat);
  const typename Ops::Value plain = ops.pick(ops.maskForPick(flat, nan, argmax), argmax);
  return ops.where(ops.anyTrue(nan), ops.firstTrue(nan), plain);
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_NAN_FIRST_POSITION_H
