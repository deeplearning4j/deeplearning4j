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

#ifndef LIBND4J_OPS_DECLARABLE_HELPERS_BROADCASTABLE_OPERAND_TYPE_H
#define LIBND4J_OPS_DECLARABLE_HELPERS_BROADCASTABLE_OPERAND_TYPE_H

#include <array/DataType.h>
#include <array/DataTypeUtils.h>
#include <helpers/shape.h>

namespace sd {
namespace ops {
namespace helpers {

// The pairwise result type of a broadcastable op's two operands (DataTypeUtils::pickPairwiseResultType), the longer
// operand first. HALF and FLOAT give FLOAT whatever their order.
inline DataType broadcastablePairwiseType(const LongType* x, const LongType* y) {
  return shape::length(y) > shape::length(x) ? DataTypeUtils::pickPairwiseResultType(y, x)
                                             : DataTypeUtils::pickPairwiseResultType(x, y);
}

// The type a broadcastable op computes in (BroadcastableOp::calculateOutputShape), before an output mask of its own
// is consulted. BOOL when the call asks for it (`boolRequested`: an explicit BOOL D-argument 0) or the op's only output
// type is BOOL; otherwise the pairwise result type. A BOOL operand alone does not decide it: the pairwise type of BOOL
// and FLOAT is FLOAT, never BOOL. An op with an inheriting output (minimum, maximum) writes this type and its VALUE
// inputs are converted to it, so it is also the type the forward decides min/max in. Their gradients compare x and y in
// it (helpers/impl/minimax.cpp), so a tie of the gradient is a tie of the forward.
inline DataType broadcastableOperandType(bool boolRequested, const LongType* x, const LongType* y, bool boolOutput) {
  if (boolRequested || boolOutput) return DataType::BOOL;
  return broadcastablePairwiseType(x, y);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_OPS_DECLARABLE_HELPERS_BROADCASTABLE_OPERAND_TYPE_H
