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

#ifndef LIBND4J_OPS_DECLARABLE_HELPERS_OPERAND_GRADIENT_TYPE_H
#define LIBND4J_OPS_DECLARABLE_HELPERS_OPERAND_GRADIENT_TYPE_H

#include <array/DataTypeUtils.h>

namespace sd {
namespace ops {
namespace helpers {

// The type of a gradient of x whose own rule is x's type and whose values come from the upstream gradient dL/dz:
// moved into a zeroed x-shaped region (slice_bp, strided_slice_bp) or scanned (cumsum_bp, cumprod_bp,
// cumprod_bp_scan). Gradient dtypes widen only. A floating x keeps its type: the gradient of a variable has the
// variable's type, HALF under a FLOAT dL/dz included (the mixed-precision contract widened_gradient_operands.h keeps).
// A string x or dL/dz keeps x's type. Otherwise -- an integer or boolean x -- the gradient takes the type-promotion join
// of x and dL/dz (ADR-0166, DataTypeUtils::resultType): x itself whenever x already holds every dL/dz value, and never
// narrower than dL/dz, so no dL/dz value is truncated (a FLOAT dL/dz beside an INT32 x) or wrapped (INT32 beside a
// BYTE x). Java: JoinedFloatingOutputType.operandGradientOf.
inline DataType operandGradientType(DataType own, DataType upstream) {
  if (DataTypeUtils::isR(own) || DataTypeUtils::isS(own) || DataTypeUtils::isS(upstream)) return own;
  return DataTypeUtils::resultType(own, upstream);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_OPS_DECLARABLE_HELPERS_OPERAND_GRADIENT_TYPE_H
