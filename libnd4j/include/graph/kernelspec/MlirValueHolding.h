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

#ifndef LIBND4J_KERNELSPEC_MLIRVALUEHOLDING_H
#define LIBND4J_KERNELSPEC_MLIRVALUEHOLDING_H

// The sd::DataType an MLIR value holds (ADR-0161), for the lanes whose values are MLIR SSA values over builtin
// element types (CPU-MLIR, Triton): the one answer both give the emitter's post-emission cross-check
// (KernelExprEmitter.h's LaneHeldValueTypes / `exprValueType`) and the node policy's decision whether a statement's
// result already holds the type the typed plan holds the node in (NodePolicyTemplates.h).
//
// Requires MLIR headers on the include path: include it only from translation units already compiled against MLIR.

#include <graph/kernelspec/ElementTypeMlir.h>
#include <graph/kernelspec/ElementTypeTable.h>

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Value.h"

namespace sd {
namespace kernelspec {

// The DataType the register `value` holds as its MLIR element type tells it (a tensor or vector is the type of its
// elements): the lane concept `DataType exprValueType(const Value&) const` of the lanes whose values are MLIR SSA values (CPU-MLIR,
// Triton; KernelExprEmitter.h's LaneHeldValueTypes). A signless iN answers the signed integer of its width and i1
// answers BOOL; a float answers the float type it names (a 16-bit float is f16 / bf16, never the f32 a computation
// widens it to); UNKNOWN for a null value and for an element no DataType names (`index`, an integer of another
// width). KernelExprEmitter.h's exprValueHoldsType states which plan types each answer holds.
inline DataType kspecValueType(mlir::Value value) {
  if (!value) return DataType::UNKNOWN;
  const mlir::Type element = mlir::getElementTypeOrSelf(value.getType());
  if (const auto integer = mlir::dyn_cast<mlir::IntegerType>(element)) {
    const unsigned width = integer.getWidth();
    return width == 1 ? DataType::BOOL : integerDataType(static_cast<int>(width), true);
  }
  return kspecFloatDataType(element);
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_MLIRVALUEHOLDING_H
