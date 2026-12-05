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

#ifndef LIBND4J_OPS_DECLARABLE_HELPERS_WIDENED_GRADIENT_OPERANDS_H
#define LIBND4J_OPS_DECLARABLE_HELPERS_WIDENED_GRADIENT_OPERANDS_H

#include <array/ArrayOptions.h>
#include <array/DataTypeUtils.h>
#include <array/NDArray.h>
#include <array/ShapeList.h>
#include <helpers/ConstantShapeHelper.h>
#include <ops/declarable/OpDescriptor.h>
#include <ops/declarable/helpers/joined_floating_output_type.h>
#include <ops/declarable/helpers/value_input_stage.h>

#include <vector>

namespace sd {
namespace ops {
namespace helpers {

// Gradient dtypes widen only. A gradient op with floating-only outputs gives each gradient a type by its own rule
// (the adapter products and xw_plus_b_bp: operand i's type for gradient i; the convolution family: gradO's type). When
// that rule gives a floating type the gradient keeps it exactly: that is the mixed-precision contract (dL/dW of a HALF
// weight stays HALF under FLOAT data), and an FP8 gradient is the op's FP8 legalization's to compute (ADR-0166), so
// every call accepted so far keeps its dtypes and its computation. Only where the rule gives a non-floating type (an
// integer or boolean operand, whose gradient the floating-only output rejects) does the gradient take the joined
// floating type of the op's value operands (joinedFloatingOutputType), so the call is admitted instead of rejected.

// The type of a gradient whose own rule gives `ownType`.
inline DataType widenedGradientType(DataType ownType, DataType joined) {
  return DataTypeUtils::isR(ownType) ? ownType : joined;
}

// The shape function of an op whose gradient i is operand i's, for the first `count` operands (the adapter products,
// xw_plus_b_bp): operand i's shape info as it is when its type is floating, otherwise the same shape info in the
// joined floating type of every operand (all of them are value operands of these ops).
inline ShapeList* widenedOperandGradientShapes(OpDescriptor& descriptor, ShapeList& inputShapes, int count) {
  const DataType joined = joinedFloatingOutputType(descriptor, inputShapes);
  auto shapes = new ShapeList();
  for (int i = 0; i < count; i++) {
    LongType* operand = inputShapes.at(i);
    const DataType own = ArrayOptions::dataType(operand);
    const DataType type = widenedGradientType(own, joined);
    shapes->push_back(type == own ? ConstantShapeHelper::getInstance().createFromExisting(operand)
                                  : ConstantShapeHelper::getInstance().createShapeInfo(type, operand));
  }
  return shapes;
}

// The types of `operands` in order, an absent (nullptr) one left out: the value types joinedFloatingOutputType or
// valueInputJoinType reads.
inline std::vector<DataType> valueTypesOf(const std::vector<NDArray*>& operands) {
  std::vector<DataType> types;
  types.reserve(operands.size());
  for (NDArray* operand : operands) {
    if (operand != nullptr) types.push_back(operand->dataType());
  }
  return types;
}

// Whether a call of such an op widens: one of its first `count` operands has a non-floating type.
inline bool rejectsAGradientOperandType(const std::vector<NDArray*>& operands, int count) {
  for (int i = 0; i < count; i++) {
    if (operands[i] != nullptr && !operands[i]->isR()) return true;
  }
  return false;
}

// The operands one call of a gradient op computes with. `operands` are the call's value operands in input order
// (nullptr for an absent optional one) and `widen` says whether one of the call's gradients widens. A call that does
// not widen was accepted before and computes on its operands as they are. A call that widens computes with every
// non-floating operand (gradO / dL/dz included) converted to the joined floating type, the type the shape function
// gives the widened gradients, so the body computes in floating types; a floating operand is used as it is, as in an
// accepted mixed-precision call (an FP8 one through the op's FP8 legalization). An empty operand is used as it is:
// nothing reads its elements. The conversions are freed behind their last reader when the call is over
// (ValueInputStage).
class WidenedGradientOperands {
 public:
  // `joined` is the type the widened gradients have: an op whose join is not joinedFloatingOutputType's states it
  // (sru_bp: valueInputJoinType, the type sru's forward computes in).
  WidenedGradientOperands(DataType joined, const std::vector<NDArray*>& operands, bool widen, LaunchContext* context)
      : _stage(joined, context), _operands(operands) {
    if (!widen) return;
    for (auto& operand : _operands) {
      if (operand == nullptr || operand->isEmpty() || operand->isR()) continue;
      operand = _stage.input(operand);
    }
  }

  // The widened gradients have joinedFloatingOutputType over the operands.
  WidenedGradientOperands(OpDescriptor& descriptor, const std::vector<NDArray*>& operands, bool widen,
                          LaunchContext* context)
      : WidenedGradientOperands(joinedFloatingOutputType(descriptor, valueTypesOf(operands)), operands, widen,
                                context) {}

  WidenedGradientOperands(const WidenedGradientOperands&) = delete;
  WidenedGradientOperands& operator=(const WidenedGradientOperands&) = delete;

  NDArray* operator[](size_t index) const { return _operands[index]; }

 private:
  ValueInputStage _stage;
  std::vector<NDArray*> _operands;
};

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_OPS_DECLARABLE_HELPERS_WIDENED_GRADIENT_OPERANDS_H
