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

#ifndef LIBND4J_OPS_DECLARABLE_HELPERS_SPARSE_OPERAND_STAGE_H
#define LIBND4J_OPS_DECLARABLE_HELPERS_SPARSE_OPERAND_STAGE_H

#include <array/ArrayOptions.h>
#include <array/DataTypeUtils.h>
#include <array/NDArray.h>
#include <array/ShapeList.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/MmulHelper.h>
#include <helpers/shape.h>
#include <ops/declarable/OpDescriptor.h>
#include <ops/declarable/helpers/value_input_stage.h>
#include <ops/declarable/helpers/widened_gradient_operands.h>

#include <utility>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

// The sparse helpers (helpers/{cpu,cuda}/sparse_*) run one call in ONE value type and ONE index type: each picks them
// from one value array and one index array (BUILD_DOUBLE_SELECTOR over SD_FLOAT_TYPES x SD_INDEXING_TYPES) and reads
// every other value array of the call as that value type and every other index array as that index type, because
// bufferAsT reinterprets storage and never converts. The sparse ops admit each value input and each index input in its
// own type, so a call whose value arrays differ (HALF values under a FLOAT upstream gradient), whose index arrays differ
// (INT32 column indices with INT64 row pointers), or whose index type has no instantiation (INT16) would read storage
// as the wrong type. The op therefore hands its helper arrays of one value type and one index type, converting only
// the arrays that differ; a call whose arrays already agree stages nothing.

// The index type of one call: INT32 when every index array is INT32, otherwise INT64. No index array is narrowed, and
// INT64 holds every index any admitted integer type can carry.
inline DataType sparseIndexType(const std::vector<const NDArray*>& indices) {
  for (const NDArray* index : indices) {
    if (index != nullptr && index->dataType() != DataType::INT32) return DataType::INT64;
  }
  return DataType::INT32;
}

// The arrays one call of a sparse gradient op computes with. The value type is the floating join of the value inputs
// and the gradient outputs (valueInputJoinType), so no value array and no gradient is narrowed; a gradient of another
// type is computed in it and converted into the caller's array by commit(). A staged gradient starts zeroed, as the
// caller's OUTPUT_NULLIFIED arrays do, because the helpers accumulate (scatter-add) into it. Conversions are freed
// behind their last reader (ValueInputStage), so the call stays free of host and device synchronization.
//
//   SparseOperandStage stage({values, gradOut}, {dValues}, {colIdx, rowPtr}, block.launchContext());
//   helpers::op_bp(stage.index(colIdx), stage.index(rowPtr), stage.value(values), stage.value(gradOut),
//                  stage.gradient(dValues));
//   stage.commit();
class SparseOperandStage {
 public:
  SparseOperandStage(const std::vector<NDArray*>& values, const std::vector<NDArray*>& gradients,
                     const std::vector<const NDArray*>& indices, LaunchContext* context)
      : _context(context),
        _values(valueInputJoinType(typesOf(values, gradients)), context),
        _indices(sparseIndexType(indices), context) {}

  // A call that computes in a stated value type (an accumulator type wider than every operand's).
  SparseOperandStage(DataType valueType, const std::vector<const NDArray*>& indices, LaunchContext* context)
      : _context(context), _values(valueType, context), _indices(sparseIndexType(indices), context) {}

  ~SparseOperandStage() {
    for (NDArray* arr : _denseOwned) MmulHelper::deleteTemporary(arr);
  }

  SparseOperandStage(const SparseOperandStage&) = delete;
  SparseOperandStage& operator=(const SparseOperandStage&) = delete;

  DataType valueType() const { return _values.computeType(); }

  NDArray& value(NDArray* arr) { return *ensureDenseInput(_values.input(arr)); }
  NDArray& index(NDArray* arr) { return *ensureDenseInput(_indices.input(arr)); }
  NDArray* indexPtr(NDArray* arr) { return ensureDenseInput(_indices.input(arr)); }

  NDArray& gradient(NDArray* out) {
    NDArray* staged = _values.output(out);
    if (staged != out) {
      staged->nullify();
      return *staged;
    }
    if (staged != nullptr && !shape::isDenseRowMajor(staged->shapeInfo())) {
      std::vector<LongType> dims(staged->shapeOf(), staged->shapeOf() + staged->rankOf());
      NDArray* dense = new NDArray('c', dims, staged->dataType(), _context);
      dense->nullify();
      _denseOwned.push_back(dense);
      _denseStaged.push_back(std::make_pair(out, dense));
      return *dense;
    }
    return *staged;
  }
  NDArray* gradientPtr(NDArray* out) { return &gradient(out); }

  // A forward op's value output: the same staging as gradient() (zeroed like OUTPUT_NULLIFIED, committed).
  NDArray& output(NDArray* out) { return gradient(out); }

  // Converts every staged gradient into the caller's output; called once the helper has succeeded.
  void commit() {
    for (auto& entry : _denseStaged) entry.first->assign(entry.second);
    _denseStaged.clear();
    _values.commit();
  }

 private:
  NDArray* ensureDenseInput(NDArray* arr) {
    if (arr == nullptr || shape::isDenseRowMajor(arr->shapeInfo())) return arr;
    NDArray* dense = arr->dup('c');
    _denseOwned.push_back(dense);
    return dense;
  }

  static std::vector<DataType> typesOf(const std::vector<NDArray*>& values, const std::vector<NDArray*>& gradients) {
    std::vector<DataType> types;
    types.reserve(values.size() + gradients.size());
    for (NDArray* arr : values)
      if (arr != nullptr) types.push_back(arr->dataType());
    for (NDArray* arr : gradients)
      if (arr != nullptr) types.push_back(arr->dataType());
    return types;
  }

  LaunchContext* _context;
  ValueInputStage _values;
  ValueInputStage _indices;
  std::vector<NDArray*> _denseOwned;
  std::vector<std::pair<NDArray*, NDArray*>> _denseStaged;
};

// The shape function of a sparse gradient op whose inputs are admitted in any type (csr_spmv_bp, csr_spmm_bp,
// sddmm_bp, bsr_spmm_bp): the gradient of operand i (in `operands` order) has operand i's shape, and its type by
// widenedGradientType: operand i's own floating type, or for an integer or boolean operand the joined floating type of
// the op's value inputs (`valueInputs`, in order; joinedFloatingOutputType). The index inputs are left out of the join.
// The Java image is JoinedFloatingOutputType.gradientOf over the same value inputs.
inline ShapeList* sparseOperandGradientShapes(OpDescriptor& descriptor, ShapeList& inputShapes,
                                              const std::vector<int>& valueInputs, const std::vector<int>& operands) {
  std::vector<DataType> valueTypes;
  valueTypes.reserve(valueInputs.size());
  for (int i : valueInputs) valueTypes.push_back(ArrayOptions::dataType(inputShapes.at(i)));
  const DataType joined = joinedFloatingOutputType(descriptor, valueTypes);
  auto shapes = new ShapeList();
  for (int i : operands) {
    LongType* operand = inputShapes.at(i);
    const DataType own = ArrayOptions::dataType(operand);
    const DataType type = widenedGradientType(own, joined);
    shapes->push_back(type == own ? ConstantShapeHelper::getInstance().createFromExisting(operand)
                                  : ConstantShapeHelper::getInstance().createShapeInfo(type, operand));
  }
  return shapes;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_OPS_DECLARABLE_HELPERS_SPARSE_OPERAND_STAGE_H
