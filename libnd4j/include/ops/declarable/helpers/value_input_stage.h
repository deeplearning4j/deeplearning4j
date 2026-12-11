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

#ifndef LIBND4J_OPS_DECLARABLE_HELPERS_VALUE_INPUT_STAGE_H
#define LIBND4J_OPS_DECLARABLE_HELPERS_VALUE_INPUT_STAGE_H

#include <array/DataType.h>
#include <array/DataTypeUtils.h>
#include <array/NDArray.h>
#include <execution/LaunchContext.h>
#include <helpers/MmulHelper.h>
#include <system/Environment.h>

#include <utility>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

// The compute type of an op whose value inputs each admit any type and whose outputs are floating: the type-promotion
// join (ADR-0166, DataTypeUtils::pickPairwiseResultType) of the floating types among `types`, or the runtime default
// floating type (Environment::defaultFloatDataType) when none of them is floating. No floating input is narrowed to it,
// and an input that is not floating (an integer or boolean value input) takes part by being converted to it. An index
// input (a sequence length) is not a value input: it is left out of `types` and keeps its own type.
//
// The op's shape function gives its floating outputs this type and its body computes in it (ValueInputStage below), so
// the two can never disagree.
inline DataType valueInputJoinType(const std::vector<DataType>& types) {
  bool found = false;
  DataType result = Environment::getInstance().defaultFloatDataType();
  for (auto type : types) {
    if (!DataTypeUtils::isR(type)) continue;
    result = found ? DataTypeUtils::pickPairwiseResultType(result, type) : type;
    found = true;
  }
  return result;
}

// The arrays one call of such an op computes with. The helpers behind these ops run in one floating type, so each value
// input of another type is converted to the compute type and each output of another type is computed in it and then
// converted into the caller's array; both are arrays of their own that this object frees when the call is over. The
// caller's inputs are never written, and an array that already has the compute type is used as it is.
//
// The temporaries are retired through MmulHelper::deleteTemporary, as dense_staging.h's are: the helpers' CUDA kernels
// and cuBLAS calls read them asynchronously, so each is freed behind its last consumer on its stream (a plain delete
// right after the helper returns could recycle the storage under a kernel still reading it), and the call stays free
// of host and device synchronization. On the CPU that is an ordinary delete.
//
//   ValueInputStage stage(valueInputJoinType({...}), block.launchContext());
//   NDArray* hStaged = stage.output(h);
//   helpers::cell(ctx, stage.input(x), stage.input(w), hStaged);
//   stage.commit();
class ValueInputStage {
 public:
  ValueInputStage(DataType computeType, LaunchContext* context) : _computeType(computeType), _context(context) {}

  ~ValueInputStage() {
    for (NDArray* arr : _owned) MmulHelper::deleteTemporary(arr);
  }

  ValueInputStage(const ValueInputStage&) = delete;
  ValueInputStage& operator=(const ValueInputStage&) = delete;

  DataType computeType() const { return _computeType; }

  // `arr` as an array of the compute type: `arr` itself when it has that type (and nullptr for an absent optional
  // input), otherwise a converted copy.
  NDArray* input(NDArray* arr) {
    if (arr == nullptr || arr->dataType() == _computeType) return arr;
    NDArray* converted = arr->cast(_computeType);
    _owned.push_back(converted);
    return converted;
  }

  // The array the helper writes `out` through: `out` itself when it has the compute type, otherwise an array of its
  // shape in the compute type whose values commit() converts into `out`.
  NDArray* output(NDArray* out) {
    if (out == nullptr || out->dataType() == _computeType) return out;
    std::vector<LongType> shape(out->rankOf());
    for (int i = 0; i < out->rankOf(); i++) shape[i] = out->sizeAt(i);
    NDArray* staged = new NDArray('c', shape, _computeType, _context);
    _owned.push_back(staged);
    _staged.push_back(std::make_pair(out, staged));
    return staged;
  }

  // Converts every staged result into the caller's output it stands for. Called once the helper has succeeded, so an
  // op that throws leaves its outputs as they were.
  void commit() {
    for (auto& entry : _staged) entry.first->assign(entry.second);
    _staged.clear();
  }

 private:
  DataType _computeType;
  LaunchContext* _context;
  std::vector<NDArray*> _owned;
  std::vector<std::pair<NDArray*, NDArray*>> _staged;  // (the caller's output, its result in the compute type)
};

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_OPS_DECLARABLE_HELPERS_VALUE_INPUT_STAGE_H
