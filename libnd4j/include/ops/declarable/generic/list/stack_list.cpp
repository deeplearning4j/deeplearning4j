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
//
// @author raver119@gmail.com
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_stack_list)

#include <array/DataTypeUtils.h>
#include <ops/declarable/headers/list.h>
#include <ops/declarable/helpers/transforms.h>

namespace sd {
namespace ops {
LIST_OP_IMPL(stack_list, 1, 1, 0, 0) {
  auto list = INPUT_LIST(0);
  REQUIRE_TRUE(list != nullptr, 0, "stack_list: input 0 must be a list (TensorArray handle or flow)");

  // TensorArrayConcatV3 / TensorArrayConcat semantics: every written element,
  // in index order, concatenated along axis 0 -- exactly InferenceSession's
  // TensorArrayConcat branch (Concat(0) over the list) and the contract
  // TensorArrayConcat#doDiff relies on (split_list re-splits the gradient by
  // each element's own sizeAt(0)). Elements may differ in dimension 0 only.
  // (TensorArrayGather with index -1, gather_list, is the stacking read.)
  std::vector<NDArray*> inputs;
  for (int e = 0; e < list->denseLength(); e++) {
    if (list->isWritten(e)) inputs.push_back(list->readRaw(e));
  }
  REQUIRE_TRUE(!inputs.empty(), 0, "stack_list: cannot concatenate a list with no written elements");
  NDArray* first = inputs[0];
  const int rank = first->rankOf();
  REQUIRE_TRUE(rank >= 1, 0, "stack_list: list elements must have rank >= 1 to concatenate along axis 0, got %i",
               rank);
  std::vector<LongType> outShape(static_cast<size_t>(rank));
  for (int d = 0; d < rank; d++) outShape[static_cast<size_t>(d)] = first->sizeAt(d);
  LongType rows = 0;
  for (NDArray* element : inputs) {
    REQUIRE_TRUE(element->rankOf() == rank && element->dataType() == first->dataType(), 0,
                 "stack_list: every list element must share rank %i and dtype %s", rank,
                 DataTypeUtils::asString(first->dataType()).c_str());
    for (int d = 1; d < rank; d++) {
      REQUIRE_TRUE(element->sizeAt(d) == outShape[static_cast<size_t>(d)], 0,
                   "stack_list: list elements differ in dimension %i (%lld vs %lld); only dimension 0 may differ",
                   d, (long long)element->sizeAt(d), (long long)outShape[static_cast<size_t>(d)]);
    }
    rows += element->sizeAt(0);
  }
  outShape[0] = rows;

  auto result = new NDArray('c', outShape, first->dataType(), block.launchContext());
  helpers::concat(block.launchContext(), inputs, *result, 0);

  setupResult(result, block);
  return Status::OK;
}
// No input is read as a number. DeclarableOp::registerTypes' same-mode default is kept; every type set stays empty.
DECLARE_TYPES(stack_list) { getOpDescriptor()->setSameMode(true); }
DECLARE_SYN(TensorArrayConcatV3, stack_list);
DECLARE_SYN(tensorarrayconcatv3, stack_list);
}  // namespace ops
}  // namespace sd

#endif
