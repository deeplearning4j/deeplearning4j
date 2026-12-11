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
// Created by raver119 on 06.11.2017.
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_scatter_list)

#include <helpers/ShapeUtils.h>
#include <ops/declarable/headers/list.h>

namespace sd {
namespace ops {
LIST_OP_IMPL(scatter_list, 1, 1, 0, -2) {
  NDArrayList *list = nullptr;
  NDArray *array = nullptr;
  NDArray *indices = nullptr;

  bool hasList = false;
  auto w = block.width();

  if (w >= 3) {
    list = INPUT_LIST(0);
    REQUIRE_TRUE(list != nullptr, 0, "scatter_list: input 0 must be a list (TensorArray handle or flow)");
    indices = INPUT_VARIABLE(1);
    array = INPUT_VARIABLE(2);
    hasList = true;
  } else {
    // Mirrors split_list's equivalent "no existing list" branch: with no list input,
    // width 2 is {array, indices} at indices 0 and 1 (there is no 3rd operand to read).
    array = INPUT_VARIABLE(0);
    indices = INPUT_VARIABLE(1);
    list = new NDArrayList(indices->lengthOf(), false);
    block.trackList(list);
  }

  REQUIRE_TRUE(indices->isVector() || indices->rankOf() == 1, 0, "ScatterList: Indices for Scatter should be a vector")

  // A single "-1" index is the Java-side "unstack" shorthand for "every TAD along
  // dim0 of array, in sequential order" -- see TensorArray#unstack() and
  // InferenceSession#getOutputsHelperTensorArrayOps's identical idxs.length==1 &&
  // idxs[0]==-1 branch. It bypasses the usual "one index per TAD" length check below.
  bool unstackAll = indices->lengthOf() == 1 && indices->e<int>(0) == -1;
  if (!unstackAll && indices->lengthOf() == 0) {
    // Zero indices to scatter (e.g. TensorArrayRemove#doDiff when the post-removal list is empty):
    // nothing to write, just publish the list as-is.
    if (!hasList)
      setupResultList(list, block);
    else
      block.pushNDArrayListToVariableSpace(block.getNodeId(), 0, list, false);
    return Status::OK;
  }
  REQUIRE_TRUE(unstackAll || indices->lengthOf() == array->sizeAt(0), 0,
               "ScatterList: Indices length should be equal number of TADs along dim0, but got %i instead",
               indices->lengthOf());

  std::vector<LongType> zero;
  zero.push_back(0);
  // evalDimsToExclude hands back an owned vector; copy it and free it here so no
  // early return below (REQUIRE_TRUE or a failed write) can leak it.
  std::vector<LongType> *ownedAxis = ShapeUtils::evalDimsToExclude(array->rankOf(),1,zero.data());
  std::vector<LongType> axis(*ownedAxis);
  delete ownedAxis;
  auto tads = array->allTensorsAlongDimension(axis);
  for (LongType e = 0; e < tads.size(); e++) {
    auto idx = unstackAll ? e : indices->e<LongType>(e);
    // idx is the DESTINATION list index of source row e, not a row of `array`, so it is
    // not bounded by the row count: TensorArrayRemove#doDiff scatters the surviving
    // rows' gradients back to their pre-removal indices, which skip the removed index
    // and therefore exceed the number of rows being scattered.
    REQUIRE_TRUE(idx >= 0 && idx <= static_cast<LongType>(DataTypeUtils::max<int>()), 0,
                 "ScatterList: destination index %lld of row %lld must be a non-negative int",
                 (long long)idx, (long long)e);

    auto arr = tads.at(e)->dup(array->ordering(), false);  // dup() already returns NDArray*
    // write() owns arr from here on, including when it rejects it.
    auto res = list->write(static_cast<int>(idx), arr);
    if (res != Status::OK) return res;
  }



  // Output 0 is the list (TensorArray flow) in both modes: a fresh list is
  // tracked by this call, an input list is mutated in place and forwarded
  // untracked (InferenceSession's TensorArrayScatter returns the list too).
  if (!hasList)
    setupResultList(list, block);
  else
    block.pushNDArrayListToVariableSpace(block.getNodeId(), 0, list, false);


  return Status::OK;
}
// The indices (input 1 of either form) are read as numbers. DeclarableOp::registerTypes' same-mode default is kept;
// every type set stays empty (any array).
DECLARE_TYPES(scatter_list) {
  getOpDescriptor()->setSameMode(true);
  getOpDescriptor()->addInputRole(InputRole::CONTROL, {1}, 2);
}
DECLARE_SYN(TensorArrayScatterV3, scatter_list);
DECLARE_SYN(tensorarrayscatterv3, scatter_list);
}  // namespace ops
}  // namespace sd

#endif
