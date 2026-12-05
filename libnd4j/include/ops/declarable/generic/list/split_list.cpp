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
#if NOT_EXCLUDED(OP_split_list)

#include <helpers/ShapeUtils.h>
#include <ops/declarable/headers/list.h>

namespace sd {
namespace ops {
LIST_OP_IMPL(split_list, 2, 1, 0, -2) {
  NDArrayList *list = nullptr;
  NDArray *array = nullptr;
  NDArray *sizes = nullptr;

  bool hasList = false;
  int sizesIdx = (block.width() >= 3) ? 2 : 1;

  if (block.width() >= 3) {
    list = INPUT_LIST(0);
    REQUIRE_TRUE(list != nullptr, 0, "split_list: input 0 must be a list (TensorArray handle or flow)");
    array = INPUT_VARIABLE(1);
    hasList = true;
  } else {
    array = INPUT_VARIABLE(0);
  }

  // The gradient pairing built by TensorArrayConcat/TensorArraySplit#doDiff (see their
  // Javadoc) passes the FORWARD list itself -- not a tracked sizes vector -- as this
  // op's "sizes" argument, so each piece's size must be derived directly from that
  // list's own per-element row counts (matching InferenceSession#
  // getOutputsHelperTensorArrayOps's identical auto-size branch) rather than requiring
  // graph-construction-time knowledge of the list's length.
  std::vector<int> autoSizes;
  bool sizesFromList = block.width() > sizesIdx && block.getVariable(sizesIdx) != nullptr &&
                        block.getVariable(sizesIdx)->hasNDArrayList();
  if (sizesFromList) {
    auto refList = block.getVariable(sizesIdx)->getNDArrayList();
    REQUIRE_TRUE(refList != nullptr, 0, "split_list: could not resolve auto-size reference list");
    // Dense length, not height()'s sparse written-chunk count: a non-contiguous
    // reference list (writes at 0, 2, 5) must still produce 6 per-piece sizes below,
    // zero-filling the gaps (1, 3, 4) via the isWritten() check already here -- height()
    // would silently drop everything from the last gap onward.
    int n = refList->denseLength();
    autoSizes.resize(n);
    for (int e = 0; e < n; e++) {
      autoSizes[e] = refList->isWritten(e) ? (int)refList->readRaw(e)->sizeAt(0) : 0;
    }
  } else {
    sizes = INPUT_VARIABLE(sizesIdx);
    REQUIRE_TRUE(sizes->isZ(), 0, "split_list: sizes array must have one of integer types");
    REQUIRE_TRUE(sizes->rankOf() == 1, 0, "split_list: sizes array must be 1D")
  }

  LongType numSizes = sizesFromList ? (LongType)autoSizes.size() : sizes->lengthOf();

  if (!hasList) {
    list = new NDArrayList((int)numSizes, false);
    block.trackList(list);
  }

  auto* arrayShape = array->getShapeAsVector();
  list->shape() = *arrayShape;
  delete arrayShape;

  // now let's build subarrays
  int cnt = 0;
  std::vector<LongType> indices(2 * array->rankOf(), 0);
  for (LongType e = 0; e < numSizes; e++) {
    int c_size = sizesFromList ? autoSizes[e] : sizes->e<int>(e);

    REQUIRE_TRUE(c_size > 0, 0, "Slice size should have postive value, but got %i instead", c_size);
    REQUIRE_TRUE(cnt < array->sizeAt(0) && cnt + c_size <= array->sizeAt(0), 0,
                 "Slices size should NOT be higher then number of TADs of source array. Source size: [%i]; Slice "
                 "start: [%i]; Slice size: [%i]",
                 array->sizeAt(0), cnt, c_size);

    // we're adding our interval along zeroth dimension
    indices[0] = cnt;
    indices[1] = cnt + c_size;
    cnt += c_size;

    // A piece keeps the source's rank ([c_size, rest...]) even when c_size is 1:
    // dropping that unit row would give pieces of different ranks, which the
    // list's concat (TensorArrayConcatV3) cannot join back into the source.
    auto subarray = (*array)(indices, true);

    auto status = list->write(e, subarray->dup(array->ordering(), false));  // dup() already returns NDArray*
    delete subarray;
    if (status != Status::OK) return status;
  }

  // Output 0 is the list (TensorArray flow) in both modes: a fresh list is
  // tracked by this call, an input list is mutated in place and forwarded
  // untracked (InferenceSession's TensorArraySplit returns the list too).
  if (!hasList) {
    setupResultList(list, block);
  } else {
    block.pushNDArrayListToVariableSpace(block.getNodeId(), 0, list, false);
  }

  return Status::OK;
}
// The sizes are read as numbers: input 1 of the two-input form (array, sizes), input 2 of the three-input form (list,
// array, sizes). DeclarableOp::registerTypes' same-mode default is kept; every type set stays empty (any array).
DECLARE_TYPES(split_list) {
  getOpDescriptor()->setSameMode(true);
  getOpDescriptor()->addInputRole(InputRole::CONTROL, {1}, 2, 2);
  getOpDescriptor()->addInputRole(InputRole::CONTROL, {2}, 3);
}
DECLARE_SYN(TensorArraySplitV3, split_list);
DECLARE_SYN(tensorarraysplitv3, split_list);
}  // namespace ops
}  // namespace sd

#endif
