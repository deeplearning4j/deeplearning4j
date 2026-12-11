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
// @author raver119@gmail.com
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_gather_list)

#include <array/NDArrayFactory.h>
#include <ops/declarable/headers/list.h>

namespace sd {
namespace ops {
LIST_OP_IMPL(gather_list, 2, 1, 0, -2) {
  auto list = INPUT_LIST(0);
  REQUIRE_TRUE(list != nullptr, 0, "gather_list: input 0 must be a list (TensorArray handle or flow)");
  auto indices = INPUT_VARIABLE(1);

  REQUIRE_TRUE(indices->isVector() || indices->rankOf() == 1, 0, "Indices for Gather operation should be a vector");
  if (indices->lengthOf() == 0) {
    // Explicit empty index vector [0] (e.g. TensorArrayRemove#doDiff when removing the list's only element):
    // mirrors InferenceSession's idxArrInt.length == 0 branch returning an empty [0] tensor of the list's dtype.
    DataType outType = list->dataType() != DataType::UNKNOWN ? list->dataType() : DataType::FLOAT32;
    std::vector<LongType> emptyShape = {0};
    auto emptyResult = NDArrayFactory::create_('c', emptyShape, outType, block.launchContext());
    setupResult(emptyResult, block);
    return Status::OK;
  }
  REQUIRE_TRUE(list->height() > 0, 0, "Number of elements in list should be positive prior to Gather call");

  // A leading "-1" (optionally followed by one more element, "[-1, axis]") is the
  // Java-side shorthand for "every element of the list, in list order" -- see
  // TensorArray#stack()/#gather() and UnstackList#doDiff's identical idxArrInt[0]==-1
  // branch in InferenceSession#getOutputsHelperTensorArrayOps. The 2-element form
  // additionally names the axis to stack along (UnstackList#doDiff inverts an
  // unstack_list built along a non-zero axis). It bypasses the usual "one index per
  // list element" length requirement below.
  bool gatherAll = indices->lengthOf() >= 1 && indices->e<int>(0) == -1;
  LongType stackAxis = 0;
  std::vector<int> allIndices;
  if (gatherAll) {
    if (indices->lengthOf() == 2) stackAxis = indices->e<LongType>(1);
    // "All" means every WRITTEN slot, in list order, over the DENSE range
    // [0, denseLength()) -- matching Java's TensorArrayGather "-1 = all" handling
    // (InferenceSession#getOutputsHelperTensorArrayOps: newList.addAll(l), then the
    // Stack construction filters out null entries before stacking), which silently
    // skips unwritten gaps from non-contiguous writes rather than failing or
    // zero-filling. height()'s sparse written-chunk count would stop early and
    // miss any index past the first gap (e.g. writes at 0, 2, 5 give height()==3,
    // silently dropping index 5).
    for (int e = 0; e < list->denseLength(); e++) {
      if (list->isWritten(e)) allIndices.push_back(e);
    }
  } else {
    REQUIRE_TRUE(indices->lengthOf() > 0, 1,
                 "GatherList: indices must be non-empty, got [%i] indices",
                 indices->lengthOf());
    for (LongType e = 0; e < indices->lengthOf(); e++) {
      int idx = indices->e<int>(e);
      REQUIRE_TRUE(idx >= 0 && idx < list->denseLength() && list->isWritten(idx), 1,
                   "GatherList: index [%i] at position [%lld] is out of bounds or unwritten in list of length [%i]",
                   idx, static_cast<long long>(e), list->denseLength());
    }
  }
  LongType numIndices = gatherAll ? (LongType)allIndices.size() : indices->lengthOf();
  REQUIRE_TRUE(numIndices > 0, 0, "GatherList: nothing to gather (list has no written elements)");
  int firstIdx = gatherAll ? allIndices[0] : indices->e<int>(0);

  // Shape comes from the first element actually being gathered, not index 0
  // unconditionally -- a non-contiguous list need not have index 0 written at all
  // (e.g. writes at 2 and 5 only).
  auto firstArray = list->readRaw(firstIdx);
  std::vector<LongType> shape({0});
  shape[0] = numIndices;
  for (int d = 0; d < firstArray->rankOf(); d++) shape.emplace_back(firstArray->sizeAt(d));

  auto result = NDArrayFactory::create_('c', shape, list->dataType());
  std::vector<LongType> indicesList((firstArray->rankOf() + 1) * 2, 0);
  int skipPosition = 0;
  for (LongType e = 0; e < numIndices; e++) {
    auto idx = gatherAll ? allIndices[e] : indices->e<int>(e);
    auto array = list->readRaw(idx);

    // first dimension
    indicesList[0] = skipPosition;
    indicesList[1] = skipPosition++ + 1;

    auto subarray = (*result)(indicesList, true);
    subarray->assign(array);
    delete subarray;
  }

  if (stackAxis != 0) {
    // The loop above always stacks the gathered elements along axis 0. Move that
    // dimension to the requested axis instead, inverting an unstack_list that was
    // built along a non-zero axis (see the "[-1, axis]" comment above).
    int rank = result->rankOf();
    std::vector<LongType> perm;
    for (LongType d = 1; d <= stackAxis; d++) perm.push_back(d);
    perm.push_back(0);
    for (LongType d = stackAxis + 1; d < rank; d++) perm.push_back(d);
    result->permutei(perm, false, false);
  }

  setupResult(result, block);
  return Status::OK;
}
// The indices (input 1) are read as numbers. DeclarableOp::registerTypes' same-mode default is kept; every type set
// stays empty (any array).
DECLARE_TYPES(gather_list) {
  getOpDescriptor()->setSameMode(true);
  getOpDescriptor()->addInputRole(InputRole::CONTROL, {1}, 2);
}
DECLARE_SYN(TensorArrayGatherV3, gather_list);
DECLARE_SYN(tensorarraygatherv3, gather_list);
}  // namespace ops
}  // namespace sd

#endif
