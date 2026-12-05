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
#if NOT_EXCLUDED(OP_delete_list)

#include <ops/declarable/headers/list.h>

namespace sd {
namespace ops {
LIST_OP_IMPL(delete_list, -2, 1, 0, -2) {
  auto list = INPUT_LIST(0);
  REQUIRE_TRUE(list != nullptr, 0, "delete_list: input 0 must be a list (TensorArray handle or flow)");
  int idx = -1;
  // nd4j mode
  if (block.width() >= 2) {
    auto idxArr = INPUT_VARIABLE(block.width() - 1);

    // One index element, scalar or length-1 vector (see write_list).
    REQUIRE_TRUE(idxArr->lengthOf() == 1, 0, "delete_list: index should hold exactly one element");
    idx = idxArr->e<int>(0);

  }

  //allow negative indexing from the end
  if(idx < 0) {
    idx += list->elements();
  }

  // NDArrayList::remove(idx) both erases chunk idx (shifting every later chunk's key
  // down by one -- see its own comment) and returns the removed value. Calling it a
  // second time at the same idx would hit a key that either no longer exists (THROW_EXCEPTION)
  // or now holds the chunk that was shifted down from idx+1, silently discarding it as well
  // as double-counting the removal -- so it is called exactly once.
  auto removed = list->remove(idx);
  // Output 0 is the list after removal (the TensorArray flow), exactly what
  // InferenceSession's TensorArrayRemove branch returns: every consumer of this
  // op's output (size/gather/read of "the list after removal") reads the SAME
  // list, mutated in place, so it is forwarded untracked. The removed chunk is
  // no longer owned by the list and nothing consumes it, so it is freed here.
  delete removed;
  block.pushNDArrayListToVariableSpace(block.getNodeId(), 0, list, false);
  return Status::OK;
}

// The index (the last input of a call with two or more) is read as a number. DeclarableOp::registerTypes' same-mode
// default is kept; every type set stays empty (any array).
DECLARE_TYPES(delete_list) {
  getOpDescriptor()->setSameMode(true);
  getOpDescriptor()->addInputRole(InputRole::CONTROL, {-1}, 2);
}

}  // namespace ops
}  // namespace sd

#endif
