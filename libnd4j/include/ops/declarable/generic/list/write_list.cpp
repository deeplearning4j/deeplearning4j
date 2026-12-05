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
#if NOT_EXCLUDED(OP_write_list)

#include <array/NDArrayFactory.h>
#include <ops/declarable/headers/list.h>

namespace sd {
namespace ops {
LIST_OP_IMPL(write_list, 2, 1, 0, -2) {
  auto list = INPUT_LIST(0);
  REQUIRE_TRUE(list != nullptr, 0, "write_list: input 0 must be a list (TensorArray handle or flow)");
  // Output 0 is the list itself (the TensorArray "flow"): write mutates the list in
  // place and every consumer of the write's output reads the SAME list, exactly as
  // InferenceSession's TensorArrayWrite branch returns the list value. Published
  // untracked, so no transient VariableSpace ever frees a list it does not own.
  // TF TensorArrayWriteV3 input order: (handle, index, value, flow_in).
  if (block.width() >= 3) {
    auto idx = INPUT_VARIABLE(1);
    auto input = INPUT_VARIABLE(2);

    // One index element, scalar or length-1 vector (TensorArray.write builds it
    // with Nd4j.createFromArray(int...), rank 1; Java's TensorArrayWrite path
    // accepts any length-1 index via INDArray#isScalar).
    REQUIRE_TRUE(idx->lengthOf() == 1, 0, "write_list: index should hold exactly one element");

    // A negative index is the Java-side "write at/after the end" shorthand -- see
    // InferenceSession#getOutputsHelperTensorArrayOps's identical idx<0 branch on
    // TensorArrayWrite (idx += l.size() + 1): on a non-empty list it resolves to one
    // past the current DENSE length -- l.size(), which null-pads up to the highest
    // written index, i.e. denseLength() here, NOT height()'s sparse written-chunk
    // count -- on an empty list it resolves to 0.
    int writeIdx = idx->e<int>(0);
    if (writeIdx < 0) {
      writeIdx = list->denseLength() > 0 ? writeIdx + list->denseLength() + 1 : 0;
    }

    Status result = list->write(writeIdx, input->dup(input->ordering()));  // dup() already returns NDArray*

    block.pushNDArrayListToVariableSpace(block.getNodeId(), 0, list, false);

    return result;
  } else if (block.getIArguments()->size() == 1) {
    // INT_ARG form (list, value; index = iArg 0). The published descriptor is the TF form above (idx@1, input@2), so this form's input@1 is withheld.
    auto input = INPUT_VARIABLE(1);
    int writeIdx = INT_ARG(0);
    if (writeIdx < 0) {
      writeIdx = list->denseLength() > 0 ? writeIdx + list->denseLength() + 1 : 0;
    }

    Status result = list->write(writeIdx, input->dup(input->ordering()));  // dup() already returns NDArray*

    block.pushNDArrayListToVariableSpace(block.getNodeId(), 0, list, false);
    return result;
  } else
    return Status::BAD_INPUT;
}
// The index of the three-input form (list, index, value) is read as a number; in the two-input form input 1 is the
// value. DeclarableOp::registerTypes' same-mode default is kept; every type set stays empty (any array).
DECLARE_TYPES(write_list) {
  getOpDescriptor()->setSameMode(true);
  getOpDescriptor()->addInputRole(InputRole::CONTROL, {1}, 3);
}
DECLARE_SYN(TensorArrayWriteV3, write_list);
DECLARE_SYN(tensorarraywritev3, write_list);
}  // namespace ops
}  // namespace sd

#endif
