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
#if NOT_EXCLUDED(OP_clone_list)

#include <ops/declarable/headers/list.h>

namespace sd {
namespace ops {
LIST_OP_IMPL(clone_list, 1, 1, 0, 0) {
  auto list = INPUT_LIST(0);
  REQUIRE_TRUE(list != nullptr, 0, "clone_list: input 0 must be a list (TensorArray handle or flow)");

  auto newList = list->clone();

  // OVERWRITE_RESULT(newList);
  setupResultList(newList, block);
  return Status::OK;
}
// No input is read as a number. DeclarableOp::registerTypes' same-mode default is kept; every type set stays empty.
DECLARE_TYPES(clone_list) { getOpDescriptor()->setSameMode(true); }
DECLARE_SYN(TensorArrayIdentityV3, clone_list);
DECLARE_SYN(tensorarrayidentityv3, clone_list);
}  // namespace ops
}  // namespace sd

#endif
