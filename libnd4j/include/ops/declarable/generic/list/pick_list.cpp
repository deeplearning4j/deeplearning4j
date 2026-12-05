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
#if NOT_EXCLUDED(OP_pick_list)

#include <ops/declarable/headers/list.h>

namespace sd {
namespace ops {
LIST_OP_IMPL(pick_list, 1, 1, 0, -2) {
  auto list = INPUT_LIST(0);
  REQUIRE_TRUE(list != nullptr, 0, "pick_list: input 0 must be a list (TensorArray handle or flow)");

  std::vector<LongType> indices;
  if (block.width() > 1 && block.getVariable(1)->getNDArray()->isVector()) {
    auto ia = INPUT_VARIABLE(1);
    REQUIRE_TRUE(DataTypeUtils::isZ(ia->dataType()), 0,
                 "PickList: indices must be an integer type, got %s",
                 DataTypeUtils::asString(ia->dataType()).c_str());
    for (LongType e = 0; e < ia->lengthOf(); e++) indices.emplace_back(ia->e<LongType>(e));
  } else if (block.getIArguments()->size() > 0) {
    indices = *(block.getIArguments());
  } else
    return Status::BAD_ARGUMENTS;

  REQUIRE_TRUE(list->height() > 0, 0, "PickList: number of elements in list should be positive prior to Pick call");
  // Same rule as read_list / gather_list (NDArrayList::readRaw): every index must
  // name a chunk that was written. Negative, out-of-range and never-written
  // indices are rejected (list ops do not clamp or wrap). The upper bound is the
  // DENSE length (denseLength(), one past the highest written index) -- height()'s
  // sparse written-chunk count would wrongly reject a valid trailing index from a
  // non-contiguous list (e.g. writes at 0, 2, 5 give height()==3 but index 5 is
  // valid and denseLength()==6).
  for (auto& v : indices) {
    REQUIRE_TRUE(v >= 0 && v < list->denseLength() && list->isWritten(static_cast<int>(v)), 0,
                 "PickList: requested index [%lld] wasn't written yet (list dense length %i)", (long long)v,
                 list->denseLength());
  }
  auto result = list->pick(indices);

  //            OVERWRITE_RESULT(result);
  setupResult(result, block);
  return Status::OK;
}
// The indices (input 1) are read as numbers. DeclarableOp::registerTypes' same-mode default is kept; every type set
// stays empty (any array).
DECLARE_TYPES(pick_list) {
  getOpDescriptor()->setSameMode(true);
  getOpDescriptor()->addInputRole(InputRole::CONTROL, {1}, 2);
}
}  // namespace ops
}  // namespace sd

#endif
