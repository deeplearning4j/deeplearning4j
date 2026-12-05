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
#if NOT_EXCLUDED(OP_size_list)

#include <array/NDArrayFactory.h>
#include <ops/declarable/headers/list.h>

namespace sd {
namespace ops {
LIST_OP_IMPL(size_list, 1, 1, 0, 0) {
  auto list = INPUT_LIST(0);
  REQUIRE_TRUE(list != nullptr, 0, "size_list: input 0 must be a list (TensorArray handle or flow)");

  // Dense size (one past the highest written index), matching java.util.ArrayList#size()
  // as the Java emulation (InferenceSession#getOutputsHelperTensorArrayOps) uses it and
  // therefore TF TensorArraySizeV3 -- not list->height(), the sparse count of chunks
  // actually written, which under-counts whenever earlier writes skipped an index.
  auto result = NDArrayFactory::create_<int>(list->denseLength(), block.launchContext());

  // OVERWRITE_RESULT(result);
  setupResult(result, block);
  return Status::OK;
}
// No input is read as a number. DeclarableOp::registerTypes' same-mode default is kept; every type set stays empty.
DECLARE_TYPES(size_list) { getOpDescriptor()->setSameMode(true); }
DECLARE_SYN(TensorArraySizeV3, size_list);
DECLARE_SYN(tensorarraysizev3, size_list);
}  // namespace ops
}  // namespace sd

#endif
