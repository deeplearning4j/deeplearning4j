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
#if NOT_EXCLUDED(OP_Assert)

#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/axis.h>

namespace sd {
namespace ops {
OP_IMPL(Assert, 1, 1, false) {
  auto x = INPUT_VARIABLE(0);
  auto z = OUTPUT_VARIABLE(0);

  // The condition is element 0. A numeric, BOOL or FP8 element holds when it is nonzero (e<bool>); a string element
  // (UTF8 / UTF16 / UTF32: e<std::string> re-encodes UTF16 and UTF32) holds when it is non-empty.
  const bool holds = x->isS() ? !x->e<std::string>(0).empty() : x->e<bool>(0);
  REQUIRE_TRUE(holds, 0, "Assertion failed for node [%i]\n", block.getNodeId());

  // A held assertion passes its condition through. The output is same mode (x's shape and type), and the op declares
  // OP_TRAIT_FULLY_WRITING, which lets a plan hand it a reused buffer without zero-filling it, so every element is
  // written here, as identity does (assign copies string buffers too). An in-place call, or an output that is x itself,
  // already holds it.
  if (!block.isInplace() && z != x) z->assign(x);

  return sd::Status::OK;
}
DECLARE_TYPES(Assert) { getOpDescriptor()->setAllowedInputTypes(DataType::ANY)->setSameMode(true);  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING | OP_TRAIT_DATA_DEPENDENT); }
}  // namespace ops
}  // namespace sd

#endif
