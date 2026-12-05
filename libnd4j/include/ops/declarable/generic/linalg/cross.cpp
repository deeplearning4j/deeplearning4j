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
//  @author raver119@gmail.com
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_cross)

#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/cross.h>

namespace sd {
namespace ops {
DECLARE_TYPES(cross) {

  getOpDescriptor()
      ->setAllowedInputTypes({ALL_INTS, ALL_FLOATS})
      ->setAllowedOutputTypes({ALL_INTS, ALL_FLOATS})
      ->setSameMode(true);
  // cross IS a per-element map (every output position c_k is a pure
  // function of a/b read at nearby positions along the last axis -- a
  // length-3 stencil, helpers::cross/crossBatched), so OP_TRAIT_BINARY_
  // ELEMENTWISE is truthful for admission/category purposes. What it is
  // NOT is a same-position read: c_k reads a/b at (k+1) and (k+2) mod 3,
  // never at k itself. OP_TRAIT_OFFSET_READ records that distinction so
  // FusionPass.cpp's isElementwiseSlot() and NativePlanCompiler.cpp's
  // in-place aliasing pass can veto same-position chain/alias membership
  // without having to mislabel the category. See the KernelSpec row
  // (KernelSpecOpTable.cpp): category BINARY_ELEMENTWISE, usesOffsetRead
  // true, body built from ExprGraph::inputShifted().
  getOpDescriptor()->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_OFFSET_READ);
}

OP_IMPL(cross, 2, 1, false) {
  auto a = INPUT_VARIABLE(0);
  auto b = INPUT_VARIABLE(1);

  REQUIRE_TRUE(a->lengthOf() == b->lengthOf(), 0, "Cross: A and B lengths should match");
  REQUIRE_TRUE(a->rankOf() >= 1 && b->rankOf() >= 1, 0, "Cross: A and B should have rank >= 1");

  REQUIRE_TRUE(a->isSameShape(b), 0, "Cross: A and B should have equal shape");
  REQUIRE_TRUE(a->sizeAt(-1) == 3, 0, "Cross: outer dimension of A and B should be equal to 3");

  auto o = OUTPUT_VARIABLE(0);

  if (a->lengthOf() == 3) {
    helpers::cross(block.launchContext(), a, b, o);
  } else {
    helpers::crossBatched(block.launchContext(), a, b, o);
  }

  return Status::OK;
}
}  // namespace ops
}  // namespace sd

#endif
