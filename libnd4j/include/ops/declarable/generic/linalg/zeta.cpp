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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 12.12.2017
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_zeta)

#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/zeta.h>

namespace sd {
namespace ops {
CONFIGURABLE_OP_IMPL(zeta, 2, 1, false, 0, 0) {
  auto x = INPUT_VARIABLE(0);
  auto q = INPUT_VARIABLE(1);

  auto output = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(x->isSameShape(q), 0, "ZETA op: two input arrays must have the same shapes, bot got x=%s and q=%s !",
               ShapeUtils::shapeAsString(x).c_str(), ShapeUtils::shapeAsString(q).c_str());

  LongType arrLen = x->lengthOf();

  for (LongType i = 0; i < arrLen; ++i) {
    // Checked at the input's own precision (e<double> is exact for every float storage): a FLOAT read rounded the
    // DOUBLE x = 1 + 2^-52 to 1 and rejected an input inside the domain.
    REQUIRE_TRUE(x->e<double>(i) > 1.0, 0, "ZETA op: all elements of x array must be > 1 !");
    REQUIRE_TRUE(q->e<double>(i) > 0.0, 0, "ZETA op: all elements of q array must be > 0 !");
  }

  helpers::zeta(block.launchContext(), *x, *q, *output);

  return Status::OK;
}
DECLARE_SYN(Zeta, zeta);

DECLARE_TYPES(zeta) {
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS})->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
}
}  // namespace ops
}  // namespace sd

#endif
