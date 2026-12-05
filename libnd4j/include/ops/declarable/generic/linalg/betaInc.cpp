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
#if NOT_EXCLUDED(OP_betainc)

#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/betaInc.h>

namespace sd {
namespace ops {

DECLARE_TYPES(betainc) {
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS})->setSameMode(true);
  // betainc(a, b, x) is one same-position function of three operands (helpers/betaInc.h), like select / where.
  getOpDescriptor()->addTraits(OP_TRAIT_TERNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
}

CONFIGURABLE_OP_IMPL(betainc, 3, 1, false, 0, 0) {
  auto a = INPUT_VARIABLE(0);
  auto b = INPUT_VARIABLE(1);
  auto x = INPUT_VARIABLE(2);
  auto output = OUTPUT_VARIABLE(0);

  // just skip op if input is empty: the fill goes to the output, never into the caller's input x
  if (x->isEmpty()) {
    *output = DataTypeUtils::nanOrZero<float>();
    return Status::OK;
  }

  REQUIRE_TRUE(a->isSameShape(b) && a->isSameShape(x), 0,
               "CONFIGURABLE_OP betainc: all three input arrays must have the same shapes, bit got a=%s, b=%s and x=%s "
               "instead !",
               ShapeUtils::shapeAsString(a).c_str(), ShapeUtils::shapeAsString(b).c_str(),
               ShapeUtils::shapeAsString(x).c_str());

  LongType arrLen = a->lengthOf();

  for (LongType i = 0; i < arrLen; ++i) {
    // Checked at the input's own precision (e<double> is exact for every float storage): a FLOAT read underflowed a
    // small DOUBLE a or b to 0 and rounded a DOUBLE x just above 1 down to 1.
    REQUIRE_TRUE(a->e<double>(i) > 0.0, 0, "BETAINC op: arrays a array must contain only elements > 0 !");
    REQUIRE_TRUE(b->e<double>(i) > 0.0, 0, "BETAINC op: arrays b array must contain only elements > 0 !");
    REQUIRE_TRUE(0.0 <= x->e<double>(i) && x->e<double>(i) <= 1.0, 0,
                 "BETAINC op: all elements of x array must be within [0, 1] range!");
  }

  helpers::betaInc(block.launchContext(), *a, *b, *x, *output);

  return Status::OK;
}

DECLARE_SYN(BetaInc, betainc);
DECLARE_SYN(betaInc, betainc);

}  // namespace ops
}  // namespace sd

#endif
