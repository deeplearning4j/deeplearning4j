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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 06.12.2017
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_diag)

#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/diag.h>

namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(diag, 1, 1, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  // input validation
  REQUIRE_TRUE(input->rankOf() <= 3, 0, "CUSTOM_OP diag: rank of input array must be <= 3 !, but got %i instead",
               input->rankOf());
  // String outputs are rewritten with "" off-diagonal fill inside diagFunctor; scalar numeric assign fails on UTF* dtypes.
  if (!output->isS()) {
    int zero = 0;
    output->assign(zero);
  }

  helpers::diagFunctor(block.launchContext(), input, output);

  return Status::OK;
}

DECLARE_SYN(MatrixDiag, diag);

DECLARE_TYPES(diag) {
  // ADR-0203 section 2: every output element is a copy of one input element or the +0 fill.
  getOpDescriptor()->addTraits(OP_TRAIT_STRUCTURAL_MOVE);
  getOpDescriptor()->setAllowedInputTypes(ANY)->setSameMode(true);
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING);
}

//////////////////////////////////////////////////////////////////////////
DECLARE_SHAPE_FN(diag) {
  LongType* inputShapeInfo = inputShape->at(0);

  return SHAPELIST(ShapeUtils::evalDiagShapeInfo(inputShapeInfo, block.workspace()));
}

}  // namespace ops
}  // namespace sd

#endif
