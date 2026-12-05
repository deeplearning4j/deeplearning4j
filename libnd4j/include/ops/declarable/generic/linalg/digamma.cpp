/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
// @author Yurii Shyrma (iuriish@yahoo.com)
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_digamma)

#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/gammaMathFunc.h>

namespace sd {
namespace ops {

CONFIGURABLE_OP_IMPL(digamma, 1, 1, false, 0, 0) {
  auto x = INPUT_VARIABLE(0);
  auto z = OUTPUT_VARIABLE(0);
  if (x->isEmpty()) {
  return Status::OK;
  }
  helpers::diGamma(block.launchContext(), *x, *z);

  return Status::OK;
}

DECLARE_TYPES(digamma) {
  // x is a VALUE input: DeclarableOp::execute converts an integer or bool x to z's floating type before the body
  // (ADR-0131), so the floating diGamma helpers compute it; pickOutputDataType gives such an x the default floating
  // output. Numeric/BOOL + legalized FP8 via WIDEN_COMPUTE; strings are excluded.
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()->setValueInputs({0});
}

}  // namespace ops
}  // namespace sd

#endif
