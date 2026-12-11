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
#if NOT_EXCLUDED(OP_reversemod)

#include <ops/declarable/headers/broadcastable.h>
#include <ops/declarable/generic/helpers/BroadcastHelper.h>
#include <ops/declarable/helpers/widened_gradient_operands.h>

namespace sd {
namespace ops {
BROADCASTABLE_OP_IMPL(reversemod, 0, 0) {
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);
  auto z = OUTPUT_VARIABLE(0);

  BROADCAST_CHECK_EMPTY(x, y, z);

  auto tZ = BroadcastHelper::broadcastApply(BROADCAST(ReverseMod), x, y, z);
  if (tZ == nullptr)
    return Status::KERNEL_FAILURE;
  else if (tZ != z) {
    OVERWRITE_RESULT(tZ);
  }

  return Status::OK;
}

DECLARE_TYPES(reversemod) {
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedInputTypes(1, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedOutputTypes(0, INHERIT);
  // BroadcastHelper's single-type fast-path kernels get x/y directly with no
  // cast; a mismatch misreads memory rather than rejects (see add.cpp's
  // comment on the same kernels). ADR-0131 2026-11-08.
  getOpDescriptor()->setValueInputs({0, 1});
}

DECLARE_TYPES(reversemod_bp) {
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  // Same-position gradients of x and y (summed over each operand's broadcast axes), as add_bp states.
  getOpDescriptor()->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}

CUSTOM_OP_IMPL(reversemod_bp, 3, 2, false, 0, 0) {
  // PLEASE NOTE: we're just passing eps down the line here
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);
  auto epsNext = INPUT_VARIABLE(2);

  auto gradX = OUTPUT_VARIABLE(0);
  auto gradY = OUTPUT_VARIABLE(1);
  float assign = 0.0f;
  gradY->assign(assign);
  gradX->assign(assign);

  return Status::OK;
}

DECLARE_SHAPE_FN(reversemod_bp) {
  // dL/dx and dL/dy (both zero) have x's and y's shapes. Each keeps its operand's type whenever that type is floating;
  // an integer or boolean operand's gradient takes the joined floating type of x, y and dL/dz
  // (widened_gradient_operands.h), which the floating-only output admits.
  return helpers::widenedOperandGradientShapes(*this->getOpDescriptor(), *inputShape, 2);
}
}  // namespace ops
}  // namespace sd

#endif
