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
// Created by raver119 on 12.10.2017.
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_minimum)

#include <ops/declarable/headers/broadcastable.h>
#include <ops/declarable/generic/helpers/BroadcastHelper.h>
#include <ops/declarable/helpers/minimax.h>
#include <ops/declarable/helpers/widened_gradient_operands.h>

namespace sd {
namespace ops {
BROADCASTABLE_OP_IMPL(minimum, 0, 0) {
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);
  auto z = OUTPUT_VARIABLE(0);

  BROADCAST_CHECK_EMPTY(x, y, z);

  // Fast path: same shape - skip BroadcastHelper dispatch overhead
  if (x->isSameShape(y)) {
    x->applyPairwiseTransform(pairwise::MinPairwise, y, z, nullptr);
    return Status::OK;
  }

  // Fast path: scalar broadcast - common for clamping (e.g., minimum(x, max_val))
  if (y->isScalar()) {
    x->applyScalarArr(scalar::MinPairwise, y, z);
    return Status::OK;
  }
  if (x->isScalar()) {
    y->applyScalarArr(scalar::MinPairwise, x, z);
    return Status::OK;
  }

  auto tZ = BroadcastHelper::broadcastApply(BROADCAST(MinPairwise), x, y, z);
  if (tZ == nullptr)
    return Status::KERNEL_FAILURE;
  else if (tZ != z) {
    OVERWRITE_RESULT(tZ);
  }

  return Status::OK;
}

DECLARE_TYPES(minimum) {
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedInputTypes(1, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedOutputTypes(0, INHERIT)
      ->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
  // Unlike add/divide in this directory, this body has no hand-rolled cast:
  // a mismatched x/y reaches applyPairwiseTransform/applyScalarArr/
  // BroadcastHelper's single-type fast-path kernels directly, which (per
  // add.cpp's own comment) misread memory rather than reject. See ADR-0131
  // 2026-11-08.
  getOpDescriptor()->setValueInputs({0, 1});
}

DECLARE_TYPES(minimum_bp) {
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS})
      ->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
  // No VALUE inputs. Converting x, y and dL/dz to dL/dx's type narrowed a wider y and decided ties the forward never
  // had. The body compares x and y in the forward's type and rounds each share into its gradient's type once
  // (helpers/impl/minimax.cpp).
}

CUSTOM_OP_IMPL(minimum_bp, 3, 2, false, 0, 0) {
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);
  auto epsNext = INPUT_VARIABLE(2);

  auto gradX = OUTPUT_VARIABLE(0);
  auto gradY = OUTPUT_VARIABLE(1);
  helpers::minimumBPFunctor(block.launchContext(), x, y, epsNext, gradX, gradY);
  return Status::OK;
}

DECLARE_SHAPE_FN(minimum_bp) {
  // dL/dx and dL/dy have x's and y's shapes. Each keeps its operand's type whenever that type is floating; an integer
  // or boolean operand's gradient takes the joined floating type of x, y and dL/dz (widened_gradient_operands.h),
  // which the floating-only output admits.
  return helpers::widenedOperandGradientShapes(*this->getOpDescriptor(), *inputShape, 2);
}
}  // namespace ops
}  // namespace sd

#endif
