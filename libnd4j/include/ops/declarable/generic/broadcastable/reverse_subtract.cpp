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
#if NOT_EXCLUDED(OP_reversesubtract)

#include <ops/declarable/headers/broadcastable.h>
#include <ops/declarable/generic/helpers/BroadcastHelper.h>
#include <ops/declarable/helpers/widened_gradient_operands.h>

namespace sd {
namespace ops {
BROADCASTABLE_OP_IMPL(reversesubtract, 0, 0) {
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);
  auto z = OUTPUT_VARIABLE(0);

  BROADCAST_CHECK_EMPTY(x, y, z);

  auto tZ = BroadcastHelper::broadcastApply(BROADCAST(ReverseSubtract), x, y, z);
  if (tZ == nullptr)
    return Status::KERNEL_FAILURE;
  else if (tZ != z) {
    OVERWRITE_RESULT(tZ);
  }

  return Status::OK;
}
DECLARE_SYN(RSub, reversesubtract);

DECLARE_TYPES(reversesubtract) {
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedInputTypes(1, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedOutputTypes(0, INHERIT)
      ->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
  // BroadcastHelper's single-type fast-path kernels get x/y directly with no
  // cast; a mismatch misreads memory rather than rejects (see add.cpp's
  // comment on the same kernels). ADR-0131 2026-11-08.
  getOpDescriptor()->setValueInputs({0, 1});
}

CUSTOM_OP_IMPL(reversesubtract_bp, 3, 2, false, 0, 0) {
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);
  auto epsNext = INPUT_VARIABLE(2);

  auto gradX = OUTPUT_VARIABLE(0);
  auto gradY = OUTPUT_VARIABLE(1);

  // dL/dx = -dL/dz. applyTransform(Neg) needs its source and target in one type, and dL/dx has x's type, or the
  // joined floating type for an integer or boolean x (the shape function below), so it can differ from dL/dz's. Assign
  // (which casts) into dL/dx, then negate in place in its own type, as subtract_bp does: rounding to nearest is
  // sign-symmetric, so -cast(v) == cast(-v) exactly.
  auto negateInto = [](NDArray* src, NDArray* dst) {
    if (src->dataType() == dst->dataType()) {
      src->applyTransform(transform::Neg, dst);
    } else {
      dst->assign(src);
      dst->applyTransform(transform::Neg, dst);
    }
  };

  if (x->isSameShape(y)) {
    // PWT case case
    negateInto(epsNext, gradX);
    gradY->assign(epsNext);
  } else if (y->isScalar()) {
    // scalar case
    auto tmp = epsNext->reduceNumber(reduce::Sum);
    gradY->assign(tmp);
    delete tmp;
    negateInto(epsNext, gradX);
  } else {
    // broadcastable
    auto axisX = ShapeUtils::evalBroadcastBackwardAxis(x->shapeInfo(), epsNext->shapeInfo());
    auto axisY = ShapeUtils::evalBroadcastBackwardAxis(y->shapeInfo(), epsNext->shapeInfo());

    if (axisX.size() > 0) {
      auto sum = epsNext->reduceAlongDimension(reduce::Sum, &axisX);
      negateInto(sum, gradX);
      delete sum;
    } else {
      negateInto(epsNext, gradX);
    }

    if (axisY.size() > 0) {
      auto sum = epsNext->reduceAlongDimension(reduce::Sum, &axisY);
      gradY->assign(sum);
      delete sum;
    } else {
      gradY->assign(epsNext);
    }
  }

  return Status::OK;
}

DECLARE_SHAPE_FN(reversesubtract_bp) {
  // dL/dx and dL/dy have x's and y's shapes. Each keeps its operand's type whenever that type is floating; an integer
  // or boolean operand's gradient takes the joined floating type of x, y and dL/dz (widened_gradient_operands.h),
  // which the floating-only output admits. The body casts dL/dz into each gradient.
  return helpers::widenedOperandGradientShapes(*this->getOpDescriptor(), *inputShape, 2);
}

DECLARE_TYPES(reversesubtract_bp) {
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  // Same-position gradients of x and y (summed over each operand's broadcast axes), as subtract_bp states.
  getOpDescriptor()->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}
}  // namespace ops
}  // namespace sd

#endif
