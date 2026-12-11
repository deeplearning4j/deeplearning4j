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
// Created by raver119 on 23.11.17.
//

#include <system/op_boilerplate.h>
#include <array/NDArrayFactory.h>
#if NOT_EXCLUDED(OP_squaredsubtract)

#include <ops/declarable/headers/broadcastable.h>
#include <ops/declarable/generic/helpers/BroadcastHelper.h>
#include <ops/declarable/helpers/widened_gradient_operands.h>

namespace sd {
namespace ops {
BROADCASTABLE_OP_IMPL(squaredsubtract, 0, 0) {
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);
  auto z = OUTPUT_VARIABLE(0);

  BROADCAST_CHECK_EMPTY(x, y, z);

  // Fast path: same shape - skip BroadcastHelper dispatch overhead
  if (x->isSameShape(y)) {
    x->applyPairwiseTransform(pairwise::SquaredSubtract, y, z, nullptr);
    return Status::OK;
  }

  auto tZ = BroadcastHelper::broadcastApply(BROADCAST(SquaredSubtract), x, y, z);
  if (tZ == nullptr)
    return Status::KERNEL_FAILURE;
  else if (tZ != z) {
    OVERWRITE_RESULT(tZ);
  }

  return Status::OK;
}
DECLARE_SYN(squareddifference, squaredsubtract);

DECLARE_TYPES(squaredsubtract) {
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedInputTypes(1, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedOutputTypes(0, INHERIT)
      ->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
  // applyPairwiseTransform/BroadcastHelper's single-type fast-path kernels
  // get x/y directly with no cast; a mismatch misreads memory rather than
  // rejects (see add.cpp's comment on the same kernels). ADR-0131 2026-11-08.
  getOpDescriptor()->setValueInputs({0, 1});
}

CUSTOM_OP_IMPL(squaredsubtract_bp, 3, 2, false, 0, 0) {
  // A call whose gradients keep their operands' types computes on the operands as given; one that widens (an integer
  // or boolean x or y) computes with each non-floating operand, dL/dz included, converted to the joined floating type
  // the widened gradients have (widened_gradient_operands.h).
  const std::vector<NDArray*> given = {INPUT_VARIABLE(0), INPUT_VARIABLE(1), INPUT_VARIABLE(2)};
  helpers::WidenedGradientOperands operands(*this->getOpDescriptor(), given,
                                            helpers::rejectsAGradientOperandType(given, 2), block.launchContext());
  auto x = operands[0];
  auto y = operands[1];
  auto epsNext = operands[2];

  auto gradX = OUTPUT_VARIABLE(0);
  auto gradY = OUTPUT_VARIABLE(1);


  auto* ts = NDArrayFactory::create(x->dataType(), 2, block.launchContext());

  if (x->isSameShape(y)) {
    // PWT case case

    // X gradient
    auto* diff1 = (*x) - (*y);
    auto* temp1 = (*ts) * (*diff1);
    delete diff1;
    auto* gradXTemp = (*epsNext) * (*temp1);
    delete temp1;
    gradX->assign(gradXTemp);
    delete gradXTemp;

    // Y gradient
    auto* diff2 = (*y) - (*x);
    auto* temp2 = (*ts) * (*diff2);
    delete diff2;
    auto* gradYTemp = (*epsNext) * (*temp2);
    delete temp2;
    gradY->assign(gradYTemp);
    delete gradYTemp;

  } else if (y->isScalar()) {
    // scalar case
    // z = (x - y)^2 with scalar y: dz_i/dy = 2 * (y - x_i), so
    // gradY = sum_i(eps_i * 2 * (y - x_i)). This branch used to assign
    // sum(x) with no eps and no factor of 2 (the Y gradient of the
    // same-shape branch above, summed over the broadcast axis).
    auto* diff2 = (*y) - (*x);
    auto* temp2 = (*ts) * (*diff2);
    delete diff2;
    auto* gradYTemp = (*epsNext) * (*temp2);
    delete temp2;
    auto* gradYSum = gradYTemp->reduceNumber(reduce::Sum);
    delete gradYTemp;
    gradY->assign(gradYSum);
    delete gradYSum;

    // X gradient
    auto* diff3 = (*x) - (*y);
    auto* temp3 = (*ts) * (*diff3);
    delete diff3;
    auto* gradXTemp = (*epsNext) * (*temp3);
    delete temp3;
    gradX->assign(gradXTemp);
    delete gradXTemp;
  } else {
    // broadcast case

    auto* preX = x->dup(x->ordering());
    auto* preY = y->dup(y->ordering());

    auto* targetShape = epsNext->getShapeAsVector();

    preX->tileToShape(*targetShape, *preX);
    preY->tileToShape(*targetShape, *preY);
    delete targetShape;
    
    auto* diff4 = (*x) - (*y);
    auto* temp4 = (*ts) * (*diff4);
    delete diff4;
    auto* resX = (*epsNext) * (*temp4);
    delete temp4;
    preX->assign(resX);
    delete resX;
    
    auto* diff5 = (*y) - (*x);
    auto* temp5 = (*ts) * (*diff5);
    delete diff5;
    auto* resY = (*epsNext) * (*temp5);
    delete temp5;
    preY->assign(resY);
    delete resY;

    auto axisX = ShapeUtils::evalBroadcastBackwardAxis(x->shapeInfo(), epsNext->shapeInfo());
    auto axisY = ShapeUtils::evalBroadcastBackwardAxis(y->shapeInfo(), epsNext->shapeInfo());

    if (axisX.size() > 0) {
      auto* sum = preX->reduceAlongDimension(reduce::Sum, &axisX);
      gradX->assign(sum);
      delete sum;
    } else
      gradX->assign(preX);

    if (axisY.size() > 0) {
      auto* sum = preY->reduceAlongDimension(reduce::Sum, &axisY);
      gradY->assign(sum);
      delete sum;
    } else
      gradY->assign(preY);

    delete preX;
    delete preY;
  }

  delete ts;

  return Status::OK;
}

DECLARE_SHAPE_FN(squaredsubtract_bp) {
  // dL/dx and dL/dy have x's and y's shapes. Each keeps its operand's type whenever that type is floating; an integer
  // or boolean operand's gradient takes the joined floating type of x, y and dL/dz (widened_gradient_operands.h),
  // which the floating-only output admits.
  return helpers::widenedOperandGradientShapes(*this->getOpDescriptor(), *inputShape, 2);
}

DECLARE_TYPES(squaredsubtract_bp) {
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  // Same-position gradients of x and y (summed over each operand's broadcast axes), as subtract_bp states.
  getOpDescriptor()->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}

}  // namespace ops
}  // namespace sd

#endif
