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
// @author Oleh Semeniv (oleg.semeniv@gmail.com)
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_Pow)

#include <ops/declarable/headers/broadcastable.h>
#include <ops/declarable/generic/helpers/BroadcastHelper.h>
#include <ops/declarable/helpers/widened_gradient_operands.h>

namespace sd {
namespace ops {
BROADCASTABLE_OP_IMPL(Pow, 0, 0) {
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);
  auto z = OUTPUT_VARIABLE(0);

  BROADCAST_CHECK_EMPTY(x, y, z);

  // Fast path: same shape - skip BroadcastHelper dispatch overhead
  if (x->isSameShape(y)) {
    x->applyPairwiseTransform(pairwise::Pow, y, z, nullptr);
    return Status::OK;
  }

  // Fast path: scalar exponent - common for square (x^2), sqrt (x^0.5), etc.
  if (y->isScalar()) {
    x->applyScalarArr(scalar::Pow, y, z);
    return Status::OK;
  }
  // Note: scalar base (x->isScalar()) is uncommon, use broadcast path

  auto tZ = BroadcastHelper::broadcastApply({scalar::Pow, pairwise::Pow, broadcast::Pow}, x, y, z);
  if (tZ == nullptr)
    return Status::KERNEL_FAILURE;
  else if (tZ != z) {
    OVERWRITE_RESULT(tZ);
  }

  return Status::OK;
}

DECLARE_TYPES(Pow) {
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS})
      ->setAllowedInputTypes(1, {ALL_FLOATS, ALL_INTS})
      ->setAllowedOutputTypes(0, {ALL_FLOATS, ALL_INTS})
      ->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
}

CUSTOM_OP_IMPL(Pow_bp, 3, 2, false, 0, 0) {
  // A call whose gradients keep their operands' types computes on the operands as given; one that widens (an integer
  // x or y) computes with each non-floating operand, dL/dz included, converted to the joined floating type the widened
  // gradients have (widened_gradient_operands.h), so x^y, log(x) and y*x^(y-1) are computed, not truncated.
  const std::vector<NDArray*> given = {INPUT_VARIABLE(0), INPUT_VARIABLE(1), INPUT_VARIABLE(2)};
  helpers::WidenedGradientOperands operands(*this->getOpDescriptor(), given,
                                            helpers::rejectsAGradientOperandType(given, 2), block.launchContext());
  auto x = operands[0];
  auto y = operands[1];
  auto dLdz = operands[2];

  auto dLdx = OUTPUT_VARIABLE(0);
  auto dLdy = OUTPUT_VARIABLE(1);

   LongType* dLdzShapeInfo = nullptr;
  const bool areShapesBroadcastable =
      ShapeUtils::evalBroadcastShapeInfo(x->shapeInfo(), y->shapeInfo(), true, dLdzShapeInfo, block.getWorkspace());
  REQUIRE_TRUE(areShapesBroadcastable, 0,
               "POW_BP OP: the shapes of x %s"
               " and y %s are not suitable for broadcast !",
               ShapeUtils::shapeAsString(x).c_str(), ShapeUtils::shapeAsString(y).c_str());
  REQUIRE_TRUE(shape::equalsSoft(dLdz->shapeInfo(), dLdzShapeInfo), 0,
               "POW_BP OP: wrong shape of next epsilon array (dLdOut),"
               " expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(dLdzShapeInfo).c_str(), ShapeUtils::shapeAsString(dLdz).c_str());

  // dL/dy = x^y * log(x) * dL/dz
  auto temp = x->applyTrueBroadcast(BroadcastOpsTuple::Pow(), y);  // a = x^y
  x->applyTransform(transform::Log, dLdx);                         // b = log(x)
  dLdx->applyScalar(scalar::ReplaceNans, 0, dLdx);
  *temp *= *dLdx;  // c = b*a
  *temp *= *dLdz;  // dL/dy = c * dL/dz
  if (dLdy->isSameShape(*dLdz)) {
    dLdy->assign(temp);
  } else {
    std::vector<LongType> axesForY = ShapeUtils::evalBroadcastBackwardAxis(y->shapeInfo(), dLdz->shapeInfo());
    NDArray *dLdyTemp = temp->reduceAlongDimension(reduce::Sum, &axesForY);
    dLdy->assign(dLdyTemp);  // dL/dy = sum(c * dL/dz)
    delete dLdyTemp;
  }

  // dL/dx = y*x^(y-1) * dL/dz
  x->applyTrueBroadcast(BroadcastOpsTuple::PowDerivative(), y, temp);  // a = y*x^(y-1)
  *temp *= *dLdz;                                                        // dLdx = a*dL/dz

  if (dLdx->isSameShape(*dLdz)) {
    dLdx->assign(temp);  // dLdx = a*dL/dz
  } else {
    std::vector<LongType> axesForX = ShapeUtils::evalBroadcastBackwardAxis(x->shapeInfo(), dLdz->shapeInfo());
    NDArray *dLdxTemp = temp->reduceAlongDimension(reduce::Sum, &axesForX);
    dLdx->assign(dLdxTemp);  // dLdx = a*dL/dz
    delete dLdxTemp;
  }

  delete temp;
  return Status::OK;
}

DECLARE_SHAPE_FN(Pow_bp) {
  // dL/dx and dL/dy have x's and y's shapes. Each keeps its operand's type whenever that type is floating; an integer
  // operand's gradient takes the joined floating type of x, y and dL/dz (widened_gradient_operands.h), which the
  // floating-only output admits.
  return helpers::widenedOperandGradientShapes(*this->getOpDescriptor(), *inputShape, 2);
}

DECLARE_TYPES(Pow_bp) {
  // The gradients reduce over the axes each operand broadcasts along, so the op states the reduction
  // category trait (the KernelSpec category gate reads it), as maximum_bp and prelu_bp do.
  getOpDescriptor()
      ->setAllowedInputTypes({ALL_FLOATS, ALL_INTS})
      ->setAllowedOutputTypes({ALL_FLOATS})
      ->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}

}  // namespace ops
}  // namespace sd

#endif
