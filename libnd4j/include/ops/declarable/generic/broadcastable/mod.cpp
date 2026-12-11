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
#if NOT_EXCLUDED(OP_mod)

#include <ops/declarable/headers/broadcastable.h>
#include <ops/declarable/generic/helpers/BroadcastHelper.h>

namespace sd {
namespace ops {
BROADCASTABLE_OP_IMPL(mod, 0, 0) {
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);
  auto z = OUTPUT_VARIABLE(0);

  BROADCAST_CHECK_EMPTY(x, y, z);

  // Fast path: same shape - skip BroadcastHelper dispatch overhead
  if (x->isSameShape(y)) {
    x->applyPairwiseTransform(pairwise::Mod, y, z, nullptr);
    return Status::OK;
  }

  auto tZ = BroadcastHelper::broadcastApply(BROADCAST(Mod), x, y, z);
  if (tZ == nullptr)
    return Status::KERNEL_FAILURE;
  else if (tZ != z) {
    OVERWRITE_RESULT(tZ);
  }

  return Status::OK;
}

DECLARE_TYPES(mod) {
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedInputTypes(1, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedOutputTypes(0, INHERIT)
      ->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
}

DECLARE_TYPES(mod_bp) {
  // FP8 (ADR-0166): as add_bp, a custom op the broadcastable class rule does not reach.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  // Same-position gradients of x and y (summed over each operand's broadcast axes), as add_bp states.
  getOpDescriptor()->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})->setAllowedInputTypes(1, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedInputTypes(2, {ALL_FLOATS})->setAllowedOutputTypes({ALL_FLOATS})
      ->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}

CUSTOM_OP_IMPL(mod_bp, 3, 2, false, 0, 0) {
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);
  auto epsNext = INPUT_VARIABLE(2);

  auto gradX = OUTPUT_VARIABLE(0);
  auto gradY = OUTPUT_VARIABLE(1);
  const auto gradType = gradX->dataType();
  auto xCast = x->dataType() == gradType ? nullptr : x->cast(gradType);
  auto yCast = y->dataType() == gradType ? nullptr : y->cast(gradType);
  auto epsCast = epsNext->dataType() == gradType ? nullptr : epsNext->cast(gradType);
  auto xWork = xCast == nullptr ? x : xCast;
  auto yWork = yCast == nullptr ? y : yCast;
  auto epsWork = epsCast == nullptr ? epsNext : epsCast;

  // trunc(x/y) = sign(x/y)*floor(abs(x/y)); TruncateDiv instead truncates
  // its operands to integers and therefore does not express this coefficient.
  NDArray contribution(epsWork->shapeInfo(), false, block.launchContext());
  NDArray quotientSign(epsWork->shapeInfo(), false, block.launchContext());
  BroadcastHelper::broadcastApply(BROADCAST(Divide), xWork, yWork, &contribution);
  contribution.applyTransform(transform::Sign, &quotientSign);
  contribution.applyTransform(transform::Abs, &contribution);
  contribution.applyTransform(transform::Floor, &contribution);
  contribution.applyPairwiseTransform(pairwise::Multiply, &quotientSign, &contribution);
  contribution.applyPairwiseTransform(pairwise::Multiply, epsWork, &contribution);
  contribution.applyTransform(transform::Neg, &contribution);

  auto axesX = ShapeUtils::evalBroadcastBackwardAxis(x->shapeInfo(), epsNext->shapeInfo());
  auto axesY = ShapeUtils::evalBroadcastBackwardAxis(y->shapeInfo(), epsNext->shapeInfo());
  if (axesX.empty()) {
    gradX->assign(epsWork);
  } else {
    auto sum = epsWork->reduceAlongDimension(reduce::Sum, &axesX);
    gradX->assign(sum);
    delete sum;
  }
  if (axesY.empty()) {
    gradY->assign(&contribution);
  } else {
    auto sum = contribution.reduceAlongDimension(reduce::Sum, &axesY);
    gradY->assign(sum);
    delete sum;
  }
  delete xCast;
  delete yCast;
  delete epsCast;

  return Status::OK;
}

// ADR-0166: the join (DataTypeUtils::pickPairwiseResultType/accumulatorType) now owns this
// decision; mod_bp's input 2 (eps) is {ALL_FLOATS}-only (DECLARE_TYPES(mod_bp) above), so x/y's
// join with it is always "different kind: float wins" whenever either is an integer, converging
// to the same DOUBLE-if-any-input-is-DOUBLE-else-FLOAT32 answer this hand-rolled comparison
// chain computed; using the canonical join keeps this in lockstep instead of a local copy.
static DataType modBpGradientType(DataType xType, DataType yType, DataType epsType) {
  auto type = DataTypeUtils::pickPairwiseResultType(xType, yType);
  type = DataTypeUtils::pickPairwiseResultType(type, epsType);
  return DataTypeUtils::isR(type) ? DataTypeUtils::accumulatorType(type) : type;
}

DECLARE_SHAPE_FN(mod_bp) {
  auto x = inputShape->at(0);
  auto y = inputShape->at(1);
  auto e = inputShape->at(2);

  LongType* broadcastShape = nullptr;
  REQUIRE_TRUE(ShapeUtils::evalBroadcastShapeInfo(x, y, true, broadcastShape, block.getWorkspace()), 0,
               "mod_bp: x and y must be broadcastable");
  REQUIRE_TRUE(shape::equalsSoft(e, broadcastShape), 0,
               "mod_bp: eps must have the forward broadcast shape");
  const auto gradType = modBpGradientType(ArrayOptions::dataType(x), ArrayOptions::dataType(y),
                                          ArrayOptions::dataType(e));
  return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(gradType, x),
                   ConstantShapeHelper::getInstance().createShapeInfo(gradType, y));
}
}  // namespace ops
}  // namespace sd

#endif
