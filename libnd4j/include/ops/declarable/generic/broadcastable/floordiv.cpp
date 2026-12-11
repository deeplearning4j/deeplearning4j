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
#if NOT_EXCLUDED(OP_floordiv)

#include <ops/declarable/headers/broadcastable.h>
#include <ops/declarable/generic/helpers/BroadcastHelper.h>
#include <ops/declarable/helpers/widened_gradient_operands.h>

namespace sd {
namespace ops {
BROADCASTABLE_OP_IMPL(floordiv, 0, 0) {
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);
  auto z = OUTPUT_VARIABLE(0);

  BROADCAST_CHECK_EMPTY(x, y, z);

  // A zero divisor is defined for every dtype: the FloorDiv functor (op_macros_special.h,
  // DECLARE_FLOOR_DIVISION_OP) divides in double and narrows through the saturating sd::sd_cast
  // (NaN -> 0, +-inf -> the bounds of Z), so no divisor value is rejected here.

  // Fast path: same shape - skip BroadcastHelper dispatch overhead
  if (x->isSameShape(y)) {
    x->applyPairwiseTransform(pairwise::FloorDiv, y, z, nullptr);
    return Status::OK;
  }

  // Fast path: scalar or effectively-scalar (length 1) divisor
  const auto yLen = y->lengthOf();
  if (yLen == 1) {
    x->applyScalarArr(scalar::FloorDiv, y, z);
    return Status::OK;
  }

  // Fast path: 1D-like divisor broadcast along last dimension
  const auto xRank = x->rankOf();
  const auto yRank = y->rankOf();

  if (xRank > 1 && yLen == x->sizeAt(-1)) {
    bool compatible = true;
    for (int i = 0; i < yRank - 1; i++) {
      if (y->sizeAt(i) != 1) { compatible = false; break; }
    }
    if (compatible && (yRank == 1 || y->sizeAt(-1) == x->sizeAt(-1))) {
      std::vector<sd::LongType> dims = {xRank - 1};
      if (yRank > 1) {
        std::vector<sd::LongType> yShape = {yLen};
        auto yReshaped = y->reshape(y->ordering(), yShape, false);
        x->applyBroadcast(broadcast::FloorDiv, &dims, yReshaped, z);
        delete yReshaped;
      } else {
        x->applyBroadcast(broadcast::FloorDiv, &dims, y, z);
      }
      return Status::OK;
    }
  }

  auto tZ = BroadcastHelper::broadcastApply(
      BroadcastOpsTuple::custom(scalar::FloorDiv, pairwise::FloorDiv, broadcast::FloorDiv), x, y, z);
  if (tZ == nullptr)
    return Status::KERNEL_FAILURE;
  else if (tZ != z) {
    OVERWRITE_RESULT(tZ);
  }

  return Status::OK;
}

DECLARE_TYPES(floordiv) {
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedInputTypes(1, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedOutputTypes(0, INHERIT)
      ->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
}

DECLARE_TYPES(floordiv_bp) {
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  // Same-position gradients of x and y (summed over each operand's broadcast axes), as add_bp states.
  getOpDescriptor()->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}

CUSTOM_OP_IMPL(floordiv_bp, 3, 2, false, 0, 0) {
  // PLEASE NOTE: we're just passing eps down the line here
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);
  auto epsNext = INPUT_VARIABLE(2);

  auto gradX = OUTPUT_VARIABLE(0);
  auto gradY = OUTPUT_VARIABLE(1);

  float zero = 0.0f;
  gradY->assign(zero);
  gradX->assign(zero);

  return Status::OK;
}

DECLARE_SHAPE_FN(floordiv_bp) {
  // dL/dx and dL/dy (both zero) have x's and y's shapes. Each keeps its operand's type whenever that type is floating;
  // an integer or boolean operand's gradient takes the joined floating type of x, y and dL/dz
  // (widened_gradient_operands.h), which the floating-only output admits.
  return helpers::widenedOperandGradientShapes(*this->getOpDescriptor(), *inputShape, 2);
}
}  // namespace ops
}  // namespace sd

#endif
