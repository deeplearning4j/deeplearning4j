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
#if NOT_EXCLUDED(OP_identity)

#include <ops/declarable/headers/activations.h>

namespace sd {
namespace ops {
OP_IMPL(identity, 1, 1, true) {
  auto z = OUTPUT_VARIABLE(0);

  if (!block.isInplace()) {
    auto first = INPUT_VARIABLE(0);

    // we hope for memcpy here
    z->assign(first);
  }

  return Status::OK;
}
DECLARE_SYN(linear, identity);

DECLARE_TYPES(identity) {
  getOpDescriptor()->setAllowedInputTypes(0, ANY)->setSameMode(true);
  getOpDescriptor()->addTraits(OP_TRAIT_IDENTITY | OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
}

CUSTOM_OP_IMPL(identity_bp, 2, 1, true, 0, 0) {
  auto epsilon = INPUT_VARIABLE(1);
  auto z = OUTPUT_VARIABLE(0);

  z->assign(epsilon);

  return Status::OK;
}
DECLARE_SYN(LinearGrad, identity_bp);

// The gradient of identity is dL/dz itself, so the output takes input 1's shape, order and
// type; input 0 (x) only names the forward operand and may be of any type. A D-argument
// overrides the type, as in every OP_IMPL shape function.
DECLARE_SHAPE_FN(identity_bp) {
  auto gradient = inputShape->at(1);
  const DataType dtype = block.numD() > 0 ? block.getDArguments()->at(0) : ArrayOptions::dataType(gradient);
  return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(
      dtype, shape::order(gradient), shape::rank(gradient), shape::shapeOf(gradient), shape::extra(gradient)));
}

// No OP_TRAIT_IDENTITY: that trait states that the output aliases input 0, and plan compilers
// then hand the op input 0's array as its output. identity_bp writes input 1 instead.
// No OP_TRAIT_UNARY_ELEMENTWISE either: that trait is a same-position map of INPUT 0 (the chain value FusionPass's
// isElementwiseSlot / canChainAfter thread through input 0, and the buffer NativePlanCompiler aliases in place), while
// identity_bp has two required inputs and returns input 1 -- its output takes input 1's shape (above), and input 0 is
// never read.
DECLARE_TYPES(identity_bp) {
  // FP8 (ADR-0166): x is ANY and no VALUE input; an FP8 x converts exactly to FLOAT32.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedInputTypes(1, {ALL_FLOATS})
      ->setAllowedOutputTypes(0, {ALL_FLOATS});
}
}  // namespace ops
}  // namespace sd

#endif
