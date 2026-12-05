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
#if NOT_EXCLUDED(OP_crelu)

#include <ops/declarable/headers/activations.h>
#include <ops/declarable/headers/transforms.h>
#include <ops/declarable/helpers/legacy_helpers.h>
#include <ops/declarable/helpers/transforms.h>
namespace sd {
namespace ops {
CUSTOM_OP_IMPL(crelu, 1, 1, false, 0, 0) {
  auto x = INPUT_VARIABLE(0);

  // The descriptor admits every type: any numeric or boolean type has an order to rectify, a string has none.
  REQUIRE_TRUE(!x->isS(), 0, "CRELU: input must be numeric or boolean, not a string");
  // The last axis is doubled, so a scalar has none to double.
  REQUIRE_TRUE(x->rankOf() >= 1, 0, "CRELU: input must have rank >= 1, but got a scalar");

  // A value that is never negative (unsigned, boolean) has relu(x) = x and relu(-x) = 0: its second half is zero and
  // nothing needs rectifying (negating it would wrap an unsigned value around instead).
  const bool neverNegative = x->dataType() == DataType::BOOL || DataTypeUtils::isUnsignedIntType(x->dataType());

  auto tmp = x->dup(x->ordering());
  if (neverNegative) {
    tmp->nullify();
  } else {
    tmp->applyTransform(transform::Neg, tmp);
  }

  auto z = OUTPUT_VARIABLE(0);

  helpers::concat(block.launchContext(), {x, tmp}, *z, x->rankOf() - 1);

  if (!neverNegative) {
    double threshold = 0.0;
    z->applyScalar(scalar::RELU, threshold, z);
  }

  STORE_RESULT(z);

  delete tmp;
  return Status::OK;
}

DECLARE_TYPES(crelu) {
  // FP8 values compute in FLOAT32 and round once (ADR-0166): Neg and RELU on the FP8 dup select no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  // Not OP_TRAIT_UNARY_ELEMENTWISE: that trait is a same-position map of one input into an output of its shape
  // (FusionPass's isElementwiseSlot, NativePlanCompiler's in-place alias and the chain consumers read it so), while
  // crelu concatenates relu(x) and relu(-x) along the last axis and so doubles that extent (DECLARE_SHAPE_FN below).
  // ACTIVATION stays: it is what makes input 0 this op's VALUE input (OpDescriptor::isValueInput).
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING | OP_TRAIT_ACTIVATION); getOpDescriptor()->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})->setSameMode(true); }

DECLARE_SHAPE_FN(crelu) {
  auto inShape = inputShape->at(0);
  // The last extent is doubled below: a scalar has none (shape.size() - 1 would wrap around).
  REQUIRE_TRUE(shape::rank(inShape) >= 1, 0, "CRELU: input must have rank >= 1, but got a scalar");
  std::vector<LongType> shape;
  for (int e = 0; e < shape::rank(inShape); e++) shape.emplace_back(shape::shapeOf(inShape)[e]);

  shape[shape.size() - 1] *= 2;
  auto newShape =
      ConstantShapeHelper::getInstance().createShapeInfo(ArrayOptions::dataType(inShape), shape::order(inShape), shape);

  return SHAPELIST(newShape);
}
}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_crelu)

// The backward op has its own selective-rendering guard: a build that keeps crelu_bp without the forward op (or the
// reverse) must still render the one it kept.
#if NOT_EXCLUDED(OP_crelu_bp)

#include <ops/declarable/headers/activations.h>
#include <ops/declarable/headers/transforms.h>
#include <ops/declarable/helpers/legacy_helpers.h>
#include <ops/declarable/helpers/transforms.h>
namespace sd {
namespace ops {
CUSTOM_OP_IMPL(crelu_bp, 2, 1, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto epsilonNext = INPUT_VARIABLE(1);
  auto epsilon = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(!input->isS(), 0, "CRELU_BP: input must be numeric or boolean, not a string");
  REQUIRE_TRUE(input->rankOf() >= 1, 0, "CRELU_BP: input must have rank >= 1, but got a scalar");

  // reluDerivative and concat_bp work in one floating type, the gradient's: an input of any other type (the
  // descriptor admits every type for input 0) is converted to it before the forward activation is rebuilt.
  NDArray* inputOwned = nullptr;
  NDArray* inputG = input;
  if (input->dataType() != epsilonNext->dataType()) {
    inputOwned = input->cast(epsilonNext->dataType());
    inputG = inputOwned;
  }

  // at first step we build fwd activation
  crelu op;
  auto tmpResult = op.evaluate({inputG});
  if (tmpResult.status() != Status::OK) {
    delete inputOwned;
    return tmpResult.status();
  }

  auto actv = tmpResult.at(0);

  // now we do RELU backward pass
  helpers::reluDerivative(block.launchContext(), actv, epsilonNext);
  // now we split updated array into 2 chunks along last dimension
  concat_bp opc;
  auto dec = opc.evaluate({inputG, inputG, actv}, {-1});
  if (dec.status() != Status::OK) {
    delete inputOwned;
    return dec.status();
  }

  // and now we subtract two parts of epsilons and pass result out
  auto pos = dec.at(0);
  auto neg = dec.at(1);

  // The difference has the gradient's type; an output of another floating type receives it from a temporary.
  if (epsilon->dataType() != pos->dataType()) {
    std::vector<LongType> shapeVector(epsilon->rankOf());
    for (int d = 0; d < epsilon->rankOf(); d++) shapeVector[d] = epsilon->sizeAt(d);
    NDArray* difference = new NDArray('c', shapeVector, pos->dataType(), block.launchContext());
    pos->applyPairwiseTransform(pairwise::Subtract, neg, difference);
    epsilon->assign(difference);
    delete difference;
  } else {
    pos->applyPairwiseTransform(pairwise::Subtract, neg, epsilon);
  }

  delete inputOwned;
  return Status::OK;
}

DECLARE_TYPES(crelu_bp) {
  // Not OP_TRAIT_UNARY_ELEMENTWISE: two required inputs (x and the gradient of the doubled output), and each gradient
  // element subtracts the gradient's two halves, which sit half a doubled extent apart: not a same-position map.
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING | OP_TRAIT_ACTIVATION | OP_TRAIT_BACKWARD);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedInputTypes(1, {ALL_FLOATS})
      ->setAllowedOutputTypes(0, {ALL_FLOATS});
}

DECLARE_SHAPE_FN(crelu_bp) {
  auto inShape = inputShape->at(0);
  // The gradient of a floating input has that input's type; the descriptor admits any type for the input and only
  // floating outputs, so an integer or boolean input's gradient takes the type of the gradient flowing in.
  if (DataTypeUtils::isR(ArrayOptions::dataType(inShape))) {
    return SHAPELIST(ConstantShapeHelper::getInstance().bufferForShapeInfo(inShape)->primary());
  }
  auto epsilonNextShape = inputShape->at(1);
  const int rank = static_cast<int>(shape::rank(inShape));
  std::vector<LongType> dims(shape::shapeOf(inShape), shape::shapeOf(inShape) + rank);
  return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(ArrayOptions::dataType(epsilonNextShape),
                                                                      shape::order(inShape), dims));
}
}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_crelu_bp)
