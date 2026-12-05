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
// Created by GS <sgazeos@gmail.com>
//
// Dropout family. The element-level contract (RNG indexing, noise-shape mapping, binary mask,
// unscaled output, alpha affine map, exact gradients) is documented once in helpers/dropout.h.
//
//   dropout(input[, noiseShape])                       T: p          I: seed  B: [inverted]
//   dropout_bp(input, mask, gradOut[, noiseShape])     T: p          I: seed  B: [inverted]
//   alpha_dropout(input[, noiseShape])                 T: p, a, b, alphaPrime  I: seed
//   alpha_dropout_bp(input, mask, gradOut[, noiseShape]) T: p, a, b, alphaPrime  I: seed
//
// p is the KEEP probability (inverted == true: keep = 1 - p), validated in [0, 1] by all four ops.
// The forwards follow ADR 0126's seed rule: a nonzero seed fixes the mask, seed 0 draws a new mask from
// the context's generator and advances it. The backward ops replay the given mask and draw nothing.

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_dropout)

#include <helpers/ShapeUtils.h>
#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/dropout.h>
namespace sd {
namespace ops {

static double dropoutKeepProbability(double probValue, bool inverted, const char* opName) {
  const double keepProb = inverted ? 1.0 - probValue : probValue;
  REQUIRE_TRUE(keepProb >= 0.0 && keepProb <= 1.0, 0,
               "%s: keep probability must be within [0, 1], but got %f (T_ARG(0) = %f, inverted = %i)", opName,
               keepProb, probValue, inverted ? 1 : 0);
  return keepProb;
}

// Optional noise shape: a vector (or scalar) of at most rank(input) entries, right-aligned against the
// input shape; every entry is 1 (mask broadcast along that axis) or the matching input dimension.
static helpers::DropoutNoiseShape dropoutNoiseShape(NDArray* input, NDArray* noise, const char* opName) {
  helpers::DropoutNoiseShape result;
  result.rank = 0;
  if (noise == nullptr || noise->isEmpty()) return result;
  const int rank = input->rankOf();
  const LongType noiseRank = noise->lengthOf();
  REQUIRE_TRUE(noise->rankOf() <= 1, 0, "%s: noise shape must be a vector, but has rank %i", opName,
               noise->rankOf());
  REQUIRE_TRUE(noiseRank <= rank, 0, "%s: noise shape has %lld entries but the input has rank %i", opName,
               static_cast<long long>(noiseRank), rank);
  result.rank = static_cast<int>(noiseRank);
  for (int d = 0; d < result.rank; d++) {
    const LongType dim = noise->e<LongType>(d);
    const LongType inputDim = input->sizeAt(rank - result.rank + d);
    REQUIRE_TRUE(dim == 1 || dim == inputDim, 0,
                 "%s: noise shape entry %i is %lld; it must be 1 or the right-aligned input dimension %lld", opName,
                 d, static_cast<long long>(dim), static_cast<long long>(inputDim));
    result.dims[d] = dim;
  }
  return result;
}

// The mask is output 1. In place, getZ(block, 1) would resolve to INPUT 1 (the noise shape), so the
// mask is only written when the caller supplied a real second output array.
#define DROPOUT_MASK_OUTPUT()                                                                   \
  (block.isFastPath() ? (block.fastpath_out().size() > 1 ? block.fastpath_out()[1] : nullptr) \
                      : (block.isInplace() ? nullptr : OUTPUT_VARIABLE(1)))

// dropout / alpha_dropout output AND mask both have the INPUT shape (fresh strides in the input order).
// The generic configurable shape function would give output e the shape of input e, i.e. the mask the
// shape of the noise-shape vector, so the forward ops declare their own shape function.
static ShapeList* dropoutForwardShapes(ShapeList* inputShape) {
  auto in = inputShape->at(0);
  const int rank = shape::rank(in);
  auto shapeOf = shape::shapeOf(in);
  std::vector<LongType> dims(shapeOf, shapeOf + rank);
  LongType* out;
  if (shape::isEmptyConst(in)) {
    if (dims.empty()) dims.push_back(0);
    out = ConstantShapeHelper::getInstance().emptyShapeInfoWithShape(ArrayOptions::dataType(in), dims);
  } else {
    out = ConstantShapeHelper::getInstance().createShapeInfo(ArrayOptions::dataType(in), shape::order(in), dims);
  }
  return SHAPELIST(out, out);
}

static void dropoutRequireSameShape(NDArray* reference, NDArray* array, const char* opName, const char* what) {
  if (array == nullptr) return;
  REQUIRE_TRUE(array->isSameShape(reference), 0, "%s: %s shape %s must equal the input shape %s", opName, what,
               ShapeUtils::shapeAsString(array).c_str(), ShapeUtils::shapeAsString(reference).c_str());
}

// Forward result and mask carry the input data type. This is checked here rather than through the
// descriptor's same mode, which pairs output e with INPUT e and would compare the mask (output 1)
// against the integer noise-shape input (input 1).
static void dropoutRequireSameType(NDArray* reference, NDArray* array, const char* opName, const char* what) {
  if (array == nullptr) return;
  REQUIRE_TRUE(array->dataType() == reference->dataType(), 0, "%s: %s data type %s must equal the input data type %s",
               opName, what, DataTypeUtils::asString(array->dataType()).c_str(),
               DataTypeUtils::asString(reference->dataType()).c_str());
}

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(dropout, 1, 2, true, 1, 1) {
  auto input = INPUT_VARIABLE(0);
  NDArray* noise = block.width() > 1 ? INPUT_VARIABLE(1) : nullptr;
  auto output = OUTPUT_VARIABLE(0);  // fully written: kept -> x, dropped -> 0
  NDArray* mask = DROPOUT_MASK_OUTPUT();

  const bool inverted = block.numB() > 0 && B_ARG(0);
  const double keepProb = dropoutKeepProbability(T_ARG(0), inverted, "dropout");
  dropoutRequireSameShape(input, output, "dropout", "output");
  dropoutRequireSameShape(input, mask, "dropout", "mask");
  dropoutRequireSameType(input, output, "dropout", "output");
  dropoutRequireSameType(input, mask, "dropout", "mask");

  const helpers::DropoutNoiseShape noiseShape = dropoutNoiseShape(input, noise, "dropout");
  helpers::dropOutFunctor(block.launchContext(), input, output, mask, noiseShape, INT_ARG(0), block.randomGenerator(),
                          keepProb);
  return Status::OK;
}

DECLARE_SHAPE_FN(dropout) { return dropoutForwardShapes(inputShape); }

DECLARE_TYPES(dropout) {
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS})
      ->setAllowedInputTypes(1, {ALL_FLOATS, ALL_INTS})
      ->setAllowedOutputTypes({ALL_FLOATS});  // output/mask == input type: dropoutRequireSameType

  // Unseeded, the mask is drawn from the context's random generator. The mask
  // is RandomGenerationContract's DROPOUT draw, so the op states the
  // CONSTANT_GENERATION category its KernelSpec row places it in. It is not
  // OP_TRAIT_UNARY_ELEMENTWISE: that trait is a same-position map of one input
  // into ONE output (FusionPass's isElementwiseSlot, NativePlanCompiler's
  // in-place alias and the chain consumers read it so), while dropout publishes
  // two (the output and the mask) and draws the mask from the generator's stream,
  // so an output element is not a function of its input element alone.
  getOpDescriptor()->addTraits(OP_TRAIT_CONSTANT_GENERATION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_STATEFUL);
}

//////////////////////////////////////////////////////////////////////////
CONFIGURABLE_OP_IMPL(dropout_bp, 3, 1, false, 1, 1) {
  auto input = INPUT_VARIABLE(0);
  auto mask = INPUT_VARIABLE(1);
  auto gradOut = INPUT_VARIABLE(2);
  NDArray* noise = block.width() > 3 ? INPUT_VARIABLE(3) : nullptr;
  auto output = OUTPUT_VARIABLE(0);  // fully written by the helper

  const bool inverted = block.numB() > 0 && B_ARG(0);
  const double keepProb = dropoutKeepProbability(T_ARG(0), inverted, "dropout_bp");
  dropoutRequireSameShape(input, output, "dropout_bp", "gradient output");
  dropoutRequireSameShape(input, gradOut, "dropout_bp", "gradOut");
  dropoutRequireSameShape(input, mask, "dropout_bp", "mask");
  REQUIRE_TRUE(gradOut->dataType() == output->dataType() && mask->dataType() == output->dataType(), 0,
               "dropout_bp: gradOut (%s) and mask (%s) must have the gradient data type %s",
               DataTypeUtils::asString(gradOut->dataType()).c_str(), DataTypeUtils::asString(mask->dataType()).c_str(),
               DataTypeUtils::asString(output->dataType()).c_str());
  dropoutNoiseShape(input, noise, "dropout_bp");  // validation only: the forward mask is already broadcast

  // y = x * mask  =>  dL/dx = dL/dy * mask; with keep == 1 nothing was dropped and dL/dx = dL/dy exactly.
  helpers::dropOutFunctorBP(block.launchContext(), gradOut, keepProb >= 1.0 ? nullptr : mask, output);
  return Status::OK;
}

DECLARE_TYPES(dropout_bp) {
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS})->setAllowedOutputTypes({ALL_FLOATS});

  // Not OP_TRAIT_UNARY_ELEMENTWISE: three required inputs (x, the mask, the gradient) of which the gradient and the
  // mask are the data the output is computed from (dL/dx = dL/dy * mask) and x only names the forward operand, so
  // input 0 is not the chain value / the buffer a same-position map of input 0 would alias. The output is a
  // same-position function of two operands (gradient, mask): OP_TRAIT_BINARY_ELEMENTWISE, as the 3-input axpy and
  // apply_sgd state. No consumer misreads it: NativePlanCompiler aliases only single-input slots, FusionPass chains a
  // binary member only at two inputs, and the fused lowering maps no dropout_bp member, so a chain is rejected.
  getOpDescriptor()->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(alpha_dropout, 1, 2, true, 4, 1) {
  auto input = INPUT_VARIABLE(0);
  NDArray* noise = block.width() > 1 ? INPUT_VARIABLE(1) : nullptr;
  auto output = OUTPUT_VARIABLE(0);  // fully written: kept -> a*x + b, dropped -> a*alphaPrime + b
  NDArray* mask = DROPOUT_MASK_OUTPUT();

  const double keepProb = dropoutKeepProbability(T_ARG(0), false, "alpha_dropout");
  dropoutRequireSameShape(input, output, "alpha_dropout", "output");
  dropoutRequireSameShape(input, mask, "alpha_dropout", "mask");
  dropoutRequireSameType(input, output, "alpha_dropout", "output");
  dropoutRequireSameType(input, mask, "alpha_dropout", "mask");

  const helpers::DropoutNoiseShape noiseShape = dropoutNoiseShape(input, noise, "alpha_dropout");
  helpers::alphaDropOutFunctor(block.launchContext(), input, output, mask, noiseShape, INT_ARG(0),
                               block.randomGenerator(), keepProb, T_ARG(1), T_ARG(2), T_ARG(3));
  return Status::OK;
}

DECLARE_SHAPE_FN(alpha_dropout) { return dropoutForwardShapes(inputShape); }

DECLARE_TYPES(alpha_dropout) {
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS})
      ->setAllowedInputTypes(1, {ALL_FLOATS, ALL_INTS})
      ->setAllowedOutputTypes({ALL_FLOATS});  // output/mask == input type: dropoutRequireSameType

  // Unseeded, the mask is drawn from the context's random generator: the
  // ALPHA_DROPOUT draw, the same CONSTANT_GENERATION category as dropout, and
  // for dropout's reason (two outputs, a generator-drawn mask) not
  // OP_TRAIT_UNARY_ELEMENTWISE.
  getOpDescriptor()->addTraits(OP_TRAIT_CONSTANT_GENERATION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_ACTIVATION |
                               OP_TRAIT_STATEFUL);
}

//////////////////////////////////////////////////////////////////////////
CONFIGURABLE_OP_IMPL(alpha_dropout_bp, 3, 1, false, 4, 1) {
  auto input = INPUT_VARIABLE(0);
  auto mask = INPUT_VARIABLE(1);
  auto gradOut = INPUT_VARIABLE(2);
  NDArray* noise = block.width() > 3 ? INPUT_VARIABLE(3) : nullptr;
  auto output = OUTPUT_VARIABLE(0);  // fully written by the helper

  const double keepProb = dropoutKeepProbability(T_ARG(0), false, "alpha_dropout_bp");
  const double alpha = T_ARG(1);
  dropoutRequireSameShape(input, output, "alpha_dropout_bp", "gradient output");
  dropoutRequireSameShape(input, gradOut, "alpha_dropout_bp", "gradOut");
  dropoutRequireSameShape(input, mask, "alpha_dropout_bp", "mask");
  REQUIRE_TRUE(gradOut->dataType() == output->dataType() && mask->dataType() == output->dataType(), 0,
               "alpha_dropout_bp: gradOut (%s) and mask (%s) must have the gradient data type %s",
               DataTypeUtils::asString(gradOut->dataType()).c_str(), DataTypeUtils::asString(mask->dataType()).c_str(),
               DataTypeUtils::asString(output->dataType()).c_str());
  dropoutNoiseShape(input, noise, "alpha_dropout_bp");  // validation only: the forward mask is already broadcast

  // y = mask ? a*x + b : a*alphaPrime + b  =>  dL/dx = a * dL/dy * mask; keep == 1: dL/dx = a * dL/dy.
  helpers::alphaDropOutFunctorBP(block.launchContext(), gradOut, keepProb >= 1.0 ? nullptr : mask, output, alpha);
  return Status::OK;
}

DECLARE_TYPES(alpha_dropout_bp) {
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS})->setAllowedOutputTypes({ALL_FLOATS});
  // Not OP_TRAIT_UNARY_ELEMENTWISE, for dropout_bp's reason: three required inputs, the data being the mask and the
  // gradient and not input 0. OP_TRAIT_BINARY_ELEMENTWISE for dropout_bp's reason: a same-position map of those two.
  getOpDescriptor()->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_ACTIVATION |
                               OP_TRAIT_BACKWARD);
}

#undef DROPOUT_MASK_OUTPUT
}  // namespace ops
}  // namespace sd

#endif
