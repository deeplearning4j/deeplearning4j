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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 24.07.2018
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_prelu)

#include <ops/declarable/headers/activations.h>
#include <ops/declarable/helpers/activations.h>

#include <numeric>

namespace sd {
namespace ops {

////////////////////////////////////////////////////////////////////////
CONFIGURABLE_OP_IMPL(prelu, 2, 1, true, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto alpha = INPUT_VARIABLE(1);
  auto output = OUTPUT_VARIABLE(0);

  // Use reference to avoid copy-constructing a vector from a pointer,
  // which crashes if heap corruption has damaged the vector's internal metadata.
  const auto& iArgs = *block.getIArguments();
  const std::vector<LongType> sharedAxes(iArgs.begin(), iArgs.end());

  const std::vector<LongType> inputShape(input->shapeOf(), input->shapeOf() + input->rankOf());
  const std::vector<LongType> alphaShape(alpha->shapeOf(), alpha->shapeOf() + alpha->rankOf());

  //***** input validation *****//
  std::vector<LongType> expectedAlphaShape;
  const std::string error = helpers::preluAlphaShape(inputShape, sharedAxes, alpha->lengthOf(), expectedAlphaShape);
  REQUIRE_TRUE(error.empty(), 0, "PRELU OP: %s (alpha shape %s) !", error.c_str(),
               ShapeUtils::shapeAsString(alphaShape).c_str());
  REQUIRE_TRUE(output->dataType() == input->dataType(), 0, "PRELU OP: output type %s must match the input type %s !",
               DataTypeUtils::asString(output->dataType()).c_str(), DataTypeUtils::asString(input->dataType()).c_str());

  // A floating alpha keeps its own type (helpers::prelu pairs the two floating types); an integer or bool alpha
  // computes at the output's floating type.
  NDArray* const alphaIn = alpha;
  if (!alpha->isR()) alpha = alpha->cast(output->dataType());

  NDArray *alpha2 = alphaShape != expectedAlphaShape ? alpha->reshape(alpha->ordering(), expectedAlphaShape, false)
                                                     : alpha;
  helpers::prelu(block.launchContext(), input,
                 alpha2,
                 output);

  if(alpha2 != alpha) delete alpha2;
  if (alpha != alphaIn) delete alpha;
  return Status::OK;
}

DECLARE_TYPES(prelu) {
  // FP8 operands compute in FLOAT32 and round once (ADR-0166): helpers::prelu selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING |
                               OP_TRAIT_ACTIVATION);
  // The output takes the input's type; alpha may have its own floating type. The input is the activation's VALUE
  // input (OP_TRAIT_ACTIVATION): an integer or bool input converts to the floating output before the body
  // (ADR-0131). An integer or bool alpha converts to the output's type in the body.
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedInputTypes(1, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedOutputTypes(0, {ALL_FLOATS});
}

}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_prelu)

// The backward op has its own selective-rendering guard: a build that keeps prelu_bp without the forward op (or the
// reverse) must still render the one it kept.
#if NOT_EXCLUDED(OP_prelu_bp)

#include <ops/declarable/headers/activations.h>
#include <ops/declarable/helpers/activations.h>

#include <numeric>

namespace sd {
namespace ops {

////////////////////////////////////////////////////////////////////////
CONFIGURABLE_OP_IMPL(prelu_bp, 3, 2, true, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto alpha = INPUT_VARIABLE(1);
  auto dLdO = INPUT_VARIABLE(2);

  auto dLdI = OUTPUT_VARIABLE(0);
  auto dLdA = OUTPUT_VARIABLE(1);

  const auto& iArgs = *block.getIArguments();
  const std::vector<LongType> sharedAxes(iArgs.begin(), iArgs.end());

  const std::vector<LongType> inputShape(input->shapeOf(), input->shapeOf() + input->rankOf());
  const std::vector<LongType> alphaShape(alpha->shapeOf(), alpha->shapeOf() + alpha->rankOf());

  //***** input validation *****//
  std::vector<LongType> expectedAlphaShape;
  const std::string error = helpers::preluAlphaShape(inputShape, sharedAxes, alpha->lengthOf(), expectedAlphaShape);
  REQUIRE_TRUE(error.empty(), 0, "PRELU_BP OP: %s (alpha shape %s) !", error.c_str(),
               ShapeUtils::shapeAsString(alphaShape).c_str());
  // A gradient has the type of the array it differentiates.
  REQUIRE_TRUE(dLdO->dataType() == input->dataType() && dLdI->dataType() == input->dataType(), 0,
               "PRELU_BP OP: dLdO and dLdI must have the input's type %s, but got %s and %s !",
               DataTypeUtils::asString(input->dataType()).c_str(), DataTypeUtils::asString(dLdO->dataType()).c_str(),
               DataTypeUtils::asString(dLdI->dataType()).c_str());
  // An integer or bool alpha differentiates at dLdA's floating type (converted below).
  // ValueInputDtypeGuard may also stage a floating dLdA strictly wider than alpha (e.g. alpha=HALF staged to
  // FLOAT/DOUBLE to match VALUE inputs {0, 2}); widening alpha losslessly to dLdA's type keeps exact single-rounding
  // parity while rejecting any narrowing dLdA mismatch.
  REQUIRE_TRUE(!alpha->isR() || dLdA->dataType() == alpha->dataType() ||
                   DataTypeUtils::resultType(alpha->dataType(), dLdA->dataType()) == dLdA->dataType(),
               0, "PRELU_BP OP: dLdA must have alpha's type %s (or a lossless widening), but got %s !",
               DataTypeUtils::asString(alpha->dataType()).c_str(), DataTypeUtils::asString(dLdA->dataType()).c_str());
  // The gradient of a loss summed to a scalar (SameDiff seeds every loss with one) arrives as that
  // scalar and applies to every element.
  REQUIRE_TRUE(dLdO->isSameShape(input) || dLdO->lengthOf() == 1, 0,
               "PRELU_BP OP: dLdO must have the input's shape %s or be a scalar, but got %s !",
               ShapeUtils::shapeAsString(input).c_str(), ShapeUtils::shapeAsString(dLdO).c_str());
  // ***** end of validation ***** //

  NDArray* const alphaIn = alpha;
  if (!alpha->isR() || alpha->dataType() != dLdA->dataType()) alpha = alpha->cast(dLdA->dataType());

  NDArray* dLdOFull = dLdO;
  if (!dLdO->isSameShape(input)) {
    std::vector<LongType> fullShape(inputShape);
    dLdOFull = new NDArray(input->ordering(), fullShape, dLdO->dataType(), block.launchContext());
    dLdOFull->assign(dLdO);
  }

  NDArray* alphaReshaped = nullptr;
  NDArray* dLdAReshaped = nullptr;

  // The helper writes dLdA through dLdAReshaped, so it must be a view of dLdA; reshape makes a
  // copy only when dLdA's strides admit no view of the alpha shape, and the copy is written back.
  if (alphaShape != expectedAlphaShape) {
    alphaReshaped = alpha->reshape(alpha->ordering(), expectedAlphaShape, false);
    dLdAReshaped = dLdA->reshape(dLdA->ordering(), expectedAlphaShape, false);
  }

  helpers::preluBP(block.launchContext(), input,
                   alphaReshaped != nullptr ? alphaReshaped : alpha,
                   dLdOFull, dLdI,
                   dLdAReshaped != nullptr ? dLdAReshaped : dLdA);
  if (dLdOFull != dLdO) delete dLdOFull;

  if (alphaReshaped != nullptr) {
    if (dLdAReshaped->dataBuffer() != dLdA->dataBuffer()) {
      std::vector<LongType> dLdAShape(alphaShape);
      NDArray* written = dLdAReshaped->reshape(dLdAReshaped->ordering(), dLdAShape, false);
      dLdA->assign(written);
      delete written;
    }
    delete alphaReshaped;
    delete dLdAReshaped;
  }
  if (alpha != alphaIn) delete alpha;

  return Status::OK;
}

DECLARE_TYPES(prelu_bp) {
  // FP8 operands compute in FLOAT32 and round once (ADR-0166): helpers::preluBP selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  // dAlpha is a reduction over the input dimensions, so this is not a unary
  // or binary elementwise descriptor even though dX is elementwise. The reduction is stated as the op's
  // category trait, as maximum_bp and biasadd_bp state theirs: the KernelSpec category gate reads it.
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_ACTIVATION |
                               OP_TRAIT_BACKWARD);
  // input (0) and dLdO (2) are VALUE inputs: both convert to dLdI's floating type before the body (ADR-0131), the
  // VALUE-input join (DataTypeAdmission.h) giving an integer input dLdO's floating type. An integer or bool alpha
  // converts to dLdA's type in the body.
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedInputTypes(1, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedInputTypes(2, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedOutputTypes(0, {ALL_FLOATS})
      ->setAllowedOutputTypes(1, {ALL_FLOATS});
  getOpDescriptor()->setValueInputs({0, 2});
}

}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_prelu_bp)
