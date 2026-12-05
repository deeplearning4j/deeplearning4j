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
#if NOT_EXCLUDED(OP_lrelu)

#include <ops/declarable/headers/activations.h>
#include <ops/declarable/helpers/legacy_helpers.h>
namespace sd {
namespace ops {
CONFIGURABLE_OP_IMPL(lrelu, 1, 1, true, -2, 0) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  double alpha = block.numT() > 0 ? T_ARG(0) : 0.01;

  input->applyScalar(scalar::LeakyRELU, alpha, output);
  STORE_RESULT(output);

  return Status::OK;
}

DECLARE_TYPES(lrelu) {
  // FP8 values compute in FLOAT32 and round once (ADR-0166): the scalar transform selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes(0, {ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_ACTIVATION);
}

CONFIGURABLE_OP_IMPL(lrelu_bp, 2, 1, true, -2, 0) {
  auto input = INPUT_VARIABLE(0);
  auto epsilon = INPUT_VARIABLE(1);

  auto z = OUTPUT_VARIABLE(0);

  double alpha = block.numT() > 0 ? T_ARG(0) : 0.01;

  // x is declared ANY but the helper computes the gradient in a float type. When x is
  // already float, keep the float-to-float bridge (cast epsilon down to x's own precision
  // when they differ). When x is not float, that direction would truncate the real gradient
  // to an integer/bool, so cast x up to epsilon's float dtype instead.
  NDArray* inputCast = nullptr;
  NDArray* epsilonCast = nullptr;
  NDArray* inputToUse = input;
  NDArray* epsilonToUse = epsilon;
  if (!DataTypeUtils::isR(input->dataType())) {
    inputCast = input->cast(epsilon->dataType());
    inputToUse = inputCast;
  } else if (epsilon->dataType() != input->dataType()) {
    epsilonCast = epsilon->cast(input->dataType());
    epsilonToUse = epsilonCast;
  }
  helpers::leakyReluDerivative(block.launchContext(), inputToUse, epsilonToUse, z, alpha);
  delete inputCast;
  delete epsilonCast;
  return Status::OK;
}

DECLARE_TYPES(lrelu_bp) {
  // FP8 operands compute in FLOAT32 and round once (ADR-0166): the derivative helper selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING |
                               OP_TRAIT_ACTIVATION | OP_TRAIT_BACKWARD | OP_TRAIT_SCALAR_OR_LENGTH_OPERANDS);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedInputTypes(1, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedOutputTypes(0, {ALL_FLOATS})
      // x and dL/dz both arrive in the output's type (ADR-0131): x's own floating type, or dL/dz's when x is not
      // floating (DataTypeAdmission.h), so neither is narrowed.
      ->setValueInputs({0, 1});
}
}  // namespace ops
}  // namespace sd

#endif
