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
#if NOT_EXCLUDED(OP_relu)

#include <ops/declarable/headers/activations.h>
#include <ops/declarable/helpers/activations.h>
#include <ops/declarable/helpers/legacy_helpers.h>

namespace sd {
namespace ops {
// The cutoff tArg is optional (descriptor tArgs 0): a call without it uses cutoff 0.
CONFIGURABLE_OP_IMPL(relu, 1, 1, true, 0, 0) {
  auto first = INPUT_VARIABLE(0);
  auto z = OUTPUT_VARIABLE(0);

  auto scalar = block.numT() > 0 ? block.getTArguments()->at(0) : 0.0;

  first->applyScalar(scalar::RELU, scalar, z);

  STORE_RESULT(*z);

  return Status::OK;
}

DECLARE_TYPES(relu) {
  // FP8 values compute in FLOAT32 and round once (ADR-0166): the scalar transform selects no FP8 type, and the cutoff
  // compares values, which a byte view cannot do across the sign bit.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})->setSameMode(true);
  getOpDescriptor()->addTraits(OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_ACTIVATION);
}

// The cutoff tArg is optional (descriptor tArgs 0), as on relu: dL/dx = x > cutoff ? dL/dz : 0. Without it the cutoff
// is 0, reluDerivative's x > 0. thresholdReluDerivative compares x with the cutoff in double for every storage type,
// and handles x's ANY declaration itself: a float x keeps its type (dL/dz is cast to it), and a non-float x is cast up
// to dL/dz's float type, so the real gradient is never truncated to an integer/bool.
CONFIGURABLE_OP_IMPL(relu_bp, 2, 1, true, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto epsilon = INPUT_VARIABLE(1);

  auto z = OUTPUT_VARIABLE(0);
  const double cutoff = block.numT() > 0 ? T_ARG(0) : 0.0;
  helpers::thresholdReluDerivative(block.launchContext(), input, cutoff, epsilon, z);
  return Status::OK;
}
DECLARE_SYN(ReluGrad, relu_bp);

DECLARE_TYPES(relu_bp) {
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
