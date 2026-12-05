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
// Created by GS <sgazeos@gmail.com> at 2/27/2018
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_matrix_inverse)

#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/lup.h>
#include <ops/declarable/helpers/value_input_stage.h>
namespace sd {
namespace ops {
OP_IMPL(matrix_inverse, 1, 1, true) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(input->rankOf() >= 2, 0,
               "matrix_inverse: The rank of input array should not less than 2, but %i is given", input->rankOf());
  REQUIRE_TRUE(input->sizeAt(-1) == input->sizeAt(-2), 0,
               "matrix_inverse: The last two dimensions should be equal, but %i and %i are given", input->sizeAt(-1),
               input->sizeAt(-2));

  // The LUP inverse is floating (helpers::inverse selects over SD_FLOAT_TYPES); the op is same-mode over numeric/BOOL input (strings excluded). An
  // integer or BOOL matrix is therefore inverted in DOUBLE, which holds every integer of magnitude below 2^53 exactly,
  // and the inverse is stored into the caller's same-type output once (convert-at-store), instead of reaching the
  // selector's default case. A floating input computes as given. An in-place call is safe: the DOUBLE copy is taken
  // before the output is written, and a failed inverse leaves the output untouched.
  const DataType computeType = input->isR() ? input->dataType() : DataType::DOUBLE;
  helpers::ValueInputStage stage(computeType, block.launchContext());
  const Status status = helpers::inverse(block.launchContext(), stage.input(input), stage.output(output));
  if (status == Status::OK) stage.commit();
  return status;
}

DECLARE_TYPES(matrix_inverse) {
  // FP8 (ADR-0166): no FP8 kernel; an FP8 matrix converts exactly to FLOAT32 and the FP8 inverse rounds once.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setSameMode(true);
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
}
}  // namespace ops
}  // namespace sd

#endif
