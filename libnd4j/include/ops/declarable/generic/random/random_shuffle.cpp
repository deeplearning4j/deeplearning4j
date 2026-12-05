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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 26.01.2018
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_random_shuffle)

#include <ops/declarable/headers/transforms.h>
#include <ops/declarable/helpers/transforms.h>

namespace sd {
namespace ops {

OP_IMPL(random_shuffle, 1, 1, true) {
  auto input = INPUT_VARIABLE(0);
  const bool isInplace = block.isInplace();
  auto output = isInplace ? input : OUTPUT_VARIABLE(0);

  // Validate before either acquiring a device RNG lease or drawing on CPU.
  REQUIRE_TRUE(input->isSameShape(output), 0, "RANDOM_SHUFFLE: input/output shapes must match");
  REQUIRE_TRUE(input->dataType() == output->dataType(), 0, "RANDOM_SHUFFLE: input/output dtypes must match");
  auto& rng = block.randomGenerator();

  helpers::randomShuffle(block.launchContext(), *input, *output, rng, isInplace);

  return Status::OK;
}

DECLARE_TYPES(random_shuffle) {
  // ADR-0203 section 2: every output element is a copy of one input element.
  getOpDescriptor()->addTraits(OP_TRAIT_STRUCTURAL_MOVE);
  getOpDescriptor()->setAllowedInputTypes({ALL_INTS, ALL_FLOATS, BOOL})->setSameMode(true);
  // The permutation is a Philox draw (KernelSpec CONSTANT_GENERATION/RNG/PERMUTATION),
  // the same trait every RNG-driven op states even when it reads its input (LegacyRandomOp).
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_CONSTANT_GENERATION | OP_TRAIT_FULLY_WRITING |
                               OP_TRAIT_DATA_DEPENDENT | OP_TRAIT_STATEFUL);
}
}  // namespace ops
}  // namespace sd

#endif
