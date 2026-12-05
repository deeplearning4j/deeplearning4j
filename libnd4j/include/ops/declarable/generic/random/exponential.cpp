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
#if NOT_EXCLUDED(OP_random_exponential)

#include <helpers/RandomLauncher.h>
#include <ops/declarable/headers/random.h>

namespace sd {
namespace ops {
CUSTOM_OP_IMPL(random_exponential, 1, 1, true, 1, 0) {
  // random generator for distribution
  auto& rng = block.randomGenerator();
  auto z = OUTPUT_VARIABLE(0);
  auto lambda = T_ARG(0);

  RandomLauncher::fillExponential(block.launchContext(), rng, z, lambda);

  return Status::OK;
}

DECLARE_SHAPE_FN(random_exponential) {
  auto in = INPUT_VARIABLE(0);
  auto shape = in->template asVectorT<LongType>();
  // Input[0] is the shape descriptor (may be INT or FLOAT), not the value dtype.
  // Use D arg if explicitly provided; otherwise default to FLOAT32.
  auto dtype = block.getDArguments()->size() > 0 ? D_ARG(0) : FLOAT32;
  auto newShape = ConstantShapeHelper::getInstance().createShapeInfo(dtype, 'c', shape);
  return SHAPELIST(newShape);
}

DECLARE_TYPES(random_exponential) {
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});

  getOpDescriptor()->addTraits(OP_TRAIT_CONSTANT_GENERATION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE | OP_TRAIT_DATA_DEPENDENT | OP_TRAIT_STATEFUL);
  // Shape fn always reads INPUT_VARIABLE(0) values as the target shape.
  getOpDescriptor()->setShapeValueInputs({0});
  getOpDescriptor()->setHostReadInputs({});
}
}  // namespace ops
}  // namespace sd

#endif
