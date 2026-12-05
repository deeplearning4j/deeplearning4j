/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
// Created by raver119 on 29/10/17.
//

#include <system/op_boilerplate.h>
#include <array/NDArrayFactory.h>
#if NOT_EXCLUDED(OP_randomuniform)

#include <helpers/RandomLauncher.h>
#include <ops/declarable/headers/random.h>
#include <ops/declarable/helpers/random.h>

namespace sd {
namespace ops {
///////////////////////
/**
 * uniform distribution
 * takes 1 ndarray
 *
 * T arguments map:
 * TArgs[0] - min for rng
 * TArgs[1] - max for rng
 */
CUSTOM_OP_IMPL(randomuniform, -1, 1, true, 0, -2) {
  // uniform distribution
  auto& rng = block.randomGenerator();
  auto dtype = block.getDArguments()->size() > 0 ? D_ARG(0) : FLOAT32;
  if (block.getIArguments()->size()) dtype = (DataType)INT_ARG(0);

  auto min = block.width() > 1 ? INPUT_VARIABLE(1) : (NDArray*)nullptr;
  auto max = block.width() > 2 ? INPUT_VARIABLE(2) : (NDArray*)nullptr;
  const bool boundsFromTArgs = (min == nullptr && max == nullptr) || block.numT() >= 2;

  // Everything is validated before the seed argument touches the generator, so a rejected call leaves it as it was.
  auto output = OUTPUT_VARIABLE(0);
  REQUIRE_TRUE(output->dataType() == dtype, 0, "RandomUniform: data type of output should be equals to given.");
  REQUIRE_TRUE(!boundsFromTArgs || block.numT() >= 2, 0,
               "RandomUniform: without min/max inputs, min and max must be T-arguments 0 and 1, but got %i "
               "T-arguments",
               static_cast<int>(block.numT()));

  if (block.getIArguments()->size() > 1) helpers::applySeedArgument(rng, INT_ARG(1));

  if (boundsFromTArgs) {
    // Scalars owned by this frame, released on every exit.
    NDArray localMin(dtype, block.launchContext());
    NDArray localMax(dtype, block.launchContext());
    localMin.p(0, T_ARG(0));
    localMax.p(0, T_ARG(1));
    helpers::fillRandomUniform(block.launchContext(), rng, &localMin, &localMax, output);
  } else {
    helpers::fillRandomUniform(block.launchContext(), rng, min, max, output);
  }

  return Status::OK;
}

DECLARE_SHAPE_FN(randomuniform) {
  auto in = INPUT_VARIABLE(0);
  auto shape = in->template asVectorT<LongType>();
  auto dtype = block.getDArguments()->size() > 0 ? D_ARG(0) : FLOAT32;

  if (block.getIArguments()->size()) dtype = (DataType)INT_ARG(0);
  if (block.width() > 1)
  REQUIRE_TRUE(dtype == ArrayOptions::dataType(inputShape->at(1)), 0,
               "RandomUniform: data type of output and min/max args should be the same");

  auto newShape = ConstantShapeHelper::getInstance().createShapeInfo(dtype, 'c', shape);
  return SHAPELIST(newShape);
}

DECLARE_TYPES(randomuniform) {

  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_INTS})
      ->setAllowedInputTypes(1, {ALL_INTS, ALL_FLOATS})
      ->setAllowedInputTypes(2, {ALL_INTS, ALL_FLOATS})
      ->setAllowedOutputTypes({ALL_FLOATS, ALL_INTS});

  getOpDescriptor()->addTraits(OP_TRAIT_CONSTANT_GENERATION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE | OP_TRAIT_DATA_DEPENDENT | OP_TRAIT_STATEFUL);
  // Shape fn always reads INPUT_VARIABLE(0) values as the target shape.
  getOpDescriptor()->setShapeValueInputs({0});
  // min and max are read on the host and handed to the sampling kernel as scalars.
  getOpDescriptor()->setHostReadInputs({1, 2});
}
}  // namespace ops
}  // namespace sd

#endif
