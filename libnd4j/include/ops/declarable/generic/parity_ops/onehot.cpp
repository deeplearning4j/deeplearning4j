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
// Created by raver119 on 01/11/17.
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_onehot)

#include <helpers/ShapeUtils.h>
#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/one_hot.h>

namespace sd {
namespace ops {
CUSTOM_OP_IMPL(onehot, 1, 1, false, -2, -2) {
  auto input = INPUT_VARIABLE(0);

  double on(1.0f);   // T_ARG(0);
  double off(0.0f);  // T_ARG(1);

  auto axis = -1;   // INT_ARG(0);
  auto depth = -1;  // INT_ARG(1);

  if (block.numI() > 0) axis = INT_ARG(0);

  if (block.numI() > 1) {
    depth = INT_ARG(1);
  } else if (block.width() > 1) {
    depth = INPUT_VARIABLE(1)->e<sd::LongType>(0);
  }

  REQUIRE_TRUE(depth > 0, 0, "OneHot: depth must be positive value");

  if (block.width() > 2) {
    on = INPUT_VARIABLE(2)->e<double>(0);

    if (block.width() > 3) off = INPUT_VARIABLE(3)->e<double>(0);
  } else if (block.numT() > 0) {
    on = T_ARG(0);

    if (block.numT() > 1) off = T_ARG(1);
  }

  auto output = OUTPUT_VARIABLE(0);

  if (axis < 0) axis = output->rankOf() + axis;

  helpers::onehot(block.launchContext(), input, output, axis, depth, on, off);

  return Status::OK;
}

DECLARE_SHAPE_FN(onehot) {
  auto inShape = inputShape->at(0);

  DataType dtype = block.numD() > 0 ? D_ARG(0) : FLOAT32;

  int depth = -1;
  LongType axis = -1;

  if (block.numI() > 0) axis = INT_ARG(0);

  if (block.numI() > 1) {
    depth = INT_ARG(1);
  } else if (block.width() > 1) {
    depth = INPUT_VARIABLE(1)->e<sd::LongType>(0);
  }

  REQUIRE_TRUE(depth > 0, 0, "OneHot: depth must be positive value");

  int rank = shape::rank(inShape);

  if (axis < 0) axis = rank + 1 + axis;

  std::vector<LongType> shape;
  for (int e = 0; e < rank; e++) shape.push_back(shape::shapeOf(inShape)[e]);

  shape.insert(shape.begin() + axis, depth);
  auto newShape = ConstantShapeHelper::getInstance().createShapeInfo(dtype, 'c', rank + 1, shape.data(), -1);

  return SHAPELIST(newShape);
}

DECLARE_TYPES(onehot) {
  // FP8 indices, depth, on or off (inputs admit ANY) convert exactly to FLOAT32: onehotImpl_ selects over
  // SD_COMMON_TYPES, which has no FP8. BOOL outputs are admitted: both helpers instantiate SD_COMMON_TYPES outputs,
  // BOOL included (on/off cast to bool, as TF one_hot's bool output).
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()
      ->setAllowedInputTypes(ANY)
      ->setAllowedOutputTypes({ALL_FLOATS, ALL_INTS, DataType::BOOL})
      ->setNumberOfStructuralIArgs(2)
      // Only tensor depth affects shape, and IArg[1] takes precedence when present.
      ->setShapeValueInputs({1}, 2)
      // Wired depth, on and off are read on the host and handed to the kernel as
      // scalars, whether or not IArg[1] overrides depth for the shape.
      ->setHostReadInputs({1, 2, 3});
  // OP_TRAIT_ONEHOT (bit >= 32, applied here rather than via the uint32_t
  // OpTraitTable to avoid truncation) distinguishes this op so the DSP
  // compiler can resolve OP_TRAIT_VALUE_DEPENDENT_SHAPE away per-instance when
  // depth is frozen as iArgs[1] instead of wired as INPUT_VARIABLE(1) — see
  // NativePlanCompiler's argumentShapedOneHot. setShapeValueInputs() above feeds
  // the newer generic hasShapeValueInputs() path; both consumers are live, so
  // both must see the information they expect.
  getOpDescriptor()->addTraits(OP_TRAIT_CONSTANT_GENERATION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE | OP_TRAIT_DATA_DEPENDENT | OP_TRAIT_ONEHOT);
}
}  // namespace ops
}  // namespace sd

#endif
