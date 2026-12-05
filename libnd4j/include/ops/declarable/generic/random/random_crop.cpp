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

#include <ops/declarable/headers/random.h>
#include <ops/declarable/helpers/random_crop.h>
#if NOT_EXCLUDED(OP_random_crop)
namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
// NATIVE_HOST_LOOP_OP_IMPL (not CUSTOM_OP_IMPL): host window draw + backend assign, compiled and
// run as-is on every backend; see headers/random.h.
NATIVE_HOST_LOOP_OP_IMPL(random_crop, 2, 1, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);  // values for crop
  auto shape = INPUT_VARIABLE(1);  // shape for result

  NDArray* reduceShape = nullptr;    // this param is optional
  auto output = OUTPUT_VARIABLE(0);  //

  int seed = 0;

  if (block.getIArguments()->size() > 0) seed = INT_ARG(0);

  REQUIRE_TRUE(shape->isVector(), 0, "random_crop: Shape tensor should be a vector.");

  REQUIRE_TRUE(input->rankOf() == shape->lengthOf(), 0,
               "random_crop: The length of the shape vector is not match input rank. %i and %i were given.",
               input->rankOf(), shape->lengthOf());

  for (int e = 0; e < shape->lengthOf(); ++e) {
    REQUIRE_TRUE((*shape).e<sd::LongType>(e) <= input->sizeAt(e), 0,
                 "random_crop: Shape tensor should be less than proper input dimension (dim %i, %i > %i).", e,
                 (*shape).e<sd::LongType>(e), input->sizeAt(e));
  }

  return helpers::randomCropFunctor(block, input, shape, output, seed);
}

DECLARE_SHAPE_FN(random_crop) {
  auto in = INPUT_VARIABLE(1);
  auto typeShape = inputShape->at(0);
  std::vector<LongType> shape(in->lengthOf());

  for (size_t e = 0; e < shape.size(); e++) shape[e] = (*in).e<LongType>(e);

  auto newShape = ConstantShapeHelper::getInstance().createShapeInfo(ArrayOptions::dataType(typeShape), 'c', shape);
  return SHAPELIST(newShape);
}

DECLARE_TYPES(random_crop) {
  // ADR-0203 section 2: every output element is a copy of one input element.
  getOpDescriptor()->addTraits(OP_TRAIT_STRUCTURAL_MOVE);
  // FP8 (ADR-0166): copies a window without reading its values: a bit-exact UINT8 byte copy. The crop shape (input 1)
  // is the op's shape-value input, so its role is SHAPE ("Input roles") and it reaches the body as FLOAT32 values.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::STORAGE_COPY);

  // The crop is a window of the input assigned to the output: any type, and the output keeps it (the shape
  // function types the output as the input).
  getOpDescriptor()->setAllowedInputTypes(ANY)->setSameMode(true);

  // STATEFUL: the crop offset is drawn from the context generator (helpers' context.getRng()),
  // so executioners bind the framework generator and DSP plans treat it as a random slot.
  // NATIVE_HOST_LOOP: that draw is a host step, so the slot runs live every execution and is never
  // recorded into a device capture or compiled segment.
  // VALUE_DEPENDENT_SHAPE: the shape fn reads INPUT_VARIABLE(1) ("shape")'s own values directly as
  // the output dims -- a small, rank-bounded control (never the main crop payload), the same
  // pattern as fill/eye/create_view. Not DYNAMIC_OUTPUT_SIZE: bounded by input rank.
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING | OP_TRAIT_DATA_DEPENDENT |
                               OP_TRAIT_STATEFUL | OP_TRAIT_NATIVE_HOST_LOOP | OP_TRAIT_VALUE_DEPENDENT_SHAPE);
  // Shape fn reads INPUT_VARIABLE(1) ("shape") values as the crop output shape.
  getOpDescriptor()->setShapeValueInputs({1});
}
}  // namespace ops
}  // namespace sd
#endif
