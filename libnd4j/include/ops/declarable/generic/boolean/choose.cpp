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
//  @author Adam Gibson
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_choose)

#include <array/NDArrayFactory.h>
#include <helpers/ShapeUtils.h>
#include <ops/declarable/headers/boolean.h>
#include <ops/declarable/helpers/choose.h>

namespace sd {
namespace ops {
NATIVE_HOST_LOOP_OP_IMPL(choose, -1, 2, false, -2, -1) {
  int mode = INT_ARG(0);
  auto result = OUTPUT_VARIABLE(0);
  auto numResults = OUTPUT_VARIABLE(1);

  if (block.width() > 1) {
    auto arg = INPUT_VARIABLE(0);
    auto comp = INPUT_VARIABLE(1);

    helpers::chooseFunctorArray(block.launchContext(), arg, comp, mode, result, numResults);

  }  // scalar case
  else {
    double scalar = T_ARG(0);
    auto arg = INPUT_VARIABLE(0);
    helpers::chooseFunctorScalar(block.launchContext(), arg, scalar, mode, result, numResults);
  }

  return Status::OK;
}

DECLARE_TYPES(choose) {
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS})
      ->setAllowedInputTypes(1, {ALL_FLOATS})
      ->setAllowedOutputTypes(0, {ALL_FLOATS})
      ->setAllowedOutputTypes(1, {ALL_INTS});
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING | OP_TRAIT_DATA_DEPENDENT |
                               OP_TRAIT_DYNAMIC_OUTPUT_SIZE | OP_TRAIT_NATIVE_HOST_LOOP);
}

DECLARE_SHAPE_FN(choose) {
  int mode = INT_ARG(0);
  auto numResults =
      NDArrayFactory::create_<LongType>(0L, block.launchContext());
  auto widenFp8 = [](NDArray* arr) -> NDArray* {
#ifdef HAS_FLOAT8
    if (arr != nullptr && (arr->dataType() == DataType::FLOAT8 || arr->dataType() == DataType::FLOAT8_E5M2)) {
      return arr->cast(DataType::FLOAT32);
    }
#else
    (void)arr;
#endif
    return nullptr;
  };
  if (block.width() > 1) {
    auto first = INPUT_VARIABLE(0);
    auto second = INPUT_VARIABLE(1);
    NDArray* firstCast = widenFp8(first);
    NDArray* secondCast = widenFp8(second);

    helpers::chooseFunctorArray(block.launchContext(), firstCast ? firstCast : first,
                                secondCast ? secondCast : second, mode, nullptr, numResults);
    delete firstCast;
    delete secondCast;
  } else {
    auto first = INPUT_VARIABLE(0);
    NDArray* firstCast = widenFp8(first);
    double scalar = T_ARG(0);

    helpers::chooseFunctorScalar(block.launchContext(), firstCast ? firstCast : first, scalar, mode, nullptr,
                                 numResults);
    delete firstCast;
  }

  const LongType selected = numResults->e<LongType>(0);
  delete numResults;
  auto newShape = ConstantShapeHelper::getInstance().vectorShapeInfo(
      selected, ArrayOptions::dataType(inputShape->at(0)));

  auto shapeScalar = ConstantShapeHelper::getInstance().scalarShapeInfo(INT64);
  return SHAPELIST(newShape, shapeScalar);
}

}  // namespace ops
}  // namespace sd

#endif
