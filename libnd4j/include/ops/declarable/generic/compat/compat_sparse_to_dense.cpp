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
#if NOT_EXCLUDED(OP_compat_sparse_to_dense)

#include <ops/declarable/headers/compat.h>
#include <ops/declarable/helpers/sparse_to_dense.h>

namespace sd {
namespace ops {
// Three inputs at least: the default value (input 3) is optional. Without it a numeric output is zero and a string
// output the empty string wherever no tuple lands (CompatSparseToDense's three-input form).
CUSTOM_OP_IMPL(compat_sparse_to_dense, 3, 1, false, 0, 0) {
  auto indices = INPUT_VARIABLE(0);
  auto shape = INPUT_VARIABLE(1);
  auto values = INPUT_VARIABLE(2);
  NDArray *def = nullptr;

  auto output = OUTPUT_NULLIFIED(0);

  if (block.width() > 3) def = INPUT_VARIABLE(3);

  sd::ops::helpers::compat_sparse_to_dense(*values, *indices, def, *output);

  return sd::Status::OK;
};

DECLARE_SHAPE_FN(compat_sparse_to_dense) {
  auto indices = INPUT_VARIABLE(0);
  auto shape = INPUT_VARIABLE(1);
  auto values = INPUT_VARIABLE(2);

  if (block.width() > 3) {
    auto def = INPUT_VARIABLE(3);

    REQUIRE_TRUE(def->dataType() == values->dataType() && def->isScalar(), 0,
                 "compat_sparse_to_dense: default value must be a scalar of the same data type as actual values")
  };

  auto dtype = values->dataType();

  // basically output shape is defined by the type of input, and desired shape input
  return SHAPELIST(
      ConstantShapeHelper::getInstance().createShapeInfo(dtype, 'c', shape->getBufferAsVector<sd::LongType>()));
}

DECLARE_TYPES(compat_sparse_to_dense) {
  // VALUE_DEPENDENT_SHAPE: the shape fn reads INPUT_VARIABLE(1) ("shape")'s own values directly
  // as the output's dense dims -- a small, rank-bounded control (never the sparse payload), the
  // same pattern as fill/eye/create_view. Not DYNAMIC_OUTPUT_SIZE: bounded by output rank.
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE | OP_TRAIT_DATA_DEPENDENT);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_INTS})         // indices
      ->setAllowedInputTypes(1, {ALL_INTS})         // shape
      ->setAllowedInputTypes(2, sd::DataType::ANY)  // sparse values
      ->setAllowedInputTypes(3, sd::DataType::ANY)  // default value
      ->setAllowedOutputTypes(sd::DataType::ANY);
  // Shape fn reads INPUT_VARIABLE(1) ("shape") values as the dense output shape.
  getOpDescriptor()->setShapeValueInputs({1});
}
}  // namespace ops
}  // namespace sd

#endif
