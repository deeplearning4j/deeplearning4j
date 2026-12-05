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
// @author George A. Shulinok <sgazeos@gmail.com), created on 5/15/2019.
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_cell_contains)

#include <ops/declarable/headers/BarnesHutTsne.h>
#include <ops/declarable/helpers/BarnesHutTsne.h>

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(cell_contains, 3, 1, false, 0, 1) {
  auto corner = INPUT_VARIABLE(0);
  auto width = INPUT_VARIABLE(1);
  auto point = INPUT_VARIABLE(2);

  auto output = OUTPUT_VARIABLE(0);
  auto dimension = INT_ARG(0);
  auto result = helpers::cell_contains(corner, width, point, dimension);
  output->assign(result);
  return Status::OK;
}

DECLARE_TYPES(cell_contains) {
  // the per-dimension bounds test folds over `dimension` coordinates into one scalar BOOL
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()
      ->setAllowedInputTypes(ANY)
      ->setAllowedOutputTypes(BOOL)
      ->setShapeValueInputs({})
      ->setSameMode(false);
}

DECLARE_SHAPE_FN(cell_contains) {
  auto scalarShapeInfo = ShapeBuilders::createScalarShapeInfo(sd::DataType::BOOL, block.workspace());
  auto result = CONSTANT(scalarShapeInfo);
  delete[] scalarShapeInfo;
  return SHAPELIST(result);
}
}  // namespace ops
}  // namespace sd

#endif
