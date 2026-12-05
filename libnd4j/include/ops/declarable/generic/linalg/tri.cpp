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
// @author Yurii Shyrma, created on 31.03.2018
//

#include <ops/declarable/headers/transforms.h>
#if NOT_EXCLUDED(OP_tri)

namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(tri, -2, 1, false, 0, 1) {
  auto output = OUTPUT_VARIABLE(0);

  const LongType diag = block.numI() > 2 ? INT_ARG(2) : 0;
  char direction = diag <= 0  || diag == 0 || diag > 0 ? 'l': 'u';
  // fillAsTriangular leaves the entries outside the triangle as they are, and an output is not initialized
  output->nullify();
  BUILD_SINGLE_SELECTOR(output->dataType(), output->fillAsTriangular,
                        (1., diag, diag, *output, direction),
                        SD_COMMON_TYPES);  // fill with unities lower triangular block of matrix



  return Status::OK;
}

DECLARE_TYPES(tri) {
  getOpDescriptor()->setAllowedOutputTypes(0, {ALL_FLOATS, ALL_INTS});
  // Shape fn reads only INT_ARG(0)/INT_ARG(1); it never reads a tensor value.
  getOpDescriptor()->addTraits(OP_TRAIT_CONSTANT_GENERATION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_DATA_DEPENDENT);
  getOpDescriptor()->setShapeValueInputs({});
}

DECLARE_SHAPE_FN(tri) {
  const LongType rows = INT_ARG(0);
  const LongType cols = block.numI() > 1 ? INT_ARG(1) : rows;

  auto dtype = block.numD() ? D_ARG(0) : FLOAT32;

  return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(dtype, 'c', {rows, cols}));
}

}  // namespace ops
}  // namespace sd

#endif
