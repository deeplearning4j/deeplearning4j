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
#if NOT_EXCLUDED(OP_to_float32)

#include <ops/declarable/headers/datatypes.h>

namespace sd {
namespace ops {
CUSTOM_OP_IMPL(to_float32, 1, 1, true, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  // In place with a different target dtype, getZ publishes a fresh output (DeclarableOp::getZ); only a true
  // alias of the input needs no copy.
  if (output != input) output->assign(input);

  STORE_RESULT(output);

  return Status::OK;
}

DECLARE_TYPES(to_float32) {

  getOpDescriptor()->setAllowedInputTypes(ANY)->setAllowedOutputTypes(FLOAT32);
  getOpDescriptor()->addTraits(OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_CAST);
}

DECLARE_SHAPE_FN(to_float32) {
  auto outShape = ShapeBuilders::copyShapeInfoAndType(inputShape->at(0), FLOAT32, true, block.workspace());
  auto result = CONSTANT(outShape);
  delete[] outShape;
  return SHAPELIST(result);
}

}  // namespace ops
}  // namespace sd

#endif
