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
// Created by raver119 on 01.11.2017.
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_ones_as)

#include <ops/declarable/headers/parity_ops.h>

namespace sd {
namespace ops {
CUSTOM_OP_IMPL(ones_as, 1, 1, false, 0, 0) {
  auto output = OUTPUT_VARIABLE(0);
  int one = 1;
  output->assign(one);

  return Status::OK;
}

DECLARE_SHAPE_FN(ones_as) {
  auto in = inputShape->at(0);
  if(shape::isEmptyConst(in))
    return SHAPELIST(in);
  auto dtype = block.numD() ? D_ARG(0) : ArrayOptions::dataType(in);
  auto shape = ConstantShapeHelper::getInstance().createShapeInfo(dtype, in);
  return SHAPELIST(shape);
}

DECLARE_TYPES(ones_as) {
  // An FP8 output fills in FLOAT32 and rounds once (OpDescriptor.h Fp8Legalization).
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()
      ->setAllowedInputTypes(ANY)
      ->setAllowedOutputTypes(ANY)
      ->setSameMode(false)
      ->addTraits(OP_TRAIT_CONSTANT_GENERATION | OP_TRAIT_FULLY_WRITING);
}
}  // namespace ops
}  // namespace sd

#endif
