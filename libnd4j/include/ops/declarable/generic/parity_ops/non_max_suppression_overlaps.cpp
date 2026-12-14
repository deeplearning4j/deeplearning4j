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
// Created by GS <sgazeos@gmail.com> at 10/17/2019
//

#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/image_suppression.h>

#if NOT_EXCLUDED(OP_non_max_suppression_overlaps)

namespace sd {
namespace ops {
CUSTOM_OP_IMPL(non_max_suppression_overlaps, 2, 1, false, 0, 0) {
  return helpers::nonMaxSuppressionOp(block, helpers::NmsVariant::OVERLAPS, OUTPUT_VARIABLE(0),
                                      "non_max_suppression_overlaps");
}

DECLARE_SHAPE_FN(non_max_suppression_overlaps) {
  return helpers::nonMaxSuppressionShape(inputShape, block, "non_max_suppression_overlaps");
}

DECLARE_TYPES(non_max_suppression_overlaps) {
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS})
      ->setAllowedInputTypes(1, {ALL_FLOATS})
      ->setAllowedInputTypes(2, {ALL_INTS})
      ->setAllowedInputTypes(3, {ALL_FLOATS})
      ->setAllowedInputTypes(4, {ALL_FLOATS})
      ->setAllowedOutputTypes({INT32});
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_DATA_DEPENDENT | OP_TRAIT_DYNAMIC_OUTPUT_SIZE);
}

}  // namespace ops
}  // namespace sd
#endif
