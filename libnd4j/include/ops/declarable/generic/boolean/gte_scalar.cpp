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
// Created by raver119 on 13.10.2017.
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_gte_scalar)

#include <ops/declarable/headers/boolean.h>

namespace sd {
namespace ops {
BOOLEAN_OP_IMPL(gte_scalar, 2, true) {
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);

  if (x->e<float>(0) >= y->e<float>(0))
    return Status::EQ_TRUE;
  else
    return Status::EQ_FALSE;
}
DECLARE_SYN(GreaterOrEquals, gte_scalar);
DECLARE_SYN(greaterOrEquals, gte_scalar);

DECLARE_TYPES(gte_scalar) {
  // FP8 (ADR-0166): no FP8 kernel; FP8 operands convert exactly to FLOAT32, so the comparison is the values'.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedInputTypes(1, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedOutputTypes(0, BOOL);
  getOpDescriptor()->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_COMPARISON);
}
}  // namespace ops
}  // namespace sd

#endif
