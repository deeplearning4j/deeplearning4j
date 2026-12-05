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
#if NOT_EXCLUDED(OP_Floor)

#include <ops/declarable/headers/transforms.h>

namespace sd {
namespace ops {
OP_IMPL(Floor, 1, 1, true) {
  auto first = INPUT_VARIABLE(0);
  auto z = OUTPUT_VARIABLE(0);

  first->applyTransform(transform::Floor, z);

  STORE_RESULT(*z);

  return sd::Status::OK;
}
DECLARE_SYN(floor, Floor);

DECLARE_TYPES(Floor) {
  // FP8 (ADR-0166): numeric/BOOL admits FLOAT8 / FLOAT8_E5M2 (strings excluded), which no shared type list instantiates (types.h SD_FP8_TYPES_L):
  // an FP8 x converts exactly to FLOAT32 and the FP8 output rounds once. floor of a binary float is representable in
  // the same format, so that rounding is exact.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setSameMode(true);
  getOpDescriptor()->addTraits(OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
}
}  // namespace ops
}  // namespace sd

#endif
