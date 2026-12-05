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
#if NOT_EXCLUDED(OP_Log1p)

#include <ops/declarable/headers/transforms.h>

namespace sd {
namespace ops {
OP_IMPL(Log1p, 1, 1, true) {
  auto x = INPUT_VARIABLE(0);
  auto z = OUTPUT_VARIABLE(0);

  x->applyTransform(transform::Log1p, z);

  STORE_RESULT(z);

  return Status::OK;
}
DECLARE_SYN(log1p, Log1p);
}  // namespace ops

DECLARE_TYPES(Log1p) {

  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
  // x is numeric/BOOL (plus legalized FP8 via WIDEN_COMPUTE) against a float-only
  // output; DeclarableOp::execute's ValueInputDtypeGuard converts it to z's
  // dtype before this body runs (DataTypeAdmission.h / ADR-0131).
  getOpDescriptor()->setValueInputs({0});
}
}  // namespace sd

#endif
