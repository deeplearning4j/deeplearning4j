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
// @author raver119@gmail.com, created on 29/10/17.
// @author Yurii Shyrma (iuriish@yahoo.com)
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_ismax)

#include <ops/declarable/headers/convo.h>
#include <ops/declarable/helpers/ismax.h>

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(ismax, 1, 1, true, 0, -2) {
  auto x = INPUT_VARIABLE(0);
  auto z = OUTPUT_VARIABLE(0);
  auto dimensions = *(block.getIArguments());  // argI
  int one = 1;
  if (x->isScalar())
    z->assign(one);
  else
    helpers::ismax(block.launchContext(), x, z, dimensions);

  return sd::Status::OK;
}
DECLARE_SYN(IsMax, ismax);

DECLARE_TYPES(ismax) {
  // An FP8 input compares as its exact FLOAT32 value (OpDescriptor.h Fp8Legalization).
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  // Not elementwise: each output element depends on its whole TAD's argmax (INC-2821bf6843d0), so ismax is never a
  // same-position chain member or an in-place alias of its producer. Fully writing; host index readback.
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING | OP_TRAIT_DATA_DEPENDENT);
  // The one-hot is written in the caller's output dtype: both helpers (helpers/cpu/ismax.cpp, helpers/cuda/ismax.cu)
  // dispatch on the OUTPUT dtype over SD_COMMON_TYPES, exactly {ALL_FLOATS, ALL_INTS, BOOL}. The shape function's
  // BOOL stays the framework-allocated default.
  getOpDescriptor()->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL});
}

DECLARE_SHAPE_FN(ismax) {
  auto inShapeInfo = inputShape->at(0);
  const DataType outType = block.numD() > 0 ? D_ARG(0) : DataType::BOOL;
  auto outShapeInfo = ShapeBuilders::copyShapeInfoAndType(inShapeInfo, outType, false, block.getWorkspace());
  auto result = CONSTANT(outShapeInfo);
  delete[] outShapeInfo;
  return SHAPELIST(result);
}

}  // namespace ops
}  // namespace sd

#endif
