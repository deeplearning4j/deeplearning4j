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
//  @author Adam Gibson
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_clipbyvalue)

#include <ops/declarable/headers/transforms.h>
#include <ops/declarable/helpers/transforms.h>

namespace sd {
namespace ops {
CONFIGURABLE_OP_IMPL(clipbyvalue, -2, 1, true, -2, 0) {
 auto input = INPUT_VARIABLE(0);
 auto output = OUTPUT_VARIABLE(0);

 // When 3+ inputs are provided (input, min, max), always use input arrays.
 // This is the ONNX calling convention. Only use tArgs when there's a single input
 // and tArgs are explicitly provided (the legacy/direct calling convention).
 if (block.width() < 3 && block.getTArguments()->size() > 0) {
   auto left = T_ARG(0);
   auto right = T_ARG(1);

   // A clamp to [left, right] is defined for left == right (every element becomes that bound, a tie passing the
   // element), as the tensor-bound branch below already computes it; only an inverted pair or a NaN bound is no
   // clamp.
   REQUIRE_TRUE(left <= right, 0, "clip_by_value: left bound should not exceed right. But %f > %f given.", left,
                right);
   helpers::clipByValue(block.launchContext(), input, left, right, output);

 } else {
   auto left = INPUT_VARIABLE(1);
   auto right = INPUT_VARIABLE(2);

   // x is z's type here (setValueInputs below), and the descriptor admits
   // only float and integer outputs: any other type is an unwritten output.
   const DataType type = input->dataType();
   REQUIRE_TRUE(DataTypeUtils::isR(type) || (DataTypeUtils::isZ(type) && !DataTypeUtils::isB(type)), 0,
                "clip_by_value: no kernel for input dtype %s", DataTypeUtils::asString(type).c_str());
   // Element 0 of each bound, read in x's type (clip_bound_words.h's
   // clipBoundWordsFromTensors): exact for an integer x, rounded to x's type
   // for a float x, as each type's former e<X>(0) read did.
   helpers::clipByValue(block.launchContext(), input, left, right, output);
 }

 return Status::OK;
}

DECLARE_SYN(ClipByValue, clipbyvalue);

DECLARE_TYPES(clipbyvalue) {
 getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS, ALL_INTS});
 getOpDescriptor()->addTraits(OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
 // x is admitted as numeric/BOOL against a float/integer-only output (a BOOL x always
 // writes a non-BOOL z): ValueInputDtypeGuard converts it to z's dtype before
 // the body runs, so the body clips in z's type (DataTypeAdmission.h).
 getOpDescriptor()->setValueInputs({0});
}
}  // namespace ops
}  // namespace sd

#endif