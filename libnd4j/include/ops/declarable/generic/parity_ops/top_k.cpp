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
//  @author sgazeos@gmail.com
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_top_k)

#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/top_k.h>

namespace sd {
namespace ops {
CUSTOM_OP_IMPL(top_k, 1, 2, false, 0, 0) {
  auto x = INPUT_VARIABLE(0);
  int k = 1;  // from params
  bool needSort = true;

  auto values = OUTPUT_VARIABLE(0);
  auto indices = OUTPUT_VARIABLE(1);

  if (block.numB() == 1) {
      needSort = B_ARG(0);
  }

  if (block.width() == 1) {
    if (block.numI() > 0) {
      k = INT_ARG(0);
    }
  } else {
    k = INPUT_VARIABLE(1)->e<int>(0);
  }

  REQUIRE_TRUE(k <= x->sizeAt(-1), 0, "top_k: k should not be greater than last dimension");
  REQUIRE_TRUE(k > 0, 0, "top_k: k should be positive, but %i given.", k);

  auto res = helpers::topKFunctor(block.launchContext(), x, values, indices, k, needSort);
  return res;
}

DECLARE_SHAPE_FN(top_k) {
  auto shapeList = SHAPELIST();
  auto in = inputShape->at(0);
  int shapeRank = shape::rank(in);
  int k = 1;  // default output shape is size 1

  if (block.width() == 2) {
    k = INPUT_VARIABLE(1)->e<int>(0);
  } else if (block.numI() > 0) {
    k = INT_ARG(0);
  }


  REQUIRE_TRUE(k > 0, 0, "top_k: k should be positive, but %i given.", k);

  for (int e = 0; e < 2; e++) {  // 2 element tuple at output
    LongType* aShape;
    ALLOCATE(aShape, block.getWorkspace(), shape::shapeInfoLength(shapeRank), sd::LongType);
    aShape[0] = shapeRank;
    for (LongType i = 1; i < shapeRank; ++i) aShape[i] = shape::sizeAt(in, i - 1);
    aShape[shapeRank] = k;

    shape::updateStrides(aShape, shape::order(in), false);
    shapeList->push_back(ConstantShapeHelper::getInstance().createShapeInfo(
        (e == 0 ? ArrayOptions::dataType(in) : INT64), aShape));

    RELEASE(aShape, block.getWorkspace());
  }
  return shapeList;
}

DECLARE_TYPES(top_k) {
  // FP8 (ADR-0166): topKFunctor instantiates SD_COMMON_TYPES, which holds no FP8 type, and the ranking compares values,
  // which a byte view would order by code. FP8 converts exactly to FLOAT32 and the values output rounds once back: every
  // finite code and e5m2's infinities come back unchanged and a NaN comes back a quiet NaN, its payload not part of the
  // contract (ADR-0154 Rule 1). topKRanksBefore's order, NaN above everything with ties to the lower index, is the same
  // at FLOAT32. The indices output is INT32/INT64 and never FP8; a k tensor is read as its value.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedInputTypes(1, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedOutputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedOutputTypes(1, {ALL_INDICES})
      ->setNumberOfStructuralIArgs(1);
  // OP_TRAIT_DATA_DEPENDENT is orthogonal to shape dependence (NativePlanCompiler.cpp
  // only consults OP_TRAIT_VALUE_DEPENDENT_SHAPE for slot.flags.outputShapeDependsOnInputValues).
  // top_k's shape fn reads INPUT_VARIABLE(1) (k) when wired as a tensor (block.width() == 2);
  // the iArg-only invocation (width==1) is excluded by the natural numInputs gating in
  // hasShapeValueInputs()/usesInputValuesForShape().
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING | OP_TRAIT_DATA_DEPENDENT |
                               OP_TRAIT_VALUE_DEPENDENT_SHAPE);
  getOpDescriptor()->setShapeValueInputs({1});
}
}  // namespace ops
}  // namespace sd

#endif
