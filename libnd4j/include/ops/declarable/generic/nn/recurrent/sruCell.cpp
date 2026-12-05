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
//  @author Yurii Shyrma, created on 05.12.2017
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_sruCell)

#include <helpers/MmulHelper.h>
#include <ops/declarable/headers/recurrent.h>
#include <ops/declarable/helpers/sru.h>
#include <ops/declarable/helpers/value_input_stage.h>

namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(sruCell, 4, 2, false, 0, 0) {
  auto xt = INPUT_VARIABLE(0);    // input [bS x inSize], bS - batch size, inSize - number of features
  auto ct_1 = INPUT_VARIABLE(1);  // previous cell state ct  [bS x inSize], that is at previous time step t-1
  auto w = INPUT_VARIABLE(2);     // weights [inSize x 3*inSize]
  auto b = INPUT_VARIABLE(3);     // biases [2*inSize]

  auto ht = OUTPUT_VARIABLE(0);  // current cell output [bS x inSize], that is at current time step t
  auto ct = OUTPUT_VARIABLE(1);  // current cell state  [bS x inSize], that is at current time step t

  REQUIRE_TRUE(xt->rankOf() == 2, 0, "SRUCELL operation: rank of the input must be 2 [bS x inSize], but got %i instead !",
               xt->rankOf());

  const int rank = xt->rankOf();
  const int bS = xt->sizeAt(0);
  const int inSize = xt->sizeAt(1);  // inSize - number of features

  // input shapes validation
  const std::vector<LongType> correctCt_1Shape = {bS, inSize};
  const std::vector<LongType> correctWShape = {inSize, 3 * inSize};
  const std::vector<LongType> correctBShape = {2 * inSize};

  REQUIRE_TRUE(ct_1->isSameShape(correctCt_1Shape), 0,
               "SRUCELL operation: wrong shape of previous cell state, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(correctCt_1Shape).c_str(), ShapeUtils::shapeAsString(ct_1).c_str());
  REQUIRE_TRUE(w->isSameShape(correctWShape), 0,
               "SRUCELL operation: wrong shape of weights, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(correctWShape).c_str(), ShapeUtils::shapeAsString(w).c_str());
  REQUIRE_TRUE(b->isSameShape(correctBShape), 0,
               "SRUCELL operation: wrong shape of biases, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(correctBShape).c_str(), ShapeUtils::shapeAsString(b).c_str());

  // Every input is a value input and the descriptor admits any type for it, so they need not share one type. The cell
  // runs in one floating type, the one the shape function gives the outputs: the widest floating type among the
  // inputs, FLOAT32 when none is floating. An input of another type is converted to it and an output of another type is
  // computed in it and then converted, instead of being rejected; the inputs are left as they were.
  const DataType computeType = helpers::valueInputJoinType({xt->dataType(), ct_1->dataType(), w->dataType(), b->dataType()});
  // The holder retires every array on ANY exit, the last one made first, so a failed check between the conversions and
  // the end no longer leaks them (the AttentionScratch pattern of multi_head_dot_product_attention.cpp).
  struct OwnedTemporaries {
    std::vector<NDArray*> arrays;
    NDArray* keep(NDArray* array) {
      arrays.push_back(array);
      return array;
    }
    ~OwnedTemporaries() {
      for (auto it = arrays.rbegin(); it != arrays.rend(); ++it) MmulHelper::deleteTemporary(*it);
    }
  } owned;
  auto asComputeType = [&](NDArray* arr) -> NDArray* {
    if (arr->dataType() == computeType) return arr;
    NDArray* converted = arr->cast(computeType);
    owned.keep(converted);
    return converted;
  };
  std::vector<LongType> outShape = {bS, inSize};
  NDArray* outputs[] = {ht, ct};
  NDArray* results[] = {ht, ct};
  for (int i = 0; i < 2; i++) {
    if (outputs[i]->dataType() == computeType) continue;
    results[i] = new NDArray('c', outShape, computeType, block.launchContext());
    owned.keep(results[i]);
  }

  helpers::sruCell(block.launchContext(), asComputeType(xt), asComputeType(ct_1), asComputeType(w), asComputeType(b),
                   results[0], results[1]);

  for (int i = 0; i < 2; i++)
    if (results[i] != outputs[i]) outputs[i]->assign(results[i]);
  // The holder retires every converted input and staged result behind their last consumer on the op's stream (as
  // ValueInputStage does), not freed under it.

  return Status::OK;
}

DECLARE_TYPES(sruCell) {
  // FP8 operands compute in FLOAT32 and round once (ADR-0166): the helper selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
}

DECLARE_SHAPE_FN(sruCell) {
  auto xtShapeInfo = inputShape->at(0);    // input [bS x inSize], bS - batch size, inSize - number of features
  auto ct_1ShapeInfo = inputShape->at(1);  // previous cell state ct  [bS x inSize], that is at previous time step t-1
  auto wShapeInfo = inputShape->at(2);     // weights [inSize x 3*inSize]
  auto bShapeInfo = inputShape->at(3);     // biases [2*inSize]

  REQUIRE_TRUE(xtShapeInfo[0] == 2, 0, "SRUCELL operation: rank of the input must be 2 [bS x inSize], but got %i instead !",
               (int)xtShapeInfo[0]);

  const int rank = xtShapeInfo[0];
  const int bS = xtShapeInfo[1];
  const int inSize = xtShapeInfo[2];  // inSize - number of features

  // input shapes validation
  const std::vector<LongType> correctCt_1Shape = {bS, inSize};
  const std::vector<LongType> correctWShape = {inSize, 3 * inSize};
  const std::vector<LongType> correctBShape = {2 * inSize};

  REQUIRE_TRUE(ShapeUtils::areShapesEqual(ct_1ShapeInfo, correctCt_1Shape), 0,
               "SRUCELL operation: wrong shape of previous cell state, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(correctCt_1Shape).c_str(), ShapeUtils::shapeAsString(ct_1ShapeInfo).c_str());
  REQUIRE_TRUE(ShapeUtils::areShapesEqual(wShapeInfo, correctWShape), 0,
               "SRUCELL operation: wrong shape of weights, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(correctWShape).c_str(), ShapeUtils::shapeAsString(wShapeInfo).c_str());
  REQUIRE_TRUE(ShapeUtils::areShapesEqual(bShapeInfo, correctBShape), 0,
               "SRUCELL operation: wrong shape of biases, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(correctBShape).c_str(), ShapeUtils::shapeAsString(bShapeInfo).c_str());

  // evaluate output shapeInfos
  LongType *hShapeInfo(nullptr), *cShapeInfo(nullptr);
  ALLOCATE(hShapeInfo, block.getWorkspace(), shape::shapeInfoLength(rank), sd::LongType);  // [bS x numProj]
  ALLOCATE(cShapeInfo, block.getWorkspace(), shape::shapeInfoLength(rank), sd::LongType);  // [bS x numUnits]

  hShapeInfo[0] = cShapeInfo[0] = rank;
  hShapeInfo[1] = cShapeInfo[1] = bS;
  hShapeInfo[2] = cShapeInfo[2] = inSize;

  // every input admits ANY type while the outputs are floats: the join of the floating input types, FLOAT32 when none
  // is floating (the type the body computes in)
  const DataType outType =
      helpers::valueInputJoinType({ArrayOptions::dataType(xtShapeInfo), ArrayOptions::dataType(ct_1ShapeInfo),
                          ArrayOptions::dataType(wShapeInfo), ArrayOptions::dataType(bShapeInfo)});
  ShapeUtils::updateStridesAndType(hShapeInfo, outType, shape::order(ct_1ShapeInfo));
  ShapeUtils::updateStridesAndType(cShapeInfo, outType, shape::order(ct_1ShapeInfo));

  auto hShapeInfoConstant = ConstantShapeHelper::getInstance().createFromExisting(hShapeInfo);
  auto cShapeInfoConstant = ConstantShapeHelper::getInstance().createFromExisting(cShapeInfo);
  RELEASE(hShapeInfo, block.getWorkspace());
  RELEASE(cShapeInfo, block.getWorkspace());
  return SHAPELIST(hShapeInfoConstant, cShapeInfoConstant);
}

}  // namespace ops
}  // namespace sd

#endif
