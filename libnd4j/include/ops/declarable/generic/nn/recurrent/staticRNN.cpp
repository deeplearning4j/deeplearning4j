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
// @author Yurii Shyrma, created on 02.04.2018
//

#include <ops/declarable/headers/recurrent.h>
#include <ops/declarable/helpers/rnn.h>
#include <ops/declarable/helpers/value_input_stage.h>
#if NOT_EXCLUDED(OP_static_rnn)
namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(static_rnn, 4, 2, false, 0, 0) {
  auto x = INPUT_VARIABLE(0);   // input [time x bS x inSize]
  auto Wx = INPUT_VARIABLE(1);  // input-to-hidden  weights, [inSize  x numUnits]
  auto Wh = INPUT_VARIABLE(2);  // hidden-to-hidden weights, [numUnits x numUnits]
  auto b = INPUT_VARIABLE(3);   // biases for, [2*numUnits]

  NDArray* h0 = nullptr;  // initial cell output (at time step = 0) [bS x numUnits]
  NDArray* maxTimeStep =
      nullptr;  // vector [bS] containing integer values within [0,time), each element of this vector set max time step
                // per each input in batch, this means there are no calculations for time >= maxTimeStep

  if (block.width() == 5) {
    if ((*INPUT_VARIABLE(4)).rankOf() == 2)
      h0 = INPUT_VARIABLE(4);
    else
      maxTimeStep = INPUT_VARIABLE(4);
  } else if (block.width() == 6) {
    h0 = INPUT_VARIABLE(4);
    maxTimeStep = INPUT_VARIABLE(5);
  }

  auto h = OUTPUT_VARIABLE(0);       // cell outputs [time x bS x numUnits]
  auto hFinal = OUTPUT_VARIABLE(1);  // at the end it will store cell final non-zero output [bS x numUnits]

  REQUIRE_TRUE(x->rankOf() == 3, 0,
               "STATIC_RNN custom operation: input array x must have rank = 3, but got %i instead !", x->rankOf());
  REQUIRE_TRUE(Wx->rankOf() == 2, 0,
               "STATIC_RNN custom operation: input-to-hidden weights array must have rank = 2, but got %i instead !",
               Wx->rankOf());

  const int time = x->sizeAt(0);
  const int bS = x->sizeAt(1);
  const int inSize = x->sizeAt(2);
  const int numUnits = Wx->sizeAt(1);

  const std::vector<LongType> expectedWhShape = {numUnits, numUnits};
  const std::vector<LongType> expectedbShape = {2 * numUnits};

  REQUIRE_TRUE(Wh->isSameShape(expectedWhShape), 0,
               "STATIC_RNN custom operation: wrong shape of hidden-to-hidden weights array, expected is %s, but got %s "
               "instead !",
               ShapeUtils::shapeAsString(expectedWhShape).c_str(), ShapeUtils::shapeAsString(Wh).c_str());
  REQUIRE_TRUE(b->isSameShape(expectedbShape), 0,
               "STATIC_RNN custom operation: wrong shape of biases array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expectedbShape).c_str(), ShapeUtils::shapeAsString(b).c_str());
  if (h0) {
    const std::vector<LongType> expectedh0Shape = {bS, numUnits};
    REQUIRE_TRUE(
        h0->isSameShape(expectedh0Shape), 0,
        "STATIC_RNN custom operation: wrong shape of initial cell output array, expected is %s but got %s instead !",
        ShapeUtils::shapeAsString(expectedh0Shape).c_str(), ShapeUtils::shapeAsString(h0).c_str());
  }
  if (maxTimeStep)
    REQUIRE_TRUE(maxTimeStep->isSameShape({bS}), 0,
                 "STATIC_RNN custom operation: wrong shape of maxTimeStep array, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({bS}).c_str(), ShapeUtils::shapeAsString(maxTimeStep).c_str());

  // x, Wx, Wh, b and the initial cell output are value inputs and the descriptor admits any type for each, so they need
  // not share one type. The recurrence runs in one floating type, the one the shape function gives the outputs: the
  // widest floating type among them, FLOAT32 when none is floating. An input of another type is converted to it and an
  // output of another type is computed in it and then converted, instead of being rejected; the inputs are left as they
  // were. maxTimeStep is an index (a sequence length), not a value: it keeps its own type.
  std::vector<DataType> valueTypes = {x->dataType(), Wx->dataType(), Wh->dataType(), b->dataType()};
  if (h0) valueTypes.push_back(h0->dataType());
  helpers::ValueInputStage stage(helpers::valueInputJoinType(valueTypes), block.launchContext());
  NDArray* hResult = stage.output(h);
  NDArray* hFinalResult = stage.output(hFinal);

  helpers::rnnTimeLoop(block.launchContext(), stage.input(x), stage.input(Wx), stage.input(Wh), stage.input(b),
                       stage.input(h0), maxTimeStep, hResult, hFinalResult);
  stage.commit();

  return Status::OK;
}

DECLARE_TYPES(static_rnn) {
  // FP8 operands compute in FLOAT32 and round once (ADR-0166): the helper selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
}

DECLARE_SHAPE_FN(static_rnn) {
  auto xShapeInfo = inputShape->at(0);   // input [time x bS x inSize]
  auto WxShapeInfo = inputShape->at(1);  // input-to-hidden  weights, [inSize  x numUnits]
  auto WhShapeInfo = inputShape->at(2);  // hidden-to-hidden weights, [numUnits x numUnits]
  auto bShapeInfo = inputShape->at(3);   // biases for, [2*numUnits]

  const LongType* h0ShapeInfo = nullptr;  // initial cell output (at time step = 0) [bS x numUnits]
  const LongType* maxTimeStepShapeInfo =
      nullptr;  // vector [bS] containing integer values within [0,time), each element of this vector set max time step
                // per each input in batch, this means there are no calculations for time >= maxTimeStep

  if (block.width() == 5) {
    if (inputShape->at(4)[0] == 2)
      h0ShapeInfo = inputShape->at(4);
    else
      maxTimeStepShapeInfo = inputShape->at(4);
  } else if (block.width() == 6) {
    h0ShapeInfo = inputShape->at(4);
    maxTimeStepShapeInfo = inputShape->at(5);
  }

  REQUIRE_TRUE(xShapeInfo[0] == 3, 0,
               "STATIC_RNN custom operation: input array x must have rank = 3, but got %i instead !", xShapeInfo[0]);
  REQUIRE_TRUE(WxShapeInfo[0] == 2, 0,
               "STATIC_RNN custom operation: input-to-hidden weights array must have rank = 2, but got %i instead !",
               WxShapeInfo[0]);

  const int inRank = xShapeInfo[0];
  const int time = xShapeInfo[1];
  const int bS = xShapeInfo[2];
  const int numUnits = WxShapeInfo[2];

  const std::vector<LongType> expectedWhShape = {numUnits, numUnits};
  const std::vector<LongType> expectedbShape = {2 * numUnits};

  REQUIRE_TRUE(ShapeUtils::areShapesEqual(WhShapeInfo, expectedWhShape), 0,
               "STATIC_RNN custom operation: wrong shape of hidden-to-hidden weights array, expected is %s, but got %s "
               "instead !",
               ShapeUtils::shapeAsString(expectedWhShape).c_str(), ShapeUtils::shapeAsString(WhShapeInfo).c_str());
  REQUIRE_TRUE(ShapeUtils::areShapesEqual(bShapeInfo, expectedbShape), 0,
               "STATIC_RNN custom operation: wrong shape of biases array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expectedbShape).c_str(), ShapeUtils::shapeAsString(bShapeInfo).c_str());
  if (h0ShapeInfo) {
    const std::vector<LongType> expectedh0Shape = {bS, numUnits};
    REQUIRE_TRUE(
        ShapeUtils::areShapesEqual(h0ShapeInfo, expectedh0Shape), 0,
        "STATIC_RNN custom operation: wrong shape of initial cell output array, expected is %s but got %s instead !",
        ShapeUtils::shapeAsString(expectedh0Shape).c_str(), ShapeUtils::shapeAsString(h0ShapeInfo).c_str());
  }
  if (maxTimeStepShapeInfo)
    REQUIRE_TRUE(ShapeUtils::areShapesEqual(maxTimeStepShapeInfo, {bS}), 0,
                 "STATIC_RNN custom operation: wrong shape of maxTimeStep array, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({bS}).c_str(), ShapeUtils::shapeAsString(maxTimeStepShapeInfo).c_str());

  // evaluate output shapeInfos
  LongType *hShapeInfo(nullptr), *hPrevShapeInfo(nullptr);
  ALLOCATE(hShapeInfo, block.getWorkspace(), shape::shapeInfoLength(inRank), sd::LongType);
  ALLOCATE(hPrevShapeInfo, block.getWorkspace(), shape::shapeInfoLength(inRank - 1), sd::LongType);

  hShapeInfo[0] = inRank;
  hPrevShapeInfo[0] = inRank - 1;
  hShapeInfo[1] = time;
  hShapeInfo[2] = hPrevShapeInfo[1] = bS;
  hShapeInfo[3] = hPrevShapeInfo[2] = numUnits;

  // x, the weights, the biases and the initial cell output admit ANY type while the outputs are floats: the join of
  // their floating types, FLOAT32 when none is floating (the type the body computes in); maxTimeStep is an index and
  // takes no part
  std::vector<DataType> valueTypes = {ArrayOptions::dataType(xShapeInfo), ArrayOptions::dataType(WxShapeInfo),
                                      ArrayOptions::dataType(WhShapeInfo), ArrayOptions::dataType(bShapeInfo)};
  if (h0ShapeInfo) valueTypes.push_back(ArrayOptions::dataType(h0ShapeInfo));
  const DataType outType = helpers::valueInputJoinType(valueTypes);
  ShapeUtils::updateStridesAndType(hShapeInfo, outType, shape::order(xShapeInfo));
  ShapeUtils::updateStridesAndType(hPrevShapeInfo, outType, shape::order(xShapeInfo));

  auto hShapeInfoConstant = CONSTANT(hShapeInfo);
  auto hPrevShapeInfoConstant = CONSTANT(hPrevShapeInfo);
  RELEASE(hShapeInfo, block.getWorkspace());
  RELEASE(hPrevShapeInfo, block.getWorkspace());
  return SHAPELIST(hShapeInfoConstant, hPrevShapeInfoConstant);
}

}  // namespace ops
}  // namespace sd
#endif
