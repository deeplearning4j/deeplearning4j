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
// @author Yurii Shyrma, created on 05.04.2018
//

#include <helpers/MmulHelper.h>
#include <ops/declarable/headers/recurrent.h>
#include <ops/declarable/headers/transforms.h>
#include <ops/declarable/helpers/value_input_stage.h>
#if NOT_EXCLUDED(OP_dynamic_bidirectional_rnn)
namespace sd {
namespace ops {

namespace {
// The arrays a delegated op leaves in its ResultSet are read by the ops that follow it, asynchronously on the op's
// stream, and the ResultSet destructor frees them by a plain delete, under those reads. This takes them out of its hands
// and retires each one on the stream through MmulHelper::deleteTemporary instead.
void retireResults(ResultSet& results) {
  results.setNonRemovable();
  for (int i = 0; i < results.size(); i++) MmulHelper::deleteTemporary(results.at(i));
}
}  // namespace

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(dynamic_bidirectional_rnn, 7, 4, false, 0, 0) {
  auto x = INPUT_VARIABLE(0);
  // input [time x bS x inSize] or [bS x time x inSize], shape depends on timeMajor parameter
  auto WxFW = INPUT_VARIABLE(1);  // input-to-hidden  weights for forward  RNN, [inSize  x numUnitsFW]
  auto WhFW = INPUT_VARIABLE(2);  // hidden-to-hidden weights for forward  RNN, [numUnitsFW x numUnitsFW]
  auto bFW = INPUT_VARIABLE(3);   // biases for forward  RNN, [2*numUnitsFW]
  auto WxBW = INPUT_VARIABLE(4);  // input-to-hidden  weights for backward RNN, [inSize  x numUnitsBW]
  auto WhBW = INPUT_VARIABLE(5);  // hidden-to-hidden weights for backward RNN, [numUnitsBW x numUnitsBW]
  auto bBW = INPUT_VARIABLE(6);   // biases for backward RNN, [2*v]

  NDArray* h0FW = nullptr;  // initial cell output for forward  RNN (at time step = 0) [bS x numUnitsFW]
  NDArray* h0BW = nullptr;  // initial cell output for backward RNN (at time step = 0) [bS x numUnitsBW]
  NDArray* maxTimeStep =
      nullptr;  // vector [bS] containing integer values within [0,time), each element of this vector set max time step
                // per each input in batch, this means there are no calculations for time >= maxTimeStep

  const int timeMajor =
      block.getIArguments()->size() > 0 ? INT_ARG(0) : 0;  // if non zero then [time, bS, ...], else [bS, time, ...]

  switch (block.width()) {
    case 8:
      maxTimeStep = INPUT_VARIABLE(7);
      break;
    case 9:
      h0FW = INPUT_VARIABLE(7);
      h0BW = INPUT_VARIABLE(8);
      break;
    case 10:
      h0FW = INPUT_VARIABLE(7);
      h0BW = INPUT_VARIABLE(8);
      maxTimeStep = INPUT_VARIABLE(9);
      break;
  }

  auto hFW = OUTPUT_VARIABLE(0);  // cell outputs for forward RNN  [time x bS x numUnitsFW] or [bS x time x numUnitsFW],
                                  // shape depends on timeMajor parameter
  auto hBW = OUTPUT_VARIABLE(1);  // cell outputs for backward RNN [time x bS x numUnitsBW] or [bS x time x numUnitsBW],
                                  // shape depends on timeMajor parameter
  auto hFWFinal = OUTPUT_VARIABLE(2);  // final cell out for forward  RNN [bS x numUnitsFW]
  auto hBWFinal = OUTPUT_VARIABLE(3);  // final cell out for backward RNN [bS x numUnitsBF]

  REQUIRE_TRUE(x->rankOf() == 3, 0,
               "DYNAMIC_BIDIRECTIONAL_RNN custom operation: input array must have rank = 3, but got %i instead !",
               x->rankOf());
  REQUIRE_TRUE(WxFW->rankOf() == 2, 0,
               "DYNAMIC_BIDIRECTIONAL_RNN custom operation: input-to-hidden weights array (for forward  RNN) must have "
               "rank = 2, but got %i instead !",
               WxFW->rankOf());
  REQUIRE_TRUE(WxBW->rankOf() == 2, 0,
               "DYNAMIC_BIDIRECTIONAL_RNN custom operation: input-to-hidden weights array (for backward RNN) must have "
               "rank = 2, but got %i instead !",
               WxBW->rankOf());

  const int inRank = x->rankOf();
  int time = timeMajor ? x->sizeAt(0) : x->sizeAt(1);
  const int bS = timeMajor ? x->sizeAt(1) : x->sizeAt(0);
  const int numUnitsFW = WxFW->sizeAt(1);
  const int numUnitsBW = WxBW->sizeAt(1);

  std::vector<LongType> expectedWhFWshape = {numUnitsFW, numUnitsFW};
  std::vector<LongType> expectedWhBWshape = {numUnitsBW, numUnitsBW};
  std::vector<LongType> expectedbFWshape = {2 * numUnitsFW};
  std::vector<LongType> expectedbBWshape = {2 * numUnitsBW};
  REQUIRE_TRUE(WhFW->isSameShape(expectedWhFWshape), 0,
               "DYNAMIC_BIDIRECTIONAL_RNN custom operation: wrong shape of hidden-to-hidden weights array (for forward "
               " RNN), expected is %s but got %s instead !",
               ShapeUtils::shapeAsString(expectedWhFWshape).c_str(), ShapeUtils::shapeAsString(WhFW).c_str());
  REQUIRE_TRUE(WhBW->isSameShape(expectedWhBWshape), 0,
               "DYNAMIC_BIDIRECTIONAL_RNN custom operation: wrong shape of hidden-to-hidden weights array (for "
               "backward RNN), expected is %s but got %s instead !",
               ShapeUtils::shapeAsString(expectedWhBWshape).c_str(), ShapeUtils::shapeAsString(WhBW).c_str());
  REQUIRE_TRUE(bFW->isSameShape(expectedbFWshape), 0,
               "DYNAMIC_BIDIRECTIONAL_RNN custom operation: wrong shape of biases array (for forward  RNN), expected "
               "is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expectedbFWshape).c_str(), ShapeUtils::shapeAsString(bFW).c_str());
  REQUIRE_TRUE(bBW->isSameShape(expectedbBWshape), 0,
               "DYNAMIC_BIDIRECTIONAL_RNN custom operation: wrong shape of biases array (for backward RNN), expected "
               "is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expectedbBWshape).c_str(), ShapeUtils::shapeAsString(bBW).c_str());
  if (h0FW) {
    std::vector<LongType> expectedh0FWshape = {bS, numUnitsFW};
    REQUIRE_TRUE(h0FW->isSameShape(expectedh0FWshape), 0,
                 "DYNAMIC_BIDIRECTIONAL_RNN custom operation: wrong shape of initial cell output array (for forward  "
                 "RNN), expected is %s but got %s instead !",
                 ShapeUtils::shapeAsString(expectedh0FWshape).c_str(), ShapeUtils::shapeAsString(h0FW).c_str());
  }
  if (h0BW) {
    std::vector<LongType> expectedh0BWshape = {bS, numUnitsBW};
    REQUIRE_TRUE(h0BW->isSameShape(expectedh0BWshape), 0,
                 "DYNAMIC_BIDIRECTIONAL_RNN custom operation: wrong shape of initial cell output array (for backward "
                 "RNN), expected is %s but got %s instead !",
                 ShapeUtils::shapeAsString(expectedh0BWshape).c_str(), ShapeUtils::shapeAsString(h0BW).c_str());
  }
  if (maxTimeStep) {
    std::vector<LongType> expectedmaxTimeStepshape = {bS};
    REQUIRE_TRUE(maxTimeStep->isSameShape(expectedmaxTimeStepshape), 0,
                 "DYNAMIC_BIDIRECTIONAL_RNN custom operation: wrong shape of maxTimeStep array, expected is [%i], but "
                 "got %s instead !",
                 bS, ShapeUtils::shapeAsString(maxTimeStep).c_str());
  }

  // x, both directions' weights and biases and the initial cell outputs are value inputs and the descriptor admits any
  // type for each, so they need not share one type. Both recurrences run in one floating type, the one the shape
  // function gives the outputs: the widest floating type among them, FLOAT32 when none is floating. An input of
  // another type is converted to it instead of being rejected (the results are converted into an output of another type
  // by the assignments below); the inputs are left as they were. maxTimeStep is an index (a sequence length), not a
  // value: it keeps its own type.
  std::vector<DataType> valueTypes = {x->dataType(),    WxFW->dataType(), WhFW->dataType(),
                                      bFW->dataType(),  WxBW->dataType(), WhBW->dataType(),
                                      bBW->dataType()};
  if (h0FW) valueTypes.push_back(h0FW->dataType());
  if (h0BW) valueTypes.push_back(h0BW->dataType());
  helpers::ValueInputStage stage(helpers::valueInputJoinType(valueTypes), block.launchContext());
  NDArray* xSeq = stage.input(x);

  // forward steps
  dynamic_rnn dynamicRnn;
  auto resultsFW = dynamicRnn.evaluate({xSeq, stage.input(WxFW), stage.input(WhFW), stage.input(bFW),
                                        stage.input(h0FW), maxTimeStep},
                                       {timeMajor});
  hFW->assign(resultsFW.at(0));  // [time x bS x numUnitsFW] or [bS x time x numUnitsFW]
  hFWFinal->assign(resultsFW.at(1));

  auto seqLen = maxTimeStep;
  if (seqLen == nullptr) {
    std::vector<sd::LongType> shape = {bS};
    seqLen = new NDArray(x->ordering(),shape, INT64, block.launchContext());
    seqLen->assign(time);  // set each element of seqLen to be equal to time
  }

  // reverse x
  reverse_sequence reverse;
  auto resultsIn = timeMajor ? reverse.evaluate({xSeq, seqLen}, {0, 1}) : reverse.evaluate({xSeq, seqLen}, {1, 0});
  REQUIRE_TRUE(resultsIn.status() == sd::Status::OK, 0,
               "dynamic_bidirectional_rnn: there is a problem with reverse on the sequence.");
  auto revInput = resultsIn.at(0);

  // backward steps
  auto resultsBW = dynamicRnn.evaluate({revInput, stage.input(WxBW), stage.input(WhBW), stage.input(bBW),
                                        stage.input(h0BW), maxTimeStep},
                                       {timeMajor});
  auto hBWtemp = resultsBW.at(0);  // [time x bS x numUnitsBW] or [ bS x time xnumUnitsBW]
  hBWFinal->assign(resultsBW.at(1));

  // reverse hBWtemp
  auto resultsOut =
      timeMajor ? reverse.evaluate({hBWtemp, seqLen}, {0, 1}) : reverse.evaluate({hBWtemp, seqLen}, {1, 0});
  hBW->assign(resultsOut.at(0));

  // seqLen is read by the reversals' kernels asynchronously: retired behind them, as the stage's temporaries are.
  // The ResultSet arrays carry the DEFAULT launch context (DeclarableOp.cpp), so deleteTemporary's free runs on the
  // default stream rather than the op's -- that is ordered all the same: freeGpuOnStream's prepareSpecialFree waits on
  // the use events of every kernel still queued against the buffer, whichever stream the free itself runs on.
  if (seqLen != maxTimeStep) MmulHelper::deleteTemporary(seqLen);

  // The results of the four delegated evaluations, the last one first: the reversals and the second recurrence read the
  // arrays of the earlier ones, and the assignments above read the arrays of every one of them.
  retireResults(resultsOut);
  retireResults(resultsBW);
  retireResults(resultsIn);
  retireResults(resultsFW);

  return Status::OK;
}

DECLARE_TYPES(dynamic_bidirectional_rnn) {
  // FP8 operands compute in FLOAT32 and round once (ADR-0166): the helper selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
}

DECLARE_SHAPE_FN(dynamic_bidirectional_rnn) {
  auto xSI = inputShape->at(0);     // input [time x bS x inSize] or [bS x time x inSize], shape depends on timeMajor
  auto WxFWSI = inputShape->at(1);  // input-to-hidden  weights for forward  RNN, [inSize  x numUnitsFW]
  auto WhFWSI = inputShape->at(2);  // hidden-to-hidden weights for forward  RNN, [numUnitsFW x numUnitsFW]
  auto bFWSI = inputShape->at(3);   // biases for forward  RNN, [2*numUnitsFW]
  auto WxBWSI = inputShape->at(4);  // input-to-hidden  weights for backward RNN, [inSize  x numUnitsBW]
  auto WhBWSI = inputShape->at(5);  // hidden-to-hidden weights for backward RNN, [numUnitsBW x numUnitsBW]
  auto bBWSI = inputShape->at(6);   // biases for backward RNN, [2*numUnitsBW]

  LongType* h0FWSI = nullptr;    // initial cell output for forward  RNN (at time step = 0) [bS x numUnitsFW]
  LongType* h0BWSI = nullptr;    // initial cell output for backward RNN (at time step = 0) [bS x numUnitsBW]
  LongType* maxTimeStepSI = nullptr;  // vector [bS] of max time steps per batch entry

  const int timeMajor =
      block.getIArguments()->size() > 0 ? INT_ARG(0) : 0;  // if true then [time, bS, ...], else [bS, time, ...]

  switch (block.width()) {
    case 8:
      maxTimeStepSI = inputShape->at(7);
      break;
    case 9:
      h0FWSI = inputShape->at(7);
      h0BWSI = inputShape->at(8);
      break;
    case 10:
      h0FWSI = inputShape->at(7);
      h0BWSI = inputShape->at(8);
      maxTimeStepSI = inputShape->at(9);
      break;
  }

  REQUIRE_TRUE(shape::rank(xSI) == 3, 0,
               "DYNAMIC_BIDIRECTIONAL_RNN custom operation: input array must have rank = 3, but got %i instead !",
               shape::rank(xSI));
  REQUIRE_TRUE(shape::rank(WxFWSI) == 2, 0,
               "DYNAMIC_BIDIRECTIONAL_RNN custom operation: input-to-hidden weights array (for forward  RNN) must have "
               "rank = 2, but got %i instead !",
               shape::rank(WxFWSI));
  REQUIRE_TRUE(shape::rank(WxBWSI) == 2, 0,
               "DYNAMIC_BIDIRECTIONAL_RNN custom operation: input-to-hidden weights array (for backward RNN) must have "
               "rank = 2, but got %i instead !",
               shape::rank(WxBWSI));

  const int inRank = shape::rank(xSI);
  const int time = timeMajor ? shape::sizeAt(xSI, static_cast<LongType>(0)) : shape::sizeAt(xSI, static_cast<LongType>(1));
  const int bS = timeMajor ? shape::sizeAt(xSI, static_cast<LongType>(1)) : shape::sizeAt(xSI, static_cast<LongType>(0));
  const int numUnitsFW = shape::sizeAt(WxFWSI, static_cast<LongType>(1));
  const int numUnitsBW = shape::sizeAt(WxBWSI, static_cast<LongType>(1));

  std::vector<LongType> expectedWhFWshape = {numUnitsFW, numUnitsFW};
  std::vector<LongType> expectedWhBWshape = {numUnitsBW, numUnitsBW};
  std::vector<LongType> expectedbFWshape = {2 * numUnitsFW};
  std::vector<LongType> expectedbBWshape = {2 * numUnitsBW};

  REQUIRE_TRUE(ShapeUtils::areShapesEqual(WhFWSI, expectedWhFWshape), 0,
               "DYNAMIC_BIDIRECTIONAL_RNN custom operation: wrong shape of hidden-to-hidden weights array (for forward "
               " RNN), expected is %s but got %s instead !",
               ShapeUtils::shapeAsString(expectedWhFWshape).c_str(), ShapeUtils::shapeAsString(WhFWSI).c_str());
  REQUIRE_TRUE(ShapeUtils::areShapesEqual(WhBWSI, expectedWhBWshape), 0,
               "DYNAMIC_BIDIRECTIONAL_RNN custom operation: wrong shape of hidden-to-hidden weights array (for "
               "backward RNN), expected is %s but got %s instead !",
               ShapeUtils::shapeAsString(expectedWhBWshape).c_str(), ShapeUtils::shapeAsString(WhBWSI).c_str());
  REQUIRE_TRUE(ShapeUtils::areShapesEqual(bFWSI, expectedbFWshape), 0,
               "DYNAMIC_BIDIRECTIONAL_RNN custom operation: wrong shape of biases array (for forward  RNN), expected "
               "is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expectedbFWshape).c_str(), ShapeUtils::shapeAsString(bFWSI).c_str());
  REQUIRE_TRUE(ShapeUtils::areShapesEqual(bBWSI, expectedbBWshape), 0,
               "DYNAMIC_BIDIRECTIONAL_RNN custom operation: wrong shape of biases array (for backward RNN), expected "
               "is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expectedbBWshape).c_str(), ShapeUtils::shapeAsString(bBWSI).c_str());
  if (h0FWSI) {
    std::vector<LongType> expectedh0FWshape = {bS, numUnitsFW};
    REQUIRE_TRUE(ShapeUtils::areShapesEqual(h0FWSI, expectedh0FWshape), 0,
                 "DYNAMIC_BIDIRECTIONAL_RNN custom operation: wrong shape of initial cell output array (for forward  "
                 "RNN), expected is %s but got %s instead !",
                 ShapeUtils::shapeAsString(expectedh0FWshape).c_str(), ShapeUtils::shapeAsString(h0FWSI).c_str());
  }
  if (h0BWSI) {
    std::vector<LongType> expectedh0BWshape = {bS, numUnitsBW};
    REQUIRE_TRUE(ShapeUtils::areShapesEqual(h0BWSI, expectedh0BWshape), 0,
                 "DYNAMIC_BIDIRECTIONAL_RNN custom operation: wrong shape of initial cell output array (for backward "
                 "RNN), expected is %s but got %s instead !",
                 ShapeUtils::shapeAsString(expectedh0BWshape).c_str(), ShapeUtils::shapeAsString(h0BWSI).c_str());
  }
  if (maxTimeStepSI) {
    std::vector<LongType> expectedmaxTimeStepshape = {bS};
    REQUIRE_TRUE(ShapeUtils::areShapesEqual(maxTimeStepSI, expectedmaxTimeStepshape), 0,
                 "DYNAMIC_BIDIRECTIONAL_RNN custom operation: wrong shape of maxTimeStep array, expected is [%i], but "
                 "got %s instead !",
                 bS, ShapeUtils::shapeAsString(maxTimeStepSI).c_str());
  }

  // evaluate output shapeInfos
  LongType *hFWShapeInfo(nullptr), *hBWShapeInfo(nullptr), *hFWFinalPrevShapeInfo(nullptr),
      *hBWFinalPrevShapeInfo(nullptr);
  ALLOCATE(hFWShapeInfo, block.getWorkspace(), shape::shapeInfoLength(inRank), sd::LongType);
  ALLOCATE(hBWShapeInfo, block.getWorkspace(), shape::shapeInfoLength(inRank), sd::LongType);
  ALLOCATE(hFWFinalPrevShapeInfo, block.getWorkspace(), shape::shapeInfoLength(inRank - 1), sd::LongType);
  ALLOCATE(hBWFinalPrevShapeInfo, block.getWorkspace(), shape::shapeInfoLength(inRank - 1), sd::LongType);

  hFWShapeInfo[0] = hBWShapeInfo[0] = inRank;
  hFWShapeInfo[1] = hBWShapeInfo[1] = timeMajor ? time : bS;
  hFWShapeInfo[2] = hBWShapeInfo[2] = timeMajor ? bS : time;
  hFWShapeInfo[3] = numUnitsFW;
  hBWShapeInfo[3] = numUnitsBW;
  hFWFinalPrevShapeInfo[0] = hBWFinalPrevShapeInfo[0] = inRank - 1;
  hFWFinalPrevShapeInfo[1] = hBWFinalPrevShapeInfo[1] = bS;
  hFWFinalPrevShapeInfo[2] = numUnitsFW;
  hBWFinalPrevShapeInfo[2] = numUnitsBW;

  // x, the weights, the biases and the initial cell outputs admit ANY type while the outputs are floats: the join of
  // their floating types, FLOAT32 when none is floating (the type the body computes in); maxTimeStep is an index and
  // takes no part
  std::vector<DataType> valueTypes = {
      ArrayOptions::dataType(xSI),   ArrayOptions::dataType(WxFWSI), ArrayOptions::dataType(WhFWSI),
      ArrayOptions::dataType(bFWSI), ArrayOptions::dataType(WxBWSI), ArrayOptions::dataType(WhBWSI),
      ArrayOptions::dataType(bBWSI)};
  if (h0FWSI) valueTypes.push_back(ArrayOptions::dataType(h0FWSI));
  if (h0BWSI) valueTypes.push_back(ArrayOptions::dataType(h0BWSI));
  const DataType outType = helpers::valueInputJoinType(valueTypes);
  ShapeUtils::updateStridesAndType(hFWShapeInfo, outType, shape::order(xSI));
  ShapeUtils::updateStridesAndType(hBWShapeInfo, outType, shape::order(xSI));
  ShapeUtils::updateStridesAndType(hFWFinalPrevShapeInfo, outType, shape::order(xSI));
  ShapeUtils::updateStridesAndType(hBWFinalPrevShapeInfo, outType, shape::order(xSI));

  auto hFWShapeInfoConstant = CONSTANT(hFWShapeInfo);
  auto hBWShapeInfoConstant = CONSTANT(hBWShapeInfo);
  auto hFWFinalPrevShapeInfoConstant = CONSTANT(hFWFinalPrevShapeInfo);
  auto hBWFinalPrevShapeInfoConstant = CONSTANT(hBWFinalPrevShapeInfo);
  RELEASE(hFWShapeInfo, block.getWorkspace());
  RELEASE(hBWShapeInfo, block.getWorkspace());
  RELEASE(hFWFinalPrevShapeInfo, block.getWorkspace());
  RELEASE(hBWFinalPrevShapeInfo, block.getWorkspace());
  return SHAPELIST(hFWShapeInfoConstant, hBWShapeInfoConstant, hFWFinalPrevShapeInfoConstant,
                   hBWFinalPrevShapeInfoConstant);
}

}  // namespace ops
}  // namespace sd

#endif
