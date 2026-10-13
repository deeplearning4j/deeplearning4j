/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
// @author Yurii Shyrma (iuriish@yahoo.com)
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_gru)

#include <ops/declarable/headers/recurrent.h>
#include <ops/declarable/helpers/gru.h>
#include <cmath>

namespace sd {
namespace ops {

static bool validGruParameters(sd::graph::Context& block) {
  if (block.numI() == 0 && block.numT() == 0) return true;
  if (block.numI() != 2 || block.numT() != 5) return false;
  if (INT_ARG(0) < 0 || INT_ARG(0) > 10 || INT_ARG(1) < 0 || INT_ARG(1) > 10) return false;
  for (int i = 0; i < 5; ++i) if (!std::isfinite(T_ARG(i))) return false;
  return T_ARG(0) == -1 || T_ARG(0) >= 0;
}

static std::vector<float> gruParameters(sd::graph::Context& block) {
  if (block.numI() == 0) return {};
  return {static_cast<float>(T_ARG(0)), static_cast<float>(INT_ARG(0)), static_cast<float>(T_ARG(1)),
          static_cast<float>(T_ARG(2)), static_cast<float>(INT_ARG(1)), static_cast<float>(T_ARG(3)),
          static_cast<float>(T_ARG(4))};
}

static bool validGruLengths(NDArray* seqLen, LongType batch, LongType time) {
  if (seqLen == nullptr) return true;
  if (!seqLen->isZ() || seqLen->rankOf() != 1 || seqLen->lengthOf() != batch) return false;
  for (LongType i = 0; i < batch; ++i) {
    const LongType length = seqLen->e<LongType>(i);
    if (length < 0 || length > time) return false;
  }
  return true;
}

//////////////////////////////////////////////////////////////////////////
// Gate order [reset, update, cell]. B_ARG(0) = linearBeforeReset selects the cell-gate form:
//   true  (also the default when no B arg is given):
//         c = tanh(x × Wxc + bc + r * (hI × Whc + bRc))   (ONNX linear_before_reset=1, Keras reset_after, cuDNN)
//   false: c = tanh(x × Wxc + bc + (r * hI) × Whc + bRc)   (ONNX linear_before_reset=0, Cho et al. 2014)
// Input 5 (optional) is the recurrent cell bias bRc [nOut]; absent means 0.
CUSTOM_OP_IMPL(gru, 5, 1, false, 0, 0) {
  const bool hasSeqLen = block.numB() > 1 && B_ARG(1);
  const auto floatInputs = block.width() - (hasSeqLen ? 1 : 0);
  REQUIRE_TRUE(floatInputs == 5 || floatInputs == 6, 0, "GRU: expected x,hI,Wx,Wh,b[,bRc][,sequence_lens]");
  REQUIRE_TRUE(validGruParameters(block), 0, "GRU: expected IArgs f/g IDs 0..10 and finite TArgs clip,alphaF,betaF,alphaG,betaG");
  auto x = INPUT_VARIABLE(0);   // input [time, bS, nIn]
  auto hI = INPUT_VARIABLE(1);  // initial cell output (at time step = 0) [bS, nOut]

  auto Wx = INPUT_VARIABLE(2);  // input-to-hidden  weights, [nIn, 3*nOut]
  auto Wh = INPUT_VARIABLE(3);  // hidden-to-hidden weights, [nOut, 3*nOut]
  auto b = INPUT_VARIABLE(4);   // biases, [3*nOut]
  auto bRc = floatInputs == 6 ? INPUT_VARIABLE(5) : nullptr;
  auto seqLen = hasSeqLen ? INPUT_VARIABLE(floatInputs) : nullptr;

  auto h = OUTPUT_VARIABLE(0);  // cell outputs [time, bS, nOut], that is per each time step

  const bool linearBeforeReset = block.numB() > 0 ? B_ARG(0) : true;

  REQUIRE_TRUE(x->rankOf() == 3 && hI->rankOf() == 2, 0, "GRU: x must be rank 3 and hI rank 2");
  for (int i = 0; i < floatInputs; ++i)
    REQUIRE_TRUE(INPUT_VARIABLE(i)->isR() && INPUT_VARIABLE(i)->dataType() == hI->dataType(), 0,
                 "GRU: all data tensors must share a floating dtype");
  REQUIRE_TRUE(validGruLengths(seqLen, x->sizeAt(1), x->sizeAt(0)), 0,
               "GRU: sequence_lens must be an integer [batch] with values in [0,time]");

  const LongType bS = x->sizeAt(1);
  const LongType nIn = x->sizeAt(2);
  const LongType nOut = hI->sizeAt(1);

  const std::vector<LongType> h0CorrectShape = {bS, nOut};
  const std::vector<LongType> wxCorrectShape = {nIn, 3 * nOut};
  const std::vector<LongType> whCorrectShape = {nOut, 3 * nOut};
  const std::vector<LongType> bCorrectShape = {3 * nOut};
  const std::vector<LongType> bRcCorrectShape = {nOut};

  if (bRc != nullptr)
    REQUIRE_TRUE(bRc->isSameShape(bRcCorrectShape), 0,
                 "GRU operation: wrong shape of recurrent cell bias array, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString(bRcCorrectShape).c_str(), ShapeUtils::shapeAsString(bRc).c_str());

  REQUIRE_TRUE(hI->isSameShape(h0CorrectShape), 0,
               "GRU operation: wrong shape of previous cell output array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(h0CorrectShape).c_str(), ShapeUtils::shapeAsString(hI).c_str());
  REQUIRE_TRUE(Wx->isSameShape(wxCorrectShape), 0,
               "GRU operation: wrong shape of input-to-hidden weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(wxCorrectShape).c_str(), ShapeUtils::shapeAsString(Wx).c_str());
  REQUIRE_TRUE(Wh->isSameShape(whCorrectShape), 0,
               "GRU operation: wrong shape of hidden-to-hidden weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(whCorrectShape).c_str(), ShapeUtils::shapeAsString(Wh).c_str());
  REQUIRE_TRUE(b->isSameShape(bCorrectShape), 0,
               "GRU operation: wrong shape of biases array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(bCorrectShape).c_str(), ShapeUtils::shapeAsString(b).c_str());

  helpers::gruTimeLoop(block.launchContext(), x, hI, Wx, Wh, b, bRc, h, linearBeforeReset, gruParameters(block), seqLen);

  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
DECLARE_TYPES(gru) {
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING); getOpDescriptor()->setAllowedInputTypes(ANY)->setAllowedOutputTypes({ALL_FLOATS}); }

//////////////////////////////////////////////////////////////////////////
DECLARE_SHAPE_FN(gru) {
  const bool hasSeqLen = block.numB() > 1 && B_ARG(1);
  const auto floatInputs = inputShape->size() - (hasSeqLen ? 1 : 0);
  REQUIRE_TRUE(floatInputs == 5 || floatInputs == 6, 0, "GRU: invalid input count");
  REQUIRE_TRUE(validGruParameters(block), 0, "GRU: invalid activation/clipping arguments");
  auto xSI = inputShape->at(0);   // input [time, bS, nIn]
  auto hISI = inputShape->at(1);  // initial cell output (at time step = 0) [bS, nOut]
  auto WxSI = inputShape->at(2);  // input-to-hidden  weights, [nIn, 3*nOut]
  auto WhSI = inputShape->at(3);  // hidden-to-hidden weights, [nOut, 3*nOut]
  auto bSI = inputShape->at(4);   // biases, [3*nOut]
  REQUIRE_TRUE(shape::rank(xSI) == 3 && shape::rank(hISI) == 2, 0, "GRU: invalid input rank");
  if (hasSeqLen) {
    auto lensSI = inputShape->at(floatInputs);
    REQUIRE_TRUE(shape::rank(lensSI) == 1 && shape::sizeAt(lensSI, static_cast<LongType>(0)) == shape::sizeAt(xSI, static_cast<LongType>(1)),
                 0, "GRU: sequence_lens shape must be [batch]");
  }

  const int time = shape::sizeAt(xSI, static_cast<LongType>(0));
  const int bS = shape::sizeAt(xSI, static_cast<LongType>(1));
  const int nIn = shape::sizeAt(xSI, static_cast<LongType>(2));
  const int nOut = shape::sizeAt(hISI, static_cast<LongType>(1));
  const std::vector<LongType> h0CorrectShape = {bS, nOut};
  const std::vector<LongType> wxCorrectShape = {nIn, 3 * nOut};
  const std::vector<LongType> whCorrectShape = {nOut, 3 * nOut};
  const std::vector<LongType> bCorrectShape = {3 * nOut};

  REQUIRE_TRUE(ShapeUtils::areShapesEqual(hISI, h0CorrectShape), 0,
               "GRU operation: wrong shape of previous cell output array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(h0CorrectShape).c_str(), ShapeUtils::shapeAsString(hISI).c_str());
  REQUIRE_TRUE(ShapeUtils::areShapesEqual(WxSI, wxCorrectShape), 0,
               "GRU operation: wrong shape of input-to-hidden weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(wxCorrectShape).c_str(), ShapeUtils::shapeAsString(WxSI).c_str());
  REQUIRE_TRUE(ShapeUtils::areShapesEqual(WhSI, whCorrectShape), 0,
               "GRU operation: wrong shape of hidden-to-hidden weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(whCorrectShape).c_str(), ShapeUtils::shapeAsString(WhSI).c_str());
  REQUIRE_TRUE(ShapeUtils::areShapesEqual(bSI, bCorrectShape), 0,
               "GRU operation: wrong shape of biases array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(bCorrectShape).c_str(), ShapeUtils::shapeAsString(bSI).c_str());
  if (floatInputs == 6) {
    auto bRcSI = inputShape->at(5);  // recurrent cell bias, [nOut]
    const std::vector<LongType> bRcCorrectShape = {nOut};
    REQUIRE_TRUE(ShapeUtils::areShapesEqual(bRcSI, bRcCorrectShape), 0,
                 "GRU operation: wrong shape of recurrent cell bias array, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString(bRcCorrectShape).c_str(), ShapeUtils::shapeAsString(bRcSI).c_str());
  }

  auto hShapeInfo =
      ConstantShapeHelper::getInstance().createShapeInfo(ArrayOptions::dataType(hISI), shape::order(hISI), {time, bS, nOut});

  return SHAPELIST(hShapeInfo);
}

//////////////////////////////////////////////////////////////////////////
// Inputs: x, hI, Wx, Wh, b, dLdh (6 inputs, no recurrent cell bias) or x, hI, Wx, Wh, b, bRc, dLdh (7 inputs).
// Outputs: dLdx, dLdhI, dLdWx, dLdWh, dLdb, plus dLdbRc when bRc is given. B_ARG(0) as for gru (default true).
CUSTOM_OP_IMPL(gru_bp, 6, 5, false, 0, 0) {
  const bool hasSeqLen = block.numB() > 1 && B_ARG(1);
  const auto floatInputs = block.width() - 1 - (hasSeqLen ? 1 : 0);
  REQUIRE_TRUE(floatInputs == 5 || floatInputs == 6, 0, "GRU_BP: invalid input count");
  REQUIRE_TRUE(validGruParameters(block), 0, "GRU_BP: invalid activation/clipping arguments");
  const bool hasBRc = floatInputs == 6;

  auto x = INPUT_VARIABLE(0);   // input [time, bS, nIn]
  auto hI = INPUT_VARIABLE(1);  // initial cell output (at time step = 0) [bS, nOut]

  auto Wx = INPUT_VARIABLE(2);  // input-to-hidden  weights, [nIn, 3*nOut]
  auto Wh = INPUT_VARIABLE(3);  // hidden-to-hidden weights, [nOut, 3*nOut]
  auto b = INPUT_VARIABLE(4);   // biases, [3*nOut]
  auto bRc = hasBRc ? INPUT_VARIABLE(5) : nullptr;  // optional recurrent cell bias, [nOut]

  auto seqLen = hasSeqLen ? INPUT_VARIABLE(floatInputs) : nullptr;
  auto dLdh = INPUT_VARIABLE(block.width() - 1);  // gradient is always last
  REQUIRE_TRUE(x->rankOf() == 3 && hI->rankOf() == 2, 0, "GRU_BP: invalid input rank");
  for (int i = 0; i < floatInputs; ++i)
    REQUIRE_TRUE(INPUT_VARIABLE(i)->isR() && INPUT_VARIABLE(i)->dataType() == hI->dataType(), 0,
                 "GRU_BP: all data tensors must share a floating dtype");
  REQUIRE_TRUE(dLdh->dataType() == hI->dataType(), 0, "GRU_BP: gradient dtype must match data dtype");
  REQUIRE_TRUE(validGruLengths(seqLen, x->sizeAt(1), x->sizeAt(0)), 0, "GRU_BP: invalid sequence_lens");

  auto dLdx = OUTPUT_VARIABLE(0);    // gradient vs. ff input, [time, bS, nIn]
  auto dLdhI = OUTPUT_NULLIFIED(1);  // gradient vs. initial cell output, [bS, nOut]
  auto dLdWx = OUTPUT_NULLIFIED(2);  // gradient vs. input-to-hidden  weights, [nIn, 3*nOut]
  auto dLdWh = OUTPUT_NULLIFIED(3);  // gradient vs. hidden-to-hidden weights, [nOut, 3*nOut]
  auto dLdb = OUTPUT_NULLIFIED(4);   // gradient vs. biases [3*nOut]
  auto dLdbRc = hasBRc ? OUTPUT_NULLIFIED(5) : nullptr;  // gradient vs. recurrent cell bias [nOut]

  const bool linearBeforeReset = block.numB() > 0 ? B_ARG(0) : true;

  const LongType time = x->sizeAt(0);
  const LongType bS = x->sizeAt(1);
  const LongType nIn = x->sizeAt(2);
  const LongType nOut = hI->sizeAt(1);

  const std::vector<LongType> h0CorrectShape = {bS, nOut};
  const std::vector<LongType> wxCorrectShape = {nIn, 3 * nOut};
  const std::vector<LongType> whCorrectShape = {nOut, 3 * nOut};
  const std::vector<LongType> bCorrectShape = {3 * nOut};
  const std::vector<LongType> hCorrectShape = {time, bS, nOut};
  const std::vector<LongType> bRcCorrectShape = {nOut};

  if (hasBRc)
    REQUIRE_TRUE(bRc->isSameShape(bRcCorrectShape), 0,
                 "GRU_BP operation: wrong shape of recurrent cell bias array, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString(bRcCorrectShape).c_str(), ShapeUtils::shapeAsString(bRc).c_str());

  REQUIRE_TRUE(hI->isSameShape(h0CorrectShape), 0,
               "GRU_BP operation: wrong shape of previous cell output array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(h0CorrectShape).c_str(), ShapeUtils::shapeAsString(hI).c_str());
  REQUIRE_TRUE(Wx->isSameShape(wxCorrectShape), 0,
               "GRU_BP operation: wrong shape of input-to-hidden weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(wxCorrectShape).c_str(), ShapeUtils::shapeAsString(Wx).c_str());
  REQUIRE_TRUE(Wh->isSameShape(whCorrectShape), 0,
               "GRU_BP operation: wrong shape of hidden-to-hidden weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(whCorrectShape).c_str(), ShapeUtils::shapeAsString(Wh).c_str());
  REQUIRE_TRUE(b->isSameShape(bCorrectShape), 0,
               "GRU_BP operation: wrong shape of biases array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(bCorrectShape).c_str(), ShapeUtils::shapeAsString(b).c_str());
  REQUIRE_TRUE(dLdh->isSameShape(hCorrectShape), 0,
               "GRU_BP operation: wrong shape of gradient vs. ff output, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(hCorrectShape).c_str(), ShapeUtils::shapeAsString(dLdh).c_str());

  helpers::gruTimeLoopBp(block.launchContext(), x, hI, Wx, Wh, b, bRc, dLdh, dLdx, dLdhI, dLdWx, dLdWh, dLdb, dLdbRc,
                         linearBeforeReset, gruParameters(block), seqLen);

  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
DECLARE_TYPES(gru_bp) {
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING | (OP_TRAIT_BACKWARD));
  getOpDescriptor()->setAllowedInputTypes(ANY)->setAllowedOutputTypes({ALL_FLOATS});
}

//////////////////////////////////////////////////////////////////////////
DECLARE_SHAPE_FN(gru_bp) {
  const bool hasSeqLen = block.numB() > 1 && B_ARG(1);
  const auto floatInputs = inputShape->size() - 1 - (hasSeqLen ? 1 : 0);
  REQUIRE_TRUE(floatInputs == 5 || floatInputs == 6, 0, "GRU_BP: invalid input count");
  REQUIRE_TRUE(validGruParameters(block), 0, "GRU_BP: invalid activation/clipping arguments");
  auto xSI = inputShape->at(0);     // input [time, bS, nIn]
  auto hISI = inputShape->at(1);    // initial cell output (at time step = 0) [bS, nOut]
  auto WxSI = inputShape->at(2);    // input-to-hidden  weights, [nIn, 3*nOut]
  auto WhSI = inputShape->at(3);    // hidden-to-hidden weights, [nOut, 3*nOut]
  auto bSI = inputShape->at(4);     // biases, [3*nOut]
  REQUIRE_TRUE(shape::rank(xSI) == 3 && shape::rank(hISI) == 2, 0, "GRU_BP: invalid input rank");
  const bool hasBRc = floatInputs == 6;
  auto bRcSI = hasBRc ? inputShape->at(5) : nullptr;   // optional recurrent cell bias, [nOut]
  auto dLdhSI = inputShape->at(inputShape->size() - 1);
  if (hasSeqLen) {
    auto lensSI = inputShape->at(floatInputs);
    REQUIRE_TRUE(shape::rank(lensSI) == 1 && shape::sizeAt(lensSI, static_cast<LongType>(0)) == shape::sizeAt(xSI, static_cast<LongType>(1)),
                 0, "GRU_BP: sequence_lens shape must be [batch]");
  }

  const int time = shape::sizeAt(xSI, static_cast<LongType>(0));
  const int bS = shape::sizeAt(xSI, static_cast<LongType>(1));
  const int nIn = shape::sizeAt(xSI, static_cast<LongType>(2));
  const int nOut = shape::sizeAt(hISI, static_cast<LongType>(1));

  const std::vector<LongType> h0CorrectShape = {bS, nOut};
  const std::vector<LongType> wxCorrectShape = {nIn, 3 * nOut};
  const std::vector<LongType> whCorrectShape = {nOut, 3 * nOut};
  const std::vector<LongType> bCorrectShape = {3 * nOut};
  const std::vector<LongType> hCorrectShape = {time, bS, nOut};

  REQUIRE_TRUE(ShapeUtils::areShapesEqual(hISI, h0CorrectShape), 0,
               "GRU_BP operation: wrong shape of previous cell output array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(h0CorrectShape).c_str(), ShapeUtils::shapeAsString(hISI).c_str());
  REQUIRE_TRUE(ShapeUtils::areShapesEqual(WxSI, wxCorrectShape), 0,
               "GRU_BP operation: wrong shape of input-to-hidden weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(wxCorrectShape).c_str(), ShapeUtils::shapeAsString(WxSI).c_str());
  REQUIRE_TRUE(ShapeUtils::areShapesEqual(WhSI, whCorrectShape), 0,
               "GRU_BP operation: wrong shape of hidden-to-hidden weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(whCorrectShape).c_str(), ShapeUtils::shapeAsString(WhSI).c_str());
  REQUIRE_TRUE(ShapeUtils::areShapesEqual(bSI, bCorrectShape), 0,
               "GRU_BP operation: wrong shape of biases array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(bCorrectShape).c_str(), ShapeUtils::shapeAsString(bSI).c_str());
  REQUIRE_TRUE(ShapeUtils::areShapesEqual(dLdhSI, hCorrectShape), 0,
               "GRU_BP operation: wrong shape of gradient vs. ff output, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(hCorrectShape).c_str(), ShapeUtils::shapeAsString(dLdhSI).c_str());

  const DataType dLdhDataType = ArrayOptions::dataType(dLdhSI);
  auto dLdxShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(dLdhDataType, xSI);
  auto dLdhIShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(dLdhDataType, hISI);
  auto dLdWxShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(dLdhDataType, WxSI);
  auto dLdWhShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(dLdhDataType, WhSI);
  auto dLdbShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(dLdhDataType, bSI);

  auto shapes = SHAPELIST(dLdxShapeInfo, dLdhIShapeInfo, dLdWxShapeInfo, dLdWhShapeInfo, dLdbShapeInfo);
  if (hasBRc) {
    const std::vector<LongType> bRcCorrectShape = {nOut};
    REQUIRE_TRUE(ShapeUtils::areShapesEqual(bRcSI, bRcCorrectShape), 0,
                 "GRU_BP operation: wrong shape of recurrent cell bias array, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString(bRcCorrectShape).c_str(), ShapeUtils::shapeAsString(bRcSI).c_str());
    shapes->push_back(ConstantShapeHelper::getInstance().createShapeInfo(dLdhDataType, bRcSI));
  }
  return shapes;
}

}  // namespace ops
}  // namespace sd

#endif
