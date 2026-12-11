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
// @author Yurii Shyrma (iuriish@yahoo.com)
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_lstmLayerCell)

#include <graph/kernelspec/RecurrentActivationIds.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/MmulHelper.h>
#include <ops/declarable/headers/recurrent.h>
#include <ops/declarable/helpers/lstmLayer.h>
#include <ops/declarable/helpers/value_input_stage.h>

#include <vector>

namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(lstmLayerCell, 5, 2, false, 1, 3) {
  // equations (no peephole connections)
  // it  = σ(Wxi * xt  +  Wri * ht-1  +  bi)
  // ft  = σ(Wxf * xt  +  Wrf * ht-1  +  bf)
  // c't = tanh(Wxc * xt  +  Wrc * ht-1  +  bc)
  // ct  = ft ◦ ct-1 + it ◦ c't
  // ot  = σ(Wxo * xt  +  Wro * ht-1  +  bo)
  // ht  = ot ◦ tanh(ct)

  // equations (peephole connections are present)
  // it  = σ(Wxi * xt  +  Wri * ht-1  +  Wpi ◦ ct-1  +  bi)
  // ft  = σ(Wxf * xt  +  Wrf * ht-1  +  Wpf ◦ ct-1  +  bf)
  // c't = tanh(Wxc * xt  +  Wrc * ht-1  +  bc)
  // ct  = clip(ft ◦ ct-1 + it ◦ c't)
  // ot  = σ(Wxo * xt  +  Wro * ht-1  +  Wpo ◦ ct  +  bo)
  // ht  = ot ◦ tanh(ct)

  // notations:
  // bS - batch size
  // nIn - input size
  // nOut - output size (hidden size)

  // INPUTS:
  // input x:                          [bS, nIn] or [nIn]
  // input weights Wx:                 [nIn, 4*nOut]
  // recurrent weights Wr:             [nOut, 4*nOut]
  // initial (previous) output hI:     [bS, nOut] or [nOut]
  // initial (previous) cell state cI: [bS, nOut] or [nOut]
  // biases b (optional):              [4*nOut]
  // peephole weights Wp (optional):   [3*nOut]

  // OUTPUTS:
  // current output h:     [bS, nOut] or [nOut]
  // current cell state c: [bS, nOut] or [nOut]

  // !!! dimension 4*nOut implies order it, ft, c't, ot
  // !!! dimension 3*nOut implies order it, ft, ot

  // integer numbers corresponding to activations: 0=tanh, 1=relu, 2=sigmoid, 3=affine, 4=leaky relu, 5= thresholded
  // relu, 6=scaled tanh, 7=hard sigmoid, 8=ELU, 9=softsign, 10=softplus
  const auto gateAct = INT_ARG(0);  // activation for input (i), forget (f) and output (o) gates
  const auto cellAct = INT_ARG(1);  // activation for cell state (c)
  const auto outAct = INT_ARG(2);   // activation for output (h)

  const auto hasBiases = B_ARG(0);  // indicates whether biases array is provided
  const auto hasPH = B_ARG(1);      // indicates whether peephole connections are present

  const auto gateActHasAlpha = kernelspec::recurrentActivationReadsAlpha(gateAct);
  const auto cellActHasAlpha = kernelspec::recurrentActivationReadsAlpha(cellAct);
  const auto outActHasAlpha = kernelspec::recurrentActivationReadsAlpha(outAct);
  const auto gateActHasBeta = kernelspec::recurrentActivationReadsBeta(gateAct);
  const auto cellActHasBeta = kernelspec::recurrentActivationReadsBeta(cellAct);
  const auto outActHasBeta = kernelspec::recurrentActivationReadsBeta(outAct);

  LongType count = 1;
  const auto cellClip = T_ARG(0);  // cell clipping value, if it = 0 then do not apply clipping
  const auto gateAlpha = gateActHasAlpha ? T_ARG(count++) : 0;
  const auto gateBeta = gateActHasBeta ? T_ARG(count++) : 0;
  const auto cellAlpha = cellActHasAlpha ? T_ARG(count++) : 0;
  const auto cellBeta = cellActHasBeta ? T_ARG(count++) : 0;
  const auto outAlpha = outActHasAlpha ? T_ARG(count++) : 0;
  const auto outBeta = outActHasBeta ? T_ARG(count++) : 0;

  count = 3;
  const auto x = INPUT_VARIABLE(0);                              // input
  const auto Wx = INPUT_VARIABLE(1);                             // input weights
  const auto Wr = INPUT_VARIABLE(2);                             // recurrent weights
  const auto b = hasBiases ? INPUT_VARIABLE(count++) : nullptr;  // biases
  const auto hI = INPUT_VARIABLE(count++);                       // initial output
  const auto cI = INPUT_VARIABLE(count++);                       // initial cell state
  const auto Wp = hasPH ? INPUT_VARIABLE(count) : nullptr;       // peephole weights

  REQUIRE_TRUE(cellClip >= 0, 0, "LSTM_LAYER_CELL operation: cell clipping value should be nonnegative (>=0) !");

  auto h = OUTPUT_VARIABLE(0);
  auto c = OUTPUT_VARIABLE(1);

  // evaluate dimensions
  const LongType bS = x->rankOf() == 1 ? 0 : x->sizeAt(0);
  const LongType nIn = x->sizeAt(-1);
  const LongType nOut = Wx->sizeAt(-1) / 4;

  // inputs validations
  // Wx validation
  if (Wx->rankOf() != 2 || Wx->sizeAt(0) != nIn)
    REQUIRE_TRUE(false, 0,
                 "LSTM_LAYER_CELL operation: wrong shape of input weights, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({nIn, 4 * nOut}).c_str(), ShapeUtils::shapeAsString(Wx).c_str());
  // Wr validation
  if (Wr->rankOf() != 2 || Wr->sizeAt(0) != nOut || Wr->sizeAt(1) != 4 * nOut)
    REQUIRE_TRUE(false, 0,
                 "LSTM_LAYER_CELL operation: wrong shape of recurrent weights, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({nOut, 4 * nOut}).c_str(), ShapeUtils::shapeAsString(Wr).c_str());
  // initial output/cell validation
  std::vector<LongType> exphIcIShape =
      x->rankOf() == 1 ? std::vector<LongType>{nOut} : std::vector<LongType>{bS, nOut};
  REQUIRE_TRUE(hI->isSameShape(exphIcIShape), 0,
               "LSTM_LAYER_CELL operation: wrong shape of initial output, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(exphIcIShape).c_str(), ShapeUtils::shapeAsString(hI).c_str());
  REQUIRE_TRUE(cI->isSameShape(exphIcIShape), 0,
               "LSTM_LAYER_CELL operation: wrong shape of initial cell state, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(exphIcIShape).c_str(), ShapeUtils::shapeAsString(cI).c_str());
  // biases validation
  if (b != nullptr && (b->rankOf() != 1 || b->sizeAt(0) != 4 * nOut))
    REQUIRE_TRUE(false, 0, "LSTM_LAYER_CELL operation: wrong shape of biases, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({4 * nOut}).c_str(), ShapeUtils::shapeAsString(b).c_str());
  // peephole weights validation
  if (Wp != nullptr && (Wp->rankOf() != 1 || Wp->sizeAt(0) != 3 * nOut))
    REQUIRE_TRUE(false, 0,
                 "LSTM_LAYER_CELL operation: wrong shape of peephole weights, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({3 * nOut}).c_str(), ShapeUtils::shapeAsString(Wp).c_str());

  std::vector<double> params = {
      static_cast<double>(0) /*ignore*/, static_cast<double>(0) /*ignore*/, static_cast<double>(cellClip),
      static_cast<double>(gateAct),      static_cast<double>(gateAlpha),    static_cast<double>(gateBeta),
      static_cast<double>(cellAct),      static_cast<double>(cellAlpha),    static_cast<double>(cellBeta),
      static_cast<double>(outAct),       static_cast<double>(outAlpha),     static_cast<double>(outBeta)};

  // Every input is a value input and the descriptor admits any type for each, so they need not share one type. The
  // cell runs in one floating type, the one the shape function gives the outputs: the widest floating type among the
  // inputs, FLOAT32 when none is floating (lstmBlock's rule). An input of another type is converted to it and an
  // output of another type is computed in it and then converted; the inputs are left as they were.
  std::vector<DataType> valueTypes;
  for (int i = 0; i < static_cast<int>(block.width()); i++) valueTypes.push_back(INPUT_VARIABLE(i)->dataType());
  helpers::ValueInputStage stage(helpers::valueInputJoinType(valueTypes), block.launchContext());
  NDArray* hResult = stage.output(h);
  NDArray* cResult = stage.output(c);

  helpers::lstmLayerCell(stage.input(x), stage.input(Wx), stage.input(Wr), stage.input(b), stage.input(hI),
                         stage.input(cI), stage.input(Wp), params, hResult, cResult);
  stage.commit();

  return Status::OK;
}

DECLARE_TYPES(lstmLayerCell) {
  // FP8 operands compute in FLOAT32 and round once (ADR-0166): the helper selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
}

DECLARE_SHAPE_FN(lstmLayerCell) {
  const auto hasBiases = B_ARG(0);  // indicates whether biases array is provided

  LongType count = hasBiases ? 4 : 3;
  auto hISI = inputShape->at(count++);  // initial output
  auto cISI = inputShape->at(count);    // initial cell state

  // h and c have hI's and cI's shapes in the type the body computes in: the join of the inputs' floating types, FLOAT32
  // when none is floating (helpers::valueInputJoinType). Taking hI's own type made an integer hI an integer output,
  // which the descriptor's ALL_FLOATS outputs refuse.
  std::vector<DataType> valueTypes;
  for (int i = 0; i < static_cast<int>(inputShape->size()); i++)
    valueTypes.push_back(ArrayOptions::dataType(inputShape->at(i)));
  const DataType outType = helpers::valueInputJoinType(valueTypes);
  auto& shapes = ConstantShapeHelper::getInstance();
  return SHAPELIST(shapes.castToDataType(hISI, outType), shapes.castToDataType(cISI, outType));
}

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(lstmLayerCellBp, 7, 5, false, 1, 3) {
  // equations (no peephole connections)
  // it  = σ(Wxi * xt  +  Wri * ht-1  +  bi)
  // ft  = σ(Wxf * xt  +  Wrf * ht-1  +  bf)
  // c't = tanh(Wxc * xt  +  Wrc * ht-1  +  bc)
  // ct  = ft ◦ ct-1 + it ◦ c't
  // ot  = σ(Wxo * xt  +  Wro * ht-1  +  bo)
  // ht  = ot ◦ tanh(ct)

  // equations (peephole connections are present)
  // it  = σ(Wxi * xt  +  Wri * ht-1  +  Wpi ◦ ct-1  +  bi)
  // ft  = σ(Wxf * xt  +  Wrf * ht-1  +  Wpf ◦ ct-1  +  bf)
  // c't = tanh(Wxc * xt  +  Wrc * ht-1  +  bc)
  // ct  = clip(ft ◦ ct-1 + it ◦ c't)
  // ot  = σ(Wxo * xt  +  Wro * ht-1  +  Wpo ◦ ct  +  bo)
  // ht  = ot ◦ tanh(ct)

  // notations:
  // bS - batch size
  // nIn - input size
  // nOut - output size (hidden size)

  // INPUTS:
  // input x:                          [bS, nIn] or [nIn]
  // input weights Wx:                 [nIn, 4*nOut]
  // recurrent weights Wr:             [nOut, 4*nOut]
  // initial (previous) output hI:     [bS, nOut] or [nOut]
  // initial (previous) cell state cI: [bS, nOut] or [nOut]
  // gradient wrt output dLdh:         [bS, nOut] or [nOut]
  // gradient wrt cell state dLdc:     [bS, nOut] or [nOut]
  // peephole weights Wp (optional):   [3*nOut]
  // biases b (optional):              [4*nOut]

  // OUTPUTS:
  // gradient wrt x dLdx:              [bS, nIn] or [nIn]
  // gradient wrt Wx dLdWx:            [nIn, 4*nOut]
  // gradient wrt Wr dLdWr:            [nOut, 4*nOut]
  // gradient wrt hI dLdhI:            [bS, nOut] or [nOut]
  // gradient wrt cI dLdcI:            [bS, nOut] or [nOut]
  // gradient wrt b dLdb (optional):   [4*nOut]
  // gradient wrt Wp dLdWp (optional): [3*nOut]

  // !!! dimension 4*nOut implies order it, ft, c't, ot
  // !!! dimension 3*nOut implies order it, ft, ot

  // integer numbers corresponding to activations: 0=tanh, 1=relu, 2=sigmoid, 3=affine, 4=leaky relu, 5= thresholded
  // relu, 6=scaled tanh, 7=hard sigmoid, 8=ELU, 9=softsign, 10=softplus
  const auto gateAct = INT_ARG(0);  // activation for input (i), forget (f) and output (o) gates
  const auto cellAct = INT_ARG(1);  // activation for cell state (c)
  const auto outAct = INT_ARG(2);   // activation for output (h)

  const auto hasBiases = B_ARG(0);  // indicates whether biases array is provided
  const auto hasPH = B_ARG(1);      // indicates whether peephole connections are present

  const auto gateActHasAlpha = kernelspec::recurrentActivationReadsAlpha(gateAct);
  const auto cellActHasAlpha = kernelspec::recurrentActivationReadsAlpha(cellAct);
  const auto outActHasAlpha = kernelspec::recurrentActivationReadsAlpha(outAct);
  const auto gateActHasBeta = kernelspec::recurrentActivationReadsBeta(gateAct);
  const auto cellActHasBeta = kernelspec::recurrentActivationReadsBeta(cellAct);
  const auto outActHasBeta = kernelspec::recurrentActivationReadsBeta(outAct);

  LongType count = 1;
  const auto cellClip = T_ARG(0);  // cell clipping value, if it = 0 then do not apply clipping
  const auto gateAlpha = gateActHasAlpha ? T_ARG(count++) : 0;
  const auto gateBeta = gateActHasBeta ? T_ARG(count++) : 0;
  const auto cellAlpha = cellActHasAlpha ? T_ARG(count++) : 0;
  const auto cellBeta = cellActHasBeta ? T_ARG(count++) : 0;
  const auto outAlpha = outActHasAlpha ? T_ARG(count++) : 0;
  const auto outBeta = outActHasBeta ? T_ARG(count++) : 0;

  count = 3;
  const auto x = INPUT_VARIABLE(0);                              // input
  const auto Wx = INPUT_VARIABLE(1);                             // input weights
  const auto Wr = INPUT_VARIABLE(2);                             // recurrent weights
  const auto b = hasBiases ? INPUT_VARIABLE(count++) : nullptr;  // biases
  const auto hI = INPUT_VARIABLE(count++);                       // initial output
  const auto cI = INPUT_VARIABLE(count++);                       // initial cell state
  const auto Wp = hasPH ? INPUT_VARIABLE(count++) : nullptr;     // peephole weights
  const auto dLdh = INPUT_VARIABLE(count);                       // gradient wrt output

  REQUIRE_TRUE(cellClip >= 0, 0, "LSTM_LAYER_CELL_BP operation: cell clipping value should be nonnegative (>=0) !");

  count = 3;
  auto dLdx = OUTPUT_VARIABLE(0);
  auto dLdWx = OUTPUT_VARIABLE(1);
  auto dLdWr = OUTPUT_VARIABLE(2);
  auto dLdb = hasBiases ? OUTPUT_VARIABLE(count++) : nullptr;
  auto dLdhI = OUTPUT_VARIABLE(count++);
  auto dLdcI = OUTPUT_VARIABLE(count++);
  auto dLdWp = hasPH ? OUTPUT_VARIABLE(count) : nullptr;

  // evaluate dimensions
  const LongType bS = x->rankOf() == 1 ? 0 : x->sizeAt(0);
  const LongType nIn = x->sizeAt(-1);
  const LongType nOut = Wx->sizeAt(-1) / 4;

  // inputs validations
  // Wx validation
  if (Wx->rankOf() != 2 || Wx->sizeAt(0) != nIn)
    REQUIRE_TRUE(false, 0,
                 "LSTM_LAYER_CELL_BP operation: wrong shape of input weights, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({nIn, 4 * nOut}).c_str(), ShapeUtils::shapeAsString(Wx).c_str());
  // Wr validation
  if (Wr->rankOf() != 2 || Wr->sizeAt(0) != nOut || Wr->sizeAt(1) != 4 * nOut)
    REQUIRE_TRUE(false, 0,
                 "LSTM_LAYER_CELL_BP operation: wrong shape of recurrent weights, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({nOut, 4 * nOut}).c_str(), ShapeUtils::shapeAsString(Wr).c_str());
  // initial output/cell validation
  std::vector<LongType> exphIcIShape =
      x->rankOf() == 1 ? std::vector<LongType>{nOut} : std::vector<LongType>{bS, nOut};
  REQUIRE_TRUE(hI->isSameShape(exphIcIShape), 0,
               "LSTM_LAYER_CELL_BP operation: wrong shape of initial output, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(exphIcIShape).c_str(), ShapeUtils::shapeAsString(hI).c_str());
  REQUIRE_TRUE(cI->isSameShape(exphIcIShape), 0,
               "LSTM_LAYER_CELL_BP operation: wrong shape of initial cell state, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(exphIcIShape).c_str(), ShapeUtils::shapeAsString(cI).c_str());
  REQUIRE_TRUE(dLdh->isSameShape(exphIcIShape), 0,
               "LSTM_LAYER_CELL_BP operation: wrong shape of dLdh gradient, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(exphIcIShape).c_str(), ShapeUtils::shapeAsString(dLdh).c_str());
  // biases validation
  if (b != nullptr && (b->rankOf() != 1 || b->sizeAt(0) != 4 * nOut))
    REQUIRE_TRUE(false, 0, "LSTM_LAYER_CELL_BP operation: wrong shape of biases, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({4 * nOut}).c_str(), ShapeUtils::shapeAsString(b).c_str());
  if (dLdb != nullptr && (dLdb->rankOf() != 1 || dLdb->sizeAt(0) != 4 * nOut))
    REQUIRE_TRUE(false, 0,
                 "LSTM_LAYER_CELL_BP operation: wrong shape of dLdb gradient, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({4 * nOut}).c_str(), ShapeUtils::shapeAsString(dLdb).c_str());
  // peephole weights validation
  if (Wp != nullptr && (Wp->rankOf() != 1 || Wp->sizeAt(0) != 3 * nOut))
    REQUIRE_TRUE(false, 0,
                 "LSTM_LAYER_CELL_BP operation: wrong shape of peephole weights, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({3 * nOut}).c_str(), ShapeUtils::shapeAsString(Wp).c_str());
  if (dLdWp != nullptr && (dLdWp->rankOf() != 1 || dLdWp->sizeAt(0) != 3 * nOut))
    REQUIRE_TRUE(false, 0,
                 "LSTM_LAYER_CELL_BP operation: wrong shape of dLdWp gradient, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString({3 * nOut}).c_str(), ShapeUtils::shapeAsString(dLdWp).c_str());

  std::vector<double> params = {
      static_cast<double>(0) /*ignore*/, static_cast<double>(0) /*ignore*/, static_cast<double>(cellClip),
      static_cast<double>(gateAct),      static_cast<double>(gateAlpha),    static_cast<double>(gateBeta),
      static_cast<double>(cellAct),      static_cast<double>(cellAlpha),    static_cast<double>(cellBeta),
      static_cast<double>(outAct),       static_cast<double>(outAlpha),     static_cast<double>(outBeta)};

  std::vector<LongType> zShape =
      x->rankOf() == 1 ? std::vector<LongType>({4 * nOut}) : std::vector<LongType>({bS, 4 * nOut});

  // z, a, h and c are written and read by the kernels the two helpers enqueue, which the op's stream is still running when
  // this body returns: all four are made on the heap and retired through MmulHelper::deleteTemporary (the destructor of
  // a stack z would free its storage under those kernels, and a, h and c were never released at all).
  // As in the forward op: every input (dLdh too) is a value input, the cell and its gradient run in the join of their
  // floating types (FLOAT32 when none is floating), and each gradient output of another type is computed in it and
  // then converted. The inputs are left as they were.
  std::vector<DataType> valueTypes;
  for (int i = 0; i < static_cast<int>(block.width()); i++) valueTypes.push_back(INPUT_VARIABLE(i)->dataType());
  helpers::ValueInputStage stage(helpers::valueInputJoinType(valueTypes), block.launchContext());
  NDArray* xC = stage.input(x);
  NDArray* WxC = stage.input(Wx);
  NDArray* WrC = stage.input(Wr);
  NDArray* bC = stage.input(b);
  NDArray* hIC = stage.input(hI);
  NDArray* cIC = stage.input(cI);
  NDArray* WpC = stage.input(Wp);
  NDArray* dLdhC = stage.input(dLdh);
  NDArray* dLdxResult = stage.output(dLdx);
  NDArray* dLdWxResult = stage.output(dLdWx);
  NDArray* dLdWrResult = stage.output(dLdWr);
  NDArray* dLdbResult = stage.output(dLdb);
  NDArray* dLdhIResult = stage.output(dLdhI);
  NDArray* dLdcIResult = stage.output(dLdcI);
  NDArray* dLdWpResult = stage.output(dLdWp);

  // helpers::lstmLayerCellBp ACCUMULATES into dLdhI, dLdcI, dLdWx, dLdWr, dLdb and dLdWp (lstmLayer_bp's time loop
  // carries them from step to step); dLdx alone is a plain product. A single cell starts every one of them at zero.
  dLdWxResult->nullify();
  dLdWrResult->nullify();
  if (dLdbResult != nullptr) dLdbResult->nullify();
  dLdhIResult->nullify();
  dLdcIResult->nullify();
  if (dLdWpResult != nullptr) dLdWpResult->nullify();

  NDArray *z = new NDArray(xC->ordering(), zShape, stage.computeType(), block.launchContext());
  NDArray *a = z->ulike();
  NDArray *h = cIC->ulike();
  NDArray *c = cIC->ulike();

  helpers::lstmLayerCell(xC, WxC, WrC, bC, hIC, cIC, WpC, params, z, a, h, c);

  helpers::lstmLayerCellBp(xC, WxC, WrC, bC, hIC, cIC, WpC, dLdhC, nullptr, nullptr, z, a, c, params, dLdxResult,
                           dLdWxResult, dLdWrResult, dLdhIResult, dLdcIResult, dLdbResult, dLdWpResult);

  MmulHelper::deleteTemporary(c);
  MmulHelper::deleteTemporary(h);
  MmulHelper::deleteTemporary(a);
  MmulHelper::deleteTemporary(z);
  stage.commit();

  return Status::OK;
}

DECLARE_TYPES(lstmLayerCellBp) {
  // FP8 operands compute in FLOAT32 and round once (ADR-0166): the helper selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
}

DECLARE_SHAPE_FN(lstmLayerCellBp) {
  const auto hasBiases = B_ARG(0);  // indicates whether biases array is provided
  const auto hasPH = B_ARG(1);      // indicates whether peephole connections are present

  LongType count = 3;
  auto xSI = inputShape->at(0);                                            // input
  auto WxSI = inputShape->at(1);                                           // input weights
  auto WrSI = inputShape->at(2);                                           // recurrent weights
  LongType* const bSI = hasBiases ? inputShape->at(count++) : nullptr;     // biases
  auto hISI = inputShape->at(count++);                                     // initial output
  auto cISI = inputShape->at(count++);                                     // initial cell state
  LongType* const WpSI = hasPH ? inputShape->at(count) : nullptr;          // peephole weights

  // Each gradient has its operand's shape in the type the body computes in (the forward op's rule, dLdh included):
  // copying each operand's own type made an integer operand an integer gradient, which ALL_FLOATS outputs refuse.
  std::vector<DataType> valueTypes;
  for (int i = 0; i < static_cast<int>(inputShape->size()); i++)
    valueTypes.push_back(ArrayOptions::dataType(inputShape->at(i)));
  const DataType outType = helpers::valueInputJoinType(valueTypes);
  auto& shapeHelper = ConstantShapeHelper::getInstance();

  auto shapes = SHAPELIST(shapeHelper.castToDataType(xSI, outType), shapeHelper.castToDataType(WxSI, outType),
                          shapeHelper.castToDataType(WrSI, outType));

  if (bSI != nullptr) shapes->push_back(shapeHelper.castToDataType(bSI, outType));

  shapes->push_back(shapeHelper.castToDataType(hISI, outType));
  shapes->push_back(shapeHelper.castToDataType(cISI, outType));

  if (WpSI != nullptr) shapes->push_back(shapeHelper.castToDataType(WpSI, outType));

  return shapes;
}

}  // namespace ops
}  // namespace sd

#endif
