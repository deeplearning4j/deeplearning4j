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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 15.02.2018, Alex Black
//

#include <system/op_boilerplate.h>


#if NOT_EXCLUDED(OP_gru)

// implementation of gated Recurrent Unit cell
// (cf. https://arxiv.org/abs/1406.1078).
// Kyunghyun Cho, Bart van Merrienboer, Caglar Gulcehre, Dzmitry Bahdanau, Fethi Bougares, Holger Schwenk, Yoshua Bengio
// "Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation"

#include <helpers/MmulHelper.h>
#include <ops/declarable/CustomOperations.h>
#include <ops/declarable/helpers/gru.h>
#include <ops/declarable/helpers/lstmLayer.h>
#include <ops/declarable/helpers/transforms.h>

namespace sd {
namespace ops {
namespace helpers {

//////////////////////////////////////////////////////////////////////////
void gruCell(sd::LaunchContext* context, NDArray* x, NDArray* hI, NDArray* W, NDArray* Wc,
             NDArray* b, NDArray* bc, NDArray* r, NDArray* u, NDArray* c, NDArray* h) {
  // Inputs:
  // x        input [bS, nIn], nIn - input size
  // hI       previous cell output [bS, nOut],  that is at previous time step t-1, nOut - number of units
  // W        RU weights - [nIn+nOut, 2*nOut] - reset and update gates
  // Wc       C weights - [nIn+nOut, nOut] - cell gate
  // b        r and u biases, [2*nOut] - reset and update gates
  // bc       c biases, [nOut] - cell gate

  // Outputs:
  // r        Reset gate output [bS, nOut]
  // u        Update gate output [bS, nOut]
  // c        Cell gate output [bS, nOut]
  // h        current cell output [bS, nOut]

  /***************************************************************************************/
  /************************ THIS IS NOT OPTIMIZED CODE ***********************************/
  /** however it is more math-friendly and convenient for backprop formulas derivation) **/

  const int bS = x->sizeAt(0);
  const int nIn = x->sizeAt(1);
  const int nOut = hI->sizeAt(1);

  NDArray *Wrx = (*W)({0, nIn, 0, nOut});                  // [nIn, nOut]
  NDArray *Wux = (*W)({0, nIn, nOut, 2 * nOut});           // [nIn, nOut]
  NDArray *Wrh = (*W)({nIn, nIn + nOut, 0, nOut});         // [nOut, nOut]
  NDArray *Wuh = (*W)({nIn, nIn + nOut, nOut, 2 * nOut});  // [nOut, nOut]

  NDArray *Wcx = (*Wc)({0, nIn, 0, 0});           // reset cell weights    [nIn, nOut]
  NDArray *Wch = (*Wc)({nIn, nIn + nOut, 0, 0});  // updates cell weights  [nOut, nOut]

  NDArray *br = (*b)({0, nOut});         // [nOut]
  NDArray *bu = (*b)({nOut, 2 * nOut});  // [nOut]

  // × means matrix multiplication
  // * means element-wise product or so called Hadamard product

  // r = sigmoid(x × Wrx + hI × Wrh + br)
  auto xWrx = mmul(*x, *Wrx);
  auto hIWrh = mmul(*hI, *Wrh);
  auto* sum1 = *xWrx + *hIWrh;
  auto* rAssign = (*sum1) + (*br);
  delete sum1;
  delete hIWrh;
  r->assign(rAssign);  // [bS, nIn] × [nIn, nOut] + [bS, nOut] × [nOut, nOut] + [nOut] = [bS, nOut]
  delete rAssign;
  r->applyTransform(transform::Sigmoid, r);

  // u = sigmoid(x × Wux + hI × Wuh + bu)
  auto xWux = mmul(*x, *Wux);
  auto hIWuh = mmul(*hI, *Wuh);
  auto* sum2 = *xWux + *hIWuh;
  auto* uAssign = (*sum2) + (*bu);
  delete sum2;
  delete xWux;
  u->assign(uAssign);  // [bS, nIn] × [nIn, nOut] + [bS, nOut] × [nOut, nOut] + [nOut] = [bS, nOut]
  delete uAssign;
  u->applyTransform(transform::Sigmoid, u);

  // c = tanh(x × Wcx + (r * hI) × Wch + bc)
  auto* rTimesHi = (*r) * (*hI);
  auto xWcx = mmul(*x, *Wcx);
  auto rTimesHiWch = mmul(*rTimesHi, *Wch);
  delete rTimesHi;
  auto* sum3 = *xWcx + *rTimesHiWch;
  auto* cAssign = (*sum3) + (*bc);
  delete sum3;
  delete xWcx;
  delete rTimesHiWch;
  c->assign(cAssign);  // [bS, nIn] × [nIn, nOut] + [bS, nOut] × [nOut, nOut] + [nOut] = [bS, nOut]
  delete cAssign;
  c->applyTransform(transform::Tanh, c);

  // h = (1 - u) * c + u * hI
  auto* uTimesHi = (*u) * (*hI);
  auto* oneMinusU = 1.f - (*u);
  auto* oneMinusUTimesC = (*oneMinusU) * (*c);
  delete oneMinusU;
  auto* hAssign = (*uTimesHi) + (*oneMinusUTimesC);
  delete uTimesHi;
  delete oneMinusUTimesC;
  h->assign(hAssign);
  delete hAssign;

  delete Wrx;
  delete Wux;
  delete Wrh;
  delete Wuh;
  delete Wcx;
  delete Wch;
  delete br;
  delete bu;
}

//////////////////////////////////////////////////////////////////////////
// params = {clip (-1 means absent), fId, fAlpha, fBeta, gId, gAlpha, gBeta}.
// Empty params retains the historical operations/order, including its fast derivative formulas.
static void gruActivate(NDArray* value, int slot, const std::vector<float>& params, NDArray* raw) {
  if (raw != nullptr) raw->assign(value);
  if (params[0] >= 0) value->applyScalar(scalar::LstmClip, params[0], value);
  lstmLayerActivation(value, static_cast<int>(params[slot]), params[slot + 1], params[slot + 2], value);
}

static void gruActivationGradient(NDArray* raw, int slot, const std::vector<float>& params, NDArray* derivative) {
  NDArray* clipped = raw->dup();
  if (params[0] >= 0) clipped->applyScalar(scalar::LstmClip, params[0], clipped);
  lstmLayerActivationDeriv(clipped, static_cast<int>(params[slot]), params[slot + 1], params[slot + 2], derivative);
  delete clipped;
  if (params[0] == 0) {
    derivative->nullify();
  } else if (params[0] > 0) {
    // All tensor math stays in framework CPU/CUDA transforms; no primary-buffer fallback.
    NDArray* inside = raw->ulike();
    raw->applyTransform(transform::Abs, inside);
    inside->applyScalar(scalar::Step, params[0], inside);  // 1 outside [-clip, clip]
    inside->applyScalar(scalar::ReverseSubtract, 1.f, inside);
    *derivative *= *inside;
    delete inside;
  }
}

void gruCell(NDArray* x, NDArray* hI, NDArray* Wx, NDArray* Wh, NDArray* b, NDArray* bRc,
             NDArray* gates, NDArray* h, bool linearBeforeReset, const std::vector<float>& params,
             NDArray* preActivations) {
  // Inputs:
  // x        input [bS, nIn]
  // hI       previous cell output [bS, nOut],  that is at previous time step t-1
  // Wx       weights for x - [nIn, 3*nOut]
  // Wh       weights for h - [nOut, 3*nOut]
  // b        biases [3*nOut]
  // bRc      optional recurrent cell bias [nOut] (nullptr means 0)

  // 3*nOut means following sequence: reset, update, cell

  // Outputs:
  // gates    [bS, 3*nOut] = reset gate [bS, nOut] + update gate [bS, nOut] + cell gate [bS, nOut] (activations)
  // h        current cell output [bS, nOut]

  // formulas:
  // zr = x × Wxr + hI × Whr + br
  // zu = x × Wxu + hI × Whu + bu
  // r = sigmoid(zr)
  // u = sigmoid(zu)
  // linearBeforeReset = true  (ONNX linear_before_reset=1, Keras reset_after=True, cuDNN CUDNN_GRU):
  //   zc = x × Wxc + bc + r * (hI × Whc + bRc)
  // linearBeforeReset = false (ONNX linear_before_reset=0, Cho et al. 2014):
  //   zc = x × Wxc + bc + (r * hI) × Whc + bRc
  // c = tanh(zc)
  // h = (1-u)*c + u*hI

  const LongType nOut = hI->sizeAt(1);

  NDArray *gatesULike = gates->ulike();
  NDArray temp = *gatesULike;
  MmulHelper::mmul(x, Wx, &temp);  // [bS, nIn] × [nIn, 3*nOut] = [bS, 3*nOut]
  temp.applyTrueBroadcast(sd::BroadcastOpsTuple::Add(), b, &temp, false);

  NDArray *ru = (*gates)({0, 0, 0, 2 * nOut});  // [bS, 2*nOut]

  NDArray *r = (*gates)({0, 0, 0, nOut});             // [bS, nOut]
  NDArray *u = (*gates)({0, 0, nOut, 2 * nOut});      // [bS, nOut]
  NDArray *c = (*gates)({0, 0, 2 * nOut, 3 * nOut});  // [bS, nOut]

  NDArray *tempView1 = temp({0, 0, 0, 2 * nOut});
  NDArray *tempView2 = temp({0, 0, 2 * nOut, 3 * nOut});

  NDArray *WhRu = (*Wh)({0, 0, 0, 2 * nOut});          // [nOut, 2*nOut]
  NDArray *WhC = (*Wh)({0, 0, 2 * nOut, 3 * nOut});    // [nOut, nOut]

  // reset and update gates
  NDArray *hIWhRu = mmul(*hI, *WhRu);  // [bS, nOut] × [nOut, 2*nOut] = [bS, 2*nOut]
  ru->assign(hIWhRu);
  delete hIWhRu;
  *ru += *tempView1;
  if (params.empty()) {
    ru->applyTransform(transform::Sigmoid, ru);
  } else {
    NDArray* rawRu = preActivations == nullptr ? nullptr : (*preActivations)({0, 0, 0, 2 * nOut});
    gruActivate(ru, 1, params, rawRu);
    delete rawRu;
  }

  // cell gate
  if (linearBeforeReset) {
    // zc = x × Wxc + bc + r * (hI × Whc + bRc)
    NDArray *hIWhC = mmul(*hI, *WhC);  // [bS, nOut]
    if (bRc != nullptr) {
      auto *withBias = (*hIWhC) + (*bRc);
      hIWhC->assign(withBias);
      delete withBias;
    }
    auto *cTimesR = (*hIWhC) * (*r);
    delete hIWhC;
    auto *cAssign = (*cTimesR) + (*tempView2);
    delete cTimesR;
    c->assign(cAssign);
    delete cAssign;
  } else {
    // zc = x × Wxc + bc + (r * hI) × Whc + bRc
    auto *rTimesHI = (*r) * (*hI);
    NDArray *rhIWhC = mmul(*rTimesHI, *WhC);  // [bS, nOut]
    delete rTimesHI;
    auto *cAssign = (*rhIWhC) + (*tempView2);
    delete rhIWhC;
    if (bRc != nullptr) {
      auto *withBias = (*cAssign) + (*bRc);
      c->assign(withBias);
      delete withBias;
    } else {
      c->assign(cAssign);
    }
    delete cAssign;
  }
  if (params.empty()) {
    c->applyTransform(transform::Tanh, c);
  } else {
    NDArray* rawC = preActivations == nullptr ? nullptr : (*preActivations)({0, 0, 2 * nOut, 3 * nOut});
    gruActivate(c, 4, params, rawC);
    delete rawC;
  }

  // h = (1-u)*c + u*hI
  auto* uTimesHi = (*u) * (*hI);
  auto* oneMinusU = 1.f - (*u);
  auto* oneMinusUTimesC = (*oneMinusU) * (*c);
  delete oneMinusU;
  auto* hAssign = (*uTimesHi) + (*oneMinusUTimesC);
  delete uTimesHi;
  delete oneMinusUTimesC;
  h->assign(hAssign);
  delete hAssign;

  delete gatesULike;
  delete ru;
  delete r;
  delete u;
  delete c;
  delete tempView1;
  delete tempView2;
  delete WhRu;
  delete WhC;
}

//////////////////////////////////////////////////////////////////////////
void gruTimeLoop(sd::LaunchContext* context, NDArray* x, NDArray* hI, NDArray* Wx, NDArray* Wh,
                 NDArray* b, NDArray* bRc, NDArray* h, bool linearBeforeReset,
                 const std::vector<float>& params, NDArray* seqLen) {
  if (seqLen != nullptr) {
    // Lengths are control metadata, just as in lstmLayerTimeLoop. Execute only valid prefixes:
    // even NaN padding must never enter a matrix product or a recurrent state.
    h->nullify();
    for (LongType batch = 0; batch < x->sizeAt(1); ++batch) {
      const LongType length = seqLen->e<LongType>(batch);
      if (length == 0) continue;
      NDArray* xb = (*x)({0, length, batch, batch + 1, 0, 0}, true);
      NDArray* hb = (*h)({0, length, batch, batch + 1, 0, 0}, true);
      NDArray* h0b = (*hI)({batch, batch + 1, 0, 0}, true);
      gruTimeLoop(context, xb, h0b, Wx, Wh, b, bRc, hb, linearBeforeReset, params);
      delete xb;
      delete hb;
      delete h0b;
    }
    return;
  }
  // sL means time steps

  // x   input [sL, bS, nIn]
  // hI  initial cell output (at time step = 0) [bS, nOut]
  // Wx  input-to-hidden  weights, [nIn, 3*nOut]
  // Wh  hidden-to-hidden weights, [nOut, 3*nOut]
  // b   biases, [3*nOut]
  // bRc optional recurrent cell bias, [nOut] (nullptr means 0)

  // h  cell outputs at each time step [sL, bS, nOut]

  const int sL = x->sizeAt(0);
  const int bS = x->sizeAt(1);
  const int nOut = hI->sizeAt(1);

  std::vector<LongType> shape = {bS, 3 * nOut};
  NDArray gates(h->ordering(), shape, h->dataType(), context);

  auto xSet = x->allTensorsAlongDimension({1, 2});  // sub-arrays with shape [bS, nIn]
  auto hSet = h->allTensorsAlongDimension({1, 2});  // sub-arrays with shape [bS, nOut]

  // time loop
  for (int t = 0; t < sL; ++t) {
    gruCell(xSet.at(t), t == 0 ? hI : hSet.at(t - 1), Wx, Wh, b, bRc, &gates, hSet.at(t), linearBeforeReset, params);
  }
}

//////////////////////////////////////////////////////////////////////////
void gruCellBp(sd::LaunchContext* context, NDArray* x, NDArray* hLast, NDArray* W, NDArray* Wc,
               NDArray* b, NDArray* bc, NDArray* dLdr, NDArray* dLdu, NDArray* dLdc,
               NDArray* dLdh, NDArray* dLdx, NDArray* dLdhLast, NDArray* dLdW, NDArray* dLdWc, NDArray* dLdb,
               NDArray* dLdbc) {
  // Inputs:
  // x              input [bS, iS]
  // hLast          previous cell output [bS, nU],  that is at previous time step t-1
  // W              weights - [iS+nU, 2*nU] - reset and update gates
  // Wc             C weights - [iS+nU, nU] - cell gate
  // b              r and u biases, [2*nU] - reset and update gates
  // bc             c biases, [nU] - cell gate
  // dLdr           gradient wrt reset gate, [bS, nU]
  // dLdu           gradient wrt update gate, [bS, nU]
  // dLdc           gradient wrt cell state, [bS, nU]
  // dLdh           gradient wrt current cell output, [bS, nU]

  // Outputs:
  // dLdx           gradient wrt x,  [bS, iS],
  // dLdhLast       gradient wrt hLast, [bS, nU]
  // dLdW           gradient wrt W,  [iS+nU, 2*nU]
  // dLdWc          gradient wrt Wc, [iS+nU, nU]
  // dLdb           gradient wrt bru [2*nU]
  // dLdbc          gradient wrt bc  [nU]

  // * means element-wise product or so called Hadamard product
  // × means matrix multiplication

  /************************************************************************************************/
  /******************************* THIS IS NOT OPTIMIZED CODE *************************************/
  /*** aim is to have math-readable code in order to keep track of backprop formulas derivation ***/

  const int bS = x->sizeAt(0);
  const int iS = x->sizeAt(1);
  const int nU = hLast->sizeAt(1);

  NDArray *xT = x->transpose();          // [iS, bS]
  NDArray *hLastT = hLast->transpose();  // [nU, bS]

  NDArray *Wrx = (*W)({0, iS, 0, nU});             // [iS, nU]
  NDArray *Wux = (*W)({0, iS, nU, 2 * nU});        // [iS, nU]
  NDArray *Wrh = (*W)({iS, iS + nU, 0, nU});       // [nU, nU]
  NDArray *Wuh = (*W)({iS, iS + nU, nU, 2 * nU});  // [nU, nU]

  NDArray *Wcx = (*Wc)({0, iS, 0, 0});        // reset cell weights    [iS, nU]
  NDArray *Wch = (*Wc)({iS, iS + nU, 0, 0});  // updates cell weights  [nU, nU]

  NDArray *br = (*b)({0, nU});       // [nU]
  NDArray *bu = (*b)({nU, 2 * nU});  // [nU]

  NDArray *WrxT = Wrx->transpose();  // [nU, iS]
  NDArray *WuxT = Wux->transpose();  // [nU, iS]
  NDArray *WrhT = Wrh->transpose();  // [nU, nU]
  NDArray *WuhT = Wuh->transpose();  // [nU, nU]

  NDArray *WcxT = Wcx->transpose();  // [nU, iS]
  NDArray *WchT = Wch->transpose();  // [nU, nU]

  NDArray *dLdWrx = (*dLdW)({0, iS, 0, nU});             // [iS, nU]
  NDArray *dLdWux = (*dLdW)({0, iS, nU, 2 * nU});        // [iS, nU]
  NDArray *dLdWrh = (*dLdW)({iS, iS + nU, 0, nU});       // [nU, nU]
  NDArray *dLdWuh = (*dLdW)({iS, iS + nU, nU, 2 * nU});  // [nU, nU]

  NDArray *dLdWcx = (*dLdWc)({0, iS, 0, 0});        // [iS, nU]
  NDArray *dLdWch = (*dLdWc)({iS, iS + nU, 0, 0});  // [nU, nU]

  NDArray *dLdbr = (*dLdb)({0, nU});       // [nU]
  NDArray *dLdbu = (*dLdb)({nU, 2 * nU});  // [nU]

  // ***** feed forward step ***** //

  // r, u, c, dcdZc and dhdu keep the arrays the operators return. Copy-constructing them into
  // NDArray values would make views of those temporaries, which dangle once the temporaries go.

  // r = sigmoid(x × Wrx + hLast × Wrh + br)
  auto xWrx = mmul(*x, *Wrx);
  auto hLastWrh = mmul(*hLast, *Wrh);
  auto* sum1 = *xWrx + *hLastWrh;
  delete xWrx;
  delete hLastWrh;
  NDArray* r = (*sum1) + (*br);  // [bS, iS] × [iS, nU] + [bS, nU] × [nU, nU] + [nU] = [bS, nU]
  delete sum1;
  r->applyTransform(transform::Sigmoid, r);

  // u = sigmoid(x × Wux + hLast × Wuh + bu)
  auto xWux = mmul(*x, *Wux);
  auto hLastWuh = mmul(*hLast, *Wuh);
  auto* sum2 = *xWux + *hLastWuh;
  delete xWux;
  delete hLastWuh;
  NDArray* u = (*sum2) + (*bu);  // [bS, iS] × [iS, nU] + [bS, nU] × [nU, nU] + [nU] = [bS, nU]
  delete sum2;
  u->applyTransform(transform::Sigmoid, u);

  // c = tanh(x × Wcx + (r * hLast) × Wch + bc)
  auto* rTimesHLast2 = (*r) * (*hLast);
  auto xWcx = mmul(*x, *Wcx);
  auto rTimesHLast2Wch = mmul(*rTimesHLast2, *Wch);
  delete rTimesHLast2;
  auto* sum3 = *xWcx + *rTimesHLast2Wch;
  delete xWcx;
  delete rTimesHLast2Wch;
  NDArray* c = (*sum3) + (*bc);  // [bS, iS] × [iS, nU] + [bS, nU] × [nU, nU] + [nU] = [bS, nU]
  delete sum3;
  c->applyTransform(transform::Tanh, c);

  // h = (1 - u) * c + u * hPrev

  // ***** back prop step ***** //

  auto* oneMinusU = 1.f - (*u);
  auto* dudZu = (*u) * (*oneMinusU);
  delete oneMinusU;
  auto* oneMinusR = 1.f - (*r);
  auto* drdZr = (*r) * (*oneMinusR);
  delete oneMinusR;
  auto* cSquared = (*c) * (*c);
  NDArray* dcdZc = 1.f - (*cSquared);
  delete cSquared;
  auto* dLdZc = (*dLdc) * (*dcdZc);
  delete dcdZc;
  auto* dLdZu = (*dLdu) * (*dudZu);
  delete dudZu;
  auto* dLdZr = (*dLdr) * (*drdZr);
  delete drdZr;

  NDArray *dhdc = 1.f - (*u);         // [bS, nU]
  NDArray *dhdu = (*hLast) - (*c);    // [bS, nU]

  // dLdx = dLdZu × WuxT + dLdZc × WcxT + dLdZr × WrxT
  auto dLdZuWuxT = mmul(*dLdZu, *WuxT);
  auto dLdZcWcxT = mmul(*dLdZc, *WcxT);
  auto dLdZrWrxT = mmul(*dLdZr, *WrxT);
  auto* temp1 = *dLdZuWuxT + *dLdZcWcxT;
  auto* dLdxTemp = (*temp1) + *dLdZrWrxT;
  delete temp1;

  delete dLdZuWuxT;
  delete dLdZcWcxT;
  delete dLdZrWrxT;
  dLdx->assign(dLdxTemp);  // [bS, iS]
  delete dLdxTemp;

  // dldZTimeR = dLdZc * r
  auto* dldZTimeR = (*dLdZc) * (*r);

  // dLdhLast = dLdh * u + dLdZu × WuhT + dldZTimeR × WchT + dLdZr × WrhT
  auto* dLdhTimesU = (*dLdh) * (*u);
  auto dLdZuWuhT = mmul(*dLdZu, *WuhT);
  auto dldZTimeRWchT = mmul(*dldZTimeR, *WchT);
  auto dLdZrWrhT = mmul(*dLdZr, *WrhT);
  auto* temp2 = (*dLdhTimesU) + *dLdZuWuhT;
  delete dLdhTimesU;
  delete dLdZuWuhT;
  auto* temp3 = (*temp2) + *dldZTimeRWchT;
  delete temp2;
  delete dldZTimeRWchT;
  auto* dLdhLastTemp = (*temp3) + *dLdZrWrhT;
  delete temp3;
  delete dLdZrWrhT;
  dLdhLast->assign(dLdhLastTemp);  // [bS, nU]
  delete dLdhLastTemp;

  // dLdWrx = xT × dLdZr
  auto dLdWrxTemp = mmul(*xT, *dLdZr);
  dLdWrx->assign(dLdWrxTemp);  // [iS, bS] × [bS, nU] = [iS, nU]
  delete dLdWrxTemp;
  // dLdWrh = hLastT × dLdZr
  auto dLdWrhTemp = mmul(*hLastT, *dLdZr);
  dLdWrh->assign(dLdWrhTemp);  // [nU, bS] × [bS, nU] = [nU, nU]
  delete dLdWrhTemp;
  // dLdWux = xT × dLdZu
  auto dLdWuxTemp = mmul(*xT, *dLdZu);
  dLdWux->assign(dLdWuxTemp);  // [iS, bS] × [bS, nU] = [iS, nU]
  delete dLdWuxTemp;
  // dLdWuh = hLastT × dLdZu
  auto dLdWuhTemp = mmul(*hLastT, *dLdZu);
  dLdWuh->assign(dLdWuhTemp);  // [nU, bS] × [bS, nU] = [nU, nU]
  delete dLdWuhTemp;
  // dLdWcx = xT × dLdZc
  auto dLdWcxTemp = mmul(*xT, *dLdZc);
  dLdWcx->assign(dLdWcxTemp);  // [iS, bS] × [bS, nU] = [iS, nU]
  delete dLdWcxTemp;
  // dLdWch = (r * hLast)T × dLdZc
  auto* rTimesHLast = (*r) * (*hLast);
  NDArray* rTimesHLastT = rTimesHLast->transpose();
  delete rTimesHLast;
  auto dLdWchTemp = mmul(*rTimesHLastT, *dLdZc);
  dLdWch->assign(dLdWchTemp);  // [nU, bS] × [bS, nU] = [nU, nU]
  delete dLdWchTemp;
  // Calculate reduction for bias gradients
  std::vector<sd::LongType> zeroVec = {0};
  auto* dLdbrTemp = dLdZr->reduceAlongDimension(reduce::Sum, &zeroVec);
  dLdbr->assign(dLdbrTemp);  // [nU]
  delete dLdbrTemp;

  auto* dLdbuTemp = dLdZu->reduceAlongDimension(reduce::Sum, &zeroVec);
  dLdbu->assign(dLdbuTemp);  // [nU]
  delete dLdbuTemp;

  auto* dLdbcTemp = dLdZc->reduceAlongDimension(reduce::Sum, &zeroVec);
  dLdbc->assign(dLdbcTemp);  // [nU]
  delete dLdbcTemp;

  delete r;
  delete u;
  delete c;
  delete dhdc;
  delete dhdu;
  delete dLdZc;
  delete dLdZu;
  delete dLdZr;
  delete dldZTimeR;
  delete Wrx;
  delete Wux;
  delete Wrh;
  delete Wuh;
  delete Wcx;
  delete Wch;
  delete br;
  delete bu;
  delete WrxT;
  delete WuxT;
  delete WrhT;
  delete WuhT;
  delete WcxT;
  delete WchT;
  delete dLdWrx;
  delete dLdWux;
  delete dLdWrh;
  delete dLdWuh;
  delete dLdWcx;
  delete dLdWch;
  delete dLdbr;
  delete dLdbu;
  delete xT;
  delete hLastT;
  delete rTimesHLastT;
}

//////////////////////////////////////////////////////////////////////////
void gruCellBp(sd::LaunchContext* context, NDArray* x, NDArray* hI, NDArray* Wx, NDArray* Wh,
               NDArray* b, NDArray* bRc, NDArray* dLdh, NDArray* gates, NDArray* dLdx, NDArray* dLdhI,
               NDArray* dLdWx, NDArray* dLdWh, NDArray* dLdb, NDArray* dLdbRc, bool linearBeforeReset,
               const std::vector<float>& params, NDArray* preActivations) {
  // Inputs:
  // x              input [bS, nIn]
  // hI             previous cell output [bS, nOut],  that nIn at previous time step t-1
  // Wx             input-to-hidden weights - [nIn, 3*nOut]
  // Wh             hidden-to-hidden weights - [nOut, 3*nOut]
  // b              biases, [3*nOut]
  // bRc            optional recurrent cell bias, [nOut] (nullptr means 0)
  // dLdh           gradient vs. ff output, [bS, nOut]
  // gates          forward activations r, u, c of this step, [bS, 3*nOut]

  // Outputs (dLdhI holds dL/dh of this step from later steps on entry, dL/dhI on exit; the rest accumulate):
  // dLdx           gradient vs. x,  [bS, nIn],
  // dLdhI          gradient vs. hI, [bS, nOut]
  // dLdWx          gradient vs. W,  [nIn, 3*nOut]
  // dLdWh          gradient vs. Wc, [nOut, 3*nOut]
  // dLdb           gradient vs. b   [3*nOut]
  // dLdbRc         gradient vs. bRc [nOut] (only when bRc is given)

  // 3*nOut means following sequence: reset, update, cell

  // * means element-wise product or so called Hadamard product
  // × means matrix multiplication

  // G = dLdhI + dLdh  (total gradient vs. h of this step)
  // dLdzc = G * (1-u) * (1-c²)
  // dLdzu = G * (hI-c) * u*(1-u)
  // linearBeforeReset = true,  zc = x × Wxc + bc + r * (hI × Whc + bRc):
  //   dLdzr  = dLdzc * (hI × Whc + bRc) * r*(1-r)
  //   dLdhI  = G*u + [dLdzr, dLdzu, dLdzc*r] × WhT
  //   dLdWh += hIT × [dLdzr, dLdzu, dLdzc*r]
  //   dLdbRc += sum_batch(dLdzc*r)
  // linearBeforeReset = false, zc = x × Wxc + bc + (r*hI) × Whc + bRc:
  //   g      = dLdzc × WhcT              (gradient vs. r*hI)
  //   dLdzr  = g * hI * r*(1-r)
  //   dLdhI  = G*u + [dLdzr, dLdzu] × WhruT + g*r
  //   dLdWh += [hIT × [dLdzr, dLdzu], (r*hI)T × dLdzc]
  //   dLdbRc += sum_batch(dLdzc)
  // both modes:
  //   dLdx   = [dLdzr, dLdzu, dLdzc] × WxT
  //   dLdWx += xT × [dLdzr, dLdzu, dLdzc]
  //   dLdb  += sum_batch([dLdzr, dLdzu, dLdzc])

  const LongType nOut = hI->sizeAt(1);

  NDArray *gatesULike = gates->ulike();
  NDArray dLdz = *gatesULike;  // [bS, 3*nOut]

  NDArray *dLdzru = dLdz({0, 0, 0, 2 * nOut});  // [bS, 2*nOut]

  NDArray *dLdzr = dLdz({0, 0, 0, nOut});             // [bS, nOut]
  NDArray *dLdzu = dLdz({0, 0, nOut, 2 * nOut});      // [bS, nOut]
  NDArray *dLdzc = dLdz({0, 0, 2 * nOut, 3 * nOut});  // [bS, nOut]

  NDArray *r = (*gates)({0, 0, 0, nOut});             // [bS, nOut]
  NDArray *u = (*gates)({0, 0, nOut, 2 * nOut});      // [bS, nOut]
  NDArray *c = (*gates)({0, 0, 2 * nOut, 3 * nOut});  // [bS, nOut]

  NDArray *WhView = (*Wh)({0, 0, 2 * nOut, 3 * nOut});

  if (dLdh) *dLdhI += *dLdh;

  NDArray* derivatives = nullptr;
  if (!params.empty()) {
    derivatives = gates->ulike();
    NDArray* rawRu = (*preActivations)({0, 0, 0, 2 * nOut});
    NDArray* rawC = (*preActivations)({0, 0, 2 * nOut, 3 * nOut});
    NDArray* derivRu = (*derivatives)({0, 0, 0, 2 * nOut});
    NDArray* derivC = (*derivatives)({0, 0, 2 * nOut, 3 * nOut});
    gruActivationGradient(rawRu, 1, params, derivRu);
    gruActivationGradient(rawC, 4, params, derivC);
    delete rawRu;
    delete rawC;
    delete derivRu;
    delete derivC;
  }

  auto* oneMinusU = 1 - (*u);  // [bS, nOut]

  // dLdzc = dLdhI * (1-u) * (1-c²)
  NDArray* oneMinusCSquared;
  if (derivatives == nullptr) {
    auto* cSquared = (*c) * (*c);
    oneMinusCSquared = 1.f - (*cSquared);
    delete cSquared;
  } else {
    oneMinusCSquared = (*derivatives)({0, 0, 2 * nOut, 3 * nOut});
  }
  auto* temp1 = (*dLdhI) * (*oneMinusU);
  auto* dLdzcTemp = (*temp1) * (*oneMinusCSquared);
  delete temp1;
  delete oneMinusCSquared;
  dLdzc->assign(dLdzcTemp);  // [bS, nOut]
  delete dLdzcTemp;

  // dLdzu = dLdhI * (hI - c) * u * (1-u)
  auto* hIMinusC = (*hI) - (*c);
  NDArray* uTimesOneMinusU = derivatives == nullptr ? (*u) * (*oneMinusU)
                                                   : (*derivatives)({0, 0, nOut, 2 * nOut});
  auto* temp2 = (*dLdhI) * (*hIMinusC);
  auto* dLdzuTemp = (*temp2) * (*uTimesOneMinusU);
  delete temp2;
  delete hIMinusC;
  delete uTimesOneMinusU;
  dLdzu->assign(dLdzuTemp);  // [bS, nOut]
  delete dLdzuTemp;
  delete oneMinusU;

  NDArray* rTimesOneMinusR;
  if (derivatives == nullptr) {
    auto* oneMinusR = 1 - (*r);
    rTimesOneMinusR = (*r) * (*oneMinusR);
    delete oneMinusR;
  } else {
    rTimesOneMinusR = (*derivatives)({0, 0, 0, nOut});
  }

  std::vector<sd::LongType> zeroVec = {0};

  // gRhI = dL/d(r*hI) = dLdzc × WhcT; only the reset-before-linear mode uses it
  NDArray *gRhI = nullptr;

  if (linearBeforeReset) {
    // zc[i,j] = ... + r[i,j] * (hI × Whc + bRc)[i,j], so ∂zc[i,j]/∂r[i,j] = (hI × Whc + bRc)[i,j]
    // (element-wise, no cross-j contraction): dLdzr = dLdzc * (hI × Whc + bRc) * r*(1-r)
    NDArray *hIWhc = mmul(*hI, *WhView);  // [bS, nOut] x [nOut, nOut] = [bS, nOut]
    if (bRc != nullptr) {
      auto* withBias = (*hIWhc) + (*bRc);
      hIWhc->assign(withBias);
      delete withBias;
    }
    auto* temp3 = (*dLdzc) * (*hIWhc);
    delete hIWhc;
    auto* temp4 = (*temp3) * (*rTimesOneMinusR);
    delete temp3;
    dLdzr->assign(temp4);
    delete temp4;
  } else {
    // zc = ... + (r*hI) × Whc: dL/d(r*hI) = dLdzc × WhcT, then ∂(r*hI)/∂r = hI element-wise:
    // dLdzr = (dLdzc × WhcT) * hI * r*(1-r)
    NDArray *WhcT = WhView->transpose();  // [nOut, nOut]
    gRhI = mmul(*dLdzc, *WhcT);           // [bS, nOut] x [nOut, nOut] = [bS, nOut]
    delete WhcT;
    auto* temp3 = (*gRhI) * (*hI);
    auto* temp4 = (*temp3) * (*rTimesOneMinusR);
    delete temp3;
    dLdzr->assign(temp4);
    delete temp4;
  }
  delete rTimesOneMinusR;

  // dLdx = dLdz × WxT
  NDArray *WxT = Wx->transpose();
  MmulHelper::mmul(&dLdz, WxT, dLdx);  // [bS, 3*nOut] x [3*nOut, nIn] = [bS, nIn]

  // dLdWx += xT × dLdz
  NDArray *xT = x->transpose();
  auto dLdWxAdd = mmul(*xT, dLdz);
  *dLdWx += *dLdWxAdd;  // [nIn, bS] x [bS, 3*nOut] = [nIn, 3*nOut]

  delete dLdWxAdd;
  // dLdb += sum(dLdz, axis=0)
  auto* dLdbAdd = dLdz.reduceAlongDimension(reduce::Sum, &zeroVec);
  *dLdb += (*dLdbAdd);  // [bS, 3*nOut] -> reduce -> [3*nOut];
  delete dLdbAdd;

  NDArray *hITranspose = hI->transpose();

  if (linearBeforeReset) {
    // the recurrent cell term is r * (hI × Whc + bRc): its pre-activation gradient is dLdzc * r
    *dLdzc *= (*r);

    if (dLdbRc != nullptr) {
      // dLdbRc += sum(dLdzc * r, axis=0)
      auto* dLdbRcAdd = dLdzc->reduceAlongDimension(reduce::Sum, &zeroVec);
      *dLdbRc += (*dLdbRcAdd);
      delete dLdbRcAdd;
    }

    // dLdhI = dLdhI * u + [dLdzr, dLdzu, dLdzc*r] × WhT
    NDArray *WhT = Wh->transpose();
    auto* dLdhIU = (*dLdhI) * (*u);
    auto mmulResult = mmul(dLdz, *WhT);
    auto* dLdhIAssign = (*dLdhIU) + *mmulResult;
    delete dLdhIU;
    delete mmulResult;
    dLdhI->assign(dLdhIAssign);  // [bS, 3*nOut] x [3*nOut, nOut] = [bS, nOut]
    delete dLdhIAssign;
    delete WhT;

    // dLdWh += hIT × [dLdzr, dLdzu, dLdzc*r]
    auto dLdWhAdd = mmul(*hITranspose, dLdz);
    *dLdWh += *dLdWhAdd;  // [nOut, bS] x [bS, 3*nOut] = [nOut, 3*nOut]
    delete dLdWhAdd;
  } else {
    if (dLdbRc != nullptr) {
      // bRc is added straight to zc: dLdbRc += sum(dLdzc, axis=0)
      auto* dLdbRcAdd = dLdzc->reduceAlongDimension(reduce::Sum, &zeroVec);
      *dLdbRc += (*dLdbRcAdd);
      delete dLdbRcAdd;
    }

    NDArray *WhRu = (*Wh)({0, 0, 0, 2 * nOut});  // [nOut, 2*nOut]
    NDArray *WhRuT = WhRu->transpose();          // [2*nOut, nOut]

    // dLdhI = dLdhI * u + [dLdzr, dLdzu] × WhruT + (dLdzc × WhcT) * r
    auto* dLdhIU = (*dLdhI) * (*u);
    auto ruResult = mmul(*dLdzru, *WhRuT);  // [bS, 2*nOut] x [2*nOut, nOut] = [bS, nOut]
    auto* gTimesR = (*gRhI) * (*r);
    auto* partial = (*dLdhIU) + *ruResult;
    delete dLdhIU;
    delete ruResult;
    auto* dLdhIAssign = (*partial) + (*gTimesR);
    delete partial;
    delete gTimesR;
    dLdhI->assign(dLdhIAssign);
    delete dLdhIAssign;

    // dLdWh[:, r|u] += hIT × [dLdzr, dLdzu]
    NDArray *dLdWhRu = (*dLdWh)({0, 0, 0, 2 * nOut});  // [nOut, 2*nOut]
    auto dLdWhRuAdd = mmul(*hITranspose, *dLdzru);      // [nOut, bS] x [bS, 2*nOut] = [nOut, 2*nOut]
    *dLdWhRu += *dLdWhRuAdd;
    delete dLdWhRuAdd;
    delete dLdWhRu;

    // dLdWh[:, c] += (r*hI)T × dLdzc
    auto* rTimesHI = (*r) * (*hI);
    NDArray *rTimesHIT = rTimesHI->transpose();  // [nOut, bS]
    NDArray *dLdWhC = (*dLdWh)({0, 0, 2 * nOut, 3 * nOut});  // [nOut, nOut]
    auto dLdWhCAdd = mmul(*rTimesHIT, *dLdzc);                 // [nOut, bS] x [bS, nOut] = [nOut, nOut]
    *dLdWhC += *dLdWhCAdd;
    delete dLdWhCAdd;
    delete dLdWhC;
    delete rTimesHIT;
    delete rTimesHI;

    delete WhRuT;
    delete WhRu;
    delete gRhI;
  }

  delete gatesULike;
  delete dLdzru;
  delete dLdzr;
  delete dLdzu;
  delete dLdzc;
  delete r;
  delete u;
  delete c;
  delete WhView;
  delete hITranspose;
  delete xT;
  delete WxT;
  delete derivatives;
}

//////////////////////////////////////////////////////////////////////////
void gruTimeLoopBp(sd::LaunchContext* context, NDArray* x, NDArray* hI, NDArray* Wx,
                   NDArray* Wh, NDArray* b, NDArray* bRc, NDArray* dLdh, NDArray* dLdx, NDArray* dLdhI,
                   NDArray* dLdWx, NDArray* dLdWh, NDArray* dLdb, NDArray* dLdbRc, bool linearBeforeReset,
                   const std::vector<float>& params, NDArray* seqLen) {
  if (seqLen != nullptr) {
    dLdx->nullify();
    for (LongType batch = 0; batch < x->sizeAt(1); ++batch) {
      const LongType length = seqLen->e<LongType>(batch);
      if (length == 0) continue;
      NDArray* xb = (*x)({0, length, batch, batch + 1, 0, 0}, true);
      NDArray* h0b = (*hI)({batch, batch + 1, 0, 0}, true);
      NDArray* gb = (*dLdh)({0, length, batch, batch + 1, 0, 0}, true);
      NDArray* dxb = (*dLdx)({0, length, batch, batch + 1, 0, 0}, true);
      NDArray* dh0b = (*dLdhI)({batch, batch + 1, 0, 0}, true);
      gruTimeLoopBp(context, xb, h0b, Wx, Wh, b, bRc, gb, dxb, dh0b, dLdWx, dLdWh, dLdb, dLdbRc,
                    linearBeforeReset, params);
      delete xb;
      delete h0b;
      delete gb;
      delete dxb;
      delete dh0b;
    }
    return;
  }
  // sL means time steps

  // x      input [sL, bS, nIn]
  // hI     initial cell output (at time step = 0) [bS, nOut]
  // Wx     input-to-hidden  weights, [nIn, 3*nOut]
  // Wh     hidden-to-hidden weights, [nOut, 3*nOut]
  // b      biases, [3*nOut]
  // bRc    optional recurrent cell bias, [nOut] (nullptr means 0)
  // dLdh   gradient vs. ff output, [sL, bS, nOut]

  // dLdx   gradient vs. x,  [sL, bS, nIn],
  // dLdhI  gradient vs. hI, [bS, nOut]
  // dLdWx  gradient vs. W,  [nIn, 3*nOut]
  // dLdWh  gradient vs. Wc, [nOut, 3*nOut]
  // dLdb   gradient vs. b   [3*nOut]
  // dLdbRc gradient vs. bRc [nOut] (only when bRc is given)

  const int sL = x->sizeAt(0);
  const int bS = x->sizeAt(1);
  const int nOut = hI->sizeAt(1);

  std::vector<sd::LongType> shape = {sL, bS, 3 * nOut};
  std::vector<sd::LongType> hShape = {sL + 1, bS, nOut};
  NDArray gates(x->ordering(), shape, dLdh->dataType(), x->getContext());
  NDArray h(x->ordering(), hShape, dLdh->dataType(), x->getContext());
  NDArray* preActivations = params.empty() ? nullptr : new NDArray(x->ordering(), shape, dLdh->dataType(), context);

  auto xSet = x->allTensorsAlongDimension({1, 2});         // sub-arrays with shape [bS, nIn]
  auto dLdhSet = dLdh->allTensorsAlongDimension({1, 2});   // sub-arrays with shape [bS, nOut]
  auto hSet = h.allTensorsAlongDimension({1, 2});          // sub-arrays with shape [bS, nOut]
  auto gatesSet = gates.allTensorsAlongDimension({1, 2});  // sub-arrays with shape [bS, nOut]
  auto dLdxSet = dLdx->allTensorsAlongDimension({1, 2});   // sub-arrays with shape [bS, nIn]

  hSet.at(0)->assign(hI);

  // forward time loop
  for (int t = 0; t < sL; ++t) {
    NDArray* raw = preActivations == nullptr ? nullptr : (*preActivations)(t, {0});
    gruCell(xSet.at(t), hSet.at(t), Wx, Wh, b, bRc, gatesSet.at(t), hSet.at(t + 1), linearBeforeReset, params, raw);
    delete raw;
  }

  // backward time loop
  for (int t = sL - 1; t >= 0; --t) {
    NDArray* raw = preActivations == nullptr ? nullptr : (*preActivations)(t, {0});
    gruCellBp(context, xSet.at(t), hSet.at(t), Wx, Wh, b, bRc, dLdhSet.at(t), gatesSet.at(t), dLdxSet.at(t), dLdhI,
              dLdWx, dLdWh, dLdb, dLdbRc, linearBeforeReset, params, raw);
    delete raw;
  }
  delete preActivations;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
