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

  std::vector<LongType> cellShape = {bS, nOut};

  // r = sigmoid(x × Wrx + hI × Wrh + br)
  {
    NDArray hIWrh(r->ordering(), cellShape, r->dataType(), context);
    MmulHelper::mmul(x, Wrx, r);
    MmulHelper::mmul(hI, Wrh, &hIWrh);
    *r += hIWrh;
    r->applyTrueBroadcast(sd::BroadcastOpsTuple::Add(), br, r, false);
    r->applyTransform(transform::Sigmoid, r);
  }

  // u = sigmoid(x × Wux + hI × Wuh + bu)
  {
    NDArray hIWuh(u->ordering(), cellShape, u->dataType(), context);
    MmulHelper::mmul(x, Wux, u);
    MmulHelper::mmul(hI, Wuh, &hIWuh);
    *u += hIWuh;
    u->applyTrueBroadcast(sd::BroadcastOpsTuple::Add(), bu, u, false);
    u->applyTransform(transform::Sigmoid, u);
  }

  // c = tanh(x × Wcx + (r * hI) × Wch + bc)
  {
    NDArray rTimesHi(c->ordering(), cellShape, c->dataType(), context);
    r->applyPairwiseTransform(pairwise::Multiply, hI, &rTimesHi);
    NDArray rTimesHiWch(c->ordering(), cellShape, c->dataType(), context);
    MmulHelper::mmul(x, Wcx, c);
    MmulHelper::mmul(&rTimesHi, Wch, &rTimesHiWch);
    *c += rTimesHiWch;
    c->applyTrueBroadcast(sd::BroadcastOpsTuple::Add(), bc, c, false);
    c->applyTransform(transform::Tanh, c);
  }

  // h = u * hI + (1 - u) * c
  {
    const bool hAliases =
        (h == hI || h == u || h == c || h->buffer() == hI->buffer() || h->buffer() == u->buffer() ||
         h->buffer() == c->buffer());
    if (!hAliases) {
      NDArray uTimesHi(h->ordering(), cellShape, h->dataType(), context);
      u->applyPairwiseTransform(pairwise::Multiply, hI, &uTimesHi);
      u->applyScalar(scalar::ReverseSubtract, 1.f, h);
      *h *= *c;
      *h += uTimesHi;
    } else {
      auto* uTimesHi = (*u) * (*hI);
      auto* oneMinusU = 1.f - (*u);
      auto* oneMinusUTimesC = (*oneMinusU) * (*c);
      delete oneMinusU;
      auto* hAssign = (*uTimesHi) + (*oneMinusUTimesC);
      delete uTimesHi;
      delete oneMinusUTimesC;
      h->assign(hAssign);
      delete hAssign;
    }
  }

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
static void gruActivate(NDArray* value, int slot, const std::vector<double>& params, NDArray* raw) {
  if (raw != nullptr) raw->assign(value);
  if (params[0] >= 0) value->applyScalar(scalar::LstmClip, params[0], value);
  lstmLayerActivation(value, static_cast<int>(params[slot]), params[slot + 1], params[slot + 2], value);
}

static void gruActivationGradient(NDArray* raw, int slot, const std::vector<double>& params, NDArray* derivative) {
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
             NDArray* gates, NDArray* h, bool linearBeforeReset, const std::vector<double>& params,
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
  const LongType bS = x->sizeAt(0);

  // HALF/BFLOAT16 storage keeps each gate's two matmul contributions and bias in a
  // float accumulator until the gate's own activation narrows the sum exactly once.
  // Narrowing between the contributions (as gates' storage dtype previously did, via
  // `temp`/`hIWhRu`/`hIWhC` each individually rounding to HALF/BFLOAT16 before the next
  // add) is a native-side precision loss a fused-wide computation would not have --
  // sd_sigmoid/sd_tanh (templatemath.h) already keep their own exp/div math wide and
  // narrow once; this keeps the chain wide up to the point they do that.
  const DataType storageType = gates->dataType();
  const DataType wideType =
      (storageType == DataType::HALF || storageType == DataType::BFLOAT16) ? DataType::FLOAT32 : storageType;
  const bool widen = wideType != storageType;

  std::vector<LongType> gatesShape = {bS, 3 * nOut};
  NDArray temp(gates->ordering(), gatesShape, wideType, gates->getContext());
  MmulHelper::mmul(x, Wx, &temp);  // [bS, nIn] × [nIn, 3*nOut] = [bS, 3*nOut]
  NDArray* bWide = widen ? b->cast(wideType) : b;
  temp.applyTrueBroadcast(sd::BroadcastOpsTuple::Add(), bWide, &temp, false);
  if (bWide != b) delete bWide;

  NDArray *r = (*gates)({0, 0, 0, nOut});             // [bS, nOut]
  NDArray *u = (*gates)({0, 0, nOut, 2 * nOut});      // [bS, nOut]
  NDArray *c = (*gates)({0, 0, 2 * nOut, 3 * nOut});  // [bS, nOut]

  NDArray *tempView1 = temp({0, 0, 0, 2 * nOut});
  NDArray *tempView2 = temp({0, 0, 2 * nOut, 3 * nOut});

  NDArray *WhRu = (*Wh)({0, 0, 0, 2 * nOut});          // [nOut, 2*nOut]
  NDArray *WhC = (*Wh)({0, 0, 2 * nOut, 3 * nOut});    // [nOut, nOut]

  // reset and update gates
  std::vector<LongType> ruShape = {bS, 2 * nOut};
  NDArray ruWide(gates->ordering(), ruShape, wideType, gates->getContext());
  MmulHelper::mmul(hI, WhRu, &ruWide);  // [bS, nOut] × [nOut, 2*nOut] = [bS, 2*nOut]
  ruWide += *tempView1;
  NDArray *ru = (*gates)({0, 0, 0, 2 * nOut});  // [bS, 2*nOut]
  if (params.empty()) {
    ruWide.applyTransform(transform::Sigmoid, ru);
  } else {
    NDArray* rawRu = preActivations == nullptr ? nullptr : (*preActivations)({0, 0, 0, 2 * nOut});
    gruActivate(&ruWide, 1, params, rawRu);
    ru->assign(&ruWide);
    delete rawRu;
  }

  // cell gate
  std::vector<LongType> cShape = {bS, nOut};
  NDArray cWide(gates->ordering(), cShape, wideType, gates->getContext());
  if (linearBeforeReset) {
    // zc = x × Wxc + bc + r * (hI × Whc + bRc)
    MmulHelper::mmul(hI, WhC, &cWide);  // [bS, nOut]
    if (bRc != nullptr) {
      NDArray* bRcWide = widen ? bRc->cast(wideType) : bRc;
      cWide.applyTrueBroadcast(sd::BroadcastOpsTuple::Add(), bRcWide, &cWide, false);
      if (bRcWide != bRc) delete bRcWide;
    }
    NDArray* rWide = widen ? r->cast(wideType) : r;
    cWide *= *rWide;
    if (rWide != r) delete rWide;
    cWide += *tempView2;
  } else {
    // zc = x × Wxc + bc + (r * hI) × Whc + bRc
    auto *rTimesHI = (*r) * (*hI);
    MmulHelper::mmul(rTimesHI, WhC, &cWide);  // [bS, nOut]
    delete rTimesHI;
    cWide += *tempView2;
    if (bRc != nullptr) {
      NDArray* bRcWide = widen ? bRc->cast(wideType) : bRc;
      cWide.applyTrueBroadcast(sd::BroadcastOpsTuple::Add(), bRcWide, &cWide, false);
      if (bRcWide != bRc) delete bRcWide;
    }
  }
  if (params.empty()) {
    cWide.applyTransform(transform::Tanh, c);
  } else {
    NDArray* rawC = preActivations == nullptr ? nullptr : (*preActivations)({0, 0, 2 * nOut, 3 * nOut});
    gruActivate(&cWide, 4, params, rawC);
    c->assign(&cWide);
    delete rawC;
  }

  // h = (1-u)*c + u*hI
  const bool hAliases =
      (h == hI || h == gates || h->buffer() == hI->buffer() || h->buffer() == gates->buffer());
  if (!hAliases) {
    NDArray uTimesHi(h->ordering(), cShape, h->dataType(), h->getContext());
    u->applyPairwiseTransform(pairwise::Multiply, hI, &uTimesHi);
    u->applyScalar(scalar::ReverseSubtract, 1.f, h);
    *h *= *c;
    *h += uTimesHi;
  } else {
    auto* uTimesHi = (*u) * (*hI);
    auto* oneMinusU = 1.f - (*u);
    auto* oneMinusUTimesC = (*oneMinusU) * (*c);
    delete oneMinusU;
    auto* hAssign = (*uTimesHi) + (*oneMinusUTimesC);
    delete uTimesHi;
    delete oneMinusUTimesC;
    h->assign(hAssign);
    delete hAssign;
  }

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
                 const std::vector<double>& params, NDArray* seqLen) {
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

  // The op's outputs are r, u, c and h = u * hLast + (1 - u) * c, and dLdr, dLdu, dLdc, dLdh are the gradients wrt
  // them: the total gradients wrt u and c add the path through h, and the total gradient wrt r the path through c
  // (whose argument holds r * hLast).

  // * means element-wise product or so called Hadamard product
  // × means matrix multiplication

  const int iS = x->sizeAt(1);
  const int nU = hLast->sizeAt(1);

  NDArray *Wrx = (*W)({0, iS, 0, nU});             // [iS, nU]
  NDArray *Wux = (*W)({0, iS, nU, 2 * nU});        // [iS, nU]
  NDArray *Wrh = (*W)({iS, iS + nU, 0, nU});       // [nU, nU]
  NDArray *Wuh = (*W)({iS, iS + nU, nU, 2 * nU});  // [nU, nU]
  NDArray *Wcx = (*Wc)({0, iS, 0, 0});             // [iS, nU]
  NDArray *Wch = (*Wc)({iS, iS + nU, 0, 0});       // [nU, nU]
  NDArray *br = (*b)({0, nU});                     // [nU]
  NDArray *bu = (*b)({nU, 2 * nU});                // [nU]

  NDArray *dLdWrx = (*dLdW)({0, iS, 0, nU});
  NDArray *dLdWux = (*dLdW)({0, iS, nU, 2 * nU});
  NDArray *dLdWrh = (*dLdW)({iS, iS + nU, 0, nU});
  NDArray *dLdWuh = (*dLdW)({iS, iS + nU, nU, 2 * nU});
  NDArray *dLdWcx = (*dLdWc)({0, iS, 0, 0});
  NDArray *dLdWch = (*dLdWc)({iS, iS + nU, 0, 0});
  NDArray *dLdbr = (*dLdb)({0, nU});
  NDArray *dLdbu = (*dLdb)({nU, 2 * nU});

  // ***** feed forward step ***** //
  // r = sigmoid(x × Wrx + hLast × Wrh + br), u = sigmoid(x × Wux + hLast × Wuh + bu)
  NDArray r(hLast->shapeInfo(), false, context);
  NDArray u(hLast->shapeInfo(), false, context);
  NDArray c(hLast->shapeInfo(), false, context);
  MmulHelper::mmul(x, Wrx, &r, 1.0, 0.0);
  MmulHelper::mmul(hLast, Wrh, &r, 1.0, 1.0);
  r += *br;
  r.applyTransform(transform::Sigmoid, &r);
  MmulHelper::mmul(x, Wux, &u, 1.0, 0.0);
  MmulHelper::mmul(hLast, Wuh, &u, 1.0, 1.0);
  u += *bu;
  u.applyTransform(transform::Sigmoid, &u);
  // c = tanh(x × Wcx + (r * hLast) × Wch + bc)
  NDArray *rTimesHLast = r * (*hLast);
  MmulHelper::mmul(x, Wcx, &c, 1.0, 0.0);
  MmulHelper::mmul(rTimesHLast, Wch, &c, 1.0, 1.0);
  c += *bc;
  c.applyTransform(transform::Tanh, &c);

  // ***** back prop step ***** //
  // dL/dc = dLdc + dLdh * (1 - u), dL/du = dLdu + dLdh * (hLast - c)
  NDArray *oneMinusU = 1.f - u;
  NDArray *dLdcTotal = (*dLdh) * (*oneMinusU);
  *dLdcTotal += *dLdc;
  NDArray *hLastMinusC = (*hLast) - c;
  NDArray *dLduTotal = (*dLdh) * (*hLastMinusC);
  *dLduTotal += *dLdu;
  delete hLastMinusC;

  // dLdZc = dL/dc * (1 - c^2), dLdZu = dL/du * u * (1 - u)
  NDArray *cSquared = c * c;
  NDArray *dLdZc = 1.f - (*cSquared);
  *dLdZc *= *dLdcTotal;
  delete cSquared;
  delete dLdcTotal;
  NDArray *dLdZu = u * (*oneMinusU);
  *dLdZu *= *dLduTotal;
  delete dLduTotal;

  // dL/dr = dLdr + (dLdZc × Wch^T) * hLast, dLdZr = dL/dr * r * (1 - r)
  NDArray *WchT = Wch->transpose();
  NDArray *dLdZcWchT = mmul(*dLdZc, *WchT);  // [bS, nU]: the gradient wrt r * hLast
  NDArray *dLdrTotal = (*dLdZcWchT) * (*hLast);
  *dLdrTotal += *dLdr;
  NDArray *oneMinusR = 1.f - r;
  NDArray *dLdZr = r * (*oneMinusR);
  *dLdZr *= *dLdrTotal;
  delete oneMinusR;
  delete dLdrTotal;

  // dLdx = dLdZr × Wrx^T + dLdZu × Wux^T + dLdZc × Wcx^T
  NDArray *WrxT = Wrx->transpose();
  NDArray *WuxT = Wux->transpose();
  NDArray *WcxT = Wcx->transpose();
  MmulHelper::mmul(dLdZr, WrxT, dLdx, 1.0, 0.0);
  MmulHelper::mmul(dLdZu, WuxT, dLdx, 1.0, 1.0);
  MmulHelper::mmul(dLdZc, WcxT, dLdx, 1.0, 1.0);

  // dLdhLast = dLdh * u + dLdZr × Wrh^T + dLdZu × Wuh^T + (dLdZc × Wch^T) * r
  NDArray *WrhT = Wrh->transpose();
  NDArray *WuhT = Wuh->transpose();
  NDArray *viaC = (*dLdZcWchT) * r;
  NDArray *viaH = (*dLdh) * u;
  *viaH += *viaC;
  dLdhLast->assign(viaH);
  MmulHelper::mmul(dLdZr, WrhT, dLdhLast, 1.0, 1.0);
  MmulHelper::mmul(dLdZu, WuhT, dLdhLast, 1.0, 1.0);
  delete viaC;
  delete viaH;
  delete dLdZcWchT;

  // weight gradients: x^T × dLdZ for the input weights, hLast^T × dLdZ (r and u) and (r * hLast)^T × dLdZc for the
  // recurrent ones; bias gradients: dLdZ summed over the batch
  NDArray *xT = x->transpose();
  NDArray *hLastT = hLast->transpose();
  NDArray *rTimesHLastT = rTimesHLast->transpose();
  MmulHelper::mmul(xT, dLdZr, dLdWrx, 1.0, 0.0);
  MmulHelper::mmul(hLastT, dLdZr, dLdWrh, 1.0, 0.0);
  MmulHelper::mmul(xT, dLdZu, dLdWux, 1.0, 0.0);
  MmulHelper::mmul(hLastT, dLdZu, dLdWuh, 1.0, 0.0);
  MmulHelper::mmul(xT, dLdZc, dLdWcx, 1.0, 0.0);
  MmulHelper::mmul(rTimesHLastT, dLdZc, dLdWch, 1.0, 0.0);
  std::vector<sd::LongType> batchAxis = {0};
  dLdZr->reduceAlongDimension(reduce::Sum, dLdbr, &batchAxis);
  dLdZu->reduceAlongDimension(reduce::Sum, dLdbu, &batchAxis);
  dLdZc->reduceAlongDimension(reduce::Sum, dLdbc, &batchAxis);

  delete oneMinusU;
  delete rTimesHLast;
  delete rTimesHLastT;
  delete dLdZr;
  delete dLdZu;
  delete dLdZc;
  delete xT;
  delete hLastT;
  delete WrxT;
  delete WuxT;
  delete WcxT;
  delete WrhT;
  delete WuhT;
  delete WchT;
  delete Wrx;
  delete Wux;
  delete Wrh;
  delete Wuh;
  delete Wcx;
  delete Wch;
  delete br;
  delete bu;
  delete dLdWrx;
  delete dLdWux;
  delete dLdWrh;
  delete dLdWuh;
  delete dLdWcx;
  delete dLdWch;
  delete dLdbr;
  delete dLdbu;
}

//////////////////////////////////////////////////////////////////////////
void gruCellBp(sd::LaunchContext* context, NDArray* x, NDArray* hI, NDArray* Wx, NDArray* Wh,
               NDArray* b, NDArray* bRc, NDArray* dLdh, NDArray* gates, NDArray* dLdx, NDArray* dLdhI,
               NDArray* dLdWx, NDArray* dLdWh, NDArray* dLdb, NDArray* dLdbRc, bool linearBeforeReset,
               const std::vector<double>& params, NDArray* preActivations) {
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
    NDArray *hIWhc = MmulHelper::mmul(hI, WhView, nullptr, 1.0, 0.0, 'c');  // [bS, nOut] x [nOut, nOut] = [bS, nOut]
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
    gRhI = MmulHelper::mmul(dLdzc, WhcT, nullptr, 1.0, 0.0, 'c');  // [bS, nOut] x [nOut, nOut] = [bS, nOut]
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
  auto dLdxStep = MmulHelper::mmul(&dLdz, WxT, nullptr, 1.0, 0.0, 'c');  // [bS, 3*nOut] x [3*nOut, nIn] = [bS, nIn]
  dLdx->assign(dLdxStep);
  delete dLdxStep;

  // dLdWx += xT × dLdz
  NDArray *xT = x->transpose();
  auto dLdWxAdd = MmulHelper::mmul(xT, &dLdz, nullptr, 1.0, 0.0, 'c');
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
    auto mmulResult = MmulHelper::mmul(&dLdz, WhT, nullptr, 1.0, 0.0, 'c');
    auto* dLdhIAssign = (*dLdhIU) + *mmulResult;
    delete dLdhIU;
    delete mmulResult;
    dLdhI->assign(dLdhIAssign);  // [bS, 3*nOut] x [3*nOut, nOut] = [bS, nOut]
    delete dLdhIAssign;
    delete WhT;

    // dLdWh += hIT × [dLdzr, dLdzu, dLdzc*r]
    auto dLdWhAdd = MmulHelper::mmul(hITranspose, &dLdz, nullptr, 1.0, 0.0, 'c');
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
    auto ruResult = MmulHelper::mmul(dLdzru, WhRuT, nullptr, 1.0, 0.0, 'c');  // [bS, 2*nOut] x [2*nOut, nOut] = [bS, nOut]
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
    auto dLdWhRuAdd = MmulHelper::mmul(hITranspose, dLdzru, nullptr, 1.0, 0.0, 'c');  // [nOut, bS] x [bS, 2*nOut] = [nOut, 2*nOut]
    *dLdWhRu += *dLdWhRuAdd;
    delete dLdWhRuAdd;
    delete dLdWhRu;

    // dLdWh[:, c] += (r*hI)T × dLdzc
    auto* rTimesHI = (*r) * (*hI);
    NDArray *rTimesHIT = rTimesHI->transpose();  // [nOut, bS]
    NDArray *dLdWhC = (*dLdWh)({0, 0, 2 * nOut, 3 * nOut});  // [nOut, nOut]
    auto dLdWhCAdd = MmulHelper::mmul(rTimesHIT, dLdzc, nullptr, 1.0, 0.0, 'c');  // [nOut, bS] x [bS, nOut] = [nOut, nOut]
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
                   const std::vector<double>& params, NDArray* seqLen) {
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
  // Internal temporaries stay C-ordered so BLAS GEMM order matches C-order matmul regardless of input layout.
  NDArray gates('c', shape, dLdh->dataType(), x->getContext());
  NDArray h('c', hShape, dLdh->dataType(), x->getContext());
  NDArray* preActivations = params.empty() ? nullptr : new NDArray('c', shape, dLdh->dataType(), context);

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
