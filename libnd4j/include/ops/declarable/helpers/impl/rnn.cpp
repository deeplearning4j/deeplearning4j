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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 16.04.2018
//

#include <system/op_boilerplate.h>

#if NOT_EXCLUDED(OP_rnn)

// function nnCell implements an Elman RNN cell: output = activation(Wx*x + bx  +  Wh*ht  + bh)
#include <helpers/BlasHelper.h>
#include <helpers/MmulHelper.h>
#include <ops/declarable/helpers/rnn.h>

namespace sd {
namespace ops {
namespace helpers {

//////////////////////////////////////////////////////////////////////////
void rnnCell(sd::LaunchContext* context, NDArray* xt, NDArray* Wx, NDArray* Wh, NDArray* b,
            NDArray* hPrev, NDArray* ht) {
 // xt    input [bS x iS]
 // Wx    input-to-hidden weights, [iS  x nU]
 // Wh    hidden-to-hidden weights, [nU x nU]
 // b     biases, [2*nU]: {0, nU} are input-to-hidden biases and {nU, 2*nU} are hidden-to-hidden biases
 // hPrev previous cell output [bS x nU],  that is at previous time step t-1, in case of projection=false -> nU=nU!!!

 const int nU = hPrev->sizeAt(1);
 const int bS = xt->sizeAt(0);

 // HALF/BFLOAT16 storage keeps the affine pre-activation (both matmuls and both bias
 // halves) in a float accumulator until Tanh narrows it exactly once. Narrowing between
 // the contributions (as the previous mmulOne/temp1/temp2/temp3 chain did, each one
 // rounding to HALF/BFLOAT16 before the next add) is a native-side precision loss a
 // fused-wide computation would not have -- sd_tanh (templatemath.h) already keeps its
 // own math wide and narrows once; this keeps the chain wide up to the point it does that.
 const DataType storageType = ht->dataType();
 const DataType wideType =
     (storageType == DataType::HALF || storageType == DataType::BFLOAT16) ? DataType::FLOAT32 : storageType;
 const bool widen = wideType != storageType;

 // ht is current cell output [bS x nU], that is at current time step t
 NDArray *bFirst = (*b)({{0, nU}});
 NDArray *bSecond = (*b)({{nU, 2 * nU}});
 NDArray *bFirstWide = widen ? bFirst->cast(wideType) : bFirst;
 NDArray *bSecondWide = widen ? bSecond->cast(wideType) : bSecond;

 std::vector<sd::LongType> zShape = {bS, nU};
 NDArray z(ht->ordering(), zShape, wideType, context);
 MmulHelper::mmul(xt, Wx, &z);  // [bS, iS] x [iS, nU] = [bS, nU]
 NDArray zH(ht->ordering(), zShape, wideType, context);
 MmulHelper::mmul(hPrev, Wh, &zH);  // [bS, nU] x [nU, nU] = [bS, nU]
 // The affine sum associates as ((x*Wx + b[0:nU]) + h*Wh) + b[nU:2nU]: the order this cell has
 // always summed in, and the one the Elman KernelSpec row states (elmanCellActivation).
 z.applyTrueBroadcast(sd::BroadcastOpsTuple::Add(), bFirstWide, &z, false);
 z += zH;
 z.applyTrueBroadcast(sd::BroadcastOpsTuple::Add(), bSecondWide, &z, false);

 z.applyTransform(transform::Tanh, ht);  // [bS x nU] + [nU]  +  [bS x nU] + [nU] = [bS x nU]

 if (bFirstWide != bFirst) delete bFirstWide;
 if (bSecondWide != bSecond) delete bSecondWide;
 delete bFirst;
 delete bSecond;
}

//////////////////////////////////////////////////////////////////////////
void rnnTimeLoop(sd::LaunchContext* context, NDArray* x, NDArray* Wx, NDArray* Wh, NDArray* b,
                NDArray* h0, NDArray* maxTimeStep, NDArray* h, NDArray* hFinal) {
 // x   input [time x bS x iS]
 // Wx  input-to-hidden  weights, [iS  x nU]
 // Wh  hidden-to-hidden weights, [nU x nU]
 // b   biases for, [2*nU]

 // h0          initial cell output (at time step = 0) [bS x nU]
 // maxTimeStep vector [bS] containing integer values within [0,time), each element of this vector set max time step
 // per each input in batch, this means there are no calculations for time >= maxTimeStep

 const int time = x->sizeAt(0);
 const int bS = x->sizeAt(1);

 // at first time step
 if (h0)
   hFinal->assign(h0);
 else
   *hFinal = 0.;

 BlasHelper::getInstance();  // to avoid memory leak in pragma parallel loops
 // loop through batch of inputs
 for (int e = 0; e < bS; ++e) {
   // loop through time steps
   for (int t = 0; t < time; ++t) {
     int maxStep = maxTimeStep ? maxTimeStep->e<int>(e) : time;

     NDArray *xt = (*x)({t, t + 1, e, e + 1, 0, 0}, true);
     NDArray *ht = (*h)({t, t + 1, e, e + 1, 0, 0}, true);
     NDArray *hPrev = (*hFinal)({e, e + 1, 0, 0}, true);  // previous state

     if (t >= maxStep) {
       *ht = 0.;
       // past the sequence's end the final output stays the last step's (the initial one for an empty sequence,
       // whose slice h[maxStep - 1] does not exist)
       if (maxStep != 0) {
         NDArray *hPrevAssign = (*h)({maxStep - 1, maxStep, e, e + 1, 0, 0});
         hPrev->assign(hPrevAssign);
         delete hPrevAssign;
       }
     } else {
       helpers::rnnCell(context, xt, Wx, Wh, b, hPrev, ht);
       hPrev->assign(ht);
     }

     delete xt;
     delete ht;
     delete hPrev;
   }
 }
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif