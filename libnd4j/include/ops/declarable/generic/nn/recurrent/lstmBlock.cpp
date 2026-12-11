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

// lstmBlock: Full LSTM layer in one op
// @author Alex Black
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_lstmBlock)

#include <ops/declarable/headers/recurrent.h>
#include <ops/declarable/helpers/lstmBlock.h>
#include <ops/declarable/helpers/value_input_stage.h>

namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(lstmBlock, 9, 7, false, 2, 2) {
  auto maxTSLength = INPUT_VARIABLE(0);
  auto x = INPUT_VARIABLE(1);      // input [seqLen, bS, nIn] at time t
  auto cLast = INPUT_VARIABLE(2);  // previous cell state  [bS, nOut], time t-1
  auto yLast = INPUT_VARIABLE(3);  // previous output [bS, nOut], time t-1

  auto W = INPUT_VARIABLE(4);
   // Weights - concatenated (input-to-hidden, hidden-to-hidden weights)  weights, [(nIn+nOut), 4*nOut]
  auto Wci = INPUT_VARIABLE(5);  // weights - cell peephole (t-1) connections to input modulation gate, [nOut]
  auto Wcf = INPUT_VARIABLE(6);  // weights - cell peephole (t-1) connections to forget gate, [nOut]
  auto Wco = INPUT_VARIABLE(7);  // weights - cell peephole (t) connections to output gate, [nOut]
  auto b = INPUT_VARIABLE(8);    // biases, [4*nOut]

  auto i = OUTPUT_VARIABLE(0);  // Output - input modulation gate activations [seqLen, bS, nOut]
  auto c = OUTPUT_VARIABLE(1);  // Activations, cell state (pre tanh) [seqLen, bs, nOut]
  auto f = OUTPUT_VARIABLE(2);  // Output - forget gate activations [seqLen, bs, nOut]
  auto o = OUTPUT_VARIABLE(3);  // Output - output gate activations [seqLen, bs, nOut]
  auto z = OUTPUT_VARIABLE(4);  // Output - input gate activations [seqLen, bs, nOut]
  auto h = OUTPUT_VARIABLE(5);  // Cell state, post tanh [seqLen, bs, nOut]
  auto y = OUTPUT_VARIABLE(6);  // current cell output [seqLen, bS, numProj], time t

  const int peephole = INT_ARG(0);    // if 1, provide peephole connections
  const int dataFormat = INT_ARG(1);  // 0=TNS=[seqLen,bS,nIn]; 1=NST=[bS,nIn,seqLen]; 2=NTS=[bS,seqLen,nIn]
  const double forgetBias = T_ARG(0);
  const double clippingCellValue = T_ARG(1);
  // clipping value for ct, if it is not equal to zero, then cell state is clipped

  REQUIRE_TRUE(x->rankOf() == 3, 0, "lstmBlock: Input array 1 (x) rank must be got input with rank %i", x->rankOf());
  REQUIRE_TRUE(cLast->rankOf() == 2 && yLast->rankOf() == 2, 0,
               "lstmBlock: Input ranks must be 2 for inputs 2/3 (cLast, yLast) - got %i, %i", cLast->rankOf(),
               yLast->rankOf());
  REQUIRE_TRUE(W->rankOf() == 2, 0, "lstmBlock: Weights array rank must be 2");
  REQUIRE_TRUE(b->rankOf() == 1, 0, "lstmBlock: Biases must be rank 1");
  REQUIRE_TRUE(i->rankOf() == 3 && c->rankOf() == 3 && f->rankOf() == 3 && o->rankOf() == 3 && z->rankOf() == 3 &&
                   h->rankOf() == 3 && y->rankOf() == 3,
               0, "lstmBlock: Output arrays must all be rank 3");

  // Inputs 1 to 8 are value inputs and the descriptor admits any type for each, so they need not share one type. The
  // recurrence runs in one floating type, the one the shape function gives the outputs: the widest floating type among
  // them, FLOAT32 when none is floating. An input of another type is converted to it and an output of another type is
  // computed in it and then converted, instead of being rejected; the inputs are left as they were. The maximum
  // sequence length (input 0) is an index, not a value: it only bounds the time steps, so it keeps its own type.
  helpers::ValueInputStage stage(
      helpers::valueInputJoinType({x->dataType(), cLast->dataType(), yLast->dataType(), W->dataType(),
                                   Wci->dataType(), Wcf->dataType(), Wco->dataType(), b->dataType()}),
      block.launchContext());
  NDArray* iResult = stage.output(i);
  NDArray* cResult = stage.output(c);
  NDArray* fResult = stage.output(f);
  NDArray* oResult = stage.output(o);
  NDArray* zResult = stage.output(z);
  NDArray* hResult = stage.output(h);
  NDArray* yResult = stage.output(y);

  helpers::lstmBlockTimeLoop(maxTSLength, stage.input(x), stage.input(cLast), stage.input(yLast), stage.input(W),
                             stage.input(Wci), stage.input(Wcf), stage.input(Wco), stage.input(b), iResult, cResult,
                             fResult, oResult, zResult, hResult, yResult,
                             {(double)peephole, forgetBias, clippingCellValue}, dataFormat);
  stage.commit();

  return Status::OK;
}

DECLARE_TYPES(lstmBlock) {
  // FP8 operands compute in FLOAT32 and round once (ADR-0166): the helper selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
}

DECLARE_SHAPE_FN(lstmBlock) {
  auto x = inputShape->at(1);
  auto cLast = inputShape->at(2);
  auto yLast = inputShape->at(3);
  auto W = inputShape->at(4);
  auto b = inputShape->at(8);

  REQUIRE_TRUE(shape::rank(x) == 3, 0, "lstmBlock: Input array 1 (x) rank must be got input with rank %i",
               shape::rank(x));
  REQUIRE_TRUE(shape::rank(cLast) == 2 && shape::rank(yLast) == 2, 0,
               "lstmBlock: Input ranks must be 2 for inputs 2/3 (cLast, yLast) - got %i, %i", shape::rank(cLast),
               shape::rank(yLast));
  REQUIRE_TRUE(shape::rank(W) == 2, 0, "lstmBlock: Weights array rank must be 2");
  REQUIRE_TRUE(shape::rank(b) == 1, 0, "lstmBlock: Biases must be rank 1");

  const int dataFormat = INT_ARG(1);  // 0=TNS=[seqLen,bS,size]; 1=NST=[bS,size,seqLen]; 2=NTS=[bS,seqLen,size]
  int bs;
  int t;
  int nOut = cLast[2];  // rank, bs, nOut, ...]

  LongType *s(nullptr);
  ALLOCATE(s, block.getWorkspace(), shape::shapeInfoLength(3), sd::LongType);  // [time, bS, nOut]
  s[0] = 3;
  if (dataFormat == 0) {
    //[rank, seqLen, bs, nIn, ...]
    s[1] = x[1];  // seqLen
    s[2] = x[2];  // bS
    s[3] = nOut;
  } else if (dataFormat == 1) {
    //[rank, bs, nIn, seqLen, ...]
    s[1] = x[1];  // bS
    s[2] = nOut;
    s[3] = x[3];  // seqLen
  } else {
    //[rank, bs, seqLen, nIn, ...]
    s[1] = x[1];  // bS
    s[2] = x[2];  // seqLen
    s[3] = nOut;
  }
  // inputs 1 to 8 admit ANY type while the outputs are floats: the join of their floating types, FLOAT32 when none is
  // floating (the type the body computes in); input 0, the maximum sequence length, is an index and takes no part
  const DataType outType = helpers::valueInputJoinType(
      {ArrayOptions::dataType(x), ArrayOptions::dataType(cLast), ArrayOptions::dataType(yLast),
       ArrayOptions::dataType(W), ArrayOptions::dataType(inputShape->at(5)), ArrayOptions::dataType(inputShape->at(6)),
       ArrayOptions::dataType(inputShape->at(7)), ArrayOptions::dataType(b)});
  ShapeUtils::updateStridesAndType(s, outType, 'c');

  auto s1 = CONSTANT(s);
  RELEASE(s, block.getWorkspace());

  // 7 outputs, all same shape/type
  return SHAPELIST(s1, s1, s1, s1, s1, s1, s1);
}

}  // namespace ops
}  // namespace sd

#endif
