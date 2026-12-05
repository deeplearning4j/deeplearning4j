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
// implementation of operations for Simple Recurrent Unit: arXiv:1709.02755v2 [cs.CL] 12 Sep 2017
//
//@author Yurii Shyrma
//

#include <system/op_boilerplate.h>
#include <array/NDArrayFactory.h>
// The four ops in this file are each selected by their own name: sru, sru_bp, sru_bi and sru_bi_bp carry the guard
// of their own NOT_EXCLUDED(OP_<name>), exactly like their declarations in headers/recurrent.h and the helper
// functions they call in helpers/cpu/sru.cpp and helpers/cuda/sru.cu. The file-level guard is only the OR of the
// four, so the shared includes are skipped when none of them is selected. Before this split all four hung off
// OP_sru, so a build listing only sru_bi (or sru_bp, or sru_bi_bp) silently lost the op it asked for.
#if NOT_EXCLUDED(OP_sru) || NOT_EXCLUDED(OP_sru_bp) || NOT_EXCLUDED(OP_sru_bi) || NOT_EXCLUDED(OP_sru_bi_bp)

#include <helpers/MmulHelper.h>
#include <helpers/PointersManager.h>
#include <ops/declarable/headers/recurrent.h>
#include <ops/declarable/helpers/sru.h>
#include <ops/declarable/helpers/value_input_stage.h>
#include <ops/declarable/helpers/widened_gradient_operands.h>

namespace sd {
namespace ops {

#if NOT_EXCLUDED(OP_sru)
//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(sru, 4, 2, false, 0, 0) {
  auto x = INPUT_VARIABLE(0);  // X, input 3d tensor [bS x inSize x time], time - number of time steps, bS - batch size,
  // inSize - number of features
  auto w = INPUT_VARIABLE(1);  // W, 2d tensor of weights [3*inSize x inSize]
  auto b = INPUT_VARIABLE(2);  // B, row of biases with twice length [2*inSize]
  auto c0 = INPUT_VARIABLE(3);  // C_{0}, 2d tensor of initial state [bS x inSize] at time t=0
  auto mask = block.width() > 4 ? INPUT_VARIABLE(4) : nullptr;  // optional,  2d tensor of dropout mask [bS x inSize]

  auto h = OUTPUT_VARIABLE(0);  // cell outputs, [bS x inSize x time]
  auto c = OUTPUT_VARIABLE(1);  // cell states,  [bS x inSize x time]

  // [bS, inSize, time] is the contract; the body read sizeAt(0), sizeAt(1) and sizeAt(2) of whatever rank it was given.
  REQUIRE_TRUE(x->rankOf() == 3, 0,
               "SRU operation: wrong rank of the input array, expected is 3 [bS x inSize x time], but got %i instead !",
               x->rankOf());

  const int rank = x->rankOf();  // = 3
  const auto bS = x->sizeAt(0);
  const auto inSize = x->sizeAt(1);
  const auto time = x->sizeAt(2);

  // input shapes validation
  REQUIRE_TRUE(w->rankOf() == rank - 1, 0,
               "SRU operation: wrong rank of weights array, expected is %i, but got %i instead !", rank - 1,
               w->rankOf());
  REQUIRE_TRUE(b->rankOf() == 1, 0, "SRU operation: wrong rank of biases  array, expected is %i, but got %i instead !",
               1, b->rankOf());
  REQUIRE_TRUE(c0->rankOf() == rank - 1, 0,
               "SRU operation: wrong rank of initial state array, expected is %i, but got %i instead !", rank - 1,
               c0->rankOf());
  if (mask)
  REQUIRE_TRUE(mask->rankOf() == rank - 1, 0,
               "SRU operation: wrong rank of mask array, expected is %i, but got %i instead !", rank - 1,
               mask->rankOf());

  const std::vector<LongType> wCorrectShape = {3 * inSize, inSize};
  const std::vector<LongType> bCorrectShape = {2 * inSize};
  const std::vector<LongType> c0CorrectShape = {bS, inSize};

  REQUIRE_TRUE(w->isSameShape(wCorrectShape), 0,
               "SRU operation: wrong shape of weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(wCorrectShape).c_str(), ShapeUtils::shapeAsString(w).c_str());
  REQUIRE_TRUE(b->isSameShape(bCorrectShape), 0,
               "SRU operation: wrong shape of biases  array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(bCorrectShape).c_str(), ShapeUtils::shapeAsString(b).c_str());
  REQUIRE_TRUE(c0->isSameShape(c0CorrectShape), 0,
               "SRU operation: wrong shape of initial state array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(c0CorrectShape).c_str(), ShapeUtils::shapeAsString(c0).c_str());
  if (mask)
  REQUIRE_TRUE(mask->isSameShape(c0CorrectShape), 0,
               "SRU operation: wrong shape of mask array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(c0CorrectShape).c_str(), ShapeUtils::shapeAsString(mask).c_str());

  // x, the weights, the biases, the initial state and the mask are value inputs and the descriptor admits any type for
  // each, so they need not share one type. The recurrence runs in one floating type, the one the shape function gives
  // the outputs: the widest floating type among them, FLOAT32 when none is floating. An input of another type is
  // converted to it (so an integer x is not truncated by a floating mask) and an output of another type is computed in
  // it and then converted, instead of being rejected; the inputs are left as they were.
  std::vector<DataType> valueTypes = {x->dataType(), w->dataType(), b->dataType(), c0->dataType()};
  if (mask) valueTypes.push_back(mask->dataType());
  helpers::ValueInputStage stage(helpers::valueInputJoinType(valueTypes), block.launchContext());
  NDArray* xIn = stage.input(x);
  NDArray* maskIn = stage.input(mask);
  NDArray* hResult = stage.output(h);
  NDArray* cResult = stage.output(c);

  //  xm = x * mask
  auto xm = xIn;
  if (maskIn) {
    xm = new NDArray(xIn->shapeInfo(), false, block.launchContext());
    std::vector<LongType> dims = {0, 1};
    xIn->applyBroadcast(broadcast::Multiply, &dims, maskIn, xm);
  }

  // time loop
  helpers::sruTimeLoop(block.launchContext(), xm, stage.input(c0), stage.input(w), stage.input(b), hResult, cResult);

  // xm is read by the time loop's kernels asynchronously: retired behind them, as the stage's temporaries are
  if (maskIn) MmulHelper::deleteTemporary(xm);
  stage.commit();

  return Status::OK;
}

DECLARE_TYPES(sru) {
  // FP8 operands compute in FLOAT32 and round once (ADR-0166): the helper selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING); getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS}); }

DECLARE_SHAPE_FN(sru) {
  auto xShapeInfo = inputShape->at(0);   // X, input 3d tensor [bS x inSize x time], time - number of time steps, bS -
  // batch size, inSize - number of features
  auto wShapeInfo = inputShape->at(1);   // W, 2d tensor of weights [3*inSize x inSize]
  auto bShapeInfo = inputShape->at(2);   // B, row of biases with twice length [2*inSize]
  auto c0ShapeInfo = inputShape->at(3);  // C_{0}, 2d tensor of initial state [bS x inSize] at time t=0
  auto maskShapeInfo =
      block.width() > 4 ? inputShape->at(4) : nullptr;  // optional,  2d tensor of dropout mask [bS x inSize]

  REQUIRE_TRUE(xShapeInfo[0] == 3, 0,
               "SRU operation: wrong rank of the input array, expected is 3 [bS x inSize x time], but got %i instead !",
               static_cast<int>(xShapeInfo[0]));

  const int rank = xShapeInfo[0];  // = 3
  const int bS = xShapeInfo[1];
  const int inSize = xShapeInfo[2];
  const int time = xShapeInfo[3];

  // input shapes validation
  REQUIRE_TRUE(wShapeInfo[0] == rank - 1, 0,
               "SRU operation: wrong rank of weights array, expected is %i, but got %i instead !", rank - 1,
               wShapeInfo[0]);
  REQUIRE_TRUE(bShapeInfo[0] == 1, 0,
               "SRU operation: wrong rank of biases  array, expected is %i, but got %i instead !", 1, bShapeInfo[0]);
  REQUIRE_TRUE(c0ShapeInfo[0] == rank - 1, 0,
               "SRU operation: wrong rank of initial state array, expected is %i, but got %i instead !", rank - 1,
               c0ShapeInfo[0]);
  if (maskShapeInfo)
  REQUIRE_TRUE(maskShapeInfo[0] == rank - 1, 0,
               "SRU operation: wrong rank of mask array, expected is %i, but got %i instead !", rank - 1,
               maskShapeInfo[0]);

  const std::vector<LongType> wCorrectShape = {3 * inSize, inSize};
  const std::vector<LongType> bCorrectShape = {2 * inSize};
  const std::vector<LongType> c0CorrectShape = {bS, inSize};

  REQUIRE_TRUE(ShapeUtils::areShapesEqual(wShapeInfo, wCorrectShape), 0,
               "SRU operation: wrong shape of weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(wCorrectShape).c_str(), ShapeUtils::shapeAsString(wShapeInfo).c_str());
  REQUIRE_TRUE(ShapeUtils::areShapesEqual(bShapeInfo, bCorrectShape), 0,
               "SRU operation: wrong shape of biases  array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(bCorrectShape).c_str(), ShapeUtils::shapeAsString(bShapeInfo).c_str());
  REQUIRE_TRUE(ShapeUtils::areShapesEqual(c0ShapeInfo, c0CorrectShape), 0,
               "SRU operation: wrong shape of initial state array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(c0CorrectShape).c_str(), ShapeUtils::shapeAsString(c0ShapeInfo).c_str());
  if (maskShapeInfo)
  REQUIRE_TRUE(ShapeUtils::areShapesEqual(maskShapeInfo, c0CorrectShape), 0,
               "SRU operation: wrong shape of mask array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(c0CorrectShape).c_str(), ShapeUtils::shapeAsString(maskShapeInfo).c_str());

  LongType * newShapeInfo1 = nullptr;
  ALLOCATE(newShapeInfo1, block.getWorkspace(), shape::shapeInfoLength(rank), sd::LongType);  // [bS x inSize x time]

  newShapeInfo1[0] = rank;
  newShapeInfo1[1] = bS;
  newShapeInfo1[2] = inSize;
  newShapeInfo1[3] = time;

  // x, the weights, the biases, the initial state and the mask admit ANY type while the outputs are floats: the join of
  // their floating types, FLOAT32 when none is floating (the type the body computes in)
  std::vector<DataType> valueTypes = {ArrayOptions::dataType(xShapeInfo), ArrayOptions::dataType(wShapeInfo),
                                      ArrayOptions::dataType(bShapeInfo), ArrayOptions::dataType(c0ShapeInfo)};
  if (maskShapeInfo) valueTypes.push_back(ArrayOptions::dataType(maskShapeInfo));
  const DataType outType = helpers::valueInputJoinType(valueTypes);
  ShapeUtils::updateStridesAndType(newShapeInfo1, outType, shape::order(xShapeInfo));
  auto result = ConstantShapeHelper::getInstance().bufferForShapeInfo(newShapeInfo1)->primary();
  RELEASE(newShapeInfo1, block.getWorkspace());
  return SHAPELIST(result, result);
}
#endif  // NOT_EXCLUDED(OP_sru)

#if NOT_EXCLUDED(OP_sru_bp)
//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(sru_bp, 7, 4, true, 0, 0) {
  auto x = INPUT_VARIABLE(0);
  // X, input 3d tensor [bS x K x N], N - number of time steps, bS - batch size, K - number of features
  auto w = INPUT_VARIABLE(1);         // W, 2d tensor of weights [3K x K]
  auto b = INPUT_VARIABLE(2);         // B, row of biases with twice length [1 x 2*K]
  auto c0 = INPUT_VARIABLE(3);        // C_{0}, 2d tensor of initial state [bS x K] at time t=0
  auto c = INPUT_VARIABLE(4);         // C, [bS x K x N]
  auto inGradCt = INPUT_VARIABLE(5);  // [bS x K] (last time step only) or [bS x K x N] (full per-timestep cotangent of c)
  auto inGradH = INPUT_VARIABLE(6);   // [bS x K x N]
  NDArray* mask = nullptr;            // optional,  2d tensor of dropout mask [bS x K]

  bool applyMask = false;
  if (block.width() > 7) {
    mask = INPUT_VARIABLE(7);
    applyMask = true;
  }
  // Widen only (widened_gradient_operands.h): a floating x types every gradient and the call computes on its operands
  // as given, as before; for an integer or bool x every gradient has sru's compute type (valueInputJoinType, the shape
  // function) and each non-floating operand is converted to it.
  const std::vector<NDArray*> given = {x, w, b, c0, c, inGradCt, inGradH, mask};
  helpers::WidenedGradientOperands operands(helpers::valueInputJoinType(helpers::valueTypesOf(given)), given,
                                            !x->isR(), block.launchContext());
  // A floating x with operands of other floating types (a HALF x with FLOAT weights) still reaches the body in several
  // types, while its pairwise and same-type transforms need one storage. The body computes in the operands' join
  // (valueInputJoinType, which the gradients' type never exceeds), so no operand narrows; each gradient of another
  // type rounds into its own type once, at commit. Every gradient below is fully written (assign, mmul, reductions).
  helpers::ValueInputStage stage(helpers::valueInputJoinType(helpers::valueTypesOf(given)), block.launchContext());
  x = stage.input(operands[0]);
  w = stage.input(operands[1]);
  b = stage.input(operands[2]);
  c0 = stage.input(operands[3]);
  c = stage.input(operands[4]);
  inGradCt = stage.input(operands[5]);
  inGradH = stage.input(operands[6]);
  mask = stage.input(operands[7]);

  auto gradX = stage.output(OUTPUT_VARIABLE(0));     // [bS x K x N]
  auto gradW = stage.output(OUTPUT_VARIABLE(1));     // [3K x K]
  auto gradB = stage.output(OUTPUT_VARIABLE(2));     // [2K]
  auto gradInit = stage.output(OUTPUT_VARIABLE(3));  // [bS x K]

  const int bS = x->shapeOf()[0];
  const int K = x->shapeOf()[1];
  const int N = x->shapeOf()[2];  // N - number of time steps

  // Input shapes validation mirroring sru's forward checks. sru_bp previously had none of
  // these, which is how a rank-2 bias slice ({0,0,0,K}) on a rank-1 bias silently produced
  // garbage instead of failing fast: see the bF/bR fix below.
  const std::vector<LongType> wCorrectShape = {3 * K, K};
  const std::vector<LongType> bCorrectShape = {2 * K};
  const std::vector<LongType> c0CorrectShape = {bS, K};
  const std::vector<LongType> cCorrectShape = {bS, K, N};
  const std::vector<LongType> gradCtCorrectShape = {bS, K};
  const std::vector<LongType> gradCtSeqCorrectShape = {bS, K, N};
  const std::vector<LongType> gradHCorrectShape = {bS, K, N};

  // inGradCt carries the cotangent of the SRU's cell-state output c. Historically this op only
  // ever received the cotangent of the LAST time step (rank 2, [bS x K]): any graph that consumed
  // c at an interior time step had its cotangent silently dropped before it ever reached here.
  // inGradCt may now additionally be rank 3 [bS x K x N], carrying the full per-timestep
  // cotangent of c so interior-timestep consumers are handled correctly -- see the
  // fullSeqGradCt accumulation in the reverse-time loop below.
  const bool fullSeqGradCt = inGradCt->rankOf() == 3;

  REQUIRE_TRUE(w->rankOf() == 2, 0,
               "SRU_BP operation: wrong rank of weights array, expected is %i, but got %i instead !", 2,
               w->rankOf());
  REQUIRE_TRUE(w->isSameShape(wCorrectShape), 0,
               "SRU_BP operation: wrong shape of weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(wCorrectShape).c_str(), ShapeUtils::shapeAsString(w).c_str());
  REQUIRE_TRUE(b->rankOf() == 1, 0,
               "SRU_BP operation: wrong rank of biases array, expected is %i, but got %i instead !", 1,
               b->rankOf());
  REQUIRE_TRUE(b->isSameShape(bCorrectShape), 0,
               "SRU_BP operation: wrong shape of biases array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(bCorrectShape).c_str(), ShapeUtils::shapeAsString(b).c_str());
  REQUIRE_TRUE(c0->isSameShape(c0CorrectShape), 0,
               "SRU_BP operation: wrong shape of initial state array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(c0CorrectShape).c_str(), ShapeUtils::shapeAsString(c0).c_str());
  REQUIRE_TRUE(c->isSameShape(cCorrectShape), 0,
               "SRU_BP operation: wrong shape of cell state array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(cCorrectShape).c_str(), ShapeUtils::shapeAsString(c).c_str());
  REQUIRE_TRUE(inGradCt->rankOf() == 2 || inGradCt->rankOf() == 3, 0,
               "SRU_BP operation: wrong rank of inGradCt array, expected is %i (last time step only) or %i "
               "(full per-timestep cotangent of c), but got %i instead !",
               2, 3, inGradCt->rankOf());
  REQUIRE_TRUE(!fullSeqGradCt || inGradCt->isSameShape(gradCtSeqCorrectShape), 0,
               "SRU_BP operation: wrong shape of rank-3 inGradCt array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(gradCtSeqCorrectShape).c_str(), ShapeUtils::shapeAsString(inGradCt).c_str());
  REQUIRE_TRUE(fullSeqGradCt || inGradCt->isSameShape(gradCtCorrectShape), 0,
               "SRU_BP operation: wrong shape of rank-2 inGradCt array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(gradCtCorrectShape).c_str(), ShapeUtils::shapeAsString(inGradCt).c_str());
  REQUIRE_TRUE(inGradH->isSameShape(gradHCorrectShape), 0,
               "SRU_BP operation: wrong shape of inGradH array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(gradHCorrectShape).c_str(), ShapeUtils::shapeAsString(inGradH).c_str());
  if (mask)
  REQUIRE_TRUE(mask->isSameShape(c0CorrectShape), 0,
               "SRU_BP operation: wrong shape of mask array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(c0CorrectShape).c_str(), ShapeUtils::shapeAsString(mask).c_str());

  std::vector<sd::LongType> gradBiasShape = {bS, 2 * K, N};
  std::vector<sd::LongType> gradUShape = {bS, 3 * K, N};
  std::vector<sd::LongType> gradHXShape = {bS, K, N};
  std::vector<sd::LongType> gctShape = {bS, K};
  std::vector<sd::LongType> gradTanhShape = {bS, K};
  std::vector<sd::LongType> gradCtShape = {bS, K};
  std::vector<sd::LongType> ftMinusShape = {bS, K};
  std::vector<sd::LongType> rtMinusShape = {bS, K};
  std::vector<sd::LongType> temp1Shape = {bS, K};
  std::vector<sd::LongType> temp2Shape = {bS, K};

  // Internal temporaries stay C-ordered so multi-axis reductions (e.g. gradBias over {0, 2}) follow the logical C
  // index order regardless of whether the caller laid x/c/c0 out in C or F order.
  auto gradBias = NDArrayFactory::create_('c', gradBiasShape, gradX->dataType(), block.launchContext());
  auto gradU = NDArrayFactory::create_('c', gradUShape, gradX->dataType(), block.launchContext());
  auto gradHX = NDArrayFactory::create_('c', gradHXShape, gradX->dataType(), block.launchContext());
  auto gct = NDArrayFactory::create_('c', gctShape, gradX->dataType(), block.launchContext());
  auto gradTanh = NDArrayFactory::create_('c', gradTanhShape, gradX->dataType(), block.launchContext());
  auto gradCt = NDArrayFactory::create_('c', gradCtShape, gradX->dataType(), block.launchContext());
  auto ftMinus = NDArrayFactory::create_('c', ftMinusShape, gradX->dataType(), block.launchContext());
  auto rtMinus = NDArrayFactory::create_('c', rtMinusShape, gradX->dataType(), block.launchContext());
  auto temp1 = NDArrayFactory::create_('c', temp1Shape, gradX->dataType(), block.launchContext());
  auto temp2 = NDArrayFactory::create_('c', temp2Shape, gradX->dataType(), block.launchContext());

  // Ops must not mutate their inputs: DSP shares input buffers/views across replays, and the
  // Java-level caller still owns x/inGradCt after this call returns. The previous implementation
  // multiplied the mask into x in place and later permuted x in place (both visible to the
  // caller afterwards), and ran its reverse-time accumulation directly on top of the inGradCt
  // input. All three now operate on owned temporaries instead.
  // dup() already returns a freshly allocated, fully-copied NDArray*. Wrapping it in
  // new NDArray(ptr) would select the explicit NDArray(NDArray *other, ...) ctor
  // (NDArray.h:385), which allocates ANOTHER new array matching other's shape but does
  // NOT copy other's elements -- leaving xWork/gradCtRunning uninitialized garbage while
  // leaking the dup() result. Use the dup() pointer directly.
  auto xWork = x->dup('c');
  // gradCtRunning accumulates the backward-flowing cotangent of the cell state, dL/dc_t, as the
  // reverse-time loop below proceeds. Rank-2 inGradCt (legacy last-step-only contract): seed it
  // with inGradCt up front, exactly as before -- the loop adds nothing further to it from
  // inGradCt. Rank-3 inGradCt (full per-timestep contract): start the accumulator at zero and
  // fold in each time step's own external slice, inGradCt[:,:,t], inside the loop instead.
  NDArray* gradCtRunning = nullptr;
  if (fullSeqGradCt) {
    gradCtRunning = NDArrayFactory::create_('c', gctShape, gradX->dataType(), block.launchContext());
    gradCtRunning->nullify();
  } else {
    gradCtRunning = inGradCt->dup('c');
  }

  std::vector<LongType> axes = {0, 1};
  //  xWork = x * mask
  if (applyMask) xWork->applyBroadcast(broadcast::Multiply, &axes, mask, xWork);  // apply mask
  // multiplication matrix wi = matmul(w,xWork), U = W*Xmasked
  auto wi = MmulHelper::mmul(w, xWork, nullptr, 1., 0.);  // U [bS x 3K x N]

  auto wiZ = (*wi)({0, 0, 0, K, 0, 0}, true);                // [bS x K x N]
  auto wiF = (*wi)({0, 0, K, 2 * K, 0, 0}, true);            // forget gate [bS x K x N]
  auto wiR = (*wi)({0, 0, 2 * K, 3 * K, 0, 0}, true);        // reset gate [bS x K x N]
  // b is rank 1 [2K] (validated above), so its slice index must be a single (start,end) pair,
  // not the rank-2-style 4-element spec used here before. The old 4-element spec on a rank-1
  // source read past the intended K-length window, handing addRowVector a mis-shaped row and
  // crashing with "Number of columns" != "Row length".
  auto bF = (*b)({0, K}, true);                              // biases for forget gate [K]
  auto bR = (*b)({K, 2 * K}, true);                          // biases for reset gate [K]
  auto gradBF = (*gradBias)({0, 0, 0, K, 0, 0}, true);       // [bS x K x N]
  auto gradBR = (*gradBias)({0, 0, K, 2 * K, 0, 0}, true);   // [bS x K x N]
  auto gradUZ = (*gradU)({0, 0, 0, K, 0, 0}, true);          // [bS x K x N]
  auto gradUF = (*gradU)({0, 0, K, 2 * K, 0, 0}, true);      // [bS x K x N]
  auto gradUR = (*gradU)({0, 0, 2 * K, 3 * K, 0, 0}, true);  // [bS x K x N]

  NDArray* ct_1 = nullptr;

  std::vector<LongType> idx = {0, 0, 0, 0, 0, 0};

  for (int t = N - 1; t >= 0; --t) {
    // initialization
    idx[4] = t;
    idx[5] = t + 1;
    auto xt = (*xWork)(idx);           // [bS x K x N] -> [bS x K x 1] -> [bS x K]
    auto zt = (*wiZ)(idx);               // [bS x K x N] -> [bS x K x 1] -> [bS x K]
    auto ft = (*wiF)(idx);               // [bS x K x N] -> [bS x K x 1] -> [bS x K]
    auto rt = (*wiR)(idx);               // [bS x K x N] -> [bS x K x 1] -> [bS x K]
    auto ct = (*c)(idx);              // [bS x K x N] -> [bS x K x 1] -> [bS x K]
    auto inGradHt = (*inGradH)(idx);  // [bS x K x N] -> [bS x K x 1] -> [bS x K]

    // Rank-3 inGradCt: fold this time step's own external cotangent of c into the running
    // backward cell-state gradient before it is used below. Rank-2 inGradCt (legacy contract)
    // already seeded gradCtRunning once, before the loop, and contributes nothing further here.
    if (fullSeqGradCt) {
      auto inGradCtT = (*inGradCt)(idx);  // [bS x K x N] -> [bS x K x 1] -> [bS x K]
      gradCtRunning->applyPairwiseTransform(pairwise::Add, inGradCtT, gradCtRunning);
      delete inGradCtT;
    }

    auto gradBRt = (*gradBR)(idx);       // [bS x K x N] -> [bS x K x 1] -> [bS x K]
    auto gradBFt = (*gradBF)(idx);       // [bS x K x N] -> [bS x K x 1] -> [bS x K]
    auto gradHXt = (*gradHX)(idx);    // [bS x K x N] -> [bS x K x 1] -> [bS x K]
    auto gradUZt = (*gradUZ)(idx);       // [bS x K x N] -> [bS x K x 1] -> [bS x K]
    auto gradUFt = (*gradUF)(idx);       // [bS x K x N] -> [bS x K x 1] -> [bS x K]
    auto gradURt = (*gradUR)(idx);       // [bS x K x N] -> [bS x K x 1] -> [bS x K]



    if (t != 0) {
      idx[4] = t - 1;
      idx[5] = t;
      // operator()(idx) already returns a view NDArray* over c's buffer; take ownership
      // of it directly. Wrapping it in `new NDArray(...)` would allocate independent
      // uninitialized storage instead of viewing c_{t-1}, corrupting the backward pass.
      ct_1 = (*c)(idx);  // previous c_{t-1}
    } else
      ct_1 = c0;

    ///////////////// forward
    // ft = sigmoid(ft + bf), rt = sigmoid(rt + bR)
    ft->addRowVector(bF, ft);
    rt->addRowVector(bR, rt);
    ft->applyTransform(transform::Sigmoid, ft);
    rt->applyTransform(transform::Sigmoid, rt);

    ct->applyTransform(transform::Tanh, gct);
    // ftMinus = 1-ft,  rtMinus = 1-rt
    ft->applyTransform(transform::OneMinus, ftMinus);
    rt->applyTransform(transform::OneMinus, rtMinus);

    ///////////////// backward
    // bR, *grad_brt_ptr = inGradHt * (g_ct - xt) * (1.0f - rt) * rt;
    gct->applyPairwiseTransform(pairwise::Subtract, xt, temp1);      // temp1 = (g_ct - xt)
    rtMinus->applyPairwiseTransform(pairwise::Multiply, rt, temp2);  // temp2 = (1.0f - rt) * rt;
    temp1->applyPairwiseTransform(pairwise::Multiply, temp2);        // temp1 = (g_ct - xt) * (1.0f - rt) * rt;
    inGradHt->applyPairwiseTransform(pairwise::Multiply, temp1,
                                    gradBRt);  // = inGradHt * (g_ct - xt) * (1.0f - rt) * rt;

    // bF gradient, tanh activation:
    // gradTanh = (1.0f - g_ct * g_ct);
    gct->applyPairwiseTransform(pairwise::Multiply, gct, gradTanh);  // gradTanh = g_ct * g_ct
    gradTanh->applyTransform(transform::OneMinus, gradTanh);          // gradTanh = (1.0f - g_ct * g_ct)
    // gradCt  = inGradHt * rt * gradTanh
    rt->applyPairwiseTransform(pairwise::Multiply, gradTanh, gradCt);      // gradCt = rt * gradTanh
    inGradHt->applyPairwiseTransform(pairwise::Multiply, gradCt, gradCt);  // gradCt = inGradHt * rt * gradTanh
    // gradBFt = (gradCt + gradCtRunning) * (ct_1 - zt) * (1 - ft) * ft;
    gradCt->applyPairwiseTransform(pairwise::Add, gradCtRunning, temp1);     // temp1 = (gradCt + gradCtRunning)
    ct_1->applyPairwiseTransform(pairwise::Subtract, zt, temp2);         // temp2 = (ct_1 - zt)
    temp1->applyPairwiseTransform(pairwise::Multiply, ftMinus, temp1);  // temp1 = (gradCt + gradCtRunning)*(1-ft)
    temp1->applyPairwiseTransform(pairwise::Multiply, ft, temp1);        // temp1 = (gradCt + gradCtRunning)*(1-ft)*ft
    temp1->applyPairwiseTransform(pairwise::Multiply, temp2,
                                  gradBFt);  // gradBFt = (gradCt + gradCtRunning) * (ct_1 - zt) * (1 - ft) * ft;

    // x_t (highway connection), gradHXt = inGradHt * (1.0f - rt);
    inGradHt->applyPairwiseTransform(pairwise::Multiply, rtMinus, gradHXt);

    // U_t, gradUZt = (inGradHt * rt * grad_tanh + gradCtRunning) * (1.0f - ft);
    rt->applyPairwiseTransform(pairwise::Multiply, gradTanh, temp1);     // temp1 = rt * grad_tanh
    inGradHt->applyPairwiseTransform(pairwise::Multiply, temp1,temp1);  // temp1 = inGradHt * rt * grad_tanh
    temp1->applyPairwiseTransform(pairwise::Add, gradCtRunning, temp1);  // temp1 = inGradHt * rt * grad_tanh + gradCtRunning
    temp1->applyPairwiseTransform(pairwise::Multiply, ftMinus,
                                  gradUZt);  // gradUZt = (inGradHt * rt * grad_tanh + gradCtRunning) * (1.0f - ft);
    gradUFt->assign(gradBFt);
    gradURt->assign(gradBRt);

    // c_{t-1}, gradCtRunning = (gradCt + gradCtRunning) * ft;
    gradCt->applyPairwiseTransform(pairwise::Add, gradCtRunning, temp1);  // temp1 = (gradCt + gradCtRunning)
    temp1->applyPairwiseTransform(pairwise::Multiply, ft, gradCtRunning);  // gradCtRunning = (gradCt + gradCtRunning) * ft;

    if (t != 0) delete ct_1;

    delete xt;
    delete zt;
    delete ft;
    delete rt;
    delete ct;
    delete inGradHt;
    delete gradBRt;
    delete gradBFt;
    delete gradHXt;
    delete gradUZt;
    delete gradUFt;
    delete gradURt;
  }

  // gradInit
  gradInit->assign(gradCtRunning);

  // gradX
  auto weightsT = w->transpose();                                                    // [K x 3K]
  MmulHelper::mmul(weightsT, gradU, gradX, 1., 0.);                                 // [bS x K x N]
  gradX->applyPairwiseTransform(pairwise::Add, gradHX, gradX);
  std::vector<LongType> axes3 = {0, 1};
  // + grad_highway_x
  if (applyMask) gradX->applyBroadcast(broadcast::Multiply, &axes3, mask, gradX);  // apply mask

  // gradB [2K]: gradB is parameter-shaped (summed over batch bS and time N), so it can be
  // reduced directly into the output with no reshape/leak detour. The previous code pushed
  // the {0,2} reduction axes onto the wrong vector (`axes`, already consumed by the mask
  // multiply above) while leaving the vector actually passed to reduceAlongDimension
  // (`axes2`) empty, which silently produced a meaningless reduction.
  std::vector<LongType> axes2 = {0, 2};
  gradBias->reduceAlongDimension(reduce::Sum, gradB, &axes2);  // [2K]

  // gradW [3K x K]: parameter-shaped (summed over batch bS), matching w's own shape. The
  // batched [bS x 3K x K] product is computed into a temporary and reduced over bS, instead
  // of writing the un-reduced batched result into gradW as before.
  xWork->permutei({0, 2, 1}, false, false);  // [bS x N x K] -- xWork is an owned temporary, so
                                              // this permute is not visible to the caller's x.
  std::vector<sd::LongType> gradWBatchedShape = {bS, 3 * K, K};
  auto gradWBatched =
      NDArrayFactory::create_('c', gradWBatchedShape, gradX->dataType(), block.launchContext());
  MmulHelper::mmul(gradU, xWork, gradWBatched, 1., 0.);  // [bS x 3K x K]
  std::vector<LongType> gradWAxes = {0};
  gradWBatched->reduceAlongDimension(reduce::Sum, gradW, &gradWAxes);  // [3K x K]

  // The slices (wiZ.. gradUR, bF/bR) and the transposed weights are views: deleting one releases the view object
  // only, never the storage of the array it was cut from, so they take the plain delete.
  delete wiZ;
  delete wiF;
  delete wiR;
  delete bF;
  delete bR;
  delete gradBF;
  delete gradBR;
  delete gradUZ;
  delete gradUF;
  delete gradUR;
  delete weightsT;

  // Everything below owns its storage, and the reductions / matmuls / pairwise ops enqueued above are still
  // reading it asynchronously on the op's stream. A plain delete would hand that storage back to the pool right
  // away; MmulHelper::deleteTemporary retires it on the op's stream (and is a plain delete on CPU).
  MmulHelper::deleteTemporary(gradWBatched);
  MmulHelper::deleteTemporary(gct);
  MmulHelper::deleteTemporary(gradU);
  MmulHelper::deleteTemporary(gradHX);
  MmulHelper::deleteTemporary(temp1);
  MmulHelper::deleteTemporary(temp2);
  MmulHelper::deleteTemporary(gradCt);
  MmulHelper::deleteTemporary(wi);
  MmulHelper::deleteTemporary(gradTanh);
  MmulHelper::deleteTemporary(ftMinus);
  MmulHelper::deleteTemporary(rtMinus);
  MmulHelper::deleteTemporary(gradBias);
  MmulHelper::deleteTemporary(xWork);
  MmulHelper::deleteTemporary(gradCtRunning);
  stage.commit();
  return Status::OK;
}

DECLARE_TYPES(sru_bp) {
  // FP8 operands compute in FLOAT32 and round once (ADR-0166): the helper selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_BACKWARD);
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING | (OP_TRAIT_BACKWARD));
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
}

DECLARE_SHAPE_FN(sru_bp) {
  auto inShape = inputShape->at(0);  // [bS x inSize x time]
  auto bS = inShape[1];
  auto inSize = inShape[2];
  auto time = inShape[3];
  char order = (char)(inShape[9]);

  // gradW and gradB are parameter-shaped (summed over batch bS in the implementation below),
  // matching w's [3*inSize x inSize] and b's [2*inSize] shapes exactly -- not batched copies
  // of them. gradX and gradInit already matched their parameters (x, c0) and are unchanged.
  // Widen only (widened_gradient_operands.h): every gradient has x's type, as before, when it is floating; for an
  // integer or bool x, sru's compute type, valueInputJoinType over the operands (the type sru's forward gives h and c;
  // FLOAT32 when none is floating), to which the body converts the non-floating operands.
  std::vector<DataType> valueTypes;
  for (int i = 0; i < static_cast<int>(inputShape->size()); i++)
    valueTypes.push_back(ArrayOptions::dataType(inputShape->at(i)));
  const DataType gradientType =
      helpers::widenedGradientType(ArrayOptions::dataType(inShape), helpers::valueInputJoinType(valueTypes));
  auto ret = SHAPELIST(
      ConstantShapeHelper::getInstance().bufferForShapeInfo(gradientType, order,
                                                            std::vector<sd::LongType>{bS, inSize, time})->primary(),
      ConstantShapeHelper::getInstance().bufferForShapeInfo(gradientType, order,
                                                            std::vector<sd::LongType>{3 * inSize, inSize})->primary(),
      ConstantShapeHelper::getInstance().bufferForShapeInfo(gradientType, order,
                                                            std::vector<sd::LongType>{2 * inSize})->primary(),
      ConstantShapeHelper::getInstance().bufferForShapeInfo(gradientType, order,
                                                            std::vector<sd::LongType>{bS, inSize})->primary()
  );
  return ret;
}
#endif  // NOT_EXCLUDED(OP_sru_bp)

#if NOT_EXCLUDED(OP_sru_bi)
//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(sru_bi, 4, 2, true, 0, 0) {
  auto x = INPUT_VARIABLE(0);   // X, input 3d tensor [time x bS x 2*inSize], time - number of time steps, bS - batch
  // size, inSize - number of features
  auto w = INPUT_VARIABLE(1);   // W, 2d tensor of weights [2*inSize x 6*inSize]
  auto b = INPUT_VARIABLE(2);   // B, row of biases with twice length [1 x 4*inSize]
  auto c0 = INPUT_VARIABLE(3);  // C_{0}, 2d tensor of initial state [bS x 2*inSize] at time t=0
  NDArray* mask =
      block.width() > 4 ? INPUT_VARIABLE(4) : nullptr;  // optional, 2d tensor of dropout mask [bS x 2*inSize]

  auto ht = OUTPUT_VARIABLE(0);  // h_t, [time x bS x 2*inSize]
  auto ct = OUTPUT_VARIABLE(1);  // c_t, [time x bS x 2*inSize]

  // input shapes validation
  const int rank = x->rankOf();
  REQUIRE_TRUE(rank == 3, 0, "SRU_BI operation: wrong rank of input array, expected is 3, but got %i instead !", rank);
  const LongType bS = x->sizeAt(1);
  REQUIRE_TRUE(x->sizeAt(2) % 2 == 0, 0, "SRU_BI: the feature dimension must be even");
  const LongType inSize = x->sizeAt(2) / 2;
  REQUIRE_TRUE(w->rankOf() == rank - 1, 0,
               "SRU_BI operation: wrong rank of weights array, expected is %i, but got %i instead !", rank - 1,
               w->rankOf());
  REQUIRE_TRUE(b->rankOf() == 1, 0, "SRU_BI operation: wrong rank of biases array, expected is 1, but got %i instead !",
               b->rankOf());
  REQUIRE_TRUE(c0->rankOf() == rank - 1, 0,
               "SRU_BI operation: wrong rank of initial state array, expected is %i, but got %i instead !", rank - 1,
               c0->rankOf());
  if (mask)
  REQUIRE_TRUE(mask->rankOf() == rank - 1, 0,
               "SRU_BI operation: wrong rank of mask array, expected is %i, but got %i instead !", rank - 1,
               mask->rankOf());

  const std::vector<LongType> wCorrectShape = {2 * inSize, 6 * inSize};
  const std::vector<LongType> bCorrectShape = {4 * inSize};
  const std::vector<LongType> c0CorrectShape = {bS, 2 * inSize};

  REQUIRE_TRUE(w->isSameShape(wCorrectShape), 0,
               "SRU_BI operation: wrong shape of weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(wCorrectShape).c_str(), ShapeUtils::shapeAsString(w).c_str());
  REQUIRE_TRUE(b->isSameShape(bCorrectShape), 0,
               "SRU_BI operation: wrong shape of biases array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(bCorrectShape).c_str(), ShapeUtils::shapeAsString(b).c_str());
  REQUIRE_TRUE(c0->isSameShape(c0CorrectShape), 0,
               "SRU_BI operation: wrong shape of initial state array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(c0CorrectShape).c_str(), ShapeUtils::shapeAsString(c0).c_str());
  if (mask)
  REQUIRE_TRUE(mask->isSameShape(c0CorrectShape), 0,
               "SRU_BI operation: wrong shape of mask array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(c0CorrectShape).c_str(), ShapeUtils::shapeAsString(mask).c_str());

  // the helpers read every array as the type of the input
  REQUIRE_TRUE(w->dataType() == x->dataType() && b->dataType() == x->dataType() && c0->dataType() == x->dataType() &&
                   (mask == nullptr || mask->dataType() == x->dataType()),
               0, "SRU_BI operation: the weights, biases, initial state and mask must have the data type of the input, %s !",
               DataTypeUtils::asString(x->dataType()).c_str());

  helpers::sruBI(block.launchContext(), x, w, b, c0, mask, ht, ct);

  return Status::OK;
}

DECLARE_TYPES(sru_bi) {
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS})->setAllowedOutputTypes({ALL_FLOATS})->setSameMode(true);
}

DECLARE_SHAPE_FN(sru_bi) {
  auto xShapeInfo = inputShape->at(0);  // [time x bS x 2K ]
  auto wShapeInfo = inputShape->at(1);
  auto bShapeInfo = inputShape->at(2);
  auto c0ShapeInfo = inputShape->at(3);
  auto maskShapeInfo =
      block.width() > 4 ? inputShape->at(4) : nullptr;  // optional,  2d tensor of dropout mask [bS x inSize]

  const int rank = xShapeInfo[0];
  REQUIRE_TRUE(rank == 3, 0, "SRU_BI operation: wrong rank of input array, expected is 3, but got %i instead !", rank);
  const LongType time = xShapeInfo[1];
  const LongType bS = xShapeInfo[2];
  REQUIRE_TRUE(xShapeInfo[3] % 2 == 0, 0, "SRU_BI: the feature dimension must be even");
  const LongType inSize = xShapeInfo[3] / 2;

  // input shapes validation
  REQUIRE_TRUE(wShapeInfo[0] == rank - 1, 0,
               "SRU_BI operation: wrong rank of weights array, expected is %i, but got %i instead !", rank - 1,
               wShapeInfo[0]);
  REQUIRE_TRUE(bShapeInfo[0] == 1, 0,
               "SRU_BI operation: wrong rank of biases  array, expected is 1, but got %i instead !", bShapeInfo[0]);
  REQUIRE_TRUE(c0ShapeInfo[0] == rank - 1, 0,
               "SRU_BI operation: wrong rank of initial state array, expected is %i, but got %i instead !", rank - 1,
               c0ShapeInfo[0]);
  if (maskShapeInfo)
  REQUIRE_TRUE(maskShapeInfo[0] == rank - 1, 0,
               "SRU_BI operation: wrong rank of mask array, expected is %i, but got %i instead !", rank - 1,
               maskShapeInfo[0]);

  const std::vector<LongType> wCorrectShape = {2 * inSize, 6 * inSize};
  const std::vector<LongType> bCorrectShape = {4 * inSize};
  const std::vector<LongType> c0CorrectShape = {bS, 2 * inSize};

  REQUIRE_TRUE(ShapeUtils::areShapesEqual(wShapeInfo, wCorrectShape), 0,
               "SRU_BI operation: wrong shape of weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(wCorrectShape).c_str(), ShapeUtils::shapeAsString(wShapeInfo).c_str());
  REQUIRE_TRUE(ShapeUtils::areShapesEqual(bShapeInfo, bCorrectShape), 0,
               "SRU_BI operation: wrong shape of biases array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(bCorrectShape).c_str(), ShapeUtils::shapeAsString(bShapeInfo).c_str());
  REQUIRE_TRUE(ShapeUtils::areShapesEqual(c0ShapeInfo, c0CorrectShape), 0,
               "SRU_BI operation: wrong shape of initial state array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(c0CorrectShape).c_str(), ShapeUtils::shapeAsString(c0ShapeInfo).c_str());
  if (maskShapeInfo)
  REQUIRE_TRUE(ShapeUtils::areShapesEqual(maskShapeInfo, c0CorrectShape), 0,
               "SRU_BI operation: wrong shape of mask array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(c0CorrectShape).c_str(), ShapeUtils::shapeAsString(maskShapeInfo).c_str());

  char order = shape::order(xShapeInfo);

  auto result = ConstantShapeHelper::getInstance().createShapeInfo(ArrayOptions::dataType(xShapeInfo), order, {time, bS, 2 * inSize});
  return SHAPELIST(result, result);
}
#endif  // NOT_EXCLUDED(OP_sru_bi)

#if NOT_EXCLUDED(OP_sru_bi_bp)
DECLARE_TYPES(sru_bi_bp) {
  getOpDescriptor()->addTraits(OP_TRAIT_BACKWARD);
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING | (OP_TRAIT_BACKWARD));
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS})->setAllowedOutputTypes({ALL_FLOATS})->setSameMode(true);
}

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(sru_bi_bp, 7, 4, true, 0, 0) {
  auto x = INPUT_VARIABLE(0);   // X, input 3d tensor [time x bS x 2*inSize], time - number of time steps, bS - batch
  // size, inSize - number of features
  auto w = INPUT_VARIABLE(1);   // W, 2d tensor of weights [2*inSize x 6*inSize]
  auto b = INPUT_VARIABLE(2);   // B, row of biases with twice length [4*inSize]
  auto c0 = INPUT_VARIABLE(3);  // C_{0}, 2d tensor of initial state [bS x 2*inSize] at time t=0
  auto ct = INPUT_VARIABLE(4);  // C, [time x bS x 2*inSize]
  auto inGradC0 = INPUT_VARIABLE(5);  // [bS x 2*inSize]
  auto inGradHt = INPUT_VARIABLE(6);  // [time x bS x 2*inSize]
  NDArray* mask =
      block.width() > 7 ? INPUT_VARIABLE(7) : nullptr;  // optional,  2d tensor of dropout mask [bS x 2*inSize]

  // input shapes validation
  const int rank = x->rankOf();
  REQUIRE_TRUE(rank == 3, 0, "SRU_BI_BP operation: wrong rank of input array, expected is 3, but got %i instead !",
               rank);
  const LongType time = x->sizeAt(0);
  const LongType bS = x->sizeAt(1);
  REQUIRE_TRUE(x->sizeAt(2) % 2 == 0, 0, "SRU_BI: the feature dimension must be even");
  const LongType inSize = x->sizeAt(2) / 2;

  REQUIRE_TRUE(w->rankOf() == rank - 1, 0,
               "SRU_BI_BP operation: wrong rank of weights array, expected is %i, but got %i instead !", rank - 1,
               w->rankOf());
  REQUIRE_TRUE(b->rankOf() == 1, 0,
               "SRU_BI_BP operation: wrong rank of biases array, expected is 1, but got %i instead !", b->rankOf());
  REQUIRE_TRUE(c0->rankOf() == rank - 1, 0,
               "SRU_BI_BP operation: wrong rank of initial state array, expected is %i, but got %i instead !", rank - 1,
               c0->rankOf());
  REQUIRE_TRUE(ct->rankOf() == rank, 0,
               "SRU_BI_BP operation: wrong rank of state array, expected is %i, but got %i instead !", rank,
               ct->rankOf());
  REQUIRE_TRUE(inGradC0->rankOf() == rank - 1, 0,
               "SRU_BI_BP operation: wrong rank of gradient c0, expected is %i, but got %i instead !", rank - 1,
               inGradC0->rankOf());
  REQUIRE_TRUE(inGradHt->rankOf() == rank, 0,
               "SRU_BI_BP operation: wrong rank of gradient ht, expected is %i, but got %i instead !", rank,
               inGradHt->rankOf());
  if (mask)
  REQUIRE_TRUE(mask->rankOf() == rank - 1, 0,
               "SRU_BI_BP operation: wrong rank of mask array, expected is %i, but got %i instead !", rank - 1,
               mask->rankOf());

  const std::vector<LongType> wCorrectShape = {2 * inSize, 6 * inSize};
  const std::vector<LongType> bCorrectShape = {4 * inSize};
  const std::vector<LongType> c0CorrectShape = {bS, 2 * inSize};
  const std::vector<LongType> ctCorrectShape = {time, bS, 2 * inSize};

  REQUIRE_TRUE(w->isSameShape(wCorrectShape), 0,
               "SRU_BI operation: wrong shape of weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(wCorrectShape).c_str(), ShapeUtils::shapeAsString(w).c_str());
  REQUIRE_TRUE(b->isSameShape(bCorrectShape), 0,
               "SRU_BI operation: wrong shape of biases  array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(bCorrectShape).c_str(), ShapeUtils::shapeAsString(b).c_str());
  REQUIRE_TRUE(c0->isSameShape(c0CorrectShape), 0,
               "SRU_BI operation: wrong shape of initial state array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(c0CorrectShape).c_str(), ShapeUtils::shapeAsString(c0).c_str());
  REQUIRE_TRUE(ct->isSameShape(ctCorrectShape), 0,
               "SRU_BI operation: wrong shape of state array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(ctCorrectShape).c_str(), ShapeUtils::shapeAsString(ct).c_str());
  if (mask)
  REQUIRE_TRUE(mask->isSameShape(c0CorrectShape), 0,
               "SRU_BI operation: wrong shape of mask array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(c0CorrectShape).c_str(), ShapeUtils::shapeAsString(mask).c_str());

  // the helpers read every array as the type of the input
  REQUIRE_TRUE(w->dataType() == x->dataType() && b->dataType() == x->dataType() && c0->dataType() == x->dataType() &&
                   ct->dataType() == x->dataType() && inGradC0->dataType() == x->dataType() &&
                   inGradHt->dataType() == x->dataType() && (mask == nullptr || mask->dataType() == x->dataType()),
               0,
               "SRU_BI_BP operation: the weights, biases, initial state, state, gradients and mask must have the data "
               "type of the input, %s !",
               DataTypeUtils::asString(x->dataType()).c_str());

  auto gradI = OUTPUT_VARIABLE(0);   // [time x bS x 2*inSize]
  auto gradW = OUTPUT_VARIABLE(1);   // [time x 2*inSize x 6*inSize], the gradient of the weights at each time step
  auto gradB = OUTPUT_VARIABLE(2);   // [4*inSize]
  auto gradC0 = OUTPUT_VARIABLE(3);  // [bS x 2*inSize]

  helpers::sruBIBP(block.launchContext(), x, w, b, c0, ct, inGradC0, inGradHt, mask, gradI, gradW, gradB, gradC0);

  return Status::OK;
}

DECLARE_SHAPE_FN(sru_bi_bp) {
  auto xShapeInfo = inputShape->at(0);  // [time x bS x 2K ]
  auto wShapeInfo = inputShape->at(1);
  auto bShapeInfo = inputShape->at(2);
  auto c0ShapeInfo = inputShape->at(3);
  auto ctShapeInfo = inputShape->at(4);
  auto inGradC0ShapeInfo = inputShape->at(5);
  auto inGradHtShapeInfo = inputShape->at(6);
  auto maskShapeInfo =
      block.width() > 7 ? inputShape->at(7) : nullptr;  // optional,  2d tensor of dropout mask [bS x inSize]

  // input shapes validation
  const int rank = xShapeInfo[0];
  REQUIRE_TRUE(rank == 3, 0, "SRU_BI_BP operation: wrong rank of input array, expected is 3, but got %i instead !",
               rank);
  const LongType time = xShapeInfo[1];
  const LongType bS = xShapeInfo[2];
  REQUIRE_TRUE(xShapeInfo[3] % 2 == 0, 0, "SRU_BI: the feature dimension must be even");
  const LongType inSize = xShapeInfo[3] / 2;

  REQUIRE_TRUE(wShapeInfo[0] == rank - 1, 0,
               "SRU_BI_BP operation: wrong rank of weights array, expected is %i, but got %i instead !", rank - 1,
               wShapeInfo[0]);
  REQUIRE_TRUE(bShapeInfo[0] == 1, 0,
               "SRU_BI_BP operation: wrong rank of biases  array, expected is 1, but got %i instead !", bShapeInfo[0]);
  REQUIRE_TRUE(c0ShapeInfo[0] == rank - 1, 0,
               "SRU_BI_BP operation: wrong rank of initial state array, expected is %i, but got %i instead !", rank - 1,
               c0ShapeInfo);
  REQUIRE_TRUE(ctShapeInfo[0] == rank, 0,
               "SRU_BI_BP operation: wrong rank of state array, expected is %i, but got %i instead !", rank,
               ctShapeInfo);
  REQUIRE_TRUE(inGradC0ShapeInfo[0] == rank - 1, 0,
               "SRU_BI_BP operation: wrong rank of gradient c0, expected is %i, but got %i instead !", rank - 1,
               inGradC0ShapeInfo[0]);
  REQUIRE_TRUE(inGradHtShapeInfo[0] == rank, 0,
               "SRU_BI_BP operation: wrong rank of gradient ht, expected is %i, but got %i instead !", rank,
               inGradHtShapeInfo[0]);
  if (maskShapeInfo)
  REQUIRE_TRUE(maskShapeInfo[0] == rank - 1, 0,
               "SRU_BI_BP operation: wrong rank of mask array, expected is %i, but got %i instead !", rank - 1,
               maskShapeInfo[0]);

  const std::vector<LongType> wCorrectShape = {2 * inSize, 6 * inSize};
  const std::vector<LongType> bCorrectShape = {4 * inSize};
  const std::vector<LongType> c0CorrectShape = {bS, 2 * inSize};
  const std::vector<LongType> ctCorrectShape = {time, bS, 2 * inSize};
  const std::vector<LongType> inGradC0CorrectShape = {bS, 2 * inSize};
  const std::vector<LongType> inGradHtCorrectShape = {time, bS, 2 * inSize};

  REQUIRE_TRUE(ShapeUtils::areShapesEqual(wShapeInfo, wCorrectShape), 0,
               "SRU_BI operation: wrong shape of weights array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(wCorrectShape).c_str(), ShapeUtils::shapeAsString(wShapeInfo).c_str());
  REQUIRE_TRUE(ShapeUtils::areShapesEqual(bShapeInfo, bCorrectShape), 0,
               "SRU_BI operation: wrong shape of biases  array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(bCorrectShape).c_str(), ShapeUtils::shapeAsString(bShapeInfo).c_str());
  REQUIRE_TRUE(ShapeUtils::areShapesEqual(c0ShapeInfo, c0CorrectShape), 0,
               "SRU_BI operation: wrong shape of initial state array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(c0CorrectShape).c_str(), ShapeUtils::shapeAsString(c0ShapeInfo).c_str());
  REQUIRE_TRUE(ShapeUtils::areShapesEqual(ctShapeInfo, ctCorrectShape), 0,
               "SRU_BI operation: wrong shape of state array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(ctCorrectShape).c_str(), ShapeUtils::shapeAsString(ctShapeInfo).c_str());
  REQUIRE_TRUE(ShapeUtils::areShapesEqual(inGradC0ShapeInfo, inGradC0CorrectShape), 0,
               "SRU_BI operation: wrong shape of gradient c0 array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(inGradC0CorrectShape).c_str(),
               ShapeUtils::shapeAsString(inGradC0ShapeInfo).c_str());
  REQUIRE_TRUE(ShapeUtils::areShapesEqual(inGradHtShapeInfo, inGradHtCorrectShape), 0,
               "SRU_BI operation: wrong shape of gradient ht array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(inGradHtCorrectShape).c_str(),
               ShapeUtils::shapeAsString(inGradHtShapeInfo).c_str());
  if (maskShapeInfo)
  REQUIRE_TRUE(ShapeUtils::areShapesEqual(maskShapeInfo, c0CorrectShape), 0,
               "SRU_BI operation: wrong shape of mask array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(c0CorrectShape).c_str(), ShapeUtils::shapeAsString(maskShapeInfo).c_str());

  const char order = shape::order(xShapeInfo);

  return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(ArrayOptions::dataType(xShapeInfo), order, {time, bS, 2 * inSize}),
                   ConstantShapeHelper::getInstance().createShapeInfo(ArrayOptions::dataType(xShapeInfo), order, {time, 2 * inSize, 6 * inSize}),
                   ConstantShapeHelper::getInstance().createShapeInfo(ArrayOptions::dataType(xShapeInfo), order, {4 * inSize}),
                   ConstantShapeHelper::getInstance().createShapeInfo(ArrayOptions::dataType(xShapeInfo), order, {bS, 2 * inSize}));
}
#endif  // NOT_EXCLUDED(OP_sru_bi_bp)

}  // namespace ops
}  // namespace sd

#endif
