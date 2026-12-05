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
// The static helpers below are shared by gru and gru_bp, so the file renders when either op is kept; each op then
// has its own guard (its own name) around its implementation, descriptor and shape function.
#if NOT_EXCLUDED(OP_gru) || NOT_EXCLUDED(OP_gru_bp)

#include <helpers/MmulHelper.h>
#include <ops/declarable/headers/recurrent.h>
#include <ops/declarable/helpers/gru.h>
#include <ops/declarable/helpers/value_input_stage.h>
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

static std::vector<double> gruParameters(sd::graph::Context& block) {
  if (block.numI() == 0) return {};
  return {static_cast<double>(T_ARG(0)), static_cast<double>(INT_ARG(0)), static_cast<double>(T_ARG(1)),
          static_cast<double>(T_ARG(2)), static_cast<double>(INT_ARG(1)), static_cast<double>(T_ARG(3)),
          static_cast<double>(T_ARG(4))};
}

// The descriptor admits any type for every input, so the data tensors need not share one type. The recurrence runs in
// one floating type, helpers::valueInputJoinType of the data tensors (value_input_stage.h: the widest floating type among
// them, FLOAT32 when none is floating; the ONE rule every recurrent op and the gruCell/sruCell RowGraphs read). A tensor
// of another type is converted to it and a result of another type is computed in it and then converted, instead of
// being rejected.

static std::vector<LongType> gruShapeOf(NDArray* arr) {
  std::vector<LongType> shapeVector(arr->rankOf());
  for (int i = 0; i < arr->rankOf(); i++) shapeVector[i] = arr->sizeAt(i);
  return shapeVector;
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

#if NOT_EXCLUDED(OP_gru)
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
  std::vector<DataType> dataTypes = {hI->dataType()};
  for (int i = 0; i < floatInputs; ++i)
    if (i != 1) dataTypes.push_back(INPUT_VARIABLE(i)->dataType());
  const DataType computeType = helpers::valueInputJoinType(dataTypes);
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

  // every data tensor of another type than the recurrence's is converted; the output is converted back if it differs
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
    if (arr == nullptr || arr->dataType() == computeType) return arr;
    NDArray* converted = arr->cast(computeType);
    owned.keep(converted);
    return converted;
  };
  NDArray* hResult = h;
  if (h->dataType() != computeType) {
    std::vector<LongType> hShape = gruShapeOf(h);
    hResult = new NDArray('c', hShape, computeType, block.launchContext());
    owned.keep(hResult);
  }

  helpers::gruTimeLoop(block.launchContext(), asComputeType(x), asComputeType(hI), asComputeType(Wx), asComputeType(Wh),
                       asComputeType(b), asComputeType(bRc), hResult, linearBeforeReset, gruParameters(block), seqLen);
  if (hResult != h) h->assign(hResult);
  // The holder above retires every converted input and the staged result behind their last consumer on the op's
  // stream (as ValueInputStage does), not freed under it.

  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
DECLARE_TYPES(gru) {
  // FP8 operands compute in FLOAT32 and round once (ADR-0166): the helper selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING); getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS}); }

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

  // the output type is the recurrence's floating type, as the op body computes it (hI's when the data tensors agree)
  std::vector<DataType> dataTypes = {ArrayOptions::dataType(hISI), ArrayOptions::dataType(xSI),
                                     ArrayOptions::dataType(WxSI), ArrayOptions::dataType(WhSI),
                                     ArrayOptions::dataType(bSI)};
  if (floatInputs == 6) dataTypes.push_back(ArrayOptions::dataType(inputShape->at(5)));
  auto hShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(helpers::valueInputJoinType(dataTypes), shape::order(hISI),
                                                                       {time, bS, nOut});

  return SHAPELIST(hShapeInfo);
}
#endif  // NOT_EXCLUDED(OP_gru)

// The backward op has its own selective-rendering guard: a build that keeps gru_bp without the forward op (or the
// reverse) must still render the one it kept.
#if NOT_EXCLUDED(OP_gru_bp)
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
  std::vector<DataType> dataTypes = {hI->dataType()};
  for (int i = 0; i < floatInputs; ++i)
    if (i != 1) dataTypes.push_back(INPUT_VARIABLE(i)->dataType());
  dataTypes.push_back(dLdh->dataType());
  const DataType computeType = helpers::valueInputJoinType(dataTypes);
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

  // Every data tensor and gradient is staged to C-contiguous computeType when its dtype or layout differs:
  // BLAS GEMM (MmulHelper::mmulMxM) selects different microkernels (NN vs NT/TT) for F-order operands, so
  // staging non-C operands once outside the time loop keeps gru_bp layout-invariant and avoids per-step copies.
  std::vector<NDArray*> owned;
  auto asComputeType = [&](NDArray* arr) -> NDArray* {
    if (arr == nullptr) return nullptr;
    const bool isContigC = arr->ordering() == 'c' && shape::strideDescendingCAscendingF(arr->shapeInfo());
    if (arr->dataType() == computeType && isContigC) return arr;
    std::vector<LongType> arrShape = gruShapeOf(arr);
    NDArray* converted = new NDArray('c', arrShape, computeType, block.launchContext());
    converted->assign(arr);
    owned.push_back(converted);
    return converted;
  };
  std::vector<std::pair<NDArray*, NDArray*>> convertedOutputs;  // (output, its result in the recurrence's type)
  auto resultFor = [&](NDArray* out) -> NDArray* {
    if (out == nullptr) return nullptr;
    const bool isContigC = out->ordering() == 'c' && shape::strideDescendingCAscendingF(out->shapeInfo());
    if (out->dataType() == computeType && isContigC) return out;
    std::vector<LongType> outShape = gruShapeOf(out);
    NDArray* result = new NDArray('c', outShape, computeType, block.launchContext());
    result->nullify();
    owned.push_back(result);
    convertedOutputs.emplace_back(out, result);
    return result;
  };

  helpers::gruTimeLoopBp(block.launchContext(), asComputeType(x), asComputeType(hI), asComputeType(Wx),
                         asComputeType(Wh), asComputeType(b), asComputeType(bRc), asComputeType(dLdh), resultFor(dLdx),
                         resultFor(dLdhI), resultFor(dLdWx), resultFor(dLdWh), resultFor(dLdb), resultFor(dLdbRc),
                         linearBeforeReset, gruParameters(block), seqLen);
  for (auto& converted : convertedOutputs) converted.first->assign(converted.second);
  // Retired behind the helper's and the assigns' kernels on the op's stream, not freed under them (see gru above).
  for (auto arr : owned) MmulHelper::deleteTemporary(arr);

  return Status::OK;
}

//////////////////////////////////////////////////////////////////////////
DECLARE_TYPES(gru_bp) {
  // FP8 operands compute in FLOAT32 and round once (ADR-0166): the helper selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_FULLY_WRITING | (OP_TRAIT_BACKWARD));
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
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

  // the gradients have the recurrence's floating type, as the op body computes it (the data's when they agree)
  std::vector<DataType> dataTypes = {ArrayOptions::dataType(hISI), ArrayOptions::dataType(xSI),
                                     ArrayOptions::dataType(WxSI), ArrayOptions::dataType(WhSI),
                                     ArrayOptions::dataType(bSI)};
  if (hasBRc) dataTypes.push_back(ArrayOptions::dataType(bRcSI));
  dataTypes.push_back(ArrayOptions::dataType(dLdhSI));
  const DataType dLdhDataType = helpers::valueInputJoinType(dataTypes);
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
#endif  // NOT_EXCLUDED(OP_gru_bp)

}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_gru) || NOT_EXCLUDED(OP_gru_bp)
