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

#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/NativeFloatStorage.h>
#include <graph/kernelspec/RecurrentLayerContract.h>
#include <helpers/shape.h>

#include <cmath>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {

// lstmLayer.cpp: the shared ONNX activation ids that read an alpha (3 affine, 4 leaky relu,
// 5 thresholded relu, 6 scaled tanh, 8 ELU) and a beta (3 affine, 6 scaled tanh).
bool activationReadsAlpha(int id) { return recurrentActivationReadsAlpha(id); }
bool activationReadsBeta(int id) { return recurrentActivationReadsBeta(id); }

}  // namespace

// ---------------------------------------------------------------------------
// lstmLayer
// ---------------------------------------------------------------------------

LstmLayerContract decodeLstmLayerContract(const LongType* iArgs, int numIArgs, const double* tArgs, int numTArgs,
                                          const bool* bArgs, int numBArgs, int numInputs) {
  LstmLayerContract c;
  if (numIArgs < 5) {
    c.reason = "lstmLayer: 5 iArgs (dataFormat, directionMode, gateAct, cellAct, outAct) are required, got " +
               std::to_string(numIArgs);
    return c;
  }
  if (numTArgs < 1) {
    c.reason = "lstmLayer: at least 1 tArg (cellClip) is required";
    return c;
  }
  if (numBArgs < 8) {
    c.reason =
        "lstmLayer: 8 boolean arguments (hasBiases, hasSeqLen, hasInitH, hasInitC, hasPH, retFullSeq, retLastH, "
        "retLastC) are required, got " +
        std::to_string(numBArgs);
    return c;
  }

  // lstmLayer.cpp's iArg block.
  c.dataFormat = static_cast<int>(iArgs[0]);
  c.directionMode = static_cast<int>(iArgs[1]);
  c.gateAct = static_cast<int>(iArgs[2]);
  c.cellAct = static_cast<int>(iArgs[3]);
  c.outAct = static_cast<int>(iArgs[4]);

  // lstmLayer.cpp's bArg block.
  c.hasBiases = bArgs[0];
  c.hasSeqLen = bArgs[1];
  c.hasInitH = bArgs[2];
  c.hasInitC = bArgs[3];
  c.hasPH = bArgs[4];
  c.retFullSeq = bArgs[5];
  c.retLastH = bArgs[6];
  c.retLastC = bArgs[7];

  // lstmLayer.cpp's HardSigmoid tArg packet: old callers omit the HardSigmoid pairs (0.2/0.5 defaults); an explicit packet supplies a
  // pair for EVERY selected HardSigmoid, interleaved with the gate/cell/output parameters.
  const bool gateActHasAlpha = activationReadsAlpha(c.gateAct);
  const bool cellActHasAlpha = activationReadsAlpha(c.cellAct);
  const bool outActHasAlpha = activationReadsAlpha(c.outAct);
  const bool gateActHasBeta = activationReadsBeta(c.gateAct);
  const bool cellActHasBeta = activationReadsBeta(c.cellAct);
  const bool outActHasBeta = activationReadsBeta(c.outAct);
  const LongType legacyNumT = 1 + gateActHasAlpha + gateActHasBeta + cellActHasAlpha + cellActHasBeta +
                              outActHasAlpha + outActHasBeta;
  constexpr int hardSigmoid = recurrentActivationId(RecurrentActivationId::HARD_SIGMOID);
  const LongType hardSigmoidNumT =
      2 * ((c.gateAct == hardSigmoid) + (c.cellAct == hardSigmoid) + (c.outAct == hardSigmoid));
  const LongType numT = numTArgs;
  const bool hasHardSigmoidParams = hardSigmoidNumT != 0 && numT == legacyNumT + hardSigmoidNumT;
  if (!(hardSigmoidNumT == 0 || numT == legacyNumT || hasHardSigmoidParams)) {
    c.reason =
        "lstmLayer: supply either no HardSigmoid parameters or alpha/beta for every HardSigmoid activation";
    return c;
  }

  // lstmLayer.cpp's dynamic tArg `count` walk, statement for statement (the same `count` order).
  int count = 1;
  bool tArgsShort = false;
  auto nextT = [&]() -> double {
    const int at = count++;
    if (at >= numTArgs) {
      tArgsShort = true;
      return 0.0;
    }
    return tArgs[at];
  };
  c.cellClip = tArgs[0];
  // helpers/impl/lstmLayer.cpp (applyActivation / lstmHardSigmoid_) stores activation
  // alpha/beta parameters as float; narrow here so DOUBLE evaluation matches native bit-for-bit.
  auto asFloatParam = [](double v) -> double { return static_cast<double>(static_cast<float>(v)); };
  c.gateAlpha = asFloatParam(c.gateAct == hardSigmoid ? (hasHardSigmoidParams ? nextT() : 0.2)
                                                      : (gateActHasAlpha ? nextT() : 0.0));
  c.gateBeta = asFloatParam(c.gateAct == hardSigmoid ? (hasHardSigmoidParams ? nextT() : 0.5)
                                                     : (gateActHasBeta ? nextT() : 0.0));
  c.cellAlpha = asFloatParam(c.cellAct == hardSigmoid ? (hasHardSigmoidParams ? nextT() : 0.2)
                                                      : (cellActHasAlpha ? nextT() : 0.0));
  c.cellBeta = asFloatParam(c.cellAct == hardSigmoid ? (hasHardSigmoidParams ? nextT() : 0.5)
                                                     : (cellActHasBeta ? nextT() : 0.0));
  c.outAlpha = asFloatParam(c.outAct == hardSigmoid ? (hasHardSigmoidParams ? nextT() : 0.2)
                                                    : (outActHasAlpha ? nextT() : 0.0));
  c.outBeta = asFloatParam(c.outAct == hardSigmoid ? (hasHardSigmoidParams ? nextT() : 0.5)
                                                   : (outActHasBeta ? nextT() : 0.0));
  if (tArgsShort) {
    c.reason = "lstmLayer: the selected activations read " + std::to_string(count) + " tArgs, got " +
               std::to_string(numTArgs);
    return c;
  }

  // lstmLayer.cpp's output-request REQUIREs.
  if (!(c.dataFormat < 3 || (c.dataFormat == 3 && c.directionMode == 4))) {
    c.reason = "lstmLayer: dataFormat 3 requires directionMode 4, got dataFormat " + std::to_string(c.dataFormat) +
               " and directionMode " + std::to_string(c.directionMode);
    return c;
  }
  if (c.cellClip < 0) {
    c.reason = "lstmLayer: cell clipping value should be nonnegative (>= 0)";
    return c;
  }
  if (!(c.retFullSeq || c.retLastH || c.retLastC)) {
    c.reason = "lstmLayer: no output array requested (retFullSeq, retLastH and retLastC are all false)";
    return c;
  }

  // lstmLayer.cpp's conditional input order: x, Wx, Wr, then b, seqLen, hI, cI, Wp in this conditional order.
  int input = 3;
  c.bInput = c.hasBiases ? input++ : -1;
  c.seqLenInput = c.hasSeqLen ? input++ : -1;
  c.hIInput = c.hasInitH ? input++ : -1;
  c.cIInput = c.hasInitC ? input++ : -1;
  c.wpInput = c.hasPH ? input++ : -1;
  c.numInputs = input;
  if (numInputs < c.numInputs) {
    c.reason = "lstmLayer: the bArgs announce " + std::to_string(c.numInputs) + " inputs, got " +
               std::to_string(numInputs);
    return c;
  }

  // DECLARE_SHAPE_FN(lstmLayer)'s SHAPELIST: h, hL, cL in this conditional order.
  int output = 0;
  c.hOutput = c.retFullSeq ? output++ : -1;
  c.hLOutput = c.retLastH ? output++ : -1;
  c.cLOutput = c.retLastC ? output++ : -1;
  c.numOutputs = output;
  return c;
}

// ---------------------------------------------------------------------------
// gru
// ---------------------------------------------------------------------------

GruContract decodeGruContract(const LongType* iArgs, int numIArgs, const double* tArgs, int numTArgs,
                              const bool* bArgs, int numBArgs, int numInputs) {
  GruContract c;
  c.numInputs = numInputs;
  c.hasSeqLen = numBArgs > 1 && bArgs[1];
  c.linearBeforeReset = numBArgs > 0 ? bArgs[0] : true;
  c.floatInputs = numInputs - (c.hasSeqLen ? 1 : 0);
  if (c.floatInputs != 5 && c.floatInputs != 6) {
    c.reason = "gru: expected x, hI, Wx, Wh, b[, bRc][, sequence_lens], got " + std::to_string(numInputs) +
               " inputs";
    return c;
  }

  if (!(numIArgs == 0 && numTArgs == 0)) {
    if (numIArgs != 2 || numTArgs != 5) {
      c.reason = "gru: activation arguments must be absent or exactly 2 iArgs (gate, cell ids) and 5 tArgs (clip, "
                 "gateAlpha, gateBeta, cellAlpha, cellBeta), got " +
                 std::to_string(numIArgs) + " iArgs and " + std::to_string(numTArgs) + " tArgs";
      return c;
    }
    if (iArgs[0] < 0 || iArgs[0] > 10 || iArgs[1] < 0 || iArgs[1] > 10) {
      c.reason = "gru: activation ids must be within 0..10";
      return c;
    }
    for (int i = 0; i < 5; ++i) {
      if (!std::isfinite(tArgs[i])) {
        c.reason = "gru: activation tArgs must be finite";
        return c;
      }
    }
    if (!(tArgs[0] == -1 || tArgs[0] >= 0)) {
      c.reason = "gru: clip must be -1 (absent) or >= 0";
      return c;
    }
    c.hasActivationArgs = true;
    c.clip = tArgs[0];
    c.gateAct = static_cast<int>(iArgs[0]);
    c.gateAlpha = tArgs[1];
    c.gateBeta = tArgs[2];
    c.cellAct = static_cast<int>(iArgs[1]);
    c.cellAlpha = tArgs[3];
    c.cellBeta = tArgs[4];
  }

  c.bRcInput = c.floatInputs == 6 ? 5 : -1;
  c.seqLenInput = c.hasSeqLen ? c.floatInputs : -1;
  return c;
}

// ---------------------------------------------------------------------------
// gruCell
// ---------------------------------------------------------------------------

// Mirrors generic/nn/recurrent/gruCell.cpp's CUSTOM_OP_IMPL(gruCell, 6, 4, false, 0, 0): 6 inputs, 4 outputs, no
// arguments) and gruCell.cpp's gruCell body (rank-2 x/hI with equal batch; rank-2 Wru/Wc with nIn+nU rows, 2nU / nU columns;
// rank-1 bru [2nU] and bc [nU]; four rank-2 [bS, nU] outputs).
GruCellContract decodeGruCellContract(const std::vector<const LongType*>& inputShapes,
                                      const std::vector<const LongType*>& outputShapes) {
  GruCellContract c;
  if (static_cast<int>(inputShapes.size()) < GruCellContract::kNumInputs) {
    c.reason = "gruCell: 6 inputs (x, hI, Wru, Wc, bru, bc) are required, got " + std::to_string(inputShapes.size());
    return c;
  }
  if (static_cast<int>(outputShapes.size()) < GruCellContract::kNumOutputs) {
    c.reason = "gruCell: 4 outputs (r, u, c, h) are required, got " + std::to_string(outputShapes.size());
    return c;
  }
  for (int i = 0; i < GruCellContract::kNumInputs; ++i) {
    if (inputShapes[static_cast<size_t>(i)] == nullptr) {
      c.reason = "gruCell: input " + std::to_string(i) + " is unbound";
      return c;
    }
  }
  for (int i = 0; i < GruCellContract::kNumOutputs; ++i) {
    if (outputShapes[static_cast<size_t>(i)] == nullptr) {
      c.reason = "gruCell: output " + std::to_string(i) + " is unbound";
      return c;
    }
  }
  const LongType* x = inputShapes[static_cast<size_t>(c.xInput)];
  const LongType* hI = inputShapes[static_cast<size_t>(c.hIInput)];
  const LongType* Wru = inputShapes[static_cast<size_t>(c.wruInput)];
  const LongType* Wc = inputShapes[static_cast<size_t>(c.wcInput)];
  const LongType* bru = inputShapes[static_cast<size_t>(c.bruInput)];
  const LongType* bc = inputShapes[static_cast<size_t>(c.bcInput)];

  // gruCell.cpp's gruCell body: the rank-2 x/hI REQUIREs.
  if (shape::rank(x) != 2 || shape::rank(hI) != 2) {
    c.reason = "gruCell: input ranks must be 2 for x and hLast";
    return c;
  }
  // gruCell.cpp's gruCell body: the sizes the contract carries (bS, nIn, nU).
  c.bS = shape::sizeAt(x, 0);
  c.nIn = shape::sizeAt(x, 1);
  c.nU = shape::sizeAt(hI, 1);
  const LongType nIn = c.nIn, nU = c.nU;
  // gruCell.cpp's gruCell body: the equal-batch and weight/bias shape REQUIREs.
  if (shape::sizeAt(x, 0) != shape::sizeAt(hI, 0)) {
    c.reason = "gruCell: input minibatch sizes (dimension 0) must be same for x and hLast";
    return c;
  }
  if (shape::rank(Wru) != 2 || shape::rank(Wc) != 2) {
    c.reason = "gruCell: weight arrays (Wru, Wc) must be rank 2";
    return c;
  }
  if (shape::sizeAt(Wru, 0) != nIn + nU || shape::sizeAt(Wc, 0) != nIn + nU) {
    c.reason = "gruCell: weights size(0) must be equal to nIn + nU";
    return c;
  }
  if (shape::sizeAt(Wru, 1) != 2 * nU) {
    c.reason = "gruCell: weights (reset and update) size(1) must be equal to 2*nU";
    return c;
  }
  if (shape::sizeAt(Wc, 1) != nU) {
    c.reason = "gruCell: weights (cell) size(1) must be equal to nU";
    return c;
  }
  if (shape::rank(bru) != 1 || shape::sizeAt(bru, 0) != 2 * nU) {
    c.reason = "gruCell: reset/update biases must be rank 1, size 2*nU";
    return c;
  }
  if (shape::rank(bc) != 1 || shape::sizeAt(bc, 0) != nU) {
    c.reason = "gruCell: cell biases must be rank 1, size nU";
    return c;
  }
  // gruCell.cpp's gruCell body: the output shape REQUIREs (one rank-2 [bS, nU] array per output).
  for (int i = 0; i < GruCellContract::kNumOutputs; ++i) {
    const LongType* out = outputShapes[static_cast<size_t>(i)];
    if (shape::rank(out) != 2 || shape::sizeAt(out, 0) != c.bS || shape::sizeAt(out, 1) != nU) {
      c.reason = "gruCell: output arrays must all be rank 2 with size(0) == batchSize and size(1) == nU";
      return c;
    }
  }
  return c;
}

// ---------------------------------------------------------------------------
// static_rnn / dynamic_rnn
// ---------------------------------------------------------------------------

ElmanRnnContract decodeElmanRnnContract(ElmanRnnKind kind, const LongType* iArgs, int numIArgs,
                                        const std::vector<int>& inputRanks) {
  ElmanRnnContract c;
  c.kind = kind;
  c.numInputs = static_cast<int>(inputRanks.size());
  const char* name = kind == ElmanRnnKind::STATIC_RNN ? "static_rnn" : "dynamic_rnn";
  if (c.numInputs < 4) {
    c.reason = std::string(name) + ": 4 inputs (x, Wx, Wh, b) are required, got " + std::to_string(c.numInputs);
    return c;
  }
  if (kind == ElmanRnnKind::DYNAMIC_RNN) {
    const int timeMajor = numIArgs > 0 ? static_cast<int>(iArgs[0]) : 0;
    c.timeMajor = timeMajor != 0;
  } else {
    c.timeMajor = true;
  }
  if (c.numInputs == 5) {
    if (inputRanks[4] == 2)
      c.h0Input = 4;
    else
      c.maxTimeStepInput = 4;
  } else if (c.numInputs == 6) {
    c.h0Input = 4;
    c.maxTimeStepInput = 5;
  }
  return c;
}

// ---------------------------------------------------------------------------
// affine_grid / grid_sample
// ---------------------------------------------------------------------------

// Mirrors generic/images/affine_grid.cpp's CUSTOM_OP_IMPL body (`alignCorners = numI > 0 ? INT_ARG(0) != 0 : false`) and
// generic/images/grid_sample.cpp's CUSTOM_OP_IMPL body (`mode = numI > 0 ? INT_ARG(0) : 0`, `paddingMode = numI > 1 ? INT_ARG(1) : 0`,
// `alignCorners = numI > 2 ? INT_ARG(2) != 0 : false`); both CUSTOM_OP_IMPL(..., 2, 1, false, 0, -2) read two inputs.
const char* spatialTransformerKindName(SpatialTransformerKind kind) {
  switch (kind) {
    case SpatialTransformerKind::AFFINE_GRID: return "affine_grid";
    case SpatialTransformerKind::GRID_SAMPLE: return "grid_sample";
    case SpatialTransformerKind::DEFORMABLE_CONV2D: return "deformable_conv2d";
    case SpatialTransformerKind::NONE: break;
  }
  return "none";
}

SpatialTransformerContract decodeSpatialTransformerContract(SpatialTransformerKind kind, const LongType* iArgs,
                                                            int numIArgs, int numInputs) {
  SpatialTransformerContract c;
  c.kind = kind;
  c.numInputs = numInputs;
  if (kind == SpatialTransformerKind::NONE) {
    c.reason = "the row states no spatial-transform op";
    return c;
  }
  const bool affine = kind == SpatialTransformerKind::AFFINE_GRID;
  const bool deformable = kind == SpatialTransformerKind::DEFORMABLE_CONV2D;
  if (deformable && numInputs < 3) {
    c.reason = "deformable_conv2d: 3 inputs (input, weights, offsets) are required, got " + std::to_string(numInputs);
    return c;
  }
  if (!deformable && numInputs < 2) {
    c.reason = std::string(affine ? "affine_grid: 2 inputs (theta, size)" : "grid_sample: 2 inputs (input, grid)") +
               " are required, got " + std::to_string(numInputs);
    return c;
  }
  if (numIArgs > 0 && iArgs == nullptr) {
    c.reason = std::string(spatialTransformerKindName(kind)) + ": iArgs are counted but not bound";
    return c;
  }
  if (affine) {
    c.alignCorners = numIArgs > 0 ? iArgs[0] != 0 : false;
    c.thetaInput = 0;
    c.sizeInput = 1;
  } else if (deformable) {
    // CUSTOM_OP_IMPL(deformable_conv2d, 3, 1, false, 0, 11): every iArg is required; bias is input 3 and mask input
    // 4 when wired (describe drops an empty one, as the op reads it).
    if (numIArgs < 11) {
      c.reason = "deformable_conv2d: 11 iArgs (kernel, stride, padding, dilation, groups, offsetGroups, isNCHW) are "
                 "required, got " + std::to_string(numIArgs);
      return c;
    }
    c.kernelH = iArgs[0];
    c.kernelW = iArgs[1];
    c.strideH = iArgs[2];
    c.strideW = iArgs[3];
    c.padH = iArgs[4];
    c.padW = iArgs[5];
    c.dilationH = iArgs[6];
    c.dilationW = iArgs[7];
    c.groups = iArgs[8];
    c.offsetGroups = iArgs[9];
    c.channelsFirst = iArgs[10] != 0;
    c.dataInput = 0;
    c.weightInput = 1;
    c.offsetInput = 2;
    c.biasInput = numInputs > 3 ? 3 : -1;
    c.maskInput = numInputs > 4 ? 4 : -1;
  } else {
    c.mode = numIArgs > 0 ? static_cast<int>(iArgs[0]) : 0;
    c.paddingMode = numIArgs > 1 ? static_cast<int>(iArgs[1]) : 0;
    c.alignCorners = numIArgs > 2 ? iArgs[2] != 0 : false;
    c.dataInput = 0;
    c.gridInput = 1;
  }
  return c;
}

LongType deformablePositionMagnitude(LongType outExtent, LongType kernel, LongType stride, LongType pad,
                                     LongType dilation) {
  LongType largest = 0;
  for (const LongType o : {LongType{0}, outExtent - 1})
    for (const LongType k : {LongType{0}, kernel - 1}) {
      const LongType position = o * stride - pad + k * dilation;
      const LongType magnitude = position < 0 ? -position : position;
      if (magnitude > largest) largest = magnitude;
    }
  return largest;
}

namespace {

// Every iArg below 2^20 and every extent below 2^40 in magnitude keeps each product and sum the checks below and
// deformableConv2dGraph's INT64 index arithmetic form below 2^62 (kH * kW * 2 * offsetGroups, o * stride + k * dilation,
// the last group's channel), so none overflows.
constexpr LongType kDeformableArgumentLimit = LongType{1} << 20;
constexpr LongType kDeformableExtentLimit = LongType{1} << 40;
// The position integer I = o * s - p + k * d is converted to DOUBLE exactly when |I| < 2^53.
constexpr LongType kExactDoubleInteger = LongType{1} << 53;

// deformablePositionMagnitude (RecurrentLayerContract.h, defined above) is the largest |I| of a geometry.

// deformable_conv2d's slot geometry (generic/nn/convo/deformable_conv2d.cpp; helpers/{cpu,cuda}/deformable_conv.*). The
// op's REQUIREs are restated, and every element the native fold reads outside the bilinear sample (whose corners are
// bounds-checked) must lie inside its operand: a call native would read out of an operand on, or divide by zero on,
// is declined here and native runs it. Every other call is the lane's, mixed float operand types included (each is a
// value input converted to the output's type, ADR-0131; deformableConv2dGraph converts each read the same way).
bool describeDeformableConv2d(SpatialTransformerContract& c, const std::vector<std::vector<LongType>>& inputShapes,
                              const std::vector<DataType>& inputTypes, const std::vector<uint8_t>& emptyInputs,
                              const std::vector<LongType>& outputShape, DataType outputType) {
  const auto fail = [&c](const std::string& why) {
    c.reason = "deformable_conv2d: " + why;
    return false;
  };
  const auto isEmpty = [&](size_t i) {
    if (i < emptyInputs.size() && emptyInputs[i] != 0) return true;
    for (const LongType extent : inputShapes[i])
      if (extent == 0) return true;
    return false;
  };
  const std::vector<LongType>& input = inputShapes[0];
  const std::vector<LongType>& weights = inputShapes[1];
  const std::vector<LongType>& offsets = inputShapes[2];
  if (input.size() != 4 || weights.size() != 4 || offsets.size() != 4)
    return fail("input, weights and offsets are rank 4 (the op's REQUIREs)");
  if (c.biasInput >= 0 && isEmpty(3)) c.biasInput = -1;
  if (c.maskInput >= 0 && isEmpty(4)) c.maskInput = -1;

  c.storage = inputTypes[0];
  if (!isNativeFloatStorage(c.storage) || outputType != c.storage)
    return fail("the input and the output share one floating type (the op's shape function)");
  for (size_t i = 1; i < inputShapes.size(); ++i) {
    const bool read = i < 3 || static_cast<int>(i) == c.biasInput || static_cast<int>(i) == c.maskInput;
    if (read && !isNativeFloatStorage(inputTypes[i]))
      return fail("input " + std::to_string(i) + " is not a floating type (the op admits ALL_FLOATS)");
  }
  c.accumulator = floatAccumulatorOf(c.storage, FloatAccumulatorPolicy::NATIVE_AGGREGATE);

  c.spatialRank = 2;
  c.batch = input[0];
  c.channels = c.channelsFirst ? input[1] : input[3];
  const LongType inH = c.channelsFirst ? input[2] : input[1];
  const LongType inW = c.channelsFirst ? input[3] : input[2];
  c.inputSpatial = {inH, inW};
  c.outChannels = weights[0];
  for (const LongType value : {c.kernelH, c.kernelW, c.strideH, c.strideW, c.padH, c.padW, c.dilationH, c.dilationW,
                               c.groups, c.offsetGroups})
    if (value <= -kDeformableArgumentLimit || value >= kDeformableArgumentLimit)
      return fail("an iArg of magnitude 2^20 or more is outside the overflow-free INT64 index bound");
  for (const LongType extent : {c.batch, c.channels, inH, inW, c.outChannels, offsets[1], offsets[2], offsets[3]})
    if (extent >= kDeformableExtentLimit)
      return fail("an extent of 2^40 or more is outside the overflow-free INT64 index bound");
  if (c.strideH < 1 || c.strideW < 1)
    return fail("a stride below 1: the op's shape function divides the output extent by it");
  if (c.groups < 1 || c.offsetGroups < 1) return fail("groups and offsetGroups below 1: native divides by them");

  const LongType oH = (inH + 2 * c.padH - c.dilationH * (c.kernelH - 1) - 1) / c.strideH + 1;
  const LongType oW = (inW + 2 * c.padW - c.dilationW * (c.kernelW - 1) - 1) / c.strideW + 1;
  c.outputSpatial = {oH, oW};
  const std::vector<LongType> expected = c.channelsFirst ? std::vector<LongType>{c.batch, c.outChannels, oH, oW}
                                                         : std::vector<LongType>{c.batch, oH, oW, c.outChannels};
  if (outputShape != expected) return fail("the output is not the op's shape-function output");

  const LongType taps = c.kernelH * c.kernelW;
  if (offsets[0] != c.batch || offsets[1] != 2 * taps * c.offsetGroups)
    return fail("offsets are [B, 2 * kH * kW * offsetGroups, ...] (the op's REQUIREs)");
  if (offsets[2] < oH || offsets[3] < oW) return fail("offsets hold fewer than the oH x oW positions native reads");
  if (c.maskInput >= 0) {
    const std::vector<LongType>& mask = inputShapes[4];
    if (mask.size() != 4 || mask[0] != c.batch || mask[1] != taps * c.offsetGroups)
      return fail("the mask is [B, kH * kW * offsetGroups, ...] (the op's REQUIREs)");
    if (mask[2] < oH || mask[3] < oW) return fail("the mask holds fewer than the oH x oW positions native reads");
  }
  if (c.biasInput >= 0) {
    c.biasShape = inputShapes[3];
    LongType length = 1;
    for (const LongType extent : c.biasShape) length *= extent;
    if (length < c.outChannels) return fail("the bias holds fewer values than output channels (the op's REQUIRE)");
  }

  // The fold: output channel oc of group g = oc / (oC / groups) runs kh, kw, then ic over [g * cpg, (g + 1) * cpg).
  const LongType cpg = c.channels / c.groups;
  const LongType ocpg = c.outChannels / c.groups;
  if (c.outChannels > 0 && ocpg < 1)
    return fail("fewer output channels than groups: native divides by outChannels / groups = 0");
  const LongType rows = c.kernelH > 0 ? c.kernelH : 0;
  const LongType cols = c.kernelW > 0 ? c.kernelW : 0;
  if (rows * cols * (cpg > 0 ? cpg : 0) > 0 && c.outChannels > 0) {
    const LongType cpog = c.channels / c.offsetGroups;
    if (cpog < 1) return fail("fewer input channels than offsetGroups: native divides by channels / offsetGroups = 0");
    const LongType lastChannel = ((c.outChannels - 1) / ocpg + 1) * cpg - 1;
    if (lastChannel >= c.channels)
      return fail("the last group reads input channel " + std::to_string(lastChannel) + " of " +
                  std::to_string(c.channels) + " (outChannels is not a multiple of groups)");
    const LongType offsetGroupsRead = lastChannel / cpog + 1;
    if (2 * offsetGroupsRead * taps > offsets[1])
      return fail("native reads an offset channel past the offsets' extent (channels is not a multiple of "
                  "offsetGroups)");
    if (c.maskInput >= 0 && offsetGroupsRead * taps > inputShapes[4][1])
      return fail("native reads a mask channel past the mask's extent (channels is not a multiple of offsetGroups)");
    if (weights[1] < cpg || weights[2] < c.kernelH || weights[3] < c.kernelW)
      return fail("the weights hold fewer than the [outChannels, C / groups, kH, kW] values native reads");
    // The position integer I is formed exactly in INT64 and converted to DOUBLE, exact for |I| < 2^53.
    if (deformablePositionMagnitude(oH, rows, c.strideH, c.padH, c.dilationH) >= kExactDoubleInteger ||
        deformablePositionMagnitude(oW, cols, c.strideW, c.padW, c.dilationW) >= kExactDoubleInteger)
      return fail("a sample position integer of magnitude 2^53 or more has no exact DOUBLE");
  }
  return true;
}

}  // namespace

SpatialTransformerContract describeSpatialTransformerContract(SpatialTransformerKind kind,
                                                              const std::vector<std::vector<LongType>>& inputShapes,
                                                              const std::vector<DataType>& inputTypes,
                                                              const std::vector<LongType>& outputShape,
                                                              DataType outputType, const std::vector<LongType>& iArgs,
                                                              const std::vector<uint8_t>& emptyInputs) {
  SpatialTransformerContract c = decodeSpatialTransformerContract(
      kind, iArgs.empty() ? nullptr : iArgs.data(), static_cast<int>(iArgs.size()), static_cast<int>(inputShapes.size()));
  if (!c.supported()) return c;
  const std::string name = spatialTransformerKindName(kind);
  if (inputTypes.size() != inputShapes.size()) {
    c.reason = name + ": one type per input";
    return c;
  }
  const auto positive = [](const std::vector<LongType>& extents) {
    for (LongType e : extents)
      if (e < 1) return false;
    return true;
  };
  if (kind == SpatialTransformerKind::AFFINE_GRID) {
    const std::vector<LongType>& theta = inputShapes[static_cast<size_t>(c.thetaInput)];
    if (theta.size() != 3 || !((theta[1] == 2 && theta[2] == 3) || (theta[1] == 3 && theta[2] == 4))) {
      c.reason = name + ": theta is [N, 2, 3] or [N, 3, 4]";
      return c;
    }
    c.spatialRank = static_cast<int>(theta[1]);
    c.batch = theta[0];
    if (outputShape.size() != static_cast<size_t>(c.spatialRank) + 2 || outputShape[0] != c.batch ||
        outputShape.back() != c.spatialRank) {
      c.reason = name + ": the grid is [N, spatial..., " + std::to_string(c.spatialRank) + "]";
      return c;
    }
    c.outputSpatial.assign(outputShape.begin() + 1, outputShape.end() - 1);
    c.storage = inputTypes[static_cast<size_t>(c.thetaInput)];
    if (!isNativeFloatStorage(c.storage) || outputType != c.storage) {
      c.reason = name + ": theta and the grid share one floating type";
      return c;
    }
  } else if (kind == SpatialTransformerKind::DEFORMABLE_CONV2D) {
    if (!describeDeformableConv2d(c, inputShapes, inputTypes, emptyInputs, outputShape, outputType)) return c;
  } else {
    const std::vector<LongType>& input = inputShapes[static_cast<size_t>(c.dataInput)];
    const std::vector<LongType>& grid = inputShapes[static_cast<size_t>(c.gridInput)];
    if ((input.size() != 4 && input.size() != 5) || grid.size() != input.size()) {
      c.reason = name + ": input and grid are both rank 4 or both rank 5";
      return c;
    }
    c.spatialRank = static_cast<int>(input.size()) - 2;
    c.batch = input[0];
    c.channels = input[1];
    c.inputSpatial.assign(input.begin() + 2, input.end());
    if (grid[0] != c.batch || grid.back() != c.spatialRank) {
      c.reason = name + ": the grid is [N, spatial..., " + std::to_string(c.spatialRank) + "]";
      return c;
    }
    c.outputSpatial.assign(grid.begin() + 1, grid.end() - 1);
    std::vector<LongType> expected = {c.batch, c.channels};
    expected.insert(expected.end(), c.outputSpatial.begin(), c.outputSpatial.end());
    if (outputShape != expected) {
      c.reason = name + ": the output is [N, C, gridSpatial...]";
      return c;
    }
    c.storage = inputTypes[static_cast<size_t>(c.dataInput)];
    if (!isNativeFloatStorage(c.storage) || inputTypes[static_cast<size_t>(c.gridInput)] != c.storage ||
        outputType != c.storage) {
      c.reason = name + ": input, grid and output share one floating type";
      return c;
    }
  }
  if (c.batch < 1 || !positive(c.inputSpatial) || !positive(c.outputSpatial) ||
      (kind == SpatialTransformerKind::GRID_SAMPLE && c.channels < 1) ||
      (kind == SpatialTransformerKind::DEFORMABLE_CONV2D && (c.channels < 1 || c.outChannels < 1))) {
    c.reason = name + ": empty extents keep native's empty-input rules";
    return c;
  }
  return c;
}

}  // namespace kernelspec
}  // namespace sd
