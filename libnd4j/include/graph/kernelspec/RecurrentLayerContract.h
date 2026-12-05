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

#ifndef LIBND4J_KERNELSPEC_RECURRENTLAYERCONTRACT_H
#define LIBND4J_KERNELSPEC_RECURRENTLAYERCONTRACT_H

#include <array/DataType.h>
#include <graph/kernelspec/ElmanRnnKind.h>
#include <graph/kernelspec/RecurrentActivationIds.h>
#include <graph/kernelspec/SpatialTransformerKind.h>
#include <system/common.h>

#include <cstdint>
#include <string>
#include <vector>

// The one backend-neutral decode of the recurrent-layer and spatial-transformer
// ops' frozen arguments (iArgs/tArgs/bArgs) and operand roles, for every
// delegated vendor helper (oneDNN, cuDNN, ...) and for the plan-side
// DenseRecurrenceContract: lstmLayer, gru, static_rnn / dynamic_rnn and
// affine_grid / grid_sample. Each decode mirrors the native
// op's own decode exactly (the source file:line is cited on each decoder), so
// a helper reads translated values and never re-reads INT_ARG/T_ARG/B_ARG.
//
// A contract whose `reason` is non-empty is one the NATIVE op itself would
// reject (missing arguments, invalid combinations, missing inputs): the helper
// declines and the native op reports its own error. Vendor capability limits
// (dtypes, layouts, supported activations, ...) stay in each helper's own
// PLATFORM_CHECK on top of a supported() contract.
//
// Each describeEager... entry (RecurrentLayerContractSlot.h) binds the helper's
// call as a kernelspec::EagerInvocation (EagerDispatch.h) under the helper's own
// descriptor hash (its hash()) and decodes the invocation's slot-owned frozen
// arguments (graph::SlotArgs); the decode... functions take the same
// graph::SlotArgs a compiled plan slot carries, so a plan-side consumer reads
// the identical decode. The contracts themselves are values: roles, flags and
// extents, never bound arrays.
namespace sd {
namespace kernelspec {

// ---------------------------------------------------------------------------
// lstmLayer (generic/nn/recurrent/lstmLayer.cpp, CUSTOM_OP_IMPL(lstmLayer, 3, 1, false, 1, 5)).
// ---------------------------------------------------------------------------

struct LstmLayerContract {
  // Empty iff the call is one the native op accepts at the argument level.
  std::string reason;
  bool supported() const { return reason.empty(); }

  // IArg 0: 0 = [sL, bS, nIn], 1 = [bS, sL, nIn], 2 = [bS, nIn, sL], 3 = [sL, bS, nIn] && [sL, 2, bS, nOut] (ONNX).
  int dataFormat = 0;
  // IArg 1: 0 = fwd, 1 = bwd, 2 = bidirectional sum, 3 = bidirectional concat, 4 = bidirectional extra dim.
  int directionMode = 0;
  // IArgs 2..4, shared ONNX activation ids: 0=tanh, 1=relu, 2=sigmoid, 3=affine, 4=leaky relu,
  // 5=thresholded relu, 6=scaled tanh, 7=hard sigmoid, 8=ELU, 9=softsign, 10=softplus.
  int gateAct = 0;
  int cellAct = 0;
  int outAct = 0;
  // TArg 0 (0 = no clipping), then the per-activation alpha/beta native reads (0 when the id reads none; the
  // HardSigmoid 0.2/0.5 defaults when the call omits an explicit HardSigmoid packet).
  double cellClip = 0.0;
  double gateAlpha = 0.0, gateBeta = 0.0;
  double cellAlpha = 0.0, cellBeta = 0.0;
  double outAlpha = 0.0, outBeta = 0.0;

  // BArgs 0..7.
  bool hasBiases = false;
  bool hasSeqLen = false;
  bool hasInitH = false;
  bool hasInitC = false;
  bool hasPH = false;
  bool retFullSeq = false;
  bool retLastH = false;
  bool retLastC = false;

  // Operand roles: input index of each operand (-1 when absent), in native's order
  // x, Wx, Wr, [b], [seqLen], [hI], [cI], [Wp]; `numInputs` is the count native reads.
  int xInput = 0;
  int wxInput = 1;
  int wrInput = 2;
  int bInput = -1;
  int seqLenInput = -1;
  int hIInput = -1;
  int cIInput = -1;
  int wpInput = -1;
  int numInputs = 3;

  // Output roles: output index of h, hL, cL (-1 when not requested), in native's SHAPELIST order.
  int hOutput = -1;
  int hLOutput = -1;
  int cLOutput = -1;
  int numOutputs = 0;
};

// The decode alone over frozen arguments; `numInputs` is the call's input count (checked against the inputs the
// bArgs announce). The plan-slot (graph::SlotArgs) and eager (graph::Context) forms are in
// RecurrentLayerContractSlot.h.
LstmLayerContract decodeLstmLayerContract(const LongType* iArgs, int numIArgs, const double* tArgs, int numTArgs,
                                          const bool* bArgs, int numBArgs, int numInputs);

// ---------------------------------------------------------------------------
// gru (generic/nn/recurrent/gru.cpp, CUSTOM_OP_IMPL(gru, 5, 1, false, 0, 0)).
// ---------------------------------------------------------------------------

struct GruContract {
  // Empty iff the call is one the native op accepts at the argument level.
  std::string reason;
  bool supported() const { return reason.empty(); }

  // BArg 0 (absent = true): the cell-gate form. true: c = g(x Wxc + bc + r * (hI Whc + bRc)) (ONNX
  // linear_before_reset = 1, cuDNN); false: c = g(x Wxc + bc + (r * hI) Whc + bRc).
  bool linearBeforeReset = true;
  // BArg 1 (absent = false): a trailing integer sequence_lens [bS] input.
  bool hasSeqLen = false;

  // Either no iArgs/tArgs at all (native's historical sigmoid gates / tanh cell, no clip) or exactly 2 iArgs
  // (gate activation id, cell activation id; shared ONNX ids 0..10) and 5 tArgs (clip, gateAlpha, gateBeta,
  // cellAlpha, cellBeta). `hasActivationArgs` tells which; the fields below always hold the effective values.
  bool hasActivationArgs = false;
  int gateAct = recurrentActivationId(RecurrentActivationId::SIGMOID);
  int cellAct = recurrentActivationId(RecurrentActivationId::TANH);
  double clip = -1.0;  // tArg 0; -1 means absent (native admits exactly -1 or >= 0)
  double gateAlpha = 0.0, gateBeta = 0.0;
  double cellAlpha = 0.0, cellBeta = 0.0;

  // Operand roles: x, hI, Wx, Wh, b always 0..4; bRc = 5 when the float inputs number 6; seqLen always last.
  int xInput = 0;
  int hIInput = 1;
  int wxInput = 2;
  int whInput = 3;
  int bInput = 4;
  int bRcInput = -1;
  int seqLenInput = -1;
  int floatInputs = 0;  // inputs excluding the trailing seqLen (5 or 6)
  int numInputs = 0;

  // The single output h [time, bS, nOut].
  int hOutput = 0;
};

GruContract decodeGruContract(const LongType* iArgs, int numIArgs, const double* tArgs, int numTArgs,
                              const bool* bArgs, int numBArgs, int numInputs);

// ---------------------------------------------------------------------------
// gruCell (generic/nn/recurrent/gruCell.cpp, CUSTOM_OP_IMPL(gruCell, 6, 4, false, 0, 0); math in
// helpers/impl/gru.cpp's 10-argument gruCell). No iArgs/tArgs/bArgs: the contract is the operand/output roles and
// native's own shape validation (gruCell.cpp's gruCell body).
// ---------------------------------------------------------------------------

struct GruCellContract {
  static constexpr int kNumInputs = 6;
  static constexpr int kNumOutputs = 4;

  // Empty iff native's own input/output shape validation passes.
  std::string reason;
  bool supported() const { return reason.empty(); }

  // Inputs: x [bS, nIn], hI [bS, nU], Wru [nIn+nU, 2nU] (rows [0, nIn) input, [nIn, nIn+nU) recurrent; columns
  // [0, nU) reset, [nU, 2nU) update), Wc [nIn+nU, nU] (same row split), bru [2nU] (reset, update), bc [nU].
  int xInput = 0;
  int hIInput = 1;
  int wruInput = 2;
  int wcInput = 3;
  int bruInput = 4;
  int bcInput = 5;
  // Outputs, all [bS, nU]: reset gate r, update gate u, cell candidate c, cell output h.
  int rOutput = 0;
  int uOutput = 1;
  int cOutput = 2;
  int hOutput = 3;

  LongType bS = 0;
  LongType nIn = 0;
  LongType nU = 0;
};

// The decode over the call's input and output shapes (null entries are absent operands).
GruCellContract decodeGruCellContract(const std::vector<const LongType*>& inputShapes,
                                      const std::vector<const LongType*>& outputShapes);

// ---------------------------------------------------------------------------
// static_rnn / dynamic_rnn (generic/nn/recurrent/staticRNN.cpp, dynamicRNN.cpp; Elman cells,
// CUSTOM_OP_IMPL(..., 4, 2, false, 0, 0)).
// ---------------------------------------------------------------------------

// ElmanRnnKind now lives in ElmanRnnKind.h (KernelSpec::elmanRnnKind names it
// on a row without KernelSpec.h pulling in this contract header); included
// transitively via the header include above.

struct ElmanRnnContract {
  std::string reason;
  bool supported() const { return reason.empty(); }

  ElmanRnnKind kind = ElmanRnnKind::STATIC_RNN;
  // static_rnn: always [time, bS, nIn]. dynamic_rnn: IArg 0 != 0 is [time, bS, ...], otherwise (and when absent)
  // [bS, time, ...].
  bool timeMajor = true;

  // Operand roles (input index, -1 when absent): x, Wx, Wh, b always 0..3; input #4 is h0 when rank 2 and
  // maxTimeStep otherwise (width 5); width 6 is h0 = #4, maxTimeStep = #5.
  int xInput = 0;
  int wxInput = 1;
  int whInput = 2;
  int bInput = 3;
  int h0Input = -1;
  int maxTimeStepInput = -1;
  int numInputs = 0;

  // Outputs: h (whole sequence) and hFinal.
  int hOutput = 0;
  int hFinalOutput = 1;
};

// The decode over frozen arguments and the call's input ranks (input #4's rank selects its role).
ElmanRnnContract decodeElmanRnnContract(ElmanRnnKind kind, const LongType* iArgs, int numIArgs,
                                        const std::vector<int>& inputRanks);

// ---------------------------------------------------------------------------
// affine_grid / grid_sample (generic/images/affine_grid.cpp, grid_sample.cpp; CUSTOM_OP_IMPL(..., 2, 1, false, 0, -2)).
// ---------------------------------------------------------------------------

// SpatialTransformerKind and spatialTransformerKindName: SpatialTransformerKind.h.
// One contract for the eager helper call (describeEagerSpatialTransformerContract: roles and bound NDArrays) and
// the slot (describeSpatialTransformerContract: roles, extents and storage, no arrays) -- the latter is what the
// SPATIAL_TRANSFORM/1 delegation region projects (SpatialTransformRegionMapping.h).
struct SpatialTransformerContract {
  std::string reason;
  bool supported() const { return reason.empty(); }

  SpatialTransformerKind kind = SpatialTransformerKind::NONE;
  // affine_grid IArg 0 / grid_sample IArg 2 (absent = false).
  bool alignCorners = false;
  // grid_sample IArg 0: 0 = bilinear, 1 = nearest, 2 = bicubic (absent = 0).
  int mode = 0;
  // grid_sample IArg 1: 0 = zeros, 1 = border, 2 = reflection (absent = 0).
  int paddingMode = 0;

  // Operand roles: affine_grid theta = 0, size = 1; grid_sample input = 0, grid = 1 (-1 for the other op's roles).
  int thetaInput = -1;
  int sizeInput = -1;
  int dataInput = -1;
  int gridInput = -1;
  int numInputs = 0;

  // Slot geometry (describeSpatialTransformerContract only). spatialRank is 2 ([N,2,3] theta / rank-4 data) or 3
  // ([N,3,4] theta / rank-5 data). affine_grid: batch and outputSpatial (the grid's {H, W} or {D, H, W}); its size
  // operand is read only by the shape function, so the region never binds it. grid_sample: batch, channels,
  // inputSpatial (the data's spatial extents) and outputSpatial (the grid's).
  int spatialRank = 0;
  LongType batch = 0;
  LongType channels = 0;
  std::vector<LongType> inputSpatial;
  std::vector<LongType> outputSpatial;
  // One floating type: theta and the grid output (affine_grid), or input, grid and output (grid_sample), or the input
  // and output (deformable_conv2d, whose other operands are value inputs converted to it, ADR-0131).
  DataType storage = DataType::UNKNOWN;

  // deformable_conv2d (generic/nn/convo/deformable_conv2d.cpp, CUSTOM_OP_IMPL(deformable_conv2d, 3, 1, false, 0, 11)):
  // input = dataInput (0), weights 1, offsets 2, bias 3 and mask 4, each -1 when absent (an omitted or empty bias or
  // mask is absent, as the op reads it). channels is C, outChannels the weights' leading extent, inputSpatial {H, W},
  // outputSpatial {oH, oW}; biasShape is the bias's own shape (its element oc is output channel oc's).
  int weightInput = -1;
  int offsetInput = -1;
  int biasInput = -1;
  int maskInput = -1;
  // iArgs 0-10: kH, kW, sH, sW, pH, pW, dH, dW, groups, offsetGroups, isNCHW.
  LongType kernelH = 0;
  LongType kernelW = 0;
  LongType strideH = 0;
  LongType strideW = 0;
  LongType padH = 0;
  LongType padW = 0;
  LongType dilationH = 0;
  LongType dilationW = 0;
  LongType groups = 0;
  LongType offsetGroups = 0;
  bool channelsFirst = true;
  LongType outChannels = 0;
  std::vector<LongType> biasShape;
  // The fold's arithmetic type, native's AccT (simdOps::AggregateType<T>: FLOAT32 for HALF/BFLOAT16, else storage).
  DataType accumulator = DataType::UNKNOWN;
};

// The op's own iArg decode, shared by the eager and slot describers.
SpatialTransformerContract decodeSpatialTransformerContract(SpatialTransformerKind kind, const LongType* iArgs,
                                                            int numIArgs, int numInputs);

// The slot's contract: the iArg decode plus the operand roles, extents and the one storage type, checked against
// the native ops' own shape functions (affine_grid output [N, spatial..., spatialRank], always FLOAT32 per its shape
// function; grid_sample output [N, C, gridSpatial...] in the input's type; deformable_conv2d [B, oC, oH, oW] or
// [B, oH, oW, oC] in the input's type). `emptyInputs[i]` != 0 marks input i an empty array (SlotOperand::empty());
// an input with a zero extent is empty as well. `reason` names the first mismatch.
SpatialTransformerContract describeSpatialTransformerContract(SpatialTransformerKind kind,
                                                              const std::vector<std::vector<LongType>>& inputShapes,
                                                              const std::vector<DataType>& inputTypes,
                                                              const std::vector<LongType>& outputShape,
                                                              DataType outputType, const std::vector<LongType>& iArgs,
                                                              const std::vector<uint8_t>& emptyInputs = {});

// deformable_conv2d: the largest |o * stride - pad + k * dilation| over o in [0, outExtent) and k in [0, kernel), the
// magnitude of the position integer I (the expression is linear in o and in k, so its extremes are at the corners).
// describeSpatialTransformerContract bounds it below 2^53; SpatialTransformStageHooks.h's deformablePositionsEmulated
// reads it.
LongType deformablePositionMagnitude(LongType outExtent, LongType kernel, LongType stride, LongType pad,
                                     LongType dilation);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_RECURRENTLAYERCONTRACT_H
