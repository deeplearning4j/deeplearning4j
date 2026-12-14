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

#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <graph/kernelspec/DenseRecurrenceContract.h>
#include <graph/kernelspec/FmaSumContraction.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/RecurrentLayerContract.h>
#include <graph/kernelspec/impl/KernelSpecBuiltinRegistration.h>

#include <cmath>

namespace sd {
namespace kernelspec {

namespace {

// Shared ONNX activation id alpha/beta usage (generic/nn/recurrent/
// lstmLayer.cpp's gateActHasAlpha/gateActHasBeta table, reused verbatim by
// gru's own fixed-slot T_ARGs): ids 3 (AFFINE), 4 (LEAKY_RELU), 5
// (THRESHOLDED_RELU), 6 (SCALED_TANH), 8 (ELU) read alpha; only 3 and 6 also
// read beta.
bool idHasAlpha(int id) { return id == 3 || id == 4 || id == 5 || id == 6 || id == 8; }
bool idHasBeta(int id) { return id == 3 || id == 6; }

std::vector<double> activationScalars(int opId, double alpha, double beta) {
  if (denseRecurrenceActivationNeedsAggregate(opId, alpha, beta)) return {alpha, beta};
  if (idHasBeta(opId)) return {alpha, beta};
  if (idHasAlpha(opId)) return {alpha};
  return {};
}

// Native promotes a FLOAT32 left operand to a FLOAT32 accumulator, a DOUBLE
// one to DOUBLE, and a HALF/BFLOAT16 one through AggregateType<T> (which
// widens to FLOAT32) -- the same promotion MatmulContract.h's own
// accumulatorType documents. Recurrent data operands (x, Wx, Wh, b, hI, cI)
// share one dtype by native contract. An optional SRU mask is still included
// in input-type resolution so a wider mask type is never narrowed. The fold is
// FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32 over every input type
// (doubleOrFloat32Accumulator); an empty list resolves like a non-DOUBLE one.
DataType resolveAccumulatorType(const std::vector<DataType>& inputTypes) {
  DataType accumulator = DataType::UNKNOWN;
  for (DataType t : inputTypes) accumulator = doubleOrFloat32Accumulator({accumulator, t});
  return doubleOrFloat32Accumulator(accumulator);
}

}  // namespace

bool denseRecurrenceActivationNeedsAggregate(int opId, double alpha, double beta) {
  if (opId != static_cast<int>(DenseRecurrenceActivationId::HARD_SIGMOID)) return false;
  return static_cast<float>(alpha) != 0.2f || static_cast<float>(beta) != 0.5f;
}

// Every case binds the same named equation its native functor's own
// KernelSpec row (KernelSpecOpTable.cpp / KernelSpecPilots.cpp /
// KernelSpecFusedMembers.cpp, all via KernelSpecBuiltinRegistration.h) binds,
// with operands substituted from this contract's own ExprGraph/scalarBase --
// never a second statement of the functor's math. g.scalarParam(scalarBase)
// is raw (unrounded); callers that need it rounded to storage type T before
// use (the same rounding each row applies to its own tArgs) wrap it in
// storageRound() here exactly as that row does.
Expr denseRecurrenceActivation(ExprGraph& g, int opId, Expr x, int scalarBase) {
  switch (static_cast<DenseRecurrenceActivationId>(opId)) {
    case DenseRecurrenceActivationId::TANH:
      return sdTanh(x);
    case DenseRecurrenceActivationId::RELU:
      return relu(x);
    case DenseRecurrenceActivationId::SIGMOID:
      return sigmoid(x);
    case DenseRecurrenceActivationId::AFFINE:
      return affineEquation(x, g.scalarParam(scalarBase), g.scalarParam(scalarBase + 1));
    case DenseRecurrenceActivationId::LEAKY_RELU:
      return leakyReluEquation(x, storageRound(g.scalarParam(scalarBase)));
    case DenseRecurrenceActivationId::THRESHOLDED_RELU:
      return thresholdedReluEquation(x, g.scalarParam(scalarBase));
    case DenseRecurrenceActivationId::SCALED_TANH:
      return scaledTanhEquation(x, g.scalarParam(scalarBase), g.scalarParam(scalarBase + 1));
    case DenseRecurrenceActivationId::HARD_SIGMOID:
      return hardSigmoid(x);
    case DenseRecurrenceActivationId::ELU:
      return eluEquation(x, storageRound(g.scalarParam(scalarBase)));
    case DenseRecurrenceActivationId::SOFTSIGN:
      // gru.cpp and lstmLayer.cpp widen HALF/BFLOAT16 pre-activations to FLOAT32 before
      // calling transform::SoftSign and narrow once on gate store, so (1 + |x|) stays at
      // compute precision without premature storageRound before division.
      return x / (g.c(1.0) + abs(x));
    case DenseRecurrenceActivationId::SOFTPLUS:
      return softplus(x);
  }
  return x;
}

namespace {

// The slot's own sources: input i is source i, output k is source
// slot.inputs.size() + k.
int inputSource(int input) { return input; }
int outputSource(const SlotDescriptor& slot, int output) { return static_cast<int>(slot.inputs.size()) + output; }
int numInputsOf(const SlotDescriptor& slot) { return static_cast<int>(slot.inputs.size()); }
int numOutputsOf(const SlotDescriptor& slot) { return static_cast<int>(slot.outputs.size()); }

Expr denseRecurrenceActivationFor(ExprGraph& g, int opId, Expr x, int scalarBase, bool customHardSigmoid) {
  if (customHardSigmoid) {
    // helpers/impl/lstmLayer.cpp lstmHardSigmoid_: Affine(alpha, beta) then ClipByValue(0, 1)
    // in AggregateType<T>, narrowed once at gate store (no intermediate storageRound).
    return clamp(g.scalarParam(scalarBase) * x + g.scalarParam(scalarBase + 1), g.c(0.0), g.c(1.0));
  }
  return denseRecurrenceActivation(g, opId, x, scalarBase);
}

// gateActivation / outActivation: always a single-input activation(x) graph,
// reused verbatim for every "sigmoid-class"/"output-class" gate of every op.
ExprGraph singleInputActivationGraph(int opId, bool customHardSigmoid = false) {
  return exprGraphOf([=](ExprGraph& g) { return denseRecurrenceActivationFor(g, opId, g.input(0), 0, customHardSigmoid); });
}

// gru's reset/update gate activation (gruActivate's ru-block call,
// helpers/impl/gru.cpp's gruTimeLoop, gruActivate itself): activation(x) when
// no per-gate clip is configured, else activation(clamp(x,-clip,clip)) --
// native clips the WHOLE combined [r,u] preactivation block with one
// LstmClip call before the shared activation, which is elementwise-identical
// to clamping each element independently since clip/clamp never mixes
// adjacent elements. Kept distinct from singleInputActivationGraph (never an
// overload of it) so lstmLayer's existing gate/out call sites -- which never
// clip here, lstmLayer's own clip is purely in stateCombine below -- stay
// textually untouched. scalarParam(0) is the clip bound when hasClip, so the
// activation id's own alpha/beta shift to scalarBase=1; describeGru prepends
// clip to p.gateScalars to match.
ExprGraph gruGateActivationGraph(int gateAct, bool hasClip, bool customHardSigmoid = false) {
  return exprGraphOf([=](ExprGraph& g) {
    Expr x = g.input(0);
    const int scalarBase = hasClip ? 1 : 0;
    if (hasClip) x = clamp(x, -g.scalarParam(0), g.scalarParam(0));
    return denseRecurrenceActivationFor(g, gateAct, x, scalarBase, customHardSigmoid);
  });
}

// cellActivation bindings -- see DenseRecurrenceProgram::cellActivation's
// banner comment in DenseRecurrenceContract.h for the full per-kind input
// binding this mirrors exactly.
ExprGraph cellActivationSingleInput(int opId, bool customHardSigmoid = false) {
  return exprGraphOf([=](ExprGraph& g) { return denseRecurrenceActivationFor(g, opId, g.input(0), 0, customHardSigmoid); });
}

ExprGraph cellActivationIdentity() {
  return exprGraphOf([](ExprGraph& g) { return g.input(0); });
}

// gru, linearBeforeReset == false: activation((zc_x + zc_h) + bRc) when bRc
// is wired, else activation(zc_x + zc_h) -- zc_h already (r*hI)-gated by
// candidateRecurrentProjection's own leftPrologue, but NOT yet bias-shifted:
// native (helpers/impl/gru.cpp's gruTimeLoop candidate block) computes `cAssign = rhIWhC +// tempView2(xc)` FIRST and only then, if bRc != nullptr, `withBias = cAssign
// + bRc` -- i.e. (rhIWhC + xc) + bRc, bRc added to the FULL sum, never to
// rhIWhC alone. Binding bRc inside zc_h (so the driver's hSide pre-adds it to
// the candidate GEMM before this graph ever sees zc_x) would instead compute
// zc_x + (zc_h + bRc) -- the same three terms, but IEEE754 addition is only
// commutative pairwise, not associative across three, so that reordering is
// not bit-exact with native under extreme magnitudes. hasBRc is fixed at
// describe-time (whether this gru's bRc input is wired at all, mirroring
// args.bRcInput >= 0 / c.bRcSrc in describeGru) so the graph's own input
// arity -- 2 without bRc, 3 with it -- matches exactly what the driver passes
// at each call site (DenseRecurrenceTemplates.h's emitDenseRecurrenceProgram,
// both the bounded and runtime-loop GRU candidate branches), never a
// spurious "+0.0" that would also flip a -0.0 zc_x+zc_h result's sign when
// bRc is absent. hasClip mirrors gruGateActivationGraph's convention above:
// native's gruActivate clip call on the candidate block
// (helpers/impl/gru.cpp's gruTimeLoop, slot 4) clamps zc (the full, already-biased
// sum) before activation; scalarParam(0) is the clip bound when present,
// shifting the activation id's own alpha/beta to scalarBase=1.
ExprGraph gruCellActivationNotLinearBeforeReset(int cellAct, bool hasClip, bool hasBRc, bool customHardSigmoid = false) {
  return exprGraphOf([=](ExprGraph& g) {
    Expr zc = g.input(0) + g.input(1);
    if (hasBRc) zc = zc + g.input(2);
    const int scalarBase = hasClip ? 1 : 0;
    if (hasClip) zc = clamp(zc, -g.scalarParam(0), g.scalarParam(0));
    return denseRecurrenceActivationFor(g, cellAct, zc, scalarBase, customHardSigmoid);
  });
}

// gru, linearBeforeReset == true: activation(zc_x + r * zc_h), zc_h the
// UN-gated linear recurrent term (recurrentProjection's own candidate
// slice). Same clip convention as the not-linearBeforeReset variant above.
ExprGraph gruCellActivationLinearBeforeReset(int cellAct, bool hasClip, bool customHardSigmoid = false) {
  return exprGraphOf([=](ExprGraph& g) {
    Expr zc = g.input(0) + g.input(2) * g.input(1);
    const int scalarBase = hasClip ? 1 : 0;
    if (hasClip) zc = clamp(zc, -g.scalarParam(0), g.scalarParam(0));
    return denseRecurrenceActivationFor(g, cellAct, zc, scalarBase, customHardSigmoid);
  });
}

// stateCombine bindings -- see DenseRecurrenceProgram::stateCombine's banner
// comment for the full per-kind input binding.
// f*cPrev and i*gate (lstm), (1-u)*c and u*hPrev (gru), f*cPrev and
// (1-f)*rawCandidate (sru), r*activatedState and (1-r)*xRaw (sru output)
// are each their own product, stored as their own native array
// (helpers/impl/lstmLayer.cpp's own zfMulCI/ziMulZg-style separate
// statements, mirrored by gru/sru's native cell helpers) before the add --
// the same ambiguous two-product ADD FmaSumContraction declines without a
// stated boundary. materializedSum states that native never fuses these
// into one FMA. Each product, and gru's 1-u, is a T-typed NDArray of its own
// in native (lstmLayer.cpp's zfMulCI / ziMulZg; gru.cpp's uTimesHi, oneMinusU,
// oneMinusUTimesC), so each is a storageRound here, as in sru's combines below.
ExprGraph lstmLayerStateCombine(bool hasCellClip) {
  return exprGraphOf([=](ExprGraph& g) {
    Expr i = g.input(0), f = g.input(1), gate = g.input(2), cPrev = g.input(3);
    Expr c = materializedSum(storageRound(f * cPrev), storageRound(i * gate));
    if (hasCellClip) c = clamp(c, -g.scalarParam(0), g.scalarParam(0));
    return c;
  });
}

ExprGraph gruStateCombine() {
  return exprGraphOf([](ExprGraph& g) {
    Expr u = g.input(0), c = g.input(1), hPrev = g.input(2);
    Expr oneMinusUpdate = storageRound(1.0 - u);
    return materializedSum(storageRound(oneMinusUpdate * c), storageRound(u * hPrev));
  });
}

// Native sruCell materializes every pointwise primitive as a T-typed NDArray:
// f*c0, 1-f, (1-f)*z, then the separately materialized sum. Keep each storage
// boundary explicit in the shared equation so every emitter sees the same math.
ExprGraph sruStateCombine() {
  return exprGraphOf([](ExprGraph& g) {
    Expr f = g.input(0), rawCandidate = g.input(1), cPrev = g.input(2);
    Expr forgetProduct = storageRound(f * cPrev);
    Expr oneMinusForget = storageRound(1.0 - f);
    Expr candidateProduct = storageRound(oneMinusForget * rawCandidate);
    return materializedSum(forgetProduct, candidateProduct);
  });
}

// outputCombine bindings.
ExprGraph lstmLayerOutputCombine() {
  return exprGraphOf([](ExprGraph& g) { return g.input(0) * g.input(1); });
}

// The residual output follows the same native pointwise T boundaries: r*tanh(c),
// 1-r, (1-r)*x, and a separate sum.
ExprGraph sruOutputCombine() {
  return exprGraphOf([](ExprGraph& g) {
    Expr r = g.input(0), activatedState = g.input(1), xRaw = g.input(2);
    Expr resetProduct = storageRound(r * activatedState);
    Expr oneMinusReset = storageRound(1.0 - r);
    Expr residualProduct = storageRound(oneMinusReset * xRaw);
    return materializedSum(resetProduct, residualProduct);
  });
}

// The (r * left) leftPrologue gru's candidateRecurrentProjection needs when
// linearBeforeReset == false: the K-contraction consumes r_t * h_{t-1},
// never h_{t-1} unmodified -- the same leftPrologue mechanism
// rms_norm_linear uses for its own gamma scale (ContractTemplates.h).
ExprGraph gateGatedLeftPrologue() {
  return exprGraphOf([](ExprGraph& g) { return g.input(0) * g.input(1); });
}

DenseRecurrenceContract declineContract(std::string reason, const KernelSpec* row) {
  DenseRecurrenceContract c;
  c.row = row;
  c.reason = std::move(reason);
  return c;
}

//
// lstmLayer: generic/nn/recurrent/lstmLayer.cpp.
// CUSTOM_OP_IMPL(lstmLayer, 3, 1, false, 1, 5): x, Wx, Wr mandatory; then b,
// seqLen, hI, cI, Wp optional in that exact conditional order.
// IArg(dataFormat=0, directionMode=1, gateAct=2, cellAct=3, outAct=4).
// BArg(hasBiases=0, hasSeqLen=1, hasInitH=2, hasInitC=3, hasPH=4,
// retFullSeq=5, retLastH=6, retLastC=7). TArg(cellClip=0, then alpha/beta
// per gate/cell/out via the exact dynamic `count` algorithm reproduced
// below). Weight shapes: Wx[nIn,4*nOut], Wr[nOut,4*nOut], gate order i,f,g,o
// ("g" is the cell candidate, native's own comment calls it "c'").
//
DenseRecurrenceContract describeLstmLayer(const SlotDescriptor& slot, const std::vector<DataType>& inputTypes,
                                          DataType outputType, const KernelSpec* row) {
  // The one lstmLayer argument decode (RecurrentLayerContract.h, mirroring
  // the native op exactly); this contract only narrows what it lowers on top.
  bool* bArgs = new bool[slot.bArgs.empty() ? 1 : slot.bArgs.size()];
  for (size_t i = 0; i < slot.bArgs.size(); ++i) bArgs[i] = slot.bArgs[i] != 0;
  const LstmLayerContract args =
      decodeLstmLayerContract(slot.iArgs.data(), static_cast<int>(slot.iArgs.size()), slot.tArgs.data(),
                              static_cast<int>(slot.tArgs.size()), bArgs, static_cast<int>(slot.bArgs.size()),
                              numInputsOf(slot));
  delete[] bArgs;
  if (!args.supported()) return declineContract(args.reason, row);
  const int dataFormat = args.dataFormat;
  const int directionMode = args.directionMode;
  const int gateAct = args.gateAct;
  const int cellAct = args.cellAct;
  const int outAct = args.outAct;

  // ADR-0159 item E: dataFormat and directionMode are carried, not declined.
  // The contract states the whole op (c.direction / c.dataFormat below) so a delegation vendor
  // whose RNN primitive expresses batch-major data or a bidirectional layer (cuDNN, oneDNN) keeps
  // the coverage its hand PLATFORM_CHECK had; the translated step loop, which is forward TNS only,
  // declines everything else in its own admission (CarriedStageHooks.cpp's denseRecurrenceReason).

  const bool hasBiases = args.hasBiases;
  const bool hasInitH = args.hasInitH;
  const bool hasInitC = args.hasInitC;
  const bool retFullSeq = args.retFullSeq;
  const bool retLastH = args.retLastH;
  const bool retLastC = args.retLastC;

  // ADR-0159 item E: hasSeqLen is no longer declined here. The contract
  // carries the full semantics (seqLenMaskSrc below) and each vendor's own capability() decides
  // whether it can express per-batch sequence lengths (cuDNN's v8 RNN API can; oneDNN cannot and
  // declines exactly as it always has) -- the shared plan-compiled contract must not erase a
  // vendor capability by declining on its behalf. Native execution (the decline path below for
  // whatever NO vendor expresses) stays correct either way.
  // R4-2: peephole connections (Wp) are carried, not declined -- wired below
  // (c.wpSrc) once c exists, and lstmLayerStepAlgebra below sets p.hasPeephole
  // so DenseRecurrenceTemplates.h knows to inject the Wpi/Wpf/Wpo terms.

  const double cellClip = args.cellClip;
  // Native helpers/impl/lstmLayer.cpp applyActivation / lstmHardSigmoid_ holds
  // activation alpha/beta as `const float` (matching RowGraph.cpp's lstmLayer_bp
  // and LstmLayerActivationRegressionTest); round to float once here so DOUBLE
  // lstmLayer forward agrees bit-for-bit with native and lstmLayer_bp.
  const double gateAlpha = static_cast<double>(static_cast<float>(args.gateAlpha));
  const double gateBeta = static_cast<double>(static_cast<float>(args.gateBeta));
  const double cellAlpha = static_cast<double>(static_cast<float>(args.cellAlpha));
  const double cellBeta = static_cast<double>(static_cast<float>(args.cellBeta));
  const double outAlpha = static_cast<double>(static_cast<float>(args.outAlpha));
  const double outBeta = static_cast<double>(static_cast<float>(args.outBeta));

  DenseRecurrenceContract c;
  c.row = row;
  c.direction = static_cast<DenseRecurrenceDirection>(directionMode);
  c.dataFormat = static_cast<DenseRecurrenceDataFormat>(dataFormat);
  c.gateAct = gateAct;
  c.cellAct = cellAct;
  c.outAct = outAct;
  c.gateAlpha = gateAlpha; c.gateBeta = gateBeta;
  c.cellAlpha = cellAlpha; c.cellBeta = cellBeta;
  c.outAlpha = outAlpha; c.outBeta = outBeta;
  c.clipValue = cellClip;

  // Input wiring: the decode's operand roles (x, Wx, Wr, then b, seqLen, hI, cI
  // in native's conditional order; Wp is still declined above, so it never
  // consumes a wiring slot, but seqLen now does when args.hasSeqLen -- decode
  // already folds that into args.numInputs via decodeLstmLayerContract's own
  // conditional `input` walk, so no re-derivation is needed here). Validate the
  // exact count BEFORE indexing inputSourceIndices (sized to numInputs) --
  // never index past it on a malformed/declined wiring.
  if (numInputsOf(slot) != args.numInputs) {
    return declineContract("lstmLayer: wiring input count does not match the decoded BArg flags", row);
  }
  c.xSrc = inputSource(args.xInput);
  c.wxSrc = inputSource(args.wxInput);
  c.whSrc = inputSource(args.wrInput);
  if (hasBiases) c.bSrc = inputSource(args.bInput);
  if (args.hasSeqLen) {
    c.seqLenMaskSrc = inputSource(args.seqLenInput);
    // Wiring-index for RowDispatchSelect.cpp's constant-source check -- see
    // DenseRecurrenceContract.h's own field comment.
    c.seqLenWiringIndex = args.seqLenInput;
  }
  if (hasInitH) c.hISrc = inputSource(args.hIInput);
  if (hasInitC) c.cISrc = inputSource(args.cIInput);
  if (args.hasPH) c.wpSrc = inputSource(args.wpInput);

  // Output wiring: the decode's output roles (h, hL, cL in DECLARE_SHAPE_FN(
  // lstmLayer)'s conditional SHAPELIST order). Validate the count first.
  if (numOutputsOf(slot) != args.numOutputs) {
    return declineContract("lstmLayer: wiring output count does not match the decoded BArg flags", row);
  }
  if (retFullSeq) c.outSlot = outputSource(slot, args.hOutput);
  if (retLastH) {
    c.hasLastH = true;
    c.lastHSlot = outputSource(slot, args.hLOutput);
  }
  if (retLastC) {
    c.hasLastC = true;
    c.lastCSlot = outputSource(slot, args.cLOutput);
  }

  DenseRecurrenceProgram& p = c.program;
  p.kind = DenseRecurrenceOpKind::LSTM_LAYER;
  p.numGates = 4;
  p.hasPeephole = args.hasPH;
  const DataType accType = resolveAccumulatorType(inputTypes);
  p.accumulatorType = accType;
  p.outputType = outputType;
  // Physical runtime scratch: a two-slot h ping-pong ring plus one c slot,
  // per pass -- 3 slots unidirectional/BACKWARD (one pass), 6 for any
  // bidirectional mode (SUM/CONCAT/EXTRA_DIM, directionMode >= 2: two fully
  // independent passes, DenseRecurrenceTemplates.h's own per-pass stride).
  p.scratchRequest.slotCount = directionMode >= 2 ? 6 : 3;
  p.scratchRequest.dtype = accType;

  p.inputProjection = matmulGemmProgram(1.0, 0.0, accType);
  p.hasRecurrentProjection = true;
  p.recurrentProjection = matmulGemmProgram(1.0, 0.0, accType);

  lstmLayerStepAlgebra(p, gateAct, gateAlpha, gateBeta, cellAct, cellAlpha, cellBeta, outAct, outAlpha,
                       outBeta, cellClip);
  return c;
}

//
// gru: generic/nn/recurrent/gru.cpp. CUSTOM_OP_IMPL(gru, 5, 1, false, 0, 0):
// x, hI, Wx, Wh, b mandatory (bias is NEVER optional for gru); bRc optional
// (input 5, present iff block.width() - hasSeqLen == 6); seqLen optional,
// always last. Gate order [reset, update, cell]. B_ARG(0) = linearBeforeReset
// (default true when no BArgs at all). Activation ids/clip come from a FIXED
// 5-TArg layout (gruParameters()): T_ARG(0) = clip (sentinel < 0 means
// absent, NOT lstmLayer's sentinel-0 convention), T_ARG(1)/T_ARG(2) =
// gateAlpha/gateBeta, T_ARG(3)/T_ARG(4) = cellAlpha/cellBeta, read
// unconditionally (no HasAlpha/HasBeta gating of the TArg layout itself --
// unused slots are simply ignored by whichever activation id doesn't read
// them). Weight shapes: Wx[nIn,3*nOut], Wh[nOut,3*nOut], b[3*nOut],
// bRc[nOut].
//
DenseRecurrenceContract describeGru(const SlotDescriptor& slot, const std::vector<DataType>& inputTypes,
                                    DataType outputType, const KernelSpec* row) {
  // The one gru argument decode (RecurrentLayerContract.h, mirroring the
  // native op exactly); this contract only narrows what it lowers on top.
  bool* bArgs = new bool[slot.bArgs.empty() ? 1 : slot.bArgs.size()];
  for (size_t i = 0; i < slot.bArgs.size(); ++i) bArgs[i] = slot.bArgs[i] != 0;
  const GruContract args =
      decodeGruContract(slot.iArgs.data(), static_cast<int>(slot.iArgs.size()), slot.tArgs.data(),
                        static_cast<int>(slot.tArgs.size()), bArgs, static_cast<int>(slot.bArgs.size()),
                        numInputsOf(slot));
  delete[] bArgs;
  if (!args.supported()) return declineContract(args.reason, row);
  // ADR-0159 item E: hasSeqLen is no longer declined here, matching
  // lstmLayer's resolution above -- the contract carries the full semantics (seqLenMaskSrc
  // below) and each vendor's capability() decides whether it can express per-batch sequence
  // lengths.

  const bool linearBeforeReset = args.linearBeforeReset;

  // With no activation args the decode reports native's params.empty()
  // plain-sigmoid/tanh fast path (gateAct SIGMOID, cellAct TANH, clip -1).
  // gru's own sentinel convention is clip < 0 means absent (NOT lstmLayer's
  // sentinel-0 convention, see the CUSTOM_OP_IMPL banner above).
  const int gateAct = args.gateAct;
  const int cellAct = args.cellAct;
  const double gateAlpha = args.gateAlpha, gateBeta = args.gateBeta;
  const double cellAlpha = args.cellAlpha, cellBeta = args.cellBeta;
  const double clip = args.clip;
  const bool hasClip = clip >= 0.0;
  const bool customGateHardSigmoid = denseRecurrenceActivationNeedsAggregate(gateAct, gateAlpha, gateBeta);
  const bool customCellHardSigmoid = denseRecurrenceActivationNeedsAggregate(cellAct, cellAlpha, cellBeta);

  DenseRecurrenceContract c;
  c.row = row;
  c.gateAct = gateAct;
  c.cellAct = cellAct;
  c.gateAlpha = gateAlpha; c.gateBeta = gateBeta;
  c.cellAlpha = cellAlpha; c.cellBeta = cellBeta;
  c.clipValue = clip;
  c.linearBeforeReset = linearBeforeReset;

  // Input wiring: the decode's operand roles (x, hI, Wx, Wh, b, then bRc and
  // seqLen, each optional). The decode already required 5 or 6 float inputs
  // plus the optional trailing seqLen slot, so every role index is within
  // numInputs.
  c.xSrc = inputSource(args.xInput);
  c.hISrc = inputSource(args.hIInput);
  c.wxSrc = inputSource(args.wxInput);
  c.whSrc = inputSource(args.whInput);
  c.bSrc = inputSource(args.bInput);
  if (args.bRcInput >= 0) c.bRcSrc = inputSource(args.bRcInput);
  if (args.hasSeqLen) {
    c.seqLenMaskSrc = inputSource(args.seqLenInput);
    // Wiring-index for RowDispatchSelect.cpp's constant-source check -- see
    // DenseRecurrenceContract.h's own field comment and describeLstmLayer's identical line above.
    c.seqLenWiringIndex = args.seqLenInput;
  }

  if (numOutputsOf(slot) != 1) {
    return declineContract("gru: expected exactly one output", row);
  }
  c.outSlot = outputSource(slot, args.hOutput);

  DenseRecurrenceProgram& p = c.program;
  p.kind = DenseRecurrenceOpKind::GRU;
  p.numGates = 3;
  const DataType accType = resolveAccumulatorType(inputTypes);
  p.accumulatorType = accType;
  p.outputType = outputType;
  // Physical runtime scratch: two ping-pong slots for GRU's h state, plus one
  // per-step reset-gated h slot when linearBeforeReset == false so candidate
  // hSide reads r_k * h_{t-1,k} in O(1) instead of recomputing resetAt per (h, k).
  p.scratchRequest.slotCount = linearBeforeReset ? 2 : 3;
  p.scratchRequest.dtype = accType;

  p.inputProjection = matmulGemmProgram(1.0, 0.0, accType);
  p.hasRecurrentProjection = true;
  p.recurrentProjection = matmulGemmProgram(1.0, 0.0, accType);

  p.gateActivation = gruGateActivationGraph(gateAct, hasClip, customGateHardSigmoid);
  p.gateScalars = activationScalars(gateAct, gateAlpha, gateBeta);
  // Clip occupies scalarParam(0) in gruGateActivationGraph/
  // gruCellActivation{Not,}LinearBeforeReset when hasClip; prepend so the
  // activation id's own alpha/beta (read at scalarBase=1 there) line up.
  if (hasClip) p.gateScalars.insert(p.gateScalars.begin(), clip);

  if (linearBeforeReset) {
    p.hasCandidateRecurrentProjection = false;
    p.cellActivation = gruCellActivationLinearBeforeReset(cellAct, hasClip, customCellHardSigmoid);
  } else {
    p.hasCandidateRecurrentProjection = true;
    p.candidateRecurrentProjection = matmulGemmProgram(1.0, 0.0, accType);
    p.candidateRecurrentProjection.leftPrologue = gateGatedLeftPrologue();
    p.candidateRecurrentProjection.numParams = 1;
    // args.bRcInput >= 0 is the exact same wiring decision that set c.bRcSrc
    // above; this graph's own input arity (2 vs 3) must agree with it so the
    // driver's per-call Values{...} list always matches what the graph reads.
    p.cellActivation = gruCellActivationNotLinearBeforeReset(cellAct, hasClip, args.bRcInput >= 0, customCellHardSigmoid);
  }
  p.cellScalars = activationScalars(cellAct, cellAlpha, cellBeta);
  if (hasClip) p.cellScalars.insert(p.cellScalars.begin(), clip);

  p.hasOutActivation = false;
  p.stateCombine = gruStateCombine();
  p.hasOutputCombine = false;

  return c;
}

//
// sru: generic/nn/recurrent/sru.cpp. CUSTOM_OP_IMPL(sru, 4, 2, false, 0, 0):
// x[bS,inSize,time] (batch-major, NOT the TNS layout gru/lstmLayer default
// to), w[3*inSize,inSize], b[2*inSize] (only forget/reset have a bias -- the
// raw candidate slice has none), c0[bS,inSize]; optional dropout mask (input
// 4, [bS,inSize]). No IArgs/TArgs/BArgs at all: activations are fixed
// (sigmoid forget/reset, tanh output), not configurable. Two outputs: h and
// c, both always produced (helpers/cpu/sru.cpp::sruCell): z = x * w^T
// (native's own per-cell helper receives w already transposed to
// [inSize,3*inSize]; the op's own stored weight is [3*inSize,inSize], so
// this contract's inputProjection reads it with transposeB); z[0:inSize] =
// raw candidate (no bias, no activation at this stage); z[inSize:2*inSize] +
// b[0:inSize] = forget preactivation; z[2*inSize:3*inSize] + b[inSize:2*inSize]
// = reset preactivation. c_t = f*c0 + (1-f)*rawCandidate. h_t =
// r*tanh(c_t) + (1-r)*x.
//
DenseRecurrenceContract describeSru(const SlotDescriptor& slot, const std::vector<DataType>& inputTypes,
                                    DataType outputType, const KernelSpec* row) {
  const int numInputs = numInputsOf(slot);
  if (numInputs != 4 && numInputs != 5) {
    return declineContract("sru: expected x,w,b,c0 and an optional dropout mask at input 4", row);
  }
  if (inputTypes.size() != static_cast<size_t>(numInputs)) {
    return declineContract("sru: input dtype metadata does not match the wired inputs", row);
  }
  if (numOutputsOf(slot) != 2) {
    return declineContract("sru: expected exactly 2 outputs (h,c)", row);
  }

  DenseRecurrenceContract c;
  c.row = row;
  c.xSrc = inputSource(0);
  c.wxSrc = inputSource(1);
  c.bSrc = inputSource(2);
  // c0: sru's only recurrent state is its CELL state c (DenseRecurrenceTemplates.h's bounded
  // path gates sru's initial-value read on `hasC = lstm || sru`, which reads s.cInit -- `hasH`
  // is lstm||gru only, so s.hInit is never read for sru at all). The shared geometry mapper
  // (CarriedStageHooks.cpp's denseRecurrenceGeometryOf: `s.hInit = dispatchInputOf(d, c.hISrc);
  // s.cInit = dispatchInputOf(d, c.cISrc);`) populates s.cInit from c.cISrc, not c.hISrc, so
  // wiring c0 into hISrc left s.cInit permanently unset (-1) and every compiled invocation
  // silently substituted g.constant(0.0) for c0 regardless of the caller's real initial state.
  c.cISrc = inputSource(3);
  if (numInputs == 5) c.maskSrc = inputSource(4);
  c.outSlot = outputSource(slot, 0);
  c.hasCellOutput = true;
  c.cellOutputSlot = outputSource(slot, 1);

  DenseRecurrenceProgram& p = c.program;
  p.kind = DenseRecurrenceOpKind::SRU;
  p.numGates = 3;
  const DataType accType = resolveAccumulatorType(inputTypes);
  p.accumulatorType = accType;
  p.outputType = outputType;
  // Physical runtime scratch: two ping-pong slots for SRU's c state.
  p.scratchRequest.slotCount = 2;
  p.scratchRequest.dtype = accType;

  p.inputProjection = matmulGemmProgram(1.0, 0.0, accType);
  p.inputProjectionTransposeB = true;
  p.hasRecurrentProjection = false;

  const int sigmoidId = static_cast<int>(DenseRecurrenceActivationId::SIGMOID);
  const int tanhId = static_cast<int>(DenseRecurrenceActivationId::TANH);
  p.gateActivation = singleInputActivationGraph(sigmoidId);
  p.cellActivation = cellActivationIdentity();
  p.stateCombine = sruStateCombine();

  p.hasOutActivation = true;
  p.outActivation = singleInputActivationGraph(tanhId);
  p.hasOutputCombine = true;
  p.outputCombine = sruOutputCombine();

  return c;
}

// Elman rnn cell: tanh((zx + zh) [+ bR]) -- zx the x-side accumulator with the input-side bias
// half already folded in by the lane's bias step, zh the recurrent accumulator, bR the
// recurrent-side bias half. Native's own order (helpers/impl/rnn.cpp rnnCell):
// ((x*Wx + b[0:nU]) + h*Wh) + b[nU:2nU], then tanh.
ExprGraph elmanCellActivation(bool hasBias) {
  return exprGraphOf([=](ExprGraph& g) {
    Expr z = g.input(0) + g.input(1);
    if (hasBias) z = z + g.input(2);
    return sdTanh(z);
  });
}

//
// static_rnn / dynamic_rnn: generic/nn/recurrent/staticRNN.cpp / dynamicRNN.cpp,
// CUSTOM_OP_IMPL(..., 4, 2, false, 0, 0), helpers/impl/rnn.cpp rnnTimeLoop. x, Wx[nIn,nU],
// Wh[nU,nU], b[2*nU] mandatory; then h0[bS,nU] and/or maxTimeStep[bS] (width 5 binds input 4
// by rank, width 6 binds both -- decodeElmanRnnContract). dynamic_rnn's IArg 0 selects
// time-major [time,bS,nIn]; otherwise [bS,time,nIn]; static_rnn is always time-major. Two
// outputs, always: h (the whole sequence, zero past each batch entry's maxTimeStep) and
// hFinal (the last valid step's h, h0 or zero for an empty sequence) -- lstmLayer's seqLen /
// hL semantics exactly.
//
DenseRecurrenceContract describeElmanRnn(const SlotDescriptor& slot, const std::vector<DataType>& inputTypes,
                                         DataType outputType, const KernelSpec* row) {
  const ElmanRnnKind kind = row->elmanRnnKind;
  // Input #4's rank selects its role (decodeElmanRnnContract).
  std::vector<int> inputRanks;
  inputRanks.reserve(slot.inputs.size());
  for (const SlotOperand& operand : slot.inputs) inputRanks.push_back(static_cast<int>(operand.shape.size()));
  const ElmanRnnContract args =
      decodeElmanRnnContract(kind, slot.iArgs.data(), static_cast<int>(slot.iArgs.size()), inputRanks);
  if (!args.supported()) return declineContract(args.reason, row);
  if (numOutputsOf(slot) != 2) return declineContract("Elman rnn: expected exactly 2 outputs (h, hFinal)", row);

  DenseRecurrenceContract c;
  c.row = row;
  c.cellAct = static_cast<int>(DenseRecurrenceActivationId::TANH);
  c.dataFormat = args.timeMajor ? DenseRecurrenceDataFormat::TNS : DenseRecurrenceDataFormat::NTS;
  c.direction = DenseRecurrenceDirection::FORWARD;

  c.xSrc = inputSource(args.xInput);
  c.wxSrc = inputSource(args.wxInput);
  c.whSrc = inputSource(args.whInput);
  c.bSrc = inputSource(args.bInput);
  c.splitBias = true;
  if (args.h0Input >= 0) c.hISrc = inputSource(args.h0Input);
  if (args.maxTimeStepInput >= 0) {
    c.seqLenMaskSrc = inputSource(args.maxTimeStepInput);
    // Wiring-index for RowDispatchSelect.cpp's constant-source check, as describeGru's.
    c.seqLenWiringIndex = args.maxTimeStepInput;
  }

  c.outSlot = outputSource(slot, args.hOutput);
  c.hasLastH = true;
  c.lastHSlot = outputSource(slot, args.hFinalOutput);

  DenseRecurrenceProgram& p = c.program;
  p.kind = DenseRecurrenceOpKind::ELMAN_RNN;
  p.numGates = 1;
  const DataType accType = resolveAccumulatorType(inputTypes);
  p.accumulatorType = accType;
  p.outputType = outputType;
  // Physical runtime scratch: two ping-pong slots for h (the cell's only state).
  p.scratchRequest.slotCount = 2;
  p.scratchRequest.dtype = accType;

  p.inputProjection = matmulGemmProgram(1.0, 0.0, accType);
  p.hasRecurrentProjection = true;
  p.recurrentProjection = matmulGemmProgram(1.0, 0.0, accType);

  // No gate: gateActivation stays empty and is never applied.
  p.cellActivation = elmanCellActivation(/*hasBias=*/true);
  p.stateCombine = cellActivationIdentity();
  p.hasOutActivation = false;
  p.hasOutputCombine = false;
  return c;
}

}  // namespace

void lstmLayerStepAlgebra(DenseRecurrenceProgram& p, int gateAct, double gateAlpha, double gateBeta,
                          int cellAct, double cellAlpha, double cellBeta, int outAct, double outAlpha,
                          double outBeta, double cellClip) {
  p.gateActivation =
      singleInputActivationGraph(gateAct, denseRecurrenceActivationNeedsAggregate(gateAct, gateAlpha, gateBeta));
  p.gateScalars = activationScalars(gateAct, gateAlpha, gateBeta);
  p.cellActivation =
      cellActivationSingleInput(cellAct, denseRecurrenceActivationNeedsAggregate(cellAct, cellAlpha, cellBeta));
  p.cellScalars = activationScalars(cellAct, cellAlpha, cellBeta);

  p.hasCellClip = cellClip != 0.0;
  p.cellClip = cellClip;
  p.stateCombine = lstmLayerStateCombine(p.hasCellClip);
  if (p.hasCellClip) p.stateScalars = {cellClip};

  p.hasOutActivation = true;
  p.outActivation =
      singleInputActivationGraph(outAct, denseRecurrenceActivationNeedsAggregate(outAct, outAlpha, outBeta));
  p.outScalars = activationScalars(outAct, outAlpha, outBeta);

  p.hasOutputCombine = true;
  p.outputCombine = lstmLayerOutputCombine();
}

DenseRecurrenceContract describeDenseRecurrenceContract(const SlotDescriptor& slot) {
  const KernelSpec* row = slotRow(slot);
  if (!slot.rejection.empty()) return declineContract(slot.rejection, row);
  if (row == nullptr || row->category != KernelCategory::FUSED_LLM ||
      row->denseRecurrenceExpansion == DenseRecurrenceExpansion::NONE) {
    return declineContract("the op has no DENSE_RECURRENCE row", row);
  }
  std::vector<DataType> inputTypes;
  inputTypes.reserve(slot.inputs.size());
  for (const SlotOperand& operand : slot.inputs) inputTypes.push_back(operand.type);
  const DataType outputType = slot.outputs.empty() ? DataType::UNKNOWN : slot.outputs.front().type;

  switch (row->denseRecurrenceExpansion) {
    case DenseRecurrenceExpansion::LSTM_LAYER:
      return describeLstmLayer(slot, inputTypes, outputType, row);
    case DenseRecurrenceExpansion::GRU:
      return describeGru(slot, inputTypes, outputType, row);
    case DenseRecurrenceExpansion::SRU:
      return describeSru(slot, inputTypes, outputType, row);
    case DenseRecurrenceExpansion::ELMAN_RNN:
      return describeElmanRnn(slot, inputTypes, outputType, row);
    case DenseRecurrenceExpansion::NONE:
      break;
  }
  return declineContract("the row states no DenseRecurrenceExpansion", row);
}

bool denseRecurrenceUncappedLiftable(const DenseRecurrenceContract& contract) {
  // LSTM_LAYER/GRU/SRU/ELMAN_RNN all run the runtime-loop schedule through the
  // same scratch-ring state (DenseRecurrenceTemplates.h), independent of
  // which output slots the row actually requests -- see this function's own
  // banner comment in DenseRecurrenceContract.h for why hasLastC/outSlot/
  // hasCellOutput are output-STORE preconditions, not eligibility
  // preconditions. ELMAN_RNN's runtime-loop branch reuses describeElmanRnn's
  // own 2-slot h ring (scratchRequest.slotCount == 2) the same way GRU's does.
  return contract.program.kind == DenseRecurrenceOpKind::GRU ||
         contract.program.kind == DenseRecurrenceOpKind::SRU ||
         contract.program.kind == DenseRecurrenceOpKind::LSTM_LAYER ||
         contract.program.kind == DenseRecurrenceOpKind::ELMAN_RNN;
}

}  // namespace kernelspec
}  // namespace sd
