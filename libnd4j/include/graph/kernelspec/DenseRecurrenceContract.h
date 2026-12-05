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

#ifndef LIBND4J_KERNELSPEC_DENSERECURRENCECONTRACT_H
#define LIBND4J_KERNELSPEC_DENSERECURRENCECONTRACT_H

#include <graph/kernelspec/ContractTemplates.h>
#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/MatmulContract.h>
#include <system/common.h>

#include <string>
#include <vector>

// The FUSED_LLM dense-recurrence composite (ADR-0148), the GEMM-recurrence
// sibling of RecurrentScanContract.h: a time loop whose per-step state
// update is itself a GEMM against a dense recurrent weight matrix, not a
// linear/outer-product update. lstmLayer, gru and sru are the three native
// ops this covers; mamba2_ssm/gated_delta_rule/rwkv_* stay on
// RecurrentScanContract, whose DSL has no GEMM operator and cannot express
// this.
//
// Mirrors ReduceContract.h / RecurrentScanContract.h's split of "what a slot
// reads" (DenseRecurrenceContract) from "the value it computes"
// (DenseRecurrenceProgram). Each projection is recorded as a MatmulProgram
// (matmulGemmProgram()) purely as this contract's own numeric-parameter
// record -- alpha/beta/accumulator type, gru's candidateRecurrentProjection
// leftPrologue/numParams -- never by calling into MatmulContract.h's
// admission/emission pipeline: DenseRecurrenceTemplates.h's
// emitDenseRecurrenceProgram<Region> builds every GEMM inline, through the
// same generic Region primitives (mac/add/mul ExprGraph applies, g.loop,
// and -- above kDenseRecurrenceMaxDim -- g.scratchLoad/g.scratchStore) any
// carried family already uses; there is no separate MATMUL-kind sub-slot
// and no DENSE_RECURRENCE-specific evaluator anywhere in this design.
// Bias-add is NOT folded into these GEMMs: this contract's own gate*/
// cellActivation/outActivation/stateCombine/outputCombine ExprGraphs below
// assume their accumulator inputs already have any bias added, and apply
// only the activation/combine algebra on top through the ordinary
// KernelExpr walk (kernelspec::emitExpr).
//
// Every lane -- Triton, Vulkan, NVRTC/PTX's JitSimtLane, CPU-MLIR, and any
// other Region satisfying kernelspec::carried::carriesRegion -- reaches
// emitDenseRecurrenceProgram the same way RECURRENT_SCAN does: through
// CarriedStageHooks.h's admitFamilyStage/emitFamilyStage overloads for
// FamilyTag<RowProgramKind::DENSE_RECURRENCE>, gated on the carried family's
// base TensorOp tokens (LOOP, WIDEN, NARROW, FILL, BROADCAST) -- the same
// set RECURRENT_SCAN requires, already registered in EMIT mode by every
// carried lane's own table (JitSimtLane.h's shared table for NVRTC/PTX).
// There is no per-backend dispatch arm to add and no separate per-kind
// driver file; admission and emission are the identical generic template
// for every such lane.

namespace sd {
namespace kernelspec {

// Compile-time-unroll BUDGET shared by every compiled-lane consumer of this
// contract: DenseRecurrenceTemplates.h's emitDenseRecurrenceProgram<Region>
// bounded path (the `!s.runtimeLoop()` branch) C++-unrolls every (gate,
// hidden, contraction) combination into distinct ops at emission time
// rather than a tile-vectorized GEMM, so the TOTAL number of unrolled scalar
// terms must stay bounded to keep every lane's own compile time bounded
// (MLIR for Triton/CPU-MLIR, SPIR-V for Vulkan, generated source for
// NVRTC/PTX's JitSimtLane). Declared here (not in any one lane's own header)
// because every admission hook and emission re-check across every lane must
// share one constant, never independently-maintained copies that could
// drift apart.
//
// A per-DIMENSION cap (hidden/input each <= some bound) is the wrong gate:
// the actual emitted IR size is the PRODUCT gateCount * hidden * (input
// [+ hidden for every kind with a recurrent GEMM, i.e. every kind except
// SRU]), summed once per unrolled gate sum (xSide's `input`-length MAC chain
// and, when hasRecurrentProjection, hSide's `hidden`-length MAC chain -- see
// DenseRecurrenceTemplates.h's xSide/hSide/preact). A flat 64-per-dimension
// cap let SRU's 3 gates * 64 hidden * 64 input = 12,288 fully-unrolled MAC
// terms (12,320 distinct `memref.load`s against one flattened [3*64, 64]
// weight memref once bias loads are counted) through as "bounded", and
// VulkanPipelineCache's canonicalize pass -- and every other lane's own
// MLIR/SPIR-V/source-generation pass -- chokes on a single step body that
// size (tools/agent-workflow process log proc-12110: SruCentralContractParityTest's
// features=64 case hangs there). denseRecurrenceUnrolledTermCount below computes
// that same product from the program actually being emitted; runtimeLoop()
// compares it against this budget instead of comparing hidden/input to a
// per-dimension constant.
//
// Budget derivation: kDenseRecurrenceMaxUnrolledTermsPerStep is 64*64 = 4096,
// one fully-unrolled hidden-by-(input-or-hidden) contraction plane at the old
// per-dimension cap (64), i.e. exactly what the old per-dimension check
// implicitly bounded for a SINGLE gate sum. Every bounded-path row this
// contract's own registered KernelSpec sample/test dims exercise today (every
// DenseRecurrence*LaneParityTest and SruCentralContractParityTest fixture
// below the old 64 cap: hidden in {4, 5, 8}, input in {3, 5, 8}) stays at or
// under a few hundred terms per gate and is unaffected by this budget; only
// configurations whose GATE COUNT multiplies the per-dimension product past
// one full contraction plane (SRU's 3-gate 64x64 case: 3*4096 = 12,288; any
// kind with a recurrent GEMM at a comparable hidden size) now correctly
// route to the runtime-loop schedule instead of emitting a multi-thousand-term
// unrolled step body.
inline constexpr int64_t kDenseRecurrenceMaxUnrolledTermsPerStep = 64 * 64;
// denseRecurrenceUnrolledTermCount (the function this budget is compared
// against) is declared further down, after struct DenseRecurrenceProgram --
// it reads program.numGates/program.hasRecurrentProjection, so it cannot be
// defined until that struct is complete.

// Shared ONNX activation IDs 0-10 (lstmLayerActivation/applyActivation,
// helpers/impl/lstmLayer.cpp), reused verbatim by native gru's gateAct/
// cellAct IArgs. Every ID is expressible in the existing KernelExpr DSL
// except opId 7 (HardSigmoid) with a non-default alpha/beta: native
// promotes that one case through AggregateType<T> for a two-step compute
// (lstmHardSigmoid_<T>), which this contract does not approximate --
// describeDenseRecurrenceContract declines it with a specific reason.
enum class DenseRecurrenceActivationId : int {
  TANH = 0,
  RELU = 1,
  SIGMOID = 2,
  AFFINE = 3,
  LEAKY_RELU = 4,
  THRESHOLDED_RELU = 5,
  SCALED_TANH = 6,
  HARD_SIGMOID = 7,
  ELU = 8,
  SOFTSIGN = 9,
  SOFTPLUS = 10
};

// True exactly for the one combination describeDenseRecurrenceContract
// declines outright: opId == HARD_SIGMOID with alpha/beta different from
// native's default fast path (0.2, 0.5, lstmHardSigmoid_<T>'s non-AggregateType
// branch). Every other id/alpha/beta combination is admitted.
bool denseRecurrenceActivationNeedsAggregate(int opId, double alpha, double beta);

// Builds activation(INPUT(0)) for shared ONNX id `opId` into `g`. alpha/beta
// (when the id uses them) are read as g.scalarParam(scalarBase)/
// g.scalarParam(scalarBase + 1). Caller must reject
// denseRecurrenceActivationNeedsAggregate first; this function does not
// re-check it.
//    0 TANH:             tanh(x)
//    1 RELU:             x < 0 ? 0 : x
//    2 SIGMOID:          sigmoid(x)
//    3 AFFINE:           alpha*x + beta
//    4 LEAKY_RELU:       x < 0 ? alpha*x : x
//    5 THRESHOLDED_RELU: x > alpha ? x : 0
//    6 SCALED_TANH:      alpha * tanh(beta*x)
//    7 HARD_SIGMOID:     hardSigmoid(x)            (default alpha/beta only)
//    8 ELU:              x > 0 ? x : alpha*(exp(x) - 1)
//    9 SOFTSIGN:         x / (1 + |x|)
//   10 SOFTPLUS:         softplus(x)
Expr denseRecurrenceActivation(ExprGraph& g, int opId, Expr x, int scalarBase);

// Per-op structural kind, named the same way the row's own
// KernelSpec::denseRecurrenceExpansion is -- never re-derived from the op's
// name string past admission.
// ELMAN_RNN is static_rnn and dynamic_rnn (KernelSpec.h's
// DenseRecurrenceExpansion::ELMAN_RNN): one tanh cell, no gates.
enum class DenseRecurrenceOpKind : uint8_t { NONE = 0, LSTM_LAYER, GRU, SRU, ELMAN_RNN };

// lstmLayer directionMode (IArg 1, generic/nn/recurrent/lstmLayer.cpp).
enum class DenseRecurrenceDirection : uint8_t {
  FORWARD = 0,
  BACKWARD = 1,
  BIDIRECTIONAL_SUM = 2,
  BIDIRECTIONAL_CONCAT = 3,
  BIDIRECTIONAL_EXTRA_DIM = 4
};

// lstmLayer dataFormat (IArg 0). gru/sru/static_rnn have no dataFormat arg and
// are always the TNS layout's logical equivalent ([time, batch, size]);
// dynamic_rnn is TNS when its timeMajor IArg 0 is nonzero, NTS otherwise
// (ElmanRnnContract::timeMajor).
enum class DenseRecurrenceDataFormat : uint8_t { TNS = 0, NTS = 1, NST = 2, T2NS = 3 };

// The value a DENSE_RECURRENCE row computes: the time loop + per-step GEMM +
// multi-gate activation epilogue shared by lstmLayer/gru/sru/Elman rnn. Every lane
// walks inputProjection/recurrentProjection/candidateRecurrentProjection
// (when present) through the ordinary MatmulProgram consumption it already
// has, and every ExprGraph below through the ordinary KernelExpr consumption
// (kernelspec::emitExpr).
//
// Per-step pipeline every lane runs, t = 0 .. seqLen-1 (bias already added
// into each accumulator by the lane's own generic bias-broadcast step,
// never by these graphs):
//   1. gateActivation applied independently to each "sigmoid-class" gate's
//      bias-added accumulator (lstmLayer: i, f, o -- 3 calls. gru: r, u --
//      2 calls. sru: forget, reset -- 2 calls, both fixed SIGMOID. Elman
//      rnn: no gate -- 0 calls).
//   2. cellActivation applied once to the "tanh-class" gate (see its own
//      3-input binding below).
//   3. stateCombine folds the activated gates (+ previous state) into this
//      step's state (its own per-kind input binding below). When
//      hasCellClip, stateCombine's own graph includes the symmetric clamp
//      (clamp(x, -scalarParam(0), scalarParam(0))) as its last node --
//      native applies cellClip immediately after this same update, before
//      any peephole-o term or outActivation.
//   4. outActivation (when hasOutActivation) applied once to the new state.
//   5. outputCombine (when hasOutputCombine) folds the "output-class" gate
//      (+ activated state [+ raw input, sru only]) into this step's output;
//      otherwise (gru) stateCombine's own result IS the step's output.
struct DenseRecurrenceProgram {
  std::string error;
  DenseRecurrenceOpKind kind = DenseRecurrenceOpKind::NONE;

  // Gates folded into the combined [*, numGates*nOut] weight/bias axis: 4
  // for lstmLayer (i, f, g, o -- native's own dimension comment calls gate 2
  // "c'"/cell candidate), 3 for gru (reset, update, cell) and for sru's
  // [3*inSize, inSize] input weight (sru has no separate recurrent weight),
  // 1 for Elman rnn (Wx[nIn, nOut], Wh[nOut, nOut]).
  int numGates = 0;

  // The hoisted, time-invariant GEMM: X[sL*bS, nIn] x Wx[nIn, numGates*nOut]
  // (lstmLayer, gru), or X[sL*bS, inSize] x W^T[inSize, 3*inSize] (sru,
  // whose native weight is stored [3*inSize, inSize] -- transposeB on this
  // program's MatmulContract, never a materialized transpose). Computed
  // ONCE across every timestep before the T loop: X/Wx never change across
  // t, so hoisting is a legal reassociation under this program's own
  // epilogue rounding-barrier rule -- each per-t slice of the hoisted result
  // is bit-identical to what a per-t GEMM would have produced. Native itself
  // does not hoist this (its CPU/CUDA helpers re-run the x-side GEMM inside
  // the per-t loop body); hoisting is this program's own optimization, not a
  // native behavior being modeled.
  MatmulProgram inputProjection;
  bool inputProjectionTransposeB = false;  // sru only.

  // The per-step recurrent GEMM: h_{t-1}[bS, nOut] x Wh[nOut, numGates*nOut]
  // (lstmLayer always; gru when linearBeforeReset -- its candidate slice is
  // part of this same combined GEMM). sru has no recurrent weight at all:
  // its "recurrence" is a per-element gate over the previous state, not a
  // GEMM, so hasRecurrentProjection is false for SRU.
  bool hasRecurrentProjection = false;
  MatmulProgram recurrentProjection;

  // gru linearBeforeReset == false only: a SECOND, separate small recurrent
  // GEMM for the candidate gate specifically, (r_t * h_{t-1})[bS, nOut] x
  // Whc[nOut, nOut] (Wh's own [:, 2*nOut:3*nOut] column slice). Its left
  // operand depends on the just-computed current-step reset gate, so it
  // cannot be folded into recurrentProjection's combined GEMM the way the
  // linearBeforeReset == true case's candidate slice can.
  bool hasCandidateRecurrentProjection = false;
  MatmulProgram candidateRecurrentProjection;

  // LSTM_LAYER only (R4-2): Wp[3*nOut] (bidirectional: [2,3*nOut], DenseRecurrenceGeometry::wp
  // below) peephole connections (native's hasPH). When true, the i/f gates' preactivation gets
  // an extra Wpi*c_{t-1}/Wpf*c_{t-1} term BEFORE gateActivation, and the o gate's preactivation
  // gets Wpo*c_t (the JUST-COMPUTED new state, after stateCombine/clip/round) added BEFORE its
  // own gateActivation -- helpers/impl/lstmLayer.cpp's lstmLayerCell: peephole i/f add to zi/zf
  // before sigmoid (using cI, the previous state), peephole o adds to zo using c (the new state)
  // AFTER the state update, also before sigmoid. This is why gate o cannot be computed in the
  // same batch as i/f the way the no-peephole path does -- DenseRecurrenceTemplates.h computes
  // state first, then og, when hasPeephole is set.
  bool hasPeephole = false;

  // gateActivation(x) = denseRecurrenceActivation(gateActivationId, x).
  // Applied independently per gate (see the per-kind call list on the
  // struct banner above); every call shares this one graph/scalar list.
  ExprGraph gateActivation;
  std::vector<double> gateScalars;  // {alpha, beta} slots gateActivation's id may read.

  // cellActivation: up to 3 inputs, bound per kind -- the real arity of the
  // built ExprGraph is its own inputArity() (KernelExpr.h), not a fixed count
  // here, because the GRU linearBeforeReset==false case below is 2 inputs
  // without a wired bRc and 3 with one --
  //   LSTM_LAYER: INPUT(0) = zc (x-side + recurrent-side + bias, already
  //     summed by the lane into one accumulator). Does not reference
  //     INPUT(1)/INPUT(2). activation(INPUT(0)).
  //   GRU, linearBeforeReset == false: INPUT(0) = zc_x (x-side accum + bc),
  //     INPUT(1) = zc_h (candidateRecurrentProjection's accum, already (r*hI)
  //     -gated by construction, WITHOUT bRc), INPUT(2) = bRc, ONLY when a
  //     bRc input is wired. activation((INPUT(0) + INPUT(1)) [+ INPUT(2)]).
  //     Native (helpers/impl/gru.cpp's gruTimeLoop candidate block) computes `cAssign = rhIWhC +
  //     xc` first and only then, if bRc != nullptr, adds bRc to that FULL
  //     sum -- never to zc_h alone before combining with zc_x, which IEEE754
  //     addition's non-associativity (across three terms, unlike its exact
  //     pairwise commutativity) makes a real, bit-visible difference under
  //     extreme magnitudes.
  //   GRU, linearBeforeReset == true: INPUT(0) = zc_x (x-side accum + bc),
  //     INPUT(1) = recurrentProjection's own candidate-gate slice accum +
  //     bRc (the UN-gated linear recurrent term), INPUT(2) = r (gate 0 of
  //     this same step's gateActivation outputs). activation(INPUT(0) +
  //     INPUT(2) * INPUT(1)). (Here bRc folds into zc_h before the r-gated
  //     multiply, matching native's own `(hIWhC + bRc) * r` order exactly --
  //     unlike the linearBeforeReset==false case above, bRc here is combined
  //     with zc_h alone BEFORE zc_x ever enters, so there is only one
  //     addition order to state.)
  //   SRU: INPUT(0) = raw candidate slice z[0:inSize] (no bias in native).
  //     Does not reference INPUT(1)/INPUT(2). Identity (no activation --
  //     native applies tanh later, to the STATE, via outActivation, not to
  //     this slice).
  //   ELMAN_RNN: INPUT(0) = zx (x-side accum + the input-side bias half
  //     b[0:nOut], folded by the lane's own bias step like every other
  //     kind's bias), INPUT(1) = zh (recurrentProjection's accum, no bias),
  //     INPUT(2) = the recurrent-side bias half b[nOut:2*nOut], ONLY when a
  //     bias is wired (splitBias). tanh((INPUT(0) + INPUT(1)) [+ INPUT(2)]) --
  //     native's own order (helpers/impl/rnn.cpp rnnCell:
  //     ((x*Wx + b[0:nU]) + h*Wh) + b[nU:2nU], then tanh).
  ExprGraph cellActivation;
  std::vector<double> cellScalars;

  // stateCombine: up to 4 inputs, bound per kind, producing this step's new
  // state (lstmLayer/sru: cell state c_t. gru: h_t directly, this op's only
  // state) --
  //   LSTM_LAYER: INPUT(0) = i, INPUT(1) = f, INPUT(2) = cellActivation's g,
  //     INPUT(3) = c_{t-1}. f*INPUT(3) + INPUT(0)*INPUT(2), then
  //     clamp(., -scalarParam(0), scalarParam(0)) when hasCellClip.
  //   GRU: INPUT(0) = u, INPUT(1) = cellActivation's c, INPUT(2) = h_{t-1}.
  //     Does not reference INPUT(3). (1 - INPUT(0))*INPUT(1) + INPUT(0)*INPUT(2).
  //   SRU: INPUT(0) = forget, INPUT(1) = cellActivation's rawCandidate,
  //     INPUT(2) = c_{t-1}. Does not reference INPUT(3).
  //     INPUT(0)*INPUT(2) + (1 - INPUT(0))*INPUT(1).
  //   ELMAN_RNN: INPUT(0) = cellActivation's h_t. INPUT(0) (identity: the
  //     cell's activation IS the new state, as for gru no outActivation or
  //     outputCombine follows).
  ExprGraph stateCombine;
  std::vector<double> stateScalars;  // {cellClip} when hasCellClip, else empty.
  bool hasCellClip = false;
  double cellClip = 0.0;

  // outActivation: single input, the new state. Absent for gru (its state
  // IS h_t, with no further activation).
  bool hasOutActivation = false;
  ExprGraph outActivation;
  std::vector<double> outScalars;

  // outputCombine: up to 3 inputs, producing this step's h_t from the
  // "output-class" gate (+ activated state [+ raw input, sru only]). Absent
  // for gru, whose h_t IS stateCombine's own result directly --
  //   LSTM_LAYER: INPUT(0) = o, INPUT(1) = outActivation(c_t after clip).
  //     Does not reference INPUT(2). INPUT(0) * INPUT(1).
  //   SRU: INPUT(0) = reset, INPUT(1) = outActivation(c_t) = tanh(c_t),
  //     INPUT(2) = raw x element at this (t, feature). INPUT(0)*INPUT(1) +
  //     (1 - INPUT(0))*INPUT(2).
  bool hasOutputCombine = false;
  ExprGraph outputCombine;

  DataType accumulatorType = DataType::UNKNOWN;
  DataType outputType = DataType::UNKNOWN;

  // Generic plan-owned physical scratch request (ContractTemplates.h's
  // ContractScratchRequest, ADR-0148): the runtime state buffers this program
  // carries, independent of native output choices. slotCount per kind:
  // LSTM_LAYER 3 (two h-ring slots and one c slot), GRU 2 (h ring), SRU 2
  // (c ring), ELMAN_RNN 2 (h ring). elementsPerSlot is left 0 here because
  // describeDenseRecurrenceContract has no batchSize/hiddenSize; CarriedStageHooks
  // resolves [batchSize, hiddenSize] and plans the checked allocation.
  ContractScratchRequest scratchRequest;

  bool ok() const { return error.empty(); }
};

// The total number of scalar MAC terms the BOUNDED (fully-unrolled) schedule
// emits for ONE timestep of `program` at the given hidden/input sizes: one
// `input`-length x-side sum per gate (DenseRecurrenceTemplates.h's xSide),
// plus -- only when the kind has a recurrent GEMM (program.hasRecurrentProjection,
// false for SRU, true for LSTM_LAYER/GRU/ELMAN_RNN) -- one `hidden`-length
// h-side sum per gate (hSide/preact), both repeated once per hidden unit.
// program.numGates is the row's own gate count (SRU/GRU: 3, LSTM_LAYER: 4,
// ELMAN_RNN: 1); this intentionally does not special-case GRU's separate
// candidateRecurrentProjection (linearBeforeReset == false) or LSTM's extra
// cell-clip/output-combine graphs -- those add O(hidden) scalar ops, not
// another O(hidden * contraction) unrolled sum, so they do not change which
// side of the budget a geometry falls on.
inline int64_t denseRecurrenceUnrolledTermCount(const DenseRecurrenceProgram& program, int64_t hidden,
                                                 int64_t input) {
  const int64_t gates = program.numGates;
  const int64_t xSideTerms = gates * input;
  const int64_t hSideTerms = program.hasRecurrentProjection ? gates * hidden : 0;
  return hidden * (xSideTerms + hSideTerms);
}

// What a DENSE_RECURRENCE slot reads: its operand sources and shape/option
// metadata, decoded from the op's inputs, IArgs, BArgs and TArgs the way the
// native op itself reads them (ops/declarable/generic/nn/recurrent/
// lstmLayer.cpp, gru.cpp, sru.cpp; static_rnn.cpp / dynamic_rnn.cpp through
// RecurrentLayerContract.h's decodeElmanRnnContract).
struct DenseRecurrenceContract {
  std::string reason;
  const KernelSpec* row = nullptr;
  DenseRecurrenceProgram program;

  // batch/seqLen/inputSize/hiddenSize are deliberately NOT fields here: like
  // MatmulContract.h's own split (MatmulContract has no M/N/K -- a separate
  // MatmulLayout/describeMatmulLayout pair reads those from actual shape
  // info), this contract decodes only args/wiring from the NativeSlot, which
  // carries no shapes. A lane resolves batch/seqLen/inputSize/hiddenSize
  // from its own already-available shape info (xSrc/wxSrc/whSrc's shapes)
  // the same way every other lane's shape resolution works; duplicating
  // that here would be a second, driftable source of the same numbers.

  // Plan sources (< 0: external input -(src + 1)), the AttentionContract /
  // RecurrentScanContract convention, translated directly from
  // slot.wiring.inputSourceIndices (this contract takes the NativeSlot
  // itself, so describeDenseRecurrenceContract IS the translation -- there
  // is no separate FromShapes entry point the way RecurrentScanContract has,
  // since none of this contract's fields are shape-only; every one of them
  // also needs the slot's own iArgs/bArgs/tArgs).
  int xSrc = -1;
  int hISrc = -1;          // initial hidden state. -1 means native's zero default.
  int cISrc = -1;          // lstmLayer only: initial cell state.
  int wxSrc = -1;          // input-to-hidden weights (sru: the [3*inSize,inSize] W).
  int whSrc = -1;          // hidden-to-hidden (recurrent) weights. -1 for sru.
  int bSrc = -1;           // biases. -1 means no bias (native's zero default).
  // Elman rnn only: bSrc is [2*nOut] -- {0, nOut} the input-side bias (folded
  // into the x-side accumulator like every other kind's bias) and {nOut, 2*nOut}
  // the recurrent-side bias, added after the recurrent GEMM's sum
  // (cellActivation's INPUT(2)); a vendor maps the halves onto its own
  // double-bias layout (cuDNN CUDNN_RNN_DOUBLE_BIAS: bW, bR). false for every
  // other kind, whose bSrc is one bias.
  bool splitBias = false;
  int bRcSrc = -1;         // gru only: optional recurrent cell bias bRc[nOut].
  int wpSrc = -1;          // lstmLayer only: peephole weights Wp[3*nOut] (wired iff program.hasPeephole).
  int seqLenMaskSrc = -1;  // gru/lstmLayer: optional per-batch sequence_lens[bS].
  int maskSrc = -1;        // sru only: optional dropout mask[bS,inSize], multiplied into x.
  // ADR-0159 item E: seqLenMaskSrc translated into the
  // slot's own wiring-index space (position in slot.wiring.inputSourceIndices /
  // SlotDescriptor::inputs), the index SlotOperand::valuesKeyed is keyed by -- NOT the same
  // value as seqLenMaskSrc above, which is the RESOLVED plan-source sentinel. -1 whenever
  // seqLenMaskSrc is -1 (no seqLen operand at all). Set by describeLstmLayer/describeGru from
  // the local `args.seqLenInput` they already compute; RowDispatchSelect.cpp's selectProgram is
  // the only caller with the already-built SlotDescriptor (`s`) in scope to read
  // s.inputs[seqLenWiringIndex].valuesKeyed and fill seqLenIsConstantSource below --
  // describeDenseRecurrenceContract itself only takes one NativeSlot by reference and never sees
  // that classification.
  int seqLenWiringIndex = -1;
  // Whether seqLenMaskSrc's source is value-keyed (SlotOperand::valuesKeyed: a frozen constant,
  // or an external shape-control input whose value is part of the plan/segment identity --
  // RowDispatchDescribe.cpp's describeSlot already computes this via constantSourceAdmissionReason
  // for every input), filled in by RowDispatchSelect.cpp after describeDenseRecurrenceContract
  // returns -- never computed here, see seqLenWiringIndex's own comment. false whenever there is
  // no seqLen operand. RowDispatch.cpp's DENSE_RECURRENCE dispatch case reads this (not
  // seqLenWiringIndex) to decide whether to project the seqLen role into "value_baked_inputs": a
  // cuDNN primitive that must bake seqLen's host values into a descriptor reused across CUDA
  // graph replays can only admit it when this is true, so a changed seqLen on a later replay is
  // never silently served from a stale baked fact (DelegationBackend.h's isValueBakedInput).
  bool seqLenIsConstantSource = false;

  int outSlot = -1;  // h (every op's primary output).
  bool hasLastH = false;
  int lastHSlot = -1;  // lstmLayer hL; Elman rnn hFinal.
  bool hasLastC = false;
  int lastCSlot = -1;  // lstmLayer cL.
  bool hasCellOutput = false;
  int cellOutputSlot = -1;  // sru's second output, c[bS,inSize,time].

  DenseRecurrenceDirection direction = DenseRecurrenceDirection::FORWARD;
  DenseRecurrenceDataFormat dataFormat = DenseRecurrenceDataFormat::TNS;

  // ADR-0159 Section 3b (item E): the raw ONNX activation ids/alpha/beta/clip
  // describeLstmLayer/describeGru already decode locally (via decodeLstmLayerContract/
  // decodeGruContract, RecurrentLayerContract.h) to build `program`'s compiled ExprGraphs below --
  // exposed here too so a delegation VendorPrimitive (which needs the raw id to pick its own native
  // activation enum, the same way an EpilogueDescriptor's `activation` field drives
  // onednnActivationAlgorithm/CUDNN_ACTIVATION_* elsewhere) can read them without re-deriving them
  // from `program`'s ExprGraphs (which encode the activation as compiled node shapes, not as a
  // reusable id -- recovering one from the other would be exactly the "re-derive a fact from
  // internal representation" pattern this ADR eliminates everywhere else). outAct/outAlpha/outBeta
  // are lstmLayer-only (gru has no third activation stage); linearBeforeReset is gru-only. Every
  // field keeps its sentinel default for the op kind that does not use it.
  int gateAct = 0;
  int cellAct = 0;
  int outAct = -1;  // -1: this op kind has no out-activation stage (gru, sru).
  double gateAlpha = 0.0, gateBeta = 0.0;
  double cellAlpha = 0.0, cellBeta = 0.0;
  double outAlpha = 0.0, outBeta = 0.0;
  // lstmLayer's cellClip (0 means no clipping) or gru's clip (< 0 means absent) -- the two ops'
  // sentinel conventions differ (see each describe... function's own banner comment); a reader
  // already knows which op it has from `program.kind` and must use that op's own sentinel rule.
  double clipValue = 0.0;
  bool linearBeforeReset = true;  // gru only; meaningless for lstmLayer/sru.

  bool supported() const { return reason.empty(); }
};

// The ONE shared entry point for a DENSE_RECURRENCE slot: reads `slot`'s own
// args/wiring exactly as the matching native op does (lstmLayer's B_ARGs 0-7
// and their conditional input positions; gru's B_ARG(0)/B_ARG(1) and its
// floatInputs count; sru's fixed 4-or-5-input layout), and builds both the
// contract and its program in one pass -- the program depends on the same
// runtime args (activation ids, linearBeforeReset, cellClip) the contract's
// own operand wiring does, so unlike RecurrentScanContract's program (a pure
// function of the row's static expansion enum) the two cannot be decoded
// independently here. Declines (non-empty reason) any combination this v1
// contract does not yet state a program for: HardSigmoid with non-default
// alpha/beta -- see ADR-0148's admission
// table for the full list and the reason each is bounded rather than
// approximated. sequence_lens masking (hasSeqLen) is admitted, not declined
// (ADR-0159 item E): the program's own step algebra
// never reads seqLen (native masking happens around the per-timestep loop,
// outside this contract's compiled ExprGraphs), so the contract states the
// SAME program either way and only wires seqLenMaskSrc/seqLenWiringIndex for
// a vendor capable of expressing it; the caller (RowDispatchSelect.cpp) then
// fills seqLenIsConstantSource from the operand's own constant-source fact.
// Every source names the slot's own operands (input i is source i, output k
// is source slot.inputs.size() + k). Input types are the operands' own types
// and the output type output 0's; static_rnn / dynamic_rnn's width-5 call
// binds input 4 as h0 when its rank is 2 and as maxTimeStep otherwise
// (decodeElmanRnnContract, staticRNN.cpp / dynamicRNN.cpp), a role no argument
// states.
DenseRecurrenceContract describeDenseRecurrenceContract(const SlotDescriptor& slot);

// lstmLayer's per-element step algebra: fills `program`'s gate/cell/out
// activation graphs, stateCombine (with cellClip when non-zero),
// outputCombine and each graph's scalar bindings from already-resolved
// activation ids and scalars. describeDenseRecurrenceContract's lstmLayer
// arm builds its program through this, and a lowering that carries only
// those resolved values (Vulkan's nd4j.dense_recurrence_* attributes) calls
// it rather than restating any of the equations.
void lstmLayerStepAlgebra(DenseRecurrenceProgram& program, int gateAct, double gateAlpha, double gateBeta,
                          int cellAct, double cellAlpha, double cellBeta, int outAct, double outAlpha,
                          double outBeta, double cellClip);

// The ONE eligibility check for the runtime-loop ("uncapped") path above
// kDenseRecurrenceMaxUnrolledTermsPerStep -- shared by every admission/build
// site that used to keep an independent copy of this same condition
// (TritonIRBuilder::isTritonMappable, TritonDenseRecurrenceProgram.cpp's own
// re-check, TritonIRBuilder_module.cpp's defensive re-check before calling
// the lowering, CpuDenseRecurrenceProgram's CPU_MLIR admission, and
// emitDenseRecurrenceTemplate's own build-time gate in
// DenseRecurrenceTemplates.h). ADR-0141: admission == build, so every one of
// those call sites MUST agree with this function, never re-derive the
// condition locally.
//
// GRU, LSTM_LAYER and ELMAN_RNN are always liftable: the runtime-loop
// schedule (DenseRecurrenceTemplates.h's emitDenseRecurrenceScalarProgram,
// the `s.runtimeLoop()` branch) carries LSTM_LAYER's h AND c state in its
// scratch ring/cAt() slot unconditionally (scratchRequest.slotCount == 3,
// set in describeLstmLayer regardless of which outputs are requested) and
// only conditionally STORES that state into hSeq/hLast/cLast when the
// corresponding output slot is >= 0 (DenseRecurrenceTemplates.h: `if
// (s.hLast >= 0) ...`, `if (lstm && s.cLast >= 0) ...`) -- the state the row
// does not expose as an output still lives in scratch, so hasLastC/outSlot
// are not eligibility preconditions, only output-store preconditions. SRU's
// native h/c sequence outputs are mandatory at admission already
// (describeSru declines any row without exactly 2 outputs before this
// function ever sees it, DenseRecurrenceContract.cpp), so hasCellOutput is
// always true for an SRU contract reaching this check; its carried c state
// lives in the runtime stage's own two-slot scratch ring the same way.
// ELMAN_RNN (static_rnn/dynamic_rnn) carries its single h state in the same
// two-slot ring describeElmanRnn already provisions (scratchRequest.slotCount
// == 2, GRU's own shape), and emitDenseRecurrenceScalarProgram's runtime-loop
// dispatch has an `elman` arm (DenseRecurrenceTemplates.h) alongside
// lstm/gru/sru that binds xSide/hSide's gate-0 column and the split bias row
// 1 through cellActivation's own third input, so it is included here the
// same way GRU/LSTM_LAYER are: hasLastH/outSlot stay output-store
// preconditions, not eligibility ones, for ELMAN_RNN too.
bool denseRecurrenceUncappedLiftable(const DenseRecurrenceContract& contract);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_DENSERECURRENCECONTRACT_H
