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

#ifndef LIBND4J_KERNELSPEC_RECURRENTSCANCONTRACT_H
#define LIBND4J_KERNELSPEC_RECURRENTSCANCONTRACT_H

#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/SlotDescriptor.h>
#include <system/common.h>

#include <string>
#include <vector>

// The RECURRENT_SCAN composite (ADR-0141 FUSED_LLM extension), decoded once
// for every lane, mirroring ReduceContract.h / ScanContract.h / AttentionContract.h's
// split of "what a slot reads" (RecurrentScanContract) from "the value it
// computes" (RecurrentScanProgram).
//
// This contract's rows (mamba2_ssm, gated_delta_rule and its with-prefix
// variant) run the *same* per-(batch, head) algorithm over a state tile of shape [R, C], kept
// resident for the whole sequential T loop:
//
//   state[R, C] initialized from stateIn (or zero)
//   for t in 0 .. T-1:
//     decay          = exp(decayRaw(head, t))                      // scalar
//     for r in 0 .. R-1: rowVec[r]  = rowVecOf(head, r, t)           // vector
//     [gated_delta_rule only] for c: prediction[c] = sum_r rowVec[r] * state[r, c]   (state BEFORE this step)
//     for c in 0 .. C-1: colVec[c]  = colVecOf(head, c, t, prediction[c]?)
//     for r, c: state[r, c] = decay * state[r, c] + rowVec[r] * colVec[c]   // AFTER this step
//     if hasPrefix && t+1 < effectiveLen: prefix[t,b,h,:,:] = storageRound(state)
//     for r in 0 .. R-1: outWeight[r] = outWeightOf(head, r, t)
//     for c in 0 .. C-1: y(head, c, t) = sum_r outWeight[r] * state[r, c]  [+ skip(head, c, t)]
//   stateOut = state
//
// mamba2_ssm:       R = N (state_dim), C = P (head_dim), rowVec = B * dt,
//                   colVec = x (identity, no pre-update reduction), decay =
//                   exp(A * dt), outWeight = C, optional additive skip = D * x.
// gated_delta_rule: R = D_k, C = D_v, rowVec = K, colVec = beta * (V -
//                   decay * prediction), decay = exp(gate), outWeight = Q, no
//                   skip. Q/K read at head index (outputHead / qkGroup) when
//                   qkGroup > 1 (grouped heads); V/beta/gate/state/output are
//                   at outputHead's own granularity.
//
// This file intentionally never branches on an op name: every per-op
// difference is a value in RecurrentScanProgram/RecurrentScanContract
// (presence flags, ExprGraph pieces, the reduceOrder association), decoded
// once in RecurrentScanContract.cpp from the row's RecurrentScanExpansion and
// the slot's wiring. A lane (Vulkan, Triton, any future one) drives the
// control flow above generically, evaluating every ExprGraph piece through
// its own ExprLaneTable<Lane> the same way every other KernelExpr consumer
// does, and must reproduce the documented reduceOrder/computePolicy exactly
// -- the identities above are shared, but the *order* a lane folds a sum in
// is a per-row contract, not a free choice (see RecurrentScanReduceOrder).

namespace sd {
namespace kernelspec {

// RecurrentScanExpansion and recurrentScanExpansionName() are declared once,
// in KernelSpec.h (KernelSpec::recurrentScanExpansion's own field type) --
// this header includes KernelSpec.h above and must not redeclare them here.

// How intermediate arithmetic rounds between primitive ops.
//  NATIVE_STORAGE: every primitive's result rounds back to the op's declared
//    storage dtype before its consumer reads it -- for a native helper that
//    templates directly on T with no AccT promotion, so a HALF row computes
//    in real fp16 arithmetic at every single step, not promote-once/round-
//    once. A lane must carry an explicit STORAGE_ROUND after every primitive
//    node (decay's exp, every multiply and add in `update`, every reduction
//    step and finalize), exactly the way MatmulProgram::roundEachNode
//    documents for its own epilogue. NO row uses this policy today:
//    mamba2_ssm, rwkv_wkv6 and rwkv_wkv7 did while their helpers were
//    templated on T, and now run in the accumulator like gated_delta_rule.
//  ACCUMULATOR: intermediates stay in the row's accumulator type
//    (recurrentScanComputeType: HALF/BFLOAT16 -> FLOAT32, FLOAT32/DOUBLE stay
//    themselves -- the native helpers' kernelspec::DoubleOrFloat32AccT<T>) and
//    round to storage only at the boundaries native itself writes a
//    T-typed buffer: y, the final stateOut/stateIn store, and (hasPrefix)
//    each qualifying prefix checkpoint. Working state stays in AccT across
//    every step; a rounded checkpoint is never fed back into the recurrence.
//    Every row (mamba2_ssm, gated_delta_rule, rwkv_wkv6, rwkv_wkv7) uses it.
enum class RecurrentScanComputePolicy : uint8_t { NATIVE_STORAGE = 0, ACCUMULATOR };

// The association a lane must fold preReduce/outReduce's R-length dot product
// in. Mirrors ScanBlock.h's ScanAssociation: same monoid and map, a different
// fold order, and lanes are NOT required to bit-match each other across this
// choice -- each lane reproduces the one native order its row names exactly.
//  LINEAR: acc = 0; for r in 0 .. R-1: acc = combine(acc, map(r)). mamba2_ssm's
//    native CPU (helpers/cpu/mamba2_ssm.cpp) and CUDA (helpers/cuda/mamba2_ssm.cu)
//    kernels both fold their N-length output dot this way, in ascending r.
//  PAIRWISE_BINARY_COUNTER: the recursive-halving reassociation
//    gated_delta_rule's CPU helper (gatedDeltaReproducibleDot,
//    helpers/cpu/gated_delta_rule.cpp) and CUDA helper
//    (gatedDeltaCudaReproducibleDot, helpers/cuda/gated_delta_rule.cu) both use
//    for every length-D_k dot product (the pre-update prediction AND the
//    post-update output read the identical helper): pair up adjacent partial
//    products/sums, combine each pair, repeat on the (ceil(active/2)) survivors
//    until one remains, carrying an odd leftover through unpaired. Chosen by
//    native for determinism across thread/lane counts, not for parallelism --
//    a lane folding this association must reproduce the exact pairing order,
//    not merely any order that sums to the same real number.
enum class RecurrentScanReduceOrder : uint8_t { LINEAR = 0, PAIRWISE_BINARY_COUNTER };

// The program of a RECURRENT_SCAN row: the per-(batch, head) algorithm's
// ExprGraph pieces, decoded once from the row's RecurrentScanExpansion
// (KernelSpec::recurrentScanExpansion). A non-empty error means the row names
// no program (RecurrentScanExpansion::NONE), so no lane contracts it.
struct RecurrentScanProgram {
  std::string error;
  RecurrentScanExpansion expansion = RecurrentScanExpansion::NONE;
  RecurrentScanComputePolicy computePolicy = RecurrentScanComputePolicy::NATIVE_STORAGE;
  RecurrentScanReduceOrder reduceOrder = RecurrentScanReduceOrder::LINEAR;
  bool hasPrefix = false;  // storage-rounded per-step checkpoint, output 2

  // decay: the scalar that multiplies the *entire* previous state tile before
  // the rank-1 update, recomputed once per (batch, head, t), broadcast over
  // every (r, c) of the tile.
  //   INPUT(0) = raw decaySrc element (contract.decaySrc).
  //   INPUT(1) = raw decayScaleSrc element, present only when hasDecayScale.
  //   mamba2_ssm:       decay = exp(INPUT(0) * INPUT(1))   [aBar = exp(logA*dt)]
  //   gated_delta_rule: decay = exp(INPUT(0))               [expGate]
  bool hasDecayScale = false;
  ExprGraph decay;

  // rowVec(r): the per-r scalar combined with colVec(c) into the rank-1
  // update term, and (when hasPreReduce) the pre-update reduction's weight.
  //   INPUT(0) = raw rowSrc element at axis position r (contract.rowSrc).
  //   INPUT(1) = raw decayScaleSrc element, present only when hasRowScale
  //              (reused from the same source as decay's own scale term).
  //   mamba2_ssm:       rowVec(r) = INPUT(0) * INPUT(1)     [bVal * dt]
  //   gated_delta_rule: rowVec(r) = INPUT(0)                 [k[r]]
  bool hasRowScale = false;
  ExprGraph rowVec;

  // Pre-update reduction (gated_delta_rule only): prediction[c] = fold over r
  // of rowVec(r) * state[r, c], using the state tile BEFORE this step's
  // update, folded in `reduceOrder`. mamba2_ssm leaves this absent.
  bool hasPreReduce = false;
  ReducePass preReduce;  // SUM monoid; map INPUT(0) = rowVec(r), INPUT(1) = state_pre[r, c]

  // colVec(c): the per-c scalar combined with rowVec(r) into the rank-1
  // update term. Its inputs are bound contiguously, in this order, each
  // only when present:
  //   raw colSrc element at axis position c (contract.colSrc), always;
  //   preReduce's finalize result for this c, when hasPreReduce;
  //   decay, already evaluated this step, when !decayPerRow;
  //   raw betaSrc element, when hasBeta.
  // gated_delta_rule binds all four (INPUT(0..3) below); mamba2_ssm binds
  // {x, decay}; rwkv_wkv6/7 bind {v}.
  //   mamba2_ssm:       colVec(c) = INPUT(0)                            [x[c]]
  //   gated_delta_rule: colVec(c) = INPUT(3) * (INPUT(0) - INPUT(2) * INPUT(1))
  //                                                           [beta * (v - decay*prediction)]
  bool hasBeta = false;
  ExprGraph colVec;

  // update(r, c) = decay * state_pre[r, c] + rowVec(r) * colVec(c). The one
  // identity shared, unparameterized, by both rows -- see the file banner.
  //   INPUT(0) = decay, INPUT(1) = state_pre[r, c], INPUT(2) = rowVec(r),
  //   INPUT(3) = colVec(c).
  ExprGraph update;

  // outWeight(r): the per-r weight folded against the UPDATED state tile.
  //   INPUT(0) = raw outWeightSrc element at axis position r.
  //   mamba2_ssm:       outWeight(r) = INPUT(0)   [C[r]]
  //   gated_delta_rule: outWeight(r) = INPUT(0)   [q[r]]
  ExprGraph outWeight;

  // Output reduction: y[c] = fold over r of outWeight(r) * state_post[r, c],
  // folded in `reduceOrder`, using the state tile AFTER this step's update.
  ReducePass outReduce;  // SUM monoid; map INPUT(0) = outWeight(r), INPUT(1) = state_post[r, c]

  // Optional additive term folded once per (head, c, t), outside the
  // reduction (mamba2_ssm's D-skip connection; gated_delta_rule has none).
  //   INPUT(0) = raw skipSrc element (contract.skipSrc).
  //   INPUT(1) = raw colSrc element at axis position c (the same value
  //              colVec's own INPUT(0) read).
  //   mamba2_ssm: skip = INPUT(0) * INPUT(1)   [D[head] * x[c]]
  bool hasSkip = false;
  ExprGraph skip;

  // decayPerRow: when true, `decay` is re-evaluated independently for each
  // row r (its raw source element varies with r, e.g. rwkv_wkv6/7's per-row
  // time-decay vector td/w), instead of once per (batch, head, t) broadcast
  // over every row -- see the file banner's `decay` field. mamba2_ssm and
  // gated_delta_rule leave this false (their decay source has no row axis).
  bool decayPerRow = false;

  // Optional second R-length pre-reduction, evaluated BEFORE the per-r
  // update loop, independent from `preReduce` (which feeds colVec, not the
  // update). Used by rwkv_wkv7's sa[c] = fold over r of
  // stateFeedWeight(r) * state_pre[r, c], which then feeds the second update
  // term below. Absent (false) for every other row, including mamba2_ssm and
  // gated_delta_rule, which never read a state-feeding reduction.
  //   INPUT(0) = raw stateFeedSrc element at axis position r (rwkv_wkv7: a[r]).
  bool hasStateFeedReduce = false;
  ExprGraph stateFeedWeight;
  ReducePass stateFeedReduce;  // SUM monoid; map INPUT(0) = stateFeedWeight(r), INPUT(1) = state_pre[r, c]

  // Optional second outer-product term added to `update`'s rank-1 result,
  // weighted by a row vector independent from rowVec. Used by rwkv_wkv7:
  // state[r, c] = decay(r)*state_pre[r,c] + rowVec(r)*colVec(c) +
  //               secondRowVec(r)*stateFeedReduce(c). Absent (false) for
  // every row without a state-feeding reduction (hasStateFeedReduce implies
  // this is the only consumer of stateFeedReduce's folded tile).
  //   INPUT(0) = raw secondRowSrc element at axis position r (rwkv_wkv7: b[r]).
  bool hasSecondUpdateTerm = false;
  ExprGraph secondRowVec;

  // When true, the output reduction (outReduce) reads the state tile BEFORE
  // this step's update (state_pre) instead of AFTER it (state_post). Used by
  // rwkv_wkv6, whose y[t] folds over the state left by the PREVIOUS step,
  // not the one just computed. False (the default, state_post) for every
  // other row, including mamba2_ssm, gated_delta_rule and rwkv_wkv7.
  bool outputReadsPreUpdateState = false;

  // Optional additive bonus folded INSIDE the output reduction's per-r term,
  // before outWeight(r) is applied -- distinct from `skip`, which is folded
  // OUTSIDE the reduction. Used by rwkv_wkv6:
  // y[c] = fold over r of outWeight(r) * (state_used[r,c] +
  //        outputBonusWeight(r)*rowVec(r)*colVec(c)). Absent (false)
  // elsewhere; when false, outReduce.map's call sites never bind the extra
  // inputs below, so every other row's map keeps its existing 2-input shape.
  //   INPUT(0) = raw outputBonusSrc element at axis position r (rwkv_wkv6: tf[h, r]).
  bool hasOutputBonus = false;
  ExprGraph outputBonusWeight;

  // merge(a, b): the one addition every fold over r runs (a LINEAR fold's
  // running acc + term, every pairwise merge of PAIRWISE_BINARY_COUNTER) and
  // the skip connection's y + skip. storageRound(a + b) under
  // NATIVE_STORAGE, a + b under ACCUMULATOR.
  ExprGraph merge;

  // The actual-length gate, in integral position arithmetic:
  //   live(t, n)  = INPUT(0) < INPUT(1)   (boolean)
  //   advance(t)  = INPUT(0) + 1
  // A lane carries t through the T loop with advance and asks live(t,
  // actualLen) for the state update and live(advance(t), actualLen) for a
  // prefix checkpoint. Clamping actualLen to [0, seqLen] is implied: t only
  // ranges over [0, seqLen).
  ExprGraph live;
  ExprGraph advance;

  // The in-place commit gate (gated_delta_rule's iArg 0 == 1 form), in the same
  // integral position arithmetic:
  //   commit(flag) = INPUT(0) != 0   (boolean: the helpers' commitFlag->e<int>(0) != 0)
  // A streamed lane stores the final state into stateIn where it holds
  // (ScanTemplates.h emitRecurrentScanProgram).
  ExprGraph commit;

  bool ok() const { return error.empty(); }
};

// The program named by a row's RecurrentScanExpansion. An error (and
// RecurrentScanExpansion::NONE) for any row that does not name one.
// `accumulator` is the type the program's ACCUMULATOR arithmetic runs in
// (recurrentScanComputeType); it selects gated_delta_rule's reproducible
// exp polynomial (reproducible::fastExp<AccT>: the 64-bit polynomial for
// DOUBLE, the 32-bit one otherwise). The one-argument form builds the
// FLOAT32 program, for structural validation.
RecurrentScanProgram recurrentScanProgramOf(const KernelSpec& row);
RecurrentScanProgram recurrentScanProgramOf(const KernelSpec& row, DataType accumulator);

// The type a program's state and intermediates live in for a row stored as
// `storage`: floatAccumulatorOf(storage, FloatAccumulatorPolicy::WIDEN_HALF_BF16)
// under both policies -- HALF and BFLOAT16 promote to FLOAT32, every other
// storage stays itself. NATIVE_STORAGE names the program's storage rounding
// only; it never makes a narrow float the compute type.
DataType recurrentScanComputeType(const RecurrentScanProgram& program, DataType storage);

// A single operand's shape/dtype, exactly as much as
// describeRecurrentScanContractFromShapes needs to decode a
// RecurrentScanContract: it never reads an NDArray, a plan slot, or an MLIR
// Value directly. Every caller (describeImpl's NativeSlot wiring in
// RecurrentScanContract.cpp, Vulkan's MemRefType operands, a Triton
// RECURRENT_SCAN section's MLIR operands) builds this array from its own
// representation and then translates the contract's *Idx fields (below)
// into its own index space -- *Src (NativeSlot plan-wiring source) is
// describeImpl's own translation and is never written by the shared
// function directly.
struct RecurrentScanOperandShape {
  int rank = -1;
  DataType dtype = DataType::UNKNOWN;
  LongType dims[SD_MAX_RANK] = {};
  LongType dimAt(int d) const { return (d >= 0 && d < SD_MAX_RANK) ? dims[d] : -1; }
};

// What a RECURRENT_SCAN slot reads: its operand sources, sizes and optional
// flags, decoded from the op's inputs and IArgs the way the native op reads
// them (ops/declarable/generic/nn/mamba2_ssm.cpp, gated_delta_rule.cpp).
// gated_delta_rule_with_prefix requires actualLen and runs this same sequential
// recurrence, adding output 2 [L,B,H,R,C]: storage-rounded checkpoints after
// updates with t+1 < clamp(actualLen,0,L). Other prefix slots are unspecified;
// the final consumed state is written only to stateOut (or committed stateIn).
struct RecurrentScanContract {
  std::string reason;
  const KernelSpec* row = nullptr;

  int64_t batch = 0;
  // Head count at the granularity of decay/colSrc/outWeightSrc/state/output
  // (mamba2_ssm: H; gated_delta_rule: the V/gate/beta head count).
  int64_t heads = 0;
  int64_t seqLen = 0;  // L, the native (static) sequence length.
  int64_t r = 0;       // mamba2_ssm: N (state_dim). gated_delta_rule: D_k.
  int64_t c = 0;       // mamba2_ssm: P (head_dim).  gated_delta_rule: D_v.
  // rowSrc/outWeightSrc head index = outputHead / qkGroup. 1 for mamba2_ssm
  // (no grouping); heads / (K's own head count) for gated_delta_rule.
  int64_t qkGroup = 1;

  // Dispatch-local sources (input i is i, output k is numInputs + k), the
  // AttentionContract / ScanContract convention; -1 when absent.
  int decaySrc = -1;       // mamba2_ssm: A [H]. gated_delta_rule: gate [B, L, Hv].
  int decayScaleSrc = -1;  // mamba2_ssm: dt [B, L, H]. gated_delta_rule: unused (-1).
  int rowSrc = -1;         // mamba2_ssm: B [B, L, N]. gated_delta_rule: K [B, L, Hq, D_k].
  int colSrc = -1;         // mamba2_ssm: x [B, L, D] (per-head slice). gated_delta_rule: V [B, L, Hv, D_v].
  int outWeightSrc = -1;   // mamba2_ssm: C [B, L, N]. gated_delta_rule: Q [B, L, Hq, D_k].
  int betaSrc = -1;        // gated_delta_rule only: beta [B, L, Hv]. mamba2_ssm: -1.
  // rwkv_wkv7 only: a [B, L, H, R], gated by program.hasStateFeedReduce. -1 elsewhere.
  int stateFeedSrc = -1;
  // rwkv_wkv7 only: b [B, L, H, R], gated by program.hasSecondUpdateTerm. -1 elsewhere.
  int secondRowSrc = -1;
  // rwkv_wkv6 only: tf [H, R], gated by program.hasOutputBonus. -1 elsewhere.
  int outputBonusSrc = -1;
  int outSlot = -1;        // y / output 0.

  // Raw 0-based operand positions in describeRecurrentScanContractFromShapes's
  // own `inputs` array (ADR-0141) -- NOT a plan/MLIR source index. Set
  // only by that shared function; describeImpl immediately translates each
  // one into the corresponding *Src field above via its own NativeSlot
  // wiring and leaves these untouched afterward. Vulkan/Triton callers that
  // invoke the shared function directly perform the identical translation
  // into their own MLIR operand positions themselves and likewise never read
  // these fields past that point.
  int decayIdx = -1;
  int decayScaleIdx = -1;
  int rowIdx = -1;
  int colIdx = -1;
  int outWeightIdx = -1;
  int betaIdx = -1;
  int skipIdx = -1;
  int stateInIdx = -1;
  int actualLenIdx = -1;
  int commitFlagIdx = -1;
  int stateFeedIdx = -1;
  int secondRowIdx = -1;
  int outputBonusIdx = -1;

  bool hasSkip = false;
  int skipSrc = -1;  // mamba2_ssm: D_skip [H] (bArg(0)). -1 when absent.

  bool hasStateIn = false;
  int stateInSrc = -1;    // mamba2_ssm: [B, H, N, P] (bArg(1)). gated_delta_rule: [B, Hv, D_k, D_v].
  int stateOutSlot = -1;  // output 1, all rows.
  bool hasPrefix = false;
  int prefixSlot = -1;    // output 2, time-leading [L,B,H,R,C]

  // gated_delta_rule only: a scalar gating the STATE UPDATE, not the T loop's
  // trip count. A lane's T loop always runs the full `seqLen` (output is
  // computed and written for every t in [0, seqLen), unconditionally -- see
  // gatedDeltaRuleStep's unconditional qShared staging + output dot + output
  // store, helpers/cuda/gated_delta_rule.cu). Only the state-update
  // sub-expression (kShared staging, beta, and the rank-1 `update` itself)
  // is gated by `t < effectiveLen`, where effectiveLen = clamp(actualLen, 0,
  // seqLen) (read once; it is NOT per-batch), matching
  // gatedDeltaEffectiveLength + gatedDeltaRuleStep's `updateState` flag. A
  // lane that bounds the whole T loop by actualLen instead of gating only
  // the update produces wrong (unwritten) output rows for t >= actualLen.
  bool hasActualLen = false;
  int actualLenSrc = -1;

  // gated_delta_rule only: a scalar that, when its runtime value is nonzero
  // AND a stateIn buffer is present, tells the lane to write the FINAL state
  // (after the whole T loop) into stateIn's own buffer in place instead of
  // stateOut -- mirroring gatedDeltaStateTarget (helpers/cuda/gated_delta_rule.cu):
  // `commitFlag != 0 && stateIn != null ? stateIn : stateOut`. This is a
  // RUNTIME pointer/target select a lane must evaluate once, after the T
  // loop, and it affects ONLY the destination of that one final write --
  // every per-step read/write during the T loop still targets the lane's own
  // (private/workgroup) state scratch, never stateIn or stateOut directly.
  // A lane that always writes stateOut and ignores commitFlag is wrong
  // whenever the plan's aliasing layer committed to the in-place contract.
  bool hasCommitFlag = false;
  int commitFlagSrc = -1;

  DataType inputType = DataType::INHERIT;
  DataType outputType = DataType::INHERIT;

  bool supported() const { return reason.empty(); }
};

// The ONE shared entry point for every shape/dtype/arg-count-driven
// RecurrentScanContract field: batch/seqLen/heads/r/c/qkGroup,
// hasSkip/hasStateIn/hasActualLen/hasCommitFlag, inputType/outputType, the
// *Idx operand-position fields, and the chunked-prefill rejection (gated_delta_rule's
// seqLen >= 64 && !hasActualLen native-chunked-path guard lives here only).
// Knows nothing about NativeSlot/plan wiring or MLIR -- describeImpl
// (RecurrentScanContract.cpp), Vulkan admission/lowering, and a Triton
// RECURRENT_SCAN section each build a RecurrentScanOperandShape[] from their
// own representation, call this function, and translate the returned *Idx
// fields into their own source-index convention themselves. The single
// source of truth every one of those callers must delegate to instead of
// re-deriving any of this decode independently (ADR-0141).
RecurrentScanContract describeRecurrentScanContractFromShapes(
    RecurrentScanExpansion expansion, const RecurrentScanOperandShape* inputs, int numInputs,
    int numOutputs, int numBArgs, const bool* bArgs, int numIArgs, const LongType* iArgs);

// The contract of the described recurrent-scan slot, identified by its
// op-table row's RecurrentScanExpansion; *Src fields are dispatch-local
// sources (input i is i, output k is numInputs + k).
RecurrentScanContract describeRecurrentScanContract(const SlotDescriptor& slot);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_RECURRENTSCANCONTRACT_H
