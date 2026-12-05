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

#ifndef LIBND4J_KERNELSPEC_CONVOLUTIONSCHEDULE_H
#define LIBND4J_KERNELSPEC_CONVOLUTIONSCHEDULE_H

#include <graph/kernelspec/ConvolutionContract.h>
#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/QuantizedConvolutionContract.h>
#include <system/common.h>

#include <string>
#include <vector>

// ADR-0159 gap 3, option A: the ONE forward-convolution schedule every compiled
// lane emits -- an implicit GEMM whose left operand is a gather. For output
// position p (C order over the output operand's own shape) and contraction
// index k in [0, K_g):
//
//   M   = N * prod(O)            output positions per output channel
//   N_g = oC / G                 output channels per group
//   K_g = (iC / G) * prod(kernel) taps one output element folds
//
// k follows the native kernel of the row's spatial rank (ConvolutionSchedule.cpp's
// roundDigitsOf): (kernel..., c) ascending for conv1d/conv2d -- im2col's columns
// [kH, kW, iC] against weights [kH*kW*iC, oC] -- and (c, kernel...) ascending for
// conv3dnew -- vol2col's [iC, kD, kH, kW] under tensorDot. The input
// coordinate a tap reads is ConvolutionTemplates.h's forwardTapBase /
// forwardTapPosition, instantiated over ExprGraphLane: the SAME formula
// convolutionColumnProgramOf (im2col) uses, never a second copy.
//
// Group formula (one for every G): g = oc / N_g; input channel g*(iC/G) + c;
// weight in-channel c (plain) or the depthwise layout's (ic, m). G is 1 for
// conv1d/conv2d/conv3dnew and iC for depthwise_conv2d (no native op takes
// 1 < G < iC; the formula covers it anyway).
//
// Numerics:
//   float  -- accumulator floatAccumulatorOf(storage) (HALF/BF16 widen to F32),
//             association TILED_DOT: the declared relaxation native's own
//             BLAS-backed im2col GEMM already carries (MatmulContract), so float
//             parity is the matmul tolerance. The GEMM result rounds to the
//             storage type, then bias adds in storage precision (native's
//             MmulHelper -> addBias), the storage rounds the epilogue states.
//   u8/i8 x i8 -> f32 -- INT32 accumulation, exact in any order under
//             QuantizedConvolutionContract.h's term bound. A u8 input is read
//             through quantizedZeroPointShift for EVERY gathered element,
//             padded taps included (padding gathers 0, which shifts to -128),
//             so the correction quantizedZeroPointCorrection(sum_k w[k, oc]) is
//             position independent: sum (x - 128) w + 128 sum w = sum x w.
//             Epilogue: acc + correction in INT32 -> float(acc) once -> + bias.
//
// Padding taps read zero (native im2col's own zero), so a float sum includes
// the same 0 * w terms native's im2col GEMM does.
//
// This header is host-side data plus one lane-generic emission template over
// the same IndexEmitter / ValueEmitter concept emitConvolutionColumnProgram
// (ConvolutionTemplates.h) uses; RowDispatchTemplates.h binds the streams and
// admits the graphs (row_dispatch::admitScheduledConvolution /
// emitScheduledConvolution there, over dispatchConvolutionSchedule).
//
// ConvolutionGemmTemplates.h (included after RowDispatch.h, never from here --
// RowDispatch.h includes this header before its own LaneIndexBridge is
// declared, so that direction is circular) adds an OPTIONAL groups==1 GEMM
// path over KernelTemplates.h's admitStreamedContract/emitStreamedContract.
// ADR-0141 "admission == build": the choice between it and the MAC loop
// below is made once, at admission (RowDispatchTemplates.h's
// admitScheduledConvolution), never as a try-then-fall-back at emit time.
// emitConvolutionSchedule below is selected at admission for every row whose
// groups != 1 (depthwise's K_g/N_g never form one GEMM tile) and for any
// groups==1 row whose lane declines the GEMM path (ConvolutionGemmTemplates.h's
// admitConvolutionGemm); it stays unchanged by that path's presence or
// absence either way.

namespace sd {
namespace kernelspec {

// The carried-input forms of a temporal (causal) convolution -- one stage per written output, like a gradient's
// MAC-loop parts. A causal convolution reads the input history an earlier call retained as the left padding of
// its first window and writes the history the next call reads; the schedule declares that carry once, over the
// primitives every other form uses (TAKE of each source stream, SELECT between them, the LOOP fold, NARROW at the
// store, WHEN for a masked store), so no lane owns any of its arithmetic.
//
//   src(b, d, s) = x[b, s, d]                       for s >= 0
//                  history[b, d, (K-1) + s]         for -(K-1) <= s < 0, when a history is wired
//                  0                                otherwise
//   effLen       = clamp(actualLen, 0, L), or L when no actualLen operand is wired
//
//   OUTPUT  y[b, t, d] = act(bias[d] + sum_{r = 0..K-1} w[d, K-1-r] * src(b, d, t - r))
//           folded newest lag first; every product and every add rounds separately in the accumulator (native's
//           reproducible::multiply/add -- never an FMA), the bias and the activation stay in the accumulator,
//           and one narrow rounds the result to the output storage.
//   STATE   state[b, d, j]      = S(src(b, d, effLen - (K-1) + j)), j in [0, K-1)
//   PREFIX  prefix[w, b, d, j]  = S(src(b, d, (w+1) - (K-1) + j)) for w < effLen; every other slot is untouched
//           (native's snapshot output is not FULLY_WRITING, so the framework hands it over pre-zeroed). A lane that
//           stores per position leaves those slots as the caller supplied them (a masked store, WHEN); a lane that
//           stores each output whole (every whole-space lane) writes SELECT(covered, element, 0) -- the pre-zeroed
//           value -- exactly as the recurrent scan's checkpoint output does on such a lane. Both forms are this
//           schedule's own `covered` predicate over the same snapshot element.
enum class ConvolutionCarry : uint8_t { NONE, OUTPUT, STATE, PREFIX };

struct ConvolutionSchedule {
  std::string rejection;
  ConvolutionExpansion expansion = ConvolutionExpansion::NONE;
  int spatial = 0;
  int groups = 1;
  // The output channel axis within the output's own shape: NCHW/NCDHW -> 1, NHWC/NDHWC ->
  // 1 + spatial (the last axis). The SAME convention PoolingTemplates.h's own channelAxis
  // already uses (c.isNCHW ? 1 : p.spatial() + 1) -- a single source of truth, read by both
  // ConvolutionGemmTemplates.h's admission and emission so neither re-derives layout from the
  // contract on its own.
  int channelAxis = -1;
  LongType positions = 0;     // output elements (M * oC)
  LongType rounds = 0;        // K_g
  // 0: one fold over every round. > 0: the rounds are consecutive segments of this many; each
  // segment folds from zero in the accumulator and is rounded to the output storage, and the
  // rounded segments add, ascending, in the accumulator. That is a data gradient or transposed
  // convolution as native computes it: a GEMM over the contracted channel into columns of the
  // storage type (conv2dBP / depthwiseConv2dBP / deconv2d's columns), then col2im / col2vol's
  // gather over the windows. inputAddress then has a third output, true on a segment's last round.
  // Never with zeroPointShift.
  LongType segment = 0;
  bool quantized = false;
  bool zeroPointShift = false;  // u8 input: shift every gathered element by -128
  bool hasBias = false;
  DataType inputType = DataType::UNKNOWN, weightType = DataType::UNKNOWN, biasType = DataType::UNKNOWN;
  DataType outputType = DataType::UNKNOWN;
  // The fold's carried type: floatAccumulatorOf(storage) for float, INT32 for
  // a quantized pair; matmulGemmAccumulator(input, weights, computeType) when
  // the stage is wider than the output (native's GEMM into that wider result).
  DataType accumulator = DataType::UNKNOWN;
  // The result domain the bias add runs in: floatAccumulatorOf(stageType())
  // (equal to `accumulator` for a float schedule).
  DataType epilogue = DataType::UNKNOWN;
  // The stage a float schedule computes in before its one rounding into the output: native's compute target
  // (ops/declarable/helpers/convolution_output_type.h convolutionComputeType, the output's type joined with the data,
  // the weights and the bias). The GEMM result and a transposed convolution's columns round to it, the bias adds in
  // it, and the stage rounds into the output storage once. UNKNOWN is the output's type: every gradient part, the
  // quantized contract, and every schedule no operand of which is wider than its output.
  DataType computeType = DataType::UNKNOWN;
  DataType stageType() const { return computeType == DataType::UNKNOWN ? outputType : computeType; }
  // The slot output this schedule writes and the slot inputs its streams read:
  // a forward convolution's output 0 from (data, weights, bias); a gradient or
  // transposed-convolution part's own output from its own pair
  // (convolutionGradientScheduleOf / deconvolutionScheduleOf).
  int output = 0;
  int leftOperand = -1, rightOperand = -1, biasOperand = -1;
  // The MAC loop is this schedule's only form: a gradient or transposed
  // convolution part, never the forward groups==1 GEMM path (that path tiles
  // the forward convolution's own output and K over the forward bindings).
  bool macOnly = false;
  // false: the fold reads no right operand -- each round adds the left element
  // alone (a bias gradient's sum of the upstream gradient).
  bool weighted = true;
  // Stream ordinals the emission template TAKEs through (the dispatcher binds
  // them to leftOperand / rightOperand / biasOperand).
  static constexpr int kInputStream = 0;
  static constexpr int kWeightStream = 1;
  static constexpr int kBiasStream = 2;
  // A second binding of the SAME weight operand as kWeightStream, to a flat-address (TAKE)
  // callback instead of kWeightStream's round-relative (CHUNK) one once ConvolutionGemmTemplates.h
  // rebinds kWeightStream for its GEMM path -- its own Sigma-w pre-stage still needs a flat-address
  // TAKE, and reading that through kWeightStream once it is rebound would misread a flat address
  // as a round counter. Bound only when the GEMM path is selected; the MAC loop never uses it.
  static constexpr int kWeightFlatStream = 3;
  // The carried-input forms (ConvolutionCarry above): NONE for every other schedule. A carried schedule is always a
  // MAC-loop-only (macOnly) part writing slot output `output`; its `rounds` are the K lag rounds of an OUTPUT fold
  // and its inputAddress / historyAddress / weightAddress read `k` as that lag round -- or, for STATE and PREFIX
  // (no fold: `rounds` 0), as the raw actualLen (0 when none is wired), which their graphs clamp to [0, L].
  ConvolutionCarry carry = ConvolutionCarry::NONE;
  // The slot inputs of the retained history and of the INT64 actualLen scalar; -1 when not read (a history wired
  // with K == 1 holds no element and is never read).
  int historyOperand = -1, lengthOperand = -1;
  static constexpr int kHistoryStream = 4;
  static constexpr int kLengthStream = 5;
  // The storage the history and length streams read, and the floating COMPUTE type native's auto-cast gives each
  // operand (ConvolutionContract::inputCompute / weightCompute / stateCompute): a gathered element is rounded
  // through its compute type when that differs from both its storage and the accumulator. The bias reads through
  // inputCompute (native requires its dtype to be the data's).
  DataType historyType = DataType::UNKNOWN, lengthType = DataType::UNKNOWN;
  DataType inputCompute = DataType::UNKNOWN, weightCompute = DataType::UNKNOWN, historyCompute = DataType::UNKNOWN;
  // (position, k) -> (safe history flat position, in-range): the carried history's gather, the same contract as
  // inputAddress. Empty unless a history is read.
  ExprGraph historyAddress;
  // The row-authored activation (INPUT(0): the biased sum), run in the epilogue domain after the bias add; empty
  // when the op's activation iArg selects none.
  ExprGraph activation;
  // (position, k) -> (safe input flat position, in-range): the gather. A PREFIX schedule adds a third output, true
  // for the snapshot slots the actualLen covers (the masked store's predicate).
  ExprGraph inputAddress;
  // (position, k) -> weight flat position (always in range).
  ExprGraph weightAddress;
  // (position) -> bias flat position (the output channel); empty without bias.
  ExprGraph biasAddress;
  // carried + left * right (one graph so a lane's FMA walk sees the product).
  ExprGraph fold;
  // x - kQuantizedU8ZeroPoint, in the INT32 accumulator; empty unless zeroPointShift.
  ExprGraph shift;
  // acc + kQuantizedU8ZeroPoint * weightSum, in INT32; empty unless zeroPointShift.
  ExprGraph correction;
  // a + b: the bias add, in the result domain.
  ExprGraph add;
  bool ok() const { return rejection.empty(); }
  bool activated() const { return !activation.nodes().empty(); }
};

// The schedule for one forward convolution, from its decoded contract and the
// operands' own (C-order, logical) shapes and element types. `biasType` is
// UNKNOWN (and `bias` empty) when no bias is wired; a wired bias holds one
// element per output channel (native's oC == bias length). Every structural
// question a lane cannot
// answer is a typed rejection here, in admission order:
//   1. expansion: CONV_IM2COL_GEMM and DEPTHWISE_IM2COL_GEMM are scheduled;
//      SEPARABLE (a chained pointwise GEMM) and every pooling/column/backward
//      expansion decline with their reason, and DECONV is
//      deconvolutionScheduleOf's;
//   2. spatial rank 1..3, positive kernel/stride/dilation, matching operand
//      ranks, a non-empty output, no temporal history (a causal conv1d is
//      temporalConvolutionScheduleOf's, one carried schedule per output);
//   3. dtype: one float type for input and weights into a float output, with
//      a float, integer or bool bias, computed in native's compute target
//      (computeType) and rounded into the output once; one integer type for
//      input, weights, output and bias; an integer or bool input with float
//      weights of the output's type; or isQuantizedConvolutionPair with
//      describeQuantizedConvolution's bound;
//   4. groups: 1 for CONV_IM2COL_GEMM, iC for DEPTHWISE_IM2COL_GEMM, with
//      channel counts that agree with the weights;
//   5. no fused activation epilogue (contract.activation / contract.epilogue):
//      not scheduled yet, declined rather than dropped.
ConvolutionSchedule convolutionScheduleOf(const ConvolutionContract& contract, const std::vector<LongType>& input,
                                          const std::vector<LongType>& weights,
                                          const std::vector<LongType>& output, const std::vector<LongType>& bias,
                                          DataType inputType, DataType weightType, DataType biasType,
                                          DataType outputType);

// The gradients of a forward convolution's (data, weights) against its upstream
// gradient gradO: the MAC loop below over each gradient's own positions, with
// the forward contract's geometry and groups.
//   DATA    gradI[b, ic, i] = sum_{j, t} gradO[b, g*N_g + j, o(i, t)] * w(t, ic, oc)
//           k = (j, t), K = N_g * taps; o(i, t) is ConvolutionTemplates.h's
//           backwardTapPosition (native col2im's gather condition), so a tap
//           no forward window read contributes zero.
//   WEIGHTS gradW(t, in, out) = sum_{b, o} x[b, ic, forwardTap(o, t)] * gradO[b, oc, o]
//           k = (b, o), K = N * prod(O); padded taps read zero.
//   BIAS    gradB[oc] = sum_{b, o} gradO[b, oc, o], k = (b, o) (weighted false).
// `inputs`/`inputTypes` are the slot's input operands and `outputs`/
// `outputTypes` its outputs (C-order logical shapes); the contract's bindings
// name the data, weights, gradient and gradient-output slots. One float type
// throughout (native conv*_bp's DECLARE_TYPES); a quantized pair, a fused
// activation, a temporal history and a shape-only data operand decline.
enum class ConvolutionGradient : uint8_t { DATA, WEIGHTS, BIAS };
ConvolutionSchedule convolutionGradientScheduleOf(const ConvolutionContract& contract, ConvolutionGradient gradient,
                                                  const std::vector<std::vector<LongType>>& inputs,
                                                  const std::vector<DataType>& inputTypes,
                                                  const std::vector<std::vector<LongType>>& outputs,
                                                  const std::vector<DataType>& outputTypes);

// A transposed convolution (DECONV_GEMM_COL2IM, deconv2d/deconv3d) and its
// gradient (DECONV_GEMM_COL2IM_BP), as the forward convolution y -> x it
// transposes read through the same MAC loop. Output `output` of the slot:
//   deconv  y[b, oc, i] = sum_{ic, t} x[b, ic, o(i, t)] * w(t, oc, ic) + bias[oc]
//           -- the DATA gather above with y the data side and x the upstream
//           side; x of any numeric type and float weights into y =
//           matmulOutputType(x, w), each read at its own type.
//   gradI   the forward convolution of gradO through w (native runs
//           conv2d/conv3dnew on gradO, whose own SAME padding clamps at 0).
//   gradW   the WEIGHTS form with gradO the data side and x the upstream side.
//   gradB   gradO's per-channel sum over (b, spatial).
// The gradient takes one float type throughout (native deconv*_bp).
ConvolutionSchedule deconvolutionScheduleOf(const ConvolutionContract& contract, int output,
                                            const std::vector<std::vector<LongType>>& inputs,
                                            const std::vector<DataType>& inputTypes,
                                            const std::vector<std::vector<LongType>>& outputs,
                                            const std::vector<DataType>& outputTypes);

// The carried-input schedule (ConvolutionCarry) of slot output `output` of a temporal (causal) convolution: OUTPUT
// for output 0, STATE for the contract's bindings.historyOutput and PREFIX for bindings.prefixOutput, over the
// slot's operands (C-order logical shapes) and element types. Declines, in admission order:
//   1. a contract that is not a temporal convolution, or whose bindings name an operand or output the slot lacks;
//   2. an empty operand or output, or weights, bias, history, actualLen or outputs whose shapes the contract's
//      geometry does not give: x [B,L,D]; weights [D,K] / [K,D] by wFormat; bias [D]; history [B,D,K-1]; actualLen
//      a rank-0 INT64; output 0 [B,L,D]; state [B,D,K-1]; prefix [W,B,D,K-1] with W >= L;
//   3. a bias whose dtype differs from the data's (native's REQUIRE), and an output / state / prefix whose dtype is
//      not the compute type native's auto-cast gives it (ConvolutionContract::inputCompute / stateCompute).
// An integer operand is never declined here: its stream is read at its own storage and rounded through its compute
// type exactly as the native op's cast does.
ConvolutionSchedule temporalConvolutionScheduleOf(const ConvolutionContract& contract, int output,
                                                  const std::vector<std::vector<LongType>>& inputs,
                                                  const std::vector<DataType>& inputTypes,
                                                  const std::vector<std::vector<LongType>>& outputs,
                                                  const std::vector<DataType>& outputTypes);

// `position` is the launch's C-order output position (an INT64 index value).
// `index` emits in the INT64 position domain, `value` in schedule.accumulator,
// `result` in the output's compute domain (the same emitter as `value` for a
// float schedule). Returns the output-storage-typed element. The fold is
// ascending k; a missing tap contributes the padding zero exactly as native
// im2col's zero column does.
template <typename IndexEmitter, typename ValueEmitter, typename ResultEmitter>
typename IndexEmitter::Value emitConvolutionSchedule(IndexEmitter& index, ValueEmitter& value, ResultEmitter& result,
                                                     const ConvolutionSchedule& schedule,
                                                     const typename IndexEmitter::Value& position,
                                                     const std::vector<LongType>& shape) {
  using Value = typename IndexEmitter::Value;
  if (!schedule.ok()) THROW_EXCEPTION(schedule.rejection.c_str());
  const bool segmented = schedule.segment > 0;
  if (segmented && schedule.zeroPointShift)
    THROW_EXCEPTION("a segmented convolution schedule has no zero-point shift");
  // Carried: the fold (of the current segment when segmented), then the zero-point weight sum or
  // the gathered segments.
  std::vector<Value> initial{value.fill(shape, 0.0)};
  if (schedule.zeroPointShift || segmented) initial.push_back(value.fill(shape, 0.0));
  const auto carried = index.loop(schedule.rounds, initial, [&](const std::vector<Value>& acc, const Value& round) {
    std::vector<uint8_t> boolean;
    const Value k = index.broadcast(round, shape);
    const auto at = index.mapAll(schedule.inputAddress, {position, k}, shape, boolean);
    // The padding zero is selected BEFORE the zero-point shift, so a padded
    // tap of a u8 input becomes -128 like every other element.
    Value x = value.select(at[1], value.widen(index.take(ConvolutionSchedule::kInputStream, at[0], shape,
                                                         schedule.inputType), schedule.inputType),
                           value.fill(shape, 0.0));
    if (schedule.zeroPointShift) x = value.map(schedule.shift, {x}, shape);
    // An unweighted fold (a bias gradient) multiplies by an exact one rather than reading a
    // right operand it has none of; the fold graph stays the one carried + left * right.
    const Value w = !schedule.weighted ? value.fill(shape, 1.0)
                                       : value.widen(index.take(ConvolutionSchedule::kWeightStream,
                                                                index.mapAll(schedule.weightAddress, {position, k},
                                                                             shape, boolean)[0],
                                                                shape, schedule.weightType),
                                                     schedule.weightType);
    const Value folded = value.map(schedule.fold, {x, w, acc[0]}, shape);
    if (segmented) {
      // A segment's last round stores the fold as a column of the output storage and gathers it;
      // a tap no window reads through has no column (its zero is exact, never 0 * weight).
      const Value zero = value.fill(shape, 0.0);
      const Value column = value.widen(value.narrow(folded, schedule.stageType()), schedule.stageType());
      const Value gathered = value.map(schedule.add, {acc[1], value.select(at[1], column, zero)}, shape);
      return std::vector<Value>{value.select(at[2], zero, folded), value.select(at[2], gathered, acc[1])};
    }
    std::vector<Value> next{folded};
    if (schedule.zeroPointShift) next.push_back(value.map(schedule.add, {acc[1], w}, shape));
    return next;
  });
  Value sum = segmented ? carried[1] : carried[0];
  if (schedule.zeroPointShift) sum = value.map(schedule.correction, {carried[0], carried[1]}, shape);
  // Float: the GEMM result rounds to the stage first (native MmulHelper's output, the compute target), then the bias
  // adds at the stage's precision and the stage rounds into the output storage once. Quantized: float(acc) once, then
  // bias.
  const DataType stage = schedule.stageType();
  Value out = schedule.quantized ? result.widen(sum, schedule.accumulator)
                                 : result.widen(value.narrow(sum, stage), stage);
  if (schedule.hasBias) {
    std::vector<uint8_t> boolean;
    const auto biasAt = index.mapAll(schedule.biasAddress, {position}, shape, boolean);
    const Value bias = result.widen(index.take(ConvolutionSchedule::kBiasStream, biasAt[0], shape,
                                               schedule.biasType), schedule.biasType);
    out = result.map(schedule.add, {out, bias}, shape);
  }
  if (!schedule.quantized && stage != schedule.outputType) out = result.widen(result.narrow(out, stage), stage);
  return result.narrow(out, schedule.outputType);
}

// A stream element in `e`'s compute type: read at its storage `raw`, then -- when native's auto-cast rounds it
// through a floating `compute` type that is neither its storage nor the accumulator (an integer operand cast to
// the default float type before the fold widens it) -- through that type exactly, as NDArray::cast followed by
// static_cast<AccT> does. A floating operand is its own compute type, so it widens once.
//
// The cast through `compute` must be ONE rounding, from the stored value itself. widen(stored, raw) yields the stored
// value in the accumulator type; that is exact only when every value of `raw` is representable in the accumulator. A
// 64-bit integer (INT64 / UINT64) is not exact in a DOUBLE accumulator, so narrowing that already-rounded value to
// `compute` would round twice where NDArray::cast rounds once: carriedElementIsSingleRounding is the admission that
// keeps such an operand off this path (convolutionCarriedRejection declines it).
inline bool carriedElementIsSingleRounding(DataType raw, DataType compute, DataType accumulator) {
  if (raw == compute || compute == accumulator) return true;
  return raw != DataType::INT64 && raw != DataType::UINT64;
}

template <typename Emitter, typename Value>
Value carriedElement(Emitter& e, const Value& stored, DataType raw, DataType compute, DataType accumulator) {
  Value element = e.widen(stored, raw);
  if (raw != compute && compute != accumulator) element = e.widen(e.narrow(element, compute), compute);
  return element;
}

// A carried-input schedule's emission (ConvolutionCarry != NONE) for one output position, over the same three typed
// regions emitConvolutionSchedule uses: `index` in INT64, `value` in schedule.accumulator, `result` in
// schedule.epilogue (the accumulator too). `position` is the launch's C-order position over `shape`, the written
// output's own shape. Returns the output-storage-typed element. A PREFIX schedule's element is one snapshot slot,
// and the slots beyond actualLen are not its to write:
//   `live` non-null  receives the boolean the actualLen covers (the masked store's predicate); the caller stores only
//                    where it holds, so every other slot keeps the value the caller supplied (a lane that stores per
//                    position);
//   `live` null      the caller stores each slot whole (a whole-space lane): an uncovered slot is SELECTed to the zero
//                    base of the pre-zeroed output (native's snapshot output is not FULLY_WRITING), so the returned
//                    element is the complete slot value.
// Every other schedule ignores `live`.
template <typename IndexEmitter, typename ValueEmitter, typename ResultEmitter>
typename IndexEmitter::Value emitCarriedConvolution(IndexEmitter& index, ValueEmitter& value, ResultEmitter& result,
                                                    const ConvolutionSchedule& schedule,
                                                    const typename IndexEmitter::Value& position,
                                                    const std::vector<LongType>& shape,
                                                    typename IndexEmitter::Value* live = nullptr) {
  using Value = typename IndexEmitter::Value;
  if (!schedule.ok()) THROW_EXCEPTION(schedule.rejection.c_str());
  if (schedule.carry == ConvolutionCarry::NONE) THROW_EXCEPTION("a carried-input emission reached a schedule that carries none");
  const bool fold = schedule.carry == ConvolutionCarry::OUTPUT;
  // One window source element at `k`: the data where the lag reaches inside the call, the carried history where
  // it reaches back into the previous call's, zero beyond -- in the accumulator type.
  const auto source = [&](const Value& k, Value* covered) -> Value {
    std::vector<uint8_t> boolean;
    const auto dataAt = index.mapAll(schedule.inputAddress, {position, k}, shape, boolean);
    const Value data = carriedElement(value, index.take(ConvolutionSchedule::kInputStream, dataAt[0], shape,
                                                        schedule.inputType),
                                      schedule.inputType, schedule.inputCompute, schedule.accumulator);
    if (covered != nullptr) *covered = dataAt[2];
    Value beyond = value.fill(shape, 0.0);
    if (schedule.historyOperand >= 0) {
      std::vector<uint8_t> historyBoolean;
      const auto historyAt = index.mapAll(schedule.historyAddress, {position, k}, shape, historyBoolean);
      const Value history = carriedElement(value, index.take(ConvolutionSchedule::kHistoryStream, historyAt[0], shape,
                                                             schedule.historyType),
                                           schedule.historyType, schedule.historyCompute, schedule.accumulator);
      beyond = value.select(historyAt[1], history, beyond);
    }
    return value.select(dataAt[1], data, beyond);
  };

  if (!fold) {
    // STATE / PREFIX: one source element at the effective length, converted to the state's storage.
    Value length = index.fill(shape, 0.0);
    if (schedule.lengthOperand >= 0)
      length = index.widen(index.take(ConvolutionSchedule::kLengthStream, index.fill(shape, 0.0), shape,
                                      schedule.lengthType),
                           schedule.lengthType);
    const bool prefix = schedule.carry == ConvolutionCarry::PREFIX;
    Value covered{};
    const Value element = source(length, prefix ? &covered : nullptr);
    if (prefix && live != nullptr) *live = covered;
    // Stored whole: the slots the actualLen leaves untouched hold the pre-zeroed zero (see the contract above).
    if (prefix && live == nullptr)
      return value.narrow(value.select(covered, element, value.fill(shape, 0.0)), schedule.outputType);
    return value.narrow(element, schedule.outputType);
  }

  // OUTPUT: the newest-lag-first fold. Each round gathers one lag's source and weight and adds their separately
  // rounded product to the carried sum (the fold graph states the rounding boundary).
  std::vector<Value> initial{value.fill(shape, 0.0)};
  const auto carried = index.loop(schedule.rounds, initial, [&](const std::vector<Value>& acc, const Value& round) {
    std::vector<uint8_t> boolean;
    const Value lag = index.broadcast(round, shape);
    const Value weight = carriedElement(value,
        index.take(ConvolutionSchedule::kWeightStream,
                   index.mapAll(schedule.weightAddress, {position, lag}, shape, boolean)[0], shape,
                   schedule.weightType),
        schedule.weightType, schedule.weightCompute, schedule.accumulator);
    const Value x = source(lag, nullptr);
    return std::vector<Value>{value.map(schedule.fold, {x, weight, acc[0]}, shape)};
  });
  // Native adds the bias and applies the activation in the accumulator and rounds once, at the store.
  Value out = result.widen(carried[0], schedule.accumulator);
  if (schedule.hasBias) {
    std::vector<uint8_t> boolean;
    const auto biasAt = index.mapAll(schedule.biasAddress, {position}, shape, boolean);
    const Value bias = carriedElement(result,
        index.take(ConvolutionSchedule::kBiasStream, biasAt[0], shape, schedule.biasType), schedule.biasType,
        schedule.inputCompute, schedule.epilogue);
    out = result.map(schedule.add, {out, bias}, shape);
  }
  if (schedule.activated()) out = result.map(schedule.activation, {out}, shape);
  return result.narrow(out, schedule.outputType);
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_CONVOLUTIONSCHEDULE_H
