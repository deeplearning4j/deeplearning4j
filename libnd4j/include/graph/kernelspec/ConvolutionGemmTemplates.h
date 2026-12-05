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

// ADR-0159 gap 3 / ADR-0141: the OPTIONAL groups==1 GEMM tiling for
// ConvolutionSchedule.h's forward-convolution schedule (conv1d/conv2d/conv3dnew; never
// depthwise's groups==iC -- its K_g/N_g do not form one (M,K)x(K,N) tile, so it keeps
// ConvolutionSchedule.h's own emitConvolutionSchedule MAC loop as that geometry's schedule,
// not as this file's fallback). Built over KernelTemplates.h's admitStreamedContract /
// emitStreamedContract and the SAME schedule.inputAddress / schedule.weightAddress / shift /
// add / correction graphs the MAC loop already admits -- never a second copy of the gather math.
//
// The two operand tiles this file hands to admitStreamedContract / emitStreamedContract are
// genuine rank-2 [M,tile] / [N,tile] tiles (M: every output axis but the channel one, folded; N:
// the channel axis alone) -- never the schedule's full dense output shape ahead of a trailing
// K-tile axis. A real EMIT-mode CONTRACT (tt.dot and every other matrix-unit primitive it stands
// for) takes exactly two rank-2 tiles; presenting anything wider only ever forced EXPAND
// (RowDispatchTemplates.h's now-deleted rank check). The GEMM's 2-D result is presented back into
// `shape`'s own axis order before the epilogue/store (emitConvolutionGemmSchedule's own doc,
// below) under either of two orientations (ConvolutionGemmOrientation, below): CHANNEL_LAST
// (every axis after the channel axis has extent 1 -- NHWC/NDHWC; the input tile is "left", the
// weight tile "right", result [M,N]) or CHANNEL_FIRST_TRANSPOSED (every axis before the channel
// axis has extent 1 -- NCHW/NCDHW with a size-1 batch; the weight tile is "left", the input tile
// "right", result [N,M]). The chosen orientation's own axis-run being all-1 is what makes the
// RESHAPE zero-cost (never Triton's tokenContract nor Vulkan's vulkanTensorContract lane
// registers TensorOp::PERMUTE -- grep-checked against every lane that does:
// Reference/ACL/MLX/OpenVINO/NNAPI/OneDnnGraph/StableHlo -- so a reshape is the only route either
// lane has for presenting a 2-D CONTRACT result back into `shape`'s own axis order). A row where
// NEITHER orientation's axis-run is all-1 (case (c): e.g. NCHW/NCDHW with batch > 1 -- the common
// ONNX/PyTorch-import default) has NO RESHAPE-only presentation, and no OFFSET+TAKE inversion
// transfers from RowDispatchTemplates.h's whole-matmul BATCH/M/N precedent either: that idiom
// (wholeMatmulOutputScales / the matmul WHOLE branch, RowDispatchTemplates.h:1855-1945) lives
// inside `if constexpr (LaneWholeSpace<Lane>::value)` and is compiled only for the wholeSpace
// (MLX) lane, whose own CONTRACT/TAKE emitters perform the actual position-keyed gather against
// the whole array a stream-bind hands them. Triton's generic TensorOp::TAKE handler
// (TritonKernelExprLane.cpp's tokenTake) does no indexing of its own -- it forwards whatever the
// bound stream loader returns, so a loader that returns a fixed value regardless of the
// requested position performs no inversion on Triton at all. Vulkan's matrix-unit CONTRACT
// (vulkanTensorContract, SpirvSimtLane.h) is hard-restricted to an all-1 output tile (one scalar
// per invocation), so there is never a whole-M-by-N GEMM result value on Vulkan for a later TAKE
// to re-index either. Case (c) therefore declines the GEMM path exactly like an invalid channel
// axis does: convolutionGemmOrientationRejection (below) returns a named, non-empty reason, and
// the row schedules through ConvolutionSchedule.h's own MAC loop instead, unchanged, exactly as
// every groups!=1 row already does. Admission's remaining capability-only declines (a lane
// missing OFFSET/TAKE/POSITIONS or a LaneIndexBridge, admitConvolutionGemm below) are unrelated
// to this shape-structural one and still apply only once a valid orientation exists.
//
// Why this is its own header, not part of ConvolutionSchedule.h: the weight (right) tile's
// address depends on `position` (the output channel), so its per-round read has to be rebound
// through a closure that converts the K-loop's round counter back from the lane's Index domain
// into the ExprGraph Value domain the schedule's weightAddress graph evaluates in. The only
// correct, already-tested way to do that conversion for BOTH unified-representation lanes
// (Value == Index) and split lanes (separate valueFromIndex/indexFromValue hooks) is
// RowDispatch.h's own LaneIndexBridge (RowDispatch.h:1624). RowDispatch.h includes
// ConvolutionSchedule.h in its own alphabetical include block, long before its own
// LaneIndexBridge is declared, so ConvolutionSchedule.h including RowDispatch.h back would place
// the LaneIndexBridge lookup at a point in RowDispatch.h's single top-to-bottom parse that
// precedes LaneIndexBridge's declaration -- an ordering every translation unit shares, since
// RowDispatch.h parses its own body in exactly that order every time it is included. This header
// carries no include for RowDispatch.h either, for the identical reason; it relies entirely on the
// guard below to prove it is only ever reached after RowDispatch.h's LaneIndexBridge already
// exists in the same parse, exactly the way FamilyStageDispatch.h proves the same thing for
// RowDispatchTemplates.h's own helpers.
//
// ADR-0141 "admission == build": the groups==1-vs-MAC-loop choice is made ONCE, by
// admitScheduledConvolution (RowDispatchTemplates.h), which calls admitConvolutionGemm below as
// part of admission and records its rejection (if any) only as a diagnostic -- the row is
// admitted through the MAC loop's own requirements either way, since the MAC loop's primitives
// (TAKE/WIDEN/NARROW/SELECT/FILL/LOOP) are also what this file's own Sigma-w pre-stage and
// bias epilogue use. emitScheduledConvolution then evaluates the IDENTICAL deterministic
// admitConvolutionGemm(...).empty() predicate (same lane, same tables, same schedule -- the same
// inputs always give the same answer, exactly how dispatchConvolutionSchedule(d) itself is
// independently recomputed in both admission and emission today) and emits EXACTLY ONE of
// emitConvolutionGemmSchedule below or ConvolutionSchedule.h's emitConvolutionSchedule -- never
// a try-then-fallback inside one emission call, and emitConvolutionGemmSchedule itself never
// falls back to the MAC loop; it throws if reached unadmitted, the same contract every other
// emitFoo in this tree keeps with its admitFoo.
//
// ADR-0159 gap 3 follow-up / ADR-0162: case (c) (convolutionGemmOrientationRejection's own
// decline, e.g. NCHW/NCDHW with batch > 1) is no longer always a decline. RowDispatchStages.cpp's
// dispatchStages admits it as a TWO-PART staged program instead, whenever the GEMM's own m*n
// scratch (below) fits a LongType-addressed allocation: part 0 runs the IDENTICAL CONTRACT this
// file always emitted (emitConvolutionGemmContract), but instead of `value.reshape(gemm, shape)`
// -- never valid for case (c), the whole reason this orientation declined a direct presentation
// in the first place -- it stores the CONTRACT's raw, un-epilogued result into a plan-owned
// KernelScratch at the real position's own flat offset (positionM + positionN: the same two
// shape-flat, digit-zeroed decompositions this file already builds for the input/weight tile
// gather sum back to the real position exactly, so no second, compact M,N-only coordinate scheme
// is needed). Part 1 is a plain per-real-position stage (schedule.positions, no tiledSpace --
// never TILE/WHOLE, so this part is always safe to decode the ordinary way): it rebuilds
// `position` precisely as the direct path does, reads the matching scratch element back, and runs
// emitConvolutionGemmEpilogue -- byte-for-byte the SAME correction/widen/narrow/bias tail the
// direct path already ran right after its own reshape, never a second copy of that math. Writing
// the CONTRACT's own dense tile into scratch is never a permute (scratch's declared shape IS the
// tile's own [M,N]/[N,M] form); reading one scratch element back by a computed flat offset is a
// plain gather (TAKE), which every lane already has -- the permute-only gap this file's own
// doc above describes never actually has to be crossed. CHANNEL_LAST and CHANNEL_FIRST_TRANSPOSED
// keep today's one-part direct-write schedule unchanged; staging is case (c)'s admission choice
// alone, made once by dispatchStages and read identically by admitConvolutionGemm
// (convolutionGemmNeedsStaging) and convolutionGemmContractOrder, never a runtime fallback.

#ifndef LIBND4J_KERNELSPEC_CONVOLUTIONGEMMTEMPLATES_H
#define LIBND4J_KERNELSPEC_CONVOLUTIONGEMMTEMPLATES_H

#ifndef LIBND4J_KERNELSPEC_ROW_DISPATCH_TEMPLATES_H
#error "ConvolutionGemmTemplates.h is included only from RowDispatchTemplates.h, after RowDispatch.h's own LaneIndexBridge is already declared"
#endif

#include <graph/kernelspec/ConvolutionSchedule.h>
#include <graph/kernelspec/KernelTemplates.h>

#include <string>
#include <type_traits>
#include <vector>

namespace sd {
namespace kernelspec {

// Neither Triton's tokenContract nor Vulkan's vulkanTensorContract lane registers
// TensorOp::PERMUTE (grep-checked against every lane that does: Reference/ACL/MLX/OpenVINO/
// NNAPI/OneDnnGraph/StableHlo; TritonKernelExprLane.cpp has no PERMUTE emit at all), so a
// RESHAPE-only presentation of this rank-2 GEMM's 2-D CONTRACT result is available exactly when
// that reshape moves no data -- i.e. when the CONTRACT's two axes are already adjacent and in
// `shape`'s own relative order. There are exactly two ways that holds, and the GEMM runs
// CHANNEL_LAST or CHANNEL_FIRST_TRANSPOSED, never a third in-between presentation:
//  - CHANNEL_LAST: every axis AFTER the channel axis has extent 1 (always true once the channel
//    axis is `shape`'s own trailing non-unit axis -- NHWC/NDHWC, or any layout whose spatial tail
//    happens to be all-1). left = the gathered input tile [M,tile]; right = the weight tile
//    [N,tile]; the [M,N] result reshapes directly into `shape` because M's digits are already
//    adjacent and leading, N already trailing.
//  - CHANNEL_FIRST_TRANSPOSED: every axis BEFORE the channel axis has extent 1 (NCHW/NCDHW with a
//    size-1 batch -- the only axis preceding `channelAxis=1` for these layouts). The product is
//    computed transposed instead: left = the weight tile [N,tile]; right = the gathered input
//    tile [M,tile], read through tokenContract's existing right-operand transpose convention
//    (TritonKernelExprLane.cpp's CONTRACT axes[1]==-1, used unchanged either way -- see
//    emitConvolutionGemmSchedule's own doc). The [N,M] result reshapes directly into `shape`
//    because every leading axis before N collapses to a no-op unsqueeze and M's digits are
//    already adjacent and trailing in their existing relative order.
// A row where NEITHER holds (e.g. NCHW/NCDHW with batch > 1: a real axis before the channel axis
// AND a real axis after it, simultaneously) has no RESHAPE-only presentation, and no positional
// lane has a working whole-tile un-permute to fall back to either (ConvolutionGemmTemplates.h's
// own header doc, above) -- convolutionGemmOrientationRejection (below) declines this row's
// one-part GEMM, and dispatchStages stages it instead (convolutionGemmContractStageOf), never a
// third orientation.
enum class ConvolutionGemmOrientation { CHANNEL_LAST, CHANNEL_FIRST_TRANSPOSED };

// True when every axis in `shape[begin, end)` has extent 1 -- the no-data-movement-reshape test
// both orientations above and convolutionGemmOrientationRejection share, so neither re-derives it.
inline bool convolutionGemmEveryAxisIsOne(const std::vector<LongType>& shape, size_t begin, size_t end) {
  for (size_t d = begin; d < end && d < shape.size(); ++d)
    if (shape[d] != 1) return false;
  return true;
}

// The rank-2 presentation's M/N split of `shape` (emitConvolutionGemmSchedule's own doc): M folds
// every output axis but the channel one; N is the channel axis alone. Also resolves which of the
// two orientations above this `shape` presents -- the ONE shared source of both the split's
// shapes and the orientation; emission calls it to build its tile/position/output shapes AND to
// pick which operand is "left"; admission calls it for the identical orientation choice, so the
// two can never diverge (ADR-0141 "admission == build"). Only ever called after
// convolutionGemmOrientationRejection has returned empty (a non-empty rejection means neither
// orientation's no-data-movement reshape test holds, and this function's own choice below would
// be meaningless).
struct ConvolutionGemmTiling {
  LongType m = 1;
  LongType n = 1;
  std::vector<LongType> shapeM;  // `shape`, channel axis collapsed to extent 1 (the M-only sample)
  std::vector<LongType> shapeN;  // `shape`, every axis but the channel one collapsed to 1 (N-only)
  ConvolutionGemmOrientation orientation = ConvolutionGemmOrientation::CHANNEL_LAST;
};

inline ConvolutionGemmTiling convolutionGemmTilingOf(const ConvolutionSchedule& schedule,
                                                      const std::vector<LongType>& shape) {
  ConvolutionGemmTiling t;
  const size_t nAxis = static_cast<size_t>(schedule.channelAxis);
  t.n = shape.at(nAxis);
  t.shapeM = shape;
  t.shapeM[nAxis] = 1;
  t.shapeN.assign(shape.size(), 1);
  t.shapeN[nAxis] = t.n;
  t.m = 1;
  for (size_t d = 0; d < shape.size(); ++d)
    if (d != nAxis) t.m *= shape[d];
  // CHANNEL_LAST is preferred when both orientations' reshape test happens to hold (e.g. every
  // spatial extent is 1): it is the cheaper, non-transposed product and matches what this file
  // already emitted before CHANNEL_FIRST_TRANSPOSED existed, so no row that worked before changes
  // which physical operand it presents as "left".
  const bool channelLast = convolutionGemmEveryAxisIsOne(shape, nAxis + 1, shape.size());
  const bool channelFirstTransposed = convolutionGemmEveryAxisIsOne(shape, 0, nAxis);
  t.orientation = channelLast ? ConvolutionGemmOrientation::CHANNEL_LAST
                               : ConvolutionGemmOrientation::CHANNEL_FIRST_TRANSPOSED;
  return t;
}

// The type the GEMM's CONTRACT reads the gathered input in: a u8 input's zero-point shift
// (x - kQuantizedU8ZeroPoint, applied by the input tile reader before the product, a padded tap
// included) leaves every value an exact INT8, so the shifted input is presented as INT8; any
// other input as its own storage.
inline DataType convolutionGemmInputType(const ConvolutionSchedule& schedule) {
  return schedule.zeroPointShift ? DataType::INT8 : schedule.inputType;
}

// The groups==1 GEMM's one CONTRACT tuple, under `tiling`'s orientation: (input, weight) under
// CHANNEL_LAST, (weight, input) under CHANNEL_FIRST_TRANSPOSED, accumulated in
// schedule.accumulator as a TILED_DOT, EXACT-read dot. The native groups==1 conv GEMM (im2col +
// MmulHelper::matmul, a BLAS/oneDNN-backed blocked contraction) is the same association class as
// a native matmul row, never SERIAL_FMA's bit-exact ascending-K recurrence. Admission
// (admitConvolutionGemm), emission (emitConvolutionGemmSchedule) and the EMIT-vs-EXPAND rule
// (RowDispatchTemplates.h's convolutionGemmContractOrder) all read this one tuple.
inline ContractSignature convolutionGemmContractSignature(const ConvolutionSchedule& schedule,
                                                          const ConvolutionGemmTiling& tiling) {
  const bool channelLast = tiling.orientation == ConvolutionGemmOrientation::CHANNEL_LAST;
  const DataType input = convolutionGemmInputType(schedule);
  ContractSignature signature;
  signature.left = channelLast ? input : schedule.weightType;
  signature.right = channelLast ? schedule.weightType : input;
  signature.compute = signature.accumulator = schedule.accumulator;
  signature.result = schedule.accumulator;
  signature.association = MatmulProgramKind::TILED_DOT;
  signature.rounding = ContractRounding::NATIVE_DOT;
  signature.narrowing = ContractNarrowing::NONE;
  signature.inputPrecision = ContractInputPrecision::EXACT;
  signature.fusedMultiplyAdd = true;
  return signature;
}

// The groups==1 GEMM's matmul program: no prologue, no passes, and the identity epilogue (the
// dot product itself; the convolution's own epilogue runs outside the CONTRACT). The ONE program
// admitConvolutionGemm admits (admitStreamedContract over it, numParams 0), emitConvolutionGemmContract
// emits, and RowDispatchTemplates.h's convolutionScheduleUses states the trial's asks over.
inline MatmulProgram convolutionGemmProgram() {
  MatmulProgram program;
  ExprGraph identity;
  identity.setRoot(identity.input(0));
  program.epilogue = identity;
  return program;
}

// Non-empty whenever `shape` has no RESHAPE-only GEMM presentation: an invalid channelAxis (a
// structural shape fact), or a row where NEITHER CHANNEL_LAST nor CHANNEL_FIRST_TRANSPOSED's
// axis-run is all-1 (case (c): e.g. NCHW/NCDHW with batch > 1). The latter is also a structural
// shape fact, not a lane-capability one: there is no OFFSET+TAKE (or any other) inversion that
// holds on every positional lane admitting a conv GEMM at all -- Triton's generic TAKE handler
// (tokenTake) performs no indexing of its own, only the wholeSpace (MLX) lane's own CONTRACT/TAKE
// emitters do that, and Vulkan's matrix-unit CONTRACT (vulkanTensorContract) is hard-restricted
// to a single-scalar output tile, so there is never a whole-tile GEMM result on Vulkan to
// re-index after the fact either (ConvolutionGemmTemplates.h's own header doc, above). A lane's
// own missing OFFSET/TAKE/POSITIONS/LaneIndexBridge capability is checked separately, in
// admitConvolutionGemm, since that is a lane fact, never a shape fact.
inline std::string convolutionGemmOrientationRejection(const ConvolutionSchedule& schedule,
                                                       const std::vector<LongType>& shape) {
  if (schedule.channelAxis < 0 || static_cast<size_t>(schedule.channelAxis) >= shape.size())
    return "convolution GEMM presentation needs a valid channel axis; schedule.channelAxis=" +
           std::to_string(schedule.channelAxis) + " for a rank-" + std::to_string(shape.size()) + " shape";
  const size_t nAxis = static_cast<size_t>(schedule.channelAxis);
  const bool channelLast = convolutionGemmEveryAxisIsOne(shape, nAxis + 1, shape.size());
  const bool channelFirstTransposed = convolutionGemmEveryAxisIsOne(shape, 0, nAxis);
  if (!channelLast && !channelFirstTransposed)
    return "neither CHANNEL_LAST nor CHANNEL_FIRST_TRANSPOSED axis-run is all-1 for this shape "
           "(e.g. NCHW/NCDHW with batch > 1); no RESHAPE-only GEMM presentation exists and no "
           "positional lane can invert a whole-tile CONTRACT result through OFFSET+TAKE "
           "(Triton's generic TAKE handler does no indexing of its own; Vulkan's matrix-unit "
           "CONTRACT is single-output-position-only) -- the MAC loop is this row's schedule "
           "instead";
  return "";
}

// True exactly for case (c) (convolutionGemmOrientationRejection's own decline whose channel
// axis is otherwise valid): the shape-structural fact RowDispatchStages.cpp's dispatchStages,
// admitConvolutionGemm and convolutionGemmContractOrder all read identically to decide whether
// THIS row's GEMM is the direct one-part schedule (false here), the staged two-part one (true,
// gated further by dispatchStages' own local scratch byte-size check), or no GEMM at all
// (an invalid channel axis, or groups != 1 -- neither is this function's call to make).
inline bool convolutionGemmNeedsStaging(const ConvolutionSchedule& schedule, const std::vector<LongType>& shape) {
  if (schedule.channelAxis < 0 || static_cast<size_t>(schedule.channelAxis) >= shape.size()) return false;
  const size_t nAxis = static_cast<size_t>(schedule.channelAxis);
  const bool channelLast = convolutionGemmEveryAxisIsOne(shape, nAxis + 1, shape.size());
  const bool channelFirstTransposed = convolutionGemmEveryAxisIsOne(shape, 0, nAxis);
  return !channelLast && !channelFirstTransposed;
}

// The [outer, inner] space a groups==1 GEMM row's output positions form as its [M,N] product
// (KernelStage::tiledSpace, ADR 0162): [M, N] under CHANNEL_LAST, [N, M] under
// CHANNEL_FIRST_TRANSPOSED -- the product's own row-major order, so a position's flat index is
// outer * inner + inner either way. Empty for a row with no GEMM presentation (groups != 1, or
// convolutionGemmOrientationRejection's case (c)); such a row's stage presents plain positions.
inline std::vector<LongType> convolutionGemmTiledSpace(const ConvolutionSchedule& schedule,
                                                       const std::vector<LongType>& shape) {
  if (schedule.groups != 1 || !convolutionGemmOrientationRejection(schedule, shape).empty()) return {};
  const ConvolutionGemmTiling tiling = convolutionGemmTilingOf(schedule, shape);
  if (tiling.orientation == ConvolutionGemmOrientation::CHANNEL_LAST) return {tiling.m, tiling.n};
  return {tiling.n, tiling.m};
}

// Case (c)'s staged CONTRACT part (RowDispatchStages.cpp's dispatchStages part 0), built in this
// one place: the epilogue part re-evaluates the GEMM-vs-MAC-loop verdict on this IDENTICAL stage
// (RowDispatchTemplates.h's admitScheduledConvolution/emitScheduledConvolution), so the two parts
// can never disagree and part 1 never reads scratch part 0 did not write. Case (c) always resolves
// CHANNEL_FIRST_TRANSPOSED (convolutionGemmTilingOf: its channel-last test fails by definition),
// so the tiled space is the [N, M] product.
inline KernelStage convolutionGemmContractStageOf(const ConvolutionSchedule& schedule,
                                                  const std::vector<LongType>& shape) {
  const ConvolutionGemmTiling tiling = convolutionGemmTilingOf(schedule, shape);
  KernelStage contract{0, -1, schedule.positions, 0, {0}};
  contract.tiledSpace = tiling.orientation == ConvolutionGemmOrientation::CHANNEL_LAST
                            ? std::vector<LongType>{tiling.m, tiling.n}
                            : std::vector<LongType>{tiling.n, tiling.m};
  return contract;
}

// The stage whose presentation decides a convolution row's GEMM-vs-MAC-loop verdict: a staged
// row's epilogue part takes its CONTRACT part's verdict, never one of its own.
inline KernelStage convolutionGemmVerdictStageOf(const ConvolutionSchedule& schedule,
                                                 const std::vector<LongType>& shape, const KernelStage& stage) {
  return stage.scratch.empty() || stage.part == 0 ? stage : convolutionGemmContractStageOf(schedule, shape);
}

// The staged CONTRACT part's INT64 addressing. A TILE program presents case (c)'s [N, M] product,
// whose flat index is n * M + m with m running over every non-channel axis merged in C order --
// NOT the output's own dense offset once a real axis precedes the channel axis (batch > 1), which
// is exactly what inputAddress/weightAddress decode. Each tile coordinate (LaneTileOffsets:
// coordinate times the tiled axis' flat stride, M for the N axis and 1 for the M axis) is
// therefore mapped to its real digit offset first: m splits around the channel axis into
// outer = m / inner and rest = m - outer * inner (inner = the extent product after the channel
// axis) and is re-spread as outer * (N * inner) + rest; the N contribution n * M becomes n * inner.
// A program presenting positions already decodes its real position over the output shape
// (presentedSamples), so it never reads tileM/tileN. `scratch` sums the two real digit offsets
// into the real output flat offset part 1 reads back at its own position.
struct ConvolutionGemmStagedAddressing {
  ExprGraph tileM;
  ExprGraph tileN;
  ExprGraph scratch;
};

inline ConvolutionGemmStagedAddressing convolutionGemmStagedAddressingOf(const ConvolutionSchedule& schedule,
                                                                        const std::vector<LongType>& shape) {
  const ConvolutionGemmTiling tiling = convolutionGemmTilingOf(schedule, shape);
  if (tiling.orientation != ConvolutionGemmOrientation::CHANNEL_FIRST_TRANSPOSED)
    THROW_EXCEPTION("staged convolution GEMM addressing is defined over case (c)'s [N, M] product only");
  LongType inner = 1;
  for (size_t d = static_cast<size_t>(schedule.channelAxis) + 1; d < shape.size(); ++d) inner *= shape[d];
  const double innerExtent = static_cast<double>(inner);
  const double channelSpan = static_cast<double>(tiling.n) * innerExtent;
  const double mExtent = static_cast<double>(tiling.m);
  ConvolutionGemmStagedAddressing a;
  a.tileM = exprGraphOf([&](ExprGraph& g) {
    const auto m = g.input(0);
    const auto outer = m / innerExtent;
    return outer * channelSpan + (m - outer * innerExtent);
  });
  a.tileN = exprGraphOf([&](ExprGraph& g) { return (g.input(0) / mExtent) * innerExtent; });
  a.scratch = exprGraphOf([](ExprGraph& g) { return g.input(0) + g.input(1); });
  return a;
}

// The generic per-MatmulDim-component canonical stride: `dim.component` picks which of
// `batchStride`/`mStride`/`nStride` applies (0 for ZERO/K), then the result is scaled by
// `dim.divisor`. Used ONLY by RowDispatchTemplates.h's wholeMatmulOutputScales (a batched
// matmul's BATCH/M/N product, the whole-space/MLX emission's own OFFSET-inversion precedent --
// RowDispatchTemplates.h's `if constexpr (LaneWholeSpace<Lane>::value)` branch); conv's own
// M(fold)/N(channel) product does NOT share it (ConvolutionGemmTemplates.h's own header doc,
// above: no positional lane has a working OFFSET+TAKE un-permute for a conv GEMM's case (c), so
// it declines instead of ever needing output scales of its own). Hosted HERE (not next to
// wholeMatmulOutputScales in RowDispatchTemplates.h) only because RowDispatchTemplates.h:48
// #includes this header textually BEFORE its own body (where wholeMatmulOutputScales lives,
// ~line 423) is parsed -- a helper used by code spliced in at line 48 cannot be defined later in
// the same file. Both this header's own `sd::kernelspec` namespace block and
// RowDispatchTemplates.h's later reopening of the identical namespace are the same translation
// unit, so ordinary declared-before-use name lookup finds this from either side.
inline std::vector<LongType> componentOutputScales(const std::vector<MatmulDim>& dims, LongType batchStride,
                                                     LongType mStride, LongType nStride) {
  std::vector<LongType> scales;
  for (const auto& dim : dims) {
    const LongType stride = dim.component == MatmulDim::BATCH ? batchStride :
                            dim.component == MatmulDim::M ? mStride : dim.component == MatmulDim::N ? nStride : 0;
    scales.push_back(stride * dim.divisor);
  }
  return scales;
}

// Whether `schedule`'s groups==1 row can stream through admitStreamedContract. Declines (a
// non-empty rejection, never reaching emission unadmitted) when:
// - groups != 1: depthwise's geometry is never this schedule (ConvolutionSchedule.h's own
//   header doc); this is a structural fact about the row, not a capability gap, so it is
//   checked first and unconditionally, never inferred from an op name.
// - the channel axis is invalid, or NEITHER orientation's axis-run is all-1 (case (c): e.g.
//   NCHW/NCDHW with batch > 1 -- convolutionGemmOrientationRejection's own doc, above): both are
//   shape-structural declines -- the former because there is no channel axis to split on, the
//   latter because no RESHAPE-only presentation exists and no OFFSET+TAKE (or other) inversion
//   holds on every positional lane that admits a conv GEMM at all.
// - the lane has no LaneIndexBridge (RowDispatch.h:1624): the weight tile's gather (below) needs
//   the K-loop's round-counter Index converted back to a Value to re-evaluate weightAddress
//   each round; a lane with neither a unified Value/Index representation nor the split
//   valueFromIndex/indexFromValue hooks cannot do that conversion at all.
// - the lane's CONTRACT statement does not cover convolutionGemmContractSignature's
//   (left, right, schedule.accumulator) -- left/right being (input, schedule.weightType) under
//   CHANNEL_LAST or the swapped (schedule.weightType, input) under CHANNEL_FIRST_TRANSPOSED, the
//   SAME convolutionGemmTilingOf orientation emission reads, with `input` the presented type
//   (convolutionGemmInputType: a zero-point-shifted u8 is INT8) -- as a TILED_DOT, EXACT-read dot
//   (tables.tensors.contractRejection, inside admitStreamedContract) when the lane EMITs CONTRACT;
//   an EXPAND-mode lane (no matrix unit) is never rejected on that signature and instead runs the
//   identical carried+left*right fused recurrence (contractFmaSumGraph) ConvolutionSchedule.h's
//   own `schedule.fold` already computes, through the shared template instead of a
//   convolution-local copy.
template <typename Lane>
RouteVerdict admitConvolutionGemm(Lane& lane, const KernelLane<Lane>& tables, const ConvolutionSchedule& schedule,
                                 const std::vector<LongType>& shape, const ContractOrder& contractOrder,
                                 const KernelStage& stage) {
  if (schedule.groups != 1)
    return "groups=" + std::to_string(schedule.groups) + " is not one (M,K)x(K,N) GEMM tile; the MAC loop is this "
           "geometry's schedule";
  const std::string layout = convolutionGemmOrientationRejection(schedule, shape);
  // Case (c) (`layout` non-empty, channel axis otherwise valid) is a decline only when THIS
  // stage is not the staged two-part program dispatchStages already built for it: a non-empty
  // `stage.scratch` is dispatchStages' own proof (ADR-0141 "admission == build") that the GEMM's
  // m*n scratch already fit (dispatchStages' own local byte-size check), so admission trusts it
  // rather than re-deriving the same check a second time.
  if (!layout.empty() && stage.scratch.empty()) return layout;
  if (!LaneIndexBridge<Lane>::available)
    return "this lane has no LaneIndexBridge for the weight tile's per-round gather";
  // The gathered input/weight tiles (emitConvolutionGemmSchedule's readers below) build their
  // per-round K-tile with POSITIONS (start + an iota along the tile's trailing axis), the same
  // primitive convolutionColumnProgramOf's own im2col column reads use for a gathered column
  // index -- never a second copy of that mechanism.
  const RouteVerdict tokens = kernel_templates::requireTokens(tables.tensors, {TensorOp::POSITIONS});
  if (!tokens.empty()) return tokens;
  // Admission reads the SAME orientation emission resolves (convolutionGemmTilingOf, called on
  // the identical schedule+shape, only ever reached once convolutionGemmOrientationRejection has
  // already proved a RESHAPE-only presentation exists) so the two can never pick a different
  // left/right signature for the same row -- ADR-0141 "admission == build".
  const ConvolutionGemmTiling tiling = convolutionGemmTilingOf(schedule, shape);
  const MatmulProgram program = convolutionGemmProgram();
  // The caller (RowDispatchTemplates.h's convolutionGemmContractOrder) already resolved
  // `contractOrder` (expand/tile) through the SAME central rule matmul's dispatchExpandsContract/
  // dispatchContractOrder read, over this same tuple; this function only appends it, so admission
  // and emission can never resolve a different order for the same lane/schedule.
  ContractOrder order = contractOrder;
  order.signatures = {convolutionGemmContractSignature(schedule, tiling)};
  // Admission must see the SAME reader-presence fact emission acts on (ADR-0141 "admission ==
  // build"): non-null sentinels -- never dereferenced here, admitStreamedContract only checks the
  // pointers -- stand in for emitConvolutionGemmSchedule's real StreamedLeftTileReader<Lane>s,
  // which this function has no index/value emitter to build.
  const StreamedLeftTileReader<Lane> sentinelReader;
  return admitStreamedContract(lane, tables, program, /*numParams=*/0, {schedule.rounds}, /*axis=*/0, order,
                               /*order=*/nullptr, &sentinelReader, {&sentinelReader});
}

// The groups==1 GEMM emission. Never calls admitConvolutionGemm itself and never falls back to
// ConvolutionSchedule.h's MAC loop: the caller (RowDispatchTemplates.h's emitScheduledConvolution)
// has already evaluated admitConvolutionGemm and picked this function BECAUSE it returned empty;
// reaching here unadmitted throws, the same contract emitStreamedContract itself keeps with
// admitStreamedContract.
//
// PRECONDITION the caller owns, not this function: ConvolutionSchedule::kWeightStream must
// already be bound to a ROUND-RELATIVE (chunk-compatible) callback -- converting the Index
// emitStreamedContract's own K-loop passes back into a Value, re-evaluating weightAddress with
// it, and reading through the lane's raw per-coordinate primitive, never through another
// TAKE/CHUNK on kWeightStream itself (that would re-enter the very callback being defined) --
// and ConvolutionSchedule::kWeightFlatStream must be bound to the SAME weight operand through
// the ordinary flat-address (TAKE) callback every other stream here uses, for the Sigma-w
// pre-stage below. RowDispatchTemplates.h's emitScheduledConvolution sets up both before calling
// this function, because only it has the raw DispatchIO<Lane>/coordinatesOf context (and the
// weight operand's own shape) either binding needs; this header only sees the ExprGraph-level
// index/value/result emitters.
// Stage 0 of the staged (case (c)) program -- and the WHOLE of the direct (case (a)/(b))
// program's own CONTRACT -- never the epilogue: ConvolutionGemmTemplates.h's own header doc
// above. Returns the CONTRACT's raw, un-epilogued dot product (`gemm`, declared [M,N] or
// [N,M] per `tiling.orientation`, NEVER reshaped into `shape` here -- the direct caller
// (emitConvolutionGemmSchedule below) does that itself, since it alone knows the reshape is
// safe) together with `positionM`/`positionN`: the SAME two shape-flat, digit-zeroed samples
// the input/weight tile gather already needed, returned so a staged caller
// (RowDispatchTemplates.h's emitScheduledConvolution) can address its scratch at their sum --
// the real position's own flat offset -- without a second, compact M,N-only coordinate scheme.
template <typename Value>
struct ConvolutionGemmContractResult {
  Value gemm;
  Value positionM;
  Value positionN;
  // The M/N samples the program holds: `gemm` is declared [n, m] (CHANNEL_FIRST_TRANSPOSED) or
  // [m, n] (CHANNEL_LAST), positionM [m], positionN [n].
  LongType m = 1;
  LongType n = 1;
};

template <typename IndexEmitter, typename ValueEmitter, typename ResultEmitter>
ConvolutionGemmContractResult<typename IndexEmitter::Value> emitConvolutionGemmContract(
    IndexEmitter& index, ValueEmitter& value, ResultEmitter& result, const ConvolutionSchedule& schedule,
    const std::vector<LongType>& shape, const ContractOrder& contractOrder,
    const ProgramPresentation& presentation, const KernelStage& stage) {
  using Value = typename IndexEmitter::Value;
  using Lane = std::remove_reference_t<decltype(value.lane)>;
  Lane& lane = value.lane;
  const KernelLane<Lane>& tables = value.tables;
  const RouteVerdict illegal = admitConvolutionGemm(lane, tables, schedule, shape, contractOrder, stage);
  if (!illegal.empty()) {
    const std::string message = "an unadmitted convolution GEMM schedule reached its template: " + illegal.text();
    THROW_EXCEPTION(message.c_str());
  }
  // The K-tile's own trailing axis: `tile` K positions gathered in one round (contractOrder.tile,
  // resolved by the SAME central rule matmul's streamed CONTRACT uses --
  // RowDispatchTemplates.h's convolutionGemmContractOrder). tile == 1 keeps this identical to a
  // plain per-round scalar gather (a trailing axis of extent 1).
  const LongType tile = contractOrder.tile;
  // The rank-2 [M,K]x[K,N] presentation (this file's own header doc): M folds every output axis
  // but the channel one; N is the channel axis alone. admitConvolutionGemm above already proved
  // (via the SAME convolutionGemmOrientationRejection call, on the identical schedule+shape) that
  // one of the two orientations below reshapes without a cross-axis permute; `tiling.orientation`
  // says which -- the ONE place that decision is made, read identically by admission and emission.
  const ConvolutionGemmTiling tiling = convolutionGemmTilingOf(schedule, shape);
  const bool channelLast = tiling.orientation == ConvolutionGemmOrientation::CHANNEL_LAST;
  // The M and N samples the program holds (presentedSamples, ADR 0162): a WHOLE program holds
  // all m / n of them; a TILE program its tile's coordinates along the tiled axis each spans
  // (convolutionGemmTiledSpace's order); a program presenting positions holds its own position's
  // one sample.
  const int tileAxisM = channelLast ? 0 : 1;
  const PresentedSamples samplesM = presentedSamples(presentation, shape, tiling.shapeM, tileAxisM);
  const PresentedSamples samplesN = presentedSamples(presentation, shape, tiling.shapeN, 1 - tileAxisM);
  const LongType m = samplesM.count;
  const LongType n = samplesN.count;
  const std::vector<LongType> inputTileShape{m, tile};
  const std::vector<LongType> weightTileShape{n, tile};
  // `position`'s own M- and N-only samples, through the SAME dense scales `position` itself was
  // built from (RowDispatchTemplates.h's emitScheduledConvolution): the M digit keeps every axis
  // but the channel one, the N digit only the channel axis -- never re-deriving the decode
  // inputAddress/weightAddress perform on it, and never reading `position` itself (which stays
  // bound to its own full `shape`, used unchanged by the Sigma-w pre-stage above).
  //
  // OFFSET's `shape` is the space its coordinates range over (KernelTemplates.h's OFFSET/READ
  // docs, kernelExprPosition), presentedSamples' decodeSpace: a WHOLE program enumerates
  // shapeM/shapeN's own elements; a program presenting positions decodes ITS position -- an
  // element of the full output `shape` -- over `shape`, with the dropped digits broadcast through
  // a zero scale (READ's own broadcast rule). Decoding a full-space position over the collapsed
  // shapeM instead read the channel digit as the innermost M axis (compiled[p] == native[4p] on a
  // 3x3x3x3 NDHWC output).
  const std::vector<LongType> positionScales = kernelspec::denseOffsetScales(shape);
  const auto digitScales = [&positionScales](const std::vector<LongType>& sample) {
    std::vector<LongType> scales = positionScales;
    for (size_t d = 0; d < scales.size() && d < sample.size(); ++d)
      if (sample[d] == 1) scales[d] = 0;
    return scales;
  };
  // A TILE program's samples are its tile's coordinates times the tiled axis' flat stride
  // (LaneTileOffsets): the same dense offset with the other digit zeroed that OFFSET decodes
  // for a single position.
  const auto sampleOf = [&](const PresentedSamples& samples, const std::vector<LongType>& sample,
                            LongType count) -> Value {
    if (samples.tileAxis >= 0) {
      if constexpr (LaneTileOffsets<Lane>::value) {
        return LaneIndexBridge<Lane>::value(lane, lane.tileOffsets(static_cast<size_t>(samples.tileAxis)));
      } else {
        THROW_EXCEPTION("a TILE presentation reached a lane without LaneTileOffsets");
      }
    }
    return index.reshape(index.emitter().offset(samples.decodeSpace, digitScales(sample), 0), {count});
  };
  Value positionM = sampleOf(samplesM, tiling.shapeM, m);
  Value positionN = sampleOf(samplesN, tiling.shapeN, n);
  // Case (c)'s staged CONTRACT part presents its [N, M] tiled space, whose tile coordinates are
  // not the output's own digit offsets (convolutionGemmStagedAddressingOf); map them before any
  // gather decodes them. Case (a)/(b)'s tiled space already is the dense output order.
  if (samplesM.tileAxis >= 0 && !stage.scratch.empty()) {
    const ConvolutionGemmStagedAddressing staged = convolutionGemmStagedAddressingOf(schedule, shape);
    positionM = index.map(staged.tileM, {positionM}, {m});
    positionN = index.map(staged.tileN, {positionN}, {n});
  }
  // The tail round's K positions past `valid` (tile's own last-round remainder, independent of
  // the taps' spatial padding) would read K >= schedule.rounds -- out of the gather's own domain,
  // not merely zero-contribution. `below`/`select` clamp those lanes' k to 0 (always in range)
  // before the address graphs ever see them; the caller (emitStreamedContract's keepValid) still
  // zeroes the corresponding OUTPUT lanes afterward exactly as it does for a dense CHUNK's tail
  // round, so the clamp only has to keep the gather itself safe, never the final value.
  const auto clampToValid = [&index](const Value& k, const std::vector<LongType>& tileShape, LongType valid) {
    return valid < tileShape.back() ? index.select(index.below(tileShape, valid), k, index.fill(tileShape, 0.0)) : k;
  };
  // `positionM`/`positionN` are presented in {m}/{n} (no K axis); broadcasting a trailing K axis
  // onto either needs that axis made explicit (size 1) first -- the same reshape-then-broadcast
  // the ORIGINAL (pre-split) broadcastPosition used over the whole-rank `position`, now over the
  // row's own M or N digit alone.
  const auto broadcastRow = [&index](const Value& row, LongType extent, const std::vector<LongType>& tileShape) {
    return index.broadcast(index.reshape(row, {extent, 1}), tileShape);
  };
  // The input (left) tile: the im2col gather, exactly ConvolutionSchedule.h's own MAC-loop body
  // computes for it (inputAddress, the padding-zero select BEFORE the zero-point shift so a
  // padded tap of a u8 input becomes -128 like every other element) -- never a second copy of
  // that math, just read through the hook instead of the loop body directly, over the row's own
  // M digit instead of its full dense output shape (inputAddress never depends on the channel
  // digit `position` also carries -- this file's own header doc / RowDispatchTemplates.h's
  // former rank-864 comment). Unlike the weight rebind above, this owns its own widen
  // (StreamedLeftTileReader's contract). The K values this round covers vary along the tile's
  // own trailing axis (index.positions(start, tileShape), the same POSITIONS primitive
  // convolutionColumnProgramOf's im2col column index uses), never a single round broadcast to
  // every tile position -- that would re-read ONE K position `tile` times instead of `tile`
  // DIFFERENT ones.
  StreamedLeftTileReader<Lane> reader;
  reader.read = [&index, &value, &schedule, &positionM, clampToValid, broadcastRow, m](
                     Lane&, const kernel_templates::Affine<Value>& start, const std::vector<LongType>& tileShape,
                     LongType valid) -> Value {
    const Value k = clampToValid(index.positions(start, tileShape), tileShape, valid);
    const Value positionBroadcast = broadcastRow(positionM, m, tileShape);
    std::vector<uint8_t> boolean;
    const auto at = index.mapAll(schedule.inputAddress, {positionBroadcast, k}, tileShape, boolean);
    Value x = value.select(
        at[1], value.widen(index.take(ConvolutionSchedule::kInputStream, at[0], tileShape, schedule.inputType),
                           schedule.inputType),
        value.fill(tileShape, 0.0));
    if (schedule.zeroPointShift) x = value.map(schedule.shift, {x}, tileShape);
    return x;
  };
  // The weight (right) tile: the SAME per-output-channel weightAddress gather the Sigma-w
  // pre-stage above already reads through kWeightFlatStream (its own doc comment two paragraphs
  // up), now supplied as this round's weight tile instead of the dense CHUNK
  // emitStreamedContract's K-loop would otherwise read, over the row's own N digit alone
  // (weightAddress depends only on the channel digit `position` carries -- this file's own
  // header doc). The weight's own flat address still depends on `position`, exactly like the
  // input tile, so it is a gather too, never a contiguous stream a dense CHUNK could read
  // correctly.
  StreamedLeftTileReader<Lane> weightReader;
  weightReader.read = [&index, &value, &schedule, &positionN, clampToValid, broadcastRow, n](
                          Lane&, const kernel_templates::Affine<Value>& start, const std::vector<LongType>& tileShape,
                          LongType valid) -> Value {
    const Value k = clampToValid(index.positions(start, tileShape), tileShape, valid);
    const Value positionBroadcast = broadcastRow(positionN, n, tileShape);
    std::vector<uint8_t> boolean;
    const auto weightAt = index.mapAll(schedule.weightAddress, {positionBroadcast, k}, tileShape, boolean);
    return value.widen(index.take(ConvolutionSchedule::kWeightFlatStream, weightAt[0], tileShape, schedule.weightType),
                       schedule.weightType);
  };
  const MatmulProgram program = convolutionGemmProgram();
  // CHANNEL_LAST: left=input[M,tile], right=weight[N,tile] -> [M,N], reshaped into `shape`
  // (M's digits already adjacent/leading, N already trailing). CHANNEL_FIRST_TRANSPOSED: the
  // product is computed transposed instead -- left=weight[N,tile], right=input[M,tile] (the SAME
  // tokenContract right-operand transpose convention used below either way) -> [N,M], reshaped
  // into `shape` (every leading axis before N collapses to a no-op unsqueeze, M's digits already
  // adjacent/trailing). Exactly one of the two readers/shapes/types is "left" per row; which one
  // is `tiling.orientation`'s own choice (convolutionGemmTilingOf), read here identically to how
  // admitConvolutionGemm already read it.
  const std::vector<LongType>& leftTileShape = channelLast ? inputTileShape : weightTileShape;
  const std::vector<LongType>& rightTileShape = channelLast ? weightTileShape : inputTileShape;
  const std::vector<LongType> outputShape =
      channelLast ? std::vector<LongType>{m, n} : std::vector<LongType>{n, m};
  const std::vector<LongType> prodShape =
      channelLast ? std::vector<LongType>{m, n, tile} : std::vector<LongType>{n, m, tile};
  // Both tiles are read through their own readers; the stream types name what each tile holds
  // when it reaches the CONTRACT (the zero-point-shifted u8 input as the exact INT8 it presents).
  const DataType presentedInput = convolutionGemmInputType(schedule);
  const std::vector<DataType> streamTypes = channelLast
      ? std::vector<DataType>{presentedInput, schedule.weightType}
      : std::vector<DataType>{schedule.weightType, presentedInput};
  const StreamedLeftTileReader<Lane>* leftTileReaderPtr = channelLast ? &reader : &weightReader;
  const StreamedLeftTileReader<Lane>* rightTileReaderPtr = channelLast ? &weightReader : &reader;
  // The SAME order admission resolved (RowDispatchTemplates.h's convolutionGemmContractOrder,
  // passed in by the caller) with the SAME shared tuple, so emission can never diverge from what
  // admitConvolutionGemm above already proved legal for this lane.
  ContractOrder order = contractOrder;
  order.signatures = {convolutionGemmContractSignature(schedule, tiling)};
  // `rightK=-1` (emitStreamedContract's own fixed convention for its EMIT branch): the right
  // tile's K axis is ITS OWN last axis ([N, tile] or [M, tile], tokenContract's axes[1]==-1
  // transpose convention, TritonKernelExprLane.cpp ~1982-1983) -- a matrix-unit lane transposes it
  // internally before the dot, so this file always hands the right operand K-last rather than
  // re-deriving a K-second presentation of its own, under either orientation.
  // emitStreamedContract emits on the lane's CURRENT binding (its accumulator FILL seed, the
  // epilogue and the final NARROW); positionM/positionN above left the INT64 index region bound,
  // so bind the accumulation region first -- the seed's declared type must be the type the
  // K-loop's fold produces (ADR-0141 carry-type rule).
  value.emitter();
  // Inside the contraction a TILE program holds its [m, tile] / [n, tile] matrix tiles as the
  // literal tensors they are declared as (tileBodyPresentation); the [m, n] product it returns is
  // the program's presented tile again once the scope closes.
  const Value gemm = [&] {
    ProgramPresentationScope body(tileBodyPresentation(presentation));
    return emitStreamedContract(lane, tables, program, /*numParams=*/0, {schedule.rounds}, /*axis=*/0, streamTypes,
                                schedule.accumulator, leftTileShape, {rightTileShape}, prodShape, outputShape, order,
                                {}, nullptr, leftTileReaderPtr, {rightTileReaderPtr});
  }();
  return ConvolutionGemmContractResult<Value>{gemm, positionM, positionN, m, n};
}

// The epilogue every groups==1 GEMM row runs, byte-for-byte the same as
// ConvolutionSchedule.h's own emitConvolutionSchedule (Sigma-w correction, then bias): the
// direct (case (a)/(b)) caller below runs it right after its own reshape, over `gemmInShape`;
// the staged (case (c)) caller (RowDispatchTemplates.h's emitScheduledConvolution, part 1) runs
// it over the SAME-shaped value it just read back from scratch -- never a second copy of this
// math, exactly as this file's own header doc (ADR-0159 gap 3 follow-up) requires. `position`
// is the real output position either way (rebuilt identically by both callers over `shape`'s
// own dense C-order); `gemmInShape` is the pre-epilogue dot product at that SAME position.
template <typename IndexEmitter, typename ValueEmitter, typename ResultEmitter>
typename IndexEmitter::Value emitConvolutionGemmEpilogue(IndexEmitter& index, ValueEmitter& value,
                                                         ResultEmitter& result, const ConvolutionSchedule& schedule,
                                                         const typename IndexEmitter::Value& position,
                                                         const std::vector<LongType>& shape,
                                                         const typename IndexEmitter::Value& gemmInShape) {
  using Value = typename IndexEmitter::Value;
  // The Sigma-w pre-stage (quantized only): a plain running sum of the weight tile over K,
  // computed with the SAME admitted graphs/primitives the MAC loop uses for it (schedule.add,
  // index.take/index.mapAll) -- this stays here, never duplicated into KernelTemplates.h,
  // exactly as StreamedLeftTileReader's own doc comment (KernelTemplates.h) requires. Reads
  // through kWeightFlatStream (the caller's flat-address alias of the SAME weight operand).
  Value sumW;
  if (schedule.zeroPointShift) {
    const std::vector<Value> initialW{value.fill(shape, 0.0)};
    const auto carriedW =
        index.loop(schedule.rounds, initialW, [&](const std::vector<Value>& acc, const Value& round) {
          std::vector<uint8_t> boolean;
          const Value k = index.broadcast(round, shape);
          const auto weightAt = index.mapAll(schedule.weightAddress, {position, k}, shape, boolean);
          const Value w = value.widen(
              index.take(ConvolutionSchedule::kWeightFlatStream, weightAt[0], shape, schedule.weightType),
              schedule.weightType);
          return std::vector<Value>{value.map(schedule.add, {acc[0], w}, shape)};
        });
    sumW = carriedW[0];
  }
  // Epilogue tail: byte-for-byte the same as ConvolutionSchedule.h's own emitConvolutionSchedule
  // (correction, then bias), reusing `gemmInShape` where the MAC loop uses its own carried[0].
  Value sum = gemmInShape;
  if (schedule.zeroPointShift) sum = value.map(schedule.correction, {gemmInShape, sumW}, shape);
  // The GEMM result rounds to the stage (ConvolutionSchedule::computeType, native's compute target), the bias adds
  // there, and the stage rounds into the output once.
  const DataType stage = schedule.stageType();
  Value out = schedule.quantized ? result.widen(sum, schedule.accumulator)
                                 : result.widen(value.narrow(sum, stage), stage);
  if (schedule.hasBias) {
    std::vector<uint8_t> boolean;
    const auto biasAt = index.mapAll(schedule.biasAddress, {position}, shape, boolean);
    const Value bias = result.widen(
        index.take(ConvolutionSchedule::kBiasStream, biasAt[0], shape, schedule.biasType), schedule.biasType);
    out = result.map(schedule.add, {out, bias}, shape);
  }
  if (!schedule.quantized && stage != schedule.outputType) out = result.widen(result.narrow(out, stage), stage);
  return result.narrow(out, schedule.outputType);
}

// The direct (case (a)/(b)) one-part groups==1 GEMM schedule, unchanged: the CONTRACT
// (emitConvolutionGemmContract), reshaped into `shape` (always safe here -- this file's own
// header doc), then the epilogue (emitConvolutionGemmEpilogue). The staged (case (c)) program
// never calls this function; RowDispatchTemplates.h's emitScheduledConvolution calls
// emitConvolutionGemmContract and emitConvolutionGemmEpilogue directly instead, with a plan-
// owned scratch standing in for the reshape this function runs in between.
//
// PRECONDITION the caller owns, not this function: ConvolutionSchedule::kWeightStream must
// already be bound to a ROUND-RELATIVE (chunk-compatible) callback -- converting the Index
// emitStreamedContract's own K-loop passes back into a Value, re-evaluating weightAddress with
// it, and reading through the lane's raw per-coordinate primitive, never through another
// TAKE/CHUNK on kWeightStream itself (that would re-enter the very callback being defined) --
// and ConvolutionSchedule::kWeightFlatStream must be bound to the SAME weight operand through
// the ordinary flat-address (TAKE) callback every other stream here uses, for the Sigma-w
// pre-stage inside emitConvolutionGemmEpilogue. RowDispatchTemplates.h's emitScheduledConvolution
// sets up both before calling this function, because only it has the raw
// DispatchIO<Lane>/coordinatesOf context (and the weight operand's own shape) either binding
// needs; this header only sees the ExprGraph-level index/value/result emitters.
template <typename IndexEmitter, typename ValueEmitter, typename ResultEmitter>
typename IndexEmitter::Value emitConvolutionGemmSchedule(IndexEmitter& index, ValueEmitter& value,
                                                         ResultEmitter& result, const ConvolutionSchedule& schedule,
                                                         const typename IndexEmitter::Value& position,
                                                         const std::vector<LongType>& shape,
                                                         const ContractOrder& contractOrder,
                                                         const ProgramPresentation& presentation,
                                                         const KernelStage& stage) {
  using Value = typename IndexEmitter::Value;
  const auto contract =
      emitConvolutionGemmContract(index, value, result, schedule, shape, contractOrder, presentation, stage);
  // Map the 2-D CONTRACT result back to `shape`'s own axis order (this file's own header doc):
  // a genuine reshape, never a permute, because admitConvolutionGemm already proved (via
  // convolutionGemmOrientationRejection) that THIS orientation's axis-run is all-1 -- under
  // CHANNEL_LAST, M's digits (every OTHER axis, in their existing relative order) are already
  // adjacent and leading in `shape`, N already trailing; under CHANNEL_FIRST_TRANSPOSED, N is
  // already leading (every axis before it collapses to a no-op unsqueeze) and M's digits
  // already adjacent and trailing -- either way RESHAPE reorders no data. A row where neither
  // holds never reaches this function at all (admitConvolutionGemm declines it unless `stage`
  // is the staged program's own part, which never calls this function), so there is no second
  // route here to pick between.
  const Value gemmInShape = value.reshape(contract.gemm, shape);
  return emitConvolutionGemmEpilogue(index, value, result, schedule, position, shape, gemmInShape);
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_CONVOLUTIONGEMMTEMPLATES_H
