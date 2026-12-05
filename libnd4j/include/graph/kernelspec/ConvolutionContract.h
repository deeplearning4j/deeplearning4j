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

#ifndef LIBND4J_KERNELSPEC_CONVOLUTIONCONTRACT_H
#define LIBND4J_KERNELSPEC_CONVOLUTIONCONTRACT_H

#include <graph/kernelspec/ContractTemplates.h>
#include <graph/kernelspec/KernelSpec.h>
#include <system/common.h>

#include <string>
#include <vector>

// The shared decode of a CONVOLUTION-category row (coverage-reconcile item
// R09c), kept in one place so Vulkan, a future Triton convolution emitter and
// any other compiled lane agree with native -- and with each other -- on what
// a conv/pool/backprop op actually computes, instead of each lane re-deriving
// padding/dilation/format from the op's own iArgs (or worse, from its name).
//
// conv1d/conv2d/conv3dnew compose im2col's gather with one GEMM contraction
// (helpers/{cpu,cuda}/convolutions_conv2d.*: im2col -> MmulHelper -> addBias);
// depthwise_conv2d runs the identical im2col+GEMM per channel group (iC
// groups, mC filters per group, so depthMultiplier = mC); sconv2d chains that
// depthwise stage into a second 1x1 pointwise GEMM whenever its weightsPoint
// operand is wired (generic/nn/convo/sconv2d.cpp) -- this contract decodes
// only the depthwise stage's shape; the pointwise stage is an ordinary MATMUL
// a lane decodes through MatmulContract.h, not through this struct. deconv2d
// (transposed convolution) runs the GEMM first and col2im-scatters the result
// into the larger output (generic/nn/convo/deconv2d.cpp,
// helpers/{cpu,cuda}/col2im.*). maxpool2d/avgpool2d (and their 3D
// counterparts maxpool3dnew/avgpool3dnew, "pooling3d") are a sliding-window
// REDUCE with no GEMM at all (helpers/{cpu,cuda}/convolutions_pooling2d*).
// Every _bp row's expansion names the reverse of its forward kind (a GEMM
// pair plus col2im-scatter for conv/depthwise/sconv's input and weight
// grads; a GEMM pair for deconv; a window scatter-add back to the forward
// pass's winning or uniformly-weighted positions for the pooling pair).
namespace sd {
namespace kernelspec {

// Spatial rank of a CONVOLUTION-category row, derived from the input
// operand's own rank (inputRank - 2: batch + channel are the only
// non-spatial axes in every conv/pool layout, NCHW or NHWC alike) rather
// than from the op's name string -- the same "never key off the name"
// discipline every other kernelspec contract follows. conv1d/causal_conv1d
// are RANK_1D; conv2d/deconv2d/depthwise_conv2d/sconv2d/maxpool2d/avgpool2d
// are RANK_2D; conv3dnew/maxpool3dnew/avgpool3dnew are RANK_3D.
enum class ConvSpatialRank : uint8_t { RANK_1D = 1, RANK_2D = 2, RANK_3D = 3 };

// The one padding rule an op's own isSameMode iArg selects
// (ConvolutionUtils::calcPadding2D/calcPadding3D, helpers/convolutions.h):
// VALID (0) passes the caller-supplied padBefore/padAfter through unchanged
// (explicit padding); SAME (1) centers padding so the output keeps the
// input's spatial size at stride 1 (TF semantics); CAUSAL (2) is left-only
// padding, (kernel-1)*dilation, used by conv1d/causal_conv1d's generic
// CPU/CUDA path. The pooling and deconvolution rows read their flag as a
// plain bool (any nonzero value is SAME; they have no CAUSAL mode), exactly
// as their native ops do. Every lane decodes this from the row's own iArgs
// through describeConvolutionContract -- never a per-lane literal 0/1/2.
enum class ConvPadMode : uint8_t { VALID = 0, SAME = 1, CAUSAL = 2 };

constexpr int kConvMaxSpatialDims = 3;

// Which slot operand each convolution role reads (describeConvolutionBindings
// below); -1 for an absent role.
//
// outputShape: the operand whose VALUES are the data gradient's shape, for a
// gradient row that takes no data tensor -- conv2d_input_bp and deconv2d_tf
// (gradIShape, weights, gradO) -> gradI, which native runs as conv2dBP's data
// gradient over a scratch input of that shape. When set, `data` is -1, the
// row has no bias/weight-gradient roles, and the contract's data geometry is
// output dataGradientOutput's own shape (equal to the vector's values by the
// op's shape function); its data element type is the upstream gradient's,
// the type native gives that scratch input.
struct ConvolutionBindings {
  std::string reason;
  int data = 0, weights = 1, bias = -1, history = -1, length = -1;
  // Temporal (causal) rows: the output holding the retained input history (the carried state written back), and,
  // for a row that also snapshots the history after each consumed prefix (KernelSpec::convolutionPrefix), the
  // [W,B,D,K-1] snapshot output. -1 when the row writes none.
  int historyOutput = -1;
  int prefixOutput = -1;
  int pointwise = -1, gradient = -1;
  int dataGradientOutput = -1, weightGradientOutput = -1, pointwiseGradientOutput = -1, biasGradientOutput = -1;
  int outputShape = -1;
  bool supported() const { return reason.empty(); }
};

// The decoded, op-identity-independent shape of a CONVOLUTION-category row.
// A non-empty reason means the row this op resolved has no CONVOLUTION
// category/expansion, or the shape this call describes is outside what the
// shared decode supports; the caller declines admission with that reason
// rather than guessing a lowering (ADR-0141, admission == build).
struct ConvolutionContract {
  std::string reason;
  const KernelSpec* row = nullptr;
  ConvolutionExpansion expansion = ConvolutionExpansion::NONE;
  int dataInput = 0;
  bool temporalHistory = false;
  DataType stateType = DataType::UNKNOWN;
  // Temporal rows only. Native auto-casts every integer or bool operand to its own floating compute type
  // (DataTypeUtils::pickFloatingType per operand: the data and the bias to one type, the weights and the carried
  // state each to their own) before its kernel runs (generic/nn/causal_conv1d.cpp), so the fold, the retained
  // history and the output are held in these compute types while inputType / weightType / stateType keep the
  // STORAGE the operand streams read. The lowering widens each gathered element through that same conversion;
  // an integer operand is legalized there, never declined. Equal to the storage type for a floating operand.
  DataType inputCompute = DataType::UNKNOWN;
  DataType weightCompute = DataType::UNKNOWN;
  DataType stateCompute = DataType::UNKNOWN;
  // Temporal rows only: the row also writes the per-prefix history snapshots (bindings.prefixOutput).
  bool prefixCapture = false;
  int activation = 0;
  ExprGraph epilogue;
  std::vector<double> scalars;
  ConvSpatialRank rank = ConvSpatialRank::RANK_2D;
  ConvPadMode padMode = ConvPadMode::VALID;
  // true: NCHW / NCW / NCDHW (channel-first); false: NHWC / NWC / NDHWC
  // (channel-last). Every rank-2/3 op in this category defaults to true
  // (NCHW/NCDHW) when its own optional isNCHW/isNCDHW iArg is absent --
  // conv2d.cpp, deconv2d.cpp, depthwiseConv2d.cpp, sconv2d.cpp, conv3d.cpp,
  // maxpool2d.cpp/avgpool2d.cpp and their 3D pooling counterparts each apply
  // this default independently. conv1d.cpp is the one exception: its
  // absent-iArg default resolves to FALSE (NWC, channel-last) -- its own
  // raw default is 1, not 0, feeding the identical `== 0` transform every
  // other op uses. The decode reproduces both defaults once here, gated on
  // spatial rank (conv1d is the only expansion-bearing rank-1 row).
  bool isNCHW = true;
  // Weight layout ordinal exactly as the native op's own wFormat iArg reads
  // it (ConvolutionUtils::inChannels/outChannels and each op's own
  // generic/*.cpp operand comment): 0 = kernel dims first, then iC, then
  // oC (or mC for depthwise/sconv2d, or oC-before-iC for deconv2d's
  // transposed role); 1 = oC(or iC for deconv2d), iC(or oC), then kernel
  // dims; 2 = oC(or iC), kernel dims, then iC(or oC). Meaningless (left at
  // 0) for the pooling expansions, which have no weights operand.
  int wFormat = 0;
  // Per-spatial-dim kernel/stride/dilation/pad, in the op's own grouped iArg
  // order (index 0 = D for RANK_3D, otherwise H, or W alone for RANK_1D;
  // index 1 = H for RANK_3D, W for RANK_2D; index 2 = W for RANK_3D only).
  // kernel[] is already resolved from the weights operand's shape
  // (ConvolutionUtils::inChannels/outChannels-style axis decode) when the
  // op's own kernel iArg was <= 0, exactly as conv2d.cpp/conv1d.cpp/
  // conv3d.cpp each already do inline.
  LongType kernel[kConvMaxSpatialDims] = {0, 0, 0};
  LongType stride[kConvMaxSpatialDims] = {1, 1, 1};
  LongType dilation[kConvMaxSpatialDims] = {1, 1, 1};
  // Resolved padding (both sides): VALID copies the op's own explicit
  // pad iArg into both padBefore/padAfter (native applies one padding value
  // symmetrically for VALID -- there is no separate "after" iArg); SAME/
  // CAUSAL are computed by calcPadding2D/calcPadding3D/the CAUSAL branch
  // exactly as native does, and may differ between padBefore and padAfter
  // only for SAME's centered-but-integer-divided asymmetry, which native
  // documents as intentionally left to the convolution implementation
  // (helpers/convolutions.h's calcPadding2D comment) -- this decode exposes
  // only the one padBefore value native itself computes and mirrors it into
  // padAfter; a lane that must reproduce native's own asymmetric placement
  // exactly reads padBefore and derives padAfter from the output size the
  // same way native's im2col/pooling loops do, rather than trusting this
  // field's padAfter for that one asymmetric case.
  LongType padBefore[kConvMaxSpatialDims] = {0, 0, 0};
  LongType padAfter[kConvMaxSpatialDims] = {0, 0, 0};
  // True when the op has a bias operand: conv1d/conv2d/conv3dnew/
  // depthwise_conv2d/deconv2d take an optional extra input
  // (block.width() > 2 in every forward op's own generic/*.cpp); sconv2d's
  // bias is its own 3rd-or-4th operand depending on whether weightsPoint is
  // also wired. The caller resolves actual operand count/wiring and passes
  // the result in; this decode never infers it from the row alone.
  bool hasBias = false;
  // DEPTHWISE_IM2COL_GEMM(_BP)/SEPARABLE_IM2COL_GEMM(_BP) only: output
  // channels per input-channel group, the weights' own mC axis (the slot
  // ConvolutionUtils::outChannels reads with this contract's wFormat; the
  // op's output carries iC*mC channels) -- 1 for every other expansion,
  // including the plain CONV_IM2COL_GEMM family and DECONV_GEMM_COL2IM
  // (deconv2d has no group multiplier; its weights' two channel slots are iC
  // and oC in a transposed role). A depthwise row with mC == 1 is still
  // depthwise: lanes branch on isDepthwiseLike(expansion), never on
  // depthMultiplier == 1.
  int depthMultiplier = 1;
  // AVG_POOL/AVG_POOL_BP only: the op's own extraParam0 iArg
  // (generic/nn/pooling/avgpool2d.cpp / avgpool3d.cpp) -- false (0) excludes
  // padding from the divisor (actual valid-element count per window), true
  // (1) includes it (nominal kernel[0]*kernel[1][*kernel[2]]). Meaningless
  // for every other expansion.
  bool avgPoolIncludePad = false;
  bool avgPoolDivides = true;  // extraParam0 other than 0/1 requests a window SUM
  int pnorm = 0;  // PNORM_POOL[_BP]: integer extraParam0, not a floating exponent
  DataType inputType = DataType::UNKNOWN;
  // UNKNOWN for the pooling expansions, which have no weights operand.
  DataType weightType = DataType::UNKNOWN;
  DataType outputType = DataType::UNKNOWN;
  // The type GEMM/window accumulation runs in: the input/weight promoted
  // type for conv/deconv/depthwise/sconv (MmulHelper's own promotion
  // policy -- this decode does not re-derive it, a lane consults the same
  // promotion the GEMM it dispatches to already applies); the window
  // element's own type for max/avg pool (no separate accumulator --
  // avgpool2d/3d divide in the output's own floating type). Left UNKNOWN
  // when the caller does not need accumulator-type routing.
  DataType accumulatorType = DataType::UNKNOWN;
  // The slot operand each role reads (describeConvolutionBindings), filled
  // by the central dispatcher (RowDispatch::convolution) so no lane re-derives
  // operand roles from the row.
  ConvolutionBindings bindings;
  bool supported() const { return reason.empty(); }
};

// MAX_POOL/MAX_POOL_BP's fixed native tie/NaN rule
// (generic/nn/pooling/maxpool2d.cpp, helpers/cpu/cuda/
// convolutions_pooling2dBP.*): native scans a window in ascending (kh, kw[,
// kd]) order and keeps the first strictly greater value (operator >, never
// >=), so an exact tie keeps the FIRST occurrence in scan order, not the
// last or an arbitrary one. A comparison against NaN is always false, so
// NaN can never win a comparison; when the entire window is NaN the running
// max stays at its pre-initialized start corner (hstart, wstart[, dstart]),
// so maxpool2d_bp/maxpool3dnew_bp route the whole window's gradient to that
// corner. Every lane's argmax/scatter routing must reproduce this exact
// rule -- not "any" max and not a >= comparison -- by re-deriving the
// identical window bounds from this contract's kernel[]/stride[]/
// dilation[]/padBefore[] and performing the same ascending scan, never a
// lane-local tie-break policy.
constexpr bool kConvMaxPoolTieKeepsFirstOccurrence = true;
constexpr bool kConvMaxPoolNeverSelectsNaN = true;

// Depthwise and separable expansions: each output channel ic*mC+m reads only
// input channel ic through weights[.., ic, m], whatever mC is.
bool isDepthwiseLike(ConvolutionExpansion e);

// ConvolutionContract::isNCHW from the op's own iArgs and spatial rank alone,
// the decode describeConvolutionContract applies, for callers that hold no
// operand shapes (plan-time fusion admission).
bool convolutionChannelsFirst(const KernelSpec* row, const LongType* iArgs, int numIArgs, int spatialRank);

// The contract of the CONVOLUTION-category row resolved to `row`, decoded
// from its own iArgs and operand shapes exactly as its native CPU/CUDA
// implementation reads them. `iArgs`/`numIArgs` are the op's own iArgs in
// their native order; `weightsShape` is null for the pooling expansions (no
// weights operand); `inputShape`/`outputShape` are the operands' shape
// vectors, whose size() is the operand's rank (size() of inputShape
// determines `rank`). `hasBiasOperand` is resolved by the caller from the
// actual call site's wiring/operand count -- this function never infers it
// from the row alone. Returns a contract with a non-empty reason and no row
// when `row` is null, not CONVOLUTION, or has ConvolutionExpansion::NONE:
// the caller declines admission with that reason.
ConvolutionContract describeConvolutionContract(const KernelSpec* row, const LongType* iArgs, int numIArgs,
                                                 const std::vector<LongType>& inputShape,
                                                 const std::vector<LongType>& outputShape,
                                                 const std::vector<LongType>* weightsShape, DataType inputType,
                                                 DataType weightType, DataType outputType, bool hasBiasOperand,
                                                 DataType stateType = DataType::UNKNOWN);

// The operand roles of `row` at this call's wired operand ranks, one rank per
// input in wiring order; -1 for an absent input (a rank-0 operand is 0, never
// absent). The roles depend on the operands' ranks alone. A caller describing
// the contract passes, as describeConvolutionContract's inputShape/inputType,
// the data operand's shape/type -- or, when ConvolutionBindings::outputShape
// >= 0, output dataGradientOutput's shape and the upstream gradient's type
// (see ConvolutionBindings::outputShape).
ConvolutionBindings describeConvolutionBindings(const KernelSpec* row, const std::vector<int>& inputRanks);

// MAX_POOL_BP's required two-pass argmax-scratch shape -- shared so neither
// lane invents its own prepass/gather split or scratch element type (ADR-0146
// style: the scratch is a plan-owned buffer sized and typed once, here, not a
// lane-private allocation). Pass 1 scans gradOutput's own dense element grid
// once (the same grid emitMaxPoolForward's own output uses) and, for every
// gradOutput element, writes the FLAT index (row-major over
// ConvolutionContract::kernel[], ascending (kh,kw[,kd]) exactly as
// kConvMaxPoolTieKeepsFirstOccurrence/kConvMaxPoolNeverSelectsNaN scans) of
// the window's winning tap into this scratch buffer. Pass 2 scans gradInput's
// own dense grid; for each element it loops over the O(kernel^rank)
// candidate output windows that could cover it and, for each candidate,
// equality-tests this element's own tap index (re-derived the same way)
// against the scratch value -- an O(1) lookup replacing the O(kernel^rank)
// rescan of raw input values a self-relative comparison would otherwise need.
// Both Triton (TritonConvolutionProgram.cpp's emitMaxPoolBackwardArgmaxPrepass
// / emitMaxPoolBackward) and Vulkan (VulkanOpLowerings' maxpool-bp lowering)
// derive the scratch element count and dtype from this one function -- never
// re-decide it per lane.
struct ConvMaxPoolBackwardScratch {
  // Generic plan-owned scratch request (kernelspec::ContractScratchRequest,
  // ContractTemplates.h) instead of a hand-rolled element-count + dtype
  // pair: this op always needs exactly one scratch buffer (the winning-tap
  // argmax array), one slot per gradOutput element (dense, row-major, NOT
  // the operand's own possibly-strided addressing -- the scratch buffer is
  // a fresh contiguous allocation, addressed by the same dense pid/offset
  // convention emitMaxPoolForward's own output store already uses), so
  // slotCount is always 1 when needed(). DenseRecurrenceContract/
  // ScatterUpdateContract split ContractScratchRequest population across
  // two phases (slotCount/dtype at describe time, elementsPerSlot deferred
  // to the lane once shapes resolve) only because THEY run before concrete
  // shapes exist; describeMaxPoolBackwardScratch below already receives the
  // resolved gradOutput shape, so there is no unresolved-shape phase to
  // defer past -- it sets slotCount, elementsPerSlot and dtype together in
  // one shot. dtype is always INT32: kernel volumes
  // (kernel[0]*kernel[1][*kernel[2]]) are always small, so a flat tap index
  // always fits a plain int32 regardless of the op's own float dtype. Both
  // lanes must allocate/interpret the scratch buffer as int32 -- never widen
  // it or key it off the op's own dtype.
  ContractScratchRequest scratchRequest;
  bool needed() const { return scratchRequest.needed(); }
  // Byte count for the scratch buffer; defined out-of-line in
  // ConvolutionContract.cpp (DataTypeUtils::sizeOfElement needs
  // array/DataTypeUtils.h, which this header does not otherwise need).
  size_t scratchBytes() const;
  // Back-compat accessor for the one existing reader
  // (TritonIRBuilder_module.cpp's MAX_POOL_BP two-pass wiring): element
  // count is scratchRequest.elementsPerSlot since slotCount is always 1.
  LongType scratchElements() const { return static_cast<LongType>(scratchRequest.elementsPerSlot); }
};

// Derives the MAX_POOL_BP argmax-scratch shape from an already-decoded
// contract plus the resolved gradOutput shape vector. Returns a descriptor with
// an empty scratchRequest (ConvMaxPoolBackwardScratch::needed() false) when
// `contract` is not admitted (unsupported) or its expansion is not
// MAX_POOL_BP -- callers check `needed()` before relying on this descriptor,
// exactly like every other contract's own `supported()` gate.
ConvMaxPoolBackwardScratch describeMaxPoolBackwardScratch(const ConvolutionContract& contract,
                                                            const std::vector<LongType>& gradOutputShape);

// The window (im2col / col2im) program a convolution contract decodes to: contract vocabulary, held
// by RowDispatch (dispatchColumnProgram) and emitted by ConvolutionTemplates.h's
// emitConvolutionColumnProgram, so it lives with the contract. Defined in ConvolutionContract.cpp.
// The complete window program, not just a shared tap formula. Image and
// columns are canonical logical views [N,C,I...] and [N,C,K...,O...]; a
// lane's TAKE maps the logical position through the bound view's strides.
// Forward is a storage-preserving gather. Reverse folds the columns in
// ascending window order in AggregateType<T>, and rounds only at the store.
// Both standalone im2col/col2im and a convolution's window stages use this
// program; the lane contributes only ExprOps, TAKE and LOOP statements.
struct ConvolutionColumnProgram {
  bool reverse = false;
  bool emptySource = false;
  LongType positions = 0;
  LongType rounds = 0;
  DataType storage = DataType::UNKNOWN;
  DataType accumulator = DataType::UNKNOWN;
  double padding = 0.0;
  ExprGraph address;  // position, round -> safe source position, in-range
  ExprGraph add;
  std::string rejection;
  bool ok() const { return rejection.empty(); }
};

ConvolutionColumnProgram convolutionColumnProgramOf(const ConvolutionContract& contract,
    const std::vector<LongType>& image, const std::vector<LongType>& columns,
    DataType storage, bool reverse, double padding = 0.0);


}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_CONVOLUTIONCONTRACT_H
