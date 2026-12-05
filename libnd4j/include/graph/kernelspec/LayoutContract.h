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

#ifndef LIBND4J_KERNELSPEC_LAYOUTCONTRACT_H
#define LIBND4J_KERNELSPEC_LAYOUTCONTRACT_H

#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/SlotDescriptor.h>
#include <system/common.h>

#include <string>
#include <vector>

// Shared LAYOUT argument/coordinate contract (ADR-0141 M5). Resolve the KernelSpec
// row once; its expansion and canonical calling convention determine the contract.
// Slot diagnostic names and backend op-name registries are not semantic authority.
// CPU admission and emission both consume this contract; other lanes can consume
// the same normalized fields without reimplementing argument decoders.
//
// Strided slicing reuses the native _preprocess_strided_slice core, including
// masks, negative strides and rank changes. Shape controls may be specialized only
// when the op descriptor declares their values part of shape dependence. Ordinary
// data controls (reverse axes, roll shifts/axes, band bounds, pad fill value) remain
// runtime operands; equal output shapes never justify baking their values.
//
// A nonempty reason is an explicit unsupported invocation, not a successful emission.

namespace sd {
namespace kernelspec {

// One padded axis of a PAD row: before/after element counts on that axis,
// already resolved from paddings' tensor values (pad.cpp/mirrorPad.cpp both
// carry OP_TRAIT_VALUE_DEPENDENT_SHAPE + setShapeValueInputs, so
// NativeDynamicShapePlan::computeShapeKey mixes paddings' own INT32/INT64
// values into the plan's cache key -- baking them at decode time is safe the
// same way SLICE's begin/size already are, not a new precedent).
struct LayoutPadAxis {
  LongType before = 0;
  LongType after = 0;
};

// Storage semantics are independent of the row's coordinate family. In particular,
// DataBuffer::memcpy is NOT a logical tensor copy, and reshapeas mutates input 0's
// descriptor before assigning its result. Lanes must implement the selected action.
enum class LayoutStorageAction { LOGICAL, BUFFER_BYTES, MUTATE_INPUT_DESCRIPTOR };
// Static authority for shape-only admission. An invocation still needs the
// full decoder below; this never promises a lane has a binding primitive.
LayoutStorageAction layoutStorageActionForRow(const KernelSpec* row);
// Static program envelope shared with shape-only lane admission; the full
// invocation decoder remains authoritative for shape/order/control legality.
bool hasSingleSourceLayoutProgram(const KernelSpec* row, int wiredInputs);

struct LayoutBufferCopy {
  std::string reason;
  LongType bytes = 0;
  bool noOp = false;
  bool preservesDestination = false;  // bytes beyond a short raw copy remain live
  bool supported() const { return reason.empty(); }
};
// Both linear_copy and bitcast call DataBuffer::memcpy(z, x, 0, 0): buffer-start
// bytes, min(buffer lengths). Each operand is described over a buffer of its own
// elements at its live element width. Only bitcast returns before that call for
// an empty input.
LayoutBufferCopy describeLayoutBufferCopy(const SlotOperand& input, const SlotOperand& output, bool skipEmptyInput);
// The storage geometry of bound arrays (layoutStorageDisjoint,
// layoutCoversDataBuffer) is in LayoutContractSlot.h.

// A data-dependent argument check whose outcome depends on a runtime operand's VALUE
// (never only its shape/dtype), decoded once here so every lane raises the identical
// native message instead of re-deriving the check or its text (ADR-0145). dataInput
// indexes LayoutContract::dataSrcs for the scalar operand that must satisfy
// `value < 0 || value < limit`; messagePrefix/messageSuffix bracket the checked value
// in the exact native REQUIRE_TRUE text (layoutRuntimeGuardMessage below assembles
// the three pieces). A guard never fires until its dataInput operand has actually been
// read -- lanes that cannot read it without breaking capture/replay must decline the
// invocation instead of skipping the guard (see ADR-0145's per-lane surfacing points).
// statusCode is the kernel status record producer code (execution/KernelStatusRecord.h)
// the native kernel records for a refused value it reads on the device; a compiled lane
// binding device memory records the same code for a value the host could not check
// (guard-A's DEVICE_RESIDENT verdict). 0: no device record.
struct LayoutRuntimeGuard {
  int dataInput = -1;
  LongType limit = 0;
  std::string messagePrefix;
  std::string messageSuffix;
  int32_t statusCode = 0;
};
// Assembles the native error text for a failed guard: messagePrefix + value + messageSuffix.
std::string layoutRuntimeGuardMessage(const LayoutRuntimeGuard& guard, LongType value);

struct LayoutContract {
  LayoutStorageAction storageAction = LayoutStorageAction::LOGICAL;
  LayoutBufferCopy bufferCopy;
  // Logical reshape traversal order for BOTH operands; flatten's input-only
  // traversal remains fortranOrderFlatten below.
  char copyOrder = 'c';
  std::string reason;
  const KernelSpec* row = nullptr;
  LayoutExpansion expansion = LayoutExpansion::NONE;

  // Plan source (< 0: external input -(src + 1)) of every runtime DATA operand.
  // Controls are decoded (never data operands) when their values are fixed: a
  // descriptor-declared shape-value input, or a constant-source input
  // (ConstantSourceInput.h) whose values the slot descriptor keys. Any other
  // shape-preserving control (roll shifts, reverse axes, pad's fill value, band
  // bounds) remains a data operand and is reloaded on every execution.
  std::vector<int> dataSrcs;
  // Plan source of output 0 -- the slot's only output for every category
  // except SPLIT/SPLIT_V/UNSTACK (see outSlots below).
  int outSlot = 0;
  // Plan source of every output, in output order: {outSlot} for every
  // single-output category; one entry per chunk for SPLIT/SPLIT_V/UNSTACK,
  // aligned with chunkExtents. A caller that needs an output's own shape
  // (SPLIT_V/UNSTACK's outputs differ from each other, unlike SPLIT's) reads
  // it from outSlots[o] itself, the same way every existing lane's own
  // SPLIT_V/STACK decode already does (TritonIRBuilder_module.cpp's
  // resolveShape(slot.wiring.outputSlotIndices[o])) -- outputShape below is
  // output 0's shape only.
  std::vector<int> outSlots;
  // Each data operand's shape, aligned with dataSrcs.
  std::vector<std::vector<LongType>> inputShapes;
  // Independently typed runtime operands (REVERSE/ROLL/PAD/BROADCAST and BAND_MASK).
  // The decoder records metadata only: values are loaded by the executing lane,
  // never synchronized or specialized into an equal-shape plan.
  std::vector<DataType> runtimeInputTypes;
  // Output 0's shape (every output's shape for SPLIT; chunkExtents plus the
  // input shape already determine SPLIT_V/UNSTACK's remaining outputs' shapes).
  std::vector<LongType> outputShape;
  DataType inputType = DataType::UNKNOWN, outputType = DataType::UNKNOWN;

  // PERMUTE/TRANSPOSE: output dimension d reads input dimension
  // permutation[d] -- already normalized the way permute.cpp (negative-axis
  // wrap, padding over a leading size-1 input dimension) and transpose.cpp
  // (as-given iArgs, or the full reverse when none) normalize it themselves.
  std::vector<int> permutation;

  // Logical same-element-sequence copy only. Traversal is copyOrder for both
  // operands, or fortranOrderFlatten for flatten's inputs only. BUFFER_BYTES
  // and input-descriptor mutation must never be inferred from this flag.
  bool flatCopy = false;
  // FLATTEN only: the multi-input concatenation order (flatten.cpp iArg 0,
  // 'c' or 'f'). Meaningless (false) for every other RESHAPE-family alias,
  // each of which takes exactly one input.
  bool fortranOrderFlatten = false;

  // CONCAT/SPLIT/SPLIT_V/STACK/UNSTACK/REPEAT: the axis the op moves along,
  // already normalized from a negative, rank-relative iArg the way the
  // native op itself normalizes it. Unused (0) for PERMUTE/TRANSPOSE/RESHAPE/
  // TILE/SLICE, which carry their own per-axis fields instead.
  int axis = 0;

  // TILE: out[c] = in[c mod in.shape[d]] per dimension d; multiples[d] is
  // outputShape[d] / inputShapes[0][d] after native shape inference has resolved
  // repeats from iArgs or a descriptor-declared shape-control tensor.
  std::vector<LongType> multiples;

  // SPLIT: numOutputs equal chunks of inputShapes[0][axis] / numOutputs
  // along axis (chunkExtents.size() == numOutputs, every entry equal).
  // SPLIT_V: chunkExtents[o] is output o's own extent along axis, read from
  // its already-resolved output shape (split_v.cpp bakes the sizes into the
  // output shapes via its own shape function; this contract never re-reads
  // the sizes operand's values).
  // UNSTACK: chunkExtents is always numOutputs entries of 1 (SPLIT whose
  // axis is additionally squeezed away, so every output's rank is the
  // input's rank minus one -- LayoutExpansion's own doc comment in
  // KernelSpec.h).
  std::vector<LongType> chunkExtents;

  // REPEAT only: repeat.cpp's own iArgs encoding is every value but the last
  // as a repeats entry and the last as the (possibly negative, rank-relative)
  // axis; repeats.size() must be 1 (every output position along axis maps to
  // input position floor(outPos / repeats[0]), array/cpu/NDArray.cpp's
  // repeat_ kernel's coords[axis] /= repeats[0]) or inputShapes[0][axis]
  // (repeats[j] consecutive output positions map to input position j, the
  // same kernel's coords[axis] -= repeats[j] cumulative search) -- any other
  // size declines via `reason`, mirroring repeat.cpp's own REQUIRE_TRUE.
  std::vector<LongType> repeats;

  // Canonical input-axis slice windows, resolved through the native shared
  // _preprocess_strided_slice core (all five masks, negative strides and tensor
  // controls), or slice's begin/size convention. Never truncate coordinates to int.
  // sliceOutputAxis also represents shrink/new-axis rank changes.
  std::vector<LongType> sliceBegin, sliceEnd, sliceStride;
  std::vector<int> sliceOutputAxis;  // per input axis: output axis, or -1 for a shrunk/fixed coordinate
  // BEGIN_SIZE slice whose begin tensor's values are not fixed for the artifact (an in-plan
  // control, e.g. LFM2's last-real-token begin = stack(0, length - 1, 0)): the dataSrcs index of
  // that tensor, a runtime DATA operand read per input axis d at element d, exactly what
  // slice.cpp's asVectorT reads. sliceBegin/sliceEnd are then empty and sliceStride all 1; the
  // window's extents are the resolved output shape (slice.cpp's shape fn: size, or
  // extent - begin for -1), and its shape fn checks 0 <= begin <= begin + size <= extent on the
  // host for every value it keys. -1 when sliceBegin holds the begins.
  int sliceBeginInput = -1;

  // Every category: true when the native eager op's own body returns a view over its input's
  // DataBuffer (no element written) rather than a copy, for this instance's resolved
  // expansion/rank/shapes -- permute.cpp's/expand_dims.cpp's/squeeze.cpp's and reshape.cpp's own
  // early-return-a-view paths, decoded once here from the expansion the way every other field is,
  // replacing CpuIRBuilder.cpp's former name-keyed list (checkCpuShapeAliasing, CpuIRBuilder.cpp:
  // 812-814). Transpose.cpp (unlike permute.cpp) always does an actual assign/copy in eager mode,
  // so TRANSPOSE never sets this even though it shares PERMUTE's coordinate math; flatten/
  // flatten_2d always write a real copy (possibly concatenating several inputs), so RESHAPE only
  // sets it for reshape/expand_dims/squeeze and reshape_no_copy when shape inference
  // did not request materialization. The DATA operand is singular even with shape controls.
  // False (the correct default)
  // for every other category except strided_slice, whose native execute body returns
  // without writes when the framework has already constructed a shared-buffer view.
  bool viewResult = false;

  // BROADCAST: the row's data input (broadcast_to input 0, fill input 1 -- KernelSpec
  // layoutDataInput) numpy-broadcasts into outputShape; fillValueSrc is its plan source and
  // scalarBroadcast marks a one-element source. fill wired without its value tensor leaves
  // fillValueSrc at -1 and takes the T_ARG/INT_ARG/B_ARG constant.
  // Keep INT_ARG constants in LongType: converting through double loses integer bits.
  int fillValueSrc = -1;
  double fillConstant = 0.0;
  LongType integerFillConstant = 0;
  bool integerFill = false;
  bool scalarBroadcast = false;

  // REVERSE (generic/transforms/reverse.cpp) and ROLL (generic/parity_ops/roll.cpp): the axis set
  // both read from iArgs or a tensor input, already normalized (negative wrap, sorted, deduped)
  // the way shape::checkDimensions (reverse) and helpers::adjustAxis (roll) normalize it
  // themselves. REVERSE decodes a constant-source axes tensor here too. Unused for every other
  // category.
  std::vector<int> axes;
  // Runtime DATA operands, indexed in dataSrcs. Their values are never baked into a compiled
  // kernel (reverse/roll/band bounds preserve output shape, so nothing keys them); a REVERSE axes
  // tensor from a constant source is decoded into `axes` instead and leaves axesInput at -1.
  int axesInput = -1;
  int shiftsInput = -1;
  int bandLowerInput = -1;
  int bandUpperInput = -1;

  // ROLL only. rollLinear selects rollFunctorLinear (axes empty in roll.cpp: a global flat C-order
  // circular shift of shifts[0] positions, helpers/cpu/roll.cpp's rollFunctorLinear_) over
  // rollFunctorFull (helpers/cpu/roll.cpp's rollFunctorFull_: shifts[i] applied to axes[i] in
  // order, sequentially mutating one running coordinate -- duplicate axes compose additively, so
  // this contract never pre-deduplicates `axes` for ROLL the way REVERSE's own axis set is
  // deduplicated). Every shift is already normalizedShift'd (helpers/cpu/roll.cpp's own
  // normalizedShift: dimension<=1 -> 0, else `shift %= dimension; shift < 0 -> shift += dimension`),
  // so every entry here is already in [0, dimension).
  bool rollLinear = false;
  std::vector<LongType> shifts;

  // PAD (generic/transforms/pad.cpp) and mirror_pad (generic/transforms/mirrorPad.cpp): one
  // before/after entry per input axis (padAxes.size() == inputShapes[0].size()), already resolved
  // from paddings' tensor values (safe to bake -- see LayoutPadAxis's own comment above). `boundary`
  // is pad's runtime-selected INT_ARG(0) (CONSTANT/REFLECT/SYMMETRIC are all runtime modes of the
  // *same* op, never baked into the row the way the KernelSpecOpTable.cpp static tag might suggest
  // -- mirror_pad's own INT_ARG(0) similarly selects REFLECT vs SYMMETRIC at runtime, never from the
  // row). CONSTANT mode's fill value: padConstant holds the resolved T_ARG(0)-or-zero default
  // (pad.cpp), or input 2's element 0 when that input is a constant source (ConstantSourceInput.h:
  // the slot descriptor keys its value) of input 0's dtype whose value a double holds exactly.
  // Any other input 2 is a genuine runtime DATA operand: padValueInput >= 0 indexes dataSrcs
  // (padValueSrc is its signed plan source) -- unlike paddings, pad.cpp never tags padValue with
  // setShapeValueInputs, so a non-constant padValue's bytes are not part of the plan's cache key.
  std::vector<LayoutPadAxis> padAxes;
  LayoutBoundaryRule boundary = LayoutBoundaryRule::CONSTANT;
  int padValueSrc = -1;
  int padValueInput = -1;  // index in dataSrcs; plan source IDs may themselves be negative
  bool padLinear = false; // mirror_pad native scalar/vector branch maps logical linear indices
  double padConstant = 0.0;

  // BAND_MASK: matrix_band_part lower/upper widths (negative = unbounded).
  // Tensor bounds remain runtime operands, never specialized. triangular distinguishes
  // triu's one-sided diagonal rule; it is not a two-sided band of equal widths.
  LongType bandLower = 0;
  LongType bandUpper = 0;
  bool triangular = false;  // one-sided row <= col - diagonal, not matrix_band_part's two-sided band
  bool bandGradient = false;  // data operand is gradO, never the original input's values
  bool bandScalarZero = false;  // native triu_bp scalar gradI branch returns +0
  bool bandScalarData = false;  // native scalar gradO broadcasts at execution time
  // matrix_band_part's tensor-bound form only (ADR-0145): one guard per bound operand,
  // lower before upper, matching matrix_band_part.cpp's own REQUIRE_TRUE order. Empty
  // for every other invocation, including matrix_band_part's own static iArg form (whose
  // bounds are already validated above, at decode time, by the bandLower/bandUpper reject()
  // checks in LayoutContract.cpp).
  std::vector<LayoutRuntimeGuard> runtimeGuards;

  // WINDOW (generic/nn/llm_composed_ops.cpp's win_part/win_unpart): windowSize is both ops' own
  // INT_ARG(0) (w); windowUnpart selects the direction (false: win_part's [N,H,W,C] ->
  // [N*Hb*Wb,w,w,C]; true: win_unpart's inverse). H, W, N, Hb=H/w, Wb=W/w are never stored here --
  // every one of them is already recoverable from inputShapes[0]/outputShape (win_part reads H,W
  // off its [N,H,W,C] input; win_unpart reads H,W off its own iArgs 1/2, which equal its
  // [N,H,W,C] output's own extents 1/2) the same way every other category reuses the already-
  // resolved shapes instead of re-deriving them.
  bool windowUnpart = false;
  LongType windowSize = 0;

  bool supported() const { return reason.empty(); }
};

// The contract of the layout-moving op `slot`, identified by its op-table
// row's layoutExpansion (metaLayoutExpansion, MetaOpTable.h) -- read from the
// row, never from the op's name string. Sources name the slot's own operands
// (input i is source i, output k is source slot.inputs.size() + k); an input's
// values are baked only when the descriptor holds them. A row whose
// sourceCoordKind is INDIRECT (the gather/scatter family: an index operand
// decodes the source coordinate, not this row's own layoutExpansion)
// declines; see kernelspec/IndexMovement.h for that family's own contract
// instead. Declines every category this round has not independently verified
// against the native op it claims to describe -- see the field comments above
// and the per-category reasons in LayoutContract.cpp.
LayoutContract describeLayoutContract(const SlotDescriptor& slot);

// The host evaluation of contract.runtimeGuards over a live plan slot
// (checkLayoutRuntimeGuardsOnHost, ADR-0145) is in LayoutContractSlot.h.

// The fill a layout program stores where no DATA read owns an output element: contract vocabulary,
// read by the row dispatcher (RowDispatch::layoutFill) and by the layout templates
// (LayoutIndexTemplates.h's layoutSourceReads), so it lives with the contract.
// The value an output element stores when no read owns it.
struct LayoutFill {
  enum class Kind { NONE, CONSTANT, OPERAND };
  Kind kind = Kind::NONE;
  int input = -1;  // OPERAND: dataSrcs index of the runtime scalar, read at element 0
  double constant = 0.0;
  bool integer = false;  // CONSTANT: integerConstant carries every LongType bit
  LongType integerConstant = 0;
};

inline LayoutFill layoutFill(const LayoutContract& c) {
  LayoutFill fill;
  switch (c.expansion) {
    case LayoutExpansion::BROADCAST:
      if (!c.dataSrcs.empty()) break;
      fill.kind = LayoutFill::Kind::CONSTANT;
      fill.constant = c.fillConstant;
      fill.integer = c.integerFill;
      fill.integerConstant = c.integerFillConstant;
      break;
    case LayoutExpansion::PAD:
      if (c.boundary != LayoutBoundaryRule::CONSTANT) break;
      if (c.padValueInput >= 0) {
        fill.kind = LayoutFill::Kind::OPERAND;
        fill.input = c.padValueInput;
      } else {
        fill.kind = LayoutFill::Kind::CONSTANT;
        fill.constant = c.padConstant;
      }
      break;
    case LayoutExpansion::BAND_MASK:
      // Dropped band entries and native triu_bp's scalar gradI are +0.
      fill.kind = LayoutFill::Kind::CONSTANT;
      break;
    default:
      break;
  }
  return fill;
}


}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_LAYOUTCONTRACT_H
