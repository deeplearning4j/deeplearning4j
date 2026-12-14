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

#include <array/ArrayOptions.h>
#include <array/DataTypeUtils.h>
#include <execution/KernelStatusRecord.h>
#include <graph/kernelspec/AttentionContract.h>
#include <graph/kernelspec/LayoutContract.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <helpers/ReshapeOrder.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/stridedSliceHelpers.h>
#include <system/op_boilerplate.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {

// File-local; CpuIRBuilder.cpp's own toLower (CpuIRBuilder.cpp:68) is
// anonymous-namespace-private to that translation unit and not reachable
// here, so this is a second, independent copy of the same one-line helper
// rather than a shared one -- there is no header both files could include
// without becoming a header change (AGENTS.md header-discipline rule).
std::string toLower(const std::string& s) {
  std::string result = s;
  std::transform(result.begin(), result.end(), result.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return result;
}

// permute.cpp / transpose.cpp's own permutation normalization (negative-axis
// wrap by the permutation's own rank, padding over leading size-1 input
// dimensions, transpose's as-given iArgs) -- the NDArray-free counterpart of
// CpuIRBuilder.cpp's resolveCpuPermutation (CpuIRBuilder.cpp:596-655), ported
// here against the same two primary sources so admission and emission in
// every lane agree on one normalized permutation.
bool resolveLayoutPermutation(LayoutExpansion expansion, const std::vector<LongType>& inputShape,
                              const LongType* iArgs, int numIArgs,
                              std::vector<int>& perm, std::string& reason) {
  const int rank = static_cast<int>(inputShape.size());
  perm.clear();
  if (numIArgs == 0) {
    // permute (one input, no iArgs) and transpose (no permutation):
    // z->assign(x->transpose()) -- the full reverse.
    for (int d = rank - 1; d >= 0; d--) perm.push_back(d);
    return true;
  }
  std::vector<LongType> requested(iArgs, iArgs + numIArgs);
  if (expansion == LayoutExpansion::TRANSPOSE) {
    // transpose.cpp hands iArgs to NDArray::permute as given: no negative-axis
    // or rank adaptation.
    if (numIArgs != rank) {
      reason = "transpose permutation has " + std::to_string(numIArgs) + " entries for a rank-" +
               std::to_string(rank) + " input";
      return false;
    }
  } else {
    // permute.cpp: negative axes wrap by the permutation's own rank; a
    // shorter permutation is padded over leading size-1 input dimensions; a
    // longer one throws in eager.
    const int permRank = numIArgs;
    for (auto& axis : requested) {
      if (axis < 0) axis += permRank;
      if (axis < 0 || axis >= permRank) {
        reason = "permute axis outside its permutation rank " + std::to_string(permRank) + " (eager throws)";
        return false;
      }
    }
    if (permRank < rank) {
      const int leading = rank - permRank;
      for (int d = 0; d < leading; d++) {
        if (inputShape[static_cast<size_t>(d)] != 1) {
          reason = "shorter permute permutation over a leading input dimension of size " +
                   std::to_string(inputShape[static_cast<size_t>(d)]) + " (eager throws)";
          return false;
        }
      }
      std::vector<LongType> adapted;
      adapted.reserve(static_cast<size_t>(rank));
      for (int d = 0; d < leading; d++) adapted.push_back(d);
      for (LongType axis : requested) adapted.push_back(axis + leading);
      requested = adapted;
    } else if (permRank > rank) {
      reason = "permute permutation rank " + std::to_string(permRank) + " exceeds the input rank " +
               std::to_string(rank) + " (eager throws)";
      return false;
    }
  }
  std::vector<bool> seen(static_cast<size_t>(rank), false);
  for (LongType axis : requested) {
    if (axis < 0 || axis >= rank || seen[static_cast<size_t>(axis)]) {
      reason = "permutation does not name every input axis exactly once";
      return false;
    }
    seen[static_cast<size_t>(axis)] = true;
    perm.push_back(static_cast<int>(axis));
  }
  return true;
}

}  // namespace

LayoutStorageAction layoutStorageActionForRow(const KernelSpec* row) {
  if (row && row->layoutRawBytes) return LayoutStorageAction::BUFFER_BYTES;
  return LayoutStorageAction::LOGICAL;
}

bool hasSingleSourceLayoutProgram(const KernelSpec* row, int wiredInputs) {
  if (!row || layoutStorageActionForRow(row) != LayoutStorageAction::LOGICAL) return false;
  const auto expansion = metaLayoutExpansion(row);
  // matrix_band_part's static iArg form (wiredInputs == 1) bakes already-validated bounds
  // the same way triu's own diagonal iArg does, so it is admitted unconditionally. Its
  // tensor-bound form (wiredInputs == 3) is ALSO admitted here: this predicate is shape-only
  // authority and does not see per-input source types, so it cannot by itself distinguish a
  // frozen-constant or external-input-sourced bound (host-readable without a sync) from one
  // produced on-device by an upstream op (not readable sync-free by any lane). ADR-0145's
  // three-case design puts that distinction one layer up, in each lane's own admission path:
  // Triton's TritonIRBuilder::isTritonMappable declines matrix_band_part's tensor-bound form
  // before calling this function at all when any bound's slot.wiring.inputSourceTypes is
  // SOURCE_OP_OUTPUT (or unresolved), and only reaches this unconditional true for a
  // constant/placeholder-sourced bound; CPU-MLIR has no such gate because it has no host/
  // device separation to protect. A constant bound is validated once, host-side, at Triton
  // compile time (TritonGraphBackend_compile.cu's compileSegment); a placeholder-sourced bound
  // is re-validated on every arg-table refresh (TritonGraphBackend_kernel.cu's
  // refreshArgTablesForReplay) against the freshly-staged host buffer -- both zero-sync, both
  // strictly outside active CUDA graph capture/replay. There is no device-resident guard-status
  // word anywhere in this design; an earlier draft of this mechanism explored one and was
  // abandoned before being wired up.
  if (expansion == LayoutExpansion::BAND_MASK)
    return row->layoutUpperTriangle || wiredInputs == 1 || wiredInputs == 3;
  if (expansion == LayoutExpansion::RESHAPE)
    return wiredInputs >= 1 && wiredInputs <= 2;
  return false;
}

namespace {

// The bytes of the buffer an operand is described over: its own elements at
// its live element width (the operand's dense extent; an empty operand holds
// none).
LongType layoutOperandBytes(const SlotOperand& operand) {
  if (operand.empty()) return 0;
  return operand.elements() * static_cast<LongType>(DataTypeUtils::sizeOfElement(operandLiveType(operand)));
}

}  // namespace

LayoutBufferCopy describeLayoutBufferCopy(const SlotOperand& input, const SlotOperand& output, bool skipEmptyInput) {
  LayoutBufferCopy c;
  if (skipEmptyInput && input.empty()) {
    c.noOp = true; // native bitcast returns before touching either DataBuffer
    return c;
  }
  // Two operands of one slot are two buffers: DataBuffer::memcpy copies the
  // shorter one's bytes from the start of each.
  const LongType inputBytes = layoutOperandBytes(input);
  const LongType outputBytes = layoutOperandBytes(output);
  c.bytes = std::min(inputBytes, outputBytes);
  c.noOp = c.bytes == 0;
  c.preservesDestination = c.bytes < outputBytes;
  return c;
}

namespace {

// Whether `operand`'s strides are exactly the packed strides of `order` ('c': last axis fastest, 'f': first axis
// fastest), size-1 axes ignored -- the strides alone decide (shape::isDenseRowMajor's rule, for either order).
bool layoutDenseInOrder(const SlotOperand& operand, char order) {
  const int rank = static_cast<int>(operand.shape.size());
  if (operand.strides.size() != operand.shape.size()) return false;
  LongType expected = 1;
  for (int step = 0; step < rank; ++step) {
    const size_t d = static_cast<size_t>(order == 'f' ? step : rank - 1 - step);
    if (operand.shape[d] != 1 && operand.strides[d] != expected) return false;
    expected *= operand.shape[d];
  }
  return true;
}

// linear_copy is DataBuffer::memcpy(z, x, 0, 0): the buffer-start bytes, whatever the arrays' shapes, strides and
// offsets. For two operands of one dtype, one length and one order that each pack their whole buffer in that order
// (packed strides over the buffer they are described over, layoutOperandBytes) those bytes ARE the operands' element
// sequence in that order, so the copy is exactly the logical same-element-sequence relabel RESHAPE computes
// (copyOrder for both operands), every element moved bit for bit. Any other geometry -- strided, mixed order or
// dtype -- stays a BUFFER_BYTES transport, which no logical program reproduces.
bool rawCopyIsLogicalSequence(const SlotOperand& input, const SlotOperand& output) {
  if (input.empty() || output.empty()) return false;
  if (input.offset != 0 || output.offset != 0) return false;
  if (operandLiveType(input) != operandLiveType(output) || input.elements() != output.elements()) return false;
  const char order = input.order;
  if ((order != 'c' && order != 'f') || output.order != order) return false;
  return layoutDenseInOrder(input, order) && layoutDenseInOrder(output, order);
}

}  // namespace

LayoutContract describeLayoutContract(const SlotDescriptor& slot) {
  LayoutContract c;
  auto reject = [&c](std::string why) {
    c.reason = std::move(why);
    return c;
  };
  if (!slot.rejection.empty()) return reject(slot.rejection);
  const KernelSpec* row = slotRow(slot);
  if (!row) return reject("the op has no kernelspec row");
  // Sources name the slot's own operands: input i is source i, output k is
  // source wiredInputs + k.
  const int wiredInputs = static_cast<int>(slot.inputs.size());
  const int wiredOutputs = static_cast<int>(slot.outputs.size());
  const LongType* iArgs = slot.iArgs.data();
  const auto operandOf = [&](int source) -> const SlotOperand* {
    if (source < 0) return nullptr;
    if (source < wiredInputs) return &slot.inputs[static_cast<size_t>(source)];
    const int output = source - wiredInputs;
    return output < wiredOutputs ? &slot.outputs[static_cast<size_t>(output)] : nullptr;
  };
  const auto resolveOperand = [&](int source, std::vector<LongType>& shapeOut, DataType& typeOut) {
    const SlotOperand* operand = operandOf(source);
    if (operand == nullptr) return false;
    shapeOut = operand->shape;
    typeOut = operandLiveType(*operand);
    return true;
  };
  c.row = row;
  c.storageAction = layoutStorageActionForRow(row);
  const LayoutExpansion expansion = metaLayoutExpansion(row);
  c.expansion = expansion;
  // An index read is the shared KernelExprIndexRead token program (planKernelExprMap), not a
  // layout contract; gather-family rows carry no layout expansion and are rejected here.
  if (expansion == LayoutExpansion::NONE) return reject("the row carries no layout program");

  // Aliases resolve to this canonical row before any argument convention is decoded.
  const std::string lower = toLower(row->name);
  const int numIArgs = static_cast<int>(slot.iArgs.size());

  if (wiredOutputs < 1) return reject("has no outputs");
  if (expansion != LayoutExpansion::SPLIT && expansion != LayoutExpansion::SPLIT_V &&
      expansion != LayoutExpansion::UNSTACK && wiredOutputs != 1)
    return reject("single-output layout row has additional wired outputs");
  c.outSlot = wiredInputs;
  c.outSlots = {c.outSlot};  // overridden below for SPLIT/SPLIT_V/UNSTACK's remaining outputs
  const SlotOperand& outOperand = slot.outputs[0];
  c.outputShape = outOperand.shape;
  c.outputType = operandLiveType(outOperand);

  // The one reader of an input whose values are fixed for every execution this contract
  // describes, so a branch may bake them instead of keeping the input as a runtime DATA operand:
  // the descriptor holds an input's values exactly when describeSlot keyed them -- a declared
  // shape-value input of a value-dependent slot, or a constant-source input (a graph constant,
  // a frozen-constant slot's output, every eager operand). nullptr for every other input: its
  // values are runtime data.
  auto fixedValueInput = [&](int ordinal) -> const SlotOperand* {
    if (ordinal < 0 || ordinal >= wiredInputs) return nullptr;
    const SlotOperand& operand = slot.inputs[static_cast<size_t>(ordinal)];
    return operand.holdsValues() ? &operand : nullptr;
  };
  // fixedValueInput's integer controls (axes, permutations, slice bounds, paddings).
  auto readFixedValues = [&](int ordinal, std::vector<LongType>& values) {
    const SlotOperand* operand = fixedValueInput(ordinal);
    if (!operand || !DataTypeUtils::isZ(operandLiveType(*operand))) return false;
    values.clear();
    for (double value : operand->values) values.push_back(static_cast<LongType>(value));
    return true;
  };
  auto setData = [&](int ordinal) {
    if (ordinal < 0 || ordinal >= wiredInputs) return false;
    const int src = ordinal;
    std::vector<LongType> shp;
    DataType dt;
    if (!resolveOperand(src, shp, dt)) return false;
    c.dataSrcs.push_back(src);
    c.inputShapes.push_back(shp);
    c.runtimeInputTypes.push_back(dt);
    if (c.dataSrcs.size() == 1) c.inputType = dt;
    return true;
  };

  switch (expansion) {
    // ── PERMUTE / TRANSPOSE ──────────────────────────────────────────────
    // Ported from CpuIRBuilder.cpp:596-655 (resolveCpuPermutation) against
    // permute.cpp / transpose.cpp directly; CpuIRBuilder.cpp's own admission
    // is the migration target for this case.
    case LayoutExpansion::PERMUTE:
    case LayoutExpansion::TRANSPOSE: {
      if (wiredInputs < 1 || wiredInputs > 2) return reject("invalid layout input count");
      const int dataSrc = 0;
      std::vector<LongType> inShape;
      DataType inType;
      if (!resolveOperand(dataSrc, inShape, inType)) return reject("the input has no shape");
      c.dataSrcs = {dataSrc};
      c.inputShapes = {inShape};
      c.inputType = inType;
      const int rank = static_cast<int>(inShape.size());
      if (rank == 0) {
        // permute.cpp assigns a scalar whatever its iArgs; transpose's iArgs
        // must index a rank-0 input (CpuIRBuilder.cpp:748-759).
        if (row->layoutExpansion == LayoutExpansion::TRANSPOSE && numIArgs > 0)
          return reject("transpose of a rank-0 input with an explicit permutation");
        c.flatCopy = true;
        return c;
      }
      std::vector<int> perm;
      std::string permReason;
      std::vector<LongType> dynamicPermutation;
      const LongType* permutationArgs = iArgs;
      int permutationCount = numIArgs;
      if (wiredInputs == 2) {
        if (!readFixedValues(1, dynamicPermutation)) return reject("permutation tensor is unavailable");
        permutationArgs = dynamicPermutation.data();
        permutationCount = static_cast<int>(dynamicPermutation.size());
      }
      if (!resolveLayoutPermutation(row->layoutExpansion, inShape, permutationArgs, permutationCount, perm, permReason))
        return reject(permReason);
      if (static_cast<int>(c.outputShape.size()) != rank)
        return reject(lower + " output rank " + std::to_string(c.outputShape.size()) +
                      " differs from input rank " + std::to_string(rank));
      for (int d = 0; d < rank; d++) {
        if (c.outputShape[static_cast<size_t>(d)] != inShape[static_cast<size_t>(perm[static_cast<size_t>(d)])])
          return reject(lower + " output extent " + std::to_string(c.outputShape[static_cast<size_t>(d)]) +
                        " of dimension " + std::to_string(d) + " is not input extent of the permuted axis");
      }
      c.permutation = perm;
      int previousAxis = -1;
      c.flatCopy = true;
      for (int axis : perm) {
        if (inShape[axis] == 1) continue;
        if (axis < previousAxis) c.flatCopy = false;
        previousAxis = axis;
      }
      // permute.cpp returns input->permute(...), a view, whenever the input has rank > 0;
      // transpose.cpp (unlike permute.cpp) always assigns an actual copy
      // (CpuIRBuilder.cpp's former checkCpuShapeAliasing, CpuIRBuilder.cpp:812).
      c.viewResult = row->layoutExpansion == LayoutExpansion::PERMUTE;
      return c;
    }

    // ── RESHAPE (+ flatten / flatten_2d / expand_dims / squeeze) ─────────
    // Ported from CpuIRBuilder.cpp:663-745 (resolveCpuShapeLowering) against
    // reshape.cpp / flatten.cpp / flatten_2d.cpp directly.
    case LayoutExpansion::RESHAPE: {
      if (row->layoutFlattenOrder) {
        // flatten.cpp / helpers::flatten: every input, each traversed in IArg
        // 0's order ('f' = Fortran, anything else C), fills the C vector its
        // shape fn allocates. A copy, never a view.
        if (numIArgs < 1) return reject("flatten has no order argument");
        LongType total = 0;
        for (int i = 0; i < wiredInputs; ++i) {
          if (!setData(i)) return reject("flatten input metadata is unavailable");
          if (c.runtimeInputTypes.back() != c.outputType) return reject("flatten changes dtype");
          LongType length = 1;
          for (LongType v : c.inputShapes.back()) length *= v;
          total += length;
        }
        if (c.dataSrcs.empty() || c.outputShape.size() != 1 || c.outputShape[0] != total)
          return reject("flatten output is not its inputs' concatenated vector");
        c.fortranOrderFlatten = iArgs[0] == 'f';
        c.copyOrder = 'c';
        c.flatCopy = true;
        return c;
      }
      if (!setData(0)) return reject("shape view has no input metadata");
      const auto& inShape = c.inputShapes[0];
      const auto inType = c.inputType;
      LongType inLen = 1;
      for (LongType v : inShape) inLen *= v;
      LongType outLen = 1;
      for (LongType v : c.outputShape) outLen *= v;
      if (row->layoutRawBytes) {
        if (wiredInputs != (row->layoutReinterpret ? 1 : 2))
          return reject("raw layout copy has invalid input count");
        const SlotOperand& input = slot.inputs[0];
        const SlotOperand& output = outOperand;
        if (row->layoutReinterpret) {
          if (input.empty() && !output.empty())
            return reject("bitcast empty input requires empty output");
          if (numIArgs < 1 || DataTypeUtils::fromInt(iArgs[0]) != c.outputType)
            return reject("bitcast output dtype does not match its dtype argument");
          const auto inWidth = DataTypeUtils::sizeOf(inType), outWidth = DataTypeUtils::sizeOf(c.outputType);
          if (inWidth < outWidth && (inShape.empty() || inShape.back() != outWidth / inWidth))
            return reject("bitcast wider output requires an exact trailing byte-width dimension");
        }
        c.storageAction = LayoutStorageAction::BUFFER_BYTES;
        c.flatCopy = false;
        c.bufferCopy = describeLayoutBufferCopy(input, output, row->layoutReinterpret);
        if (!c.bufferCopy.supported()) return reject(c.bufferCopy.reason);
        // linear_copy (not bitcast, whose bytes change dtype): two packed same-dtype arrays of one order and length
        // make the buffer-start memcpy the logical element-sequence copy -- the RESHAPE program, in copyOrder for
        // both operands. c.bufferCopy keeps the byte facts it measured.
        if (!row->layoutReinterpret && !c.bufferCopy.noOp && rawCopyIsLogicalSequence(input, output)) {
          c.storageAction = LayoutStorageAction::LOGICAL;
          c.flatCopy = true;
          c.copyOrder = input.order;
        }
        return c;
      }
      if (inLen != outLen || inType != c.outputType)
        return reject("shape-only view changes element count or dtype");
      // Shape inference has already resolved every family's target shape.
      // Publication owns the alias; emission only changes its descriptor.
      //
      // copyOrder is the order the op's own body traverses BOTH operands in (helpers::writeReshapedElements), never
      // the output's storage order: a caller-provided C-order output of an 'f' reshape is still filled in F
      // traversal. The row declares where its body reads that order (KernelSpec::layoutOrderSource, ADR-0200
      // Phase 0) and the argument decode is the op body's own (helpers/ReshapeOrder.h) -- never inferred here from
      // op traits or by scanning argument values. A decode native rejects is a decline here, never a guess.
      char traversal = 'c';
      switch (row->layoutOrderSource) {
        case LayoutOrderSource::C_ORDER:
          break;
        case LayoutOrderSource::RESHAPE_ARGUMENTS: {
          const LongType outRank = static_cast<LongType>(c.outputShape.size());
          const LongType shapeLength = wiredInputs == 2 ? slot.inputs[1].elements() : 0;
          std::vector<LongType> shapeValues;
          if (ops::helpers::reshapeOrderReadsShapeValues(wiredInputs, numIArgs, shapeLength, outRank) &&
              (!readFixedValues(1, shapeValues) || shapeValues.empty()))
            return reject("the reshape order is the shape input's leading value, which is runtime data");
          traversal = ops::helpers::reshapeTraversalOrder(wiredInputs, iArgs, numIArgs, shapeValues.data(),
                                                          static_cast<LongType>(shapeValues.size()));
          if (traversal == 0) return reject("reshape's order value is not -1, -99 ('c') or -102 ('f')");
          break;
        }
        case LayoutOrderSource::RESHAPE_NO_COPY_MARKER:
          traversal = ops::helpers::reshapeNoCopyTraversalOrder(wiredInputs, iArgs, numIArgs);
          if (traversal == 0) return reject("reshape_no_copy's order marker is not -99 ('c') or -102 ('f')");
          break;
        case LayoutOrderSource::TEMPLATE_INPUT_ORDER:
          if (wiredInputs != 2) return reject("reshapeas has no shape template input");
          traversal = slot.inputs[1].order == 'f' ? 'f' : 'c';
          break;
      }
      // C and F traversals pair the same elements when both operands hold the same non-unit extents in the same
      // order (only unit axes differ): such a call is stated as C, the traversal every flat copy performs.
      if (traversal == 'f') {
        const auto nonUnitExtents = [](const std::vector<LongType>& extents) {
          std::vector<LongType> kept;
          for (LongType extent : extents)
            if (extent != 1) kept.push_back(extent);
          return kept;
        };
        if (nonUnitExtents(inShape) == nonUnitExtents(c.outputShape)) traversal = 'c';
      }
      c.copyOrder = traversal;
      c.flatCopy = true;
      c.viewResult = true;
      return c;
    }

    // ── CONCAT ────────────────────────────────────────────────────────────
    // Ported from concat.cpp (axis normalization) and
    // TritonIRBuilder_module.cpp:6472-6510 (emitConcatSection's own operand
    // decode), which this round verified agrees with concat.cpp.
    case LayoutExpansion::CONCAT: {
      const bool tensorAxis = !slot.bArgs.empty() && slot.bArgs[0] != 0;
      std::vector<LongType> axisValues;
      if (tensorAxis && !readFixedValues(wiredInputs - 1, axisValues))
        return reject("concat axis tensor is unavailable");
      if ((!tensorAxis && numIArgs < 1) || (tensorAxis && axisValues.size() != 1))
        return reject("concat needs one axis");
      const int dataCount = wiredInputs - (tensorAxis ? 1 : 0);
      if (dataCount < 1) return reject("needs at least one data input");
      for (int inp = 0; inp < dataCount; inp++) {
        const int src = inp;
        std::vector<LongType> shp;
        DataType dt;
        if (!resolveOperand(src, shp, dt)) return reject("an input has no shape");
        c.dataSrcs.push_back(src);
        c.inputShapes.push_back(shp);
        c.inputType = dt;
      }
      const int rank = static_cast<int>(c.outputShape.size());
      LongType axis = tensorAxis ? axisValues[0] : iArgs[0];
      // concat.cpp: if (axis < 0) axis += rank (its own shape fn normalizes
      // identically).
      if (axis < 0) axis += rank;
      if (rank == 0 || axis < 0 || axis >= rank)
        return reject("has an axis outside output rank " + std::to_string(rank));
      c.axis = static_cast<int>(axis);
      // Cross-check against the already-resolved output shape, the same rigor SPLIT_V/UNSTACK
      // below already apply to their own siblings: every input shares the output's rank and
      // extents off the axis, and the axis extents sum to the output's (concat.cpp's own shape
      // fn). Every lane's own emitter (CpuIRBuilder.cpp's former emitConcatOp admission,
      // TritonIRBuilder_module.cpp's emitConcatSection) assumed this without the contract
      // re-verifying it; folding it in here means no lane needs its own copy.
      LongType axisSum = 0;
      for (size_t inp = 0; inp < c.inputShapes.size(); inp++) {
        const auto& shp = c.inputShapes[inp];
        // concat.cpp: a rank-0 input joins a vector as a length-1 vector (its execute copies
        // the scalar into a [1] array; its shape fn counts it as one element). The coordinate
        // program reads such an input as a scalar (layoutSourceReads' CONCAT case).
        if (shp.empty() && rank == 1) {
          axisSum += 1;
          continue;
        }
        if (static_cast<int>(shp.size()) != rank)
          return reject("input " + std::to_string(inp) + " has rank " + std::to_string(shp.size()) +
                        " but the output has rank " + std::to_string(rank));
        for (int d = 0; d < rank; d++) {
          if (d != axis && shp[static_cast<size_t>(d)] != c.outputShape[static_cast<size_t>(d)])
            return reject("input " + std::to_string(inp) + " differs from the output off the axis");
        }
        axisSum += shp[static_cast<size_t>(axis)];
      }
      if (rank > 0 && axisSum != c.outputShape[static_cast<size_t>(axis)])
        return reject("input extents along the axis do not sum to the output's");
      return c;
    }

    // ── SPLIT ─────────────────────────────────────────────────────────────
    // Ported from split.cpp (axis normalization) and
    // TritonIRBuilder_module.cpp:6514-6548.
    case LayoutExpansion::SPLIT: {
      if (wiredInputs < 1 || wiredInputs > 2) return reject("invalid split input count");
      if (numIArgs < 1) return reject("has no split-count iArg");
      const LongType numSplits = iArgs[0];
      if (numSplits < 1 || numSplits != wiredOutputs)
        return reject("splits into " + std::to_string(numSplits) + " chunks for " +
                      std::to_string(wiredOutputs) + " outputs");
      int dataOrdinal = 0;
      LongType tensorAxis = 0;
      if (wiredInputs == 2) {
        // split.cpp: a scalar (non-empty rank-0) input 0 is the axis.
        const SlotOperand& first = slot.inputs[0];
        const int axisOrdinal = !first.flaggedEmpty && first.shape.empty() ? 0 : 1;
        dataOrdinal = 1 - axisOrdinal;
        std::vector<LongType> axisValues;
        if (numIArgs != 2 && (!readFixedValues(axisOrdinal, axisValues) || axisValues.size() != 1))
          return reject("split axis tensor is neither a shape-value nor a constant-source input");
        if (!axisValues.empty()) tensorAxis = axisValues[0];
      }
      if (!setData(dataOrdinal)) return reject("split data operand unavailable");
      const auto inShape = c.inputShapes[0];
      const int rank = static_cast<int>(inShape.size());
      int axis = numIArgs == 2 ? static_cast<int>(iArgs[1]) : static_cast<int>(tensorAxis);
      // split.cpp: if (axis < 0) axis += input->rankOf().
      if (axis < 0) axis += rank;
      if (axis < 0 || axis >= rank) return reject("has an axis outside input rank " + std::to_string(rank));
      if (inShape[static_cast<size_t>(axis)] % numSplits != 0)
        return reject("input extent on the split axis is not a multiple of the split count");
      c.axis = axis;
      const LongType chunk = inShape[static_cast<size_t>(axis)] / numSplits;
      c.chunkExtents.assign(static_cast<size_t>(numSplits), chunk);
      c.outSlots.clear();
      for (int o = 0; o < wiredOutputs; o++) {
        const int src = wiredInputs + o;
        c.outSlots.push_back(src);
        std::vector<LongType> shape;
        DataType dtype;
        auto expected = inShape;
        expected[axis] = chunk;
        if (!resolveOperand(src, shape, dtype) || shape != expected || dtype != c.inputType)
          return reject("split output differs from the native chunk shape/dtype");
      }
      return c;
    }

    // ── SPLIT_V ───────────────────────────────────────────────────────────
    // Ported from split_v.cpp (axis normalization) and
    // TritonIRBuilder_module.cpp:6550-6608 -- the sizes operand's values are
    // never re-read; the already-resolved output shapes are ground truth
    // (the shape function already baked the sizes operand into them).
    case LayoutExpansion::SPLIT_V: {
      if (wiredInputs < 2) return reject("has no sizes input");
      const bool axisFromArgs = numIArgs > 0;
      std::vector<LongType> tensorAxis;
      if (!axisFromArgs && wiredInputs > 2 &&
          (!readFixedValues(2, tensorAxis) || tensorAxis.size() != 1))
        return reject("split_v axis tensor is neither a shape-value nor a constant-source input");
      if (wiredOutputs < 1) return reject("has no outputs");
      const int dataSrc = 0;
      std::vector<LongType> inShape;
      DataType inType;
      if (!resolveOperand(dataSrc, inShape, inType)) return reject("the input has no shape");
      c.dataSrcs = {dataSrc};
      c.inputShapes = {inShape};
      c.inputType = inType;
      const int rank = static_cast<int>(inShape.size());
      int axis = axisFromArgs ? static_cast<int>(iArgs[0])
                              : (tensorAxis.empty() ? 0 : static_cast<int>(tensorAxis[0]));
      // split_v.cpp: if (axis < 0) axis += input->rankOf().
      if (axis < 0) axis += rank;
      if (axis < 0 || axis >= rank) return reject("has an axis outside input rank " + std::to_string(rank));
      c.axis = axis;
      LongType covered = 0;
      c.chunkExtents.clear();
      c.outSlots.clear();
      for (int o = 0; o < wiredOutputs; o++) {
        const int oSlot = wiredInputs + o;
        c.outSlots.push_back(oSlot);
        const std::vector<LongType>& oShape = slot.outputs[static_cast<size_t>(o)].shape;
        if (static_cast<int>(oShape.size()) != rank) return reject("has an output of another rank");
        for (int d = 0; d < rank; d++) {
          if (d != axis && oShape[d] != inShape[static_cast<size_t>(d)])
            return reject("has an output that differs from its input off the split axis");
        }
        c.chunkExtents.push_back(oShape[axis]);
        covered += oShape[axis];
      }
      if (covered != inShape[static_cast<size_t>(axis)]) return reject("has chunks that do not cover the split axis");
      return c;
    }

    // ── STACK ─────────────────────────────────────────────────────────────
    // Ported from stack.cpp (dim normalization relative to output rank) and
    // TritonIRBuilder_module.cpp:6868-6912.
    case LayoutExpansion::STACK: {
      if (wiredInputs < 1) return reject("needs at least one input");
      const int outRank = static_cast<int>(c.outputShape.size());
      int axis = numIArgs > 0 ? static_cast<int>(iArgs[0]) : 0;
      // stack.cpp: if (dim < 0) dim += input->rankOf() + 1, i.e. += outRank
      // (output rank is always input rank + 1).
      if (axis < 0) axis += outRank;
      if (axis < 0 || axis >= outRank || c.outputShape[static_cast<size_t>(axis)] != wiredInputs)
        return reject("does not stack its inputs along an axis of its output");
      c.axis = axis;
      for (int inp = 0; inp < wiredInputs; inp++) {
        const int src = inp;
        std::vector<LongType> shp;
        DataType dt;
        if (!resolveOperand(src, shp, dt)) return reject("an input has no shape");
        auto expected = c.outputShape;
        expected.erase(expected.begin() + axis);
        // A source of another dtype converts into the output's per read: the shared position program TAKEs each
        // read in its own storage and NARROWs it to the output's, admitted per (source, output) pair
        // (RowDispatchTemplates.h emitPosition), exactly as CONCAT's sources (helpers::stack's converting Assign).
        if (shp != expected) return reject("stack source shape differs from output");
        c.dataSrcs.push_back(src);
        c.inputShapes.push_back(shp);
        c.inputType = dt;
      }
      return c;
    }

    // ── UNSTACK ───────────────────────────────────────────────────────────
    // No lane decodes this today (a known gap -- LayoutContract.h's own
    // comment, TritonIRBuilder_sections.cpp's dataMovementSectionType default
    // case). Ported directly from unstack.cpp / its DECLARE_SHAPE_FN: dim is
    // INT_ARG(0), negative wraps by input rank; the output count is trusted
    // from the already-resolved wiring (the same precedent SPLIT_V's chunk
    // sizes use), not re-derived from iArgs(1), since a plan's wiring is
    // already ground truth for how many outputs this invocation has.
    case LayoutExpansion::UNSTACK: {
      if (wiredInputs != 1) return reject("takes its axis from a tensor input");
      if (numIArgs < 1) return reject("has no axis iArg");
      const int dataSrc = 0;
      std::vector<LongType> inShape;
      DataType inType;
      if (!resolveOperand(dataSrc, inShape, inType)) return reject("the input has no shape");
      c.dataSrcs = {dataSrc};
      c.inputShapes = {inShape};
      c.inputType = inType;
      const int rank = static_cast<int>(inShape.size());
      int axis = static_cast<int>(iArgs[0]);
      // unstack.cpp: if (dim < 0) dim += input->rankOf().
      if (axis < 0) axis += rank;
      if (axis < 0 || axis >= rank) return reject("has an axis outside input rank " + std::to_string(rank));
      c.axis = axis;
      const int numOutputs = wiredOutputs;
      if (numOutputs < 1 || numOutputs != inShape[static_cast<size_t>(axis)])
        return reject("unstacks into " + std::to_string(numOutputs) + " outputs for an axis of extent " +
                      std::to_string(inShape[static_cast<size_t>(axis)]));
      c.outSlots.clear();
      for (int o = 0; o < numOutputs; o++) {
        const int oSlot = wiredInputs + o;
        c.outSlots.push_back(oSlot);
        const std::vector<LongType>& oShape = slot.outputs[static_cast<size_t>(o)].shape;
        if (static_cast<int>(oShape.size()) != rank - 1)
          return reject("has an output rank that is not the input rank minus one");
        size_t oi = 0;
        for (int d = 0; d < rank; d++) {
          if (d == axis) continue;
          if (oShape[oi] != inShape[static_cast<size_t>(d)])
            return reject("has an output that differs from its input off the unstacked axis");
          oi++;
        }
      }
      c.chunkExtents.assign(static_cast<size_t>(numOutputs), 1);
      return c;
    }

    // ── TILE ──────────────────────────────────────────────────────────────
    // Native shape inference already resolves repeats (iArgs or a shape-control
    // tensor). The resulting extent ratios are sufficient for modulo coordinates.
    case LayoutExpansion::TILE: {
      if (wiredInputs < 1) return reject("needs an input");
      const int dataSrc = 0;
      std::vector<LongType> inShape;
      DataType inType;
      if (!resolveOperand(dataSrc, inShape, inType)) return reject("the input has no shape");
      c.dataSrcs = {dataSrc};
      c.inputShapes = {inShape};
      c.inputType = inType;
      if (inShape.size() != c.outputShape.size()) return reject("changes rank");
      c.multiples.assign(inShape.size(), 0);
      for (size_t d = 0; d < inShape.size(); d++) {
        if (inShape[d] < 1 || c.outputShape[d] % inShape[d] != 0)
          return reject("has an output extent that is not a multiple of the input extent on axis " +
                        std::to_string(d));
        c.multiples[d] = c.outputShape[d] / inShape[d];
      }
      return c;
    }

    // ── REPEAT ────────────────────────────────────────────────────────────
    // Counts are either leading iArgs or a shape-value tensor; axis is the last iArg.
    // All lanes use the same floor-division / cumulative-threshold index program.
    case LayoutExpansion::REPEAT: {
      const bool tensorCounts = wiredInputs == 2;
      if (wiredInputs != 1 && !tensorCounts) return reject("needs one or two inputs");
      if (tensorCounts ? numIArgs != 1 : numIArgs < 2) return reject("has invalid counts/axis iArgs");
      const int dataSrc = 0;
      std::vector<LongType> inShape;
      DataType inType;
      if (!resolveOperand(dataSrc, inShape, inType)) return reject("the input has no shape");
      c.dataSrcs = {dataSrc};
      c.inputShapes = {inShape};
      c.inputType = inType;
      const int rank = static_cast<int>(inShape.size());
      std::vector<LongType> repeats;
      if (tensorCounts) {
        const SlotOperand* counts = fixedValueInput(1);
        if (!counts || counts->shape.size() > 1 || !readFixedValues(1, repeats))
          return reject("counts must be a resolved integer scalar or vector shape-value source");
      } else {
        repeats.assign(iArgs, iArgs + numIArgs - 1);
      }
      LongType axis = iArgs[numIArgs - 1];
      if (axis < 0) axis += rank;
      if (axis < 0 || axis >= rank) return reject("has an axis outside input rank " + std::to_string(rank));
      if (repeats.empty()) return reject("has no repeat counts");
      if (repeats.size() != 1 && static_cast<LongType>(repeats.size()) != inShape[static_cast<size_t>(axis)])
        return reject("repeats vector size " + std::to_string(repeats.size()) +
                      " is neither 1 nor the input's extent " + std::to_string(inShape[static_cast<size_t>(axis)]) +
                      " on the repeat axis (repeat.cpp's own REQUIRE_TRUE)");
      for (LongType r : repeats) {
        if (r < 0) return reject("has a negative repeats entry");
      }
      c.axis = static_cast<int>(axis);
      c.repeats = repeats;
      // Cross-check against the already-resolved output shape: every axis
      // off `axis` is unchanged; on `axis` the output extent is the sum of
      // repeats (uniform case: inExtent * repeats[0]).
      if (static_cast<int>(c.outputShape.size()) != rank) return reject("changes rank");
      LongType expectedAxisExtent = 0;
      if (repeats.size() == 1) {
        expectedAxisExtent = inShape[static_cast<size_t>(axis)] * repeats[0];
      } else {
        for (LongType r : repeats) expectedAxisExtent += r;
      }
      for (int d = 0; d < rank; d++) {
        const LongType expected = d == axis ? expectedAxisExtent : inShape[static_cast<size_t>(d)];
        if (c.outputShape[static_cast<size_t>(d)] != expected)
          return reject("output extent on axis " + std::to_string(d) +
                        " does not match repeat.cpp's own shape fn: input=" +
                        std::to_string(inShape[static_cast<size_t>(d)]) + " actual=" +
                        std::to_string(c.outputShape[static_cast<size_t>(d)]) + " expected=" +
                        std::to_string(expected) + " repeatAxis=" + std::to_string(axis) +
                        " countEntries=" + std::to_string(repeats.size()) +
                        " repeatedExtent=" + std::to_string(expectedAxisExtent));
      }
      return c;
    }

    // ── SLICE (covers both "slice" and "strided_slice") ──────────────────
    // Ported from TritonIRBuilder_internal.h:162-261 (resolveStridedSliceParams),
    // itself ported from generic/tensor/slice.cpp and
    // generic/tensor/strided_slice.cpp directly.
    case LayoutExpansion::SLICE: {
      // SLICE lowers the forward gather only: output[o] = input0[begin + o * stride]
      // (LayoutIndexTemplates.h reads operand 0). A gradient row names its data
      // input (layoutDataInput 1: strided_slice_bp, slice_bp) because native zeroes
      // an x-shaped output and scatters gradO into the selected window
      // (strided_slice.cpp strided_slice_bp, slice.cpp slice_bp); that is not this
      // gather. An identity window passed every shape check below, so
      // strided_slice_bp was admitted with a program that copied x where native
      // writes gradO -- a wrong answer on every lane -- while slice_bp declined only
      // because its gradO was misread as the begin tensor.
      // Both gradient rows now declare sliceWindowScatter and are described as the slice-window MAP
      // (RowDispatchSelect.cpp restateSliceWindow): the dispatcher routes them there before the LAYOUT family, so they
      // never reach this gather. Any other gradient row that names a data input is still not this program.
      if (row->layoutDataInput != 0)
        return reject("SLICE lowers the forward gather from operand 0; a gradient row's zero-fill scatter of its "
                      "data input into the window is not this program");
      if (!setData(0)) return reject("slice data is unavailable");
      const auto inShape = c.inputShapes[0];
      const int rank = static_cast<int>(inShape.size());
      if (rank <= 0) return reject("has a scalar input");
      std::vector<LongType> begins, ends, strides;
      c.sliceOutputAxis.resize(rank);
      for (int d = 0; d < rank; ++d) c.sliceOutputAxis[d] = d;

      if (row->layoutSliceArgs == LayoutSliceArgs::MASKED_BEGIN_END_STRIDE) {
#if NOT_EXCLUDED(OP_strided_slice)
        if (numIArgs < 5) return reject("strided_slice needs its five masks");
        if (numIArgs > 5) {
          const int n = (numIArgs - 5) / 3;
          if ((numIArgs - 5) % 3) return reject("malformed strided_slice payload");
          begins.assign(iArgs + 5, iArgs + 5 + n);
          ends.assign(iArgs + 5 + n, iArgs + 5 + 2 * n);
          strides.assign(iArgs + 5 + 2 * n, iArgs + numIArgs);
        } else {
          if (!readFixedValues(1, begins) || !readFixedValues(2, ends) || begins.size() != ends.size())
            return reject("slice begin/end controls are unavailable or differ in length");
          if (wiredInputs > 3) {
            if (!readFixedValues(3, strides) || strides.size() != begins.size())
              return reject("slice stride control is unavailable or has a different length");
          } else strides.assign(begins.size(), 1);
        }
        std::vector<LongType> dense, finalShape, gather, mutableShape = inShape;
        bool identity, simple, dim0;
        if (!ops::_preprocess_strided_slice(&dense, &finalShape, mutableShape, begins, ends, strides,
                static_cast<int>(iArgs[0]), static_cast<int>(iArgs[1]),
                static_cast<int>(iArgs[2]), static_cast<int>(iArgs[3]),
                static_cast<int>(iArgs[4]), &identity, &simple, &dim0, &gather) ||
            dense.size() != 3 * inShape.size() || finalShape != c.outputShape)
          return reject("native strided_slice preprocessing disagrees with resolved output");
        c.viewResult = !dense.empty();  // native strided_slice returns when output shares the input buffer
        begins.resize(rank); ends.resize(rank); strides.resize(rank);
        c.sliceOutputAxis.assign(rank, -1);
        int outAxis = 0;
        for (LongType d : gather) {
          if (d == ops::kShrinkAxisGatherIndex) continue;
          if (d >= 0 && d < rank) c.sliceOutputAxis[d] = outAxis;
          ++outAxis;  // a new axis consumes an output dimension but no input dimension
        }
        for (int d = 0; d < rank; ++d) {
          begins[d] = dense[3 * d]; ends[d] = dense[3 * d + 1]; strides[d] = dense[3 * d + 2];
        }
#else
        return reject("strided_slice is excluded from this artifact");
#endif
      } else if (row->layoutSliceArgs == LayoutSliceArgs::BEGIN_SIZE) {
        std::vector<LongType> sizes;
        bool sizesHeld = true;
        if (wiredInputs > 1) {
          // The begin tensor's values when they are fixed for the artifact (a constant, or a
          // keyed control describeSlot read on the host); otherwise a runtime index operand
          // (sliceBeginInput). An in-plan control is described without values during segment
          // admission, and its values change call to call (LFM2's last-token begin), so it is
          // read per execution like roll's shifts, never baked.
          // slice.cpp reads begin/size as LongType (including FP8 controls carried as FLOAT32).
          auto readSliceControlValues = [&](int ordinal, std::vector<LongType>& values) {
            const SlotOperand* operand = fixedValueInput(ordinal);
            if (!operand) return false;
            const DataType dt = operandLiveType(*operand);
            if (!DataTypeUtils::isZ(dt) && !DataTypeUtils::isR(dt)) return false;
            values.clear();
            for (double value : operand->values) values.push_back(static_cast<LongType>(value));
            return true;
          };
          if (!readSliceControlValues(1, begins)) {
            c.sliceBeginInput = static_cast<int>(c.dataSrcs.size());
            if (!setData(1)) return reject("slice begin tensor is unavailable");
            if (!DataTypeUtils::isZ(c.runtimeInputTypes.back())) return reject("slice begin tensor is not integral");
            LongType count = 1;
            for (LongType extent : c.inputShapes.back()) count *= extent;
            if (count != rank) return reject("slice begin tensor does not hold one begin per input axis");
          }
          // The window extents are the resolved output shape whenever size is not held:
          // slice.cpp's shape fn makes each output extent size, or extent - begin for -1.
          sizesHeld = readSliceControlValues(2, sizes);
        } else {
          if (numIArgs != 2 * rank) return reject("slice needs begin and size per input axis");
          begins.assign(iArgs, iArgs + rank);
          sizes.assign(iArgs + rank, iArgs + numIArgs);
        }
        const bool scalar1dShrink = (rank == 1 && c.outputShape.empty());
        if (!scalar1dShrink && static_cast<int>(c.outputShape.size()) != rank)
          return reject("slice output rank differs from its input");
        if (scalar1dShrink) c.sliceOutputAxis[0] = -1;
        if (sizesHeld && sizes.size() != inShape.size()) return reject("slice controls have the wrong rank");
        strides.assign(rank, 1);
        const std::vector<LongType> effectiveOutShape = scalar1dShrink ? std::vector<LongType>{1} : c.outputShape;
        if (c.sliceBeginInput >= 0) {
          for (int d = 0; d < rank; ++d) {
            const LongType extent = effectiveOutShape[static_cast<size_t>(d)];
            if (extent < 0 || extent > inShape[d]) return reject("slice output extent lies outside input");
            if (sizesHeld && sizes[d] != -1 && sizes[d] != extent)
              return reject("slice output disagrees with controls");
          }
        } else {
          if (begins.size() != inShape.size()) return reject("slice controls have the wrong rank");
          if (!sizesHeld) sizes = effectiveOutShape;
          ends.resize(rank);
          std::vector<LongType> expected(rank);
          for (int d = 0; d < rank; ++d) {
            if (sizes[d] == -1) sizes[d] = inShape[d] - begins[d];
            if (begins[d] < 0 || sizes[d] < 0 || begins[d] > inShape[d] - sizes[d])
              return reject("slice interval lies outside input");
            ends[d] = begins[d] + sizes[d]; expected[d] = sizes[d];
          }
          if (expected != effectiveOutShape) return reject("slice output disagrees with controls");
        }
      } else return reject("SLICE row lacks a declared slicing convention");
      c.sliceBegin = begins;
      c.sliceEnd = ends;
      c.sliceStride = strides;
      return c;
    }

    case LayoutExpansion::BROADCAST: {
      // The row's data input (broadcast_to 0, fill 1) numpy-broadcasts into
      // the output; every other input is a shape control. fill wired without
      // its value tensor takes the value from its arguments instead.
      if (row->layoutDataInput >= 0 && row->layoutDataInput < wiredInputs) {
        if (!setData(row->layoutDataInput)) return reject("broadcast data operand is unavailable");
        const auto& shp = c.inputShapes[0];
        LongType len = 1;
        for (LongType dim : shp) len *= dim;
        c.scalarBroadcast = len == 1;
        if (!c.scalarBroadcast) {
          if (shp.size() > c.outputShape.size()) return reject("broadcast source rank exceeds output rank");
          const size_t lead = c.outputShape.size() - shp.size();
          for (size_t d = 0; d < shp.size(); ++d)
            if (shp[d] != 1 && shp[d] != c.outputShape[lead + d])
              return reject("broadcast source does not broadcast into output");
        }
        c.fillValueSrc = c.dataSrcs[0];
      } else if (row->layoutDataInput == 0) {
        return reject("broadcast has no data operand");
      } else if (!slot.tArgs.empty()) {
        c.fillConstant = slot.tArgs[0];
      } else if (numIArgs > 0) {
        c.integerFill = true;
        c.integerFillConstant = iArgs[0];
      } else if (!slot.bArgs.empty()) {
        c.integerFill = true;
        c.integerFillConstant = slot.bArgs[0] != 0 ? 1 : 0;
      } else return reject("fill has no value");
      return c;
    }
    case LayoutExpansion::REVERSE: {
      const bool backward = row->layoutDataInput < 0;
      const int dataOrdinal = backward ? wiredInputs - 1 : row->layoutDataInput;
      if (!setData(dataOrdinal)) return reject("reverse has no data operand");
      // reverse.cpp / reverse_bp: the axes tensor (input 1) wins over the iArgs; an empty list
      // copies. A tensor whose values are fixed (fixedValueInput: a constant source for reverse,
      // whose axes never shape the output) is decoded exactly like the iArg list; any other axes
      // tensor stays a runtime DATA operand that every execution reloads (axesInput).
      std::vector<LongType> requested;
      bool axesFixed = true;
      if (wiredInputs > (backward ? 2 : 1)) {
        if (!readFixedValues(1, requested)) {
          axesFixed = false;
          c.axesInput = static_cast<int>(c.dataSrcs.size());
          if (!setData(1)) return reject("reverse axes tensor is unavailable");
        }
      } else if (numIArgs > 0) {
        requested.assign(iArgs, iArgs + numIArgs);
      }
      if (axesFixed) {
        // shape::checkDimensions: wrap negatives once, then a sorted, deduplicated set in range.
        const int rank = static_cast<int>(c.inputShapes[0].size());
        for (LongType axis : requested) {
          if (axis < 0) axis += rank;
          if (axis < 0 || axis >= rank) return reject("reverse axis is out of range");
          c.axes.push_back(static_cast<int>(axis));
        }
        std::sort(c.axes.begin(), c.axes.end());
        c.axes.erase(std::unique(c.axes.begin(), c.axes.end()), c.axes.end());
      }
      if (c.inputShapes[0] != c.outputShape) return reject("reverse changes shape");
      return c;
    }
    case LayoutExpansion::ROLL: {
      if (!setData(0)) return reject("roll has no data operand");
      if (c.inputShapes[0] != c.outputShape) return reject("roll changes shape");
      const int rank = static_cast<int>(c.outputShape.size());
      // roll.cpp: tensor shifts (input 1) and optional tensor axes (input 2) win over the iArgs
      // {shift, axes...}; without an axes tensor a tensor shift must hold one value and rolls the
      // flattened array. Shifts/axes whose values are fixed -- the iArgs, or tensors that are
      // all fixed (fixedValueInput: constant sources) -- are decoded here and normalized once;
      // otherwise both tensors stay runtime DATA operands every execution reloads.
      std::vector<LongType> shiftValues, axisValues;
      if (wiredInputs > 1) {
        const bool tensorAxes = wiredInputs == 3;
        c.rollLinear = !tensorAxes;
        const SlotOperand* shiftsArr = fixedValueInput(1);
        const SlotOperand* axesArr = tensorAxes ? fixedValueInput(2) : nullptr;
        const bool fixed = shiftsArr != nullptr && DataTypeUtils::isZ(operandLiveType(*shiftsArr)) &&
                           (!tensorAxes || (axesArr != nullptr && DataTypeUtils::isZ(operandLiveType(*axesArr))));
        if (!fixed) {
          c.shiftsInput = static_cast<int>(c.dataSrcs.size());
          if (!setData(1)) return reject("roll shifts tensor is unavailable");
          if (tensorAxes) {
            c.axesInput = static_cast<int>(c.dataSrcs.size());
            if (!setData(2)) return reject("roll axes tensor is unavailable");
            auto elements = [](const std::vector<LongType>& shape) {
              LongType n = 1;
              for (LongType d : shape) n *= d;
              return n;
            };
            if (c.inputShapes[c.axesInput].size() != c.inputShapes[c.shiftsInput].size() ||
                elements(c.inputShapes[c.axesInput]) != elements(c.inputShapes[c.shiftsInput]))
              return reject("roll shifts and axes must have the same rank and length");
          }
          LongType shiftsLength = 1;
          for (LongType d : c.inputShapes[c.shiftsInput]) shiftsLength *= d;
          if (c.rollLinear && shiftsLength != 1) return reject("axis-free roll requires one shift value");
          return c;
        }
        if (tensorAxes && (axesArr->shape.size() != shiftsArr->shape.size() ||
                           axesArr->elements() != shiftsArr->elements()))
          return reject("roll shifts and axes must have the same rank and length");
        if (!tensorAxes && shiftsArr->elements() != 1) return reject("axis-free roll requires one shift value");
        for (double value : shiftsArr->values) shiftValues.push_back(static_cast<LongType>(value));
        if (tensorAxes)
          for (double value : axesArr->values) axisValues.push_back(static_cast<LongType>(value));
      } else {
        if (numIArgs < 1) return reject("roll has no shift");
        c.rollLinear = numIArgs == 1;
        shiftValues.assign(c.rollLinear ? 1 : numIArgs - 1, iArgs[0]);
        axisValues.assign(iArgs + 1, iArgs + numIArgs);
      }
      for (LongType axis : axisValues) {
        if (axis < 0) axis += rank;
        if (axis < 0 || axis >= rank) return reject("roll axis is out of range");
        c.axes.push_back(static_cast<int>(axis));  // duplicate axes compose, never deduplicate
      }
      c.shifts = shiftValues;
      for (size_t i = 0; i < c.shifts.size(); ++i) {
        LongType dimension = 1;
        if (c.rollLinear) {
          for (LongType d : c.outputShape) dimension *= d;
        } else dimension = c.outputShape[c.axes[i]];
        c.shifts[i] = dimension <= 1 ? 0 : c.shifts[i] % dimension;
        if (c.shifts[i] < 0) c.shifts[i] += dimension;
      }
      return c;
    }
    case LayoutExpansion::PAD: {
      if (!setData(0) || wiredInputs < 2) return reject("pad needs data and paddings");
      const bool mirror = row->layoutBoundary != LayoutBoundaryRule::CONSTANT;
      // Native mirrorPad (helpers/cpu/pad.cpp, helpers/cuda/pad.cu) only uses the linear 1-axis path for rank <= 1;
      // rank-2 inputs with a unit extent (e.g. [1, 5] with 2D paddings) take the per-dimension path.
      const SlotOperand& padInput = slot.inputs[0];
      const size_t padInputRank = padInput.shape.size();
      c.padLinear = mirror && !padInput.empty() && padInputRank <= 1;
      if (numIArgs < 1) return reject("pad has no mode");
      const LongType mode = iArgs[0];
      if (!mirror && (mode < 0 || mode > 2)) return reject("invalid pad mode");
      c.boundary = mirror ? (mode == 0 ? LayoutBoundaryRule::REFLECT : LayoutBoundaryRule::SYMMETRIC)
                          : static_cast<LayoutBoundaryRule>(mode);
      std::vector<LongType> values;
      if (!readFixedValues(1, values)) return reject("paddings tensor is unavailable");
      const size_t rank = c.inputShapes[0].size();
      const size_t padRank = rank == 0 && mirror ? 1 : rank;
      const bool sharedPair = mirror && slot.inputs[1].shape.size() == 1 && values.size() == 2;
      if ((!sharedPair && values.size() != 2 * padRank) || c.outputShape.size() != padRank)
        return reject("paddings/output ranks do not match input");
      for (size_t d = 0; d < padRank; ++d) {
        const LongType before = values[sharedPair ? 0 : 2 * d];
        const LongType after = values[sharedPair ? 1 : 2 * d + 1];
        const LongType dim = rank == 0 ? 1 : c.inputShapes[0][d];
        if (before < 0 || after < 0 || c.outputShape[d] != dim + before + after)
          return reject("padding extents do not match output: axis=" + std::to_string(d) +
                        " input=" + std::to_string(dim) + " before=" + std::to_string(before) +
                        " after=" + std::to_string(after) + " actual=" +
                        std::to_string(c.outputShape[d]) + " expected=" +
                        std::to_string(dim + before + after) + " boundary=" +
                        std::to_string(static_cast<int>(c.boundary)));
        const LongType limit = dim - (c.boundary == LayoutBoundaryRule::REFLECT ? 1 : 0);
        if (c.boundary != LayoutBoundaryRule::CONSTANT && (before > limit || after > limit))
          return reject("reflection padding exceeds the native boundary");
        c.padAxes.push_back({before, after});
      }
      if (c.boundary == LayoutBoundaryRule::CONSTANT) {
        if (wiredInputs > 2) {
          // pad.cpp: padValue is input 2's element 0, in input 0's dtype (it requires the two
          // dtypes equal). A fill tensor with a fixed value (fixedValueInput: a constant source;
          // pad declares only its paddings as a shape-value input) whose element 0 a double
          // holds exactly is baked into padConstant, the same constant the tArg form bakes, so
          // every lane stores the identical value. Any other fill stays a runtime DATA operand.
          // An integer value at or past 2^53 in magnitude is not held exactly (the descriptor's
          // double rounds it to a magnitude of at least 2^53 too), constantSourceExactScalar's rule.
          const SlotOperand* fill = fixedValueInput(2);
          const DataType fillType = fill != nullptr ? operandLiveType(*fill) : DataType::UNKNOWN;
          const bool exact = fill != nullptr && !fill->empty() &&
                             (fillType == DataType::BOOL || DataTypeUtils::isR(fillType) ||
                              (DataTypeUtils::isZ(fillType) && std::fabs(fill->values[0]) < 9007199254740992.0));
          if (exact && fillType == c.inputType) {
            c.padConstant = fill->values[0];
          } else {
            c.padValueInput = static_cast<int>(c.dataSrcs.size());
            if (!setData(2)) return reject("pad value is unavailable");
            c.padValueSrc = c.dataSrcs.back();  // runtime DATA, never read/baked here
          }
        } else if (!slot.tArgs.empty()) c.padConstant = slot.tArgs[0];
      }
      return c;
    }
    case LayoutExpansion::BAND_MASK: {
      c.bandGradient = row->layoutDataInput > 0;
      c.triangular = row->layoutUpperTriangle;
      if (c.bandGradient && wiredInputs != 2) return reject("triu_bp needs input and gradO");
      if (!setData(c.bandGradient ? 1 : 0)) return reject("band mask has no data operand");
      c.bandScalarZero = c.bandGradient && c.outputShape.empty();
      c.bandScalarData = c.bandGradient && c.inputShapes[0].empty();
      if (c.bandScalarZero) return c;
      if (c.outputShape.size() < 2 && !c.bandGradient) return reject("band mask output rank is below two");
      if (c.bandGradient && !c.bandScalarData && c.inputShapes[0] != c.outputShape)
        return reject("triu_bp gradient must be scalar or have the output shape");
      // matrix_band_part.cpp copies one element type T.
      if (!c.triangular && c.outputType != c.inputType)
        return reject("matrix_band_part: output data type should match input data type");
      if (c.triangular) c.bandLower = numIArgs > 0 ? static_cast<int>(iArgs[0]) : 0;
      else if (wiredInputs == 3) {
        c.bandLowerInput = static_cast<int>(c.dataSrcs.size());
        if (!setData(1)) return reject("lower band tensor unavailable");
        c.bandUpperInput = static_cast<int>(c.dataSrcs.size());
        if (!setData(2)) return reject("upper band tensor unavailable");
        if (!c.inputShapes[c.bandLowerInput].empty() || !c.inputShapes[c.bandUpperInput].empty())
          return reject("matrix_band_part: min and max should be scalars");
        // The bound VALUES are runtime operands (read every execution, never baked --
        // same reason reverse/roll's axis/shift tensors stay out of dataSrcs' baked
        // fields), so matrix_band_part.cpp's own REQUIRE_TRUEs cannot be evaluated here.
        // ADR-0145: describe the check once, lower before upper exactly like the static
        // branch below and matrix_band_part.cpp's own REQUIRE_TRUE order, so every lane
        // that reads the bound raises the identical native message instead of
        // re-deriving this text.
        // TF's rule: a non-negative bound may equal its extent, so the guard's exclusive limit (value < limit) is the
        // extent + 1.
        const LongType rows = c.outputShape[c.outputShape.size() - 2];
        const LongType columns = c.outputShape.back();
        c.runtimeGuards.push_back({c.bandLowerInput, rows + 1, "matrix_band_part: lower diagonal count ",
                                   " should be negative (keep all) or at most " + std::to_string(rows) + ".",
                                   KERNEL_STATUS_MATRIX_BAND_LOWER});
        c.runtimeGuards.push_back({c.bandUpperInput, columns + 1, "matrix_band_part: upper diagonal count ",
                                   " should be negative (keep all) or at most " + std::to_string(columns) + ".",
                                   KERNEL_STATUS_MATRIX_BAND_UPPER});
      } else {
        if (wiredInputs != 1 || numIArgs != 2) return reject("band mask needs lower and upper bounds");
        c.bandLower = iArgs[0];
        c.bandUpper = iArgs[1];
        // matrix_band_part.cpp's REQUIRE_TRUEs, lower bound first: a negative
        // bound keeps that side, a non-negative one must be at most its extent
        // (TF's rule; equal to the extent keeps that whole side).
        const LongType rows = c.outputShape[c.outputShape.size() - 2];
        const LongType columns = c.outputShape.back();
        if (c.bandLower >= 0 && c.bandLower > rows)
          return reject("matrix_band_part: lower diagonal count " + std::to_string(c.bandLower) +
                        " should be negative (keep all) or at most " + std::to_string(rows) + ".");
        if (c.bandUpper >= 0 && c.bandUpper > columns)
          return reject("matrix_band_part: upper diagonal count " + std::to_string(c.bandUpper) +
                        " should be negative (keep all) or at most " + std::to_string(columns) + ".");
        // Every negative bound keeps its whole side (bandLayoutKeep tests only
        // the sign), so -1 is the canonical form: index arithmetic stays inside
        // the matrix extents on lanes with 32-bit indices.
        if (c.bandLower < 0) c.bandLower = -1;
        if (c.bandUpper < 0) c.bandUpper = -1;
      }
      return c;
    }
    case LayoutExpansion::WINDOW: {
      if (!setData(0) || numIArgs < 1) return reject("window needs data and a size");
      c.windowUnpart = row->layoutWindowUnpartition;
      c.windowSize = iArgs[0];
      const auto& image = c.windowUnpart ? c.outputShape : c.inputShapes[0];
      const auto& windows = c.windowUnpart ? c.inputShapes[0] : c.outputShape;
      const LongType w = c.windowSize;
      if (image.size() != 4 || windows.size() != 4 || w <= 0 || image[1] % w || image[2] % w ||
          windows != std::vector<LongType>{image[0] * (image[1] / w) * (image[2] / w), w, w, image[3]})
        return reject("window shapes do not match native partition contract");
      return c;
    }
    case LayoutExpansion::NONE:
      break;
  }
  return reject("an unrecognized layoutExpansion value");
}

std::string layoutRuntimeGuardMessage(const LayoutRuntimeGuard& guard, LongType value) {
  return guard.messagePrefix + std::to_string(value) + guard.messageSuffix;
}

}  // namespace kernelspec
}  // namespace sd
