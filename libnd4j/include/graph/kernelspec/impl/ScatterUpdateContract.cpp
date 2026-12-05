/* SPDX-License-Identifier: Apache-2.0 */
#include <graph/kernelspec/ScatterUpdateContract.h>

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/SlotDescriptor.h>

#include <algorithm>
#include <numeric>

namespace sd {
namespace kernelspec {

bool isScatterUpdateTadRow(const KernelSpec* row) {
  return row != nullptr && row->category == KernelCategory::DATA_MOVEMENT &&
         row->sourceCoordKind == SourceCoordKind::INDIRECT &&
         row->indexMovement.direction == IndexDirection::SCATTER && row->indexMovement.tadIArgs;
}

namespace {

// The TAD pack ConstantTadHelper resolves for `dims` over an array with extents `shape` and element
// strides `stride`, derived from those vectors alone. The TAD is the sub-array over the axes `dims`
// names, kept in ascending axis order with each axis's stride; `offsets` walks the remaining axes in
// C order. A rank-0 array, an empty `dims`, or a single -1 / SD_MAX_INT sentinel names every axis,
// so the TAD is the whole array. False when an axis is out of range or an extent is zero.
struct TadLayout {
  std::vector<int64_t> shape;
  std::vector<int64_t> stride;
  std::vector<int64_t> offsets;  // one entry per TAD
  int64_t length = 0;            // elements per TAD
};

bool tadLayoutOf(const std::vector<int64_t>& shape, const std::vector<int64_t>& stride,
                 const std::vector<int64_t>& dims, TadLayout& out) {
  const int64_t rank = static_cast<int64_t>(shape.size());
  for (const int64_t extent : shape)
    if (extent == 0) return false;
  const bool wholeArray =
      rank == 0 || dims.empty() || (dims.size() == 1 && (dims[0] == -1 || dims[0] == SD_MAX_INT));
  std::vector<bool> inTad(static_cast<size_t>(rank), wholeArray);
  if (!wholeArray) {
    for (const int64_t dim : dims) {
      const int64_t axis = dim < 0 ? dim + rank : dim;
      if (axis < 0 || axis >= rank) return false;
      inTad[static_cast<size_t>(axis)] = true;
    }
  }
  std::vector<int64_t> outerShape;
  std::vector<int64_t> outerStride;
  out.shape.clear();
  out.stride.clear();
  out.length = 1;
  for (int64_t axis = 0; axis < rank; ++axis) {
    const size_t a = static_cast<size_t>(axis);
    if (inTad[a]) {
      out.shape.push_back(shape[a]);
      out.stride.push_back(stride[a]);
      out.length *= shape[a];
    } else {
      outerShape.push_back(shape[a]);
      outerStride.push_back(stride[a]);
    }
  }
  int64_t numTads = 1;
  for (const int64_t extent : outerShape) numTads *= extent;
  out.offsets.assign(static_cast<size_t>(numTads), 0);
  for (int64_t t = 0; t < numTads; ++t) {
    int64_t rest = t;
    int64_t offset = 0;
    for (size_t d = outerShape.size(); d-- > 0;) {
      offset += (rest % outerShape[d]) * outerStride[d];
      rest /= outerShape[d];
    }
    out.offsets[static_cast<size_t>(t)] = offset;
  }
  return true;
}

}  // namespace

ScatterUpdateTadFold describeScatterUpdateTadFold(const SlotDescriptor& slot) {
  ScatterUpdateTadFold out;
  const KernelSpec* row = slotRow(slot);
  if (!isScatterUpdateTadRow(row)) {
    out.reason = "not the IArgs-encoded TAD scatter_update row";
    return out;
  }
  if (slot.inputs.size() < 2 || slot.outputs.empty()) {
    out.reason = "scatter_update needs its operand/updates inputs and one output bound";
    return out;
  }
  const SlotOperand& operand = slot.inputs[0];
  const SlotOperand& updates = slot.inputs[1];
  const SlotOperand& output = slot.outputs[0];
  // Equal rank and extents; two empty arrays match whatever their extents.
  const bool sameShape = operand.shape.size() == output.shape.size() &&
                         ((operand.empty() && output.empty()) || operand.shape == output.shape);
  if (!sameShape || operandLiveType(output) != operandLiveType(operand)) {
    out.reason = "scatter_update output must share the operand's dtype and shape";
    return out;
  }
  out.dtype = operandLiveType(operand);
  // Native's own scatterUpdateAndSimple.cpp
  // instantiates scatterUpdateTads via BUILD_SINGLE_SELECTOR(..., SD_COMMON_TYPES) -- bool plus every
  // integer and floating storage type, SD_COMMON_TYPES_L = TTYPE_BOOL SD_NUMERIC_TYPES_L (types.h).
  // The only dtype family native's loop never instantiates is string/UTF8, so that is the only
  // decline left here. The fold runs through the central dispatcher (SCATTER_UPDATE), so a lane
  // admits it only when its ExprLaneTable translates the fold's integer (and bool, carried through
  // the same integer arithmetic ops) primitives as well as the float ones; otherwise it runs native.
  if (DataTypeUtils::isS(out.dtype)) {
    out.reason = "string/UTF8 storage dtype has no native scatter_update arithmetic to replicate";
    return out;
  }
  if (updates.empty()) {
    out.noOpFold = true;
    return out;  // native: z = operand, nothing further to validate or fold.
  }
  if (operandLiveType(updates) != out.dtype) {
    out.reason = "scatter_update updates must share the operand's dtype";
    return out;
  }
  const LongType numArgs = static_cast<LongType>(slot.iArgs.size());
  if (numArgs < 2) {
    out.reason = "scatter_update IArgs need an opcode and a TAD dimension count";
    return out;
  }
  const LongType opCode = slot.iArgs[0];
  const LongType numOfDims = slot.iArgs[1];
  if (numOfDims < 0 || numOfDims > numArgs - 3) {
    out.reason = "scatter_update IArgs do not hold the declared TAD dimensions and the index count";
    return out;
  }
  const std::vector<int64_t> tadDimensions(slot.iArgs.begin() + 2, slot.iArgs.begin() + 2 + numOfDims);
  const LongType numOfInd = slot.iArgs[2 + numOfDims];
  if (output.empty()) {
    out.reason = "scatter_update operand is empty, so it has no sub-arrays to fold into";
    return out;
  }
  // Resolved against OUTPUT's shape: the native helper folds directly into the already-seeded
  // output buffer, so the TAD pack must walk output's own strides, not the operand's.
  TadLayout packX;
  TadLayout packY;
  if (!tadLayoutOf(output.shape, output.strides, tadDimensions, packX) ||
      !tadLayoutOf(updates.shape, updates.strides, tadDimensions, packY)) {
    out.reason = "scatter_update TAD dimensions do not resolve against the operand/updates rank";
    return out;
  }
  if (numOfInd <= 0) {
    out.noOpFold = true;
    return out;  // native: nothing declared to fold.
  }
  if (numOfInd > numArgs - 3 - numOfDims) {
    out.reason = "scatter_update IArgs hold fewer indices than declared";
    return out;
  }
  if (static_cast<LongType>(packY.offsets.size()) < numOfInd) {
    out.reason = "scatter_update updates have fewer sub-arrays than indices";
    return out;
  }
  const LongType* rawIndices = slot.iArgs.data() + 3 + numOfDims;
  const LongType xTads = static_cast<LongType>(packX.offsets.size());
  for (LongType e = 0; e < numOfInd; e++) {
    if (rawIndices[e] < 0 || rawIndices[e] >= xTads) {
      out.reason = "scatter_update index is outside the operand's sub-array range";
      return out;
    }
  }
  if (opCode < 0 || opCode > 6 || packX.length != packY.length) {
    out.noOpFold = true;  // native: unknown opcode or TAD-length mismatch silently skips the fold.
    return out;
  }
  out.opCode = opCode;
  out.xRank = static_cast<int>(packX.shape.size());
  out.yRank = static_cast<int>(packY.shape.size());
  out.xShape = packX.shape;
  out.xStride = packX.stride;
  out.yShape = packY.shape;
  out.yStride = packY.stride;
  out.tadLength = packX.length;
  out.xTadOffsets = packX.offsets;
  out.yTadOffsets = packY.offsets;

  // Row-major-contiguous within-TAD walk: stride[last] == 1 and stride[d] == stride[d+1]*shape[d+1]
  // for every d. Checked directly against the resolved strides (never ews()/elementWiseStride,
  // which is invalid for the TAD-sliced shapeInfo this is), so it is correct for any operand
  // ordering/view that ConstantTadHelper resolved into xShape/xStride and yShape/yStride.
  auto isRowMajorContiguous = [](const std::vector<int64_t>& shape, const std::vector<int64_t>& stride) -> bool {
    if (shape.empty()) return true;
    int64_t expected = 1;
    for (int d = static_cast<int>(shape.size()) - 1; d >= 0; d--) {
      if (shape[d] != 1 && stride[d] != expected) return false;
      expected *= shape[d];
    }
    return true;
  };
  out.contiguousFold = isRowMajorContiguous(out.xShape, out.xStride) && isRowMajorContiguous(out.yShape, out.yStride);

  // Stable grouping by target: ascending entry-position order within each group, exactly
  // scatterUpdateAndSimple.cpp's scatterUpdate() ordering.
  out.order.resize(static_cast<size_t>(numOfInd));
  std::iota(out.order.begin(), out.order.end(), static_cast<int64_t>(0));
  std::stable_sort(out.order.begin(), out.order.end(), [rawIndices](int64_t a, int64_t b) {
    return rawIndices[a] < rawIndices[b];
  });
  out.groupStarts.push_back(0);
  for (int64_t p = 1; p < numOfInd; p++)
    if (rawIndices[out.order[static_cast<size_t>(p)]] != rawIndices[out.order[static_cast<size_t>(p - 1)]])
      out.groupStarts.push_back(p);
  out.groupStarts.push_back(numOfInd);
  const size_t numGroups = out.groupStarts.size() - 1;
  out.groupTargetTad.resize(numGroups);
  for (size_t g = 0; g < numGroups; g++)
    out.groupTargetTad[g] = rawIndices[out.order[static_cast<size_t>(out.groupStarts[g])]];
  // Generic plan-owned scratch request (kernelspec::ContractScratchRequest). One flat int64
  // table: numGroups group-base offsets + (numGroups+1) group-entry-offset prefixes (reused
  // directly from groupStarts) + numOfInd per-entry update-base offsets -- see the lane-side
  // consumer (TritonIRBuilder_module.cpp's scatter_update TAD_IARGS recognition block) for the
  // exact layout this sizes. Only slotCount/dtype are set here (describe-time knowledge);
  // elementsPerSlot is left 0 for the lane to fill in once it builds the table, same idiom as
  // DenseRecurrenceContract.cpp's population of this same field.
  out.scratchRequest.slotCount = (numGroups > 0) ? 1 : 0;
  out.scratchRequest.dtype = DataType::INT64;
  return out;
}

}  // namespace kernelspec
}  // namespace sd
