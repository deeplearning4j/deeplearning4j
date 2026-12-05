/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 * This program is made available under the Apache License, Version 2.0.
 ******************************************************************************/
#ifndef LIBND4J_KERNELSPEC_INDEXREADPROGRAM_H
#define LIBND4J_KERNELSPEC_INDEXREADPROGRAM_H
#include <array/DataTypeUtils.h>
#include <graph/kernelspec/IndexMovement.h>
#include <graph/kernelspec/KernelSpec.h>
#include <algorithm>
#include <optional>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {
// Resolved geometry of a row's index read: which inputs are the table and the
// ids, and the axis or tuple addressing the row declares. planKernelExprMap
// (KernelExprEmitter.cpp) decodes a slot through it into the one index-read
// program every lane runs (KernelExprIndexRead, MapTemplates.h); no lane reads
// it. No operation identity or arity-based recipe selects semantics.
struct IndexReadProgram {
  std::string reason;
  IndexMovementBinding binding;
  std::vector<LongType> tableShape, indexShape, outputShape;
  // The index operand's own shape (empty for literal ids). The id at
  // index-space coordinate `at` (over indexShape) is the index operand's
  // element at the C-order position of `at`. The two shapes are equal except
  // on a countIArg row, whose index space is [count].
  std::vector<LongType> indexOperandShape;
  DataType outputType = DataType::UNKNOWN;
  int axis = 0;
  int tupleDepth = 0;
  bool zeroFill = false;
  // The row's IndexMovement::clampOutOfRange: an out-of-range id reads the
  // nearest slice. Otherwise it reads a zero slice (ADR 0128).
  bool clampOutOfRange = false;
  bool literalIndicesPresent = false;
  std::vector<LongType> literalIndices;
  bool supported() const { return reason.empty(); }
};

// Whether a slot of the program asked its indices to be checked (checkIndices,
// bArg 0): the axis form checks unless the slot says otherwise, the tuple form
// only when asked. A zero-fill or clamped row keeps its own out-of-range
// policy and never checks. The one rule the region mapping and the shared
// index-read program both read.
inline bool indexReadChecksIndices(const IndexReadProgram& p, bool slotHasCheckArg, bool slotCheckArg) {
  if (p.zeroFill || p.clampOutOfRange) return false;
  return slotHasCheckArg ? slotCheckArg : p.tupleDepth == 0;
}

// The output shape the program's addressing form implies (axis form:
// table[:axis] + indices + table[axis+1:]; tuple form: indices[:-1] +
// table[tupleDepth:]), or nullopt when the axis or tuple depth does not address
// the table.
inline std::optional<std::vector<LongType>> indexReadOutputShape(const IndexReadProgram& p) {
  std::vector<LongType> expected;
  if (p.tupleDepth > 0) {
    if (p.indexShape.empty() || p.indexShape.back() != p.tupleDepth ||
        p.tupleDepth > static_cast<int>(p.tableShape.size()))
      return std::nullopt;
    expected.assign(p.indexShape.begin(), p.indexShape.end() - 1);
    expected.insert(expected.end(), p.tableShape.begin() + p.tupleDepth, p.tableShape.end());
  } else {
    if (p.axis < 0 || p.axis >= static_cast<int>(p.tableShape.size())) return std::nullopt;
    expected.assign(p.tableShape.begin(), p.tableShape.begin() + p.axis);
    expected.insert(expected.end(), p.indexShape.begin(), p.indexShape.end());
    expected.insert(expected.end(), p.tableShape.begin() + p.axis + 1, p.tableShape.end());
  }
  return expected;
}

// Whether a slot of `row` with `numInputs` tensor inputs names its axis by an
// axis tensor (gather's input 2) rather than an iArg.
inline bool indexReadHasAxisTensor(const KernelSpec* row, int numInputs) {
  return row != nullptr && row->indexMovement.axis < 0 && row->indexMovement.indexDepth == 0 &&
         row->indexMovement.tadDimensionIArg < 0 && !row->indexMovement.stackedDataInputs && numInputs > 2;
}

inline IndexReadProgram describeIndexReadProgram(
    const KernelSpec* row, const std::vector<std::vector<LongType>>& shapes,
    const std::vector<DataType>& types, const std::vector<LongType>& outputShape,
    DataType outputType, const LongType* iArgs, int numIArgs,
    bool hasAxisTensor = false, std::optional<LongType> shapeAxis = {}) {
  IndexReadProgram p;
  auto reject = [&](const std::string& why) { p.reason = why; return p; };
  if (!row || row->sourceCoordKind != SourceCoordKind::INDIRECT ||
      row->indexMovement.direction != IndexDirection::GATHER)
    return reject("row has no index-read primitive");
  if (shapes.size() != types.size()) return reject("index-read shape/type arities differ");
  p.binding = bindIndexMovement(row->indexMovement, static_cast<int>(shapes.size()));
  if (!p.binding.supported()) return reject(p.binding.reason);
  const auto& movement = p.binding.movement;
  if (movement.indexOperand < 0 || p.binding.dataInputs.empty())
    return reject("index-read data or index operand is missing");
  if (movement.indexOperand >= static_cast<int>(shapes.size())) {
    // Optional index tensor: the single-axis primitive's argument vector is
    // [axis, index...]. One literal index is a scalar, not a length-one vector
    // (the native shape rule removes the addressed axis in that case).
    if (movement.axis >= 0 || movement.indexDepth > 0 || movement.tadDimensionIArg >= 0 ||
        movement.countIArg >= 0 || !iArgs || numIArgs < 2)
      return reject("index-read has neither an index tensor nor literal indices");
    p.literalIndicesPresent = true;
    p.literalIndices.assign(iArgs+1,iArgs+numIArgs);
  } else if (!DataTypeUtils::isZ(types[movement.indexOperand])) return reject("index-read indices must be integral");
  const int first = p.binding.dataInputs[0];
  if (first < 0 || first >= static_cast<int>(shapes.size())) return reject("index-read data ordinal is invalid");
  p.tableShape = shapes[first];
  for (int ordinal : p.binding.dataInputs) {
    if (ordinal < 0 || ordinal >= static_cast<int>(shapes.size()) || shapes[ordinal] != p.tableShape ||
        types[ordinal] != types[first]) return reject("stacked index-read tables must have equal shapes and dtypes");
  }
  if (p.binding.stackData) p.tableShape.insert(p.tableShape.begin(),p.binding.dataInputs.size());
  if (p.tableShape.empty()) return reject("index-read table has no addressable axis");
  if (outputType != types[first]) return reject("index-read output dtype differs from its table");
  p.outputType = outputType;
  p.indexShape = p.literalIndicesPresent ? (p.literalIndices.size()==1 ? std::vector<LongType>{} :
      std::vector<LongType>{static_cast<LongType>(p.literalIndices.size())}) : shapes[movement.indexOperand];
  p.outputShape = outputShape;
  p.zeroFill = movement.zeroFillOutOfRange;
  p.clampOutOfRange = movement.clampOutOfRange;
  if (!p.literalIndicesPresent) p.indexOperandShape = p.indexShape;
  if (movement.countIArg >= 0) {
    // Only the leading `count` ids (C order over the index operand) are read:
    // the index space is [count].
    if (movement.indexDepth > 0 || !iArgs || numIArgs <= movement.countIArg)
      return reject("index-read id count argument is missing");
    const LongType count = iArgs[movement.countIArg];
    LongType stored = 1;
    for (LongType extent : p.indexOperandShape) stored *= extent;
    if (count < 0 || count > stored) return reject("index-read id count exceeds the index operand");
    p.indexShape = {count};
  }
  if (movement.indexDepth > 0) {
    if (p.indexShape.empty()) return reject("tuple indices require a trailing coordinate dimension");
    if (p.indexShape.back() < 1 || p.indexShape.back() > static_cast<LongType>(p.tableShape.size()))
      return reject("index tuple depth exceeds the table rank");
    p.tupleDepth = static_cast<int>(p.indexShape.back());
  } else if (movement.tadDimensionIArg >= 0) {
    // Ids select whole TADs along iArg(tadDimensionIArg): the addressed axis
    // is the table's other axis (rank 1: the only one).
    if (!iArgs || numIArgs <= movement.tadDimensionIArg)
      return reject("index-read TAD dimension argument is missing");
    const LongType dimension = iArgs[movement.tadDimensionIArg];
    if (p.binding.stackData || p.tableShape.size() > 2 || dimension < 0 ||
        dimension >= static_cast<LongType>(p.tableShape.size()))
      return reject("index-read TAD dimension does not address a rank-1 or rank-2 table");
    p.axis = p.tableShape.size() == 1 ? 0 : static_cast<int>(1 - dimension);
  } else {
    LongType axis = movement.axis;
    if (axis < 0) {
      if (hasAxisTensor) {
        if (!shapeAxis) return reject("index-read axis tensor has no resolved shape-control value");
        axis = *shapeAxis;
      } else axis = iArgs && numIArgs>0 ? iArgs[0] : 0;
    }
    if (axis < 0) axis += p.tableShape.size();
    if (axis < 0 || axis >= static_cast<LongType>(p.tableShape.size()))
      return reject("index-read axis is outside the table rank");
    p.axis = static_cast<int>(axis);
  }
  const auto expected = indexReadOutputShape(p);
  if (!expected || *expected != outputShape)
    return reject("index-read output shape differs from the shared index geometry");
  if (p.clampOutOfRange && p.tupleDepth == 0 && p.tableShape[p.axis] == 0 &&
      std::find(outputShape.begin(), outputShape.end(), 0) == outputShape.end())
    return reject("a clamped index read has no slice to clamp to on an empty axis");
  return p;
}
}  // namespace kernelspec
}  // namespace sd
#endif
