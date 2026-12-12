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

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/CoordinateCompactionContract.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/CompactionTemplates.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/SlotDescriptor.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>

namespace sd {
namespace kernelspec {

// The carrier facts of a described condition (rank, conditionShape, conditionLength), stated by
// every describer of a coordinate form: the largest extent bounds every coordinate value, and the
// all-true case holds rank * conditionLength coordinates, which a 32-bit index carrier holds
// exactly iff fitsInt32Carrier.
static void stateCoordinateCarrier(CoordinateCompactionContract& c) {
  constexpr LongType kLongMax = std::numeric_limits<LongType>::max();
  c.coordinateBound = 0;
  for (LongType extent : c.conditionShape) c.coordinateBound = std::max(c.coordinateBound, extent);
  c.coordinateMatrixLength =
      c.rank > 0 && c.conditionLength > kLongMax / c.rank ? kLongMax : c.conditionLength * c.rank;
  c.fitsInt32Carrier = c.coordinateMatrixLength <= static_cast<LongType>(std::numeric_limits<int32_t>::max());
}

static bool rowHasCompactionProgram(const KernelSpec* row) {
  return row != nullptr && row->compactionKind != KernelSpec::CompactionKind::NONE;
}

bool hasCompactionProgram(const SlotDescriptor& slot) { return rowHasCompactionProgram(slotRow(slot)); }

CoordinateCompactionContract describeCompactionContract(const SlotDescriptor& slot) {
  CoordinateCompactionContract c;
  if (!slot.rejection.empty()) {
    c.reason = slot.rejection;
    return c;
  }
  // An empty operand has length 0; every extent must be static and the
  // length must fit INT64.
  std::vector<CompactionOperand> inputs, outputs;
  const auto describe = [](const std::vector<SlotOperand>& operands, std::vector<CompactionOperand>& described) {
    for (const SlotOperand& operand : operands) {
      LongType length = operand.empty() ? 0 : 1;
      for (LongType extent : operand.shape) {
        if (extent < 0 || (extent > 0 && length > std::numeric_limits<LongType>::max() / extent)) return false;
        length *= extent;
      }
      described.push_back(CompactionOperand{operand.shape, length, operand.type});
    }
    return true;
  };
  if (!describe(slot.inputs, inputs) || !describe(slot.outputs, outputs)) {
    c.reason = "compaction shapes must be static and their lengths must fit INT64";
    return c;
  }
  return describeCompactionContractFor(slotRow(slot), slot.iArgs.data(), static_cast<int>(slot.iArgs.size()),
                                       inputs, outputs, slot.tArgs.data(), static_cast<int>(slot.tArgs.size()));
}

CoordinateCompactionContract describeCompactionContractFor(const KernelSpec* row, const LongType* iArgs, int numIArgs,
                                                           const std::vector<CompactionOperand>& inputs,
                                                           const std::vector<CompactionOperand>& outputs,
                                                           const double* tArgs, int numTArgs) {
  using Kind = KernelSpec::CompactionKind;
  CoordinateCompactionContract c;
  auto reject = [&](const std::string& why) { c.reason = why; return c; };
  if (!rowHasCompactionProgram(row)) return reject("row has no compaction program for this arity");
  if (inputs.empty() || outputs.empty()) return reject("compaction needs inputs and outputs");
  c.row = row;
  c.kind = c.row->compactionKind;
  for (const auto& operand : inputs) {
    c.inputShapes.push_back(operand.shape); c.inputLengths.push_back(operand.length); c.inputTypes.push_back(operand.type);
  }
  for (const auto& operand : outputs) {
    c.outputShapes.push_back(operand.shape); c.outputLengths.push_back(operand.length); c.outputTypes.push_back(operand.type);
  }
  auto commonStorage = [](DataType type) {
    // Every dtype the element table knows (ElementTypeTable.h) except the two
    // FP8 formats: compaction ops (Where/InTopK/ListDiff/...) have no native
    // FP8 instantiation, except 3-input Where/where_np selection which moves
    // x/y/output storage bytes verbatim without FP8 arithmetic.
    const ElementTypeInfo& info = elementTypeInfo(type);
    return info.known() && !(info.isFloat() && info.storageBits == 8);
  };
  const bool threeInputSelect =
      (c.kind == Kind::WHERE_COORDINATES || c.kind == Kind::WHERE_NP) && inputs.size() == 3;
  for (size_t i = 0; i < c.inputTypes.size(); ++i) {
    const DataType type = c.inputTypes[i];
    const bool ok = (threeInputSelect && i > 0) ? elementTypeInfo(type).known() : commonStorage(type);
    if (!ok) return reject("compaction input has no common native storage type");
  }
  for (DataType type : c.outputTypes) {
    const bool ok = threeInputSelect ? elementTypeInfo(type).known() : commonStorage(type);
    if (!ok) return reject("compaction output has no common native storage type");
  }
  c.rank = static_cast<int>(c.inputShapes[0].size());
  c.conditionShape = c.inputShapes[0];
  c.conditionLength = c.inputLengths[0];
  if (c.kind == Kind::WHERE_COORDINATES && inputs.size() == 3) {
    if (outputs.size() != 1 || c.inputTypes[1] != c.inputTypes[2] || c.outputTypes[0] != c.inputTypes[1])
      return reject("Where selection requires equally typed x, y and output");
    auto broadcasts = [&](const std::vector<LongType>& from) {
      const auto& to = c.outputShapes[0];
      if (from.size() > to.size()) return false;
      for (size_t d = 0; d < from.size(); ++d)
        if (from[d] != 1 && from[d] != to[to.size() - from.size() + d]) return false;
      return true;
    };
    if (!broadcasts(c.inputShapes[1]) || !broadcasts(c.inputShapes[2]))
      return reject("Where x and y must broadcast into the output");
    c.broadcastSelection = true;
    c.rowSelection = !broadcasts(c.inputShapes[0]);
    if (c.rowSelection && (c.rank != 1 || c.inputShapes[1].empty() ||
                           c.inputLengths[0] != c.inputShapes[1][0]))
      return reject("Where condition must broadcast or be a dim0 vector mask");
    return c;
  }
  if (c.kind == Kind::IN_TOP_K) {
    if (inputs.size() != 2 || outputs.size() != 1 || c.inputShapes[0].size() != 2 ||
        c.inputShapes[1].size() != 1 || c.outputShapes[0] != c.inputShapes[1] ||
        c.inputShapes[1][0] != c.inputShapes[0][0] || c.outputTypes[0] != DataType::BOOL ||
        !DataTypeUtils::isR(c.inputTypes[0]) || !DataTypeUtils::isZ(c.inputTypes[1]))
      return reject("in_top_k requires predictions[R,C], integral targets[R] and BOOL output[R]");
    // The native public wrapper narrows INT_ARG(0) to int before the helper.
    c.k = numIArgs > 0 && iArgs != nullptr ? static_cast<int>(iArgs[0]) : 1;
    return c;
  }
  if (c.kind == Kind::NON_MAX_SUPPRESSION) {
    if (inputs.size() < 2 || inputs.size() > 5 || outputs.size() != 1)
      return reject("non_max_suppression requires 2..5 inputs and 1 INT32 output");
    if (row->name == "non_max_suppression") c.nmsVariant = 0;
    else if (row->name == "non_max_suppression_v3") c.nmsVariant = 1;
    else if (row->name == "non_max_suppression_overlaps") c.nmsVariant = 2;
    else return reject("unknown non_max_suppression op variant: " + row->name);
    const bool overlaps = c.nmsVariant == 2;
    if (c.inputShapes[0].size() != 2) return reject("non_max_suppression boxes/overlaps must be rank 2");
    const LongType numBoxes = c.inputShapes[0][0];
    if (overlaps) {
      if (c.inputShapes[0][1] != numBoxes) return reject("non_max_suppression_overlaps matrix must be square");
    } else {
      if (c.inputShapes[0][1] != 4) return reject("non_max_suppression boxes must have 4 coordinates per row");
    }
    if (c.inputShapes[1].size() != 1 || c.inputLengths[1] != numBoxes)
      return reject("non_max_suppression scores must be a 1-D vector of length numBoxes");
    if (!DataTypeUtils::isR(c.inputTypes[0]) || c.inputTypes[1] != c.inputTypes[0])
      return reject("non_max_suppression boxes and scores must share one floating type");
    if (c.outputTypes[0] != DataType::INT32 || (c.outputLengths[0] > 0 && c.outputShapes[0].size() != 1))
      return reject("non_max_suppression output must be a 1-D INT32 vector");
    const DataType work = c.inputTypes[0] == DataType::DOUBLE ? DataType::DOUBLE : DataType::FLOAT32;
    const LongType exactLimit = work == DataType::DOUBLE ? (LongType{1} << 53) : (LongType{1} << 24);
    if (numBoxes < 0 || numBoxes > static_cast<LongType>(std::numeric_limits<int>::max()) || numBoxes >= exactLimit)
      return reject("non_max_suppression numBoxes exceeds exact carrier range");
    c.nmsMaxOutFromInput = inputs.size() > 2;
    if (c.nmsMaxOutFromInput) {
      if (c.inputLengths[2] != 1 || !DataTypeUtils::isZ(c.inputTypes[2]))
        return reject("non_max_suppression maxOutputSize tensor must be a 1-element integer tensor");
    } else {
      if (numIArgs < 1 || iArgs == nullptr || iArgs[0] < 0)
        return reject("non_max_suppression requires non-negative maxOutputSize in input 2 or iArg 0");
      c.nmsMaxOut = iArgs[0];
    }
    c.nmsOverlapFromInput = inputs.size() > 3;
    if (c.nmsOverlapFromInput) {
      if (c.inputLengths[3] != 1 || !DataTypeUtils::isR(c.inputTypes[3]))
        return reject("non_max_suppression overlapThreshold tensor must be a 1-element float tensor");
    } else {
      c.nmsOverlapThreshold = (numTArgs > 0 && tArgs != nullptr) ? tArgs[0] : 0.5;
      if (!overlaps && (c.nmsOverlapThreshold < 0.0 || c.nmsOverlapThreshold > 1.0))
        return reject("non_max_suppression IoU threshold must be in [0, 1]");
    }
    c.nmsScoreFromInput = inputs.size() > 4;
    if (c.nmsScoreFromInput) {
      if (c.inputLengths[4] != 1 || !DataTypeUtils::isR(c.inputTypes[4]))
        return reject("non_max_suppression scoreThreshold tensor must be a 1-element float tensor");
    } else {
      c.nmsScoreThreshold = (numTArgs > 1 && tArgs != nullptr) ? tArgs[1] : -std::numeric_limits<double>::infinity();
    }
    c.rank = 1;
    c.conditionShape = {numBoxes};
    c.conditionLength = numBoxes;
    return c;
  }
  if (c.kind == Kind::WHERE_NP && inputs.size() == 3) {
    if (c.inputTypes[0] != DataType::BOOL || outputs.size() != 1 ||
        c.outputShapes[0] != c.inputShapes[1] || c.outputTypes[0] != c.inputTypes[1])
      return reject("where_np selection requires BOOL condition and x-shaped/x-typed output");
    c.replacement = c.inputShapes[0] == c.inputShapes[1];
    c.rowSelection = !c.replacement;
    c.scalarReplacement = c.inputShapes[2].empty() && c.inputLengths[2] == 1;
    if (c.rowSelection && (c.inputShapes[1].empty() || c.inputLengths[0] != c.inputShapes[1][0] ||
                           c.inputShapes[1] != c.inputShapes[2]))
      return reject("where_np row mask length must equal dim0 and x/y shapes must agree");
    return c;
  }
  if (c.kind == Kind::WHERE_COORDINATES || c.kind == Kind::WHERE_NP) {
    if (inputs.size() != 1 || (c.kind == Kind::WHERE_NP && c.inputTypes[0] != DataType::BOOL))
      return reject("coordinate compaction requires one condition (BOOL for where_np)");
    // where_np states one coordinate vector per condition axis, all-false masks
    // included (where_np.cpp's shape function). A rank-0 condition has no axis:
    // native states no output for a true one and one empty output for a false
    // one.
    const size_t expected = c.kind == Kind::WHERE_NP ? static_cast<size_t>(c.rank) : 1;
    const bool rankZeroFalse =
        c.kind == Kind::WHERE_NP && c.rank == 0 && outputs.size() == 1 && c.outputLengths[0] == 0;
    if (outputs.size() != expected && !rankZeroFalse) return reject("coordinate output count does not match rank");
    for (size_t o = 0; o < outputs.size(); ++o)
      if (c.outputTypes[o] != DataType::INT64 &&
          !(c.kind == Kind::WHERE_COORDINATES &&
            (c.outputTypes[o] == DataType::INT32 || DataTypeUtils::isR(c.outputTypes[o]))))
        return reject("coordinate output dtype must follow native INT64 (Where also supports INT32 and floating output)");
    if (c.kind == Kind::WHERE_COORDINATES &&
        (c.outputShapes[0].size() != 2 || c.outputShapes[0][1] != c.rank))
      return reject("Where coordinates must have shape [trueCount, rank]");
    // The carrier facts a whole-operand lane reads (its coordinates-of-true primitive against
    // fitsInt32Carrier, the stated coordinate type against its own): the same ones
    // describeCoordinateCompactionContract states from the condition's shape alone.
    stateCoordinateCarrier(c);
    if (!c.outputTypes.empty()) c.coordinateType = c.outputTypes[0];
    return c;
  }
  c.countOnly = outputs.size() == 1;
  const bool diff = c.kind == Kind::LIST_DIFF;
  const size_t expectedOutputs = c.kind == Kind::UNIQUE_COUNTS ? 3 : 2;
  if (inputs.size() != (diff ? 2u : 1u) || (!c.countOnly && outputs.size() != expectedOutputs))
    return reject("unique/listdiff operand arity mismatch");
  if (diff && (c.inputShapes[0].size() != 1 || c.inputShapes[1].size() != 1 ||
               c.inputTypes[0] != c.inputTypes[1])) return reject("listdiff requires same-typed vectors");
  if (c.countOnly) {
    if (c.outputLengths[0] != 1 || !DataTypeUtils::isZ(c.outputTypes[0]))
      return reject("compaction count output must be an integral scalar");
  } else {
    if (c.outputTypes[0] != c.inputTypes[0]) return reject("compacted values must retain input storage dtype");
    for (size_t o = 1; o < outputs.size(); ++o)
      if (!DataTypeUtils::isZ(c.outputTypes[o]))
        return reject("indices and counts must use native integral storage");
    if (!diff && c.outputLengths[1] != c.inputLengths[0])
      return reject("unique inverse indices must have input length");
    if (diff && c.outputLengths[0] != c.outputLengths[1])
      return reject("listdiff value and index output lengths must agree");
    if (c.kind == Kind::UNIQUE_COUNTS && c.outputLengths[2] != c.outputLengths[0])
      return reject("unique counts and compacted values must have equal lengths");
  }
  return c;
}

void widenCompactionContractToUpperBound(CoordinateCompactionContract& c) {
  using Kind = KernelSpec::CompactionKind;
  c.outputIsDataDependentLength.assign(c.outputShapes.size(), false);
  if (!c.ok()) return;
  auto widen = [&](size_t o, LongType newLength, std::vector<LongType> newShape) {
    if (o >= c.outputShapes.size()) return;
    c.outputShapes[o] = std::move(newShape);
    c.outputLengths[o] = newLength;
    c.outputIsDataDependentLength[o] = true;
  };
  // where/where_np's 1-input coordinate form: every output's true length is
  // the condition's true count, known only after the kernel reads it. The
  // 3-input replacement/row-selection/broadcast-selection forms already have
  // a fixed, broadcast-derived output shape and fall through untouched.
  const bool coordinateForm = (c.kind == Kind::WHERE_COORDINATES || c.kind == Kind::WHERE_NP) &&
                              c.inputShapes.size() == 1;
  if (coordinateForm) {
    for (size_t o = 0; o < c.outputShapes.size(); ++o) {
      if (c.kind == Kind::WHERE_COORDINATES) {
        widen(o, c.conditionLength * static_cast<LongType>(c.rank),
              {c.conditionLength, static_cast<LongType>(c.rank)});
      } else {
        widen(o, c.conditionLength, {c.conditionLength});
      }
    }
    return;
  }
  // The scalar compaction-count output is always length 1; never widen it.
  if (c.countOnly) return;
  if (c.kind == Kind::UNIQUE) {
    // output[0] = values (data-dependent). output[1] = inverse indices,
    // already fixed at inputLengths[0] by describeCompactionContract.
    widen(0, c.inputLengths[0], {c.inputLengths[0]});
    return;
  }
  if (c.kind == Kind::UNIQUE_COUNTS) {
    // output[0] = values, output[2] = counts (both data-dependent).
    // output[1] = inverse indices, already fixed at inputLengths[0].
    widen(0, c.inputLengths[0], {c.inputLengths[0]});
    widen(2, c.inputLengths[0], {c.inputLengths[0]});
    return;
  }
  if (c.kind == Kind::LIST_DIFF) {
    // output[0] = values, output[1] = indices; both bounded by len(x).
    widen(0, c.inputLengths[0], {c.inputLengths[0]});
    widen(1, c.inputLengths[0], {c.inputLengths[0]});
    return;
  }
  if (c.kind == Kind::NON_MAX_SUPPRESSION) {
    // output[0] = selected INT32 indices; bounded by min(maxOut, numBoxes) when maxOut is an iArg,
    // or numBoxes when maxOut arrives as a runtime tensor input.
    const LongType upper = c.nmsMaxOutFromInput ? c.conditionLength : std::min(c.nmsMaxOut, c.conditionLength);
    widen(0, upper, {upper});
    return;
  }
  // IN_TOP_K and any other row: output shape is already fixed, nothing to
  // widen.
}

CoordinateCompactionContract compactionProbeContract(const KernelSpec& row, DataType type) {
  using Kind = KernelSpec::CompactionKind;
  std::vector<CompactionOperand> ins, outs;
  auto tensor = [](DataType dt, std::vector<LongType> shape) {
    LongType length = 1;
    for (LongType extent : shape) length *= extent;
    return CompactionOperand{std::move(shape), length, dt};
  };
  if (row.compactionKind == Kind::NON_MAX_SUPPRESSION) {
    const LongType cols = row.name == "non_max_suppression_overlaps" ? 3 : 4;
    ins = {tensor(type, {3, cols}), tensor(type, {3})};
    outs = {tensor(DataType::INT32, {3})};
    const LongType maxOut = 3;
    return describeCompactionContractFor(&row, &maxOut, 1, ins, outs);
  }
  if (row.compactionKind == Kind::IN_TOP_K) {
    ins = {tensor(type, {2, 2}), tensor(DataType::INT64, {2})};
    outs = {tensor(DataType::BOOL, {2})};
  } else if (row.compactionKind == Kind::WHERE_NP) {
    ins = {tensor(DataType::BOOL, {4}), tensor(type, {4}), tensor(type, {4})};
    outs = {tensor(type, {4})};
  } else if (row.compactionKind == Kind::WHERE_COORDINATES) {
    ins = {tensor(type, {2, 2})}; outs = {tensor(DataType::INT64, {4, 2})};
  } else {
    ins = {tensor(type, {4})};
    if (row.compactionKind == Kind::LIST_DIFF) ins.push_back(tensor(type, {4}));
    outs = {tensor(type, {4}), tensor(DataType::INT64, {4})};
    if (row.compactionKind == Kind::UNIQUE_COUNTS) outs.push_back(tensor(DataType::INT64, {4}));
  }
  return describeCompactionContractFor(&row, nullptr, 0, ins, outs);
}

}  // namespace kernelspec
}  // namespace sd
