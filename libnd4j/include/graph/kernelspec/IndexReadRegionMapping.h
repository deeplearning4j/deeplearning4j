/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 * This program is made available under the Apache License, Version 2.0.
 ******************************************************************************/
#ifndef LIBND4J_KERNELSPEC_INDEXREADREGIONMAPPING_H
#define LIBND4J_KERNELSPEC_INDEXREADREGIONMAPPING_H

#include <graph/kernelspec/IndexReadProgram.h>
#include <graph/kernelspec/ProgramCallAttributes.h>
#include <graph/kernelspec/RowDispatch.h>

namespace sd {
namespace kernelspec {

// INDEX_READ/1 is the API projection of the existing MAP indexed-read program,
// not a second operation classifier. Geometry comes from the same row contract
// as MapTemplates' OFFSET/TAKE program. Tensor axis values are shape controls.
inline bool projectIndexReadRegion(const RowDispatch& d, DispatchProgramMetadata& region) {
  std::vector<std::vector<LongType>> shapes;
  std::vector<DataType> types;
  for (const auto& input : d.slot.inputs) {
    shapes.push_back(input.shape);
    types.push_back(input.type);
    if (input.quantFormat != QuantFormat::NONE) {
      region.reason = "INDEX_READ/1 requires unpacked element storage";
      return false;
    }
  }
  const bool axisTensor = indexReadHasAxisTensor(d.row, static_cast<int>(types.size()));
  std::optional<LongType> axis;
  if (axisTensor && d.slot.inputs[2].valuesKnown && !d.slot.inputs[2].values.empty())
    axis = static_cast<LongType>(d.slot.inputs[2].values[0]);
  const auto p = describeIndexReadProgram(d.row, shapes, types, d.map.space, d.storage,
                                         d.slot.iArgs.data(), static_cast<int>(d.slot.iArgs.size()), axisTensor, axis);
  if (!p.supported()) { region.reason = p.reason; return false; }
  region.semantic = "INDEX_READ/1";
  region.variadicInputs = true;
  region.inputs = p.binding.dataInputs;
  const int idInput = p.literalIndicesPresent ? -1 : static_cast<int>(region.inputs.size());
  if (idInput >= 0) region.inputs.push_back(p.binding.movement.indexOperand);
  region.outputs = {0};
  // A checked gather rejects before writing; unchecked gather and gather_nd
  // zero invalid slices. Embedding and clamped TAD rows have their own policy.
  const bool check = indexReadChecksIndices(p, !d.slot.bArgs.empty(), !d.slot.bArgs.empty() && d.slot.bArgs[0] != 0);
  region.attributes = {
      programInts("table_shape", p.tableShape), programInts("index_shape", p.indexShape),
      programInts("index_operand_shape", p.indexOperandShape), programInts("read_shape", p.outputShape),
      programInts("axis", {p.axis}), programInts("tuple_depth", {p.tupleDepth}),
      programInts("table_count", {static_cast<LongType>(p.binding.dataInputs.size())}),
      programInts("id_input", {idInput}), programInts("literal_ids", p.literalIndices),
      programInts("clamp_indices", {p.clampOutOfRange}), programInts("check_indices", {check})};
  return true;
}

inline const std::vector<const char*>& indexReadRegionAttributes() {
  static const std::vector<const char*> names = {"table_shape", "index_shape", "index_operand_shape", "read_shape",
      "axis", "tuple_depth", "table_count", "id_input", "literal_ids", "clamp_indices", "check_indices"};
  return names;
}

inline ProgramApiMapping indexReadRegionMapping(const std::string& api, const std::string& entry, int revision) {
  ProgramApiMapping mapping;
  mapping.semantic = "INDEX_READ/1";
  mapping.route = ProgramRoute::DELEGATE;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  mapping.variadicOperands = true;
  mapping.results = {0};
  for (const char* name : indexReadRegionAttributes()) {
    mapping.attributes.push_back(ProgramAttributeMap{name, name, ProgramAttribute{}});
  }
  return mapping;
}

inline IndexReadProgram decodeIndexReadRegion(const ResolvedProgramCall& call) {
  IndexReadProgram p;
  p.tableShape = callInts(call, "table_shape");
  p.indexShape = callInts(call, "index_shape");
  p.indexOperandShape = callInts(call, "index_operand_shape");
  p.outputShape = callInts(call, "read_shape");
  p.axis = static_cast<int>(callInts(call, "axis").at(0));
  p.tupleDepth = static_cast<int>(callInts(call, "tuple_depth").at(0));
  p.clampOutOfRange = callInts(call, "clamp_indices").at(0) != 0;
  p.binding.movement.indexOperand = static_cast<int>(callInts(call, "id_input").at(0));
  p.literalIndicesPresent = p.binding.movement.indexOperand < 0;
  p.literalIndices = callInts(call, "literal_ids");
  const int tables = static_cast<int>(callInts(call, "table_count").at(0));
  p.binding.stackData = tables > 1;
  for (int i = 0; i < tables; ++i) p.binding.dataInputs.push_back(i);
  return p;
}

inline LongType indexReadElements(const std::vector<LongType>& shape) {
  LongType n = 1;
  for (LongType extent : shape) n *= extent;
  return n;
}

inline void indexReadCoordinates(LongType linear, const std::vector<LongType>& shape,
                                  std::vector<LongType>& coordinates) {
  coordinates.resize(shape.size());
  for (size_t k = shape.size(); k-- > 0;) {
    coordinates[k] = linear % shape[k];
    linear /= shape[k];
  }
}

// Host-control validation for CPU vendor primitives. IdRead reads the index
// operand in logical C order, never its physical linear storage. Validate all
// ids before a vendor writes any output, including tuple components.
template <typename IdRead>
bool indexReadIndicesValid(const IndexReadProgram& p, IdRead read) {
  const LongType count = p.literalIndicesPresent ? static_cast<LongType>(p.literalIndices.size()) :
                                                 indexReadElements(p.indexOperandShape);
  for (LongType k = 0; k < count; ++k) {
    const LongType value = p.literalIndicesPresent ? p.literalIndices[k] : read(k);
    const LongType limit = p.tableShape[p.tupleDepth > 0 ? k % p.tupleDepth : p.axis];
    if (value < 0 || value >= limit) return false;
  }
  return true;
}

// A vendor indexed read is a sequence of independent slice copies. This
// schedule shares IndexReadProgram's axis/tuple/stack/count/literal contract;
// the vendor only implements a strided copy, not operation semantics. Each
// visit receives (table ordinal, valid, source coordinates, output coordinates,
// trailing slice rank). No tensor data is read or written by this scheduler.
template <typename IdRead, typename Visit>
void visitIndexReadSlices(const IndexReadProgram& p, IdRead read, Visit visit) {
  if (indexReadElements(p.outputShape) == 0) return;
  const int tableRank = static_cast<int>(p.tableShape.size());
  const int tailStart = p.tupleDepth > 0 ? p.tupleDepth : p.axis + 1;
  const int tailRank = tableRank - tailStart;
  std::vector<LongType> prefix(p.outputShape.begin(), p.outputShape.end() - tailRank);
  std::vector<LongType> coordinates, source(tableRank, 0), output(p.outputShape.size(), 0);
  for (LongType slice = 0; slice < indexReadElements(prefix); ++slice) {
    indexReadCoordinates(slice, prefix, coordinates);
    std::copy(coordinates.begin(), coordinates.end(), output.begin());
    LongType idPosition = 0;
    const size_t idRank = p.tupleDepth > 0 ? p.indexShape.size() - 1 : p.indexShape.size();
    const size_t idStart = p.tupleDepth > 0 ? 0 : static_cast<size_t>(p.axis);
    for (size_t j = 0; j < idRank; ++j)
      idPosition = idPosition * p.indexShape[j] + coordinates[idStart + j];
    if (p.tupleDepth == 0)
      for (int j = 0; j < p.axis; ++j) source[j] = coordinates[j];
    bool valid = true;
    const int components = p.tupleDepth > 0 ? p.tupleDepth : 1;
    for (int j = 0; j < components; ++j) {
      const int axis = p.tupleDepth > 0 ? j : p.axis;
      const LongType at = p.tupleDepth > 0 ? idPosition * p.tupleDepth + j : idPosition;
      LongType value = p.literalIndicesPresent ? p.literalIndices[at] : read(at);
      const LongType limit = p.tableShape[axis];
      valid = valid && limit > 0 && (p.clampOutOfRange || (value >= 0 && value < limit));
      source[axis] = limit == 0 ? 0 : std::min(std::max(value, LongType(0)), limit - 1);
    }
    const int table = p.binding.stackData ? static_cast<int>(source[0]) : 0;
    std::vector<LongType> tableCoordinates(source.begin() + (p.binding.stackData ? 1 : 0), source.end());
    visit(table, valid, tableCoordinates, output, tailRank);
  }
}

}  // namespace kernelspec
}  // namespace sd
#endif
