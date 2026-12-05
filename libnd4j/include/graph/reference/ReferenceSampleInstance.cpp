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

#include <graph/reference/ReferenceSampleInstance.h>
#include <graph/reference/DelegationValueSweep.h>
#include <graph/reference/ReferenceValue.h>

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/dispatch/KernelLaneCoverage.h>
#include <system/type_boilerplate.h>
#include <types/saturating_cast.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {
namespace reference {

ProbeExtents referenceProbeExtents() {
  ProbeExtents extents;
  extents.name = "probe";
  return extents;
}

ProbeExtents referenceDegenerateExtents() {
  ProbeExtents extents;
  extents.uniformRows = 1;
  extents.uniformCols = 1;
  extents.matmulM = 1;
  extents.matmulK = 1;
  extents.matmulN = 1;
  extents.channelExtent = 1;
  extents.normParamCols = 1;
  extents.name = "degenerate";
  return extents;
}

ProbeExtents referenceOddExtents() {
  ProbeExtents extents;
  extents.uniformRows = 3;
  extents.uniformCols = 37;
  extents.matmulM = 3;
  extents.matmulK = 37;
  extents.matmulN = 5;
  extents.channelExtent = 37;
  extents.normParamCols = 37;
  extents.name = "odd";
  return extents;
}

bool referenceShapeVariantsDerivable(const KernelSpec& row) {
  if (!row.sampleInputShapes.empty()) return false;
  if (!row.literalIntInputs.empty()) return false;
  if (row.sourceCoordKind == SourceCoordKind::INDIRECT) return false;
  return true;
}

std::vector<std::pair<std::string, ProbeExtents>> referenceSampleVariants(const KernelSpec& row) {
  std::vector<std::pair<std::string, ProbeExtents>> variants;
  variants.emplace_back("probe", referenceProbeExtents());
  if (referenceShapeVariantsDerivable(row)) {
    variants.emplace_back("degenerate", referenceDegenerateExtents());
    variants.emplace_back("odd", referenceOddExtents());
    // The broadcast binary building block (ProbeExtents::broadcastAxis), at the
    // odd extents so neither axis is a power of two: the second operand is a
    // column ([3, 1]) or a row ([1, 37]) of the [3, 37] index space.
    if (row.category == KernelCategory::BINARY_ELEMENTWISE) {
      for (const int axis : {1, 0}) {
        ProbeExtents broadcast = referenceOddExtents();
        broadcast.broadcastAxis = axis;
        broadcast.name = axis == 1 ? "bcast_col" : "bcast_row";
        variants.emplace_back(broadcast.name, broadcast);
      }
      // The one-element second operand (ProbeExtents::oneElementOperand): the scalar a caller
      // passes, and the placement a vendor maps on its own (a power by one exponent, a scale by
      // one factor), which registration samples (DerivedDelegationHelper.cpp) and neither
      // broadcast above reaches.
      ProbeExtents scalar = referenceOddExtents();
      scalar.oneElementOperand = true;
      scalar.name = "scalar";
      variants.emplace_back(scalar.name, scalar);
    }
  }
  return variants;
}

namespace {

// splitmix64 (Vigna): a tiny, dependency-free, fully deterministic generator
// -- the harness needs reproducible, non-degenerate input data across runs
// and across both lanes, never cryptographic quality.
uint64_t splitmix64(uint64_t& state) {
  uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

uint64_t referenceSeedFor(const std::string& rowName, DataType dtype, const char* variantName) {
  uint64_t h = 1469598103934665603ULL;  // FNV-1a offset basis
  const auto mix = [&h](const std::string& s) {
    for (char c : s) {
      h ^= static_cast<unsigned char>(c);
      h *= 1099511628211ULL;
    }
  };
  mix(rowName);
  mix(std::to_string(static_cast<int>(dtype)));
  mix(variantName != nullptr ? std::string(variantName) : std::string());
  return h == 0 ? 1 : h;
}

// Element k of `values` goes to logical position k * step of `array`, converted to the array's own
// storage type exactly as NDArray::p<Y> converts it (sd_cast, saturating; an FP8 storage assigned
// directly). Positions are mapped through the array's own strides, relative to its (view-shifted)
// buffer, as NDArray::r does.
template <typename T, typename Y>
void storeHostValuesAs(NDArray* array, const std::vector<Y>& values, LongType step) {
  T* base = reinterpret_cast<T*>(array->buffer());
  const LongType view = array->offset();
  for (size_t k = 0; k < values.size(); ++k)
    base[array->getOffset(static_cast<LongType>(k) * step) - view] = sd::sd_cast<Y, T>(values[k]);
}

template <typename Storage, typename Y>
void storeHostValuesAsFp8(NDArray* array, const std::vector<Y>& values, LongType step) {
  Storage* base = reinterpret_cast<Storage*>(array->buffer());
  const LongType view = array->offset();
  for (size_t k = 0; k < values.size(); ++k)
    base[array->getOffset(static_cast<LongType>(k) * step) - view] = values[k];
}

// The sample data is written on the host and published with ONE coherence transition per array
// (the prepare/register contract). NDArray::p is a prepare / write / register / syncToDevice round
// trip per call: on a device artifact every element of every sample operand was its own host-to-
// device copy and queue submission (a large share of the Vulkan KernelSpec gate's wall time).
// The values stored are exactly the ones p<Y> stored, element for element.
template <typename Y>
void writeHostValues(NDArray* array, const std::vector<Y>& values, LongType step = 1) {
  if (array == nullptr || values.empty()) return;
  const DataType type = array->dataType();
  NDArray::preparePrimaryUse({array}, {}, true);
  if (type == DataType::FLOAT8) {
    storeHostValuesAsFp8<float8, Y>(array, values, step);
  } else if (type == DataType::FLOAT8_E5M2) {
    storeHostValuesAsFp8<float8_e5m2, Y>(array, values, step);
  } else {
    BUILD_SINGLE_PARTIAL_SELECTOR(type, storeHostValuesAs<, Y>(array, values, step), SD_COMMON_TYPES_ALL);
  }
  NDArray::registerPrimaryUse({array}, {});
}

// Fills every element of `array` with deterministic, non-degenerate data:
// floats draw fractions in [-2, 2) with an occasional exact +0/-0 (mod == 0/1
// of 100), integers draw a small signed (or, for an unsigned storage,
// unsigned) range so arithmetic stays representable at every storage width
// the reference lane covers, and BOOL alternates on the draw's low bit.
// One draw per element, in element order, whichever storage class the array has.
void fillDeterministic(NDArray* array, uint64_t& state) {
  if (array == nullptr) return;
  const DataType type = array->dataType();
  const LongType n = array->lengthOf();
  if (DataTypeUtils::isS(type)) return;  // string storage: left as the allocator built it
  if (elementTypeInfo(type).isBool()) {
    std::vector<bool> values(static_cast<size_t>(n));
    for (LongType i = 0; i < n; ++i) values[static_cast<size_t>(i)] = (splitmix64(state) & 1ULL) != 0;
    writeHostValues(array, values);
  } else if (elementTypeInfo(type).isInteger()) {
    const bool unsignedType = refIsUnsignedType(type);
    std::vector<LongType> values(static_cast<size_t>(n));
    for (LongType i = 0; i < n; ++i) {
      const int64_t magnitude = static_cast<int64_t>(splitmix64(state) % 9ULL);  // [0, 8]
      values[static_cast<size_t>(i)] = unsignedType ? magnitude : magnitude - 4;
    }
    writeHostValues(array, values);
  } else {
    std::vector<double> values(static_cast<size_t>(n));
    for (LongType i = 0; i < n; ++i) {
      const uint64_t draw = splitmix64(state);
      const uint64_t mod = draw % 100ULL;
      double value;
      if (mod == 0) {
        value = 0.0;
      } else if (mod == 1) {
        value = -0.0;
      } else {
        const double unit = static_cast<double>(draw >> 11) / static_cast<double>(1ULL << 53);  // [0, 1)
        value = unit * 4.0 - 2.0;  // [-2, 2)
      }
      values[static_cast<size_t>(i)] = value;
    }
    writeHostValues(array, values);
  }
}

bool needsReferenceInitialization(const KernelSpec& row, size_t operand) {
  return kernelCoverageSampleOperandSource(&row, static_cast<int>(operand)) == SampleOperandSource::RUNTIME &&
         (operand >= row.sampleInputValues.size() || row.sampleInputValues[operand].empty());
}

// An INDIRECT row's index operand must stay in range: the central builder's
// own INDIRECT branch (kernelCoverageProbeInputShapes) always sizes the
// addressed axis to kRows == 2, regardless of ProbeExtents, so `draw % 2`
// is always a legal index -- never a clamp of an out-of-range draw, which
// would skew the distribution toward the clamped edge.
void fillIndexOperandsInRange(const KernelSpec& row, NDArray* const* arrays, int n, uint64_t& state) {
  if (row.sourceCoordKind != SourceCoordKind::INDIRECT) return;
  const int indexOperand = row.indexMovement.indexOperand;
  if (indexOperand < 0 || indexOperand >= n || arrays[indexOperand] == nullptr) return;
  if (!needsReferenceInitialization(row, static_cast<size_t>(indexOperand))) return;
  NDArray* index = arrays[indexOperand];
  const LongType length = index->lengthOf();
  std::vector<LongType> values(static_cast<size_t>(length));
  for (LongType i = 0; i < length; ++i) values[static_cast<size_t>(i)] = static_cast<LongType>(splitmix64(state) % 2ULL);
  writeHostValues(index, values);
}

}  // namespace

namespace {

// The data every reference sample holds: each operand the builder left for the caller, filled
// deterministically at its own type; an INDIRECT row's index operand in range. Written through
// buildFilledRowSampleInstance, before native's shape function sizes the outputs.
void fillReferenceData(const KernelSpec& row, DataType dtype, const ProbeExtents& extents,
                       const std::vector<NDArray*>& inputs) {
  const int n = static_cast<int>(inputs.size());
  uint64_t seedState = referenceSeedFor(row.name, dtype, extents.name);
  for (int i = 0; i < n; ++i) {
    // The declared values are already applied; random defaults must not overwrite them.
    if (!needsReferenceInitialization(row, static_cast<size_t>(i))) continue;
    fillDeterministic(inputs[static_cast<size_t>(i)], seedState);
  }
  fillIndexOperandsInRange(row, inputs.data(), n, seedState);
}

}  // namespace

void buildReferenceSampleInstance(const KernelSpec& row, DataType dtype, const DeviceProfile& device,
                                  const ProbeExtents& extents, RowSampleInstance& instance) {
  buildFilledRowSampleInstance(row, dtype, device, extents, nullptr,
                               [&](const std::vector<NDArray*>& inputs) {
                                 fillReferenceData(row, dtype, extents, inputs);
                               },
                               instance);
}

bool buildReferenceSampleInstanceWithOperandType(const KernelSpec& row, DataType dtype, const DeviceProfile& device,
                                                 const ProbeExtents& extents,
                                                 const OperandTypeOverride& operandType,
                                                 RowSampleInstance& instance) {
  return buildFilledRowSampleInstance(row, dtype, device, extents, &operandType,
                                      [&](const std::vector<NDArray*>& inputs) {
                                        fillReferenceData(row, dtype, extents, inputs);
                                      },
                                      instance);
}

const char* delegationValueClassName(DelegationValueClass valueClass) {
  switch (valueClass) {
    case DelegationValueClass::VALUES: return "values";
    case DelegationValueClass::RANGE: return "range";
    case DelegationValueClass::NONFINITE: return "nonfinite";
    case DelegationValueClass::EDGES: return "edges";
  }
  return "unknown";
}

namespace {

// The largest finite value and the smallest subnormal of a floating storage type: DataTypeUtils::max, and
// the layout of its element record (the smallest normal exponent is 2 - 2^(exponentBits - 1); a subnormal's
// last place sits mantissaBits below it).
void floatingRangeEnds(DataType type, double& largest, double& subnormal) {
  const ElementTypeInfo& info = elementTypeInfo(type);
  largest = DataTypeUtils::max(type);
  subnormal = std::ldexp(1.0, 2 - (1 << (info.exponentBits - 1)) - info.mantissaBits);
}

// Every fifth element of a floating operand takes the next value of `placed`; the rest keep the
// data the instance was built with, so a result is not one special value throughout.
void placeThroughFloating(NDArray* array, const std::vector<double>& placed) {
  const LongType n = array->lengthOf();
  std::vector<double> values;
  values.reserve(static_cast<size_t>((n + 4) / 5));
  for (LongType i = 0; i < n; i += 5) values.push_back(placed[values.size() % placed.size()]);
  writeHostValues(array, values, 5);
}

// An integer operand at the ends of its storage type; a type wider than 16 bits at the 16-bit ends.
void fillIntegerRangeEnds(NDArray* array) {
  const DataType type = array->dataType();
  const bool narrow = DataTypeUtils::sizeOf(type) == 1;
  const bool unsignedType = refIsUnsignedType(type);
  const LongType top = unsignedType ? (narrow ? 255 : 65535) : (narrow ? 127 : 32767);
  const LongType bottom = unsignedType ? 0 : -top - 1;
  const std::vector<LongType> cycle = unsignedType
      ? std::vector<LongType>{top, bottom, top - 1, 1, top / 2 + 1}
      : std::vector<LongType>{top, bottom, top - 1, bottom + 1, 1, -1, 0};
  const LongType n = array->lengthOf();
  std::vector<LongType> values(static_cast<size_t>(n));
  for (LongType i = 0; i < n; ++i) values[static_cast<size_t>(i)] = cycle[static_cast<size_t>(i) % cycle.size()];
  writeHostValues(array, values);
}

// `valueClass`'s data over fillReferenceData's in the data operands; index operands are left as
// built, and declared values too except under EDGES, where an operand's explicit edge list overlays
// them (held inside its declared domain, KernelSpec::operandDomains). False when the class changes
// nothing (VALUES, NONFINITE without a floating data operand, or EDGES where the row declares no
// edges at an operand's storage type).
bool fillReferenceSampleValueClass(const KernelSpec& row, const std::vector<NDArray*>& inputs,
                                   DelegationValueClass valueClass) {
  if (valueClass == DelegationValueClass::VALUES) return false;
  const int indexOperand = row.sourceCoordKind == SourceCoordKind::INDIRECT ? row.indexMovement.indexOperand : -1;
  bool changed = false;
  for (size_t i = 0; i < inputs.size(); ++i) {
    NDArray* array = inputs[i];
    if (array == nullptr || array->lengthOf() == 0 || static_cast<int>(i) == indexOperand) continue;
    if (kernelCoverageSampleOperandSource(&row, static_cast<int>(i)) != SampleOperandSource::RUNTIME) continue;
    const DataType type = array->dataType();
    if (DataTypeUtils::isS(type)) continue;
    // A row may declare BOOL edges (a held condition): EDGES overlays them; every other class leaves BOOL as built.
    if (valueClass != DelegationValueClass::EDGES && elementTypeInfo(type).isBool()) continue;
    if (valueClass == DelegationValueClass::EDGES) {
      int phase = 0;
      const std::vector<double> edges = kernelSpecOperandEdgeValues(row, static_cast<int>(i), type, phase);
      if (edges.empty()) continue;
      const LongType n = array->lengthOf();
      std::vector<double> values(static_cast<size_t>(n));
      for (LongType j = 0; j < n; ++j)
        values[static_cast<size_t>(j)] = edges[static_cast<size_t>(j + phase) % edges.size()];
      writeHostValues(array, values);
      changed = true;
      continue;
    }
    // Every other class leaves declared values as declared.
    if (!needsReferenceInitialization(row, i)) continue;
    if (elementTypeInfo(type).isInteger()) {
      if (valueClass != DelegationValueClass::RANGE) continue;
      fillIntegerRangeEnds(array);
      changed = true;
      continue;
    }
    if (valueClass == DelegationValueClass::RANGE) {
      if (!elementTypeInfo(type).isFloat()) continue;
      double largest = 0.0, subnormal = 0.0;
      floatingRangeEnds(type, largest, subnormal);
      placeThroughFloating(array, {largest, -largest, subnormal, -subnormal, 0.0, -0.0});
    } else {
      const double infinity = std::numeric_limits<double>::infinity();
      placeThroughFloating(array, {std::numeric_limits<double>::quiet_NaN(), infinity, -infinity});
    }
    changed = true;
  }
  return changed;
}

}  // namespace

bool buildReferenceSampleInstanceForValueClass(const KernelSpec& row, DataType dtype, const DeviceProfile& device,
                                               const ProbeExtents& extents, const OperandTypeOverride* operandType,
                                               DelegationValueClass valueClass, bool& changed,
                                               RowSampleInstance& instance) {
  changed = valueClass == DelegationValueClass::VALUES;
  return buildFilledRowSampleInstance(row, dtype, device, extents, operandType,
                                      [&](const std::vector<NDArray*>& inputs) {
                                        fillReferenceData(row, dtype, extents, inputs);
                                        if (valueClass != DelegationValueClass::VALUES)
                                          changed = fillReferenceSampleValueClass(row, inputs, valueClass);
                                      },
                                      instance);
}

// Exposes fillDeterministic/referenceSeedFor (anonymous namespace, above) to
// RowDispatchDescribe.cpp's buildRowGraphProbeInstance: a RowGraph
// composition probe has no KernelSpec row to key referenceSeedFor's
// rowName/dtype/variant seed on, so it reuses the SAME generator through
// this thin wrapper rather than a second deterministic-fill implementation.
void fillRowGraphProbeInputDeterministic(const std::string& seedTag, DataType dtype, NDArray* array,
                                         uint64_t& state) {
  if (state == 0) state = referenceSeedFor(seedTag, dtype, "composition");
  fillDeterministic(array, state);
}

}  // namespace reference
}  // namespace kernelspec
}  // namespace sd
