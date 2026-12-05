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

#ifndef LIBND4J_OPS_DECLARABLE_LEGALIZEDOUTPUTADMISSION_H
#define LIBND4J_OPS_DECLARABLE_LEGALIZEDOUTPUTADMISSION_H

#include <ops/declarable/DataTypeAdmission.h>

#include <algorithm>
#include <vector>

namespace sd {
namespace ops {

#ifndef __JAVACPP_HACK__
// FP8 outputs of a legalized op (ADR-0166, "FP8 outputs of a legalized op"). A legalized op never names FP8 in its
// DECLARE_TYPES (OpDescriptor::validateFp8Legalization), so admitOutputDataType rejects an FP8 output wherever the
// op does not admit ANY. The call's own FP8 mode admits it instead, by the carrier the op body actually sees once
// Fp8LegalizationGuard has run:
//  - WIDEN_COMPUTE / ACCUMULATOR: the body writes a FLOAT32 temporary that the guard rounds once into the FP8 array,
//    so the output is admitted when FLOAT32 is admitted at that output (every FP8 input at its FLOAT32 carrier too).
//  - STORAGE_COPY: the body writes the output's bytes through a UINT8 view, which moves an FP8 code only into its own
//    format, so the output is admitted only when an input has the output's FP8 format and UINT8 is admitted.
//  - NONE: the plain rule.
// Every other output, and every output the plain rule admits, keeps admitOutputDataType's answer. `inputTypes` and
// `outputTypes` are the call's operand dtypes by position (UNKNOWN for an absent operand) and the I/T/B arguments are
// the call's own: the same values Fp8LegalizationGuard hands OpDescriptor::fp8LegalizationFor, so both pick one mode.
inline OutputDataTypeAdmission admitLegalizedOutputDataType(OpDescriptor& descriptor, int index, DataType output,
                                                            DataType sameModeInput,
                                                            const std::vector<DataType>& inputTypes,
                                                            const std::vector<DataType>& outputTypes,
                                                            const std::vector<LongType>& iArgs,
                                                            const std::vector<double>& tArgs,
                                                            const std::vector<bool>& bArgs) {
  const OutputDataTypeAdmission plain = admitOutputDataType(descriptor, index, output, sameModeInput, inputTypes,
                                                            static_cast<int>(iArgs.size()), bArgs);
  const auto isFp8 = [](DataType type) { return type == DataType::FLOAT8 || type == DataType::FLOAT8_E5M2; };
  // A string moved into a number has no carrier either: no FP8 mode converts a string.
  if (plain == OutputDataTypeAdmission::ADMITTED || plain == OutputDataTypeAdmission::STRING_KIND_MISMATCH ||
      !isFp8(output) || !descriptor.declaresFp8Legalization())
    return plain;
  const Fp8Legalization mode = descriptor.fp8LegalizationFor(inputTypes, outputTypes, iArgs, tArgs, bArgs);
  if (mode == Fp8Legalization::NONE) return plain;
  const bool storage = mode == Fp8Legalization::STORAGE_COPY;
  if (storage && std::find(inputTypes.begin(), inputTypes.end(), output) == inputTypes.end()) return plain;
  const DataType carrier = storage ? DataType::UINT8 : DataType::FLOAT32;
  std::vector<DataType> carriedInputs;
  carriedInputs.reserve(inputTypes.size());
  for (DataType type : inputTypes) carriedInputs.push_back(isFp8(type) ? carrier : type);
  const DataType carriedSameMode = isFp8(sameModeInput) ? carrier : sameModeInput;
  return admitOutputDataType(descriptor, index, carrier, carriedSameMode, carriedInputs);
}

inline bool isFp8LegalizedStorage(DataType type) { return type == DataType::FLOAT8 || type == DataType::FLOAT8_E5M2; }

// The floating join of a call's non-FP8 floating VALUE inputs (OpDescriptor::isValueInput), UNKNOWN when there is
// none: what Fp8LegalizationGuard widens an FP8 call's compute type by, so ValueInputDtypeGuard never stages a second
// time. `typeAt(i)` is input i's dtype (UNKNOWN for an absent operand) for i < `count`.
template <typename TypeAt>
inline DataType fp8ValueInputJoin(OpDescriptor& descriptor, size_t count, TypeAt typeAt, const std::vector<bool>& bArgs) {
  DataType joined = DataType::UNKNOWN;
  if (!descriptor.hasValueInputs()) return joined;
  for (size_t i = 0; i < count; i++) {
    if (!descriptor.isValueInput(static_cast<int>(i), bArgs)) continue;
    const DataType type = typeAt(i);
    if (!DataTypeUtils::isR(type) || isFp8LegalizedStorage(type)) continue;
    joined = joined == DataType::UNKNOWN ? type : DataTypeUtils::resultType(joined, type);
  }
  return joined;
}

// The type Fp8LegalizationGuard computes an FP8 call in under a widening mode: FLOAT32 (the accumulator of either FP8
// format, ADR-0166) joined with `valueJoin` (fp8ValueInputJoin) and, under ACCUMULATOR, with every non-FP8 floating
// input. The guard and the input rule below read this one function.
inline DataType fp8LegalizedComputeType(Fp8Legalization mode, DataType valueJoin, const std::vector<DataType>& inputTypes) {
  DataType compute = DataTypeUtils::accumulatorType(DataType::FLOAT8);
  if (valueJoin != DataType::UNKNOWN && DataTypeUtils::isR(valueJoin) && !isFp8LegalizedStorage(valueJoin))
    compute = DataTypeUtils::resultType(compute, valueJoin);
  if (mode != Fp8Legalization::ACCUMULATOR) return compute;
  for (DataType type : inputTypes)
    if (DataTypeUtils::isR(type) && !isFp8LegalizedStorage(type)) compute = DataTypeUtils::resultType(compute, type);
  return compute;
}

// The output storage native's FP8 guard presents to the body. An FP8
// destination is always staged; a narrower floating pick is staged only
// when not already carried by an input. The caller owns any array/shape guards.
inline DataType fp8LegalizedOutputType(DataType output, DataType compute, const std::vector<DataType>& inputTypes) {
  if (isFp8LegalizedStorage(output)) return compute;
  if (DataTypeUtils::isR(output) && output != compute && DataTypeUtils::resultType(output, compute) == compute &&
      std::find(inputTypes.begin(), inputTypes.end(), output) == inputTypes.end())
    return compute;
  return output;
}

// FP8 inputs of a legalized op (ADR-0166, "FP8 inputs of a legalized op"). A legalized op never names FP8 in its
// DECLARE_TYPES, so checkInputMatch refuses an FP8 input wherever the op does not admit ANY. Fp8LegalizationGuard
// hands the body every FP8 input in a carrier instead, by the call's mode and the input's role (OpDescriptor::inputRole):
//  - STORAGE_COPY: a DATA input as a UINT8 view of its bytes; any other input as an exact FLOAT32 copy of its values
//    (a non-DATA input is read as numbers);
//  - WIDEN_COMPUTE / ACCUMULATOR: an exact copy in the call's compute type (fp8LegalizedComputeType).
// The input is admitted when the op declares a legalization, the position admits FLOAT32 -- it holds values: an
// integer-only id, shape, count or crop position never takes an FP8 value, so a missing role declaration stays a
// refusal and never reads codes as integers -- and the position admits that carrier. Every other input keeps
// checkInputMatch's answer. `inputTypes` are the call's input dtypes by position (UNKNOWN for an absent operand), and
// the I/T/B arguments are the call's own, the values Fp8LegalizationGuard hands OpDescriptor::fp8LegalizationFor.
// `outputTypes` null means the call's outputs are not typed yet (a sample described before its shape function): every
// mode the op may take must then admit the input.
inline bool admitLegalizedInputDataType(OpDescriptor& descriptor, int index, DataType input,
                                        const std::vector<DataType>& inputTypes,
                                        const std::vector<DataType>* outputTypes, const std::vector<LongType>& iArgs,
                                        const std::vector<double>& tArgs, const std::vector<bool>& bArgs) {
  if (descriptor.checkInputMatch(index, input)) return true;
  if (!isFp8LegalizedStorage(input) || !descriptor.declaresFp8Legalization()) return false;
  if (!descriptor.checkInputMatch(index, DataType::FLOAT32)) return false;
  const bool data = isDataRole(
      descriptor.inputRole(index, static_cast<int>(inputTypes.size()), static_cast<int>(iArgs.size()), bArgs));
  const DataType valueJoin =
      fp8ValueInputJoin(descriptor, inputTypes.size(), [&](size_t i) { return inputTypes[i]; }, bArgs);
  auto carried = [&](Fp8Legalization mode) {
    if (mode == Fp8Legalization::NONE) return false;
    const DataType carrier = mode == Fp8Legalization::STORAGE_COPY ? (data ? DataType::UINT8 : DataType::FLOAT32)
                                                                  : fp8LegalizedComputeType(mode, valueJoin, inputTypes);
    return descriptor.checkInputMatch(index, carrier);
  };
  if (outputTypes != nullptr)
    return carried(descriptor.fp8LegalizationFor(inputTypes, *outputTypes, iArgs, tArgs, bArgs));
  for (Fp8Legalization mode :
       {Fp8Legalization::STORAGE_COPY, Fp8Legalization::WIDEN_COMPUTE, Fp8Legalization::ACCUMULATOR})
    if (descriptor.mayTakeFp8Legalization(mode) && !carried(mode)) return false;
  return true;
}

// admitLegalizedInputDataType for a reader with no call (the coverage census's native dtype masks): whether some call
// admits an FP8 `input` at `index`. No other operand is typed, so the compute type is FLOAT32; every mode the op may
// take must admit, and a position that may be non-DATA at some width (OpDescriptor::mayBeNonDataInput) is admitted by
// either STORAGE_COPY carrier.
inline bool mayAdmitLegalizedInputDataType(OpDescriptor& descriptor, int index, DataType input) {
  if (descriptor.checkInputMatch(index, input)) return true;
  if (!isFp8LegalizedStorage(input) || !descriptor.declaresFp8Legalization()) return false;
  if (!descriptor.checkInputMatch(index, DataType::FLOAT32)) return false;
  if (descriptor.mayTakeFp8Legalization(Fp8Legalization::STORAGE_COPY) &&
      !descriptor.checkInputMatch(index, DataType::UINT8) && !descriptor.mayBeNonDataInput(index))
    return false;
  return true;
}
#endif

}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_OPS_DECLARABLE_LEGALIZEDOUTPUTADMISSION_H
