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

#ifndef LIBND4J_OPS_DECLARABLE_DATATYPEADMISSION_H
#define LIBND4J_OPS_DECLARABLE_DATATYPEADMISSION_H

#include <array/DataType.h>
#include <array/DataTypeUtils.h>
#include <ops/declarable/OpDescriptor.h>

#include <algorithm>
#include <string>
#include <vector>

namespace sd {
namespace ops {

// The dtype admission rule of DeclarableOp::validateDataTypes, as a predicate
// that never throws. validateDataTypes applies it to every live call and turns
// a rejection into its exception; a static caller (the KernelSpec catalog's
// native dtype mask) applies it to the dtypes a call would carry, so both read
// the one rule. An input position is admitted by checkInputMatch alone.
enum class OutputDataTypeAdmission {
  ADMITTED,
  NOT_SAME_AS_INPUT,
  NOT_IN_INPUT_TYPES,
  NOT_ALLOWED,
  // An inheriting output and an input the call moves differ in being strings (admitOutputDataType's call form).
  STRING_KIND_MISMATCH
};

// Output `index` of dtype `output`. `sameModeInput` is the input dtype a
// same-mode op requires the output to equal (the input at `index`, or input 0
// past the last input); `inputTypes` are the call's input dtypes, which an
// inheriting output must be one of.
inline OutputDataTypeAdmission admitOutputDataType(OpDescriptor& descriptor, int index, DataType output,
                                                   DataType sameModeInput, const std::vector<DataType>& inputTypes) {
  if (descriptor.isSameMode())
    return sameModeInput == output ? OutputDataTypeAdmission::ADMITTED : OutputDataTypeAdmission::NOT_SAME_AS_INPUT;
  if (descriptor.isInherit(index))
    return std::find(inputTypes.begin(), inputTypes.end(), output) != inputTypes.end()
               ? OutputDataTypeAdmission::ADMITTED
               : OutputDataTypeAdmission::NOT_IN_INPUT_TYPES;
  return descriptor.checkOutputMatch(index, output) ? OutputDataTypeAdmission::ADMITTED
                                                    : OutputDataTypeAdmission::NOT_ALLOWED;
}

#ifndef __JAVACPP_HACK__
// The call form, which validateDataTypes and every sample check (admitLegalizedOutputDataType) apply: the rule above
// plus the input roles (OpDescriptor::inputRole, ADR-0166 "Input roles"). `inputTypes` are the call's input dtypes by
// position (UNKNOWN for an absent input) and `numIArgs` / `bArgs` its own arguments, so each input resolves its role.
// An inheriting output takes the type of what the op moves, its DATA inputs; a SHAPE input (reverse_bp's x, read only
// for its rank), a CONTROL or an INDEX input is read, never moved. Strings and numbers never convert into each other
// (helpers/StringMovement.h), so an inheriting output is refused when it and a moved input differ in being strings:
// reverse of a string tensor into an output typed like its integer axes, or reverse_bp of a numeric gradient into a
// string output typed like its x. The op's body could only throw on either. Checked before the rule above, so a
// mismatched call is never admitted through another input's dtype.
inline OutputDataTypeAdmission admitOutputDataType(OpDescriptor& descriptor, int index, DataType output,
                                                   DataType sameModeInput, const std::vector<DataType>& inputTypes,
                                                   int numIArgs, const std::vector<bool>& bArgs) {
  if (!descriptor.isSameMode() && descriptor.isInherit(index)) {
    const int numInputs = static_cast<int>(inputTypes.size());
    for (int i = 0; i < numInputs; i++) {
      const DataType type = inputTypes[static_cast<size_t>(i)];
      if (type == DataType::UNKNOWN || DataTypeUtils::isS(type) == DataTypeUtils::isS(output)) continue;
      if (isDataRole(descriptor.inputRole(i, numInputs, numIArgs, bArgs)))
        return OutputDataTypeAdmission::STRING_KIND_MISMATCH;
    }
  }
  return admitOutputDataType(descriptor, index, output, sameModeInput, inputTypes);
}
#endif

// What validateDataTypes appends to its refusal of an output, after the output's dtype.
inline const char* outputDataTypeRefusalSuffix(OutputDataTypeAdmission admission) {
  switch (admission) {
    case OutputDataTypeAdmission::NOT_IN_INPUT_TYPES:
      return "] - not found in input types";
    case OutputDataTypeAdmission::STRING_KIND_MISMATCH:
      return "] - the output and an input the op moves differ in being strings: strings and numbers do not convert";
    default:
      return "]";
  }
}

#ifndef __JAVACPP_HACK__
// An input's admission by its kind (ADR-0166 "Inputs read as numbers"): the call form validateDataTypes,
// DeclarableListOp::execute and every sample check apply before the position's type set. Strings and numbers never
// convert into each other (helpers/StringMovement.h), so a string is refused where the call reads the input as
// numbers: a CONTROL or INDEX input, or a shape-value input of the call (a SHAPE input whose values size an output).
// A SHAPE input read only for its rank (reverse_bp's x) is not read as numbers. A position whose declared type set
// names a string type keeps its strings: the op reads strings there (split, whose shape-value declaration covers both
// inputs because the scalar one is the axis, refuses a string axis in its body). This is the only refusal by kind:
// every numeric type, BOOL and FP8 converts as asVectorT / e<> read it. `inputTypes` are the call's input dtypes by
// position (UNKNOWN for an absent input) and `numIArgs` / `bArgs` its own arguments.
enum class InputDataTypeAdmission { ADMITTED, STRING_READ_AS_NUMBER };

inline InputDataTypeAdmission admitInputDataType(OpDescriptor& descriptor, int index, DataType input,
                                                 const std::vector<DataType>& inputTypes, int numIArgs,
                                                 const std::vector<bool>& bArgs) {
  const int numInputs = static_cast<int>(inputTypes.size());
  if (!DataTypeUtils::isS(input) || index < 0 || index >= numInputs) return InputDataTypeAdmission::ADMITTED;
  if (descriptor.namesInputType(index, input)) return InputDataTypeAdmission::ADMITTED;
  const InputRole role = descriptor.inputRole(index, numInputs, numIArgs, bArgs);
  if (role == InputRole::CONTROL || role == InputRole::INDEX) return InputDataTypeAdmission::STRING_READ_AS_NUMBER;
  if (role != InputRole::SHAPE || !descriptor.declaresShapeValueInputs()) return InputDataTypeAdmission::ADMITTED;
  // A SHAPE input is read as numbers when this call's shape step reads its values (the B-argument gate resolved).
  const int numBArgs = static_cast<int>(bArgs.size());
  bool* flags = numBArgs == 0 ? nullptr : new bool[numBArgs];
  for (int b = 0; b < numBArgs; ++b) flags[b] = bArgs[static_cast<size_t>(b)];
  const bool sizesOutput = descriptor.usesInputValuesForShape(index, numInputs, numIArgs, flags, numBArgs);
  delete[] flags;
  return sizesOutput ? InputDataTypeAdmission::STRING_READ_AS_NUMBER : InputDataTypeAdmission::ADMITTED;
}

// The refusal text of admitInputDataType's STRING_READ_AS_NUMBER for input `index` typed `input`.
inline std::string inputDataTypeRefusal(OpDescriptor& descriptor, int index, DataType input) {
  return "Op: [" + std::string(descriptor.getOpName()->data()) + "] failed check for input [" + std::to_string(index) +
         "], DataType: [" + DataTypeUtils::asString(input) +
         "] - STRING_READ_AS_NUMBER: the op reads this input as numbers (a CONTROL, INDEX or shape-value input) and "
         "strings do not convert to numbers";
}
#endif

// Output `index`'s dtype for a framework-allocated output, given the actual
// input dtype at the shape function's corresponding input position. Same
// priority as admitOutputDataType (same-mode, then inherit, then
// checkOutputMatch): same-mode/inherit return the input dtype directly,
// since every input dtype trivially satisfies either rule. Otherwise: the
// input dtype itself when the descriptor's own output mask admits it --
// bit-identical to every call that already works, including non-float
// independent outputs (matrix_band_part's mirrored int/float/bool set) --
// else the widened floating type (DataTypeUtils::pickFloatingType: the input
// dtype when already floating, else the descriptor-independent default
// float type), else the first concrete type the output mask admits (an
// independent output with no floating member at all, e.g. a pure-integer or
// pure-bool output descriptor).
inline DataType pickOutputDataType(OpDescriptor& descriptor, int index, DataType inputDtype) {
  if (descriptor.isSameMode()) return inputDtype;
  if (descriptor.isInherit(index)) return inputDtype;
  if (descriptor.checkOutputMatch(index, inputDtype)) return inputDtype;
  const DataType floating = DataTypeUtils::pickFloatingType(inputDtype);
  if (descriptor.checkOutputMatch(index, floating)) return floating;
  static const DataType kConcreteTypes[] = {
      DataType::BOOL,     DataType::FLOAT8, DataType::FLOAT8_E5M2, DataType::HALF,
      DataType::FLOAT32,  DataType::DOUBLE, DataType::INT8,        DataType::INT16,
      DataType::INT32,    DataType::INT64,  DataType::UINT8,       DataType::UINT16,
      DataType::UINT32,   DataType::UINT64, DataType::QINT8,       DataType::QINT16,
      DataType::BFLOAT16, DataType::UTF8,   DataType::UTF16,       DataType::UTF32};
  for (DataType candidate : kConcreteTypes) {
    if (descriptor.checkOutputMatch(index, candidate)) return candidate;
  }
  return inputDtype;
}

#ifndef __JAVACPP_HACK__
// Output `index`'s dtype for an op that declares VALUE inputs (OpDescriptor::setValueInputs/setValueInputFn): the
// rule above, except where it had to PROMOTE a non-floating `inputDtype` to a floating output. The promoted type is
// then the type-promotion join (ADR-0166, DataTypeUtils::resultType) of the floating VALUE inputs' types, so a
// floating operand beside the non-floating one (a DOUBLE dL/dz beside an integer x) is not narrowed to the default
// floating type; with no floating VALUE input it stays the rule above. `inputDtypes` are the call's input dtypes by
// position and `bArgs` its B-arguments (OpDescriptor::isValueInput). DeclarableOp::execute converts every VALUE
// input to this type for the call (ADR-0131). A floating `inputDtype` and an op without VALUE inputs get exactly
// the rule above.
inline DataType pickOutputDataType(OpDescriptor& descriptor, int index, DataType inputDtype,
                                   const std::vector<DataType>& inputDtypes, const std::vector<bool>& bArgs) {
  const DataType picked = pickOutputDataType(descriptor, index, inputDtype);
  if (picked == inputDtype || DataTypeUtils::isR(inputDtype) || !DataTypeUtils::isR(picked)) return picked;
  if (!descriptor.hasValueInputs()) return picked;
  DataType joined = DataType::UNKNOWN;
  for (size_t i = 0; i < inputDtypes.size(); i++) {
    if (!DataTypeUtils::isR(inputDtypes[i]) || !descriptor.isValueInput(static_cast<int>(i), bArgs)) continue;
    joined = joined == DataType::UNKNOWN ? inputDtypes[i] : DataTypeUtils::resultType(joined, inputDtypes[i]);
  }
  return joined != DataType::UNKNOWN && descriptor.checkOutputMatch(index, joined) ? joined : picked;
}
#endif

}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_OPS_DECLARABLE_DATATYPEADMISSION_H
