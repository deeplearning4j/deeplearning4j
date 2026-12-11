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

#ifndef LIBND4J_OPS_DECLARABLE_HELPERS_JOINED_FLOATING_OUTPUT_TYPE_H
#define LIBND4J_OPS_DECLARABLE_HELPERS_JOINED_FLOATING_OUTPUT_TYPE_H

#include <array/ArrayOptions.h>
#include <array/DataTypeUtils.h>
#include <array/ShapeList.h>
#include <ops/declarable/DataTypeAdmission.h>
#include <ops/declarable/OpDescriptor.h>

#include <vector>

namespace sd {
namespace ops {

// Output dtype of an op that computes one floating result from several VALUE inputs, each of
// which may arrive in its own type (the adapter products: activation, base weight, adapter
// factors). It is the type-promotion join (ADR-0166, DataTypeUtils::resultType) of every floating
// input's type, so no floating input is narrowed. With no floating input at all it is the central
// output rule's type for input 0 (pickOutputDataType: the default floating type under a
// floating-only output mask). The op declares every such input with setValueInputs, so each one
// is converted to this type before its body runs (ADR-0131).
//
// This overload takes the value inputs' types in input order: an op whose body holds arrays (gradient staging,
// widened_gradient_operands.h) or whose inputs include an index or shape input, which it leaves out.
inline DataType joinedFloatingOutputType(OpDescriptor& descriptor, const std::vector<DataType>& valueTypes) {
  DataType joined = DataType::UNKNOWN;
  for (const DataType inputType : valueTypes) {
    if (!DataTypeUtils::isR(inputType)) continue;
    joined = joined == DataType::UNKNOWN ? inputType : DataTypeUtils::resultType(joined, inputType);
  }
  const bool fp8WidenedOutput = (joined == DataType::FLOAT8 || joined == DataType::FLOAT8_E5M2) &&
                                descriptor.declaresFp8Legalization() &&
                                descriptor.checkOutputMatch(0, DataType::FLOAT32);
  if (joined != DataType::UNKNOWN && (descriptor.checkOutputMatch(0, joined) || fp8WidenedOutput)) return joined;
  return pickOutputDataType(descriptor, 0, valueTypes.empty() ? DataType::UNKNOWN : valueTypes.front());
}

inline DataType joinedFloatingOutputType(OpDescriptor& descriptor, ShapeList& inputShapes) {
  std::vector<DataType> valueTypes;
  valueTypes.reserve(inputShapes.size());
  for (int i = 0; i < inputShapes.size(); i++) valueTypes.push_back(ArrayOptions::dataType(inputShapes.at(i)));
  return joinedFloatingOutputType(descriptor, valueTypes);
}

}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_OPS_DECLARABLE_HELPERS_JOINED_FLOATING_OUTPUT_TYPE_H
