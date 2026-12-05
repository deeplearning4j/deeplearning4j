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

// What an op reads one of its inputs as (ADR-0166, "Input roles"). Its own header, with no includes beyond <cstdint>,
// so the op descriptor (OpDescriptor::inputRole, the one authority) and the slot description
// (kernelspec::SlotOperand::inputRole) share the type without either pulling in the other.

#ifndef LIBND4J_OPS_INPUT_ROLE_H
#define LIBND4J_OPS_INPUT_ROLE_H

#include <cstdint>

namespace sd {
namespace ops {

//   DATA     the default: a payload the op computes on or moves. FP8 legalization gives it the mode's carrier (a UINT8
//            byte view under STORAGE_COPY, FLOAT32 under WIDEN_COMPUTE / ACCUMULATOR); delegation widens it to the
//            device's nearest wider type.
//   INDEX    integer positions into another operand: gather / scatter indices, embedding ids, segment ids.
//   SHAPE    an input read for its shape, never its elements as payload: values that size an output (the op's own
//            shape-value declaration, OpDescriptor::setShapeValueInputs / addShapeValueInputs and their B-argument
//            gate, never declared twice), or an input read only for its shape or rank, declared through addInputRole
//            (reverse_bp's x).
//   CONTROL  values that steer the computation without sizing an output: reverse_bp's axes, slice_bp's begin/size.
// A non-DATA input is read as numbers, so every consumer hands it over as an exact value carrier (its own integer
// storage or a wider integer index type, FLOAT32 for FP8): never a byte view and never the data's compute type.
enum class InputRole : uint8_t { DATA = 0, INDEX = 1, SHAPE = 2, CONTROL = 3 };

inline constexpr bool isDataRole(InputRole role) { return role == InputRole::DATA; }

inline const char* inputRoleName(InputRole role) {
  switch (role) {
    case InputRole::DATA: return "DATA";
    case InputRole::INDEX: return "INDEX";
    case InputRole::SHAPE: return "SHAPE";
    case InputRole::CONTROL: return "CONTROL";
  }
  return "?";
}

}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_OPS_INPUT_ROLE_H
