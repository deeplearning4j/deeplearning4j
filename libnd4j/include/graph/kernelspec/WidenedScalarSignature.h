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

#ifndef LIBND4J_KERNELSPEC_WIDENED_SCALAR_SIGNATURE_H
#define LIBND4J_KERNELSPEC_WIDENED_SCALAR_SIGNATURE_H

// The one statement of the widened operand tuple of the legacy scalar families
// (ADR-0140, array/ScalarOperandTypes.h).
//
// A legacy SCALAR / SCALAR_BOOL op executes in one compute type: x and the scalar
// both convert to it, the functor runs there, and the result is assigned to z once.
// An x that is bool or integer against a scalar of a higher category (a floating
// scalar) therefore computes in the scalar's type, not in x's. The slot binds one
// tensor and reads the scalar from tArg 0 (bindKernelExprTArgInputs,
// KernelExprEmitter.cpp): a bool x against any tArg it does not hold exactly, and an
// integer x against a fractional one, bind a DOUBLE scalar operand, so the operand
// tuple is (BOOL|INTEGER, DOUBLE) -- never the same-dtype (T, T) the legacy rows'
// signatures state.
//
// This header states that one tuple per family:
//   scalar:      (BOOL|INTEGER x, DOUBLE scalar) -> x's type, computed in DOUBLE.
//   scalar_bool: (BOOL|INTEGER x, DOUBLE scalar) -> BOOL, compared in DOUBLE.
// DOUBLE is not written down here as a table entry: widenedScalarComputeType derives
// the compute type from the scalar_operands rule for the exact tuple, and
// admitKernelExpr rejects any tuple whose derived compute type is not the one the
// signature declares.
//
// Header-only and free of KernelSpec.h edits on purpose: KernelSpec.h is included
// by every kernelspec translation unit.

#include <array/DataType.h>
#include <array/ScalarOperandTypes.h>
#include <graph/LegacyOpTypeCodes.h>
#include <graph/kernelspec/KernelSpec.h>

#include <cstdint>
#include <string>
#include <utility>

namespace sd {
namespace kernelspec {

// The x storage types the widened tuple covers: a floating x never widens (a
// floating scalar is x's category, so it takes x's type).
constexpr uint32_t kWidenedScalarXTypes = KDT_INTEGER_TYPES | KDT_BOOL;

constexpr const char* kWidenedScalarNote =
    "x and the scalar operand convert to the widened DOUBLE compute type (ADR-0140), the functor runs there, and the "
    "result narrows to z once";

inline bool isLegacyScalarFamily(int legacyFamily) {
  return legacyFamily == graph::LEGACY_SCALAR || legacyFamily == graph::LEGACY_SCALAR_BOOL;
}

// LegacyScalarOp: (x, scalar) -> x's type. The signature is attached from every
// legacyScalarRow; whether the row's body is the exact equation in DOUBLE compute is
// decided per row by KernelSpec.cpp's resolveWidenedScalarDescription (bodyDescribes
// stays false until then).
inline KernelTypeSignature builtinWidenedScalarSignature() {
  KernelTypeSignature signature;
  signature.inputs = {kWidenedScalarXTypes, KDT_F64};
  signature.sameInputTypes = false;
  signature.output = kWidenedScalarXTypes;
  signature.outputRule = KernelOutputRule::SAME_AS_INPUT0;
  signature.compute = KernelComputeType::DOUBLE;
  signature.note = kWidenedScalarNote;
  return signature;
}

// LegacyScalarBoolOp: (x, scalar) -> BOOL, the twin of the predicate signatures: the
// BOOL result is independent of the dtype the comparison runs in.
inline KernelTypeSignature builtinWidenedScalarBoolSignature() {
  KernelTypeSignature signature = builtinWidenedScalarSignature();
  signature.output = KDT_BOOL;
  signature.outputRule = KernelOutputRule::ANY_IN_MASK;
  signature.independentOutputType = true;
  return signature;
}

// True for exactly the signatures the two builders above produce, on a legacy scalar
// family row. FloorDiv's integer/bool DOUBLE signature (sameInputTypes, both inputs
// the same mask) is a different contract and never matches.
inline bool isWidenedScalarSignature(const KernelSpec& spec, const KernelTypeSignature& signature) {
  return isLegacyScalarFamily(spec.legacyFamily) && spec.numInputs == 2 && signature.inputs.size() == 2 &&
         !signature.sameInputTypes && signature.compute == KernelComputeType::DOUBLE &&
         signature.inputs[1] == KDT_F64 && signature.inputs[0] != 0 &&
         (signature.inputs[0] & ~kWidenedScalarXTypes) == 0;
}

// The compute type ADR-0140 gives the tuple (x, scalar) -> z: scalarBoolOpComputeType
// for a comparison, scalarOpComputeType otherwise.
inline DataType widenedScalarComputeType(int legacyFamily, DataType x, DataType scalar, DataType z) {
  return legacyFamily == graph::LEGACY_SCALAR_BOOL ? scalar_operands::scalarBoolOpComputeType(x, scalar)
                                                   : scalar_operands::scalarOpComputeType(x, scalar, z);
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_WIDENED_SCALAR_SIGNATURE_H
