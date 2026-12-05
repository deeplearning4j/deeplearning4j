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

#ifndef LIBND4J_KERNELSPEC_INTEGRAL_FLOAT_BODY_SIGNATURE_H
#define LIBND4J_KERNELSPEC_INTEGRAL_FLOAT_BODY_SIGNATURE_H

// The one statement of a float kernel run over integral storage.
//
// Some native kernels compute an integer or bool operand in float rather than in the
// operand's own type: ComputeT = is_integral<T> ? float : T (helpers/{cpu,cuda}/adjust_hue,
// adjust_saturation), or float coefficients applied to an integer element (imagesHelpers'
// rgb_to_grs). Every input is read as float, the kernel's arithmetic and its scalar
// arguments are float, and the result is stored to T once through sd::sd_cast
// (types/saturating_cast.h): saturating for an integer T, `!= 0` for bool.
//
// A kernel may instead run its float arithmetic in double: FloorDiv's
// sd_cast<double, Z>(floor(sd_divide<X, Y, double>(x, y))) (op_macros_special.h's
// DECLARE_FLOOR_DIVISION_OP) divides the operands promoted to double and stores through the
// same saturating sd_cast. That is the same form at DOUBLE compute.
//
// As a signature: one shared integer or bool input type T, output T, NATIVE_FLOAT (FLOAT32)
// or DOUBLE compute. The body's own value type -- what its scalar params round to and what
// the compute type resolves from (admitKernelExpr's valueStorage) -- is that float type, not T.
// Each input converts at the read (MapTemplates.h step 1's WIDEN from its own storage) and
// the root converts at the one store (step 4's NARROW), both through the central
// conversions. A STORAGE_ROUND node rounds to the invocation's storage, which is T here, so
// a body this signature describes holds none: in float compute every one of the kernel's
// own rounds is the identity.
//
// Header-only and free of KernelSpec.h edits on purpose: KernelSpec.h is included by every
// kernelspec translation unit.

#include <array/DataType.h>
#include <graph/kernelspec/KernelSpec.h>

#include <cstddef>
#include <cstdint>

namespace sd {
namespace kernelspec {

// The storage types a float kernel can run over this way: a floating T computes in T.
constexpr uint32_t kIntegralFloatBodyTypes = KDT_INTEGER_TYPES | KDT_BOOL;

// The type the body's values and scalar params live in, for the signature's compute type.
inline DataType integralFloatBodyValueType(KernelComputeType compute) {
  return compute == KernelComputeType::DOUBLE ? DataType::DOUBLE : DataType::FLOAT32;
}

constexpr const char* kIntegralFloatBodyNote =
    "every input converts to FLOAT32 at the read, the float kernel runs there, and the result converts to the "
    "inputs' type once at the store";
constexpr const char* kIntegralDoubleBodyNote =
    "every input converts to DOUBLE at the read, the double kernel runs there, and the result converts to the "
    "inputs' type once at the store";

// `numInputs` inputs of one type out of `types` (a subset of kIntegralFloatBodyTypes), and
// an output of that type, computed in `compute` (NATIVE_FLOAT: FLOAT32, or DOUBLE).
inline KernelTypeSignature integralFloatBodySignature(uint32_t types, size_t numInputs,
                                                      KernelComputeType compute = KernelComputeType::NATIVE_FLOAT) {
  KernelTypeSignature signature;
  signature.inputs.assign(numInputs, types);
  signature.sameInputTypes = true;
  signature.output = types;
  signature.outputRule = KernelOutputRule::SAME_AS_INPUT0;
  signature.compute = compute;
  signature.bodyDescribes = true;
  signature.note = compute == KernelComputeType::DOUBLE ? kIntegralDoubleBodyNote : kIntegralFloatBodyNote;
  return signature;
}

// True for exactly the signatures the builder above produces. No other body-describing
// signature has this shape: NATIVE_FLOAT or DOUBLE over one shared input type that is also
// the output is otherwise a claim about float storage only.
inline bool isIntegralFloatBodySignature(const KernelTypeSignature& signature) {
  return signature.bodyDescribes &&
         (signature.compute == KernelComputeType::NATIVE_FLOAT || signature.compute == KernelComputeType::DOUBLE) &&
         signature.sameInputTypes && !signature.independentOutputType &&
         signature.outputRule == KernelOutputRule::SAME_AS_INPUT0 && !signature.inputs.empty() &&
         signature.inputs[0] != 0 && (signature.inputs[0] & ~kIntegralFloatBodyTypes) == 0 &&
         signature.output == signature.inputs[0];
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_INTEGRAL_FLOAT_BODY_SIGNATURE_H
