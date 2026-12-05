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

#ifndef LIBND4J_KERNELSPEC_STAGED_FLOAT_OUTPUT_SIGNATURE_H
#define LIBND4J_KERNELSPEC_STAGED_FLOAT_OUTPUT_SIGNATURE_H

// The one statement of the staged float output contract (ADR-0131's dense
// framework outputs, applied to a caller-provided output of another float type).
//
// A fused LLM kernel whose native helper computes in AggregateType<T>, stores T
// into a dense T-typed staging buffer and then assigns that buffer into the
// caller's output (helpers/{cpu,cuda}/fused_llm_ops: fused_gelu, fused_gelu_bp,
// fused_bias_dropout_residual, and the rotation family through RotationContract)
// leaves z = Z(T(acc)) for an output z of any float type Z: the value rounds to
// the inputs' type T first, then converts to Z. A same-type signature
// (builtinNativeFloatSignature) only states the T -> T diagonal; this signature
// states the whole (T, ..., T) -> Z square over the float types:
//   inputs:  every input one shared float type T (the body's value storage),
//   output:  any float type Z, independent of T (independentOutputType),
//   compute: NATIVE_FLOAT of T, never of Z.
// admitKernelExpr already resolves valueStorage = T and compute =
// nativeFloatCompute(T) for an independentOutputType signature, and the lane's
// store already narrows compute -> Z. What it cannot express by itself is the T
// rounding between them when T is narrower than compute (HALF / BFLOAT16):
// describeMap (RowDispatchSelect.cpp) hands every lane the body with that round
// composed as CONVERT(CONVERT(x, T), compute) (stagedFloatOutputGraph,
// KernelExprMath.h) -- resolved once, centrally, never by a lane. For FLOAT32 /
// DOUBLE inputs the T round is the identity (compute == T) and the store's own
// conversion is the whole contract.
//
// Header-only and free of KernelSpec.h edits on purpose: KernelSpec.h is included
// by every kernelspec translation unit.

#include <array/DataType.h>
#include <graph/kernelspec/KernelSpec.h>

#include <cstdint>

namespace sd {
namespace kernelspec {

constexpr const char* kStagedFloatOutputNote =
    "the native helper computes in AggregateType<T>, stages T densely and assigns it into the caller's output, so a "
    "float output of another type receives Z(T(acc))";

// (T, ..., T) -> Z for float T and Z. Replaces builtinNativeFloatSignature(numInputs)
// on a staged row: it covers that signature's T -> T diagonal unchanged
// (valueStorage == storage there, so describeMap's rewrite never applies).
inline KernelTypeSignature builtinStagedFloatOutputSignature(int numInputs) {
  KernelTypeSignature signature;
  signature.inputs.assign(static_cast<size_t>(numInputs), KDT_FLOAT_TYPES);
  signature.sameInputTypes = true;
  signature.output = KDT_FLOAT_TYPES;
  signature.outputRule = KernelOutputRule::ANY_IN_MASK;
  signature.independentOutputType = true;
  signature.compute = KernelComputeType::NATIVE_FLOAT;
  signature.bodyDescribes = true;
  signature.note = kStagedFloatOutputNote;
  return signature;
}

// True for exactly the signatures builtinStagedFloatOutputSignature produces:
// float same-type inputs, an independent float output mask, NATIVE_FLOAT. No
// predicate (BOOL output), index fold (integer output) or widened-scalar tuple
// matches.
inline bool isStagedFloatOutputSignature(const KernelTypeSignature& signature) {
  if (!signature.independentOutputType || !signature.sameInputTypes ||
      signature.outputRule != KernelOutputRule::ANY_IN_MASK || signature.compute != KernelComputeType::NATIVE_FLOAT ||
      signature.predicateInputs != 0 || signature.indexInputs != 0 || signature.inputs.empty())
    return false;
  if (signature.output == 0 || (signature.output & ~KDT_FLOAT_TYPES) != 0) return false;
  for (uint32_t mask : signature.inputs)
    if (mask == 0 || (mask & ~KDT_FLOAT_TYPES) != 0) return false;
  return true;
}

// Whether a staged invocation needs the explicit T round: the output differs
// from the value type and the value type is narrower than the compute type
// (HALF / BFLOAT16 computing in FLOAT32). FLOAT32 / DOUBLE values compute in
// themselves, where the round is the identity.
inline bool stagedFloatOutputNeedsValueRound(DataType valueStorage, DataType storage, DataType compute) {
  return valueStorage != storage && valueStorage != compute &&
         (valueStorage == DataType::HALF || valueStorage == DataType::BFLOAT16);
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_STAGED_FLOAT_OUTPUT_SIGNATURE_H
