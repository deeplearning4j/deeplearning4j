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

// The op traits one call carries at its wired input count. An op's descriptor traits are static
// metadata shared by every arity it accepts; a trait that holds only for some arity is resolved
// here, once, for every consumer that knows the call's inputs: the DSP plan compilers
// (NativePlanCompiler, NativeDynamicShapePlan) for a slot, and the KernelSpec RowGraph walk
// (resolveRowCallShape) for a row-call node. Resolve by trait and arity only, never by op name.
#ifndef LIBND4J_OPTRAITARITY_H
#define LIBND4J_OPTRAITARITY_H

#include <ops/declarable/OpTraits.h>

#include <cstdint>

namespace sd {
namespace ops {

// A ternary-elementwise op called with exactly 3 inputs (Where/where_np/select cond ? x : y) has a
// fixed output shape from its operands' shapes: it is neither data-dependent nor of dynamic output
// size. The same op may carry OP_TRAIT_DATA_DEPENDENT | OP_TRAIT_DYNAMIC_OUTPUT_SIZE for a
// lower-arity form (Where's 1-input coordinate extraction), which those bits describe.
inline uint64_t opTraitsAtArity(uint64_t traits, int numInputs) {
  if ((traits & OP_TRAIT_TERNARY_ELEMENTWISE) != 0 && numInputs == 3)
    traits &= ~(static_cast<uint64_t>(OP_TRAIT_DATA_DEPENDENT) | static_cast<uint64_t>(OP_TRAIT_DYNAMIC_OUTPUT_SIZE));
  return traits;
}

}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_OPTRAITARITY_H
