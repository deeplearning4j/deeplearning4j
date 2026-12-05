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

/**
 * Internal header shared by exactly two translation units:
 * NativePlanCompiler.cpp (classification) and
 * NativeDynamicShapePlan_multidevice.cpp (cross-device homing exclusion).
 * Not included from NativeDynamicShapePlan.h -- this is deliberately small
 * and separate so neither of those two .cpp files' consumers pay for it.
 */
#ifndef LIBND4J_GRAPH_IMPL_ATTENTIONWRITECONTRACT_H
#define LIBND4J_GRAPH_IMPL_ATTENTIONWRITECONTRACT_H

namespace sd {
namespace graph {

struct NativeSlot;

// True when `slot`'s input `inputIndex` is one of the canonical
// write-in-place attention-state inputs: onnx_multi_head_attention's
// past_key/past_value (inputs 4/5, requires numInputs >= 7) or
// dot_product_attention_v2's key/value and INT8 scale caches (inputs
// 5/6/9/10, requires numInputs >= 8). Those kernels write directly into the
// caller's own buffer address, cross-device if needed, so an external input
// wired to one of these specific slot/index pairs must be classified as
// variable/non-placeholder at compile time (NativePlanCompiler.cpp) and must
// never be relocated by cross-device homing
// (NativeDynamicShapePlan_multidevice.cpp's homeWritableStateOnConsumerDevices).
//
// ONE predicate for both call sites so the op-name + input-index contract
// cannot drift between them. The input index is checked explicitly -- an
// op-name match alone is not sufficient, since the same op has other,
// non-cache inputs that do not carry this contract.
bool writesCallerOwnedAttentionState(const NativeSlot& slot, int inputIndex);

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_GRAPH_IMPL_ATTENTIONWRITECONTRACT_H
