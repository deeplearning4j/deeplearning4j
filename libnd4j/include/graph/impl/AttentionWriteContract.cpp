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

#include <graph/impl/AttentionWriteContract.h>

#include <graph/NativeDynamicShapePlan.h>

#include <string>

namespace sd {
namespace graph {

bool writesCallerOwnedAttentionState(const NativeSlot& slot, int inputIndex) {
  if (slot.ident.op == nullptr) return false;
  ops::OpDescriptor* descriptor = slot.ident.op->getOpDescriptor();
  // The op's input-write argument gate applies to its caller-owned writes too: gated_delta_rule
  // writes its state only in the commit form (iArg 0 == 1); with the gate closed the state is
  // read-only, and a fresh state array per call must stay a staged placeholder. Ops without a
  // gate (dot_product_attention_v2, onnx_multi_head_attention) are unaffected.
  return descriptor != nullptr && descriptor->writesCallerOwnedState(inputIndex, slot.wiring.numInputs) &&
         descriptor->inputWritesEnabled(slot.args.iArgs, slot.args.numIArgs);
}

}  // namespace graph
}  // namespace sd
