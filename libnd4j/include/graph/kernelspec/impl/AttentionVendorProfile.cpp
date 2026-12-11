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

#include <graph/kernelspec/AttentionVendorProfile.h>

namespace sd {
namespace kernelspec {

std::string attentionProfileRejection(const RowDispatch& dispatch, const AttentionVendorProfile& profile) {
  const AttentionContract& c = dispatch.attention;
  if (!c.supported()) return "attention contract: " + c.reason;
  if (c.dualBuffer && !profile.supportsDualBuffer)
    return "ONNX past-KV dual-buffer concatenation is not built by this lowering yet";
  if (c.gguf && !profile.supportsGguf) return "GGUF KV-cache (dpa_v2) write-in-place is not built by this lowering yet";
  if ((!c.qIsBSHD || !c.kIsBSHD) && !profile.supportsNonBshd)
    return "a non-BSHD operand layout is not built by this lowering yet";
  if (c.window != 0 && !profile.supportsWindow) return "sliding-window masking is not built by this lowering yet";
  if (c.hasBias && !profile.supportsBias) return "an additive logits bias is not built by this lowering yet";
  if (c.queryMaskSrc >= 0 || c.valueMaskSrc >= 0) return "query/value mask is not built by this lowering yet";
  if (c.causal && !profile.supportsCausal)
    return "causal masking is not built by this lowering yet (see this function's doc comment)";
  if (c.kvHeads <= 0 || c.qHeads % c.kvHeads != 0) return "qHeads is not an exact multiple of kvHeads";
  if (c.batch <= 0 || c.qHeads <= 0 || c.seqQ <= 0 || c.seqK <= 0 || c.headDim <= 0)
    return "a non-positive attention dimension has no SDPA shape";
  if (dispatch.slot.outputs.empty() || dispatch.slot.outputs.front().type != profile.storageType)
    return "this lowering only builds the storage-type case its profile declares";
  const int qOrdinal = dispatchInputOf(dispatch, c.qSrc);
  const int kOrdinal = dispatchInputOf(dispatch, c.kSrc);
  const int vOrdinal = dispatchInputOf(dispatch, c.vSrc);
  if (qOrdinal < 0 || kOrdinal < 0 || vOrdinal < 0) return "an attention operand is not one of the slot's own operands";
  for (int ordinal : {qOrdinal, kOrdinal, vOrdinal})
    if (dispatch.slot.inputs.at(static_cast<size_t>(ordinal)).type != profile.storageType)
      return "this lowering only builds the storage-type case its profile declares";
  return "";
}

}  // namespace kernelspec
}  // namespace sd
