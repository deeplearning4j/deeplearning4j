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

#include <graph/kernelspec/AttentionRegionMapping.h>
#include <graph/kernelspec/ProgramCallAttributes.h>

#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

namespace {
void passThroughAttribute(ProgramApiMapping& mapping, const char* name) {
  mapping.attributes.push_back(ProgramAttributeMap{name, name, ProgramAttribute{}});
}
}  // namespace

AttentionCausalAlignment attentionCausalAlignment(const AttentionContract& c) {
  if (!c.causal) return AttentionCausalAlignment::NONE;
  // Row r sits at key position r + max(seqK - seqQ, 0): with seqK <= seqQ the offset is 0.
  if (c.seqK <= c.seqQ) return AttentionCausalAlignment::TOP_LEFT;
  // One query row sits at the last key and, unwindowed, sees every key.
  if (c.seqQ == 1 && c.window == 0) return AttentionCausalAlignment::NONE;
  return AttentionCausalAlignment::BOTTOM_RIGHT;
}

const char* attentionRegionCacheWriteDecline() {
  return "ATTENTION/1 states no in-place KV-cache write at a device cache position";
}

const char* attentionRegionDualBufferDecline() {
  return "ATTENTION/1 states no ONNX past-KV dual-buffer key/value concatenation";
}

bool projectAttentionRegion(const RowDispatch& d, DispatchProgramMetadata& result) {
  const AttentionContract& c = d.attention;
  if (!c.supported()) {
    result.reason = c.reason;
    return false;
  }
  if (c.gguf) {
    result.reason = attentionRegionCacheWriteDecline();
    return false;
  }
  if (c.dualBuffer) {
    result.reason = attentionRegionDualBufferDecline();
    return false;
  }
  // ATTENTION/1 binds output 0 alone and has no mask role: dot_product_attention's key mask and
  // softmax weights are the staged native-mirror program's (dispatchAttentionFwdStages).
  if (c.keyMaskSrc >= 0 || c.weightsSlot >= 0 || c.queryMaskSrc >= 0 || c.valueMaskSrc >= 0) {
    result.reason = "ATTENTION/1 states no attention query/value/key mask or softmax-weights output";
    return false;
  }
  const int q = dispatchInputOf(d, c.qSrc);
  const int k = dispatchInputOf(d, c.kSrc);
  const int v = dispatchInputOf(d, c.vSrc);
  const int bias = c.hasBias ? dispatchInputOf(d, c.biasSrc) : -1;
  const int out = dispatchOutputOf(d, c.outSlot);
  if (q < 0 || k < 0 || v < 0 || out < 0 || (c.hasBias && bias < 0)) {
    result.reason = "an attention operand or output 0 is not one of the slot's own";
    return false;
  }
  result.semantic = "ATTENTION/1";
  // Every slot input binds in order; the roles say which are Q/K/V/bias. Only output 0 is a
  // result: the contract already proved no other output is read.
  result.variadicInputs = true;
  result.variadicOutputs = true;
  for (size_t i = 0; i < d.slot.inputs.size(); ++i) result.inputs.push_back(static_cast<int>(i));
  result.outputs = {out};
  result.attributes = {
      programInts("attention_causal", {static_cast<LongType>(attentionCausalAlignment(c))}),
      programInts("attention_window", {static_cast<LongType>(c.window)}),
      programInts("attention_layout", {c.qIsBSHD ? 1 : 0, c.kIsBSHD ? 1 : 0}),
      programInts("attention_roles", {q, k, v, bias}),
      programInts("attention_heads", {c.batch, c.qHeads, c.kvHeads, c.seqQ, c.seqK, c.headDim, c.valueDim}),
      programReals("attention_scale", {static_cast<double>(c.scale)}),
      programInts("attention_softmax_policy", {1, attentionNormalizeBeforePv(d.storage) ? 1 : 0})};
  // attention_projection_roles (ADR-0159 central projection gap): projected only, so an
  // unprojected row's attribute set is byte-identical to what this projection produced before
  // this field existed. q/k/v under attention_roles above are then the raw, pre-projection
  // operands; attention_heads is already the post-projection geometry
  // (attentionProjectionGeometry, AttentionContract.cpp).
  if (c.projected) {
    const int wq = dispatchInputOf(d, c.wqSrc);
    const int wk = dispatchInputOf(d, c.wkSrc);
    const int wv = dispatchInputOf(d, c.wvSrc);
    const int wo = dispatchInputOf(d, c.woSrc);
    if (wq < 0 || wk < 0 || wv < 0 || wo < 0) {
      result.reason = "a projected attention weight is not one of the slot's own inputs";
      result.semantic.clear();
      return false;
    }
    result.attributes.push_back(programInts("attention_projection_roles", {wq, wk, wv, wo}));
  }
  return true;
}

const std::vector<const char*>& attentionAttributeReads() {
  static const std::vector<const char*> reads = {"attention_roles", "attention_heads", "attention_scale",
                                                 "attention_softmax_policy"};
  return reads;
}

ProgramApiMapping attentionRegionMapping(const std::string& api, const std::string& entry, int revision,
                                         DataType storage, DataType compute, AttentionCausalAlignment causal,
                                         ProgramRoute route) {
  ProgramApiMapping mapping;
  mapping.semantic = "ATTENTION/1";
  mapping.route = route;
  mapping.api = api;
  mapping.entry = entry;
  mapping.revision = revision;
  // The op's own optional/placeholder inputs vary per call (dot_product_attention_v2's masks and
  // caches, flash_attention's bare Q/K/V): every slot input binds in order (ADR-0159 G6) and
  // attention_roles names the four that matter.
  mapping.variadicOperands = true;
  mapping.variadicResults = true;
  mapping.approximateTranscendental = true;
  mapping.computeTypes = {compute};
  mapping.storageTypes = {storage};
  mapping.constraints = {programInts("compute_type", {static_cast<LongType>(compute)}),
                         programInts("storage_type", {static_cast<LongType>(storage)}),
                         programInts("attention_causal", {static_cast<LongType>(causal)}),
                         programInts("attention_window", {0}),
                         programInts("attention_layout", {1, 1})};
  for (const char* name : attentionAttributeReads()) passThroughAttribute(mapping, name);
  return mapping;
}

AttentionRegion decodeAttentionRegion(const ResolvedProgramCall& call) {
  AttentionRegion region;
  const ProgramAttribute* causal = callAttribute(call, "attention_causal");
  const ProgramAttribute* window = callAttribute(call, "attention_window");
  const ProgramAttribute* layout = callAttribute(call, "attention_layout");
  if (causal == nullptr || causal->integers.size() != 1 || window == nullptr || window->integers.size() != 1 ||
      layout == nullptr || layout->integers.size() != 2) {
    region.reason = "the call carries no complete attention_causal / attention_window / attention_layout";
    return region;
  }
  region.causal = static_cast<AttentionCausalAlignment>(causal->integers[0]);
  region.window = static_cast<int>(window->integers[0]);
  region.qIsBSHD = layout->integers[0] != 0;
  region.kIsBSHD = layout->integers[1] != 0;

  const auto& roles = callInts(call, "attention_roles");
  if (roles.size() != 4) {
    region.reason = "attention_roles must carry exactly 4 roles (q, k, v, bias)";
    return region;
  }
  region.qInput = static_cast<int>(roles[0]);
  region.kInput = static_cast<int>(roles[1]);
  region.vInput = static_cast<int>(roles[2]);
  region.biasInput = static_cast<int>(roles[3]);

  const auto& heads = callInts(call, "attention_heads");
  if (heads.size() != 7) {
    region.reason = "attention_heads must carry exactly 7 extents";
    return region;
  }
  region.batch = static_cast<int>(heads[0]);
  region.qHeads = static_cast<int>(heads[1]);
  region.kvHeads = static_cast<int>(heads[2]);
  region.seqQ = static_cast<int>(heads[3]);
  region.seqK = static_cast<int>(heads[4]);
  region.headDim = static_cast<int>(heads[5]);
  region.valueDim = static_cast<int>(heads[6]);

  const auto& scale = callReals(call, "attention_scale");
  if (scale.size() != 1) {
    region.reason = "attention_scale must carry exactly one value";
    return region;
  }
  region.scale = static_cast<float>(scale[0]);

  const auto& policy = callInts(call, "attention_softmax_policy");
  if (policy.size() != 2) {
    region.reason = "attention_softmax_policy must carry exactly 2 values";
    return region;
  }
  region.fullyExcludedRowIsZero = policy[0] != 0;
  region.normalizeBeforePv = policy[1] != 0;

  // Optional/conditional: only a mapping built for a projected row ever passes this name
  // through (none of the existing ATTENTION/1 mappings do, so this is absent for every call
  // they resolve) -- callAttribute, not the throwing callInts, so an ordinary unprojected call
  // never fails here for an attribute its own mapping was never meant to carry.
  if (const ProgramAttribute* roles = callAttribute(call, "attention_projection_roles")) {
    if (roles->integers.size() == 4) {
      region.projected = true;
      region.wqInput = static_cast<int>(roles->integers[0]);
      region.wkInput = static_cast<int>(roles->integers[1]);
      region.wvInput = static_cast<int>(roles->integers[2]);
      region.woInput = static_cast<int>(roles->integers[3]);
    }
  }
  return region;
}

}  // namespace kernelspec
}  // namespace sd
