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

#include <graph/kernelspec/DecodeCriticalOps.h>

#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

const char* const kDecodeCriticalSelection = "@decode-critical";

namespace {

// Path masks of the table below. The decode graph is the base of every member; MTP and SPECULATIVE are named where the
// MTP scope audit or the decode builders tie the op to the NextN predictor, the verify window or the commit loop.
constexpr uint8_t kDecode = DECODE_PATH_DECODE;
constexpr uint8_t kDecodeMtp = DECODE_PATH_DECODE | DECODE_PATH_MTP;
constexpr uint8_t kDecodeMtpSpec = DECODE_PATH_DECODE | DECODE_PATH_MTP | DECODE_PATH_SPECULATIVE;

constexpr DecodeCriticalEvidence kMeasured = DecodeCriticalEvidence::MEASURED;
constexpr DecodeCriticalEvidence kDerived = DecodeCriticalEvidence::DERIVED;
constexpr DecodeCriticalEvidence kConditional = DecodeCriticalEvidence::CONDITIONAL;

}  // namespace

const char* decodeCriticalEvidenceName(DecodeCriticalEvidence evidence) {
  switch (evidence) {
    case DecodeCriticalEvidence::MEASURED: return "MEASURED";
    case DecodeCriticalEvidence::DERIVED: return "DERIVED";
    case DecodeCriticalEvidence::CONDITIONAL: return "CONDITIONAL";
  }
  return "UNKNOWN";
}

const char* decodeCriticalRowStatusName(DecodeCriticalRowStatus status) {
  switch (status) {
    case DecodeCriticalRowStatus::ROW: return "ROW";
    case DecodeCriticalRowStatus::NO_ROW: return "NO_ROW";
    case DecodeCriticalRowStatus::ALIAS: return "ALIAS";
  }
  return "UNKNOWN";
}

std::string decodeCriticalPathNames(uint8_t paths) {
  const struct {
    uint8_t bit;
    const char* name;
  } kPaths[] = {{DECODE_PATH_DECODE, "DECODE"}, {DECODE_PATH_MTP, "MTP"}, {DECODE_PATH_SPECULATIVE, "SPECULATIVE"}};
  std::string names;
  for (const auto& path : kPaths) {
    if ((paths & path.bit) == 0) continue;
    if (!names.empty()) names += ",";
    names += path.name;
  }
  return names.empty() ? std::string("-") : names;
}

// The table. Evidence sources, by the names the closure analysis and the MTP scope audit use:
//   op-timing  platform-tests/op-timing/*.csv, the exports of run-benchmark.sh --op-timing (SmolDocling decoder)
//   closure    the transformer / VLM op closure: the GGUF builders (nd4j-ggml architecture/*Architecture.java), the ONNX
//              importer and the GraphOptimizer fusion passes
//   MTP audit  the MTP / speculative scope audit: the native ops the NextN predictor, the verify window and the commit
//              loop depend on
// Ops the closure lists that no decode graph runs (the vision tower and BGE-only ops, ggml_dequantize which runs at
// import) are not members.
const std::vector<DecodeCriticalOp>& decodeCriticalOps() {
  static const std::vector<DecodeCriticalOp> ops = {
      // MEASURED: in an op-timing export of the decode run.
      {"rms_norm", kMeasured, kDecodeMtp,
       "op-timing SLOT_BY_SLOT.csv; ONNX SimplifiedLayerNormalization import; the GGUF builders' RMSNorm fused by "
       "NormalizationFusionOptimizations"},
      {"autoregressive_decode", kMeasured, kDecodeMtpSpec,
       "op-timing OPTIMAL.csv, SLOT_BY_SLOT.csv and WARPS*.csv, one call per run; the decode, verify and commit host "
       "loop (OP_TRAIT_NATIVE_HOST_LOOP)"},
      {"add", kMeasured, kDecode, "op-timing SLOT_BY_SLOT.csv; residual and bias adds of every builder"},
      {"swish_mul", kMeasured, kDecode,
       "op-timing SLOT_BY_SLOT.csv; the SwiGLU feed-forward fused by ActivationFusionOptimizations in the SmolDocling, "
       "Qwen, Gemma, Phi, Mistral and LFM2 graphs"},
      {"skip_rms_norm", kMeasured, kDecode,
       "op-timing SLOT_BY_SLOT.csv; ONNX SkipSimplifiedLayerNormalization import (SmolDocling decoder)"},
      {"matmul", kMeasured, kDecodeMtp,
       "op-timing SLOT_BY_SLOT.csv and TRITON_*.csv; QuantizedLinear.matMul dense path, the predictor eh_proj included"},
      {"stack", kMeasured, kDecode, "op-timing SLOT_BY_SLOT.csv; shape assembly of the decoder and of the builders' head"},
      {"shape_of", kMeasured, kDecode, "op-timing SLOT_BY_SLOT.csv; dynamic-shape plumbing of the ONNX decoder"},
      {"onnx_multi_head_attention", kMeasured, kDecode,
       "op-timing SLOT_BY_SLOT.csv and OPTIMAL.csv; ONNX MultiHeadAttention import (SmolDocling decoder)"},
      {"gather", kMeasured, kDecodeMtp,
       "op-timing TRITON_*.csv; the token embedding lookup of every builder (LLaMAArchitecture sd.gather)"},
      {"fused_rope", kMeasured, kDecodeMtp,
       "op-timing SLOT_BY_SLOT.csv; ONNX RotaryEmbedding import; the LLaMA, Phi, Mistral and LFM2 builders"},
      {"reshape", kMeasured, kDecodeMtp, "op-timing SLOT_BY_SLOT.csv; every builder"},
      {"less", kMeasured, kDecode, "op-timing TRITON_*.csv; ONNX decoder mask construction (Less)"},
      {"tile", kMeasured, kDecode, "op-timing TRITON_*.csv and OPTIMAL.csv; ONNX decoder (Tile)"},
      {"squeeze", kMeasured, kDecode, "op-timing TRITON_*.csv; ONNX decoder (Squeeze)"},
      {"strided_slice", kMeasured, kDecode, "op-timing TRITON_*.csv; ONNX decoder (Slice)"},
      {"range", kMeasured, kDecode, "op-timing TRITON_*.csv; ONNX decoder (Range)"},
      {"ones_as", kMeasured, kDecode, "op-timing TRITON_*.csv; LLaMAArchitecture Qwen3.5 gated-delta path"},
      {"multiply", kMeasured, kDecode, "op-timing TRITON_*.csv; every builder"},
      {"sigmoid", kMeasured, kDecode,
       "op-timing TRITON_*.csv; Qwen3.5 gated attention and gated-delta gating (LLaMAArchitecture)"},
      {"assign", kMeasured, kDecode, "op-timing TRITON_*.csv (SmolDocling decoder)"},
      {"concat", kMeasured, kDecodeMtp,
       "op-timing TRITON_*.csv; decoder concats and the predictor's eh_proj input (MTP audit)"},
      {"equals", kMeasured, kDecode, "op-timing TRITON_*.csv; ONNX decoder (Equal)"},
      {"expand_dims", kMeasured, kDecode, "op-timing TRITON_*.csv; ONNX decoder (Unsqueeze)"},
      {"reshape_no_copy", kMeasured, kDecode, "op-timing TRITON_*.csv and OPTIMAL.csv; the decoder's view reshapes"},
      {"permute", kMeasured, kDecodeMtp, "op-timing TRITON_*.csv; the attention head transposes (MTP audit)"},
      {"subtract", kMeasured, kDecode, "op-timing TRITON_*.csv; ONNX decoder (Sub)"},
      {"token_sample", kMeasured, kDecodeMtpSpec,
       "op-timing TRITON_*.csv; the graph-level sampler of the decode loop (MTP audit: the loop also calls the "
       "tokenSamplePolicy helper directly)"},
      {"cast", kMeasured, kDecode, "op-timing TRITON_*.csv; dtype casts of every builder"},
      {"Where", kMeasured, kDecode, "op-timing TRITON_*.csv; ONNX decoder (Where)"},
      {"create", kMeasured, kDecode, "op-timing TRITON_*.csv; ONNX ConstantOfShape import"},

      // DERIVED: in the default decode graph of every decoder-only builder of the closure (nd4j-ggml LLaMAArchitecture,
      // MistralArchitecture, PhiArchitecture, GemmaArchitecture, LFM2Architecture), built by the builder or added by a
      // stage every decode runs. An op that only some builders or variants emit is CONDITIONAL, whatever evidence backs
      // it.
      {"divide", kDerived, kDecode,
       "the RMSNorm decomposition of every builder (x / sqrt(mean(x^2) + eps): LLaMA, Mistral, Phi, Gemma, LFM2), the "
       "graph the rms_norm fusion rewrites"},
      {"reduce_mean", kDerived, kDecode,
       "the RMSNorm decomposition of every builder (the mean of squares), the graph the rms_norm fusion rewrites"},
      {"transform_float/Sqrt", kDerived, kDecode,
       "the RMSNorm decomposition of every builder (the sqrt of the mean plus eps), the graph the rms_norm fusion "
       "rewrites"},
      {"transform_strict/Swish", kDerived, kDecode,
       "the SwiGLU feed-forward of every builder (LLaMA, Mistral, Phi-3 and later, Gemma, LFM2), the op "
       "ActivationFusionOptimizations fuses into swish_mul"},
      {"dot_product_attention_v2", kDerived, kDecodeMtp,
       "the LLaMA, Phi, Mistral, Gemma and LFM2 builders and AttentionFusionOptimizations: attention of the target and of "
       "the predictor (MTP audit)"},

      // CONDITIONAL: emitted by only some builders or variants, or only under the configuration the evidence text
      // opens with.
      {"zeros_as", kConditional, kDecode,
       "only for Qwen3.5 gated-delta layers: LLaMAArchitecture zero-initialises the recurrent state"},
      {"transform_same/Neg", kConditional, kDecode,
       "only for Qwen3.5 gated-delta layers: LLaMAArchitecture negates the decay term"},
      {"reduce_sum", kConditional, kDecode,
       "only for Qwen3.5 gated-delta layers: LLaMAArchitecture L2 norm of Q and K (sum of squares)"},
      {"softplus", kConditional, kDecode,
       "only for Qwen3.5 gated-delta layers: LLaMAArchitecture gated-delta gating (softplus on the decay input)"},
      {"gated_delta_rule", kConditional, kDecodeMtp,
       "only for Qwen3.5 gated-delta layers: LLaMAArchitecture gated-delta recurrence of the target and of the "
       "predictor trunk (MTP audit)"},
      {"gated_delta_rule_with_prefix", kConditional, kDecodeMtpSpec,
       "only for Qwen3.5 gated-delta layers: LLaMAArchitecture prefix variant, on unless -Dnd4j.mtp.prefixSelect=off "
       "(ModelArchitecture): per-position state checkpoints the accepted-prefix SELECT restores"},
      {"causal_conv1d", kConditional, kDecodeMtp,
       "only for Qwen3.5 gated-delta layers and LFM2 short-conv layers: LLaMAArchitecture gated-delta conv (non-prefix "
       "path) and LFM2Architecture short conv; carries a history state (MTP audit)"},
      {"causal_conv1d_with_prefix", kConditional, kDecodeMtpSpec,
       "only for Qwen3.5 gated-delta layers: LLaMAArchitecture prefix variant of the gated-delta conv, on unless "
       "-Dnd4j.mtp.prefixSelect=off (ModelArchitecture): per-position conv-state checkpoints for the accepted-prefix "
       "SELECT"},
      {"transform_strict/GELU", kConditional, kDecode,
       "only for Phi-2 checkpoints: PhiArchitecture's ungated GELU feed-forward (LLaMAArchitecture emits it for a "
       "checkpoint with no FFN gate tensor too)"},
      {"dual_rope", kConditional, kDecode, "only for Gemma: GemmaArchitecture local/global dual rope"},
      {"slice", kConditional, kDecodeMtp,
       "only for the builders that project the last position: LLaMAArchitecture and LFM2Architecture slice "
       "hidden_last before the head, while the Mistral, Phi and Gemma builders project every position; the MTP audit "
       "lists slice"},
      {"ggml_qmatmul", kConditional, kDecodeMtp,
       "only for GGUFs converted with QuantizationMode.RUNTIME_QUANTIZED_MATMUL (the default DEQUANTIZE_TO_FLOAT16 "
       "emits a dense matmul): QuantizedLinear.matMul emits one ggml_qmatmul per packed weight, the predictor "
       "eh_proj included (MTP audit)"},
      {"kv_scatter", kConditional, kDecodeMtpSpec,
       "only for decoders with past/present KV inputs and outputs (FrozenDecodeStep, the STATIC strategy): "
       "UnifiedKvCacheManager.buildInGraphScatterOps writes each present K/V into the static cache, while the GGUF "
       "builders write their caches inside dot_product_attention_v2 (the MTP audit lists it among the KV writes)"},
      {"kv_cache_quantize", kConditional, kDecode,
       "only with the QUANTIZED KV strategy: GenerationPipeline's cache write, UnifiedKvCacheManager and "
       "QuantizedPagedKVCache quantize every appended K/V (MTP audit: the target's KV, never the predictor's, whose "
       "KV is float in every path; a speculative verify window quantises its own rows inside "
       "dot_product_attention_v2, not through this op)"},
      {"kv_cache_dequantize", kConditional, kDecode,
       "only with the QUANTIZED KV strategy: the read side of the same cache managers (MTP audit: never the "
       "predictor's; the attention read dequantises inside the fused dot_product_attention_v2 kernel)"},
      {"sampling_penalties", kConditional, kDecode,
       "only when repetition or presence penalties are configured: the penalty stage of CompositeSampler"},
      {"typical_p_filter", kConditional, kDecode, "only when typical-p is configured: a CompositeSampler filter stage"},
      {"xtc_filter", kConditional, kDecode, "only when XTC is configured: a CompositeSampler filter stage"},
      {"top_k", kConditional, kDecodeMtp,
       "only when top-k filtering is configured: SamplerUtils / CompositeSampler; the MTP audit lists it in the sampling "
       "chain"},
      {"softmax", kConditional, kDecode,
       "only for MoE models: the RoutedMoeFfn router softmax (the attention softmax is inside the fused attention)"},
      {"fused_mrope", kConditional, kDecode, "only for Qwen3-VL: Qwen3VLArchitecture multimodal rope"},
      {"fused_elementwise_chain", kConditional, kDecode, "only for Gemma4: Gemma4Architecture elementwise chain"},
      {"per_layer_embedding", kConditional, kDecode,
       "only for Gemma checkpoints that carry .ple.weight: GemmaArchitecture per-layer embedding"},
      {"modelopt_fp8_linear", kConditional, kDecodeMtp,
       "only for ModelOpt-quantized checkpoints: QuantizedLinear.matMul with ModelOpt scale tensors, target and "
       "predictor (MTP audit)"},
      {"modelopt_nvfp4_linear", kConditional, kDecodeMtp,
       "only for ModelOpt-quantized checkpoints: QuantizedLinear.matMul with ModelOpt scale tensors, target and "
       "predictor (MTP audit)"},
      {"identity", kConditional, kDecodeMtp,
       "only for GGUFs that bundle an MTP predictor: LLaMAArchitecture exposes the post-norm hidden state as "
       "target_hidden_states through sd.identity when numMtpLayers > 0, and NextNPredictorBuilder identity-exports "
       "the predictor's key and value states (closure: Qwen MTP)"},
  };
  return ops;
}

const DecodeCriticalOp* findDecodeCriticalOp(const std::string& row) {
  for (const DecodeCriticalOp& op : decodeCriticalOps())
    if (row == op.row) return &op;
  return nullptr;
}

std::vector<DecodeCriticalMember> resolveDecodeCriticalSet() {
  registerBuiltinKernelSpecs();
  const KernelSpecRegistry& registry = KernelSpecRegistry::getInstance();
  std::vector<DecodeCriticalMember> members;
  for (const DecodeCriticalOp& op : decodeCriticalOps()) {
    DecodeCriticalMember member;
    member.op = &op;
    const KernelSpec* row = registry.find(std::string(op.row));
    if (row == nullptr) {
      member.status = DecodeCriticalRowStatus::NO_ROW;
    } else if (row->name != op.row) {
      member.status = DecodeCriticalRowStatus::ALIAS;
      member.aliasOf = row->name;
    } else {
      member.status = DecodeCriticalRowStatus::ROW;
      member.row = row;
    }
    members.push_back(member);
  }
  return members;
}

std::vector<std::string> decodeCriticalSetProblems() {
  std::vector<std::string> problems;
  std::set<std::string> seen;
  for (const DecodeCriticalOp& op : decodeCriticalOps()) {
    const std::string name = op.row == nullptr ? std::string() : std::string(op.row);
    if (name.empty()) {
      problems.push_back("an entry has no row name");
      continue;
    }
    if (!seen.insert(name).second) problems.push_back(name + ": listed twice");
    if (op.because == nullptr || op.because[0] == '\0') problems.push_back(name + ": no evidence text");
    if ((op.paths & DECODE_PATH_DECODE) == 0) problems.push_back(name + ": the DECODE path is not set");
  }
  for (const DecodeCriticalMember& member : resolveDecodeCriticalSet())
    if (member.status == DecodeCriticalRowStatus::ALIAS)
      problems.push_back(std::string(member.op->row) + ": an alias of the row '" + member.aliasOf + "'");
  return problems;
}

std::string decodeCriticalMarkerFields(const DecodeCriticalOp& op) {
  return std::string("evidence=") + decodeCriticalEvidenceName(op.evidence) + " paths=" +
         decodeCriticalPathNames(op.paths) + " because=" + op.because;
}

bool rowSelectionHasSetToken(const std::set<std::string>& rows) {
  for (const std::string& row : rows)
    if (!row.empty() && row[0] == '@') return true;
  return false;
}

std::set<std::string> expandRowSelection(const std::set<std::string>& rows) {
  if (!rowSelectionHasSetToken(rows)) return rows;
  std::set<std::string> expanded;
  for (const std::string& row : rows) {
    if (row.empty() || row[0] != '@') {
      expanded.insert(row);
      continue;
    }
    if (row != kDecodeCriticalSelection)
      throw std::runtime_error("unknown row set '" + row + "'; the known set is '" + kDecodeCriticalSelection + "'");
    size_t withRow = 0;
    for (const DecodeCriticalMember& member : resolveDecodeCriticalSet()) {
      if (member.status != DecodeCriticalRowStatus::ROW) continue;
      expanded.insert(member.row->name);
      ++withRow;
    }
    if (withRow == 0) throw std::runtime_error("the row set '" + row + "' resolves no registered row");
  }
  return expanded;
}

}  // namespace kernelspec
}  // namespace sd
