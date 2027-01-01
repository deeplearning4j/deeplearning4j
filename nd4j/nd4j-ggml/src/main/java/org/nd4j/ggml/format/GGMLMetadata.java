/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.nd4j.ggml.format;

import lombok.Builder;
import lombok.Data;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * High-level metadata container for GGML/GGUF models.
 * Provides a unified interface for accessing model information regardless of the underlying format.
 */
@Data
@Builder
public class GGMLMetadata {

    /**
     * Source file format
     */
    private GGMLFormat format;

    /**
     * GGUF container version (2 or 3 for GGUF; 0 for legacy GGML)
     */
    private int ggufVersion;

    /**
     * GGUF artifact role (e.g. {@code "model"}, {@code "embedding"}, {@code "reranker"},
     * {@code "mmproj-vision"}, {@code "mmproj-audio"}, {@code "adapter:lora"}, {@code "imatrix"})
     */
    private String generalType;

    /**
     * Optional {@code general.size_label} (e.g. {@code "35B-A3B"}, {@code "8B"})
     */
    private String sizeLabel;

    /**
     * Raw GGUF {@code general.file_type} code, or {@code -1} when absent
     */
    @Builder.Default
    private int fileTypeCode = -1;

    /**
     * Decoded GGUF {@code general.file_type} enum, or {@code null} when absent/unknown
     */
    private GGUFFileType fileType;

    /**
     * GGUF {@code general.quantization_version}, or {@code 0} when absent
     */
    private int quantizationVersion;

    /**
     * Split shard index (0-based) and total shard count ({@code 1} for non-split files)
     */
    private int splitNo;

    @Builder.Default
    private int splitCount = 1;

    /**
     * Histogram of tensor {@link GGMLDataType}s present in the file
     */
    @Builder.Default
    private Map<GGMLDataType, Integer> tensorDataTypeCounts = new LinkedHashMap<>();

    /**
     * Model architecture (e.g., "llama", "bert", "gpt2")
     */
    private String architecture;

    /**
     * Model name
     */
    private String modelName;

    /**
     * Number of transformer layers/blocks
     */
    private int numLayers;

    /**
     * Hidden/embedding dimension
     */
    private int hiddenSize;

    /**
     * Intermediate/feed-forward dimension
     */
    private int intermediateSize;

    /**
     * Number of attention heads
     */
    private int numAttentionHeads;

    /**
     * Number of key-value heads (for grouped-query attention)
     */
    private int numKVHeads;

    /**
     * Maximum context/sequence length
     */
    private int contextLength;

    /**
     * Vocabulary size
     */
    private int vocabSize;

    /**
     * Layer norm epsilon
     */
    @Builder.Default
    private float layerNormEpsilon = 1e-5f;

    /**
     * RoPE frequency base
     */
    @Builder.Default
    private float ropeFreqBase = 10000.0f;

    /**
     * RoPE dimension count
     */
    private int ropeDimensionCount;

    /**
     * Explicit attention key dimension (head_dim for K). 0 = not specified.
     */
    private int attentionKeyLength;

    /**
     * Explicit attention value dimension (head_dim for V). 0 = not specified.
     */
    private int attentionValueLength;

    /**
     * Number of experts for MoE models. 0 = not MoE.
     */
    private int expertCount;

    /**
     * Number of experts used per token for MoE models. 0 = not specified.
     */
    private int expertUsedCount;

    /**
     * Per-layer type strings from GGUF metadata (e.g., "linear_attention", "full_attention").
     * Empty list means all layers use the default type for the architecture.
     */
    @Builder.Default
    private List<String> layerTypes = new ArrayList<>();

    /**
     * Full attention interval: every Nth layer is full attention, rest are linear/GDN.
     * 0 means not specified (all layers same type).
     */
    private int fullAttentionInterval;

    /**
     * Per-layer KV head counts. Some architectures (e.g., LFM-2) store head_count_kv
     * as a per-layer array where 0 means the layer has no attention.
     * Null means all layers use the same numKVHeads.
     */
    private List<Integer> kvHeadsPerLayer;

    /**
     * Gated-delta KEY-head count ({@code ssm.group_count}); 0 when the GGUF does not carry it
     * (the key-head hook decides instead).
     */
    private int ssmGroupCount;

    /**
     * Gated-delta VALUE-head count ({@code ssm.time_step_rank}; the {@code ssm_a} vector's length
     * confirms it); 0 when the GGUF does not carry it.
     */
    private int ssmTimeStepRank;

    /** Routed experts' feed-forward width ({@code expert_feed_forward_length}); 0 when absent. */
    private int expertFeedForwardLength;

    /** Shared experts' feed-forward width ({@code expert_shared_feed_forward_length}); 0 when absent. */
    private int expertSharedFeedForwardLength;

    /**
     * The RECURRENT layer indices from GGUF {@code attention.recurrent_layers}, when that array
     * ships; empty when it does not (the {@code full_attention_interval} rule stands).
     */
    private List<Integer> attentionRecurrentLayers;

    /**
     * Fused RoPE pairing: 0 = split-half (dim i rotates with dim i + rotaryDims/2, ggml NEOX),
     * 1 = adjacent (dim 2i rotates with dim 2i + 1, ggml NORM).
     * Determined by architecture name: Qwen, Mistral, Phi get 1. LLaMA, Gemma, Granite get 0.
     */
    private int ropeType;

    /**
     * List of tensor information
     */
    @Builder.Default
    private List<GGMLTensorInfo> tensors = new ArrayList<>();

    /**
     * Raw metadata key-value pairs
     */
    @Builder.Default
    private Map<String, Object> rawMetadata = new HashMap<>();

    /**
     * Tokenizer information
     */
    private TokenizerInfo tokenizerInfo;

    /**
     * Create metadata from a GGUF header
     */
    public static GGMLMetadata fromGGUF(GGUFHeader header, List<GGMLTensorInfo> tensors) {
        List<GGMLTensorInfo> safeTensors = tensors != null ? tensors : new ArrayList<>();
        Map<GGMLDataType, Integer> dtypeCounts = computeTensorDataTypeCounts(safeTensors);
        int fileTypeCode = header.getFileTypeCode();
        return GGMLMetadata.builder()
                .format(GGMLFormat.GGUF)
                .ggufVersion(header.getVersion())
                .generalType(header.getGeneralType())
                .sizeLabel(header.getSizeLabel())
                .fileTypeCode(fileTypeCode)
                .fileType(fileTypeCode >= 0 ? GGUFFileType.fromCode(fileTypeCode) : null)
                .quantizationVersion(header.getQuantizationVersion())
                .splitNo(header.getSplitNo())
                .splitCount(header.getSplitCount())
                .tensorDataTypeCounts(dtypeCounts)
                .architecture(header.getArchitecture())
                .modelName(header.getModelName())
                .numLayers(header.getBlockCount())
                .hiddenSize(header.getEmbeddingLength())
                .intermediateSize(header.getFeedForwardLength())
                .numAttentionHeads(header.getAttentionHeadCount())
                .numKVHeads(header.getAttentionHeadCountKV())
                .contextLength(header.getContextLength())
                .vocabSize(header.getVocabSize())
                .layerNormEpsilon(header.getLayerNormRmsEpsilon())
                .ropeFreqBase(header.getRopeFreqBase())
                .ropeDimensionCount(header.getRopeDimensionCount())
                .ropeType(inferRopeType(header.getArchitecture(), header.getMetadata()))
                .attentionKeyLength(header.getAttentionKeyLength())
                .attentionValueLength(header.getAttentionValueLength())
                .expertCount(header.getExpertCount())
                .expertUsedCount(header.getExpertUsedCount())
                .layerTypes(header.getLayerTypes())
                .fullAttentionInterval(header.getFullAttentionInterval())
                .kvHeadsPerLayer(header.getAttentionHeadCountKVPerLayer())
                .ssmGroupCount(header.getSsmGroupCount())
                .ssmTimeStepRank(header.getSsmTimeStepRank())
                .expertFeedForwardLength(header.getExpertFeedForwardLength())
                .expertSharedFeedForwardLength(header.getExpertSharedFeedForwardLength())
                .attentionRecurrentLayers(header.getAttentionRecurrentLayers())
                .tensors(safeTensors)
                .rawMetadata(header.getMetadata())
                .tokenizerInfo(TokenizerInfo.fromGGUFHeader(header))
                .build();
    }

    private static Map<GGMLDataType, Integer> computeTensorDataTypeCounts(List<GGMLTensorInfo> tensors) {
        Map<GGMLDataType, Integer> counts = new LinkedHashMap<>();
        if (tensors == null) {
            return counts;
        }
        for (GGMLTensorInfo t : tensors) {
            if (t != null && t.getDataType() != null) {
                counts.merge(t.getDataType(), 1, Integer::sum);
            }
        }
        return counts;
    }

    /**
     * Human-readable quantization/type label: declared {@code general.file_type} short name when
     * present, otherwise the dominant quantized tensor type (or dominant float type) in the archive.
     */
    public String getEffectiveQuantizationName() {
        if (fileType != null) {
            return fileType.getShortName();
        }
        if (fileTypeCode >= 0) {
            return GGUFFileType.shortNameForCode(fileTypeCode);
        }
        Map<GGMLDataType, Integer> counts = (tensorDataTypeCounts != null && !tensorDataTypeCounts.isEmpty())
                ? tensorDataTypeCounts
                : computeTensorDataTypeCounts(tensors);
        GGMLDataType bestQuant = null;
        int bestQuantCount = -1;
        GGMLDataType bestAny = null;
        int bestAnyCount = -1;
        for (Map.Entry<GGMLDataType, Integer> entry : counts.entrySet()) {
            GGMLDataType dt = entry.getKey();
            int c = entry.getValue();
            if (c > bestAnyCount) {
                bestAnyCount = c;
                bestAny = dt;
            }
            if (dt.isQuantized() && c > bestQuantCount) {
                bestQuantCount = c;
                bestQuant = dt;
            }
        }
        GGMLDataType chosen = bestQuant != null ? bestQuant : bestAny;
        return chosen != null ? shortTensorTypeName(chosen) : "unknown";
    }

    private static String shortTensorTypeName(GGMLDataType dt) {
        String name = dt.name();
        return name.startsWith("GGML_TYPE_") ? name.substring("GGML_TYPE_".length()) : name;
    }

    /**
     * Returns {@code false} for auxiliary non-standalone GGUF artifacts (LoRA/control-vector adapters,
     * importance matrices, multimodal mmproj projectors, or MTP sidecars) that cannot be imported as a
     * standalone text/embedding model.
     */
    public boolean isStandaloneModel() {
        if (generalType == null || generalType.isEmpty()) {
            return true;
        }
        String gt = generalType.toLowerCase(Locale.ROOT);
        return !gt.startsWith("adapter") && !gt.equals("imatrix") && !gt.startsWith("mmproj") && !gt.startsWith("mtp");
    }

    /**
     * Concise one-line description of the detected GGUF/GGML type, architecture, quantization scheme,
     * dimensions, shard count, and tensor dtype breakdown so users know what is being imported.
     */
    public String describeGgufType() {
        StringBuilder sb = new StringBuilder();
        if (format == GGMLFormat.GGUF) {
            sb.append("GGUF");
            if (ggufVersion > 0) {
                sb.append(" v").append(ggufVersion);
            }
        } else {
            sb.append(format != null ? format.name() : "GGML");
        }
        if (generalType != null && !generalType.isEmpty()) {
            sb.append(" [").append(generalType).append("]");
        }
        if (architecture != null && !architecture.isEmpty()) {
            sb.append(" arch=").append(architecture);
        }
        if (sizeLabel != null && !sizeLabel.isEmpty()) {
            sb.append(" size=").append(sizeLabel);
        }
        String quant = getEffectiveQuantizationName();
        sb.append(" quant=").append(quant);
        if (fileTypeCode >= 0) {
            sb.append(" (file_type=").append(fileTypeCode);
            if (quantizationVersion > 0) {
                sb.append(", qver=").append(quantizationVersion);
            }
            sb.append(")");
        }
        if (numLayers > 0) {
            sb.append(" layers=").append(numLayers);
        }
        if (hiddenSize > 0) {
            sb.append(" hidden=").append(hiddenSize);
        }
        if (expertCount > 0) {
            sb.append(" experts=").append(expertCount);
            if (expertUsedCount > 0) {
                sb.append("(top-").append(expertUsedCount).append(")");
            }
        }
        if (contextLength > 0) {
            sb.append(" ctx=").append(contextLength);
        }
        if (splitCount > 1) {
            sb.append(" shards=").append(splitCount);
        }
        Map<GGMLDataType, Integer> counts = (tensorDataTypeCounts != null && !tensorDataTypeCounts.isEmpty())
                ? tensorDataTypeCounts
                : computeTensorDataTypeCounts(tensors);
        if (!counts.isEmpty()) {
            sb.append(" tensors=").append(tensors != null ? tensors.size() : 0).append(" {");
            int shown = 0;
            for (Map.Entry<GGMLDataType, Integer> entry : counts.entrySet()) {
                if (shown > 0) sb.append(", ");
                if (shown >= 6) {
                    sb.append("...");
                    break;
                }
                sb.append(shortTensorTypeName(entry.getKey())).append(":").append(entry.getValue());
                shown++;
            }
            sb.append("}");
        }
        return sb.toString();
    }

    /**
     * Infer the fused RoPE pairing from the GGUF architecture name, matching llama.cpp:
     * <ul>
     *   <li>{@code 0} = split-half ({@code LLAMA_ROPE_TYPE_NEOX}): Qwen (except Qwen3.5/Qwen3VL IMROPE),
     *       Gemma, Granite, LFM2, Llama4, Phi-3.</li>
     *   <li>{@code 1} = adjacent ({@code LLAMA_ROPE_TYPE_NORM} / 1D {@code IMROPE}): LLaMA 1-3,
     *       Qwen3.5 / Qwen3VL, Mistral, Mixtral, DeepSeek, Yi, InternLM, Phi-2.</li>
     * </ul>
     */
    public static int inferRopeType(String architecture) {
        Integer known = inferKnownRopeType(architecture);
        return known != null ? known : 0;
    }

    /**
     * Infer the fused RoPE pairing from the GGUF architecture name, falling back to
     * base-model provenance ({@code general.base_model.*}, {@code general.finetune},
     * {@code general.name}) when {@code architecture} is not directly recognized.
     */
    public static int inferRopeType(String architecture, Map<String, Object> rawMetadata) {
        Integer known = inferKnownRopeType(architecture);
        if (known != null) {
            return known;
        }
        String baseArch = inferBaseArchitectureFromProvenance(rawMetadata, 0);
        if (baseArch != null) {
            Integer baseRope = inferKnownRopeType(baseArch);
            if (baseRope != null) {
                return baseRope;
            }
        }
        return 0;
    }

    private static Integer inferKnownRopeType(String architecture) {
        if (architecture == null) return null;
        String arch = architecture.toLowerCase(Locale.ROOT);
        // Qwen3.5 / Qwen3VL / Qwen4 use interleaved IMROPE (1D text rotates adjacent pairs = type 1).
        // Qwen / Qwen2 / Qwen3 / Qwen3Next use split-half NEOX (type 0).
        if (arch.contains("qwen35") || arch.contains("qwen3.5") || arch.contains("qwen3vl")
                || arch.contains("qwen4") || arch.contains("sensenova_loop") || arch.contains("sensenova-loop")
                || arch.contains("glm-loop") || arch.contains("glm_loop")
                || arch.contains("glm-dsa") || arch.contains("glm_dsa") || arch.contains("glm_moe_dsa")) {
            return 1;
        }
        if (arch.contains("qwen") || arch.contains("gemma") || arch.contains("granite")
                || arch.contains("llama4") || arch.contains("lfm2") || arch.contains("lfm3")
                || arch.contains("hrm_text") || arch.contains("hrm-text") || arch.contains("phi3")
                || arch.contains("exaone")) {
            return 0;
        }
        // LLaMA 1-3 (GGUF converter permutes Q/K weights to NORM), Ouro GGUF (undo_permute=True),
        // Mistral, Mixtral, Phi-2, DeepSeek, Yi, InternLM, and Muse Glimmer use adjacent pairing (type 1, ggml NORM).
        if (arch.contains("llama") || arch.contains("ouro") || arch.contains("mistral") || arch.contains("mixtral")
                || arch.contains("phi") || arch.contains("deepseek") || arch.contains("yi")
                || arch.contains("internlm") || arch.contains("muse-glimmer")
                || arch.contains("muse_glimmer") || arch.contains("museglimmer")) {
            return 1;
        }
        return null;
    }

    /**
     * Extract ordered base-model provenance hints from GGUF metadata ({@code general.base_model.*},
     * {@code general.finetune}, {@code general.name}, and {@link #modelName}).
     */
    public List<String> getBaseModelHints() {
        List<String> hints = extractBaseModelHints(rawMetadata);
        if (modelName != null && !modelName.trim().isEmpty() && !hints.contains(modelName.trim())) {
            hints.add(modelName.trim());
        }
        return hints;
    }

    /**
     * Extract ordered base-model provenance hints from raw GGUF metadata.
     */
    public static List<String> extractBaseModelHints(Map<String, Object> rawMetadata) {
        if (rawMetadata == null || rawMetadata.isEmpty()) {
            return new ArrayList<>();
        }
        Set<String> hints = new LinkedHashSet<>();
        for (int i = 0; i < 8; i++) {
            String prefix = "general.base_model." + i + ".";
            addMetadataString(rawMetadata, prefix + "name", hints);
            addMetadataString(rawMetadata, prefix + "repo_url", hints);
            addMetadataString(rawMetadata, prefix + "organization", hints);
        }
        addMetadataString(rawMetadata, "general.base_model.name", hints);
        addMetadataString(rawMetadata, "general.base_model.repo_url", hints);
        addMetadataString(rawMetadata, "general.base_model.organization", hints);
        addMetadataString(rawMetadata, "general.finetune", hints);
        addMetadataString(rawMetadata, "general.name", hints);
        return new ArrayList<>(hints);
    }

    private static void addMetadataString(Map<String, Object> rawMetadata, String key, Set<String> out) {
        Object v = rawMetadata.get(key);
        if (v instanceof String) {
            String s = ((String) v).trim();
            if (!s.isEmpty()) {
                out.add(s);
            }
        }
    }

    /**
     * Infer a canonical base architecture key from this checkpoint's base-model provenance metadata,
     * or {@code null} when no safe base family can be identified.
     */
    public String inferBaseArchitectureFromProvenance() {
        for (String hint : getBaseModelHints()) {
            String matched = matchBaseArchitectureHint(hint, expertCount);
            if (matched != null) {
                return matched;
            }
        }
        return null;
    }

    /**
     * Infer a canonical base architecture key from raw GGUF provenance metadata.
     */
    public static String inferBaseArchitectureFromProvenance(Map<String, Object> rawMetadata, int expertCount) {
        for (String hint : extractBaseModelHints(rawMetadata)) {
            String matched = matchBaseArchitectureHint(hint, expertCount);
            if (matched != null) {
                return matched;
            }
        }
        return null;
    }

    /**
     * Map a provenance string (e.g. {@code "meta-llama/Llama-3.1-8B-Instruct"},
     * {@code "LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct"}, {@code "mistralai/Mistral-7B-v0.3"})
     * to a registered GGUF architecture key, failing closed on unimplemented MoE/hybrid/VL variants.
     */
    public static String matchBaseArchitectureHint(String hint, int expertCount) {
        if (hint == null || hint.trim().isEmpty()) {
            return null;
        }
        String h = hint.toLowerCase(Locale.ROOT);

        // Fail closed on explicitly unimplemented or incompatible derivative families
        if (h.contains("gemma3n") || h.contains("gemma-3n") || h.contains("gemma_3n")
                || h.contains("mistral3") || h.contains("mistral-3") || h.contains("mistral_3")
                || h.contains("olmoe") || h.contains("phimoe")
                || h.contains("qwen2moe") || h.contains("qwen3moe")
                || h.contains("qwen2-moe") || h.contains("qwen3-moe")
                || h.contains("qwen2_moe") || h.contains("qwen3_moe")
                || h.contains("qwen2vl") || h.contains("qwen3vlmoe") || h.contains("qwen3-vl-moe")) {
            return null;
        }
        if (h.contains("granite") && (h.contains("hybrid") || h.contains("moe")
                || h.contains("switch") || h.contains("swa"))) {
            return null;
        }
        if (containsToken(h, "moe") && expertCount == 0
                && !h.contains("mixtral") && !h.contains("lfm2") && !h.contains("nemotron")) {
            return null;
        }

        String candidate = null;
        if (h.contains("exaone")) {
            candidate = "exaone";
        } else if (h.contains("muse_glimmer") || h.contains("muse-glimmer") || h.contains("museglimmer")) {
            candidate = "muse-glimmer";
        } else if (h.contains("qwen3-next") || h.contains("qwen3_next") || h.contains("qwen3next")) {
            candidate = "qwen3next";
        } else if (h.contains("qwen3.5") || h.contains("qwen35") || h.contains("qwen-3.5")
                || h.contains("qwen3_5") || h.contains("qwen3.6") || h.contains("qwen36")
                || h.contains("qwen-3.6") || h.contains("qwen3_6")) {
            candidate = expertCount > 0 ? "qwen35moe" : "qwen35";
        } else if (h.contains("qwen4") || h.contains("qwen-4") || h.contains("qwen_4")) {
            candidate = expertCount > 0 ? "qwen4moe" : "qwen4";
        } else if (h.contains("qwen3-vl") || h.contains("qwen3_vl") || h.contains("qwen3vl")
                || h.contains("qwen2.5-vl") || h.contains("qwen2.5_vl") || h.contains("qwen2_vl")) {
            candidate = "qwen3vl";
        } else if (h.contains("qwen3") || h.contains("qwen-3") || h.contains("qwen_3")) {
            candidate = "qwen3";
        } else if (h.contains("qwen2") || h.contains("qwen-2") || h.contains("qwen_2")) {
            candidate = "qwen2";
        } else if (h.contains("qwen")) {
            candidate = "qwen";
        } else if (h.contains("gemma-4") || h.contains("gemma4") || h.contains("gemma_4")) {
            candidate = "gemma4";
        } else if (h.contains("gemma-3") || h.contains("gemma3") || h.contains("gemma_3")) {
            candidate = "gemma3";
        } else if (h.contains("gemma-2") || h.contains("gemma2") || h.contains("gemma_2")) {
            candidate = "gemma2";
        } else if (h.contains("gemma")) {
            candidate = "gemma";
        } else if (h.contains("llama-4") || h.contains("llama4") || h.contains("llama_4")) {
            candidate = "llama4";
        } else if (h.contains("codellama") || h.contains("code-llama") || h.contains("code_llama")) {
            candidate = "codellama";
        } else if (h.contains("llama-3") || h.contains("llama3") || h.contains("llama_3")) {
            candidate = "llama3";
        } else if (h.contains("llama-2") || h.contains("llama2") || h.contains("llama_2")) {
            candidate = "llama2";
        } else if (h.contains("llama")) {
            candidate = "llama";
        } else if (h.contains("mixtral")) {
            candidate = "mixtral";
        } else if (h.contains("nemochonk") || h.contains("nemo-chonk") || h.contains("nemo_chonk")
                || h.contains("mistral-5") || h.contains("mistral5") || h.contains("mistral_5")) {
            candidate = "nemochonk";
        } else if (h.contains("mistral") || h.contains("codestral") || h.contains("ministral")) {
            candidate = "mistral";
        } else if (h.contains("phi-4") || h.contains("phi4") || h.contains("phi_4")) {
            candidate = "phi4";
        } else if (h.contains("phi-3") || h.contains("phi3") || h.contains("phi_3")) {
            candidate = "phi3";
        } else if (h.contains("phi-2") || h.contains("phi2") || h.contains("phi_2")) {
            candidate = "phi2";
        } else if (h.contains("granite")) {
            candidate = "granite";
        } else if (h.contains("olmo-2") || h.contains("olmo2") || h.contains("olmo_2")) {
            candidate = "olmo2";
        } else if (h.contains("olmo")) {
            candidate = "olmo";
        } else if (h.contains("nemotron")) {
            candidate = "nemotron";
        } else if (h.contains("lfm3") || h.contains("lfm-3") || h.contains("lfm_3")) {
            candidate = "lfm3";
        } else if (h.contains("lfm2") || h.contains("lfm-2") || h.contains("lfm_2")) {
            candidate = expertCount > 0 ? "lfm2moe" : "lfm2";
        } else if (h.contains("inkling-2-mini") || h.contains("inkling2_loop") || h.contains("inkling2-loop")) {
            candidate = "inkling2_loop";
        } else if (h.contains("inkling-2") || h.contains("inkling2")) {
            candidate = "inkling2";
        } else if (h.contains("sensenova-loop") || h.contains("sensenova_loop")) {
            candidate = "sensenova_loop";
        } else if (h.contains("glm-5.4") || h.contains("glm_loop") || h.contains("glm-loop")) {
            candidate = "glm-loop";
        } else if (h.contains("glm-dsa") || h.contains("glm_dsa") || h.contains("glm_moe_dsa")
                || h.contains("glm-5.1") || h.contains("glm-5.2")) {
            candidate = "glm-dsa";
        } else if (containsToken(h, "ouro")) {
            candidate = "ouro";
        } else if (h.contains("hrm-text") || h.contains("hrm_text")) {
            candidate = "hrm_text";
        } else if (h.contains("internlm")) {
            candidate = "internlm2";
        } else if (h.contains("deepseek-v3") || h.contains("deepseek_v3") || h.contains("deepseekv3")
                || h.contains("deepseek-r1") || h.contains("deepseek_r1")
                || h.contains("deepseek-v2") || h.contains("deepseek_v2") || h.contains("deepseekv2")) {
            candidate = "deepseek2";
        } else if (h.contains("deepseek")) {
            candidate = "deepseek";
        } else if (h.contains("glm-4") || h.contains("glm4") || h.contains("glm_4") || h.contains("chatglm")) {
            candidate = expertCount > 0 ? "glm4moe" : "glm4";
        } else if (h.contains("openelm")) {
            candidate = "openelm";
        } else if (h.contains("bitnet")) {
            candidate = "bitnet";
        } else if (containsToken(h, "yi")) {
            candidate = "yi";
        }

        if (candidate == null) {
            return null;
        }
        // If the checkpoint declares routed experts, refuse mapping to a dense-only base architecture.
        if (expertCount > 0 && !isMoeArchKey(candidate)) {
            return null;
        }
        return candidate;
    }

    private static boolean isMoeArchKey(String key) {
        return "mixtral".equals(key) || "llama4".equals(key) || "deepseek2".equals(key)
                || "qwen3next".equals(key) || "qwen35moe".equals(key) || "qwen4moe".equals(key)
                || "glm4moe".equals(key) || "nemotron".equals(key) || "lfm2moe".equals(key);
    }

    private static boolean containsToken(String text, String token) {
        int idx = 0;
        int len = token.length();
        while ((idx = text.indexOf(token, idx)) >= 0) {
            boolean startOk = idx == 0 || !Character.isLetterOrDigit(text.charAt(idx - 1));
            int end = idx + len;
            boolean endOk = end == text.length() || !Character.isLetterOrDigit(text.charAt(end));
            if (startOk && endOk) {
                return true;
            }
            idx += len;
        }
        return false;
    }

    /**
     * Create metadata from a legacy GGML header
     */
    public static GGMLMetadata fromGGML(GGMLHeader header, List<GGMLTensorInfo> tensors) {
        return GGMLMetadata.builder()
                .format(GGMLFormat.GGML)
                .architecture(inferArchitectureFromTensors(tensors))
                .numLayers(header.getNumLayers())
                .hiddenSize(header.getEmbeddingSize())
                .numAttentionHeads(header.getNumHeads())
                .numKVHeads(header.getNumKVHeads() > 0 ? header.getNumKVHeads() : header.getNumHeads())
                .contextLength(header.getContextLength())
                .vocabSize(header.getVocabSize())
                .tensors(tensors != null ? tensors : new ArrayList<>())
                .build();
    }

    /**
     * Try to infer the architecture from tensor names
     */
    private static String inferArchitectureFromTensors(List<GGMLTensorInfo> tensors) {
        if (tensors == null || tensors.isEmpty()) {
            return "unknown";
        }

        for (GGMLTensorInfo tensor : tensors) {
            String name = tensor.getName().toLowerCase(Locale.ROOT);

            // LLaMA-style naming
            if (name.contains("blk.") && name.contains("attn_q")) {
                return "llama";
            }

            // BERT-style naming
            if (name.contains("encoder.layer") || name.contains("bert")) {
                return "bert";
            }

            // GPT-2 style naming
            if (name.contains("h.") && name.contains("attn.c_attn")) {
                return "gpt2";
            }

            // Falcon-style naming
            if (name.contains("transformer.h") && name.contains("self_attention")) {
                return "falcon";
            }
        }

        return "unknown";
    }

    /**
     * Number of bundled NextN/MTP predictor layers declared by the GGUF.
     * llama.cpp includes these appended predictor blocks in {@code block_count},
     * so callers must subtract this value when constructing the target trunk.
     */
    public int getNumMtpLayers() {
        if (architecture == null || rawMetadata == null) {
            return 0;
        }
        Object value = rawMetadata.get(architecture + ".nextn_predict_layers");
        return value instanceof Number ? Math.max(0, ((Number) value).intValue()) : 0;
    }

    /**
     * Raw GGUF scalar {@code <architecture>.<suffix>} (e.g. {@code attention.kv_lora_rank}) as an int.
     *
     * @param suffix   key below the architecture prefix
     * @param fallback value returned when the key is absent or not numeric
     */
    public int getArchInt(String suffix, int fallback) {
        Object value = rawArchValue(suffix);
        return value instanceof Number ? ((Number) value).intValue() : fallback;
    }

    /**
     * Raw GGUF scalar {@code <architecture>.<suffix>} (e.g. {@code expert_weights_scale}) as a float.
     *
     * @param suffix   key below the architecture prefix
     * @param fallback value returned when the key is absent or not numeric
     */
    public float getArchFloat(String suffix, float fallback) {
        Object value = rawArchValue(suffix);
        return value instanceof Number ? ((Number) value).floatValue() : fallback;
    }

    /**
     * Raw GGUF boolean {@code <architecture>.<suffix>} (e.g. {@code expert_weights_norm}). GGUF writers
     * store booleans either as BOOL or as a 0/1 integer; both are accepted.
     *
     * @param suffix   key below the architecture prefix
     * @param fallback value returned when the key is absent or neither boolean nor numeric
     */
    public boolean getArchBoolean(String suffix, boolean fallback) {
        Object value = rawArchValue(suffix);
        if (value instanceof Boolean) {
            return ((Boolean) value).booleanValue();
        }
        return value instanceof Number ? ((Number) value).intValue() != 0 : fallback;
    }

    /**
     * Raw GGUF string {@code <architecture>.<suffix>} (e.g. {@code rope.scaling.type}), or null.
     */
    public String getArchString(String suffix) {
        Object value = rawArchValue(suffix);
        return value instanceof String ? (String) value : null;
    }

    /** Whether the GGUF declares {@code <architecture>.<suffix>}. */
    public boolean hasArchKey(String suffix) {
        return rawArchValue(suffix) != null;
    }

    /** Raw GGUF integer array {@code <architecture>.<suffix>}, or empty list when absent. */
    public List<Integer> getArchIntList(String suffix) {
        Object raw = rawArchValue(suffix);
        if (raw == null) {
            return Collections.emptyList();
        }
        List<Integer> out = new ArrayList<>();
        if (raw instanceof int[]) {
            for (int v : (int[]) raw) {
                out.add(v);
            }
        } else if (raw instanceof long[]) {
            for (long v : (long[]) raw) {
                out.add((int) v);
            }
        } else if (raw instanceof List) {
            for (Object entry : (List<?>) raw) {
                if (entry instanceof Number) {
                    out.add(((Number) entry).intValue());
                }
            }
        }
        return out;
    }

    /** Raw GGUF 64-bit integer array {@code <architecture>.<suffix>}, or empty list when absent. */
    public List<Long> getArchLongList(String suffix) {
        Object raw = rawArchValue(suffix);
        if (raw == null) {
            return Collections.emptyList();
        }
        List<Long> out = new ArrayList<>();
        if (raw instanceof long[]) {
            for (long v : (long[]) raw) {
                out.add(v);
            }
        } else if (raw instanceof int[]) {
            for (int v : (int[]) raw) {
                out.add((long) v);
            }
        } else if (raw instanceof List) {
            for (Object entry : (List<?>) raw) {
                if (entry instanceof Number) {
                    out.add(((Number) entry).longValue());
                }
            }
        }
        return out;
    }

    private Object rawArchValue(String suffix) {
        if (architecture == null || rawMetadata == null) {
            return null;
        }
        return rawMetadata.get(architecture + "." + suffix);
    }

    /**
     * Get the head dimension (hidden_size / num_heads)
     */
    public int getHeadDimension() {
        if (numAttentionHeads == 0) return 0;
        return hiddenSize / numAttentionHeads;
    }

    /**
     * Check if this model uses grouped-query attention
     */
    public boolean hasGroupedQueryAttention() {
        return numKVHeads > 0 && numKVHeads < numAttentionHeads;
    }

    /**
     * Get a tensor by name
     */
    public GGMLTensorInfo getTensor(String name) {
        for (GGMLTensorInfo tensor : tensors) {
            if (tensor.getName().equals(name)) {
                return tensor;
            }
        }
        return null;
    }

    /**
     * Get all tensors matching a pattern
     */
    public List<GGMLTensorInfo> getTensorsMatching(String pattern) {
        List<GGMLTensorInfo> result = new ArrayList<>();
        for (GGMLTensorInfo tensor : tensors) {
            if (tensor.getName().matches(pattern)) {
                result.add(tensor);
            }
        }
        return result;
    }

    /**
     * Calculate the total model size in bytes
     */
    public long getTotalModelSize() {
        long total = 0;
        for (GGMLTensorInfo tensor : tensors) {
            total += tensor.getDataSize();
        }
        return total;
    }

    /**
     * Calculate the total number of parameters
     */
    public long getTotalParameters() {
        long total = 0;
        for (GGMLTensorInfo tensor : tensors) {
            total += tensor.getNumElements();
        }
        return total;
    }

    /**
     * Tokenizer information
     */
    @Data
    @Builder
    public static class TokenizerInfo {
        private String model;
        private List<String> tokens;
        private float[] scores;
        private int[] tokenTypes;
        private int bosTokenId;
        private int eosTokenId;
        @Builder.Default
        private int eotTokenId = -1;
        private int padTokenId;
        private int unkTokenId;
        /** Jinja2 chat template from GGUF metadata (null if not present) */
        private String chatTemplate;
        /**
         * Declared {@code tokenizer.ggml.add_bos_token} flag. {@code null} means the GGUF
         * metadata does not declare the flag; callers must fall back to tokenizer-config or
         * post-processor inspection rather than assuming a default.
         */
        private Boolean addBosToken;

        public static TokenizerInfo fromGGUFHeader(GGUFHeader header) {
            return TokenizerInfo.builder()
                    .model(header.getTokenizerModel())
                    .tokens(header.getTokens())
                    .bosTokenId(header.getBosTokenId())
                    .eosTokenId(header.getEosTokenId())
                    .eotTokenId(header.getEotTokenId())
                    .padTokenId(header.getPadTokenId())
                    .chatTemplate(header.getChatTemplate())
                    .addBosToken(header.getAddBosToken())
                    .build();
        }
    }
}
