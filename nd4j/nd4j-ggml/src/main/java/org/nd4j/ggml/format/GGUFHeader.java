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
import java.util.List;
import java.util.Map;

/**
 * GGUF file header containing metadata and model information.
 */
@Data
@Builder
public class GGUFHeader {

    /**
     * Magic number (should be 0x46554747 for 'GGUF')
     */
    private int magic;

    /**
     * GGUF format version (1, 2, or 3)
     */
    private int version;

    /**
     * Number of tensors in the file
     */
    private long tensorCount;

    /**
     * Number of key-value metadata pairs
     */
    private long metadataKVCount;

    /**
     * Parsed key-value metadata
     */
    @Builder.Default
    private Map<String, Object> metadata = new HashMap<>();

    // Standard metadata key constants
    public static final String KEY_GENERAL_TYPE = "general.type";
    public static final String KEY_GENERAL_ARCHITECTURE = "general.architecture";
    public static final String KEY_GENERAL_NAME = "general.name";
    public static final String KEY_GENERAL_SIZE_LABEL = "general.size_label";
    public static final String KEY_GENERAL_AUTHOR = "general.author";
    public static final String KEY_GENERAL_DESCRIPTION = "general.description";
    public static final String KEY_GENERAL_FILE_TYPE = "general.file_type";
    public static final String KEY_GENERAL_QUANTIZATION_VERSION = "general.quantization_version";
    public static final String KEY_GENERAL_ALIGNMENT = "general.alignment";
    public static final String KEY_ADAPTER_TYPE = "adapter.type";

    // Split GGUF keys (llama.cpp multi-shard GGUF spec)
    public static final String KEY_SPLIT_NO = "split.no";
    public static final String KEY_SPLIT_COUNT = "split.count";
    public static final String KEY_SPLIT_TENSORS_COUNT = "split.tensors.count";

    // Architecture-specific keys (prefix with architecture name)
    public static final String KEY_CONTEXT_LENGTH = ".context_length";
    public static final String KEY_EMBEDDING_LENGTH = ".embedding_length";
    public static final String KEY_BLOCK_COUNT = ".block_count";
    public static final String KEY_FEED_FORWARD_LENGTH = ".feed_forward_length";
    public static final String KEY_ATTENTION_HEAD_COUNT = ".attention.head_count";
    public static final String KEY_ATTENTION_HEAD_COUNT_KV = ".attention.head_count_kv";
    public static final String KEY_ATTENTION_LAYER_NORM_RMS_EPS = ".attention.layer_norm_rms_epsilon";
    public static final String KEY_ROPE_FREQ_BASE = ".rope.freq_base";
    public static final String KEY_ROPE_DIMENSION_COUNT = ".rope.dimension_count";
    public static final String KEY_VOCAB_SIZE = ".vocab_size";
    public static final String KEY_ATTENTION_KEY_LENGTH = ".attention.key_length";
    public static final String KEY_ATTENTION_VALUE_LENGTH = ".attention.value_length";
    public static final String KEY_EXPERT_COUNT = ".expert_count";
    public static final String KEY_EXPERT_USED_COUNT = ".expert_used_count";
    public static final String KEY_LAYER_TYPES = ".layer_types";
    public static final String KEY_FULL_ATTENTION_INTERVAL = ".full_attention_interval";
    public static final String KEY_SSM_CONV_KERNEL = ".ssm.conv_kernel";
    public static final String KEY_SSM_STATE_SIZE = ".ssm.state_size";
    public static final String KEY_SSM_GROUP_COUNT = ".ssm.group_count";
    public static final String KEY_SSM_TIME_STEP_RANK = ".ssm.time_step_rank";
    public static final String KEY_SSM_INNER_SIZE = ".ssm.inner_size";
    public static final String KEY_EXPERT_FEED_FORWARD_LENGTH = ".expert_feed_forward_length";
    public static final String KEY_EXPERT_SHARED_FEED_FORWARD_LENGTH = ".expert_shared_feed_forward_length";
    public static final String KEY_ATTENTION_RECURRENT_LAYERS = ".attention.recurrent_layers";
    public static final String KEY_HYPER_CONNECTION_COUNT = ".hyper_connection.count";
    public static final String KEY_HYPER_CONNECTION_LOW_RANK = ".hyper_connection.low_rank";
    public static final String KEY_ATTENTION_INDEXER_HEAD_COUNT = ".attention.indexer.head_count";
    public static final String KEY_ATTENTION_INDEXER_KEY_LENGTH = ".attention.indexer.key_length";
    public static final String KEY_ATTENTION_INDEXER_TOP_K = ".attention.indexer.top_k";
    public static final String KEY_ATTENTION_INDEXER_KPOOL = ".attention.indexer.kpool";
    public static final String KEY_ATTENTION_COMPRESS_RATIOS = ".attention.compress_ratios";
    public static final String KEY_PLE_LAYERS = ".ple.layers";
    public static final String KEY_PLE_NGRAM_SIZE = ".ple.ngram_size";
    public static final String KEY_PLE_HEADS_PER_NGRAM = ".ple.heads_per_ngram";
    public static final String KEY_PLE_CONV_KERNEL = ".ple.conv_kernel";
    public static final String KEY_PLE_LAYER_MULTIPLIERS = ".ple.layer_multipliers";
    public static final String KEY_PLE_HEAD_OFFSETS = ".ple.head_offsets";
    public static final String KEY_PLE_HEAD_VOCAB_SIZES = ".ple.head_vocab_sizes";
    public static final String KEY_PLE_EOS_TOKEN_ID = ".ple.eos_token_id";
    public static final String KEY_PLE_IMAGE_TOKEN_ID = ".ple.image_token_id";
    public static final String KEY_EMBEDDING_LENGTH_PER_LAYER = ".embedding_length_per_layer_input";
    public static final String KEY_ROPE_DIMENSION_SECTIONS = ".rope.dimension_sections";

    // Tokenizer keys
    public static final String KEY_TOKENIZER_MODEL = "tokenizer.ggml.model";
    public static final String KEY_TOKENIZER_TOKENS = "tokenizer.ggml.tokens";
    public static final String KEY_TOKENIZER_SCORES = "tokenizer.ggml.scores";
    public static final String KEY_TOKENIZER_TOKEN_TYPE = "tokenizer.ggml.token_type";
    public static final String KEY_TOKENIZER_BOS_ID = "tokenizer.ggml.bos_token_id";
    public static final String KEY_TOKENIZER_EOS_ID = "tokenizer.ggml.eos_token_id";
    public static final String KEY_TOKENIZER_EOT_ID = "tokenizer.ggml.eot_token_id";
    public static final String KEY_TOKENIZER_PAD_ID = "tokenizer.ggml.padding_token_id";
    public static final String KEY_TOKENIZER_CHAT_TEMPLATE = "tokenizer.chat_template";
    public static final String KEY_TOKENIZER_ADD_BOS_TOKEN = "tokenizer.ggml.add_bos_token";
    public static final String KEY_TOKENIZER_ADD_EOS_TOKEN = "tokenizer.ggml.add_eos_token";

    /**
     * Get the model architecture name (e.g., "llama", "bert", "gpt2")
     */
    public String getArchitecture() {
        return getMetadataString(KEY_GENERAL_ARCHITECTURE);
    }

    /**
     * Get the model name
     */
    public String getModelName() {
        return getMetadataString(KEY_GENERAL_NAME);
    }

    /**
     * Get the GGUF artifact role:
     * <ul>
     *   <li>{@code "adapter:lora"} / {@code "adapter:control_vector"} / {@code "adapter"} for LoRA or steering adapters</li>
     *   <li>{@code "imatrix"} for quantization importance matrices</li>
     *   <li>{@code "mmproj-vision"} / {@code "mmproj-audio"} / {@code "mmproj-vision+audio"} / {@code "mmproj"} for multimodal projectors</li>
     *   <li>{@code "reranker"} / {@code "embedding"} for encoder/pooling models</li>
     *   <li>{@code "model"} for standard generative models</li>
     * </ul>
     */
    public String getGeneralType() {
        String declared = getMetadataString(KEY_GENERAL_TYPE);
        String adapterType = getMetadataString(KEY_ADAPTER_TYPE);
        if ("adapter".equalsIgnoreCase(declared) || (adapterType != null && !adapterType.isEmpty())) {
            return (adapterType != null && !adapterType.isEmpty()) ? ("adapter:" + adapterType) : "adapter";
        }
        if ("imatrix".equalsIgnoreCase(declared)) {
            return "imatrix";
        }
        String arch = getArchitecture();
        boolean hasVision = Boolean.TRUE.equals(metadata.get("clip.has_vision_encoder"));
        boolean hasAudio = Boolean.TRUE.equals(metadata.get("clip.has_audio_encoder"));
        if ("clip".equalsIgnoreCase(arch) || hasVision || hasAudio) {
            if (hasVision && hasAudio) return "mmproj-vision+audio";
            if (hasAudio) return "mmproj-audio";
            if (hasVision) return "mmproj-vision";
            return "mmproj";
        }
        if (declared != null && !declared.isEmpty() && !"model".equalsIgnoreCase(declared)) {
            return declared;
        }
        if (arch != null) {
            int poolingType = getMetadataInt(arch + ".pooling_type", 0);
            if (poolingType == 4) {
                return "reranker";
            }
            if (poolingType > 0 || "bert".equalsIgnoreCase(arch) || "nomic-bert".equalsIgnoreCase(arch)
                    || "jina-bert-v2".equalsIgnoreCase(arch)) {
                return "embedding";
            }
        }
        return "model";
    }

    /**
     * Get {@code general.size_label} (e.g. {@code "35B-A3B"}, {@code "8B"}), or {@code null} if absent.
     */
    public String getSizeLabel() {
        return getMetadataString(KEY_GENERAL_SIZE_LABEL);
    }

    /**
     * Get the raw {@code general.file_type} code, or {@code -1} if absent.
     */
    public int getFileTypeCode() {
        return getMetadataInt(KEY_GENERAL_FILE_TYPE, -1);
    }

    /**
     * Resolve the declared {@code general.file_type} enum, or {@code null} if absent/unknown.
     */
    public GGUFFileType getFileType() {
        int code = getFileTypeCode();
        return code >= 0 ? GGUFFileType.fromCode(code) : null;
    }

    /**
     * Get {@code general.quantization_version}, or {@code 0} if absent.
     */
    public int getQuantizationVersion() {
        return getMetadataInt(KEY_GENERAL_QUANTIZATION_VERSION, 0);
    }

    /**
     * Get split shard index ({@code split.no}, 0-based), or {@code 0} for single-file GGUFs.
     */
    public int getSplitNo() {
        return getMetadataInt(KEY_SPLIT_NO, 0);
    }

    /**
     * Get total split shard count ({@code split.count}), or {@code 1} for single-file GGUFs.
     */
    public int getSplitCount() {
        return Math.max(1, getMetadataInt(KEY_SPLIT_COUNT, 1));
    }

    /**
     * Get the context length for the model
     */
    public int getContextLength() {
        String arch = getArchitecture();
        if (arch == null) return 0;
        return getMetadataInt(arch + KEY_CONTEXT_LENGTH, 0);
    }

    /**
     * Get the embedding/hidden size
     */
    public int getEmbeddingLength() {
        String arch = getArchitecture();
        if (arch == null) return 0;
        return getMetadataInt(arch + KEY_EMBEDDING_LENGTH, 0);
    }

    /**
     * Get the number of transformer blocks/layers
     */
    public int getBlockCount() {
        String arch = getArchitecture();
        if (arch == null) return 0;
        return getMetadataInt(arch + KEY_BLOCK_COUNT, 0);
    }

    /**
     * Get the feed-forward network dimension
     */
    public int getFeedForwardLength() {
        String arch = getArchitecture();
        if (arch == null) return 0;
        return getMetadataInt(arch + KEY_FEED_FORWARD_LENGTH, 0);
    }

    /**
     * Get the number of attention heads
     */
    public int getAttentionHeadCount() {
        String arch = getArchitecture();
        if (arch == null) return 0;
        return getMetadataInt(arch + KEY_ATTENTION_HEAD_COUNT, 0);
    }

    /**
     * Get the number of key-value attention heads (for grouped-query attention).
     * If the GGUF metadata stores a per-layer array (as in LFM-2), this returns
     * the first non-zero entry, or falls back to the full head count.
     */
    public int getAttentionHeadCountKV() {
        String arch = getArchitecture();
        if (arch == null) return getAttentionHeadCount();
        Object raw = metadata.get(arch + KEY_ATTENTION_HEAD_COUNT_KV);
        if (raw instanceof Number) {
            int kvHeads = ((Number) raw).intValue();
            return kvHeads > 0 ? kvHeads : getAttentionHeadCount();
        }
        // GGUFReader.readArray() returns primitive int[] for INT32/UINT32 arrays
        if (raw instanceof int[]) {
            for (int val : (int[]) raw) {
                if (val > 0) return val;
            }
        }
        if (raw instanceof long[]) {
            for (long val : (long[]) raw) {
                if (val > 0) return (int) val;
            }
        }
        if (raw instanceof List) {
            List<?> perLayer = (List<?>) raw;
            for (Object entry : perLayer) {
                if (entry instanceof Number) {
                    int val = ((Number) entry).intValue();
                    if (val > 0) return val;
                }
            }
        }
        return getAttentionHeadCount();
    }

    /**
     * Get the per-layer KV head count array.
     * Some architectures (e.g., LFM-2) store head_count_kv as a per-layer array
     * where 0 means the layer has no attention. Returns null if the metadata
     * is a scalar or absent.
     */
    @SuppressWarnings("unchecked")
    public List<Integer> getAttentionHeadCountKVPerLayer() {
        String arch = getArchitecture();
        if (arch == null) return null;
        Object raw = metadata.get(arch + KEY_ATTENTION_HEAD_COUNT_KV);
        // GGUFReader.readArray() returns primitive int[] for INT32/UINT32 arrays
        if (raw instanceof int[]) {
            int[] arr = (int[]) raw;
            List<Integer> result = new ArrayList<>(arr.length);
            for (int v : arr) result.add(v);
            return result;
        }
        if (raw instanceof long[]) {
            long[] arr = (long[]) raw;
            List<Integer> result = new ArrayList<>(arr.length);
            for (long v : arr) result.add((int) v);
            return result;
        }
        if (raw instanceof List) {
            List<?> perLayer = (List<?>) raw;
            List<Integer> result = new ArrayList<>(perLayer.size());
            for (Object entry : perLayer) {
                if (entry instanceof Number) {
                    result.add(((Number) entry).intValue());
                } else {
                    result.add(0);
                }
            }
            return result;
        }
        return null;
    }

    /**
     * Get the RMS layer norm epsilon
     */
    public float getLayerNormRmsEpsilon() {
        String arch = getArchitecture();
        if (arch == null) return 1e-5f;
        return getMetadataFloat(arch + KEY_ATTENTION_LAYER_NORM_RMS_EPS, 1e-5f);
    }

    /**
     * Get the RoPE frequency base
     */
    public float getRopeFreqBase() {
        String arch = getArchitecture();
        if (arch == null) return 10000.0f;
        return getMetadataFloat(arch + KEY_ROPE_FREQ_BASE, 10000.0f);
    }

    /**
     * Get the vocabulary size
     */
    public int getVocabSize() {
        String arch = getArchitecture();
        if (arch != null) {
            int declared = getMetadataInt(arch + KEY_VOCAB_SIZE, 0);
            if (declared > 0) return declared;
        }
        // Many GGUFs (e.g. qwen35) omit <arch>.vocab_size — per the GGUF spec the
        // vocabulary is then defined by the embedded tokenizer's token list. Note
        // this counts the EMBEDDING rows, which may exceed the usable tokenizer
        // vocabulary (padding rows); tokenizer.json remains the decode authority.
        Object tokens = getMetadata() != null ? getMetadata().get("tokenizer.ggml.tokens") : null;
        if (tokens instanceof java.util.List) {
            return ((java.util.List<?>) tokens).size();
        }
        if (tokens instanceof Object[]) {
            return ((Object[]) tokens).length;
        }
        return 0;
    }

    /**
     * Get the tokenizer model type (e.g., "llama", "gpt2", "bert")
     */
    public String getTokenizerModel() {
        return getMetadataString(KEY_TOKENIZER_MODEL);
    }

    /**
     * Get the token vocabulary as a list of strings
     */
    @SuppressWarnings("unchecked")
    public List<String> getTokens() {
        Object tokens = metadata.get(KEY_TOKENIZER_TOKENS);
        if (tokens instanceof List) {
            return (List<String>) tokens;
        }
        return Collections.emptyList();
    }

    /**
     * Get the BOS (beginning of sequence) token ID
     */
    public int getBosTokenId() {
        return getMetadataInt(KEY_TOKENIZER_BOS_ID, -1);
    }

    /**
     * Get the EOS (end of sequence) token ID
     */
    public int getEosTokenId() {
        return getMetadataInt(KEY_TOKENIZER_EOS_ID, -1);
    }

    /**
     * Get the EOT (end of turn) token ID declared by the model metadata, or {@code -1} if absent.
     */
    public int getEotTokenId() {
        return getMetadataInt(KEY_TOKENIZER_EOT_ID, -1);
    }

    /**
     * Get the padding token ID declared by the model metadata.
     *
     * @return the padding token ID, or {@code -1} when the model does not declare one
     */
    public int getPadTokenId() {
        return getMetadataInt(KEY_TOKENIZER_PAD_ID, -1);
    }

    /**
     * Get the chat template (Jinja2 format) from GGUF metadata.
     * Returns null if not present.
     */
    public String getChatTemplate() {
        return getMetadataString(KEY_TOKENIZER_CHAT_TEMPLATE);
    }

    /**
     * Get the declared {@code add_bos_token} tokenizer flag.
     *
     * @return {@code Boolean.TRUE}/{@code Boolean.FALSE} when the model declares the flag,
     *         or {@code null} when the metadata key is absent (callers must fall back to
     *         tokenizer-config/post-processor inspection rather than assuming a default)
     */
    public Boolean getAddBosToken() {
        return getMetadataBooleanOrNull(KEY_TOKENIZER_ADD_BOS_TOKEN);
    }

    /**
     * Get the declared {@code add_eos_token} tokenizer flag.
     *
     * @return {@code Boolean.TRUE}/{@code Boolean.FALSE} when the model declares the flag,
     *         or {@code null} when the metadata key is absent
     */
    public Boolean getAddEosToken() {
        return getMetadataBooleanOrNull(KEY_TOKENIZER_ADD_EOS_TOKEN);
    }

    /**
     * Get the explicit attention key dimension (head_dim for K projections).
     * Returns 0 if not specified in metadata.
     */
    public int getAttentionKeyLength() {
        String arch = getArchitecture();
        if (arch == null) return 0;
        return getMetadataInt(arch + KEY_ATTENTION_KEY_LENGTH, 0);
    }

    /**
     * Get the explicit attention value dimension (head_dim for V projections).
     * Returns 0 if not specified in metadata.
     */
    public int getAttentionValueLength() {
        String arch = getArchitecture();
        if (arch == null) return 0;
        return getMetadataInt(arch + KEY_ATTENTION_VALUE_LENGTH, 0);
    }

    /**
     * Get the number of experts (for MoE models).
     * Returns 0 if not specified.
     */
    public int getExpertCount() {
        String arch = getArchitecture();
        if (arch == null) return 0;
        return getMetadataInt(arch + KEY_EXPERT_COUNT, 0);
    }

    /**
     * Get the number of experts used per token (for MoE models).
     * Returns 0 if not specified.
     */
    public int getExpertUsedCount() {
        String arch = getArchitecture();
        if (arch == null) return 0;
        return getMetadataInt(arch + KEY_EXPERT_USED_COUNT, 0);
    }

    /**
     * Get the per-layer type array from metadata (e.g., ["linear_attention", "full_attention", ...]).
     * Returns an empty list if not specified.
     */
    @SuppressWarnings("unchecked")
    public List<String> getLayerTypes() {
        String arch = getArchitecture();
        if (arch == null) return Collections.emptyList();
        Object value = metadata.get(arch + KEY_LAYER_TYPES);
        if (value instanceof List) {
            return (List<String>) value;
        }
        return Collections.emptyList();
    }

    /**
     * Get the RoPE dimension count (number of dimensions to apply rotary embedding to).
     * Returns 0 if not specified (meaning rotate all head dimensions).
     */
    public int getRopeDimensionCount() {
        String arch = getArchitecture();
        if (arch == null) return 0;
        return getMetadataInt(arch + KEY_ROPE_DIMENSION_COUNT, 0);
    }

    /**
     * Get the full attention interval (e.g., every Nth layer is full attention, rest are linear/GDN).
     * Returns 0 if not specified (meaning all layers use the same attention type).
     */
    public int getFullAttentionInterval() {
        String arch = getArchitecture();
        if (arch == null) return 0;
        return getMetadataInt(arch + KEY_FULL_ATTENTION_INTERVAL, 0);
    }

    /**
     * Get SSM (State Space Model) convolution kernel size.
     * Returns 0 if not specified.
     */
    public int getSsmConvKernel() {
        String arch = getArchitecture();
        if (arch == null) return 0;
        return getMetadataInt(arch + KEY_SSM_CONV_KERNEL, 0);
    }

    /** SSM state size (the per-head key width of the gated-delta recurrence); 0 when absent. */
    public int getSsmStateSize() {
        String arch = getArchitecture();
        if (arch == null) return 0;
        return getMetadataInt(arch + KEY_SSM_STATE_SIZE, 0);
    }

    /** SSM time-step rank (the gated-delta VALUE-head count); 0 when absent. */
    public int getSsmTimeStepRank() {
        String arch = getArchitecture();
        if (arch == null) return 0;
        return getMetadataInt(arch + KEY_SSM_TIME_STEP_RANK, 0);
    }

    /** Routed experts' feed-forward width ({@code expert_feed_forward_length}); 0 when absent. */
    public int getExpertFeedForwardLength() {
        String arch = getArchitecture();
        if (arch == null) return 0;
        return getMetadataInt(arch + KEY_EXPERT_FEED_FORWARD_LENGTH, 0);
    }

    /** Shared experts' feed-forward width ({@code expert_shared_feed_forward_length}); 0 when absent. */
    public int getExpertSharedFeedForwardLength() {
        String arch = getArchitecture();
        if (arch == null) return 0;
        return getMetadataInt(arch + KEY_EXPERT_SHARED_FEED_FORWARD_LENGTH, 0);
    }

    /**
     * The per-layer recurrent-attention index array ({@code attention.recurrent_layers}), the
     * explicit override of {@code full_attention_interval} that llama.cpp's qwen3next reads.
     * Returns an empty list when absent.
     */
    @SuppressWarnings("unchecked")
    public List<Integer> getAttentionRecurrentLayers() {
        String arch = getArchitecture();
        if (arch == null) return Collections.emptyList();
        Object value = metadata.get(arch + KEY_ATTENTION_RECURRENT_LAYERS);
        if (value instanceof List) {
            List<Integer> out = new ArrayList<>();
            for (Object entry : (List<?>) value) {
                out.add(((Number) entry).intValue());
            }
            return out;
        }
        return Collections.emptyList();
    }

    /**
     * Get SSM inner size (recurrence dimension).
     * Returns 0 if not specified.
     */
    public int getSsmInnerSize() {
        String arch = getArchitecture();
        if (arch == null) return 0;
        return getMetadataInt(arch + KEY_SSM_INNER_SIZE, 0);
    }

    /**
     * Get SSM group count (number of recurrence heads).
     * Returns 0 if not specified.
     */
    public int getSsmGroupCount() {
        String arch = getArchitecture();
        if (arch == null) return 0;
        return getMetadataInt(arch + KEY_SSM_GROUP_COUNT, 0);
    }

    /**
     * Get the data alignment in bytes
     */
    public int getAlignment() {
        int configured = getMetadataInt(KEY_GENERAL_ALIGNMENT, 32);
        return configured > 0 ? configured : 32;
    }

    // Helper methods for type-safe metadata access

    public String getMetadataString(String key) {
        Object value = metadata.get(key);
        return value != null ? value.toString() : null;
    }

    public int getMetadataInt(String key, int defaultValue) {
        Object value = metadata.get(key);
        if (value instanceof Number) {
            return ((Number) value).intValue();
        }
        return defaultValue;
    }

    public long getMetadataLong(String key, long defaultValue) {
        Object value = metadata.get(key);
        if (value instanceof Number) {
            return ((Number) value).longValue();
        }
        return defaultValue;
    }

    public float getMetadataFloat(String key, float defaultValue) {
        Object value = metadata.get(key);
        if (value instanceof Number) {
            return ((Number) value).floatValue();
        }
        return defaultValue;
    }

    public double getMetadataDouble(String key, double defaultValue) {
        Object value = metadata.get(key);
        if (value instanceof Number) {
            return ((Number) value).doubleValue();
        }
        return defaultValue;
    }

    public boolean getMetadataBoolean(String key, boolean defaultValue) {
        Object value = metadata.get(key);
        if (value instanceof Boolean) {
            return (Boolean) value;
        }
        return defaultValue;
    }

    /**
     * Three-state boolean lookup: {@code Boolean.TRUE}/{@code Boolean.FALSE} when the key is
     * present, or {@code null} when the key is absent. Unlike {@link #getMetadataBoolean(String, boolean)}
     * this never collapses "absent" into a default, so callers can distinguish "declared false"
     * from "not declared" and apply their own fallback precedence.
     */
    public Boolean getMetadataBooleanOrNull(String key) {
        Object value = metadata.get(key);
        if (value instanceof Boolean) {
            return (Boolean) value;
        }
        return null;
    }

    /** Extract a GGUF integer array metadata value (handles {@code int[]}, {@code long[]}, or {@code List<Number>}). */
    public List<Integer> getMetadataIntList(String key) {
        Object raw = metadata.get(key);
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

    /** Extract a GGUF 64-bit integer array metadata value (handles {@code long[]}, {@code int[]}, or {@code List<Number>}). */
    public List<Long> getMetadataLongList(String key) {
        Object raw = metadata.get(key);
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

    public int getHyperConnectionCount() {
        String arch = getArchitecture();
        return arch == null ? 0 : getMetadataInt(arch + KEY_HYPER_CONNECTION_COUNT, 0);
    }

    public int getHyperConnectionLowRank() {
        String arch = getArchitecture();
        return arch == null ? 0 : getMetadataInt(arch + KEY_HYPER_CONNECTION_LOW_RANK, 0);
    }

    public int getIndexerHeadCount() {
        String arch = getArchitecture();
        return arch == null ? 0 : getMetadataInt(arch + KEY_ATTENTION_INDEXER_HEAD_COUNT, 0);
    }

    public int getIndexerKeyLength() {
        String arch = getArchitecture();
        return arch == null ? 0 : getMetadataInt(arch + KEY_ATTENTION_INDEXER_KEY_LENGTH, 0);
    }

    public int getIndexerTopK() {
        String arch = getArchitecture();
        return arch == null ? 0 : getMetadataInt(arch + KEY_ATTENTION_INDEXER_TOP_K, 0);
    }

    public int getIndexerKpool() {
        String arch = getArchitecture();
        return arch == null ? 0 : getMetadataInt(arch + KEY_ATTENTION_INDEXER_KPOOL, 0);
    }

    public List<Integer> getAttentionCompressRatios() {
        String arch = getArchitecture();
        return arch == null ? Collections.emptyList() : getMetadataIntList(arch + KEY_ATTENTION_COMPRESS_RATIOS);
    }

    public List<Integer> getPleLayers() {
        String arch = getArchitecture();
        return arch == null ? Collections.emptyList() : getMetadataIntList(arch + KEY_PLE_LAYERS);
    }

    public int getPleNgramSize() {
        String arch = getArchitecture();
        return arch == null ? 0 : getMetadataInt(arch + KEY_PLE_NGRAM_SIZE, 0);
    }

    public int getPleHeadsPerNgram() {
        String arch = getArchitecture();
        return arch == null ? 0 : getMetadataInt(arch + KEY_PLE_HEADS_PER_NGRAM, 0);
    }

    public int getPleConvKernel() {
        String arch = getArchitecture();
        return arch == null ? 0 : getMetadataInt(arch + KEY_PLE_CONV_KERNEL, 0);
    }

    public List<Long> getPleLayerMultipliers() {
        String arch = getArchitecture();
        return arch == null ? Collections.emptyList() : getMetadataLongList(arch + KEY_PLE_LAYER_MULTIPLIERS);
    }

    public List<Long> getPleHeadOffsets() {
        String arch = getArchitecture();
        return arch == null ? Collections.emptyList() : getMetadataLongList(arch + KEY_PLE_HEAD_OFFSETS);
    }

    public List<Long> getPleHeadVocabSizes() {
        String arch = getArchitecture();
        return arch == null ? Collections.emptyList() : getMetadataLongList(arch + KEY_PLE_HEAD_VOCAB_SIZES);
    }

    public int getPleEosTokenId() {
        String arch = getArchitecture();
        return arch == null ? 0 : getMetadataInt(arch + KEY_PLE_EOS_TOKEN_ID, 0);
    }

    public int getPleImageTokenId() {
        String arch = getArchitecture();
        return arch == null ? 0 : getMetadataInt(arch + KEY_PLE_IMAGE_TOKEN_ID, 0);
    }

    public int getEmbeddingLengthPerLayer() {
        String arch = getArchitecture();
        return arch == null ? 0 : getMetadataInt(arch + KEY_EMBEDDING_LENGTH_PER_LAYER, 0);
    }

    public List<Integer> getRopeDimensionSections() {
        String arch = getArchitecture();
        return arch == null ? Collections.emptyList() : getMetadataIntList(arch + KEY_ROPE_DIMENSION_SECTIONS);
    }
}
